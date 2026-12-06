"""Federated learning server orchestrating FedAvg/FedProx rounds and full telemetry."""

import copy
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.models.common.device import resolve_device
from src.training.aggregation import fedavg_aggregate
from src.training.local_trainer import build_criterion, train_local_model
from src.training.profiler import (
    ClientProfiler,
    DevicePowerConfig,
    HardwareProfile,
    model_size_bytes,
    net_transfer_seconds,
    simulate_client_power,
)
from src.training.visualizer import (
    AAMI_CLASSES,
    generate_experiment_plots,
    save_confusion_matrix_csv,
)


def count_parameters(model: nn.Module) -> int:
    """Return total number of parameters in a PyTorch model."""
    return sum(parameter.numel() for parameter in model.parameters())


def serialized_model_size(model: nn.Module) -> int:
    """Return serialized size (bytes) of the model state_dict."""
    return model_size_bytes(model.state_dict())


def compute_class_weights(
    all_labels,
    num_classes: int,
    mode: str | None = "sqrt_inv",
    ignore_classes: tuple[int, ...] = (4,),
) -> torch.Tensor:
    """Compute normalized per-class weights under uniform, balanced, sqrt_inv, or capped mode.

    Classes in ``ignore_classes`` (e.g. Q=4) receive weight 0.0 and are excluded
    from weight normalization.
    """
    if isinstance(all_labels, torch.Tensor):
        labels_arr = all_labels.detach().cpu().numpy().astype(np.int64)
    else:
        labels_arr = np.asarray(all_labels, dtype=np.int64)

    counts = np.bincount(labels_arr, minlength=num_classes).astype(np.float64)
    ignore_set = {int(c) for c in (ignore_classes or ())}
    active_mask = np.array([c not in ignore_set for c in range(num_classes)], dtype=bool)
    if not active_mask.any():
        raise ValueError("At least one active class is required to compute class weights.")

    active_total = float(counts[active_mask].sum())
    n_active = int(active_mask.sum())
    active_counts = np.maximum(counts[active_mask], 1.0)
    inv_active = active_total / (n_active * active_counts)

    norm_mode = mode.lower() if isinstance(mode, str) else mode
    if norm_mode in (None, "none", "uniform"):
        w_active = np.ones(n_active, dtype=np.float64)
    elif norm_mode == "balanced":
        w_active = inv_active
    elif norm_mode == "sqrt_inv":
        w_active = np.sqrt(inv_active)
    elif norm_mode == "capped":
        w_active = np.minimum(inv_active, 5.0)
    else:
        raise ValueError(f"Unknown class_weights mode: {mode}")

    w_active = w_active / w_active.mean()
    w = np.zeros(num_classes, dtype=np.float64)
    w[active_mask] = w_active
    return torch.tensor(w, dtype=torch.float32)


def compute_global_class_weights(
    clients: dict,
    num_classes: int,
    device=None,
    mode: str | None = "sqrt_inv",
    ignore_classes: tuple[int, ...] = (4,),
) -> torch.Tensor:
    """Compute global class weights once across all concatenated client partitions."""
    all_labels = []
    for loader in clients.values():
        dataset = loader.dataset
        if hasattr(dataset, "tensors") and len(dataset.tensors) >= 2:
            all_labels.append(dataset.tensors[1].detach().cpu().numpy())
        else:
            for _, y in loader:
                all_labels.append(y.detach().cpu().numpy())

    concat_labels = np.concatenate(all_labels).astype(np.int64)
    if concat_labels.size == 0:
        raise ValueError("Cannot compute class weights from empty client partitions.")
    tensor = compute_class_weights(
        concat_labels,
        num_classes=num_classes,
        mode=mode,
        ignore_classes=ignore_classes,
    )
    return tensor.to(device) if device is not None else tensor


def evaluate_model(
    model: nn.Module,
    loader,
    device,
    include_confusion_matrix: bool = False,
) -> dict:
    """Evaluate classification loss, accuracy, macro-F1 variants, and inference latency."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    device_obj = torch.device(device)
    use_cuda = device_obj.type == "cuda" and torch.cuda.is_available()

    loss_sum = 0.0
    correct = 0
    total = 0
    num_batches = 0
    all_preds = []
    all_targets = []

    if use_cuda:
        torch.cuda.synchronize(device_obj)
    eval_start = time.perf_counter()

    with torch.no_grad():
        for X, y in loader:
            X = X.to(device_obj)
            y = y.to(device_obj)
            logits = model(X)
            loss = criterion(logits, y)
            preds = logits.argmax(dim=1)

            batch_size = y.size(0)
            loss_sum += loss.item() * batch_size
            correct += (preds == y).sum().item()
            total += batch_size
            num_batches += 1

            all_preds.append(preds.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    if use_cuda:
        torch.cuda.synchronize(device_obj)
    eval_seconds = max(time.perf_counter() - eval_start, 0.0)

    if total == 0:
        raise ValueError("Evaluation loader contains no samples.")

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    label_ids = list(range(len(AAMI_CLASSES)))
    prec_per, rec_per, f1_per, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, average=None, zero_division=0
    )

    metrics = {
        "loss": loss_sum / total,
        "accuracy": correct / total,
        "f1_macro_nsv": float(np.mean(f1_per[:3])),
        "f1_macro_nsvf": float(np.mean(f1_per[:4])),
        "f1_macro_all": float(np.mean(f1_per)),
        "samples": total,
        "eval_time_seconds": eval_seconds,
        "inference_latency_ms": (eval_seconds * 1000.0) / total,
        "inference_latency_batch_ms": (eval_seconds * 1000.0) / max(num_batches, 1),
    }

    if include_confusion_matrix:
        cm = confusion_matrix(y_true, y_pred, labels=label_ids)
        metrics.update(
            {
                "precision_macro": float(np.mean(prec_per)),
                "recall_macro": float(np.mean(rec_per)),
                "f1_macro": float(np.mean(f1_per)),
                "per_class_precision": {cls: float(prec_per[i]) for i, cls in enumerate(AAMI_CLASSES)},
                "per_class_recall": {cls: float(rec_per[i]) for i, cls in enumerate(AAMI_CLASSES)},
                "per_class_f1": {cls: float(f1_per[i]) for i, cls in enumerate(AAMI_CLASSES)},
                "f1_weighted": float(
                    precision_recall_fscore_support(
                        y_true, y_pred, labels=label_ids, average="weighted", zero_division=0
                    )[2]
                ),
                "confusion_matrix_labels": list(AAMI_CLASSES),
                "confusion_matrix": cm.tolist(),
            }
        )

    return metrics


def _format_confusion_matrix(cm: list[list[int]], labels: list[str]) -> str:
    """Format a labeled confusion matrix as an aligned text table."""
    col_w = max(6, max((len(str(v)) for row in cm for v in row), default=1) + 1)
    header = f"{'true\\pred':>9s} " + " ".join(f"{lbl:>{col_w}s}" for lbl in labels)
    lines = [header]
    for lbl, row in zip(labels, cm):
        lines.append(f"{lbl:>9s} " + " ".join(f"{int(val):>{col_w}d}" for val in row))
    return "\n".join(lines)


def write_csv(path, rows):
    """Write a list of dict rows to CSV, creating parent directories if needed."""
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    """Write a JSON-serializable object to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def _load_state_dict(checkpoint_path: Path, device):
    try:
        return torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(checkpoint_path, map_location=device)


def _build_client_summary(client_records: list[dict]) -> list[dict]:
    """Aggregate per-client averages and totals across all completed rounds."""
    grouped = defaultdict(list)
    for row in client_records:
        grouped[row["client_id"]].append(row)

    summary_rows = []
    for client_id in sorted(grouped.keys()):
        rows = grouped[client_id]
        n = len(rows)
        last = rows[-1]
        summary_rows.append(
            {
                "client_id": client_id,
                "rounds_participated": n,
                "num_samples": last["num_samples"],
                "avg_train_loss": sum(r["train_loss"] for r in rows) / n,
                "final_train_loss": last["train_loss"],
                "avg_train_accuracy": sum(r["train_accuracy"] for r in rows) / n,
                "final_train_accuracy": last["train_accuracy"],
                "avg_validation_loss": sum(r["validation_loss"] for r in rows) / n,
                "final_validation_loss": last["validation_loss"],
                "avg_validation_accuracy": sum(r["validation_accuracy"] for r in rows) / n,
                "final_validation_accuracy": last["validation_accuracy"],
                "total_training_time_seconds": sum(r["training_time_seconds"] for r in rows),
                "avg_training_time_seconds": sum(r["training_time_seconds"] for r in rows) / n,
                "total_comm_bytes": sum(r["total_comm_bytes"] for r in rows),
                "total_comm_mb": sum(r["total_comm_mb"] for r in rows),
                "avg_download_time_seconds": sum(r["download_time_seconds"] for r in rows) / n,
                "avg_upload_time_seconds": sum(r["upload_time_seconds"] for r in rows) / n,
                "total_download_time_seconds": sum(r["download_time_seconds"] for r in rows),
                "total_upload_time_seconds": sum(r["upload_time_seconds"] for r in rows),
                "avg_rtt_latency_seconds": sum(r["rtt_latency_seconds"] for r in rows) / n,
                "avg_communication_latency_seconds": (
                    sum(r["communication_latency_seconds"] for r in rows) / n
                ),
                "avg_total_client_latency_seconds": (
                    sum(r["total_client_latency_seconds"] for r in rows) / n
                ),
                "avg_idle_wait_time_seconds": sum(r["idle_wait_time_seconds"] for r in rows) / n,
                "total_idle_wait_time_seconds": sum(r["idle_wait_time_seconds"] for r in rows),
                "avg_compute_wait_time_seconds": sum(r["compute_wait_time_seconds"] for r in rows) / n,
                "straggler_rounds": sum(int(r["is_straggler"]) for r in rows),
                "avg_throughput_samples_per_sec": (
                    sum(r["throughput_samples_per_sec"] for r in rows) / n
                ),
                "device_capacity_watts": last["device_capacity_watts"],
                "avg_simulated_power_watts": (
                    sum(r["simulated_avg_power_watts"] for r in rows) / n
                ),
                "peak_simulated_power_watts": max(
                    r["simulated_peak_power_watts"] for r in rows
                ),
                "total_simulated_energy_joules": sum(
                    r["simulated_total_energy_joules"] for r in rows
                ),
                "total_idle_wait_energy_joules": sum(
                    r["simulated_idle_wait_energy_joules"] for r in rows
                ),
                "total_simulated_energy_wh": sum(
                    r["simulated_energy_wh"] for r in rows
                ),
            }
        )
    return summary_rows


class FederatedServer:
    """Central federated server coordinating client rounds, evaluation, and logging."""

    def __init__(
        self,
        model: nn.Module,
        clients: dict,
        validation_loader,
        algorithm: str = "fedavg",
        proximal_mu: float = 0.0,
        num_rounds: int = 10,
        learning_rate: float = 0.001,
        local_epochs: int = 3,
        optimizer_name: str = "adam",
        weight_decay: float = 0.0001,
        device: str = "auto",
        output_dir: str | Path = "results",
        test_loader=None,
        comm_config: dict | None = None,
        monitoring_config: dict | None = None,
        early_stopping_config: dict | None = None,
        label_smoothing: float = 0.0,
        grad_clip_norm: float | None = None,
        class_weights: str | bool | torch.Tensor | None = "sqrt_inv",
        lr_scheduler_config: dict | None = None,
        num_classes: int = len(AAMI_CLASSES),
        loss_type: str = "cross_entropy",
        focal_gamma: float = 2.0,
        ignore_q_loss: bool = True,
        run_metadata: dict | None = None,
    ):
        self.run_metadata = dict(run_metadata) if run_metadata else {}
        self.algorithm = algorithm.lower()
        if self.algorithm not in ("fedavg", "fedprox"):
            raise ValueError(f"Unsupported algorithm: {algorithm}")
        if self.algorithm == "fedprox" and proximal_mu <= 0:
            raise ValueError("FedProx requires proximal_mu > 0.")
        if self.algorithm == "fedavg" and proximal_mu != 0:
            raise ValueError("FedAvg requires proximal_mu = 0.0.")
        if num_rounds < 1 or not clients:
            raise ValueError("num_rounds and client collection must be non-empty.")

        self.device = torch.device(resolve_device(device))
        self.model = model.to(self.device)
        self.client_eval_model = copy.deepcopy(model).to(self.device)
        self.clients = clients
        self.validation_loader = validation_loader
        self.test_loader = test_loader
        self.proximal_mu = float(proximal_mu)
        self.num_rounds = int(num_rounds)
        self.learning_rate = float(learning_rate)
        self.local_epochs = int(local_epochs)
        self.optimizer_name = optimizer_name
        self.weight_decay = float(weight_decay)
        self.num_classes = int(num_classes)
        self.label_smoothing = float(label_smoothing)
        self.grad_clip_norm = (
            float(grad_clip_norm) if grad_clip_norm is not None else None
        )
        self.lr_scheduler_config = lr_scheduler_config
        self.loss_type = str(loss_type or "cross_entropy").lower()
        self.focal_gamma = float(focal_gamma)
        self.ignore_q_loss = bool(ignore_q_loss)
        ignore_classes = (4,) if self.ignore_q_loss and self.num_classes >= 5 else ()

        if isinstance(class_weights, torch.Tensor):
            self.class_weights_mode = "tensor"
            self.global_class_weights = class_weights.to(
                device=self.device, dtype=torch.float32
            )
        else:
            if class_weights is True:
                resolved_mode = "balanced"
            elif class_weights is False or class_weights is None:
                resolved_mode = "none"
            else:
                resolved_mode = str(class_weights).lower()
            self.class_weights_mode = resolved_mode
            self.global_class_weights = compute_global_class_weights(
                clients=self.clients,
                num_classes=self.num_classes,
                device=self.device,
                mode=resolved_mode,
                ignore_classes=ignore_classes,
            )

        self.lr_scheduler = None
        self._lr_tracker_optimizer = None
        self.lr_scheduler_desc = "none"
        if lr_scheduler_config:
            sched_type = str(lr_scheduler_config.get("type", "")).lower()
            if sched_type == "cosine":
                min_lr = float(lr_scheduler_config.get("min_lr", 5.0e-5))
                # Track the round-level LR schedule so all clients step identically each round.
                self._lr_tracker_optimizer = torch.optim.SGD(
                    [torch.nn.Parameter(torch.zeros(1), requires_grad=False)],
                    lr=self.learning_rate,
                )
                self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    self._lr_tracker_optimizer,
                    T_max=self.num_rounds,
                    eta_min=min_lr,
                )
                self.lr_scheduler_desc = f"cosine(min_lr={min_lr})"
            elif sched_type not in ("", "none"):
                raise ValueError(f"Unsupported lr_scheduler type: {sched_type}")

        self.output_dir = Path(output_dir)
        self.ckpt_dir = self.output_dir / "checkpoints"
        self.log_dir = self.output_dir / "logs"
        self.comm_dir = self.output_dir / "communication"
        for directory in (self.ckpt_dir, self.log_dir, self.comm_dir):
            directory.mkdir(parents=True, exist_ok=True)

        sim_cfg = (comm_config or {}).get("simulation", {})
        self.bandwidth_mbps = float(sim_cfg.get("bandwidth_mbps", 10.0))
        self.latency_ms = float(sim_cfg.get("latency_ms", 50.0))

        power_cfg = (monitoring_config or {}).get("power")
        self.power_config = DevicePowerConfig.from_config(power_cfg, device=str(self.device))

        es_cfg = early_stopping_config or {}
        self.early_stopping_enabled = bool(es_cfg.get("enabled", False))
        self.early_stopping_monitor = str(es_cfg.get("monitor", "val_macro_f1_nsv")).lower()
        self.early_stopping_mode = str(es_cfg.get("mode", "max")).lower()
        self.early_stopping_patience = int(es_cfg.get("patience", 15))
        self.early_stopping_min_delta = float(es_cfg.get("min_delta", 0.0))

    @staticmethod
    def _extract_monitored_metric(validation: dict, monitor_name: str) -> float:
        m = str(monitor_name).lower()
        if "loss" in m:
            return float(validation["loss"])
        if "nsvf" in m:
            return float(validation["f1_macro_nsvf"])
        if "nsv" in m or "macro_f1" in m or "f1_macro" in m:
            return float(validation["f1_macro_nsv"])
        if "all" in m:
            return float(validation["f1_macro_all"])
        return float(validation["accuracy"])

    def _run_client_round(
        self,
        round_number: int,
        client_id,
        train_loader,
        global_model_bytes: int,
        client_cum_comm_bytes: dict,
        round_lr: float,
    ) -> tuple[dict, dict, list[dict]]:
        """Execute local training, per-client validation, profiling, latency, and power."""
        client_start = time.perf_counter()

        with ClientProfiler(client_id=client_id, round_id=round_number, device=self.device) as prof:
            train_res = train_local_model(
                global_model=self.model,
                train_loader=train_loader,
                learning_rate=round_lr,
                local_epochs=self.local_epochs,
                optimizer_name=self.optimizer_name,
                weight_decay=self.weight_decay,
                device=self.device,
                proximal_mu=self.proximal_mu,
                class_weights=self.global_class_weights,
                label_smoothing=self.label_smoothing,
                grad_clip_norm=self.grad_clip_norm,
                loss_type=self.loss_type,
                focal_gamma=self.focal_gamma,
            )

        prof_metrics = prof.metrics()
        state = train_res["state_dict"]

        # Evaluate this client's local model on the validation set.
        self.client_eval_model.load_state_dict(state)
        client_val = evaluate_model(self.client_eval_model, self.validation_loader, self.device)

        client_elapsed = time.perf_counter() - client_start
        num_samples = train_res["num_samples"]

        download_bytes = global_model_bytes
        upload_bytes = model_size_bytes(state)
        total_comm_bytes = upload_bytes + download_bytes
        client_cum_comm_bytes[client_id] += total_comm_bytes

        download_time_s = net_transfer_seconds(download_bytes, self.bandwidth_mbps)
        upload_time_s = net_transfer_seconds(upload_bytes, self.bandwidth_mbps)
        rtt_latency_ms = 2.0 * self.latency_ms
        rtt_latency_s = rtt_latency_ms / 1000.0
        comm_latency_s = download_time_s + upload_time_s + rtt_latency_s
        total_client_latency_s = train_res["training_time_seconds"] + comm_latency_s
        throughput_sps = (
            (num_samples * self.local_epochs) / max(train_res["training_time_seconds"], 1e-6)
        )

        power_metrics = simulate_client_power(
            profiler_metrics=prof_metrics,
            training_time_seconds=train_res["training_time_seconds"],
            upload_time_seconds=upload_time_s,
            download_time_seconds=download_time_s,
            device=str(self.device),
            power_config=self.power_config,
        )

        record = {
            "round": round_number,
            "client_id": client_id,
            "num_samples": num_samples,
            "train_loss": train_res["train_loss"],
            "train_accuracy": train_res["train_accuracy"],
            "validation_loss": client_val["loss"],
            "validation_accuracy": client_val["accuracy"],
            "training_time_seconds": train_res["training_time_seconds"],
            "validation_time_seconds": client_val["eval_time_seconds"],
            "client_elapsed_seconds": client_elapsed,
            "compute_time_s": prof_metrics["compute_time_s"],
            "cpu_time_s": prof_metrics["cpu_time_s"],
            "cpu_util_pct_est": prof_metrics["cpu_util_pct_est"],
            "cpu_usage": train_res["cpu_usage"],
            "memory_usage_mb": train_res["memory_usage_mb"],
            "ram_peak_mb": prof_metrics["ram_peak_mb"],
            "ram_avg_mb": prof_metrics["ram_avg_mb"],
            "upload_bytes": upload_bytes,
            "download_bytes": download_bytes,
            "total_comm_bytes": total_comm_bytes,
            "upload_mb": upload_bytes / (1024 ** 2),
            "download_mb": download_bytes / (1024 ** 2),
            "total_comm_mb": total_comm_bytes / (1024 ** 2),
            "cumulative_client_comm_mb": client_cum_comm_bytes[client_id] / (1024 ** 2),
            "bandwidth_mbps": self.bandwidth_mbps,
            "network_latency_ms": self.latency_ms,
            "rtt_latency_ms": rtt_latency_ms,
            "rtt_latency_seconds": rtt_latency_s,
            "download_time_seconds": download_time_s,
            "upload_time_seconds": upload_time_s,
            "communication_latency_seconds": comm_latency_s,
            "total_client_latency_seconds": total_client_latency_s,
            "throughput_samples_per_sec": throughput_sps,
            "device_capacity_watts": self.power_config.max_compute_power_watts,
            **power_metrics,
        }
        for optional_key in ("gpu_util_pct_avg", "gpu_util_pct_peak", "vram_peak_mb"):
            if optional_key in prof_metrics:
                record[optional_key] = prof_metrics[optional_key]

        epoch_rows = [
            {
                "round": round_number,
                "client_id": client_id,
                "epoch": epoch_idx,
                "train_loss": ep_loss,
                "train_accuracy": ep_acc,
            }
            for epoch_idx, (ep_loss, ep_acc) in enumerate(
                zip(train_res["epoch_losses"], train_res["epoch_accuracies"]),
                start=1,
            )
        ]

        return {"state_dict": state, "num_samples": num_samples}, record, epoch_rows

    def run(self) -> dict:
        """Run all federated communication rounds and persist metrics, checkpoints, and metadata."""
        hardware_profile = HardwareProfile.capture().to_dict()
        write_json(self.log_dir / "hardware_profile.json", hardware_profile)

        model_parameters = count_parameters(self.model)
        global_model_bytes = model_size_bytes(self.model.state_dict())
        num_clients = len(self.clients)

        round_records = []
        client_records = []
        client_epoch_records = []
        communication_records = []
        system_records = []

        cumulative_communication_bytes = 0
        cumulative_energy_joules = 0.0
        client_cum_comm_bytes = defaultdict(int)

        best_validation_accuracy = -1.0
        best_validation_loss = float("inf")
        best_validation_macro_f1_nsv = -1.0
        best_ckpt_score = -float("inf") if self.early_stopping_mode == "max" else float("inf")
        best_round = None
        best_monitored = (
            -float("inf") if self.early_stopping_mode == "max" else float("inf")
        )
        no_improve_rounds = 0
        stopped_early = False
        stop_round = None

        training_start = time.perf_counter()

        min_lr_val = (
            float(self.lr_scheduler_config.get("min_lr", 5.0e-5))
            if self.lr_scheduler_config
            else None
        )
        print(
            f"[INFO] loss={self.loss_type} (focal_gamma={self.focal_gamma}), "
            f"ignore_q_loss={self.ignore_q_loss}, "
            f"class_weights(mode={self.class_weights_mode}) = {self.global_class_weights}",
            flush=True,
        )
        print(f"[INFO] monitor = {self.early_stopping_monitor} (mode={self.early_stopping_mode})", flush=True)
        print(f"[INFO] label_smoothing = {self.label_smoothing}", flush=True)
        print(
            f"[INFO] local_epochs={self.local_epochs}, num_rounds={self.num_rounds}, "
            f"min_lr={min_lr_val}, patience={self.early_stopping_patience}",
            flush=True,
        )
        print(f"[INFO] grad_clip_norm = {self.grad_clip_norm}", flush=True)
        print(f"[INFO] lr_scheduler = {self.lr_scheduler_desc}", flush=True)

        for round_number in range(1, self.num_rounds + 1):
            current_lr = (
                self._lr_tracker_optimizer.param_groups[0]["lr"]
                if self._lr_tracker_optimizer is not None
                else self.learning_rate
            )
            print(f"\nRound {round_number}/{self.num_rounds} (lr={current_lr:.6g})", flush=True)
            print("-" * 70, flush=True)
            round_start = time.perf_counter()

            client_states = []
            client_sizes = []
            round_client_rows = []

            for client_id, train_loader in self.clients.items():
                payload, record, epoch_rows = self._run_client_round(
                    round_number=round_number,
                    client_id=client_id,
                    train_loader=train_loader,
                    global_model_bytes=global_model_bytes,
                    client_cum_comm_bytes=client_cum_comm_bytes,
                    round_lr=current_lr,
                )
                client_states.append(payload["state_dict"])
                client_sizes.append(payload["num_samples"])
                round_client_rows.append(record)
                client_records.append(record)
                client_epoch_records.extend(epoch_rows)

                print(
                    f" Client {client_id}: "
                    f"TrainLoss={record['train_loss']:.4f}, "
                    f"TrainAcc={record['train_accuracy']:.4f}, "
                    f"ValLoss={record['validation_loss']:.4f}, "
                    f"ValAcc={record['validation_accuracy']:.4f}, "
                    f"Time={record['training_time_seconds']:.2f}s, "
                    f"Latency={record['communication_latency_seconds']:.3f}s, "
                    f"Power={record['simulated_avg_power_watts']:.2f}W",
                    flush=True,
                )

            # Synchronization barrier & straggler idle wait time across clients in this round
            max_client_train_time = max(
                r["training_time_seconds"] for r in round_client_rows
            )
            round_barrier_time = max(
                r["total_client_latency_seconds"] for r in round_client_rows
            )
            for r in round_client_rows:
                idle_wait_s = max(0.0, round_barrier_time - r["total_client_latency_seconds"])
                compute_wait_s = max(0.0, max_client_train_time - r["training_time_seconds"])
                r["round_barrier_time_seconds"] = round_barrier_time
                r["idle_wait_time_seconds"] = idle_wait_s
                r["compute_wait_time_seconds"] = compute_wait_s
                r["is_straggler"] = 1 if abs(idle_wait_s) < 1e-9 else 0
                r["simulated_idle_wait_energy_joules"] = (
                    r["simulated_idle_power_watts"] * idle_wait_s
                )

            # Step round-level LR scheduler once per round after local training, before aggregation.
            if self.lr_scheduler is not None:
                self._lr_tracker_optimizer.step()
                self.lr_scheduler.step()

            # Server aggregation
            aggregation_start = time.perf_counter()
            global_state = fedavg_aggregate(client_states, client_sizes)
            self.model.load_state_dict(global_state)
            aggregation_time = time.perf_counter() - aggregation_start

            # Global validation
            validation = evaluate_model(self.model, self.validation_loader, self.device)
            global_model_bytes = model_size_bytes(self.model.state_dict())

            round_time = time.perf_counter() - round_start
            total_samples = sum(client_sizes)

            # Train metrics (both sample-weighted global and unweighted client mean)
            global_train_loss = (
                sum(r["train_loss"] * r["num_samples"] for r in round_client_rows) / total_samples
            )
            global_train_accuracy = (
                sum(r["train_accuracy"] * r["num_samples"] for r in round_client_rows)
                / total_samples
            )
            mean_train_loss = sum(r["train_loss"] for r in round_client_rows) / num_clients
            mean_train_accuracy = sum(r["train_accuracy"] for r in round_client_rows) / num_clients
            mean_client_val_loss = (
                sum(r["validation_loss"] for r in round_client_rows) / num_clients
            )
            mean_client_val_acc = (
                sum(r["validation_accuracy"] for r in round_client_rows) / num_clients
            )

            # Timing & latency
            total_client_training_time = sum(
                r["training_time_seconds"] for r in round_client_rows
            )
            mean_client_training_time = total_client_training_time / num_clients
            max_client_training_time = max(
                r["training_time_seconds"] for r in round_client_rows
            )

            round_upload_bytes = sum(r["upload_bytes"] for r in round_client_rows)
            round_download_bytes = sum(r["download_bytes"] for r in round_client_rows)
            total_communication_bytes = round_upload_bytes + round_download_bytes
            cumulative_communication_bytes += total_communication_bytes

            upload_time = net_transfer_seconds(round_upload_bytes, self.bandwidth_mbps)
            download_time = net_transfer_seconds(round_download_bytes, self.bandwidth_mbps)
            estimated_latency_time = (2.0 * num_clients * self.latency_ms) / 1000.0
            estimated_communication_time = upload_time + download_time + estimated_latency_time

            mean_client_latency = (
                sum(r["total_client_latency_seconds"] for r in round_client_rows) / num_clients
            )
            max_client_latency = max(
                r["total_client_latency_seconds"] for r in round_client_rows
            )

            # Power & energy
            mean_client_power_w = (
                sum(r["simulated_avg_power_watts"] for r in round_client_rows) / num_clients
            )
            total_client_power_w = sum(
                r["simulated_avg_power_watts"] for r in round_client_rows
            )
            round_energy_j = sum(
                r["simulated_total_energy_joules"] for r in round_client_rows
            )
            cumulative_energy_joules += round_energy_j

            round_records.append(
                {
                    "round": round_number,
                    "global_train_loss": global_train_loss,
                    "global_train_accuracy": global_train_accuracy,
                    "mean_train_loss": mean_train_loss,
                    "mean_train_accuracy": mean_train_accuracy,
                    "validation_loss": validation["loss"],
                    "validation_accuracy": validation["accuracy"],
                    "validation_macro_f1_nsv": validation["f1_macro_nsv"],
                    "validation_macro_f1_nsvf": validation["f1_macro_nsvf"],
                    "validation_macro_f1_all": validation["f1_macro_all"],
                    "mean_client_validation_loss": mean_client_val_loss,
                    "mean_client_validation_accuracy": mean_client_val_acc,
                    "round_time_seconds": round_time,
                    "client_training_time_seconds": total_client_training_time,
                    "mean_client_training_time_seconds": mean_client_training_time,
                    "max_client_training_time_seconds": max_client_training_time,
                    "aggregation_time_seconds": aggregation_time,
                    "validation_time_seconds": validation["eval_time_seconds"],
                    "estimated_communication_time_seconds": estimated_communication_time,
                    "estimated_latency_time_seconds": estimated_latency_time,
                    "mean_client_latency_seconds": mean_client_latency,
                    "max_client_latency_seconds": max_client_latency,
                    "round_barrier_time_seconds": round_barrier_time,
                    "mean_idle_wait_time_seconds": (
                        sum(r["idle_wait_time_seconds"] for r in round_client_rows) / num_clients
                    ),
                    "max_idle_wait_time_seconds": max(
                        r["idle_wait_time_seconds"] for r in round_client_rows
                    ),
                    "upload_bytes": round_upload_bytes,
                    "download_bytes": round_download_bytes,
                    "total_communication_bytes": total_communication_bytes,
                    "cumulative_communication_bytes": cumulative_communication_bytes,
                    "model_parameters": model_parameters,
                    "model_size_mb": global_model_bytes / (1024 ** 2),
                    "num_clients": num_clients,
                    "total_client_samples": total_samples,
                    "mean_client_power_watts": mean_client_power_w,
                    "total_client_power_watts": total_client_power_w,
                    "total_round_energy_joules": round_energy_j,
                    "cumulative_energy_joules": cumulative_energy_joules,
                    "cumulative_energy_wh": cumulative_energy_joules / 3600.0,
                }
            )

            communication_records.append(
                {
                    "round": round_number,
                    "upload_bytes": round_upload_bytes,
                    "download_bytes": round_download_bytes,
                    "total_bytes": total_communication_bytes,
                    "upload_mb": round_upload_bytes / (1024 ** 2),
                    "download_mb": round_download_bytes / (1024 ** 2),
                    "total_mb": total_communication_bytes / (1024 ** 2),
                    "cumulative_bytes": cumulative_communication_bytes,
                    "cumulative_mb": cumulative_communication_bytes / (1024 ** 2),
                    "bandwidth_mbps": self.bandwidth_mbps,
                    "latency_ms": self.latency_ms,
                    "upload_time_seconds": upload_time,
                    "download_time_seconds": download_time,
                    "latency_time_seconds": estimated_latency_time,
                    "estimated_communication_time_seconds": estimated_communication_time,
                }
            )

            system_records.append(
                {
                    "round": round_number,
                    "round_time_seconds": round_time,
                    "mean_client_compute_time_s": (
                        sum(r["compute_time_s"] for r in round_client_rows) / num_clients
                    ),
                    "total_client_cpu_time_s": sum(
                        r["cpu_time_s"] for r in round_client_rows
                    ),
                    "ram_peak_mb": max(r["ram_peak_mb"] for r in round_client_rows),
                    "mean_ram_avg_mb": (
                        sum(r["ram_avg_mb"] for r in round_client_rows) / num_clients
                    ),
                    "mean_client_power_watts": mean_client_power_w,
                    "total_client_power_watts": total_client_power_w,
                    "total_round_energy_joules": round_energy_j,
                    "cumulative_energy_joules": cumulative_energy_joules,
                    "cumulative_energy_wh": cumulative_energy_joules / 3600.0,
                    "mean_client_latency_seconds": mean_client_latency,
                    "max_client_latency_seconds": max_client_latency,
                    "round_barrier_time_seconds": round_barrier_time,
                    "mean_idle_wait_time_seconds": (
                        sum(r["idle_wait_time_seconds"] for r in round_client_rows) / num_clients
                    ),
                    "max_idle_wait_time_seconds": max(
                        r["idle_wait_time_seconds"] for r in round_client_rows
                    ),
                    "inference_latency_ms": validation["inference_latency_ms"],
                }
            )

            # Checkpoints (track monitored metric: e.g. val_macro_f1_nsv)
            torch.save(self.model.state_dict(), self.ckpt_dir / "global_model.pt")
            current_val = self._extract_monitored_metric(validation, self.early_stopping_monitor)
            is_best = (
                current_val > best_ckpt_score
                if self.early_stopping_mode == "max"
                else current_val < best_ckpt_score
            )
            if is_best:
                best_ckpt_score = current_val
                best_validation_accuracy = validation["accuracy"]
                best_validation_loss = validation["loss"]
                best_validation_macro_f1_nsv = validation["f1_macro_nsv"]
                best_round = round_number
                torch.save(self.model.state_dict(), self.ckpt_dir / "best_model.pt")

            if round_number % 10 == 0 or round_number == self.num_rounds:
                torch.save(
                    self.model.state_dict(),
                    self.ckpt_dir / f"round_{round_number:03d}.pt",
                )

            # Persist CSVs incrementally after every round
            write_csv(self.log_dir / "round_metrics.csv", round_records)
            write_csv(self.log_dir / "client_metrics.csv", client_records)
            write_csv(self.log_dir / "client_epoch_metrics.csv", client_epoch_records)
            write_csv(self.log_dir / "system_metrics.csv", system_records)
            write_csv(self.comm_dir / "communication_metrics.csv", communication_records)

            print(
                f" Global Train Loss: {global_train_loss:.4f} | "
                f"Train Acc: {global_train_accuracy:.4f} | "
                f"Val Loss: {validation['loss']:.4f} | "
                f"Val Acc: {validation['accuracy']:.4f} | "
                f"Val F1(N,S,V): {validation['f1_macro_nsv']:.4f}"
            )
            print(
                f" Round Time: {round_time:.2f}s | "
                f"Comm: {total_communication_bytes / (1024 ** 2):.4f} MB | "
                f"Mean Client Power: {mean_client_power_w:.2f}W | "
                f"Round Energy: {round_energy_j:.2f}J",
                flush=True,
            )

            if self.early_stopping_enabled:
                improved = (
                    current_val > best_monitored + self.early_stopping_min_delta
                    if self.early_stopping_mode == "max"
                    else current_val < best_monitored - self.early_stopping_min_delta
                )
                if improved:
                    best_monitored = current_val
                    no_improve_rounds = 0
                else:
                    no_improve_rounds += 1
                    if no_improve_rounds >= self.early_stopping_patience:
                        stopped_early = True
                        stop_round = round_number
                        torch.save(
                            self.model.state_dict(),
                            self.ckpt_dir / f"round_{round_number:03d}.pt",
                        )
                        print(
                            f"\nEarly stopping triggered at round {round_number} "
                            f"(no {self.early_stopping_monitor} improvement for "
                            f"{self.early_stopping_patience} rounds).",
                            flush=True,
                        )
                        break

        total_training_time = time.perf_counter() - training_start

        # Per-client summary across all rounds
        client_summary_rows = _build_client_summary(client_records)
        write_csv(self.log_dir / "client_summary.csv", client_summary_rows)

        # Evaluate best checkpoint for inference latency & optional test set
        best_ckpt = self.ckpt_dir / "best_model.pt"
        eval_model = self.client_eval_model
        if best_ckpt.exists():
            eval_model.load_state_dict(_load_state_dict(best_ckpt, self.device))
        else:
            eval_model.load_state_dict(self.model.state_dict())

        best_val_eval = evaluate_model(
            eval_model,
            self.validation_loader,
            self.device,
            include_confusion_matrix=True,
        )
        test_metrics = None
        if self.test_loader is not None:
            test_metrics = evaluate_model(
                eval_model,
                self.test_loader,
                self.device,
                include_confusion_matrix=True,
            )
            write_json(self.log_dir / "test_metrics.json", test_metrics)

        eval_summary = test_metrics if test_metrics is not None else best_val_eval
        eval_split = "test" if test_metrics is not None else "validation"
        cm_path = save_confusion_matrix_csv(
            eval_summary["confusion_matrix"],
            self.log_dir / "confusion_matrix.csv",
            labels=eval_summary["confusion_matrix_labels"],
        )

        inference_latency_ms = eval_summary["inference_latency_ms"]
        inference_latency_batch_ms = eval_summary["inference_latency_batch_ms"]

        mean_power_overall = (
            sum(r["simulated_avg_power_watts"] for r in client_records) / len(client_records)
            if client_records
            else 0.0
        )

        metadata = {
            **self.run_metadata,
            "completed_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "algorithm": self.algorithm,
            "proximal_mu": self.proximal_mu,
            "num_rounds": self.num_rounds,
            "actual_rounds_completed": len(round_records),
            "stopped_early": stopped_early,
            "stop_round": stop_round,
            "num_clients": num_clients,
            "local_epochs": self.local_epochs,
            "learning_rate": self.learning_rate,
            "optimizer": self.optimizer_name,
            "weight_decay": self.weight_decay,
            "label_smoothing": self.label_smoothing,
            "grad_clip_norm": self.grad_clip_norm,
            "class_weights": (
                self.global_class_weights.detach().cpu().tolist()
                if self.global_class_weights is not None
                else None
            ),
            "lr_scheduler": self.lr_scheduler_desc,
            "device": str(self.device),
            "model_parameters": model_parameters,
            "model_size_mb": global_model_bytes / (1024 ** 2),
            "total_training_time_seconds": total_training_time,
            "total_training_time": total_training_time,
            "total_communication_mb": cumulative_communication_bytes / (1024 ** 2),
            "bandwidth_mbps": self.bandwidth_mbps,
            "latency_ms": self.latency_ms,
            "mean_client_power_watts": mean_power_overall,
            "total_energy_joules": cumulative_energy_joules,
            "total_energy_wh": cumulative_energy_joules / 3600.0,
            "inference_latency_ms": inference_latency_ms,
            "inference_latency_batch_ms": inference_latency_batch_ms,
            "best_validation_accuracy": best_validation_accuracy,
            "best_validation_loss": best_validation_loss,
            "best_validation_macro_f1_nsv": best_validation_macro_f1_nsv,
            "best_validation_eval": best_val_eval,
            "best_round": best_round,
            "loss_type": self.loss_type,
            "focal_gamma": self.focal_gamma,
            "ignore_q_loss": self.ignore_q_loss,
            "early_stopping_monitor": self.early_stopping_monitor,
            "f1_macro": eval_summary["f1_macro"],
            "f1_weighted": eval_summary["f1_weighted"],
            "precision_macro": eval_summary["precision_macro"],
            "recall_macro": eval_summary["recall_macro"],
            "confusion_matrix_split": eval_split,
            "confusion_matrix_labels": eval_summary["confusion_matrix_labels"],
            "confusion_matrix": eval_summary["confusion_matrix"],
            "test_metrics": test_metrics,
            "hardware_profile": hardware_profile,
        }
        write_json(self.log_dir / "experiment_metadata.json", metadata)

        plot_info = generate_experiment_plots(
            output_dir=self.output_dir,
            eval_model=eval_model,
            eval_loader=self.test_loader or self.validation_loader,
            device=self.device,
            title_prefix=self.algorithm.upper(),
        )

        print(f"\nFederated training ({self.algorithm.upper()}) completed.")
        print(f"Total training time : {total_training_time:.2f} seconds")
        print(
            f"Total communication : {cumulative_communication_bytes / (1024 ** 2):.4f} MB"
        )
        print(
            f"Total sim energy    : {cumulative_energy_joules:.2f} J "
            f"({cumulative_energy_joules / 3600.0:.6f} Wh)"
        )
        print(
            f"Macro / Weighted F1 ({eval_split}): "
            f"{eval_summary['f1_macro']:.4f} / {eval_summary['f1_weighted']:.4f}"
        )
        print(f"\nConfusion Matrix ({eval_split}):")
        print(
            _format_confusion_matrix(
                eval_summary["confusion_matrix"],
                eval_summary["confusion_matrix_labels"],
            )
        )
        print(f"Confusion Matrix CSV: {cm_path}")
        print(f"Plots saved to      : {plot_info['plots_dir']}")

        return {
            "model": self.model,
            "round_metrics": round_records,
            "client_metrics": client_records,
            "client_epoch_metrics": client_epoch_records,
            "client_summary": client_summary_rows,
            "communication_metrics": communication_records,
            "system_metrics": system_records,
            "plots": plot_info["generated_files"],
            "metadata": metadata,
        }


def run_federated_training(
    model,
    clients,
    validation_loader,
    algorithm="fedavg",
    proximal_mu=0.0,
    num_rounds=10,
    learning_rate=0.001,
    local_epochs=3,
    optimizer_name="adam",
    weight_decay=0.0001,
    device="auto",
    output_dir="results",
    test_loader=None,
    comm_config=None,
    monitoring_config=None,
    early_stopping_config=None,
    label_smoothing=0.0,
    grad_clip_norm=None,
    class_weights="sqrt_inv",
    lr_scheduler_config=None,
    num_classes=len(AAMI_CLASSES),
    loss_type="cross_entropy",
    focal_gamma=2.0,
    ignore_q_loss=True,
    run_metadata=None,
):
    """Convenience wrapper to instantiate `FederatedServer` and run training."""
    server = FederatedServer(
        model=model,
        clients=clients,
        validation_loader=validation_loader,
        algorithm=algorithm,
        proximal_mu=proximal_mu,
        num_rounds=num_rounds,
        learning_rate=learning_rate,
        local_epochs=local_epochs,
        optimizer_name=optimizer_name,
        weight_decay=weight_decay,
        device=device,
        output_dir=output_dir,
        test_loader=test_loader,
        comm_config=comm_config,
        monitoring_config=monitoring_config,
        early_stopping_config=early_stopping_config,
        label_smoothing=label_smoothing,
        grad_clip_norm=grad_clip_norm,
        class_weights=class_weights,
        lr_scheduler_config=lr_scheduler_config,
        num_classes=num_classes,
        loss_type=loss_type,
        focal_gamma=focal_gamma,
        ignore_q_loss=ignore_q_loss,
        run_metadata=run_metadata,
    )
    return server.run()
