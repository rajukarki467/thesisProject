"""Automatic per-experiment and cross-experiment visualization generators."""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import confusion_matrix, f1_score

from src.models.common.device import resolve_device
from src.models.common.model_factory import create_model
from src.utils.run_context import (
    VARIANT_INPUT_DIMS,
    check_overwrite_guard,
    method_dir_name,
    resolve_eval_run_dir,
)

AAMI_CLASSES = ["N", "S", "V", "F", "Q"]
DATASETS = ("standard", "pantomkins")
ALPHAS = (0.1, 0.5, 1.0)
MODELS = ("FMLP", "EFFICIENTKAN", "FASTKAN")
ALGOS = ("FEDAVG", "FEDPROX")


def _safe_read_csv(path: Path) -> pd.DataFrame | None:
    if path.is_file() and path.stat().st_size > 0:
        return pd.read_csv(path)
    return None


def save_confusion_matrix_csv(
    cm: np.ndarray | list[list[int]],
    out_path: str | Path,
    labels: list[str] | tuple[str, ...] = AAMI_CLASSES,
) -> Path:
    """Persist a labeled confusion matrix to CSV."""
    cm_arr = np.asarray(cm, dtype=int)
    n_classes = cm_arr.shape[0]
    class_labels = (
        list(labels[:n_classes])
        if n_classes <= len(labels)
        else [str(i) for i in range(n_classes)]
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_cm = pd.DataFrame(cm_arr, index=class_labels, columns=class_labels)
    df_cm.index.name = "true\\pred"
    df_cm.to_csv(out_path)
    return out_path


def _plot_confusion_matrix(cm: np.ndarray, title: str, out_path: Path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    n_classes = cm.shape[0]
    labels = AAMI_CLASSES[:n_classes] if n_classes <= len(AAMI_CLASSES) else list(range(n_classes))
    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(n_classes):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_experiment_plots(
    output_dir: str | Path,
    eval_model=None,
    eval_loader=None,
    device="auto",
    title_prefix: str = "",
) -> dict:
    """Generate per-experiment PNG plots under `<output_dir>/plots/`."""
    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    rm = _safe_read_csv(output_dir / "logs" / "round_metrics.csv")
    cm_df = _safe_read_csv(output_dir / "logs" / "client_metrics.csv")
    cs_df = _safe_read_csv(output_dir / "logs" / "client_summary.csv")
    comm_df = _safe_read_csv(output_dir / "communication" / "communication_metrics.csv")
    sys_df = _safe_read_csv(output_dir / "logs" / "system_metrics.csv")

    prefix = f"{title_prefix} - " if title_prefix else ""

    # 1. Round-level train/val loss & accuracy curves
    if rm is not None and not rm.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        rounds = rm["round"]

        train_loss_col = next((c for c in ("global_train_loss", "mean_train_loss") if c in rm.columns), None)
        train_acc_col = next((c for c in ("global_train_accuracy", "mean_train_accuracy") if c in rm.columns), None)

        if train_loss_col:
            ax1.plot(rounds, rm[train_loss_col], marker="o", label="Train Loss (Global)")
        if "validation_loss" in rm.columns:
            ax1.plot(rounds, rm["validation_loss"], marker="s", label="Validation Loss (Global)")
        if "mean_client_validation_loss" in rm.columns:
            ax1.plot(rounds, rm["mean_client_validation_loss"], linestyle="--", label="Client Mean Val Loss")
        ax1.set_title(f"{prefix}Loss Curves")
        ax1.set_xlabel("Round")
        ax1.set_ylabel("Loss")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        if train_acc_col:
            ax2.plot(rounds, rm[train_acc_col], marker="o", label="Train Accuracy (Global)")
        if "validation_accuracy" in rm.columns:
            ax2.plot(rounds, rm["validation_accuracy"], marker="s", label="Validation Accuracy (Global)")
        if "mean_client_validation_accuracy" in rm.columns:
            ax2.plot(rounds, rm["mean_client_validation_accuracy"], linestyle="--", label="Client Mean Val Acc")
        ax2.set_title(f"{prefix}Accuracy Curves")
        ax2.set_xlabel("Round")
        ax2.set_ylabel("Accuracy")
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        fig.tight_layout()
        p = plots_dir / "training_curves.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        generated.append(p)

    # 2. Per-client train vs validation accuracy & loss
    if cs_df is not None and not cs_df.empty:
        x = np.arange(len(cs_df))
        width = 0.35
        client_labels = [f"C{cid}" for cid in cs_df["client_id"]]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        ax1.bar(x - width / 2, cs_df["avg_train_loss"], width, label="Avg Train Loss")
        if "avg_validation_loss" in cs_df.columns:
            ax1.bar(x + width / 2, cs_df["avg_validation_loss"], width, label="Avg Val Loss")
        ax1.set_xticks(x)
        ax1.set_xticklabels(client_labels)
        ax1.set_title(f"{prefix}Per-Client Train vs Val Loss")
        ax1.set_ylabel("Loss")
        ax1.grid(axis="y", alpha=0.3)
        ax1.legend()

        ax2.bar(x - width / 2, cs_df["avg_train_accuracy"], width, label="Avg Train Acc")
        if "avg_validation_accuracy" in cs_df.columns:
            ax2.bar(x + width / 2, cs_df["avg_validation_accuracy"], width, label="Avg Val Acc")
        ax2.set_xticks(x)
        ax2.set_xticklabels(client_labels)
        ax2.set_title(f"{prefix}Per-Client Train vs Val Accuracy")
        ax2.set_ylabel("Accuracy")
        ax2.set_ylim(0, 1.05)
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend()

        fig.tight_layout()
        p = plots_dir / "client_performance.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        generated.append(p)

        # 3. Per-client system metrics (train time, comm cost, latency, simulated power/energy)
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        axes[0, 0].bar(x, cs_df["total_training_time_seconds"], color="#4C72B0")
        axes[0, 0].set_title("Total Client Train Time (s)")
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(client_labels)
        axes[0, 0].grid(axis="y", alpha=0.3)

        axes[0, 1].bar(x, cs_df["total_comm_mb"], color="#55A868")
        axes[0, 1].set_title("Total Client Communication Cost (MB)")
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(client_labels)
        axes[0, 1].grid(axis="y", alpha=0.3)

        comm_lat = cs_df["avg_communication_latency_seconds"]
        comp_lat = cs_df["avg_total_client_latency_seconds"] - comm_lat
        axes[1, 0].bar(x, comp_lat, label="Compute Time (s)", color="#C44E52")
        axes[1, 0].bar(x, comm_lat, bottom=comp_lat, label="Comm Latency (s)", color="#8172B3")
        axes[1, 0].set_title("Avg Client Latency Breakdown per Round (s)")
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(client_labels)
        axes[1, 0].legend()
        axes[1, 0].grid(axis="y", alpha=0.3)

        ax_pwr = axes[1, 1]
        ax_eng = ax_pwr.twinx()
        ax_pwr.bar(x - 0.18, cs_df["avg_simulated_power_watts"], 0.36, label="Avg Power (W)", color="#DD8452")
        ax_eng.bar(x + 0.18, cs_df["total_simulated_energy_joules"], 0.36, label="Total Energy (J)", color="#937860")
        ax_pwr.set_title("Simulated Device Power (W) & Energy (J)")
        ax_pwr.set_xticks(x)
        ax_pwr.set_xticklabels(client_labels)
        ax_pwr.set_ylabel("Power (W)")
        ax_eng.set_ylabel("Energy (J)")
        ax_pwr.grid(axis="y", alpha=0.3)
        lines1, labels1 = ax_pwr.get_legend_handles_labels()
        lines2, labels2 = ax_eng.get_legend_handles_labels()
        ax_pwr.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

        fig.suptitle(f"{prefix}Per-Client Compute, Communication, Latency & Power", fontsize=13)
        fig.tight_layout()
        p = plots_dir / "client_system_metrics.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        generated.append(p)

        # 3b. Per-client Downlink/Uplink communication, synchronization idle-wait, & processing capacity
        if "avg_idle_wait_time_seconds" in cs_df.columns and "avg_download_time_seconds" in cs_df.columns:
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            dl = cs_df["avg_download_time_seconds"].values
            tr = cs_df["avg_training_time_seconds"].values
            ul = cs_df["avg_upload_time_seconds"].values
            rtt = cs_df["avg_rtt_latency_seconds"].values if "avg_rtt_latency_seconds" in cs_df.columns else np.zeros_like(dl)
            wt = cs_df["avg_idle_wait_time_seconds"].values

            y_pos = np.arange(len(cs_df))
            axes[0].barh(y_pos, dl, label="Downlink (s)", color="#4C72B0")
            axes[0].barh(y_pos, tr, left=dl, label="Processing/Train (s)", color="#C44E52")
            axes[0].barh(y_pos, ul, left=dl + tr, label="Uplink (s)", color="#55A868")
            axes[0].barh(y_pos, rtt, left=dl + tr + ul, label="Net RTT (s)", color="#8172B3")
            axes[0].barh(y_pos, wt, left=dl + tr + ul + rtt, label="Idle Wait (s)", color="#CCCCCC", hatch="//", edgecolor="#666666")
            barrier = (dl + tr + ul + rtt + wt).max() if len(dl) else 0.0
            axes[0].axvline(barrier, color="black", linestyle="--", linewidth=1.2, label=f"Sync Barrier ({barrier:.3f}s)")
            axes[0].set_yticks(y_pos)
            axes[0].set_yticklabels(client_labels)
            axes[0].invert_yaxis()
            axes[0].set_xlabel("Seconds per Round")
            axes[0].set_title("Client Round Timeline & Straggler Wait")
            axes[0].legend(fontsize=7, loc="lower right")
            axes[0].grid(axis="x", alpha=0.3)

            w = 0.35
            axes[1].bar(x - w / 2, dl, w, label="Downlink Time (s)", color="#4C72B0")
            axes[1].bar(x + w / 2, ul, w, label="Uplink Time (s)", color="#55A868")
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(client_labels)
            axes[1].set_ylabel("Seconds")
            axes[1].set_title("Downlink vs Uplink Comm Time")
            axes[1].legend(fontsize=8)
            axes[1].grid(axis="y", alpha=0.3)

            ax_tp = axes[2]
            ax_pw = ax_tp.twinx()
            tp_col = "avg_throughput_samples_per_sec" if "avg_throughput_samples_per_sec" in cs_df.columns else None
            if tp_col:
                ax_tp.bar(x - 0.18, cs_df[tp_col], 0.36, label="Throughput (samples/s)", color="#64B5CD")
            ax_pw.bar(x + 0.18, cs_df["avg_simulated_power_watts"], 0.36, label="Avg Power (W)", color="#DD8452")
            if "device_capacity_watts" in cs_df.columns:
                ax_pw.plot(x, cs_df["device_capacity_watts"], color="#8C564B", linestyle="--", marker="o", label="Capacity TDP (W)")
            ax_tp.set_xticks(x)
            ax_tp.set_xticklabels(client_labels)
            ax_tp.set_ylabel("Throughput (samples/s)")
            ax_pw.set_ylabel("Power / Capacity (W)")
            ax_tp.set_title("Processing Throughput & Device Power/Capacity")
            ax_tp.grid(axis="y", alpha=0.3)
            l1, lb1 = ax_tp.get_legend_handles_labels()
            l2, lb2 = ax_pw.get_legend_handles_labels()
            ax_tp.legend(l1 + l2, lb1 + lb2, fontsize=7, loc="upper right")

            fig.suptitle(f"{prefix}Client Communication (Up/Downlink), Straggler Wait & Processing Capacity", fontsize=13)
            fig.tight_layout()
            p_wait = plots_dir / "client_communication_and_wait.png"
            fig.savefig(p_wait, dpi=150)
            plt.close(fig)
            generated.append(p_wait)

    # 4. Round-by-round communication & energy curves
    if comm_df is not None and not comm_df.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        rounds = comm_df["round"]
        if "cumulative_mb" in comm_df.columns:
            ax1.plot(rounds, comm_df["cumulative_mb"], marker="o", label="Cumulative Comm (MB)")
        elif "total_mb" in comm_df.columns:
            ax1.plot(rounds, comm_df["total_mb"].cumsum(), marker="o", label="Cumulative Comm (MB)")
        ax1.set_title(f"{prefix}Cumulative Communication Cost")
        ax1.set_xlabel("Round")
        ax1.set_ylabel("MB")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        if sys_df is not None and not sys_df.empty and "cumulative_energy_joules" in sys_df.columns:
            ax2.plot(sys_df["round"], sys_df["cumulative_energy_joules"], marker="s", color="#DD8452", label="Cumulative Energy (J)")
            ax2.set_ylabel("Energy (J)")
            ax2.set_title(f"{prefix}Cumulative Simulated Energy")
            ax2.set_xlabel("Round")
            ax2.grid(True, alpha=0.3)
            ax2.legend()
        elif rm is not None and "round_time_seconds" in rm.columns:
            ax2.plot(rm["round"], rm["round_time_seconds"], marker="s", label="Round Time (s)")
            ax2.set_ylabel("Seconds")
            ax2.set_title(f"{prefix}Round Wall-Clock Time")
            ax2.set_xlabel("Round")
            ax2.grid(True, alpha=0.3)
            ax2.legend()

        fig.tight_layout()
        p = plots_dir / "communication_and_energy.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        generated.append(p)

    # 5. Confusion matrix on best model
    if eval_model is not None and eval_loader is not None:
        device_obj = torch.device(resolve_device(device))
        eval_model = eval_model.to(device_obj)
        eval_model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for X_b, y_b in eval_loader:
                logits = eval_model(X_b.to(device_obj))
                all_preds.append(logits.argmax(dim=1).cpu().numpy())
                all_labels.append(y_b.numpy())
        y_true = np.concatenate(all_labels)
        y_pred = np.concatenate(all_preds)
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(AAMI_CLASSES))))
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        p = plots_dir / "confusion_matrix.png"
        _plot_confusion_matrix(
            cm,
            title=f"{prefix}Confusion Matrix (Macro F1 = {macro_f1:.4f})",
            out_path=p,
        )
        generated.append(p)

    return {"plots_dir": str(plots_dir), "generated_files": [str(g) for g in generated]}


def _load_state_dict(path: Path, device="cpu"):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def _read_experiment_seed(exp_dir: Path) -> int | None:
    meta_path = exp_dir / "logs" / "experiment_metadata.json"
    if meta_path.is_file() and meta_path.stat().st_size > 0:
        try:
            seed_val = json.loads(meta_path.read_text(encoding="utf-8")).get("seed")
            if seed_val is not None:
                return int(seed_val)
        except Exception:
            pass
    return None


def _discover_experiments(
    results_dir: Path,
    variant: str | None = None,
    seed: int | None = None,
) -> tuple[str | None, int | None, list[dict]]:
    """Discover experiments inside a results root (`results/` or `runs/<RUN_ID>/results/`)."""
    if not results_dir.is_dir():
        return variant, seed, []

    found_variants = sorted(
        p.name for p in results_dir.iterdir()
        if p.is_dir() and p.name in VARIANT_INPUT_DIMS
    )
    if not found_variants:
        return variant, seed, []

    if variant is None:
        if len(found_variants) > 1:
            raise ValueError(
                f"Multiple feature variants found in {results_dir}: {found_variants}. "
                "Specify --variant to avoid mixing feature dimensions."
            )
        selected_variant = found_variants[0]
    else:
        selected_variant = variant

    var_dir = results_dir / selected_variant
    if not var_dir.is_dir():
        return selected_variant, seed, []

    found_seeds: set[int] = set()
    exps = []
    for ds in DATASETS:
        for model in MODELS:
            for algo in ALGOS:
                if model == "FMLP" and algo == "FEDPROX":
                    continue
                method = method_dir_name(model, algo)
                for alpha in ALPHAS:
                    alpha_dir = var_dir / ds / method / f"alpha_{alpha}"
                    if not alpha_dir.is_dir():
                        continue
                    is_direct = (alpha_dir / "logs").is_dir() or (alpha_dir / "checkpoints").is_dir()
                    if is_direct:
                        s_val = _read_experiment_seed(alpha_dir)
                        if seed is not None and s_val != seed:
                            continue
                        if s_val is not None:
                            found_seeds.add(s_val)
                        exps.append(
                            {
                                "variant": selected_variant,
                                "dataset": ds,
                                "model": model,
                                "algo": algo,
                                "method": method,
                                "alpha": alpha,
                                "seed": s_val,
                                "path": alpha_dir,
                            }
                        )
                        continue

                    if seed is not None:
                        cand = alpha_dir / f"seed_{seed}"
                        seed_dirs = [cand] if cand.is_dir() else []
                    else:
                        seed_dirs = sorted(
                            p for p in alpha_dir.iterdir()
                            if p.is_dir() and p.name.startswith("seed_")
                        )
                    for sdir in seed_dirs:
                        try:
                            s_val = int(sdir.name.split("_", 1)[1])
                        except ValueError:
                            continue
                        found_seeds.add(s_val)
                        exps.append(
                            {
                                "variant": selected_variant,
                                "dataset": ds,
                                "model": model,
                                "algo": algo,
                                "method": method,
                                "alpha": alpha,
                                "seed": s_val,
                                "path": sdir,
                            }
                        )

    if seed is None and len(found_seeds) > 1:
        raise ValueError(
            f"Multiple seeds found under {var_dir}: {sorted(found_seeds)}. "
            "Specify --seed to avoid mixing seeds in comparison plots."
        )
    selected_seed = seed if seed is not None else (next(iter(found_seeds)) if found_seeds else None)
    return selected_variant, selected_seed, exps


def _resolve_comparison_dirs(
    root: Path,
    run_id: str | None = None,
) -> tuple[str, Path, Path, Path]:
    """Resolve `(label, results_dir, out_dir, default_partitions_dir)` for final evaluation."""
    explicit_run_id = run_id or os.environ.get("RUN_ID", "").strip() or None
    if explicit_run_id is not None:
        resolved_run_id, run_paths = resolve_eval_run_dir(root, run_id=explicit_run_id)
        return (
            resolved_run_id,
            run_paths["results_dir"],
            run_paths["plots_dir"] / "final_evaluation",
            run_paths["partitions_dir"],
        )

    direct_results = root / "results"
    has_direct = direct_results.is_dir() and any(
        (direct_results / v).is_dir() for v in VARIANT_INPUT_DIMS
    )
    if has_direct or not (root / "runs" / "latest.txt").is_file():
        return (
            "results",
            direct_results,
            direct_results / "final_evaluation",
            root / "data" / "partitions_variants",
        )

    resolved_run_id, run_paths = resolve_eval_run_dir(root, run_id=None)
    return (
        resolved_run_id,
        run_paths["results_dir"],
        run_paths["plots_dir"] / "final_evaluation",
        run_paths["partitions_dir"],
    )


def generate_all_comparisons(
    project_root: str | Path | None = None,
    run_id: str | None = None,
    variant: str | None = None,
    seed: int | None = None,
    overwrite: bool = True,
) -> dict:
    """Scan `results/` (or `runs/<RUN_ID>/results/`) and write tables/plots to `final_evaluation`."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    resolved_run_id, results_dir, out_dir, default_partitions_dir = _resolve_comparison_dirs(
        root, run_id=run_id
    )
    plots_dir = out_dir / "plots"
    tables_dir = out_dir / "tables"
    check_overwrite_guard(
        target_dir=out_dir,
        overwrite=overwrite,
        label=f"Final evaluation outputs for RUN_ID={resolved_run_id}",
    )
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    selected_variant, selected_seed, all_exps = _discover_experiments(
        results_dir, variant=variant, seed=seed
    )
    if not all_exps:
        print(f"No completed experiments found under {results_dir}.")
        return {"run_id": resolved_run_id, "experiments": 0}

    summary_rows = []
    f1_rows = []
    client_summary_rows = []
    val_cache = {}
    eval_device = torch.device(resolve_device("auto"))

    for exp in all_exps:
        ds = exp["dataset"]
        model_name = exp["model"]
        algo = exp["algo"]
        alpha = exp["alpha"]
        exp_path = exp["path"]

        meta_path = exp_path / "logs" / "experiment_metadata.json"
        comm_path = exp_path / "communication" / "communication_metrics.csv"
        rm_path = exp_path / "logs" / "round_metrics.csv"
        cs_path = exp_path / "logs" / "client_summary.csv"

        row = {
            "Run_ID": resolved_run_id,
            "Variant": exp["variant"],
            "Seed": exp["seed"],
            "Dataset": ds,
            "Model": model_name,
            "Algorithm": algo,
            "Alpha": alpha,
            "Parameters": None,
            "Total_Train_Time_s": None,
            "Mean_Client_Train_Time_s": None,
            "Total_Bandwidth_MB": None,
            "Inference_Latency_ms": None,
            "Mean_Client_Latency_s": None,
            "Mean_Client_Power_W": None,
            "Total_Energy_J": None,
            "Total_Energy_Wh": None,
            "Best_Train_Acc": None,
            "Best_Train_Loss": None,
            "Best_Val_Acc": None,
            "Best_Val_Loss": None,
            "Test_Acc": None,
            "Test_Loss": None,
        }

        meta = {}
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            row["Parameters"] = meta.get("model_parameters", meta.get("parameters"))
            row["Total_Train_Time_s"] = meta.get(
                "total_training_time_seconds", meta.get("total_training_time")
            )
            row["Inference_Latency_ms"] = meta.get("inference_latency_ms")
            row["Mean_Client_Power_W"] = meta.get("mean_client_power_watts")
            row["Total_Energy_J"] = meta.get("total_energy_joules")
            row["Total_Energy_Wh"] = meta.get("total_energy_wh")
            if isinstance(meta.get("test_metrics"), dict):
                row["Test_Acc"] = meta["test_metrics"].get("accuracy")
                row["Test_Loss"] = meta["test_metrics"].get("loss")

        comm_df = _safe_read_csv(comm_path)
        if comm_df is not None and not comm_df.empty:
            if "total_bytes" in comm_df.columns:
                row["Total_Bandwidth_MB"] = float(comm_df["total_bytes"].sum()) / (1024 ** 2)
            elif "total_mb" in comm_df.columns:
                row["Total_Bandwidth_MB"] = float(comm_df["total_mb"].sum())

        rm_df = _safe_read_csv(rm_path)
        if rm_df is not None and not rm_df.empty:
            val_acc_col = next((c for c in rm_df.columns if "val" in c.lower() and "acc" in c.lower() and "client" not in c.lower()), None)
            val_loss_col = next((c for c in rm_df.columns if "val" in c.lower() and "loss" in c.lower() and "client" not in c.lower()), None)
            tr_acc_col = next((c for c in rm_df.columns if "train" in c.lower() and "acc" in c.lower()), None)
            tr_loss_col = next((c for c in rm_df.columns if "train" in c.lower() and "loss" in c.lower()), None)
            if val_acc_col:
                row["Best_Val_Acc"] = float(rm_df[val_acc_col].max())
            if val_loss_col:
                row["Best_Val_Loss"] = float(rm_df[val_loss_col].min())
            if tr_acc_col:
                row["Best_Train_Acc"] = float(rm_df[tr_acc_col].max())
            if tr_loss_col:
                row["Best_Train_Loss"] = float(rm_df[tr_loss_col].min())
            if "mean_client_latency_seconds" in rm_df.columns:
                row["Mean_Client_Latency_s"] = float(rm_df["mean_client_latency_seconds"].mean())
            if "mean_client_training_time_seconds" in rm_df.columns:
                row["Mean_Client_Train_Time_s"] = float(rm_df["mean_client_training_time_seconds"].mean())
            elif "client_training_time_seconds" in rm_df.columns and "num_clients" in rm_df.columns:
                row["Mean_Client_Train_Time_s"] = float(
                    (rm_df["client_training_time_seconds"] / rm_df["num_clients"].clip(lower=1)).mean()
                )

        cs_df = _safe_read_csv(cs_path)
        if cs_df is not None and not cs_df.empty:
            cs_copy = cs_df.copy()
            cs_copy.insert(0, "Alpha", alpha)
            cs_copy.insert(0, "Algorithm", algo)
            cs_copy.insert(0, "Model", model_name)
            cs_copy.insert(0, "Dataset", ds)
            client_summary_rows.append(cs_copy)

        # Evaluate best checkpoint for confusion matrix and Macro F1
        weights_path = exp_path / "checkpoints" / "best_model.pt"
        cfg_path = root / "configs" / "training" / ds / f"{model_name.lower()}_{algo.lower()}.yaml"
        if not cfg_path.is_file():
            cfg_path = root / "configs" / "training" / ds / "fmlp.yaml"

        if weights_path.is_file() and cfg_path.is_file():
            try:
                if ds not in val_cache:
                    part_dir = meta.get("partitions_dir")
                    val_path = (
                        Path(part_dir) / "validation.npz"
                        if part_dir
                        else default_partitions_dir / exp["variant"] / ds / "validation.npz"
                    )
                    val_npz = np.load(val_path)
                    val_cache[ds] = (
                        torch.tensor(val_npz["X"], dtype=torch.float32),
                        val_npz["y"].astype(np.int64),
                    )
                X_val, y_val = val_cache[ds]
                resolved_cfg_path = exp_path / "logs" / "resolved_config.yaml"
                cfg = yaml.safe_load((resolved_cfg_path if resolved_cfg_path.is_file() else cfg_path).read_text())
                dropout = float(
                    cfg.get("model", {}).get(
                        "dropout",
                        cfg.get("training", {}).get("dropout", 0.0),
                    )
                )
                model = create_model(cfg["model"], device=eval_device, dropout=dropout)
                model.load_state_dict(_load_state_dict(weights_path, eval_device))
                model.eval()
                with torch.no_grad():
                    preds = model(X_val.to(eval_device)).argmax(dim=1).cpu().numpy()
                cm = confusion_matrix(y_val, preds, labels=list(range(len(AAMI_CLASSES))))
                macro_f1 = float(f1_score(y_val, preds, average="macro", zero_division=0))

                f1_rows.append(
                    {
                        "Dataset": ds,
                        "Model": model_name,
                        "Algo": algo,
                        "Alpha": alpha,
                        "Macro_F1": macro_f1,
                    }
                )
                row["Macro_F1"] = macro_f1
                _plot_confusion_matrix(
                    cm,
                    title=f"Confusion Matrix: {model_name} {algo}\n{ds} | alpha={alpha}",
                    out_path=plots_dir / f"cm_{ds}_{model_name}_{algo}_a{alpha}.png",
                )
            except Exception as exc:
                print(f"Warning: failed confusion matrix for {ds}/{model_name}/{algo}/a{alpha}: {exc}")

        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(tables_dir / "all_30_runs_summary.csv", index=False)

    df_f1 = pd.DataFrame(f1_rows)
    if not df_f1.empty:
        df_f1.to_csv(tables_dir / "macro_f1_scores.csv", index=False)

    df_client_all = (
        pd.concat(client_summary_rows, ignore_index=True)
        if client_summary_rows
        else pd.DataFrame()
    )
    if not df_client_all.empty:
        df_client_all.to_csv(tables_dir / "client_metrics_summary.csv", index=False)

    # Generate cross-experiment plots per dataset
    for ds in DATASETS:
        # 1. Macro F1 vs Alpha
        if not df_f1.empty:
            fig, ax = plt.subplots(figsize=(10, 6))
            for model_name in MODELS:
                for algo in ALGOS:
                    if model_name == "FMLP" and algo == "FEDPROX":
                        continue
                    sub = df_f1[
                        (df_f1["Dataset"] == ds)
                        & (df_f1["Model"] == model_name)
                        & (df_f1["Algo"] == algo)
                    ].sort_values("Alpha")
                    if not sub.empty:
                        ax.plot(sub["Alpha"], sub["Macro_F1"], marker="o", label=f"{model_name} - {algo}")
            ax.set_title(f"Macro F1 Score vs Alpha ({ds.capitalize()} Dataset)")
            ax.set_xlabel("Alpha (Dirichlet Concentration)")
            ax.set_ylabel("Macro F1 Score")
            ax.set_xticks(list(ALPHAS))
            if ax.get_legend_handles_labels()[0]:
                ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(plots_dir / f"f1_vs_alpha_{ds}.png", dpi=150)
            plt.close(fig)

        # 2. Model comparison bar chart at alpha=0.5
        sub_05 = df_summary[(df_summary["Dataset"] == ds) & (df_summary["Alpha"] == 0.5)]
        if not sub_05.empty:
            labels = [f"{r['Model']}\n{r['Algorithm']}" for _, r in sub_05.iterrows()]
            x = np.arange(len(labels))
            width = 0.35
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.bar(x - width / 2, sub_05["Best_Val_Acc"].fillna(0).values, width, label="Val Accuracy")
            if "Macro_F1" in sub_05.columns:
                ax.bar(x + width / 2, sub_05["Macro_F1"].fillna(0).values, width, label="Macro F1")
            ax.set_ylabel("Score")
            ax.set_title(f"Model Comparison on {ds.upper()} (Alpha = 0.5)")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=25, ha="right")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(plots_dir / f"model_comparison_alpha05_{ds}.png", dpi=150)
            plt.close(fig)

        # 3. Train & Validation Loss curves (alpha=0.1 and alpha=1.0)
        fig, axes = plt.subplots(2, 2, figsize=(15, 9))
        for col_idx, alpha in enumerate((0.1, 1.0)):
            ax_tr, ax_va = axes[0, col_idx], axes[1, col_idx]
            for exp in all_exps:
                if exp["dataset"] != ds or exp["alpha"] != alpha:
                    continue
                rm = _safe_read_csv(exp["path"] / "logs" / "round_metrics.csv")
                if rm is None or rm.empty:
                    continue
                tr_col = next((c for c in rm.columns if "loss" in c.lower() and "train" in c.lower()), None)
                va_col = next((c for c in rm.columns if "val" in c.lower() and "loss" in c.lower() and "client" not in c.lower()), None)
                label = f"{exp['model']}-{exp['algo']}"
                if tr_col:
                    ax_tr.plot(rm["round"], rm[tr_col], label=label)
                if va_col:
                    ax_va.plot(rm["round"], rm[va_col], label=label)
            ax_tr.set_title(f"Train Loss - {ds.capitalize()} (Alpha={alpha})")
            ax_va.set_title(f"Validation Loss - {ds.capitalize()} (Alpha={alpha})")
            for ax in (ax_tr, ax_va):
                ax.set_xlabel("Round")
                ax.set_ylabel("Loss")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(plots_dir / f"loss_curves_{ds}.png", dpi=150)
        plt.close(fig)

        # 4. Train & Validation Accuracy curves across all 3 alphas
        fig, axes = plt.subplots(2, 3, figsize=(18, 9))
        for col_idx, alpha in enumerate(ALPHAS):
            ax_tr, ax_va = axes[0, col_idx], axes[1, col_idx]
            for exp in all_exps:
                if exp["dataset"] != ds or exp["alpha"] != alpha:
                    continue
                rm = _safe_read_csv(exp["path"] / "logs" / "round_metrics.csv")
                if rm is None or rm.empty:
                    continue
                tr_acc = next((c for c in rm.columns if "train" in c.lower() and "acc" in c.lower()), None)
                va_acc = next((c for c in rm.columns if "val" in c.lower() and "acc" in c.lower() and "client" not in c.lower()), None)
                label = f"{exp['model']}-{exp['algo']}"
                if tr_acc:
                    ax_tr.plot(rm["round"], rm[tr_acc], marker=".", label=label)
                if va_acc:
                    ax_va.plot(rm["round"], rm[va_acc], marker=".", label=label)
            ax_tr.set_title(f"Train Accuracy - {ds.capitalize()} (Alpha={alpha})")
            ax_va.set_title(f"Validation Accuracy - {ds.capitalize()} (Alpha={alpha})")
            for ax in (ax_tr, ax_va):
                ax.set_xlabel("Round")
                ax.set_ylabel("Accuracy")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(plots_dir / f"accuracy_curves_{ds}.png", dpi=150)
        plt.close(fig)

        # 5. Communication cost comparison
        ds_sub = df_summary[df_summary["Dataset"] == ds].copy()
        if not ds_sub.empty and ds_sub["Total_Bandwidth_MB"].notna().any():
            ds_sub["Label"] = ds_sub["Model"] + "-" + ds_sub["Algorithm"]
            piv = ds_sub.pivot_table(index="Label", columns="Alpha", values="Total_Bandwidth_MB", aggfunc="mean")
            ax = piv.plot(kind="bar", figsize=(11, 5))
            ax.set_title(f"Total Communication Cost (MB) - {ds.capitalize()}")
            ax.set_ylabel("Total MB")
            ax.set_xlabel("")
            ax.grid(axis="y", alpha=0.3)
            plt.xticks(rotation=25, ha="right")
            plt.tight_layout()
            plt.savefig(plots_dir / f"communication_comparison_{ds}.png", dpi=150)
            plt.close()

        # 6. Latency, Power & Energy comparison (where available)
        if not ds_sub.empty and (
            ds_sub["Mean_Client_Power_W"].notna().any()
            or ds_sub["Mean_Client_Latency_s"].notna().any()
        ):
            fig, axes = plt.subplots(2, 2, figsize=(15, 9))
            ds_sub["Label"] = ds_sub["Model"] + "-" + ds_sub["Algorithm"]
            for ax, col, title, ylabel in [
                (axes[0, 0], "Mean_Client_Latency_s", "Mean Client Latency (s)", "Seconds"),
                (axes[0, 1], "Inference_Latency_ms", "Inference Latency per Sample (ms)", "ms"),
                (axes[1, 0], "Mean_Client_Power_W", "Mean Simulated Client Power (W)", "Watts"),
                (axes[1, 1], "Total_Energy_J", "Total Simulated Energy (J)", "Joules"),
            ]:
                if ds_sub[col].notna().any():
                    piv = ds_sub.pivot_table(index="Label", columns="Alpha", values=col, aggfunc="mean")
                    piv.plot(kind="bar", ax=ax)
                    ax.set_title(f"{title} - {ds.capitalize()}")
                    ax.set_ylabel(ylabel)
                    ax.set_xlabel("")
                    ax.grid(axis="y", alpha=0.3)
                    ax.tick_params(axis="x", rotation=25)
                else:
                    ax.set_visible(False)
            fig.tight_layout()
            fig.savefig(plots_dir / f"latency_power_comparison_{ds}.png", dpi=150)
            plt.close(fig)

        # 7. Per-client summary comparison across models (at alpha=0.5, or mean across alphas)
        if not df_client_all.empty:
            c_sub = df_client_all[df_client_all["Dataset"] == ds].copy()
            if not c_sub.empty:
                if (c_sub["Alpha"] == 0.5).any():
                    c_sub = c_sub[c_sub["Alpha"] == 0.5]
                c_sub["Label"] = c_sub["Model"] + "-" + c_sub["Algorithm"]

                fig, axes = plt.subplots(1, 2, figsize=(15, 5))
                for ax, col, title, ylabel in [
                    (axes[0], "avg_train_accuracy", "Per-Client Train Accuracy", "Accuracy"),
                    (axes[1], "avg_validation_accuracy", "Per-Client Validation Accuracy", "Accuracy"),
                ]:
                    piv = c_sub.pivot_table(index="client_id", columns="Label", values=col, aggfunc="mean")
                    piv.plot(kind="bar", ax=ax)
                    ax.set_title(f"{title} - {ds.capitalize()}")
                    ax.set_xlabel("Client ID")
                    ax.set_ylabel(ylabel)
                    ax.set_ylim(0, 1.05)
                    ax.grid(axis="y", alpha=0.3)
                fig.tight_layout()
                fig.savefig(plots_dir / f"client_accuracy_validation_{ds}.png", dpi=150)
                plt.close(fig)

                fig, axes = plt.subplots(2, 2, figsize=(15, 9))
                for ax, col, title, ylabel in [
                    (axes[0, 0], "avg_training_time_seconds", "Avg Client Train Time per Round (s)", "Seconds"),
                    (axes[0, 1], "total_comm_mb", "Total Client Communication (MB)", "MB"),
                    (axes[1, 0], "avg_total_client_latency_seconds", "Avg Client Total Latency (s)", "Seconds"),
                    (axes[1, 1], "avg_simulated_power_watts", "Avg Client Simulated Power (W)", "Watts"),
                ]:
                    piv = c_sub.pivot_table(index="client_id", columns="Label", values=col, aggfunc="mean")
                    piv.plot(kind="bar", ax=ax)
                    ax.set_title(f"{title} - {ds.capitalize()}")
                    ax.set_xlabel("Client ID")
                    ax.set_ylabel(ylabel)
                    ax.grid(axis="y", alpha=0.3)
                fig.tight_layout()
                fig.savefig(plots_dir / f"client_system_metrics_{ds}.png", dpi=150)
                plt.close(fig)

                if "avg_idle_wait_time_seconds" in c_sub.columns and "avg_download_time_seconds" in c_sub.columns:
                    c_sub["avg_up_down_comm_s"] = (
                        c_sub["avg_download_time_seconds"] + c_sub["avg_upload_time_seconds"]
                    )
                    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
                    for ax, col, title, ylabel in [
                        (axes[0, 0], "avg_up_down_comm_s", "Avg Client Downlink+Uplink Time (s)", "Seconds"),
                        (axes[0, 1], "avg_idle_wait_time_seconds", "Avg Client Idle Wait Time (s)", "Seconds"),
                        (axes[1, 0], "avg_throughput_samples_per_sec", "Client Processing Throughput (samples/s)", "Samples/s"),
                        (axes[1, 1], "avg_simulated_power_watts", "Client Simulated Power Draw (W)", "Watts"),
                    ]:
                        if col in c_sub.columns and c_sub[col].notna().any():
                            piv = c_sub.pivot_table(index="client_id", columns="Label", values=col, aggfunc="mean")
                            piv.plot(kind="bar", ax=ax)
                            ax.set_title(f"{title} - {ds.capitalize()}")
                            ax.set_xlabel("Client ID")
                            ax.set_ylabel(ylabel)
                            ax.grid(axis="y", alpha=0.3)
                        else:
                            ax.set_visible(False)
                    fig.tight_layout()
                    fig.savefig(plots_dir / f"client_comm_wait_capacity_{ds}.png", dpi=150)
                    plt.close(fig)

    print(f"Updated final evaluation tables and plots in {out_dir}")
    return {
        "run_id": resolved_run_id,
        "variant": selected_variant,
        "seed": selected_seed,
        "experiments": len(all_exps),
        "out_dir": str(out_dir),
    }
