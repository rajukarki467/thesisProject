
"""Synchronous FedProx training loop with detailed round-level reporting."""

import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.training.aggregation import fedavg_aggregate
from src.training.local_trainer import train_local_model


# --------------------------------------------------
# 1. Model evaluation
# --------------------------------------------------

def evaluate_model(model, loader, device):

    model.eval()

    criterion = nn.CrossEntropyLoss()

    loss_sum = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for X, y in loader:

            X = X.to(device)
            y = y.to(device)

            logits = model(X)

            loss = criterion(logits, y)

            n = y.size(0)

            loss_sum += loss.item() * n

            correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

            total += n

    if total == 0:
        raise ValueError(
            "Evaluation loader contains no samples."
        )

    return {
        "loss": loss_sum / total,
        "accuracy": correct / total,
        "samples": total
    }


# --------------------------------------------------
# 2. CSV logging
# --------------------------------------------------

def write_csv(path, rows):

    if not rows:
        return

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open("w", newline="") as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0])
        )

        writer.writeheader()

        writer.writerows(rows)


# --------------------------------------------------
# 3. FedProx training
# --------------------------------------------------

def run_fedprox(
    model,
    clients,
    validation_loader,
    num_rounds,
    learning_rate=0.001,
    local_epochs=3,
    optimizer_name="adam",
    weight_decay=0.0001,
    device="cpu",
    output_dir="results",
    proximal_mu=0.01,
    test_loader=None,
):

    if proximal_mu <= 0:
        raise ValueError(
            "FedProx requires proximal_mu > 0."
        )

    if num_rounds < 1 or not clients:
        raise ValueError(
            "num_rounds and client collection must be non-empty."
        )

    # --------------------------------------------------
    # 4. Create output directories
    # --------------------------------------------------

    output_dir = Path(output_dir)

    ckpt_dir = output_dir / "checkpoints"
    logs_dir = output_dir / "logs"
    comm_dir = output_dir / "communication"

    for folder in (ckpt_dir, logs_dir, comm_dir):
        folder.mkdir(parents=True, exist_ok=True)

    model = model.to(device)

    round_rows = []
    client_rows = []
    communication_rows = []

    best_accuracy = -1.0
    best_round = None

    training_start = time.perf_counter()

    # --------------------------------------------------
    # 5. Federated communication rounds
    # --------------------------------------------------

    for round_id in range(1, num_rounds + 1):

        round_start = time.perf_counter()

        states = []
        sizes = []

        client_losses = []
        client_accuracies = []
        client_times = []

        upload_bytes = 0

        # --------------------------------------------------
        # 5.1 Display round heading
        # --------------------------------------------------

        print("\n" + "=" * 70, flush=True)

        print(
            f"Round {round_id}/{num_rounds}",
            flush=True
        )

        print("-" * 70, flush=True)

        # --------------------------------------------------
        # 5.2 Local client training
        # --------------------------------------------------

        for client_id, loader in clients.items():

            result = train_local_model(
                global_model=model,
                train_loader=loader,
                learning_rate=learning_rate,
                local_epochs=local_epochs,
                optimizer_name=optimizer_name,
                weight_decay=weight_decay,
                device=device,
                proximal_mu=proximal_mu,
            )

            # Collect client model parameters
            states.append(result["state_dict"])

            sizes.append(result["num_samples"])

            # Collect client metrics
            client_losses.append(result["train_loss"])

            client_accuracies.append(
                result["train_accuracy"]
            )

            client_times.append(
                result["training_time_seconds"]
            )

            # Calculate uploaded model size
            upload_bytes += sum(
                tensor.numel() * tensor.element_size()
                for tensor in result["state_dict"].values()
            )

            # --------------------------------------------------
            # Store client metrics
            # --------------------------------------------------

            client_rows.append({

                "round": round_id,

                "client_id": client_id,

                "num_samples": result["num_samples"],

                "train_loss": result["train_loss"],

                "train_accuracy": result["train_accuracy"],

                "training_time_seconds":
                    result["training_time_seconds"],

                "cpu_usage": result["cpu_usage"],

                "memory_usage_mb": result["memory_usage_mb"],

            })

            # --------------------------------------------------
            # Display individual client results
            # --------------------------------------------------

            print(
                f"Client {client_id}: "
                f"Loss={result['train_loss']:.4f}, "
                f"Accuracy={result['train_accuracy']:.4f}, "
                f"Time={result['training_time_seconds']:.2f}s",
                flush=True
            )

        # --------------------------------------------------
        # 5.3 Global model aggregation
        # --------------------------------------------------

        aggregation_start = time.perf_counter()

        global_state = fedavg_aggregate(
            states,
            sizes
        )

        model.load_state_dict(global_state)

        aggregation_seconds = (
            time.perf_counter() - aggregation_start
        )

        # --------------------------------------------------
        # 5.4 Global validation
        # --------------------------------------------------

        val = evaluate_model(
            model,
            validation_loader,
            device
        )

        # --------------------------------------------------
        # 5.5 Calculate round statistics
        # --------------------------------------------------

        round_seconds = (
            time.perf_counter() - round_start
        )

        mean_train_loss = (
            sum(client_losses) / len(client_losses)
        )

        mean_train_accuracy = (
            sum(client_accuracies) / len(client_accuracies)
        )

        mean_client_time = (
            sum(client_times) / len(client_times)
        )

        # --------------------------------------------------
        # 5.6 Communication cost
        # --------------------------------------------------

        model_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in model.state_dict().values()
        )

        download_bytes = model_bytes * len(clients)

        total_communication_bytes = (
            upload_bytes + download_bytes
        )

        communication_mb = (
            total_communication_bytes / (1024 ** 2)
        )

        # --------------------------------------------------
        # 5.7 Store round metrics
        # --------------------------------------------------

        round_rows.append({

            "round": round_id,

            "validation_loss": val["loss"],

            "validation_accuracy": val["accuracy"],

            "mean_train_loss": mean_train_loss,

            "mean_train_accuracy": mean_train_accuracy,

            "round_time_seconds": round_seconds,

            "aggregation_time_seconds": aggregation_seconds,

            "mean_client_training_time_seconds": mean_client_time,

            "num_clients": len(clients),

            "total_client_samples": sum(sizes),

        })

        # --------------------------------------------------
        # 5.8 Store communication metrics
        # --------------------------------------------------

        communication_rows.append({

            "round": round_id,

            "upload_bytes": upload_bytes,

            "download_bytes": download_bytes,

            "total_bytes": total_communication_bytes,

            "total_mb": communication_mb,

        })

        # --------------------------------------------------
        # 5.9 Save best model
        # --------------------------------------------------

        if val["accuracy"] > best_accuracy:

            best_accuracy = val["accuracy"]

            best_round = round_id

            torch.save(
                model.state_dict(),
                ckpt_dir / "best_model.pt"
            )

        # Save periodic checkpoints
        if round_id % 10 == 0 or round_id == num_rounds:

            torch.save(
                model.state_dict(),
                ckpt_dir / f"round_{round_id:03d}.pt"
            )

        # --------------------------------------------------
        # 5.10 Detailed round summary
        # --------------------------------------------------

        print("-" * 70)

        print(
            f"Global Validation Loss: {val['loss']:.4f}"
        )

        print(
            f"Global Validation Accuracy: {val['accuracy']:.4f}"
        )

        print(
            f"Round Time: {round_seconds:.2f}s"
        )

        print(
            f"Communication: {communication_mb:.4f} MB"
        )

        print("=" * 70)

        # --------------------------------------------------
        # 5.11 Compact round summary
        # --------------------------------------------------

        print(
            f"Round {round_id:03d}/{num_rounds} | "
            f"val_loss={val['loss']:.5f} | "
            f"val_acc={val['accuracy']:.4f}",
            flush=True
        )

    # --------------------------------------------------
    # 6. Complete training
    # --------------------------------------------------

    total_time = (
        time.perf_counter() - training_start
    )

    # Save final global model
    torch.save(
        model.state_dict(),
        ckpt_dir / "global_model.pt"
    )

    # --------------------------------------------------
    # 7. Save CSV logs
    # --------------------------------------------------

    write_csv(
        logs_dir / "round_metrics.csv",
        round_rows
    )

    write_csv(
        logs_dir / "client_metrics.csv",
        client_rows
    )

    write_csv(
        comm_dir / "communication_metrics.csv",
        communication_rows
    )

    # --------------------------------------------------
    # 8. Test evaluation using best model
    # --------------------------------------------------

    test_metrics = None

    if test_loader is not None:

        try:

            best_state = torch.load(
                ckpt_dir / "best_model.pt",
                map_location=device,
                weights_only=True
            )

        except TypeError:

            best_state = torch.load(
                ckpt_dir / "best_model.pt",
                map_location=device
            )

        model.load_state_dict(best_state)

        test_metrics = evaluate_model(
            model,
            test_loader,
            device
        )

        with (
            logs_dir / "test_metrics.json"
        ).open("w") as handle:

            json.dump(
                test_metrics,
                handle,
                indent=2
            )

    # --------------------------------------------------
    # 9. Experiment metadata
    # --------------------------------------------------

    metadata = {

        "algorithm": "fedprox",

        "proximal_mu": proximal_mu,

        "num_rounds": num_rounds,

        "learning_rate": learning_rate,

        "local_epochs": local_epochs,

        "optimizer": optimizer_name,

        "weight_decay": weight_decay,

        "num_clients": len(clients),

        "best_validation_accuracy": best_accuracy,

        "best_round": best_round,

        "total_training_time_seconds": total_time,

        "test_metrics": test_metrics,

    }

    with (
        logs_dir / "experiment_metadata.json"
    ).open("w") as handle:

        json.dump(
            metadata,
            handle,
            indent=2
        )

    # --------------------------------------------------
    # 10. Final training summary
    # --------------------------------------------------

    print("\n" + "=" * 70)

    print("FEDPROX TRAINING COMPLETED")

    print("=" * 70)

    print(f"Best Validation Accuracy: {best_accuracy:.4f}")

    print(f"Best Round: {best_round}")

    print(f"Total Training Time: {total_time:.2f}s")

    if test_metrics is not None:

        print(
            f"Test Loss: {test_metrics['loss']:.4f}"
        )

        print(
            f"Test Accuracy: {test_metrics['accuracy']:.4f}"
        )

    print(f"Results Directory: {output_dir}")

    print("=" * 70)

    # --------------------------------------------------
    # 11. Return results
    # --------------------------------------------------

    return {

        "model": model,

        "round_metrics": round_rows,

        "client_metrics": client_rows,

        "metadata": metadata,

    }
