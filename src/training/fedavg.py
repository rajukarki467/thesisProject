## fedavg architecture for ECG heartbeat classification

import copy
import io
import time
import csv
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

from src.training.local_trainer import train_local_model
from src.training.aggregation import fedavg_aggregate


def serialized_model_size(model):

    buffer = io.BytesIO()

    torch.save(model.state_dict(), buffer)

    return buffer.tell()


def evaluate_validation(model, loader, device):

    model.eval()

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for X, y in loader:

            X = X.to(device)
            y = y.to(device)

            outputs = model(X)

            loss = criterion(outputs, y)

            batch_size = y.size(0)

            total_loss += loss.item() * batch_size

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == y
            ).sum().item()

            total += batch_size

    return {
        "loss": total_loss / total,
        "accuracy": correct / total
    }


def count_parameters(model):

    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


def save_csv(path, records):

    if not records:
        return

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()

        writer.writerows(records)


def run_fedavg(
    model,
    clients,
    validation_loader,
    num_rounds=50,
    learning_rate=0.001,
    local_epochs=3,
    optimizer_name="adam",
    weight_decay=0.0001,
    device="cpu",
    output_dir="results"
):

    device = torch.device(device)

    model = model.to(device)

    output_dir = Path(output_dir)

    checkpoint_dir = output_dir / "checkpoints"
    log_dir = output_dir / "logs"
    communication_dir = output_dir / "communication"

    for directory in [
        checkpoint_dir,
        log_dir,
        communication_dir
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    round_records = []
    client_records = []
    communication_records = []

    cumulative_communication_bytes = 0

    num_clients = len(clients)

    model_parameters = count_parameters(model)

    model_size_bytes = serialized_model_size(model)

    # Network simulation assumptions.
    bandwidth_mbps = 10.0
    latency_ms = 50.0

    start_training = time.perf_counter()

    best_validation_accuracy = -1.0

    for round_number in range(1, num_rounds + 1):

        print(
            f"\nRound {round_number}/{num_rounds}"
        )

        round_start = time.perf_counter()

        client_states = []
        client_sizes = []

        total_client_training_time = 0.0

        weighted_train_loss = 0.0
        weighted_train_accuracy = 0.0
        total_samples = 0

        round_upload_bytes = 0
        round_download_bytes = 0

        for client_id, train_loader in clients.items():

            client_start = time.perf_counter()

            # Download global model to client.
            download_bytes = model_size_bytes

            # Local training.
            result = train_local_model(
                global_model=model,
                train_loader=train_loader,
                learning_rate=learning_rate,
                local_epochs=local_epochs,
                optimizer_name=optimizer_name,
                weight_decay=weight_decay,
                device=device
            )

            client_elapsed = (
                time.perf_counter() - client_start
            )

            state = result["state_dict"]

            client_states.append(state)

            num_samples = result["num_samples"]

            client_sizes.append(num_samples)

            # Model upload size.
            upload_buffer = io.BytesIO()

            torch.save(state, upload_buffer)

            upload_bytes = upload_buffer.tell()

            round_download_bytes += download_bytes

            round_upload_bytes += upload_bytes

            total_client_training_time += (
                result["training_time_seconds"]
            )

            weighted_train_loss += (
                result["train_loss"] * num_samples
            )

            weighted_train_accuracy += (
                result["train_accuracy"] * num_samples
            )

            total_samples += num_samples

            client_records.append({

                "round": round_number,

                "client_id": client_id,

                "num_samples": num_samples,

                "train_loss": result["train_loss"],

                "train_accuracy": result["train_accuracy"],

                "training_time_seconds":
                    result["training_time_seconds"],

                "client_elapsed_seconds": client_elapsed,

                "cpu_usage": result["cpu_usage"],

                "memory_usage_mb": result["memory_usage_mb"],

                "upload_bytes": upload_bytes,

                "download_bytes": download_bytes

            })

            print(
                f" Client {client_id}: "
                f"Loss={result['train_loss']:.4f}, "
                f"Accuracy={result['train_accuracy']:.4f}, "
                f"Time={result['training_time_seconds']:.2f}s"
            )

        # Server aggregation.
        aggregation_start = time.perf_counter()

        global_state = fedavg_aggregate(
            client_states,
            client_sizes
        )

        model.load_state_dict(global_state)

        aggregation_time = (
            time.perf_counter() - aggregation_start
        )

        # Validation.
        validation = evaluate_validation(
            model,
            validation_loader,
            device
        )

        # Communication accounting.
        total_communication_bytes = (
            round_upload_bytes + round_download_bytes
        )

        cumulative_communication_bytes += (
            total_communication_bytes
        )

        upload_time = (
            round_upload_bytes * 8
        ) / (bandwidth_mbps * 1_000_000)

        download_time = (
            round_download_bytes * 8
        ) / (bandwidth_mbps * 1_000_000)

        # One upload and one download per participating client.
        estimated_latency_time = (
            2 * num_clients * latency_ms / 1000
        )

        estimated_communication_time = (
            upload_time
            + download_time
            + estimated_latency_time
        )

        round_time = (
            time.perf_counter() - round_start
        )

        average_train_loss = (
            weighted_train_loss / total_samples
        )

        average_train_accuracy = (
            weighted_train_accuracy / total_samples
        )

        # Save round metrics.
        round_record = {

            "round": round_number,

            "global_train_loss": average_train_loss,

            "global_train_accuracy": average_train_accuracy,

            "validation_loss": validation["loss"],

            "validation_accuracy": validation["accuracy"],

            "round_time_seconds": round_time,

            "client_training_time_seconds":
                total_client_training_time,

            "aggregation_time_seconds":
                aggregation_time,

            "estimated_communication_time_seconds":
                estimated_communication_time,

            "upload_bytes": round_upload_bytes,

            "download_bytes": round_download_bytes,

            "total_communication_bytes":
                total_communication_bytes,

            "cumulative_communication_bytes":
                cumulative_communication_bytes,

            "model_parameters": model_parameters,

            "model_size_mb":
                model_size_bytes / (1024 ** 2)

        }

        round_records.append(round_record)

        communication_records.append({

            "round": round_number,

            "upload_bytes": round_upload_bytes,

            "download_bytes": round_download_bytes,

            "total_bytes": total_communication_bytes,

            "upload_mb":
                round_upload_bytes / (1024 ** 2),

            "download_mb":
                round_download_bytes / (1024 ** 2),

            "total_mb":
                total_communication_bytes / (1024 ** 2),

            "cumulative_mb":
                cumulative_communication_bytes / (1024 ** 2),

            "estimated_communication_time_seconds":
                estimated_communication_time

        })

        print(
            f" Global validation accuracy: "
            f"{validation['accuracy']:.4f}"
        )

        print(
            f" Round time: {round_time:.2f}s"
        )

        print(
            f" Communication: "
            f"{total_communication_bytes / (1024**2):.4f} MB"
        )

        # Save latest global checkpoint.
        torch.save(
            model.state_dict(),
            checkpoint_dir / "global_model.pt"
        )

        # Save best validation checkpoint.
        if validation["accuracy"] > best_validation_accuracy:

            best_validation_accuracy = validation["accuracy"]

            torch.save(
                model.state_dict(),
                checkpoint_dir / "best_model.pt"
            )

        # Save periodic checkpoints.
        if round_number % 10 == 0 or round_number == num_rounds:

            torch.save(
                model.state_dict(),
                checkpoint_dir / f"round_{round_number:03d}.pt"
            )

        # Persist logs after each round.
        save_csv(
            log_dir / "round_metrics.csv",
            round_records
        )

        save_csv(
            log_dir / "client_metrics.csv",
            client_records
        )

        save_csv(
            communication_dir / "communication_metrics.csv",
            communication_records
        )

    total_training_time = (
        time.perf_counter() - start_training
    )

    # Final metadata.
    metadata = {

        "num_rounds": num_rounds,

        "num_clients": num_clients,

        "local_epochs": local_epochs,

        "learning_rate": learning_rate,

        "optimizer": optimizer_name,

        "weight_decay": weight_decay,

        "device": str(device),

        "model_parameters": model_parameters,

        "model_size_mb":
            model_size_bytes / (1024 ** 2),

        "total_training_time_seconds":
            total_training_time,

        "total_communication_mb":
            cumulative_communication_bytes / (1024 ** 2),

        "best_validation_accuracy":
            best_validation_accuracy

    }

    import json

    with open(
        log_dir / "experiment_metadata.json",
        "w"
    ) as file:

        json.dump(metadata, file, indent=4)

    print("\nFederated training completed.")

    print(
        f"Total training time: "
        f"{total_training_time:.2f} seconds"
    )

    print(
        f"Total communication: "
        f"{cumulative_communication_bytes / (1024**2):.4f} MB"
    )

    return {
        "model": model,
        "round_metrics": round_records,
        "client_metrics": client_records,
        "communication_metrics": communication_records,
        "metadata": metadata
    }
