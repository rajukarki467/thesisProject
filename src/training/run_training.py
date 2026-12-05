
"""Main federated training runner supporting FedAvg and FedProx."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from src.models.common.device import resolve_device
from src.models.common.model_factory import create_model
from src.training.dataset_loader import load_federated_data
from src.training.fedavg import run_fedavg
from src.training.fedprox import run_fedprox


# --------------------------------------------------
# 1. Set random seeds
# --------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# 2. Load YAML configuration
# --------------------------------------------------

def load_yaml(path):
    with open(path, "r") as file:
        return yaml.safe_load(file)


# --------------------------------------------------
# 3. Merge configurations
# --------------------------------------------------

def deep_merge(base, override):
    result = dict(base)

    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value

    return result


# --------------------------------------------------
# 4. Main training runner
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Federated ECG Classification Training"
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=["standard", "pantomkins"]
    )

    parser.add_argument(
        "--alpha",
        type=float,
        required=True,
        choices=[0.1, 0.5, 1.0]
    )

    parser.add_argument(
        "--model-config",
        default="fmlp.yaml"
    )

    parser.add_argument(
        "--device",
        default="auto",
        help="Target compute device: auto (GPU if available, else CPU), cpu, or cuda (default: auto)."
    )

    parser.add_argument(
        "--skip-global-plots",
        action="store_true",
        help="Skip refreshing results/final_evaluation/ after this run."
    )

    args = parser.parse_args()

    dataset = args.dataset
    alpha = args.alpha
    device = resolve_device(args.device)

    # --------------------------------------------------
    # 5. Project paths
    # --------------------------------------------------

    project_root = Path(__file__).resolve().parents[2]

    base_config_path = (
        project_root
        / "configs"
        / "training"
        / f"{dataset}.yaml"
    )

    model_config_path = (
        project_root
        / "configs"
        / "training"
        / dataset
        / args.model_config
    )

    if not base_config_path.is_file():
        raise FileNotFoundError(base_config_path)

    if not model_config_path.is_file():
        raise FileNotFoundError(model_config_path)

    # --------------------------------------------------
    # 6. Load configurations
    # --------------------------------------------------

    base_config = load_yaml(base_config_path)
    model_config = load_yaml(model_config_path)

    config = deep_merge(base_config, model_config)

    exp = config["experiment"]
    training = config["training"]
    fed = config["federated"]
    model_cfg = config["model"]

    seed = exp["seed"]
    set_seed(seed)

    num_clients = exp["num_clients"]
    num_rounds = exp["num_rounds"]

    algorithm = str(
        fed.get("algorithm", "fedavg")
    ).lower()

    proximal_mu = float(
        fed.get("proximal_mu", 0.0)
    )

    # --------------------------------------------------
    # 7. Validate configuration
    # --------------------------------------------------

    if algorithm not in ["fedavg", "fedprox"]:
        raise ValueError(
            f"Unsupported algorithm: {algorithm}"
        )

    if algorithm == "fedprox" and proximal_mu <= 0:
        raise ValueError(
            "FedProx requires proximal_mu > 0."
        )

    if algorithm == "fedavg" and proximal_mu != 0:
        raise ValueError(
            "FedAvg requires proximal_mu = 0.0."
        )

    # --------------------------------------------------
    # 8. Display experiment configuration
    # --------------------------------------------------

    print("\n" + "=" * 75, flush=True)
    print("FEDERATED ECG CLASSIFICATION", flush=True)
    print("=" * 75, flush=True)

    print("\nExperiment Configuration")
    print("-" * 75)

    print(f"Dataset              : {dataset}")
    print(f"Model                : {model_cfg['name']}")
    print(f"Algorithm            : {algorithm.upper()}")
    print(f"Dirichlet Alpha      : {alpha}")
    print(f"Random Seed          : {seed}")
    print(f"Number of Clients    : {num_clients}")
    print(f"Communication Rounds : {num_rounds}")
    print(f"Device               : {device}")

    if algorithm == "fedprox":
        print(f"Proximal Mu          : {proximal_mu}")

    print("\nModel Configuration")
    print("-" * 75)

    dropout = float(model_cfg.get("dropout", training.get("dropout", 0.0)))
    early_stopping_cfg = training.get("early_stopping") or {}

    print(f"Input Dimension      : {model_cfg['input_dim']}")
    print(f"Hidden Dimensions    : {model_cfg['hidden_dims']}")
    print(f"Output Classes       : {model_cfg['output_dim']}")
    print(f"Dropout              : {dropout}")

    print("\nLocal Training Configuration")
    print("-" * 75)

    print(f"Optimizer            : {training['optimizer']}")
    print(f"Learning Rate        : {training['learning_rate']}")
    print(
        f"Local Epochs         : "
        f"{training.get('local_epochs', exp.get('local_epochs', 3))}"
    )
    batch_size = training.get("batch_size", exp.get("batch_size", 32))
    print(f"Batch Size           : {batch_size}")
    print(f"Weight Decay         : {training.get('weight_decay', 0.0001)}")
    print(
        f"Early Stopping       : "
        f"{'enabled' if early_stopping_cfg.get('enabled') else 'disabled'}"
        f" (monitor={early_stopping_cfg.get('monitor', 'val_accuracy')}, "
        f"patience={early_stopping_cfg.get('patience', 5)})"
    )

    # --------------------------------------------------
    # 9. Load federated data
    # --------------------------------------------------

    print("\nLoading Federated Dataset...", flush=True)

    data = load_federated_data(
        dataset_name=dataset,
        alpha=alpha,
        num_clients=num_clients,
        batch_size=batch_size,
        pin_memory=device.startswith("cuda"),
    )

    clients = data["clients"]
    validation_loader = data["validation"]
    test_loader = data.get("test")

    print("\nClient Sample Distribution")
    print("-" * 75)

    for client_id, count in data["client_samples"].items():
        print(f"Client {client_id}: {count:,} samples")

    total_samples = sum(data["client_samples"].values())

    print("-" * 75)
    print(f"Total Client Samples: {total_samples:,}")

    # --------------------------------------------------
    # 10. Initialize global model
    # --------------------------------------------------

    print("\nInitializing Global Model...", flush=True)

    model = create_model(model_cfg, device=device, dropout=dropout)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Model Architecture   : {model_cfg['name']}")
    print(f"Total Parameters     : {total_parameters:,}")

    # --------------------------------------------------
    # 11. Output directory
    # --------------------------------------------------

    model_name = model_cfg["name"].upper()

    output_dir = (
        project_root
        / "results"
        / dataset
        / model_name
        / algorithm.upper()
        / f"alpha_{alpha}"
    )

    print("\nOutput Directory")
    print("-" * 75)
    print(output_dir)

    # --------------------------------------------------
    # 12. Common training arguments
    # --------------------------------------------------

    common = {
        "model": model,
        "clients": clients,
        "validation_loader": validation_loader,
        "num_rounds": num_rounds,
        "learning_rate": training["learning_rate"],
        "local_epochs": training.get(
            "local_epochs",
            exp.get("local_epochs", 3)
        ),
        "optimizer_name": training["optimizer"],
        "weight_decay": training.get("weight_decay", 0.0001),
        "device": device,
        "output_dir": output_dir,
        "test_loader": test_loader,
        "comm_config": config.get("communication"),
        "monitoring_config": config.get("monitoring"),
        "early_stopping_config": training.get("early_stopping"),
    }

    # --------------------------------------------------
    # 13. Start federated training
    # --------------------------------------------------

    print("\n" + "=" * 75, flush=True)
    print(f"STARTING {algorithm.upper()} TRAINING", flush=True)
    print("=" * 75, flush=True)

    if algorithm == "fedprox":

        results = run_fedprox(
            **common,
            proximal_mu=proximal_mu,
        )

    else:

        results = run_fedavg(**common)

    # --------------------------------------------------
    # 14. Final results
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("FEDERATED TRAINING COMPLETED")
    print("=" * 75)

    metadata = results["metadata"]

    print("\nExperiment Summary")
    print("-" * 75)

    print(f"Dataset              : {dataset}")
    print(f"Model                : {model_name}")
    print(f"Algorithm            : {algorithm.upper()}")
    print(f"Alpha                : {alpha}")
    print(f"Communication Rounds : {num_rounds}")

    if algorithm == "fedprox":
        print(f"Proximal Mu          : {proximal_mu}")

    print("\nTraining Results")
    print("-" * 75)

    print(
        f"Best Validation Accuracy : "
        f"{metadata['best_validation_accuracy']:.4f} "
        f"(Round {metadata.get('best_round')})"
    )
    print(
        f"Best Validation Loss     : "
        f"{metadata['best_validation_loss']:.4f}"
    )
    print(
        f"Total Communication (MB) : "
        f"{metadata['total_communication_mb']:.4f}"
    )
    print(
        f"Mean Client Power (W)    : "
        f"{metadata['mean_client_power_watts']:.2f}"
    )
    print(
        f"Total Sim Energy (J)     : "
        f"{metadata['total_energy_joules']:.2f}"
    )
    print(
        f"Inference Latency (ms)   : "
        f"{metadata['inference_latency_ms']:.4f}"
    )
    if metadata.get("test_metrics"):
        tm = metadata["test_metrics"]
        print(
            f"Test Loss / Accuracy     : "
            f"{tm['loss']:.4f} / {tm['accuracy']:.4f}"
        )
    if metadata.get("f1_macro") is not None:
        print(
            f"Macro / Weighted F1      : "
            f"{metadata['f1_macro']:.4f} / {metadata['f1_weighted']:.4f} "
            f"({metadata.get('confusion_matrix_split', 'eval')})"
        )

    print("\nSaved Results")
    print("-" * 75)
    print(f"Output Directory: {output_dir}")
    print(f"Confusion Matrix: {output_dir / 'logs' / 'confusion_matrix.csv'}")
    print(f"CM Plot         : {output_dir / 'plots' / 'confusion_matrix.png'}")
    print(f"Plots Directory : {output_dir / 'plots'}")

    if not args.skip_global_plots:
        from src.training.visualizer import generate_all_comparisons
        generate_all_comparisons(project_root)

    print("=" * 75)


if __name__ == "__main__":
    main()
