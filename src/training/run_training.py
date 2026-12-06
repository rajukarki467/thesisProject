
"""Main federated training runner supporting FedAvg and FedProx."""

import argparse
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

from src.models.common.device import resolve_device
from src.models.common.model_factory import create_model
from src.training.dataset_loader import load_federated_data
from src.training.fedavg import run_fedavg
from src.training.fedprox import run_fedprox
from src.utils.run_context import (
    VARIANT_INPUT_DIMS,
    check_overwrite_guard,
    clean_experiment_stale_files,
    format_cli_command,
    get_git_commit,
    get_run_paths,
    method_dir_name,
    sanitize_run_id,
    update_latest_run,
    utc_now_iso,
    validate_variant_and_dim,
    write_json,
    write_yaml,
)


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

@dataclass
class TrainingConfig:
    """Typed schema for the YAML `training` section."""

    optimizer: str = "adam"
    learning_rate: float = 0.001
    local_epochs: int = 3
    batch_size: int = 32
    dropout: float = 0.0
    weight_decay: float = 0.0001
    label_smoothing: float = 0.0
    grad_clip_norm: float | None = None
    class_weights: str | bool | None = "sqrt_inv"
    loss_type: str = "cross_entropy"
    focal_gamma: float = 2.0
    ignore_q_loss: bool = True
    lr_scheduler: dict | None = field(
        default_factory=lambda: {"type": "cosine", "min_lr": 5.0e-5}
    )
    early_stopping: dict | None = field(
        default_factory=lambda: {
            "enabled": True,
            "monitor": "val_macro_f1_nsv",
            "mode": "max",
            "patience": 15,
            "min_delta": 0.001,
        }
    )

    @classmethod
    def from_dict(cls, training: dict, exp: dict | None = None) -> "TrainingConfig":
        exp = exp or {}
        grad_clip = training.get("grad_clip_norm")
        if "lr_scheduler" in training:
            raw_sched = training["lr_scheduler"]
            if isinstance(raw_sched, dict):
                lr_scheduler = dict(raw_sched)
                if str(lr_scheduler.get("type", "")).lower() == "cosine":
                    lr_scheduler.setdefault("min_lr", 5.0e-5)
            else:
                lr_scheduler = raw_sched
        else:
            lr_scheduler = {"type": "cosine", "min_lr": 5.0e-5}

        if "early_stopping" in training:
            raw_es = training["early_stopping"]
            if isinstance(raw_es, dict):
                early_stopping = dict(raw_es)
                early_stopping.setdefault("patience", 15)
            else:
                early_stopping = raw_es
        else:
            early_stopping = {
                "enabled": True,
                "monitor": "val_macro_f1_nsv",
                "mode": "max",
                "patience": 15,
                "min_delta": 0.001,
            }

        return cls(
            optimizer=str(training["optimizer"]),
            learning_rate=float(training["learning_rate"]),
            local_epochs=int(training.get("local_epochs", exp.get("local_epochs", 3))),
            batch_size=int(training.get("batch_size", exp.get("batch_size", 32))),
            dropout=float(training.get("dropout", 0.0)),
            weight_decay=float(training.get("weight_decay", 0.0001)),
            label_smoothing=float(training.get("label_smoothing", 0.0)),
            grad_clip_norm=float(grad_clip) if grad_clip is not None else None,
            class_weights=training.get("class_weights", "sqrt_inv"),
            loss_type=str(training.get("loss_type", "cross_entropy")),
            focal_gamma=float(training.get("focal_gamma", 2.0)),
            ignore_q_loss=bool(training.get("ignore_q_loss", True)),
            lr_scheduler=lr_scheduler,
            early_stopping=early_stopping,
        )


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

    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Do not load or evaluate test.npz (use during validation-only tuning)."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed override."
    )

    parser.add_argument(
        "--num-rounds",
        type=int,
        default=None,
        help="Optional communication rounds override (e.g., 2 for smoke tests)."
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory override."
    )

    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional RUN_ID for runs/<RUN_ID>/ isolation (or set RUN_ID env var). "
             "If omitted, saves directly under results/<variant>/<dataset>/<method>/alpha_<alpha>/."
    )

    parser.add_argument(
        "--run-label",
        default=None,
        help="Optional label appended when auto-generating RUN_ID."
    )

    parser.add_argument(
        "--variant",
        default=None,
        choices=sorted(VARIANT_INPUT_DIMS),
        help="Feature variant (A_32, B_34, C_130). Defaults to variant matching config input_dim."
    )

    parser.add_argument(
        "--partitions-dir",
        default=None,
        help="Optional explicit partitions directory (containing <dataset>/alpha_<alpha>/). "
             "Defaults to runs/<RUN_ID>/partitions/<variant>."
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing outputs in the target experiment directory."
    )

    args = parser.parse_args()

    start_time = utc_now_iso()
    dataset = args.dataset
    alpha = args.alpha
    device = resolve_device(args.device)

    project_root = Path(__file__).resolve().parents[2]
    raw_run_id = args.run_id or os.environ.get("RUN_ID", "").strip() or None
    run_id = sanitize_run_id(raw_run_id) if raw_run_id else None
    run_paths = get_run_paths(project_root, run_id, create=True) if run_id else None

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
    data_cfg = config.get("data", {})
    training_cfg = TrainingConfig.from_dict(training, exp=exp)

    input_dim = int(model_cfg["input_dim"])
    if "input_dim" in data_cfg and int(data_cfg["input_dim"]) != input_dim:
        raise ValueError(
            f"Config mismatch: data.input_dim={data_cfg['input_dim']} != model.input_dim={input_dim}."
        )
    variant = validate_variant_and_dim(args.variant, input_dim)

    seed = int(args.seed if args.seed is not None else exp["seed"])
    set_seed(seed)

    num_clients = exp["num_clients"]
    num_rounds = int(args.num_rounds if args.num_rounds is not None else exp.get("num_rounds", 10))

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

    print(f"RUN_ID               : {run_id or 'results'}")
    print(f"Feature Variant      : {variant} (input_dim={input_dim})")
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

    dropout = float(model_cfg.get("dropout", training_cfg.dropout))
    early_stopping_cfg = training_cfg.early_stopping or {}

    print(f"Input Dimension      : {model_cfg['input_dim']}")
    print(f"Hidden Dimensions    : {model_cfg['hidden_dims']}")
    print(f"Output Classes       : {model_cfg['output_dim']}")
    print(f"Dropout              : {dropout}")

    print("\nLocal Training Configuration")
    print("-" * 75)

    print(f"Optimizer            : {training_cfg.optimizer}")
    print(f"Learning Rate        : {training_cfg.learning_rate}")
    print(f"Local Epochs         : {training_cfg.local_epochs}")
    batch_size = training_cfg.batch_size
    print(f"Batch Size           : {batch_size}")
    print(f"Weight Decay         : {training_cfg.weight_decay}")
    print(f"Label Smoothing      : {training_cfg.label_smoothing}")
    print(f"Grad Clip Norm       : {training_cfg.grad_clip_norm}")
    print(f"Class Weights        : {training_cfg.class_weights}")
    print(f"LR Scheduler         : {training_cfg.lr_scheduler}")
    print(
        f"Early Stopping       : "
        f"{'enabled' if early_stopping_cfg.get('enabled') else 'disabled'}"
        f" (monitor={early_stopping_cfg.get('monitor', 'val_accuracy')}, "
        f"patience={early_stopping_cfg.get('patience', 15)})"
    )

    # --------------------------------------------------
    # 9. Output directory & overwrite protection (before loading/training)
    # --------------------------------------------------

    model_name = model_cfg["name"].upper()
    method_name = method_dir_name(model_name, algorithm)

    if args.output_dir:
        output_dir = Path(args.output_dir)
        exp_label = f"Experiment {output_dir}"
    elif run_paths is not None:
        output_dir = (
            run_paths["results_dir"]
            / variant
            / dataset
            / method_name
            / f"alpha_{alpha}"
            / f"seed_{seed}"
        )
        exp_label = f"Experiment {variant}/{dataset}/{method_name}/alpha_{alpha}/seed_{seed}"
    else:
        output_dir = (
            project_root
            / "results"
            / variant
            / dataset
            / method_name
            / f"alpha_{alpha}"
        )
        exp_label = f"Experiment {variant}/{dataset}/{method_name}/alpha_{alpha}"

    check_overwrite_guard(
        target_dir=output_dir,
        overwrite=args.overwrite,
        label=exp_label,
    )
    if args.overwrite and output_dir.exists():
        clean_experiment_stale_files(output_dir)

    if args.partitions_dir:
        partitions_root = Path(args.partitions_dir)
        if not partitions_root.is_absolute():
            partitions_root = project_root / partitions_root
    elif run_paths is not None:
        partitions_root = run_paths["partitions_dir"] / variant
        if not (partitions_root / dataset).is_dir():
            alt_root = run_paths["partitions_dir"]
            default_var_root = project_root / "data" / "partitions_variants" / variant
            if (alt_root / dataset).is_dir():
                partitions_root = alt_root
            elif (default_var_root / dataset).is_dir():
                partitions_root = default_var_root
            else:
                raise FileNotFoundError(
                    f"Partitions not found in run folder: {partitions_root / dataset}. "
                    f"Run partitioning with --run-id {run_id} --variant {variant}, "
                    f"or pass --partitions-dir data/partitions_variants/{variant}."
                )
    else:
        partitions_root = project_root / "data" / "partitions_variants" / variant
        if not (partitions_root / dataset).is_dir():
            raise FileNotFoundError(
                f"Partitions not found at {partitions_root / dataset}. "
                f"Generate partitions first or pass --partitions-dir."
            )

    print("\nLoading Federated Dataset...", flush=True)
    print(f"Partitions Source    : {partitions_root}")

    data = load_federated_data(
        dataset_name=dataset,
        alpha=alpha,
        num_clients=num_clients,
        batch_size=batch_size,
        pin_memory=device.startswith("cuda"),
        include_test=not args.skip_test,
        partitions_dir=partitions_root,
        expected_input_dim=input_dim,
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

    print("\nOutput Directory")
    print("-" * 75)
    print(output_dir)

    resolved_config = dict(config)
    resolved_config.setdefault("experiment", {})
    resolved_config["experiment"] = {
        **resolved_config["experiment"],
        "run_id": run_id or "results",
        "feature_variant": variant,
        "seed": seed,
        "num_rounds": num_rounds,
    }
    git_info = get_git_commit(project_root)
    cli_command = format_cli_command()
    write_yaml(output_dir / "logs" / "resolved_config.yaml", resolved_config)

    run_metadata = {
        "run_id": run_id or "results",
        "feature_variant": variant,
        "dataset": dataset,
        "model_name": model_name,
        "method": method_name,
        "alpha": float(alpha),
        "seed": seed,
        "start_time_utc": start_time,
        "command": cli_command,
        "git": git_info,
        "partitions_dir": data["partitions_dir"],
        "input_dim": input_dim,
        "resolved_config": resolved_config,
    }

    # --------------------------------------------------
    # 12. Common training arguments
    # --------------------------------------------------

    common = {
        "model": model,
        "clients": clients,
        "validation_loader": validation_loader,
        "num_rounds": num_rounds,
        "learning_rate": training_cfg.learning_rate,
        "local_epochs": training_cfg.local_epochs,
        "optimizer_name": training_cfg.optimizer,
        "weight_decay": training_cfg.weight_decay,
        "device": device,
        "output_dir": output_dir,
        "test_loader": test_loader,
        "comm_config": config.get("communication"),
        "monitoring_config": config.get("monitoring"),
        "early_stopping_config": training_cfg.early_stopping,
        "label_smoothing": training_cfg.label_smoothing,
        "grad_clip_norm": training_cfg.grad_clip_norm,
        "class_weights": training_cfg.class_weights,
        "lr_scheduler_config": training_cfg.lr_scheduler,
        "num_classes": int(model_cfg["output_dim"]),
        "loss_type": training_cfg.loss_type,
        "focal_gamma": training_cfg.focal_gamma,
        "ignore_q_loss": training_cfg.ignore_q_loss,
        "run_metadata": run_metadata,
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

    print(f"RUN_ID               : {run_id or 'results'}")
    print(f"Feature Variant      : {variant} (input_dim={input_dim})")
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
        generate_all_comparisons(project_root, run_id=run_id)

    manifest_path = (
        run_paths["logs_dir"] / f"train_{variant}_{dataset}_{method_name}_a{alpha}_s{seed}.json"
        if run_paths is not None
        else output_dir / "logs" / "run_manifest.json"
    )
    write_json(
        manifest_path,
        {
            "stage": "training",
            "run_id": run_id or "results",
            "feature_variant": variant,
            "dataset": dataset,
            "method": method_name,
            "alpha": float(alpha),
            "seed": seed,
            "start_time_utc": start_time,
            "completed_time_utc": utc_now_iso(),
            "command": cli_command,
            "git": git_info,
            "partitions_dir": data["partitions_dir"],
            "output_dir": str(output_dir),
        },
    )
    if run_id is not None:
        update_latest_run(project_root, run_id)

    print("=" * 75)


if __name__ == "__main__":
    main()
