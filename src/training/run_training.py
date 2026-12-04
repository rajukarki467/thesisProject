### implemeting the mai training runner 

import argparse
import random
import yaml
import numpy as np
import torch

from pathlib import Path

from src.models.common.model_factory import create_model

from src.training.dataset_loader import load_federated_data

from src.training.fedavg import run_fedavg


def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml(path):

    with open(path, "r") as file:

        return yaml.safe_load(file)


def deep_merge(base, override):

    result = dict(base)

    for key, value in override.items():

        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):

            result[key] = deep_merge(
                result[key],
                value
            )

        else:

            result[key] = value

    return result


def main():

    parser = argparse.ArgumentParser()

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
        default="cpu"
    )

    args = parser.parse_args()

    dataset = args.dataset

    alpha = args.alpha

    # Load configurations.
    base_config_path = (
        Path("configs/training") /
        f"{dataset}.yaml"
    )

    model_config_path = (
        Path("configs/training") /
        dataset /
        args.model_config
    )

    base_config = load_yaml(base_config_path)

    model_config = load_yaml(model_config_path)

    config = deep_merge(
        base_config,
        model_config
    )

    seed = config["experiment"]["seed"]

    set_seed(seed)

    # Configuration values.
    num_clients = config["experiment"]["num_clients"]

    num_rounds = config["experiment"]["num_rounds"]

    training_config = config["training"]

    # Device.
    device = args.device

    if device == "cuda" and not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA requested but unavailable."
        )

    # Load partitions.
    data = load_federated_data(
        dataset_name=dataset,
        alpha=alpha,
        num_clients=num_clients,
        batch_size=training_config["batch_size"]
    )

    clients = data["clients"]

    validation_loader = data["validation"]

    print("\nDataset:", dataset)

    print("Alpha:", alpha)

    print("Number of clients:", num_clients)

    print("Number of rounds:", num_rounds)

    print("\nClient sample counts:")

    for client_id, count in data["client_samples"].items():

        print(f"Client {client_id}: {count}")

    # Create model.
    model = create_model(
        config["model"]
    )

    # Output directory.
    model_name = config["model"]["name"].upper()

    algorithm = config["federated"]["algorithm"].upper()

    output_dir = (
        Path("results")
        / dataset
        / model_name
        / algorithm
        / f"alpha_{alpha}"
    )

    print("\nStarting federated training...")

    results = run_fedavg(
        model=model,
        clients=clients,
        validation_loader=validation_loader,
        num_rounds=num_rounds,
        learning_rate=training_config["learning_rate"],
        local_epochs=training_config["local_epochs"],
        optimizer_name=training_config["optimizer"],
        weight_decay=training_config.get("weight_decay", 0.0001),
        device=device,
        output_dir=output_dir
    )

    print("\nExperiment completed.")

    print("Output:", output_dir)

    print(
        "Best validation accuracy:",
        results["metadata"]["best_validation_accuracy"]
    )


if __name__ == "__main__":

    main()
