"""FedProx training entrypoint delegating to the unified FederatedServer."""

from src.training.server import (
    evaluate_model,
    run_federated_training,
    write_csv,
)


def run_fedprox(
    model,
    clients,
    validation_loader,
    num_rounds,
    learning_rate=0.001,
    local_epochs=3,
    optimizer_name="adam",
    weight_decay=0.0001,
    device="auto",
    output_dir="results",
    proximal_mu=0.01,
    test_loader=None,
    comm_config=None,
    monitoring_config=None,
    early_stopping_config=None,
):
    """Run synchronous FedProx training via `FederatedServer`."""
    return run_federated_training(
        model=model,
        clients=clients,
        validation_loader=validation_loader,
        algorithm="fedprox",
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
    )
