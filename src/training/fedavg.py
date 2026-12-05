"""FedAvg training entrypoint delegating to the unified FederatedServer."""

from src.training.server import (
    count_parameters,
    evaluate_model as evaluate_validation,
    run_federated_training,
    serialized_model_size,
    write_csv as save_csv,
)


def run_fedavg(
    model,
    clients,
    validation_loader,
    num_rounds=50,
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
    num_classes=5,
):
    """Run synchronous Federated Averaging (FedAvg) via `FederatedServer`."""
    return run_federated_training(
        model=model,
        clients=clients,
        validation_loader=validation_loader,
        algorithm="fedavg",
        proximal_mu=0.0,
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
    )
