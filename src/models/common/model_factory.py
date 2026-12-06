from src.models.common.device import resolve_device
from src.models.common.mlp import MLP


def create_model(config, device=None, dropout=None):

    name = config["name"].lower()

    input_dim = config.get("input_dim", 32)
    hidden_dimsmlp = config.get("hidden_dims", [32, 16])
    hidden_dimskan = config.get("hidden_dims", [16, 8])
    output_dim = config.get("output_dim", 5)
    dropout_rate = float(config.get("dropout", 0.0) if dropout is None else dropout)

    if name in ["fmlp", "mlp"]:

        model = MLP(
            input_dim=input_dim,
            hidden_dims=hidden_dimsmlp,
            output_dim=output_dim,
            dropout=dropout_rate,
        )

    elif name == "fastkan":

        from src.models.common.fastkan import FastKAN

        model = FastKAN(
            input_dim=input_dim,
            hidden_dims=hidden_dimskan,
            output_dim=output_dim,
            grid_size=config.get("grid_size", 5),
            grid_range=config.get("grid_range", [-2.0, 2.0]),
            dropout=dropout_rate,
        )

    elif name == "efficientkan":

        from src.models.common.efficientkan import EfficientKAN

        model = EfficientKAN(
            input_dim=input_dim,
            hidden_dims=hidden_dimskan,
            output_dim=output_dim,
            grid_size=config.get("grid_size", 5),
            spline_order=config.get("spline_order", 3),
            grid_range=config.get("grid_range", [-5, 5]),
            dropout=dropout_rate,
        )

    else:

        raise ValueError(
            f"Unknown model architecture: {name}"
        )

    if device is not None:
        model = model.to(resolve_device(device))

    return model