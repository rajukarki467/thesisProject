## the fastkan  architecture 
import torch
import torch.nn as nn
import torch.nn.functional as F


class FastKANLayer(nn.Module):

    def __init__(
        self,
        input_dim,
        output_dim,
        grid_size=5,
        grid_min=-2.0,
        grid_max=2.0
    ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        self.register_buffer(
            "centers",
            torch.linspace(grid_min, grid_max, grid_size)
        )

        self.log_inv_width = nn.Parameter(
            torch.zeros(input_dim, grid_size)
        )

        self.rbf_weight = nn.Parameter(
            torch.empty(input_dim, grid_size, output_dim)
        )

        self.base_linear = nn.Linear(input_dim, output_dim)
        self.norm = nn.LayerNorm(input_dim)

        nn.init.xavier_uniform_(self.rbf_weight)

    def forward(self, x):

        x = self.norm(x)

        delta = x.unsqueeze(-1) - self.centers

        inv_width = torch.exp(
            self.log_inv_width
        ).clamp(0.1, 10.0)

        basis = torch.exp(
            -((delta * inv_width) ** 2)
        )

        rbf_output = torch.einsum(
            "...ig,igo->...o",
            basis,
            self.rbf_weight
        )

        base_output = F.silu(
            self.base_linear(x)
        )

        return base_output + rbf_output


class FastKAN(nn.Module):

    def __init__(
        self,
        input_dim=32,
        hidden_dims=None,
        output_dim=5,
        grid_size=5,
        grid_range=(-2.0, 2.0),
        dropout=0.0,
    ):
        super().__init__()

        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        grid_min, grid_max = float(grid_range[0]), float(grid_range[1])
        if grid_max <= grid_min:
            raise ValueError("grid_range maximum must exceed minimum.")

        hidden_dims = hidden_dims or [16,8]

        dimensions = [
            input_dim,
            *hidden_dims
        ]

        layers = []

        for in_dim, out_dim in zip(
            dimensions[:-1],
            dimensions[1:]
        ):

            layers.append(
                FastKANLayer(
                    in_dim,
                    out_dim,
                    grid_size=grid_size,
                    grid_min=grid_min,
                    grid_max=grid_max,
                )
            )

        self.feature_extractor = nn.Sequential(
            *layers
        )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            dimensions[-1],
            output_dim
        )

    def forward(self, x):

        if x.ndim != 2:
            raise ValueError(
                f"Expected (batch, features), got {x.shape}"
            )

        for layer in self.feature_extractor:
            x = self.dropout(layer(x))

        return self.classifier(x)