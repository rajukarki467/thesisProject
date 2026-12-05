## Architecture: EfficientKan

##----------------------------------------------------
## This implements a spline-based KAN layer using B-spline basis functions, with a SiLU base transformation and trainable spline coefficients.
##----------------------------------------------

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EfficientKANLinear(nn.Module):
    """
    EfficientKAN linear layer.

    Combines:
      1. A base linear transformation with SiLU activation.
      2. A trainable B-spline transformation.

    Parameters
    ----------
    in_features : int
        Number of input features.

    out_features : int
        Number of output features.

    grid_size : int
        Number of intervals in the spline grid.

    spline_order : int
        Degree of the B-spline basis.

    grid_range : list or tuple
        Minimum and maximum values of the initial grid.
    """

    def __init__(
        self,
        in_features,
        out_features,
        grid_size=5,
        spline_order=3,
        grid_range=(-5, 5)
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        grid_min, grid_max = grid_range

        if grid_max <= grid_min:
            raise ValueError("grid_range maximum must exceed minimum.")

        if grid_size < 1 or spline_order < 0:
            raise ValueError("Invalid grid_size or spline_order.")

        # Uniform grid with additional points for spline boundaries.
        h = (grid_max - grid_min) / grid_size

        grid = (
            torch.arange(
                -spline_order,
                grid_size + spline_order + 1,
                dtype=torch.float32
            ) * h + grid_min
        )

        grid = grid.expand(in_features, -1).contiguous()

        self.register_buffer("grid", grid)

        # Number of spline coefficients per input feature.
        self.num_basis = grid_size + spline_order

        # Base linear transformation parameters.
        self.base_weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )

        self.base_bias = nn.Parameter(
            torch.empty(out_features)
        )

        # Spline transformation parameters.
        self.spline_weight = nn.Parameter(
            torch.empty(
                out_features,
                in_features,
                self.num_basis
            )
        )

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(
            self.base_weight,
            a=math.sqrt(5)
        )

        fan_in = self.in_features

        bound = 1 / math.sqrt(fan_in)

        nn.init.uniform_(
            self.base_bias,
            -bound,
            bound
        )

        # Small initial spline coefficients.
        nn.init.normal_(
            self.spline_weight,
            mean=0.0,
            std=0.01
        )

    def b_spline_basis(self, x):
        """
        Calculate B-spline basis functions.

        Parameters
        ----------
        x : torch.Tensor
            Shape: (batch_size, in_features)

        Returns
        -------
        torch.Tensor
            Shape: (batch_size, in_features, num_basis)
        """

        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(
                f"Expected input shape (batch, {self.in_features}), "
                f"received {tuple(x.shape)}"
            )

        # Shape: (batch, in_features, grid_points - 1)
        x = x.unsqueeze(-1)

        grid = self.grid

        bases = (
            (x >= grid[:, :-1])
            & (x < grid[:, 1:])
        ).to(x.dtype)

        # Cox-de Boor recursion.
        for order in range(1, self.spline_order + 1):

            left_denominator = (
                grid[:, order:-1]
                - grid[:, :-(order + 1)]
            )

            right_denominator = (
                grid[:, order + 1:]
                - grid[:, 1:-order]
            )

            left = (
                (x - grid[:, :-(order + 1)])
                / left_denominator
            ) * bases[:, :, :-1]

            right = (
                (grid[:, order + 1:] - x)
                / right_denominator
            ) * bases[:, :, 1:]

            bases = left + right

        return bases.contiguous()

    def forward(self, x):
        """
        Forward pass.

        Output = Base transformation + Spline transformation.
        """

        original_shape = x.shape

        x = x.reshape(-1, self.in_features)

        # Base transformation.
        base_output = F.linear(
            F.silu(x),
            self.base_weight,
            self.base_bias
        )

        # Spline basis.
        basis = self.b_spline_basis(x)

        # Flatten spline coefficients.
        spline_weight = self.spline_weight.reshape(
            self.out_features,
            -1
        )

        spline_output = F.linear(
            basis.reshape(x.shape[0], -1),
            spline_weight
        )

        output = base_output + spline_output

        return output.reshape(
            *original_shape[:-1],
            self.out_features
        )


class EfficientKAN(nn.Module):
    """
    EfficientKAN neural network.

    Example:
        EfficientKAN(
            input_dim=32,
            hidden_dims=[16,8],
            output_dim=5
        )
    """

    def __init__(
        self,
        input_dim=32,
        hidden_dims=None,
        output_dim=5,
        grid_size=5,
        spline_order=3,
        grid_range=(-5, 5),
        dropout=0.0,
    ):
        super().__init__()

        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        if hidden_dims is None:
            hidden_dims = [32, 16]

        dimensions = [
            input_dim,
            *hidden_dims,
            output_dim
        ]

        layers = []

        for i in range(len(dimensions) - 1):

            layers.append(
                EfficientKANLinear(
                    in_features=dimensions[i],
                    out_features=dimensions[i + 1],
                    grid_size=grid_size,
                    spline_order=spline_order,
                    grid_range=grid_range
                )
            )

        self.layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        for idx, layer in enumerate(self.layers):
            x = layer(x)
            if idx < len(self.layers) - 1:
                x = self.dropout(x)

        # Return logits; CrossEntropyLoss expects unnormalized logits.
        return x
