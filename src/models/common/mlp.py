###  common mlp model architecture for ECG heartbeat classification
import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    Multilayer Perceptron for ECG heartbeat classification.

    Input:  32 features
    Hidden: [32, 16] neurons (default)
    Output: 5 AAMI classes
    """

    def __init__(
        self,
        input_dim=32,
        hidden_dims=None,
        output_dim=5,
        dropout=0.0,
    ):
        super().__init__()

        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        if hidden_dims is None:
            hidden_dims = [32, 16]

        layers = []
        previous_dim = input_dim

        for hidden_dim in hidden_dims:

            layers.append(
                nn.Linear(previous_dim, hidden_dim)
            )

            layers.append(
                nn.ReLU()
            )

            layers.append(
                nn.Dropout(dropout)
            )

            previous_dim = hidden_dim

        layers.append(
            nn.Linear(previous_dim, output_dim)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):

        return self.network(x)
