###  common mlp model architecture for ECG heartbeat classification
import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    Multilayer Perceptron for ECG heartbeat classification.

    Input:  32 features
    Hidden: 64 neurons
    Output: 5 AAMI classes
    """

    def __init__(
        self,
        input_dim=32,
        hidden_dims=None,
        output_dim=5
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [64]

        layers = []
        previous_dim = input_dim

        for hidden_dim in hidden_dims:

            layers.append(
                nn.Linear(previous_dim, hidden_dim)
            )

            layers.append(
                nn.ReLU()
            )

            previous_dim = hidden_dim

        layers.append(
            nn.Linear(previous_dim, output_dim)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):

        return self.network(x)
