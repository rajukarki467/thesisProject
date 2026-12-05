## ### for  pantomkins model mlp common architecture architecture
from src.models.common.mlp import MLP


class PanTompkinsFMLP(MLP):

    def __init__(
        self,
        input_dim=32,
        hidden_dims=None,
        output_dim=5,
        dropout=0.0,
    ):

        super().__init__(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            output_dim=output_dim,
            dropout=dropout,
        )
