import torch
from torch import nn

from gcn_gru.config import GCNGRUConfig
from gcn_gru.layers import GraphConvGRUCell


class GCNGRUForecaster(nn.Module):

    def __init__(
        self,
        normalized_adjacency: torch.Tensor,
        input_size: int,
        hidden_size: int,
        forecast_horizon: int = 12,
        num_propagation_hops: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.register_buffer("normalized_adjacency", normalized_adjacency.float())
        self.hidden_size = hidden_size
        self.forecast_horizon = forecast_horizon
        self.recurrent_cell = GraphConvGRUCell(
            input_size, hidden_size, num_propagation_hops
        )
        self.dropout = nn.Dropout(dropout)
        self.output_head = nn.Linear(hidden_size, forecast_horizon)

    @classmethod
    def from_config(
        cls, config: GCNGRUConfig, normalized_adjacency: torch.Tensor
    ) -> "GCNGRUForecaster":
        return cls(
            normalized_adjacency=normalized_adjacency,
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            forecast_horizon=config.forecast_horizon,
            num_propagation_hops=config.num_propagation_hops,
            dropout=config.dropout,
        )

    def forward(self, history_inputs: torch.Tensor) -> torch.Tensor:

        # get batch size, history length, and number of sensors
        batch_size, history_length, num_sensors, _ = history_inputs.shape

        # initialize the hidden state with zeros
        hidden = history_inputs.new_zeros(batch_size, num_sensors, self.hidden_size)

        # process each history step through the GraphConvGRUCell
        for time_step in range(history_length):
            current_input = history_inputs[:, time_step, :, :]

            hidden = self.recurrent_cell(
                current_input, hidden, self.normalized_adjacency
            )

        # apply dropout to the final hidden state
        hidden = self.dropout(hidden)

        # generate predictions for all forecast steps
        predictions = self.output_head(hidden)

        # rearrange predictions to [B, T_out, N]
        predictions = predictions.permute(0, 2, 1)

        return predictions
