import torch
from torch import nn


class GraphConvolution(nn.Module):
    def __init__(
        self, in_features: int, out_features: int, num_propagation_hops: int = 1
    ):
        super().__init__()
        if num_propagation_hops < 1:
            raise ValueError("num_propagation_hops must be at least 1")
        self.in_features = in_features
        self.out_features = out_features
        self.num_propagation_hops = num_propagation_hops
        # hop_weights[k] is W_k. Shape [K + 1, F_in, F_out].
        self.hop_weights = nn.Parameter(
            torch.empty(num_propagation_hops + 1, in_features, out_features)
        )
        self.bias = nn.Parameter(torch.zeros(out_features))
        for hop_weight in self.hop_weights:
            nn.init.xavier_uniform_(hop_weight)

    def forward(
        self, node_features: torch.Tensor, normalized_adjacency: torch.Tensor
    ) -> torch.Tensor:

        # get the hop-0 weight matrix
        hop_zero_weights = self.hop_weights[0]

        # apply the weights to node features
        output = node_features @ hop_zero_weights

        # initialize propagated features
        propagated = node_features

        # propagate through neighboring sensors
        for hop in range(1, self.num_propagation_hops + 1):

            # mix information from neighboring sensors
            propagated = normalized_adjacency @ propagated

            # get the learned weight matrix for this hop
            hop_weights = self.hop_weights[hop]

            # Add this hop's contribution to the output
            output = output + (propagated @ hop_weights)

        # add bias
        output = output + self.bias

        return output


class GraphConvGRUCell(nn.Module):
    def __init__(
        self, input_size: int, hidden_size: int, num_propagation_hops: int = 1
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        combined_size = input_size + hidden_size
        self.gate_graph_conv = GraphConvolution(
            combined_size, 2 * hidden_size, num_propagation_hops
        )
        self.candidate_graph_conv = GraphConvolution(
            combined_size, hidden_size, num_propagation_hops
        )
        nn.init.constant_(self.gate_graph_conv.bias, 1.0)

    def forward(
        self,
        step_input: torch.Tensor,
        previous_hidden: torch.Tensor,
        normalized_adjacency: torch.Tensor,
    ) -> torch.Tensor:

        # combine current input with previous hidden state
        combined_input = torch.cat([step_input, previous_hidden], dim=-1)

        # compute reset and update gates using graph convolution
        gates = torch.sigmoid(
            self.gate_graph_conv(combined_input, normalized_adjacency)
        )

        # split into reset gate and update gate
        reset_gate, update_gate = torch.split(gates, self.hidden_size, dim=-1)

        # apply reset gate to previous hidden state
        reset_hidden = reset_gate * previous_hidden

        # combine current input with reset hidden state
        candidate_input = torch.cat([step_input, reset_hidden], dim=-1)

        # compute candidate hidden state
        candidate_hidden = torch.tanh(
            self.candidate_graph_conv(candidate_input, normalized_adjacency)
        )

        # calculate new hidden state
        new_hidden = (
            update_gate * previous_hidden + (1 - update_gate) * candidate_hidden
        )

        return new_hidden
