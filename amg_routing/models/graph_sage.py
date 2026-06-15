import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from amg_routing.initialization import init_output_linear, normalize_output_init_mode
from amg_routing.models.graph_policy import GraphPolicyTrainingMixin, GraphReplayBuffer
from amg_routing.regularization import normalize_regularization_mode


class DenseSageLayer(nn.Module):
    """GraphSAGE layer for fixed-size dense local routing graphs."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.neighbor_linear = nn.Linear(in_dim, out_dim, bias=True)
        self.self_linear = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x, adjacency):
        incoming = adjacency.transpose(1, 2)
        neighbor_sum = torch.bmm(incoming, x)
        return self.neighbor_linear(neighbor_sum) + self.self_linear(x)


class GraphSageBackbone(nn.Module):
    def __init__(
        self,
        state_dim,
        action_dim,
        num_hidden_1=256,
        num_hidden_2=256,
        output_init="small",
        output_init_std=0.01,
    ):
        super().__init__()
        self.action_dim = int(action_dim)
        self.conv1 = DenseSageLayer(state_dim, num_hidden_1)
        self.conv2 = DenseSageLayer(num_hidden_1, num_hidden_2)
        self.conv3 = DenseSageLayer(num_hidden_2, 1)
        init_output_linear(self.conv3.neighbor_linear, output_init, output_init_std)
        init_output_linear(self.conv3.self_linear, output_init, output_init_std)

    def forward(self, x, adjacency):
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if adjacency.dim() == 2:
            adjacency = adjacency.unsqueeze(0)
        adjacency = adjacency.to(dtype=x.dtype)

        x = F.relu(self.conv1(x, adjacency))
        x = F.relu(self.conv2(x, adjacency))
        q_values = self.conv3(x, adjacency).squeeze(-1)
        return q_values[:, : self.action_dim]


class GraphSageQNetwork(GraphPolicyTrainingMixin):
    def __init__(
        self,
        state_dim,
        action_dim,
        gamma,
        start_epsilon,
        end_epsilon,
        device,
        batch_size,
        tau=0.001,
        learning_rate=1e-3,
        num_hidden_1=256,
        num_hidden_2=256,
        regularization="none",
        regularization_coef=0.0,
        weight_decay=1e-3,
        output_init="small",
        output_init_std=0.01,
    ):
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.num_hidden_1 = int(num_hidden_1)
        self.num_hidden_2 = int(num_hidden_2)
        self.regularization = normalize_regularization_mode(regularization)
        self.regularization_coef = float(regularization_coef)
        self.weight_decay = float(weight_decay)
        self.learning_rate = float(learning_rate)
        self.output_init = normalize_output_init_mode(output_init)
        self.output_init_std = float(output_init_std)
        self.batch_size = int(batch_size)
        self.tau = tau
        self.gamma = gamma
        self.device = device
        self.start_epsilon = start_epsilon
        self.end_epsilon = end_epsilon
        self.q_net = self._make_backbone().to(device)
        self.target_q_net = self._make_backbone().to(device)
        self.memory = GraphReplayBuffer(capacity=int(1e5))
        self.update_network_parameters(tau=1.0)
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

    def _make_backbone(self):
        return GraphSageBackbone(
            self.state_dim, self.action_dim, self.num_hidden_1, self.num_hidden_2,
            output_init=self.output_init,
            output_init_std=self.output_init_std,
        )

    def save(self, path):
        torch.save(self.target_q_net.state_dict(), path)

    def load(self, path):
        state_dict = torch.load(path, map_location=self.device)
        hidden_1 = int(state_dict["conv1.neighbor_linear.weight"].shape[0])
        hidden_2 = int(state_dict["conv2.neighbor_linear.weight"].shape[0])
        if hidden_1 != self.num_hidden_1 or hidden_2 != self.num_hidden_2:
            self.num_hidden_1 = hidden_1
            self.num_hidden_2 = hidden_2
            self.q_net = self._make_backbone().to(self.device)
            self.target_q_net = self._make_backbone().to(self.device)
            self.optimizer = optim.Adam(self.q_net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        self.target_q_net.load_state_dict(state_dict)
        for target_param, param in zip(self.target_q_net.parameters(), self.q_net.parameters()):
            param.data.copy_(target_param.data)

