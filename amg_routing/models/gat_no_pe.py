import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from amg_routing.initialization import init_output_linear, normalize_output_init_mode
from amg_routing.models.graph_policy import GraphPolicyTrainingMixin, GraphReplayBuffer
from amg_routing.regularization import normalize_regularization_mode


class DenseGatLayer(nn.Module):
    """Single-head dense GAT layer for fixed-size local routing graphs."""

    def __init__(self, in_dim, out_dim, negative_slope=0.2):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(out_dim))
        self.att_dst = nn.Parameter(torch.empty(out_dim))
        self.bias = nn.Parameter(torch.empty(out_dim))
        self.negative_slope = float(negative_slope)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.xavier_uniform_(self.att_src.view(1, -1))
        nn.init.xavier_uniform_(self.att_dst.view(1, -1))
        nn.init.zeros_(self.bias)

    def forward(self, x, adjacency):
        h = self.linear(x)
        adjacency = adjacency.to(dtype=torch.bool)
        num_nodes = h.shape[1]
        eye = torch.eye(num_nodes, dtype=torch.bool, device=h.device).unsqueeze(0)
        incoming = adjacency.transpose(1, 2) | eye

        source_score = torch.sum(h * self.att_src, dim=-1)
        target_score = torch.sum(h * self.att_dst, dim=-1)
        scores = source_score.unsqueeze(1) + target_score.unsqueeze(2)
        scores = F.leaky_relu(scores, negative_slope=self.negative_slope)
        scores = scores.masked_fill(~incoming, torch.finfo(scores.dtype).min)
        attention = torch.softmax(scores, dim=-1)
        return torch.bmm(attention, h) + self.bias


class DenseMultiHeadGatLayer(nn.Module):
    """Multi-head dense GAT layer with a fixed total output dimension."""

    def __init__(self, in_dim, out_dim, num_heads=4, negative_slope=0.2):
        super().__init__()
        self.out_dim = int(out_dim)
        self.num_heads = int(num_heads)
        if self.num_heads <= 1:
            raise ValueError("DenseMultiHeadGatLayer requires num_heads > 1")
        if self.out_dim % self.num_heads != 0:
            raise ValueError(
                f"out_dim={self.out_dim} must be divisible by num_heads={self.num_heads}"
            )
        self.head_dim = self.out_dim // self.num_heads
        self.linear = nn.Linear(in_dim, self.out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(self.num_heads, self.head_dim))
        self.att_dst = nn.Parameter(torch.empty(self.num_heads, self.head_dim))
        self.bias = nn.Parameter(torch.empty(self.out_dim))
        self.negative_slope = float(negative_slope)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        nn.init.zeros_(self.bias)

    def forward(self, x, adjacency):
        h = self.linear(x)
        batch_size, num_nodes, _ = h.shape
        h = h.reshape(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)

        adjacency = adjacency.to(dtype=torch.bool)
        eye = torch.eye(num_nodes, dtype=torch.bool, device=h.device).unsqueeze(0)
        incoming = adjacency.transpose(1, 2) | eye

        source_score = torch.sum(h * self.att_src.view(1, self.num_heads, 1, self.head_dim), dim=-1)
        target_score = torch.sum(h * self.att_dst.view(1, self.num_heads, 1, self.head_dim), dim=-1)
        scores = source_score.unsqueeze(2) + target_score.unsqueeze(3)
        scores = F.leaky_relu(scores, negative_slope=self.negative_slope)
        scores = scores.masked_fill(~incoming.unsqueeze(1), torch.finfo(scores.dtype).min)
        attention = torch.softmax(scores, dim=-1)
        output = torch.matmul(attention, h)
        output = output.transpose(1, 2).reshape(batch_size, num_nodes, self.out_dim)
        return output + self.bias


def make_dense_gat_layer(in_dim, out_dim, num_heads):
    num_heads = int(num_heads)
    if num_heads <= 1:
        return DenseGatLayer(in_dim, out_dim)
    return DenseMultiHeadGatLayer(in_dim, out_dim, num_heads=num_heads)


class GatNoPeBackbone(nn.Module):
    def __init__(
        self,
        state_dim,
        action_dim,
        num_hidden_1=256,
        num_hidden_2=32,
        num_hidden_middle=None,
        num_heads=1,
        output_init="small",
        output_init_std=0.01,
    ):
        super().__init__()
        self.action_dim = int(action_dim)
        self.num_nodes = self.action_dim + 2
        self.num_hidden_2 = int(num_hidden_2)
        self.num_hidden_middle = None if num_hidden_middle is None else int(num_hidden_middle)
        self.num_heads = int(num_heads)

        self.gat1 = make_dense_gat_layer(state_dim, num_hidden_1, self.num_heads)
        if self.num_hidden_middle is None:
            self.gat_middle = None
            gat2_in_dim = num_hidden_1
        else:
            self.gat_middle = make_dense_gat_layer(num_hidden_1, self.num_hidden_middle, self.num_heads)
            gat2_in_dim = self.num_hidden_middle
        self.gat2 = make_dense_gat_layer(gat2_in_dim, self.num_hidden_2, self.num_heads)
        self.fc1 = nn.Linear(self.num_nodes * self.num_hidden_2, self.action_dim)
        init_output_linear(self.fc1, output_init, output_init_std)

    def forward(self, x, adjacency):
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if adjacency.dim() == 2:
            adjacency = adjacency.unsqueeze(0)
        adjacency = adjacency.to(device=x.device)

        x = F.relu(self.gat1(x, adjacency))
        if self.gat_middle is not None:
            x = F.relu(self.gat_middle(x, adjacency))
        x = F.relu(self.gat2(x, adjacency))
        x = x.reshape(x.shape[0], self.num_nodes * self.num_hidden_2)
        return self.fc1(x)


class GatNoPeQNetwork(GraphPolicyTrainingMixin):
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
        num_hidden_2=32,
        num_hidden_middle=None,
        num_heads=1,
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
        self.num_hidden_middle = None if num_hidden_middle is None else int(num_hidden_middle)
        self.num_heads = int(num_heads)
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
        self.q_net = GatNoPeBackbone(
            self.state_dim, self.action_dim, self.num_hidden_1, self.num_hidden_2,
            num_hidden_middle=self.num_hidden_middle,
            num_heads=self.num_heads,
            output_init=self.output_init,
            output_init_std=self.output_init_std,
        ).to(device)
        self.target_q_net = GatNoPeBackbone(
            self.state_dim, self.action_dim, self.num_hidden_1, self.num_hidden_2,
            num_hidden_middle=self.num_hidden_middle,
            num_heads=self.num_heads,
            output_init=self.output_init,
            output_init_std=self.output_init_std,
        ).to(device)
        self.memory = GraphReplayBuffer(capacity=int(1e5))
        self.update_network_parameters(tau=1.0)
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

    def save(self, path):
        torch.save(self.target_q_net.state_dict(), path)

    def load(self, path):
        state_dict = torch.load(path, map_location=self.device)
        if "fc1.weight" in state_dict:
            hidden_2 = int(state_dict["fc1.weight"].shape[1] // (self.action_dim + 2))
        else:
            hidden_2 = self.num_hidden_2
        if "gat_middle.linear.weight" in state_dict:
            hidden_middle = int(state_dict["gat_middle.linear.weight"].shape[0])
        else:
            hidden_middle = None
        if "gat1.linear.weight" in state_dict:
            hidden_1 = int(state_dict["gat1.linear.weight"].shape[0])
        elif "gat1.lin_src.weight" in state_dict:
            hidden_1 = int(state_dict["gat1.lin_src.weight"].shape[0])
        else:
            hidden_1 = self.num_hidden_1
        if "gat1.att_src" in state_dict:
            att_src_shape = tuple(state_dict["gat1.att_src"].shape)
            num_heads = int(att_src_shape[0]) if len(att_src_shape) == 2 else 1
        else:
            num_heads = self.num_heads
        if (
            hidden_1 != self.num_hidden_1
            or hidden_2 != self.num_hidden_2
            or hidden_middle != self.num_hidden_middle
            or num_heads != self.num_heads
        ):
            self.num_hidden_1 = hidden_1
            self.num_hidden_2 = hidden_2
            self.num_hidden_middle = hidden_middle
            self.num_heads = num_heads
            self.q_net = GatNoPeBackbone(
                self.state_dim, self.action_dim, self.num_hidden_1, self.num_hidden_2,
                num_hidden_middle=self.num_hidden_middle,
                num_heads=self.num_heads,
                output_init=self.output_init,
                output_init_std=self.output_init_std,
            ).to(self.device)
            self.target_q_net = GatNoPeBackbone(
                self.state_dim, self.action_dim, self.num_hidden_1, self.num_hidden_2,
                num_hidden_middle=self.num_hidden_middle,
                num_heads=self.num_heads,
                output_init=self.output_init,
                output_init_std=self.output_init_std,
            ).to(self.device)
            self.optimizer = optim.Adam(self.q_net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        self.target_q_net.load_state_dict(state_dict)
        for target_param, param in zip(self.target_q_net.parameters(), self.q_net.parameters()):
            param.data.copy_(target_param.data)

