import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from amg_routing.initialization import init_output_linear, normalize_output_init_mode
from amg_routing.regularization import explicit_regularization_loss, normalize_regularization_mode
from amg_routing.torch_utils import soft_update_parameters


class DqnBackbone(nn.Module):
    def __init__(
        self,
        state_dim,
        action_dim=10,
        num_hidden_1=256,
        num_hidden_2=256,
        output_init="small",
        output_init_std=0.01,
    ):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, num_hidden_1)
        self.fc2 = nn.Linear(num_hidden_1, num_hidden_2)
        self.fc3 = nn.Linear(num_hidden_2, action_dim)
        init_output_linear(self.fc3, output_init, output_init_std)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = int(capacity)
        self.buffer = []
        self.position = 0

    def add(
        self,
        macro_observation,
        selected_action_idx,
        transition_delay_cost,
        next_macro_observation,
        next_valid_action_mask,
        transition_terminal,
    ):
        item = (
            np.asarray(macro_observation, dtype=np.float32).copy(),
            int(selected_action_idx),
            float(transition_delay_cost),
            np.asarray(next_macro_observation, dtype=np.float32).copy(),
            np.asarray(next_valid_action_mask, dtype=np.float32).copy(),
            bool(transition_terminal),
        )
        if len(self.buffer) < self.capacity:
            self.buffer.append(item)
            return
        self.buffer[self.position] = item
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        macro_observation, selected_action_idx, transition_delay_cost, next_macro_observation, next_valid_action_mask, transition_terminal = zip(*batch)
        return macro_observation, selected_action_idx, transition_delay_cost, next_macro_observation, next_valid_action_mask, transition_terminal


class DqnModel:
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
        self.action_dim = action_dim
        self.num_hidden_1 = int(num_hidden_1)
        self.num_hidden_2 = int(num_hidden_2)
        self.regularization = normalize_regularization_mode(regularization)
        self.regularization_coef = float(regularization_coef)
        self.weight_decay = float(weight_decay)
        self.learning_rate = float(learning_rate)
        self.output_init = normalize_output_init_mode(output_init)
        self.output_init_std = float(output_init_std)
        self.batch_size = batch_size
        self.tau = tau
        self.gamma = gamma
        self.device = device
        self.start_epsilon = start_epsilon
        self.end_epsilon = end_epsilon
        self.q_net = DqnBackbone(
            self.state_dim, self.action_dim, self.num_hidden_1, self.num_hidden_2,
            output_init=self.output_init,
            output_init_std=self.output_init_std,
        ).to(device)
        self.target_q_net = DqnBackbone(
            self.state_dim, self.action_dim, self.num_hidden_1, self.num_hidden_2,
            output_init=self.output_init,
            output_init_std=self.output_init_std,
        ).to(device)
        self.memory = ReplayBuffer(capacity=int(1e5))
        self.update_network_parameters(tau=1.0)
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

    def update_network_parameters(self, tau=None):
        if tau is None:
            tau = self.tau
        soft_update_parameters(self.target_q_net, self.q_net, tau)

    def take_action(self, macro_observation, valid_action_mask):
        return int(self.take_actions([macro_observation], [valid_action_mask])[0])

    def take_actions(self, macro_observations, valid_action_masks):
        with torch.inference_mode():
            macro_observations = torch.as_tensor(np.asarray(macro_observations), dtype=torch.float32, device=self.device)
            valid_action_masks = torch.as_tensor(np.asarray(valid_action_masks), dtype=torch.float32, device=self.device)
            q_value = self.q_net(macro_observations)
            masked_q_value = q_value.masked_fill(valid_action_masks <= 0.0, torch.finfo(q_value.dtype).max)
            selected_action_indices = masked_q_value.min(1)[1].detach().cpu().numpy().astype(np.int64)
        return selected_action_indices

    def update(self):
        if len(self.memory.buffer) < 1000:
            return None

        (
            macro_observation_batch,
            selected_action_batch,
            transition_delay_cost_batch,
            next_macro_observation_batch,
            next_valid_action_mask_batch,
            done_batch,
        ) = self.memory.sample(
            self.batch_size
        )
        macro_observation_batch = torch.tensor(np.array(macro_observation_batch), device=self.device, dtype=torch.float)
        selected_action_batch = torch.tensor(np.array(selected_action_batch), device=self.device, dtype=torch.int64).unsqueeze(1)
        transition_delay_cost_batch = torch.tensor(np.array(transition_delay_cost_batch), device=self.device, dtype=torch.float)
        next_macro_observation_batch = torch.tensor(np.array(next_macro_observation_batch), device=self.device, dtype=torch.float)
        done_batch = torch.tensor(np.float32(np.array(done_batch)), device=self.device)
        next_valid_action_mask_batch = torch.tensor(np.array(next_valid_action_mask_batch), device=self.device)

        q_values = self.q_net(macro_observation_batch).gather(dim=1, index=selected_action_batch)
        next_q_values = self.target_q_net(next_macro_observation_batch)
        next_q_values = next_q_values.masked_fill(
            next_valid_action_mask_batch <= 0.0,
            torch.finfo(next_q_values.dtype).max,
        )
        next_q_values = next_q_values.min(1)[0].detach()
        expected_q_values = transition_delay_cost_batch + self.gamma * next_q_values * (1 - done_batch)
        td_loss = nn.MSELoss()(q_values, expected_q_values.unsqueeze(1))
        loss = td_loss + explicit_regularization_loss(
            self.q_net,
            self.regularization,
            self.regularization_coef,
        )

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.update_network_parameters()
        return float(loss.detach().cpu().item())

    def save(self, path):
        torch.save(self.target_q_net.state_dict(), path)

    def load(self, path):
        state_dict = torch.load(path, map_location=self.device)
        hidden_1 = int(state_dict["fc1.weight"].shape[0])
        hidden_2 = int(state_dict["fc2.weight"].shape[0])
        if hidden_1 != self.num_hidden_1 or hidden_2 != self.num_hidden_2:
            self.num_hidden_1 = hidden_1
            self.num_hidden_2 = hidden_2
            self.q_net = DqnBackbone(
                self.state_dim, self.action_dim, self.num_hidden_1, self.num_hidden_2,
                output_init=self.output_init,
                output_init_std=self.output_init_std,
            ).to(self.device)
            self.target_q_net = DqnBackbone(
                self.state_dim, self.action_dim, self.num_hidden_1, self.num_hidden_2,
                output_init=self.output_init,
                output_init_std=self.output_init_std,
            ).to(self.device)
            self.optimizer = optim.Adam(self.q_net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        self.target_q_net.load_state_dict(state_dict)
        for target_param, param in zip(self.target_q_net.parameters(), self.q_net.parameters()):
            param.data.copy_(target_param.data)

