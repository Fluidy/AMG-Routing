"""Shared training utilities for graph-based routing policies."""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn

from amg_routing.regularization import explicit_regularization_loss
from amg_routing.torch_utils import soft_update_parameters


class GraphReplayBuffer:
    def __init__(self, capacity):
        self.capacity = int(capacity)
        self.buffer = []
        self.position = 0

    def add(
        self,
        macro_observation,
        local_adjacency,
        selected_action_idx,
        transition_delay_cost,
        next_macro_observation,
        next_local_adjacency,
        next_valid_action_mask,
        transition_terminal,
    ):
        item = (
            np.asarray(macro_observation, dtype=np.float32).copy(),
            np.asarray(local_adjacency, dtype=np.float32).copy(),
            int(selected_action_idx),
            float(transition_delay_cost),
            np.asarray(next_macro_observation, dtype=np.float32).copy(),
            np.asarray(next_local_adjacency, dtype=np.float32).copy(),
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
        return zip(*batch)


class GraphPolicyTrainingMixin:
    def update_network_parameters(self, tau=None):
        if tau is None:
            tau = self.tau
        soft_update_parameters(self.target_q_net, self.q_net, tau)

    def take_action(self, macro_observation, local_adjacency, valid_action_mask):
        return int(self.take_actions([macro_observation], [local_adjacency], [valid_action_mask])[0])

    def take_actions(self, macro_observations, local_adjacencies, valid_action_masks):
        with torch.inference_mode():
            macro_observations = torch.as_tensor(np.asarray(macro_observations), dtype=torch.float32, device=self.device)
            local_adjacencies = torch.as_tensor(np.asarray(local_adjacencies), dtype=torch.float32, device=self.device)
            valid_action_masks = torch.as_tensor(np.asarray(valid_action_masks), dtype=torch.float32, device=self.device)
            q_value = self.q_net(macro_observations, local_adjacencies)
            masked_q_value = q_value.masked_fill(valid_action_masks <= 0.0, torch.finfo(q_value.dtype).max)
            selected_action_indices = masked_q_value.min(1)[1].detach().cpu().numpy().astype(np.int64)
        return selected_action_indices

    def update(self, batch_size):
        if len(self.memory.buffer) < 1000:
            return None

        (
            macro_observation_batch,
            local_adjacency_batch,
            selected_action_batch,
            transition_delay_cost_batch,
            next_macro_observation_batch,
            next_local_adjacency_batch,
            next_valid_action_mask_batch,
            done_batch,
        ) = self.memory.sample(self.batch_size)

        macro_observation_batch = torch.as_tensor(np.stack(list(macro_observation_batch)), device=self.device, dtype=torch.float32)
        local_adjacency_batch = torch.as_tensor(np.stack(list(local_adjacency_batch)), device=self.device, dtype=torch.float32)
        selected_action_batch = torch.as_tensor(np.array(list(selected_action_batch)), device=self.device, dtype=torch.int64).unsqueeze(1)
        transition_delay_cost_batch = torch.as_tensor(np.array(list(transition_delay_cost_batch)), device=self.device, dtype=torch.float32)
        next_macro_observation_batch = torch.as_tensor(np.stack(list(next_macro_observation_batch)), device=self.device, dtype=torch.float32)
        next_local_adjacency_batch = torch.as_tensor(np.stack(list(next_local_adjacency_batch)), device=self.device, dtype=torch.float32)
        next_valid_action_mask_batch = torch.as_tensor(np.stack(list(next_valid_action_mask_batch)), device=self.device, dtype=torch.float32)
        done_batch = torch.as_tensor(np.array(list(done_batch), dtype=np.float32), device=self.device)

        q_values = self.q_net(macro_observation_batch, local_adjacency_batch).gather(dim=1, index=selected_action_batch)
        next_q_values = self.target_q_net(next_macro_observation_batch, next_local_adjacency_batch)
        next_q_values = next_q_values.masked_fill(
            next_valid_action_mask_batch <= 0.0,
            torch.finfo(next_q_values.dtype).max,
        )
        next_q_values = next_q_values.min(1)[0].detach()

        expected_q_values = transition_delay_cost_batch + self.gamma * next_q_values * (1.0 - done_batch)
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
