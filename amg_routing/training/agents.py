"""Agent construction helpers shared by training entry points."""

from __future__ import annotations

from amg_routing.models.dqn import DqnModel
from amg_routing.models.gat_no_pe import GatNoPeQNetwork
from amg_routing.models.graph_sage import GraphSageQNetwork
from amg_routing.names import (
    AMG_RANDOM_ID,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
)


def agent_regularization_kwargs(regularization, algorithm, *, output_init, output_init_std):
    reg = regularization[algorithm]
    return {
        "regularization": reg.regularization,
        "regularization_coef": reg.regularization_coef,
        "weight_decay": reg.weight_decay,
        "output_init": output_init,
        "output_init_std": output_init_std,
    }


def create_public_training_agent(
    algorithm,
    *,
    architectures,
    regularization,
    output_init,
    output_init_std,
    state_dim_dqn_wo_mac,
    gat_wo_mac_state_dim,
    state_dim_graph_sage,
    action_dim,
    gamma,
    start_epsilon,
    end_epsilon,
    device,
    batch_size,
    tau,
    learning_rate,
):
    arch = architectures[algorithm]
    kwargs = agent_regularization_kwargs(
        regularization,
        algorithm,
        output_init=output_init,
        output_init_std=output_init_std,
    )
    if algorithm == DQN_WO_MAC_RANDOM_ID:
        return DqnModel(
            state_dim_dqn_wo_mac,
            action_dim,
            gamma,
            start_epsilon,
            end_epsilon,
            device,
            batch_size,
            tau,
            learning_rate,
            arch.hidden_1,
            arch.hidden_2,
            **kwargs,
        )
    if algorithm == GAT_NO_PE_WO_MAC_RANDOM_ID:
        return GatNoPeQNetwork(
            gat_wo_mac_state_dim,
            action_dim,
            gamma,
            start_epsilon,
            end_epsilon,
            device,
            batch_size,
            tau,
            learning_rate,
            arch.hidden_1,
            arch.hidden_2,
            num_hidden_middle=arch.hidden_middle,
            **kwargs,
        )
    if algorithm == AMG_RANDOM_ID:
        return GraphSageQNetwork(
            state_dim_graph_sage,
            action_dim,
            gamma,
            start_epsilon,
            end_epsilon,
            device,
            batch_size,
            tau,
            learning_rate,
            arch.hidden_1,
            arch.hidden_2,
            **kwargs,
        )
    raise ValueError(algorithm)
