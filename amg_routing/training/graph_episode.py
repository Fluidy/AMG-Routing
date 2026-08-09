"""Shared graph-policy training episode helpers."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from amg_routing.action_selection import select_next_hops_from_candidates
from amg_routing.env_constants import NO_NEXT_HOP


def permute_graph_decision_inputs(
    env,
    current_nodes,
    next_hops,
    selected_action_indices,
    candidate_node_sets,
    macro_observations,
    local_adjacencies,
):
    indices = np.random.permutation(len(current_nodes))
    env.event_delays = env.event_delays[indices]
    return (
        current_nodes[indices],
        next_hops[indices],
        selected_action_indices[indices],
        [candidate_node_sets[c] for c in indices],
        [macro_observations[s] for s in indices],
        [local_adjacencies[e] for e in indices],
    )


def current_graph_transition_inputs(current_nodes, macro_observations, local_adjacencies):
    current_observations = []
    adjacency_list = []
    for n in range(len(current_nodes)):
        current_observations.append(macro_observations[n])
        adjacency_list.append(local_adjacencies[n])
    return current_observations, adjacency_list


def add_graph_memory_transition(
    *,
    agent,
    macro_observation,
    local_adjacency,
    selected_action_idx,
    transition_delay_cost,
    next_macro_observation,
    next_local_adjacency,
    next_valid_action_mask,
    transition_terminal,
):
    agent.memory.add(
        macro_observation,
        local_adjacency,
        selected_action_idx,
        transition_delay_cost,
        next_macro_observation,
        next_local_adjacency,
        next_valid_action_mask,
        transition_terminal,
    )


def valid_action_mask_for_candidates(candidate_nodes, action_dim):
    valid_action_mask = np.zeros(int(action_dim), dtype=np.float32)
    valid_action_mask[: len(candidate_nodes)] = 1.0
    return valid_action_mask


def finalize_ready_graph_transitions(
    *,
    agent,
    env,
    pending_transitions,
    current_nodes,
    next_hops,
    candidate_node_sets,
    macro_observations,
    local_adjacencies,
    action_dim,
):
    for route_idx, current_node in enumerate(current_nodes):
        if next_hops[route_idx] != NO_NEXT_HOP:
            continue
        packet_id = env.head_packet_id(current_node)
        record = pending_transitions.pop(packet_id, None)
        if record is None:
            continue
        valid_action_mask = valid_action_mask_for_candidates(candidate_node_sets[route_idx], action_dim)
        # Transitions end at the next queue-head decision point. The next-hop
        # queue wait accumulated by this packet is charged to the previous
        # action; future queueing beyond this point remains in next Q.
        transition_cost = float(record["cost"]) + float(env.head_queue_delay(current_node))
        add_graph_memory_transition(
            agent=agent,
            macro_observation=record["observation"],
            local_adjacency=record["adjacency"],
            selected_action_idx=record["action_idx"],
            transition_delay_cost=transition_cost,
            next_macro_observation=macro_observations[route_idx],
            next_local_adjacency=local_adjacencies[route_idx],
            next_valid_action_mask=valid_action_mask,
            transition_terminal=False,
        )


def start_graph_transitions(
    *,
    env,
    pending_transitions,
    current_nodes,
    was_pending,
    next_hops,
    selected_action_indices,
    current_observations,
    adjacency_list,
):
    for route_idx, current_node in enumerate(current_nodes):
        if not was_pending[route_idx] or next_hops[route_idx] == NO_NEXT_HOP:
            continue
        packet_id = env.head_packet_id(current_node)
        pending_transitions[packet_id] = {
            "observation": current_observations[route_idx],
            "adjacency": adjacency_list[route_idx],
            "action_idx": int(selected_action_indices[route_idx]),
            "cost": 0.0,
        }


def add_graph_service_cost(
    *,
    agent,
    env,
    pending_transitions,
    selected_packet_delivered,
    back_delay_step,
    link_delay_step,
    sync_delay_step,
    terminal_observation_shape,
    terminal_adjacency_shape,
    action_dim,
):
    packet_id = int(getattr(env, "selected_packet_id", -1))
    record = pending_transitions.get(packet_id)
    if record is None:
        return
    record["cost"] = (
        float(record["cost"])
        + float(back_delay_step)
        + float(link_delay_step)
        + float(sync_delay_step)
    )
    if selected_packet_delivered:
        add_graph_memory_transition(
            agent=agent,
            macro_observation=record["observation"],
            local_adjacency=record["adjacency"],
            selected_action_idx=record["action_idx"],
            transition_delay_cost=float(record["cost"]),
            next_macro_observation=np.zeros(terminal_observation_shape, dtype=np.float32),
            next_local_adjacency=np.zeros(terminal_adjacency_shape, dtype=np.float32),
            next_valid_action_mask=np.zeros(int(action_dim), dtype=np.float32),
            transition_terminal=True,
        )
        pending_transitions.pop(packet_id, None)


def run_graph_training_episode(
    *,
    agent,
    logger,
    env,
    source_nodes,
    initial_packet_counts,
    epsilon,
    mc_id,
    algorithm,
    build_observations: Callable,
    terminal_observation_shape,
    terminal_adjacency_shape,
    max_step: int,
    action_dim: int,
    batch_size: int,
    batch_forward: bool,
    should_train: bool,
    log_verbose_steps: Callable | None = None,
):
    current_nodes = env.reset(np.copy(source_nodes), initial_packet_counts)
    delivered_count = 0
    loss = 0
    candidate_node_sets, macro_observations, local_adjacencies = build_observations(current_nodes)
    pending_transitions = {}
    for t in range(int(max_step)):
        next_hops, selected_action_indices = env.pending_next_hops()
        (
            current_nodes,
            next_hops,
            selected_action_indices,
            candidate_node_sets,
            macro_observations,
            local_adjacencies,
        ) = permute_graph_decision_inputs(
            env, current_nodes, next_hops, selected_action_indices,
            candidate_node_sets, macro_observations, local_adjacencies,
        )
        current_observations, adjacency_list = current_graph_transition_inputs(
            current_nodes,
            macro_observations,
            local_adjacencies,
        )
        finalize_ready_graph_transitions(
            agent=agent,
            env=env,
            pending_transitions=pending_transitions,
            current_nodes=current_nodes,
            next_hops=next_hops,
            candidate_node_sets=candidate_node_sets,
            macro_observations=macro_observations,
            local_adjacencies=local_adjacencies,
            action_dim=int(action_dim),
        )
        was_pending = next_hops == NO_NEXT_HOP
        select_next_hops_from_candidates(
            env,
            agent,
            current_nodes,
            next_hops,
            selected_action_indices,
            candidate_node_sets,
            macro_observations,
            int(action_dim),
            epsilon=epsilon,
            local_adjacencies=local_adjacencies,
            batch_forward=bool(batch_forward),
        )
        start_graph_transitions(
            env=env,
            pending_transitions=pending_transitions,
            current_nodes=current_nodes,
            was_pending=was_pending,
            next_hops=next_hops,
            selected_action_indices=selected_action_indices,
            current_observations=current_observations,
            adjacency_list=adjacency_list,
        )
        (
            _transition_delay_cost,
            current_nodes,
            _selected_packet_idx,
            elapsed_time_step,
            packet_loss_count,
            selected_packet_delivered,
            _selected_action_idx,
            _,
            completed_packet_e2e_delay,
            queue_delay_step,
            back_delay_step,
            link_delay_step,
            sync_delay_step,
        ) = env.step(
            current_nodes,
            next_hops,
            selected_action_indices,
        )
        candidate_node_sets, macro_observations, local_adjacencies = build_observations(current_nodes)
        if selected_packet_delivered:
            delivered_count += 1
        add_graph_service_cost(
            agent=agent,
            env=env,
            pending_transitions=pending_transitions,
            selected_packet_delivered=selected_packet_delivered,
            back_delay_step=back_delay_step,
            link_delay_step=link_delay_step,
            sync_delay_step=sync_delay_step,
            terminal_observation_shape=terminal_observation_shape,
            terminal_adjacency_shape=terminal_adjacency_shape,
            action_dim=int(action_dim),
        )
        if should_train:
            loss = agent.update(int(batch_size))
            if loss is None:
                loss = 0
        logger.add(
            completed_packet_e2e_delay,
            loss,
            t,
            mc_id,
            epsilon,
            packet_loss_count,
            current_nodes,
            delivered_count,
            elapsed_time_step,
            queue_delay_step,
            back_delay_step,
            link_delay_step,
            sync_delay_step,
        )
        if len(current_nodes) == 0:
            break
    if log_verbose_steps is not None:
        log_verbose_steps(algorithm, t)
    logger.record_completion_metrics(env.completion_metrics())
