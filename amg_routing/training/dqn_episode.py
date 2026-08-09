"""Shared DQN training episode helper."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from amg_routing.action_selection import select_next_hops_from_candidates
from amg_routing.env_constants import NO_NEXT_HOP


def permute_dqn_decision_inputs(
    env,
    current_nodes,
    next_hops,
    selected_action_indices,
    candidate_node_sets,
    macro_observations,
):
    indices = np.random.permutation(len(current_nodes))
    env.event_delays = env.event_delays[indices]
    return (
        current_nodes[indices],
        next_hops[indices],
        selected_action_indices[indices],
        [candidate_node_sets[c] for c in indices],
        [macro_observations[s] for s in indices],
    )


def valid_action_mask_for_candidates(candidate_nodes, action_dim, dtype=np.float32):
    valid_action_mask = np.zeros(int(action_dim), dtype=dtype)
    valid_action_mask[: len(candidate_nodes)] = 1
    return valid_action_mask


def finalize_ready_dqn_transitions(
    *,
    agent,
    env,
    pending_transitions,
    current_nodes,
    next_hops,
    candidate_node_sets,
    macro_observations,
    action_dim,
    terminal_action_mask_dtype,
):
    for route_idx, current_node in enumerate(current_nodes):
        if next_hops[route_idx] != NO_NEXT_HOP:
            continue
        packet_id = env.head_packet_id(current_node)
        record = pending_transitions.pop(packet_id, None)
        if record is None:
            continue
        valid_action_mask = valid_action_mask_for_candidates(
            candidate_node_sets[route_idx],
            action_dim,
            dtype=terminal_action_mask_dtype,
        )
        # The previous action terminates when the same packet reaches the next
        # node's queue head. The queue delay accumulated at that next hop is
        # charged to the previous transition rather than to the next action.
        transition_cost = float(record["cost"]) + float(env.head_queue_delay(current_node))
        agent.memory.add(
            record["observation"],
            record["action_idx"],
            transition_cost,
            macro_observations[route_idx],
            valid_action_mask,
            False,
        )


def start_dqn_transitions(
    *,
    env,
    pending_transitions,
    current_nodes,
    was_pending,
    next_hops,
    selected_action_indices,
    current_observations,
):
    for route_idx, current_node in enumerate(current_nodes):
        if not was_pending[route_idx] or next_hops[route_idx] == NO_NEXT_HOP:
            continue
        packet_id = env.head_packet_id(current_node)
        pending_transitions[packet_id] = {
            "observation": current_observations[route_idx],
            "action_idx": int(selected_action_indices[route_idx]),
            "cost": 0.0,
        }


def add_dqn_service_cost(
    *,
    agent,
    env,
    pending_transitions,
    selected_packet_delivered,
    back_delay_step,
    link_delay_step,
    sync_delay_step,
    state_dim,
    action_dim,
    terminal_action_mask_dtype,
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
        agent.memory.add(
            record["observation"],
            record["action_idx"],
            float(record["cost"]),
            np.zeros(int(state_dim), dtype=np.float32),
            np.zeros(int(action_dim), dtype=terminal_action_mask_dtype),
            True,
        )
        pending_transitions.pop(packet_id, None)


def run_dqn_training_episode(
    *,
    agent,
    logger,
    env,
    source_nodes,
    initial_packet_counts,
    epsilon,
    mc_id,
    max_step: int,
    action_dim: int,
    state_dim: int,
    batch_forward: bool,
    should_train: bool,
    log_verbose_steps: Callable | None = None,
    algorithm: str = "DQN",
    build_observations: Callable | None = None,
    terminal_action_mask_dtype=np.float32,
):
    current_nodes = env.reset(np.copy(source_nodes), initial_packet_counts)
    delivered_count = 0
    loss = 0
    if build_observations is None:
        build_observations = env.build_dqn_macro_observations
    candidate_node_sets, macro_observations = build_observations(current_nodes)
    pending_transitions = {}
    for t in range(int(max_step)):
        next_hops, selected_action_indices = env.pending_next_hops()
        (
            current_nodes,
            next_hops,
            selected_action_indices,
            candidate_node_sets,
            macro_observations,
        ) = permute_dqn_decision_inputs(
            env,
            current_nodes,
            next_hops,
            selected_action_indices,
            candidate_node_sets,
            macro_observations,
        )
        current_observations = [macro_observations[n] for n in range(len(current_nodes))]
        finalize_ready_dqn_transitions(
            agent=agent,
            env=env,
            pending_transitions=pending_transitions,
            current_nodes=current_nodes,
            next_hops=next_hops,
            candidate_node_sets=candidate_node_sets,
            macro_observations=macro_observations,
            action_dim=int(action_dim),
            terminal_action_mask_dtype=terminal_action_mask_dtype,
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
            batch_forward=bool(batch_forward),
        )
        start_dqn_transitions(
            env=env,
            pending_transitions=pending_transitions,
            current_nodes=current_nodes,
            was_pending=was_pending,
            next_hops=next_hops,
            selected_action_indices=selected_action_indices,
            current_observations=current_observations,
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
        candidate_node_sets, macro_observations = build_observations(current_nodes)
        if selected_packet_delivered:
            delivered_count += 1
        add_dqn_service_cost(
            agent=agent,
            env=env,
            pending_transitions=pending_transitions,
            selected_packet_delivered=selected_packet_delivered,
            back_delay_step=back_delay_step,
            link_delay_step=link_delay_step,
            sync_delay_step=sync_delay_step,
            state_dim=int(state_dim),
            action_dim=int(action_dim),
            terminal_action_mask_dtype=terminal_action_mask_dtype,
        )
        if should_train:
            loss = agent.update()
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
