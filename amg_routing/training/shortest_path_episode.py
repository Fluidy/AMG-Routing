"""Shared ShortestPath training episode helper."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from amg_routing.env import NODE_PACKET_SOURCES_COL
from amg_routing.names import SHORTEST_PATH


def run_shortest_path_training_episode(
    *,
    logger,
    env,
    path,
    source_nodes,
    initial_packet_counts,
    epsilon,
    mc_id,
    max_step: int,
    log_verbose_steps: Callable | None = None,
    algorithm: str = SHORTEST_PATH,
):
    current_nodes = env.reset(np.copy(source_nodes), initial_packet_counts)
    delivered_count = 0
    loss = 0
    for t in range(int(max_step)):
        indices = np.random.permutation(len(current_nodes))
        current_nodes = current_nodes[indices]
        env.event_delays = env.event_delays[indices]
        next_hops = np.zeros_like(current_nodes)
        selected_action_indices = np.zeros_like(current_nodes)
        for node_pos in range(len(current_nodes)):
            for route in path:
                if env.node_table[current_nodes[node_pos], NODE_PACKET_SOURCES_COL][0] == route[0]:
                    route_index = np.where(route == current_nodes[node_pos])[0][0]
                    next_hops[node_pos] = route[route_index + 1]
        (
            transition_delay_cost,
            current_nodes,
            _,
            elapsed_time_step,
            packet_loss_count,
            selected_packet_delivered,
            _,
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
        if selected_packet_delivered:
            delivered_count += 1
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
