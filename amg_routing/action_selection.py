"""Shared action-selection helpers for routing policies."""

from __future__ import annotations

import numpy as np

from amg_routing.env import NODE_PACKET_DESTINATIONS_COL


def select_next_hops_from_candidates(
    env,
    agent,
    current_nodes,
    next_hops,
    selected_action_indices,
    candidate_node_sets,
    macro_observations,
    action_dim,
    *,
    epsilon=0.0,
    local_adjacencies=None,
    batch_forward=True,
):
    """Fill pending next hops for one simulation step.

    `epsilon` is only used during training. Evaluation passes the default zero,
    so every non-direct pending decision goes through the policy network.
    """
    pending_route_indices = []
    pending_macro_observations = []
    pending_adjacencies = []
    pending_valid_action_masks = []

    for route_idx in range(len(current_nodes)):
        if next_hops[route_idx] != -1:
            continue

        candidates = candidate_node_sets[route_idx]
        macro_observation = macro_observations[route_idx]
        if len(candidates) == 0:
            raise RuntimeError(f"No candidate next hop for current node {int(current_nodes[route_idx])}")
        valid_action_mask = np.zeros(action_dim, dtype=np.float32)
        valid_action_mask[: len(candidates)] = 1.0

        destination_node = int(env.node_table[int(current_nodes[route_idx]), NODE_PACKET_DESTINATIONS_COL][0])
        if destination_node in candidates:
            for candidate_node, action_idx in zip(candidates, range(len(candidates))):
                if int(candidate_node) == destination_node:
                    next_hops[route_idx] = destination_node
                    selected_action_indices[route_idx] = action_idx
                    break
            continue

        if float(epsilon) > 0.0 and float(np.random.rand()) <= float(epsilon):
            action_idx = int(np.random.choice(len(candidates)))
            next_hops[route_idx] = int(candidates[action_idx])
            selected_action_indices[route_idx] = action_idx
            continue

        pending_route_indices.append(route_idx)
        pending_macro_observations.append(macro_observation)
        pending_valid_action_masks.append(valid_action_mask)
        if local_adjacencies is not None:
            pending_adjacencies.append(local_adjacencies[route_idx])

    if not pending_route_indices:
        return next_hops, selected_action_indices

    use_batch = bool(batch_forward) and len(pending_route_indices) > 1 and hasattr(agent, "take_actions")
    if use_batch:
        if local_adjacencies is None:
            action_indices = agent.take_actions(pending_macro_observations, pending_valid_action_masks)
        else:
            action_indices = agent.take_actions(pending_macro_observations, pending_adjacencies, pending_valid_action_masks)
    else:
        action_indices = []
        for route_idx, macro_observation, valid_action_mask in zip(
            pending_route_indices,
            pending_macro_observations,
            pending_valid_action_masks,
        ):
            if local_adjacencies is None:
                action_idx = agent.take_action(macro_observation, valid_action_mask)
            else:
                action_idx = agent.take_action(macro_observation, local_adjacencies[route_idx], valid_action_mask)
            action_indices.append(action_idx)

    for route_idx, action_idx in zip(pending_route_indices, action_indices):
        action_idx = int(action_idx)
        candidates = candidate_node_sets[route_idx]
        if action_idx < 0 or action_idx >= len(candidates):
            raise RuntimeError(f"Agent selected invalid action index {action_idx}; len(candidates)={len(candidates)}")
        next_hops[route_idx] = int(candidates[action_idx])
        selected_action_indices[route_idx] = action_idx

    return next_hops, selected_action_indices
