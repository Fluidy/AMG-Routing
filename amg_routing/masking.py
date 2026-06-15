"""Shared topology masking helpers for density sweeps."""

from __future__ import annotations

import numpy as np


def refresh_routing_state(env):
    """Refresh cached neighbor lists and local graph-adjacency caches after edits."""
    if hasattr(env, "_refresh_neighbor_cache"):
        env._refresh_neighbor_cache()
    return env


def mask_inactive_nodes(env, active_nodes=None, inactive_nodes=None, protected_nodes=()):
    """Mask inactive nodes consistently across density experiments.

    The helper removes inactive nodes from adjacency, link-delay, and distance
    matrices, then resets routing caches.  ``protected_nodes`` is useful for
    keeping source/destination nodes active during density scans.
    """
    if active_nodes is None and inactive_nodes is None:
        raise ValueError("Either active_nodes or inactive_nodes must be provided.")

    all_nodes = set(range(int(env.num_nodes)))
    protected = {int(x) for x in protected_nodes}

    if active_nodes is not None:
        active = {int(x) for x in active_nodes} | protected
        inactive = sorted(all_nodes - active)
    else:
        inactive = sorted({int(x) for x in inactive_nodes} - protected)

    if inactive:
        env.adjacent[inactive, :] = 0
        env.adjacent[:, inactive] = 0
        env.link_delay[inactive, :] = np.inf
        env.link_delay[:, inactive] = np.inf
        env.distance[inactive, :] = np.inf
        env.distance[:, inactive] = np.inf
        if hasattr(env, "distance2"):
            env.distance2[inactive, :] = np.inf
            env.distance2[:, inactive] = np.inf

    np.fill_diagonal(env.adjacent, 1)
    np.fill_diagonal(env.link_delay, 0)
    np.fill_diagonal(env.distance, 0)
    if hasattr(env, "distance2"):
        np.fill_diagonal(env.distance2, 0)

    return refresh_routing_state(env)
