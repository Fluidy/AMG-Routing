"""Shared episode-plan helpers for paired training protocols."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from amg_routing.env import SaginRoutingEnv
from amg_routing.env_constants import DEFAULT_G2G_FADING, DEFAULT_NUM_FLOWS
from amg_routing.seed import set_global_seed
from amg_routing.snapshots import build_node_types, compute_shortest_paths
from amg_routing.traffic import parse_initial_packet_counts
from amg_routing.wide_area_flows import flow_pools_for_episode


SOURCE_POOL_SIZE = 30
DESTINATION_POOL_START = 78
DESTINATION_POOL_STOP = 108


# Keep paired seeds as pure functions of the public seed, MC id, and episode id.
# This makes process scheduling irrelevant and keeps compared algorithms aligned
# on initialization and per-episode environment/exploration randomness.
def paired_init_seed(global_seed: int, mc_index: int) -> int:
    """Seed used when initializing paired-training models for one Monte Carlo run."""
    return int(global_seed) + int(mc_index) * 1000


def paired_episode_seed(global_seed: int, mc_index: int, episode_index: int) -> int:
    """Seed used before each paired-training rollout episode."""
    return int(global_seed) + int(mc_index) * 100000 + int(episode_index)


def build_reachable_episode_plan(
    train_snapshots,
    *,
    global_seed: int,
    mc_index: int,
    num_episodes: int,
    action_dim: int,
    source_pool_size: int = SOURCE_POOL_SIZE,
    destination_pool_start: int = DESTINATION_POOL_START,
    destination_pool_stop: int = DESTINATION_POOL_STOP,
    num_flows: int = DEFAULT_NUM_FLOWS,
    g2g_fading: bool = DEFAULT_G2G_FADING,
    max_attempts_factor: int = 50,
    min_max_attempts: int = 1000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a deterministic reachable snapshot/source/destination plan for paired training."""
    rng = np.random.default_rng(int(global_seed) + int(mc_index))
    snapshot_indices = []
    source_nodes_list = []
    destination_nodes_list = []
    attempts = 0
    max_attempts = max(int(num_episodes) * int(max_attempts_factor), int(min_max_attempts))
    destination_pool = np.arange(int(destination_pool_start), int(destination_pool_stop), dtype=np.int32)
    if len(destination_pool) < int(num_flows):
        raise ValueError(
            f"Destination pool [{destination_pool_start}, {destination_pool_stop}) "
            f"is too small for {num_flows} flows"
        )

    while len(snapshot_indices) < int(num_episodes):
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Could not build {num_episodes} reachable episodes after {max_attempts} attempts"
            )
        snapshot_idx = int(rng.integers(0, len(train_snapshots)))
        source_nodes = rng.choice(int(source_pool_size), int(num_flows), replace=False).astype(np.int32)
        destination_nodes = rng.choice(destination_pool, int(num_flows), replace=False).astype(np.int32)
        snapshot = train_snapshots[snapshot_idx]
        # Keep stochastic fading in the reachability filter deterministic and
        # independent of process scheduling; all compared algorithms still
        # receive the same accepted episode plan.
        set_global_seed(paired_episode_seed(global_seed, mc_index, len(snapshot_indices)) + attempts * 17)
        env = SaginRoutingEnv(
            snapshot,
            int(action_dim),
            build_node_types(snapshot),
            destination_nodes=destination_nodes,
            g2g_fading=g2g_fading,
        )
        if compute_shortest_paths(env.link_delay, source_nodes, env.destination_nodes) is None:
            continue
        snapshot_indices.append(snapshot_idx)
        source_nodes_list.append(source_nodes)
        destination_nodes_list.append(destination_nodes)

    return (
        np.asarray(snapshot_indices, dtype=np.int32),
        np.asarray(source_nodes_list, dtype=np.int32),
        np.asarray(destination_nodes_list, dtype=np.int32),
    )


def save_episode_plan(
    results_dir,
    mc_id,
    snapshot_indices,
    source_nodes,
    destination_nodes,
    initial_packet_counts=None,
    num_flows: int = DEFAULT_NUM_FLOWS,
) -> None:
    """Save the paired-training episode plan using the public .npz schema."""
    initial_packet_counts = parse_initial_packet_counts(initial_packet_counts, num_flows)
    plan_dir = Path(results_dir) / "episode_plans"
    plan_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        plan_dir / f"mc{int(mc_id):03d}.npz",
        snapshot_indices=snapshot_indices,
        source_nodes=source_nodes,
        destination_nodes=destination_nodes,
        initial_packet_counts=initial_packet_counts,
    )


def prepare_reachable_episode_plan(
    results_dir,
    mc_id: int,
    train_snapshots,
    *,
    global_seed: int,
    mc_index: int,
    num_episodes: int,
    action_dim: int,
    source_pool_size: int = SOURCE_POOL_SIZE,
    destination_pool_start: int = DESTINATION_POOL_START,
    destination_pool_stop: int = DESTINATION_POOL_STOP,
    num_flows: int = DEFAULT_NUM_FLOWS,
    g2g_fading: bool = DEFAULT_G2G_FADING,
    initial_packet_counts=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build, save, and return the paired-training plan for one Monte Carlo run."""
    snapshot_indices, source_nodes_plan, destination_nodes_plan = build_reachable_episode_plan(
        train_snapshots,
        global_seed=global_seed,
        mc_index=mc_index,
        num_episodes=num_episodes,
        action_dim=action_dim,
        source_pool_size=source_pool_size,
        destination_pool_start=destination_pool_start,
        destination_pool_stop=destination_pool_stop,
        num_flows=num_flows,
        g2g_fading=g2g_fading,
    )
    initial_packet_counts = parse_initial_packet_counts(initial_packet_counts, num_flows)
    save_episode_plan(
        results_dir,
        mc_id,
        snapshot_indices,
        source_nodes_plan,
        destination_nodes_plan,
        initial_packet_counts,
        num_flows=num_flows,
    )
    return snapshot_indices, source_nodes_plan, destination_nodes_plan, initial_packet_counts


def _sample_unique_role_nodes(rng, flow_pools, key):
    selected = []
    used = set()
    for flow_index, role in enumerate(flow_pools):
        pool = np.asarray(role[key], dtype=np.int32)
        available = np.asarray([node for node in pool if int(node) not in used], dtype=np.int32)
        if len(available) == 0:
            raise ValueError(
                f"Flow {flow_index} has no unused nodes in {key}; "
                "role-specific pools must permit unique flow endpoints"
            )
        node = int(rng.choice(available))
        selected.append(node)
        used.add(node)
    return np.asarray(selected, dtype=np.int32)


def prepare_role_based_reachable_episode_plan(
    results_dir,
    mc_id: int,
    train_snapshots,
    *,
    flow_pools,
    flow_pools_by_episode_parity=None,
    make_env,
    global_seed: int,
    mc_index: int,
    num_episodes: int,
    initial_packet_counts=None,
    max_attempts_factor: int = 50,
    min_max_attempts: int = 1000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a paired reachable plan from per-flow source/destination pools."""
    flow_pools = list(flow_pools)
    if flow_pools_by_episode_parity is not None:
        flow_pools_by_episode_parity = {
            str(parity): list(pools)
            for parity, pools in flow_pools_by_episode_parity.items()
        }
        scheduled_sizes = {
            len(pools) for pools in flow_pools_by_episode_parity.values()
        }
        if scheduled_sizes != {len(flow_pools)}:
            raise ValueError(
                "Every parity flow schedule must have the same number of flows "
                f"as flow_pools ({len(flow_pools)}); got {sorted(scheduled_sizes)}"
            )
    num_flows = len(flow_pools)
    if num_flows <= 0:
        raise ValueError("flow_pools must contain at least one flow")

    rng = np.random.default_rng(int(global_seed) + int(mc_index))
    snapshot_indices = []
    source_nodes_list = []
    destination_nodes_list = []
    attempts = 0
    max_attempts = max(int(num_episodes) * int(max_attempts_factor), int(min_max_attempts))

    while len(snapshot_indices) < int(num_episodes):
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Could not build {num_episodes} reachable role-based episodes "
                f"after {max_attempts} attempts"
            )
        snapshot_idx = int(rng.integers(0, len(train_snapshots)))
        episode_number = len(snapshot_indices) + 1
        episode_flow_pools, _ = flow_pools_for_episode(
            flow_pools,
            episode_number,
            flow_pools_by_episode_parity=flow_pools_by_episode_parity,
        )
        source_nodes = _sample_unique_role_nodes(
            rng, episode_flow_pools, "source_pool"
        )
        destination_nodes = _sample_unique_role_nodes(
            rng, episode_flow_pools, "destination_pool"
        )
        snapshot = train_snapshots[snapshot_idx]
        node_types = build_node_types(snapshot)
        set_global_seed(paired_episode_seed(global_seed, mc_index, len(snapshot_indices)) + attempts * 17)
        env = make_env(snapshot, node_types, destination_nodes)
        if compute_shortest_paths(env.link_delay, source_nodes, destination_nodes) is None:
            continue
        snapshot_indices.append(snapshot_idx)
        source_nodes_list.append(source_nodes)
        destination_nodes_list.append(destination_nodes)

    initial_packet_counts = parse_initial_packet_counts(initial_packet_counts, num_flows)
    snapshot_indices = np.asarray(snapshot_indices, dtype=np.int32)
    source_nodes_plan = np.asarray(source_nodes_list, dtype=np.int32)
    destination_nodes_plan = np.asarray(destination_nodes_list, dtype=np.int32)
    save_episode_plan(
        results_dir,
        mc_id,
        snapshot_indices,
        source_nodes_plan,
        destination_nodes_plan,
        initial_packet_counts,
        num_flows=num_flows,
    )
    return snapshot_indices, source_nodes_plan, destination_nodes_plan, initial_packet_counts


def iter_episode_plan(snapshot_indices, source_nodes_plan, destination_nodes_plan, epsilon_for_episode):
    """Yield episode index, snapshot index, source/destination nodes, and epsilon."""
    for episode_index, (snapshot_idx, source_nodes, destination_nodes) in enumerate(
        zip(snapshot_indices, source_nodes_plan, destination_nodes_plan)
    ):
        yield episode_index, int(snapshot_idx), source_nodes, destination_nodes, epsilon_for_episode(episode_index)
