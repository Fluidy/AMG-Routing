"""Public evaluation utilities for AMG-Routing test scripts."""

from __future__ import annotations

from amg_routing.runtime import set_runtime_env_defaults

set_runtime_env_defaults(1)

import numpy as np

from amg_routing.action_selection import select_next_hops_from_candidates
from amg_routing.algorithms.ablations import PUBLIC_ABLATION_ALGORITHMS
from amg_routing.env import NODE_PACKET_SOURCES_COL, SaginRoutingEnv
from amg_routing.env_constants import DEFAULT_G2G_FADING
from amg_routing.masking import refresh_routing_state
from amg_routing.models.dqn import DqnModel
from amg_routing.models.gat_no_pe import GatNoPeQNetwork
from amg_routing.models.graph_sage import GraphSageQNetwork
from amg_routing.names import (
    AMG_RANDOM_ID,
    AMG_SYNC_RANDOM_ID,
    AMG_TOPOLOGY_ONLY_RANDOM_ID,
    AMG_WO_MAC_RANDOM_ID,
    CORE_ALGORITHMS,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    SHORTEST_PATH,
    canonical_algorithm,
)
from amg_routing.observation_coordinates import (
    DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
    LEGACY_COORDINATE_PROFILE,
    validate_checkpoint_coordinate_profile,
)
from amg_routing.snapshots import compute_shortest_paths


ALG_ORDER = CORE_ALGORITHMS
ALG_CHOICES = tuple(dict.fromkeys([*CORE_ALGORITHMS, *PUBLIC_ABLATION_ALGORITHMS]))

CHECKPOINT_ATTRS = {
    DQN_WO_MAC_RANDOM_ID: "dqn_wo_mac_random_id_ckpt",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "gat_nope_wo_mac_random_id_ckpt",
    AMG_RANDOM_ID: "amg_random_id_ckpt",
    AMG_WO_MAC_RANDOM_ID: "amg_wo_mac_random_id_ckpt",
    AMG_TOPOLOGY_ONLY_RANDOM_ID: "amg_topology_only_random_id_ckpt",
    AMG_SYNC_RANDOM_ID: "amg_sync_random_id_ckpt",
    GAT_NO_PE_RANDOM_ID: "gat_nope_random_id_ckpt",
}

DEFAULT_CHECKPOINTS = {
    DQN_WO_MAC_RANDOM_ID: "results/train/default_1x/checkpoints/model_dqn_wo_mac_random_id001",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "results/train/default_1x/checkpoints/model_gat_nope_wo_mac_random_id001",
    AMG_RANDOM_ID: "results/train/default_1x/checkpoints/model_amg_random_id001",
    AMG_WO_MAC_RANDOM_ID: "results/train/ablation_1x/checkpoints/model_amg_wo_mac_random_id001",
    AMG_TOPOLOGY_ONLY_RANDOM_ID: "results/train/ablation_1x/checkpoints/model_amg_topology_only_random_id001",
    AMG_SYNC_RANDOM_ID: "results/train/ablation_1x/checkpoints/model_amg_sync_random_id001",
    GAT_NO_PE_RANDOM_ID: "results/train/ablation_1x/checkpoints/model_gat_nope_random_id001",
}

GRAPH_POLICY_CONFIG = {
    AMG_RANDOM_ID: {
        "observation_method": "build_amg_random_id_macro_observations",
        "state_dim": 17,
        "terminal_nodes": "candidate",
    },
    AMG_WO_MAC_RANDOM_ID: {
        "observation_method": "build_amg_wo_mac_random_id_macro_observations",
        "state_dim": 11,
        "terminal_nodes": "candidate",
    },
    AMG_TOPOLOGY_ONLY_RANDOM_ID: {
        "observation_method": "build_amg_topology_only_random_id_macro_observations",
        "state_dim": 9,
        "terminal_nodes": "candidate",
    },
    AMG_SYNC_RANDOM_ID: {
        "observation_method": "build_amg_random_id_macro_observations",
        "state_dim": 17,
        "terminal_nodes": "candidate",
    },
    GAT_NO_PE_RANDOM_ID: {
        "observation_method": "build_gat_random_id_macro_observations",
        "state_dim": 7,
        "terminal_nodes": "local_graph",
    },
    GAT_NO_PE_WO_MAC_RANDOM_ID: {
        "observation_method": "build_gat_wo_mac_random_id_macro_observations",
        "state_dim": 4,
        "terminal_nodes": "local_graph",
    },
}

MODE_ALIASES = {
    "amg_random_id": AMG_RANDOM_ID,
    "amg_wo_mac_random_id": AMG_WO_MAC_RANDOM_ID,
    "amg_topology_only_random_id": AMG_TOPOLOGY_ONLY_RANDOM_ID,
    "amg_sync_random_id": AMG_SYNC_RANDOM_ID,
    "gat_nope_random_id": GAT_NO_PE_RANDOM_ID,
    "gat_nope_wo_mac_random_id": GAT_NO_PE_WO_MAC_RANDOM_ID,
}


class InMemoryLogger:
    def __init__(self, name, max_step):
        self.name = name
        self.max_step = max_step
        self.cum_e2e_delay = 0.0
        self.cum_queue_delay = 0.0
        self.cum_backoff_delay = 0.0
        self.cum_link_delay = 0.0
        self.cum_sync_delay = 0.0
        self.cum_elapsed_time = 0.0
        self.cum_loss = 0.0
        self.step_cnt = 0
        self.episode_cnt = 0
        self.packet_loss_count = 0
        self.return_list = []
        self.queue_delay_list = []
        self.backoff_delay_list = []
        self.link_delay_list = []
        self.sync_delay_list = []
        self.packet_loss_rates = []
        self.throughput_list = []

    def add(
        self,
        completed_packet_e2e_delay,
        loss,
        t,
        k,
        epsilon,
        packet_loss_count,
        current_nodes,
        delivered_count,
        elapsed_time_step,
        queue_delay_step=0.0,
        backoff_delay_step=0.0,
        link_delay_step=0.0,
        sync_delay_step=0.0,
    ):
        self.cum_e2e_delay += float(completed_packet_e2e_delay)
        self.cum_queue_delay += float(queue_delay_step)
        self.cum_backoff_delay += float(backoff_delay_step)
        self.cum_link_delay += float(link_delay_step)
        self.cum_sync_delay += float(sync_delay_step)
        self.cum_elapsed_time += float(elapsed_time_step)
        self.cum_loss += float(loss)
        self.step_cnt += 1
        self.packet_loss_count += int(packet_loss_count)

        if t == self.max_step - 1 or len(current_nodes) == 0:
            self.episode_cnt += 1
            if delivered_count == 0:
                self.return_list.append(0.0)
                self.queue_delay_list.append(0.0)
                self.backoff_delay_list.append(0.0)
                self.link_delay_list.append(0.0)
                self.sync_delay_list.append(0.0)
                self.throughput_list.append(0.0)
            else:
                self.return_list.append(float(self.cum_e2e_delay) / float(delivered_count))
                self.queue_delay_list.append(float(self.cum_queue_delay) / float(delivered_count))
                self.backoff_delay_list.append(float(self.cum_backoff_delay) / float(delivered_count))
                self.link_delay_list.append(float(self.cum_link_delay) / float(delivered_count))
                self.sync_delay_list.append(float(self.cum_sync_delay) / float(delivered_count))
                self.throughput_list.append(
                    float(delivered_count) * 10.0 / float(self.cum_elapsed_time)
                    if self.cum_elapsed_time > 0 else 0.0
                )

            denom = int(delivered_count) + int(self.packet_loss_count)
            self.packet_loss_rates.append(float(self.packet_loss_count) / float(denom) if denom > 0 else 0.0)

            self.cum_e2e_delay = 0.0
            self.cum_queue_delay = 0.0
            self.cum_backoff_delay = 0.0
            self.cum_link_delay = 0.0
            self.cum_sync_delay = 0.0
            self.cum_elapsed_time = 0.0
            self.cum_loss = 0.0
            self.step_cnt = 0
            self.packet_loss_count = 0

    def latest(self):
        if not self.return_list:
            return {
                "delay": np.nan,
                "queue_delay": np.nan,
                "backoff_delay": np.nan,
                "link_delay": np.nan,
                "sync_delay": np.nan,
                "throughput": np.nan,
                "loss_rate": np.nan,
            }
        return {
            "delay": float(self.return_list[-1]),
            "queue_delay": float(self.queue_delay_list[-1]),
            "backoff_delay": float(self.backoff_delay_list[-1]),
            "link_delay": float(self.link_delay_list[-1]),
            "sync_delay": float(self.sync_delay_list[-1]),
            "throughput": float(self.throughput_list[-1]),
            "loss_rate": float(self.packet_loss_rates[-1]),
        }


def _add_logger_metrics(
    logger,
    completed_packet_e2e_delay,
    loss,
    t,
    k,
    epsilon,
    packet_loss_count,
    current_nodes,
    delivered_count,
    elapsed_time_step,
    queue_delay_step,
    backoff_delay_step,
    link_delay_step,
    sync_delay_step=0.0,
):
    if hasattr(logger, "queue_delay_list"):
        logger.add(
            completed_packet_e2e_delay,
            loss,
            t,
            k,
            epsilon,
            packet_loss_count,
            current_nodes,
            delivered_count,
            elapsed_time_step,
            queue_delay_step,
            backoff_delay_step,
            link_delay_step,
            sync_delay_step,
        )
        return
    logger.add(
        completed_packet_e2e_delay,
        loss,
        t,
        k,
        epsilon,
        packet_loss_count,
        current_nodes,
        delivered_count,
        elapsed_time_step,
    )


def metric_summary_stats(rows):
    def finite_values(key):
        values = []
        for row in rows:
            try:
                value = float(row[key])
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(value):
                values.append(value)
        return np.asarray(values, dtype=float)

    summary = {"n": int(len(rows))}
    for key in ("delay", "throughput", "loss_rate", "queue_delay", "backoff_delay", "link_delay", "sync_delay"):
        values = finite_values(key)
        if len(values):
            summary[f"{key}_mean"] = float(np.nanmean(values))
            summary[f"{key}_std"] = float(np.nanstd(values))
            summary[f"{key}_sem"] = float(np.nanstd(values) / np.sqrt(len(values)))
    return summary


def make_env(
    snapshot,
    action_dim,
    node_types,
    destination_nodes,
    geometry_norm_scale=1.0,
    sync_slot_ms=None,
    g2g_fading=DEFAULT_G2G_FADING,
    min_elevation_deg=None,
    allow_isl=True,
    candidate_mode="nearest",
    candidate_order_salt="eval",
    observation_coordinate_profile=LEGACY_COORDINATE_PROFILE,
    observation_coordinate_reference_longitude_deg=None,
    observation_coordinate_reference_latitude_deg=None,
    observation_coordinate_scale_km=DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
):
    if g2g_fading is None:
        g2g_fading = DEFAULT_G2G_FADING
    return SaginRoutingEnv(
        np.copy(snapshot),
        action_dim,
        node_types,
        destination_nodes=np.asarray(destination_nodes, dtype=np.int32),
        geometry_norm_scale=geometry_norm_scale,
        sync_slot_ms=sync_slot_ms,
        g2g_fading=g2g_fading,
        min_elevation_deg=min_elevation_deg,
        allow_isl=allow_isl,
        candidate_mode=candidate_mode,
        candidate_order_salt=candidate_order_salt,
        observation_coordinate_profile=observation_coordinate_profile,
        observation_coordinate_reference_longitude_deg=(
            observation_coordinate_reference_longitude_deg
        ),
        observation_coordinate_reference_latitude_deg=(
            observation_coordinate_reference_latitude_deg
        ),
        observation_coordinate_scale_km=observation_coordinate_scale_km,
    )


def make_env_with_reference_channel(
    snapshot,
    action_dim,
    node_types,
    destination_nodes,
    reference_env,
    geometry_norm_scale=1.0,
    sync_slot_ms=None,
    g2g_fading=None,
    min_elevation_deg=None,
    allow_isl=None,
    candidate_mode=None,
    candidate_order_salt="eval",
    observation_coordinate_profile=None,
    observation_coordinate_reference_longitude_deg=None,
    observation_coordinate_reference_latitude_deg=None,
    observation_coordinate_scale_km=None,
):
    if g2g_fading is None:
        g2g_fading = getattr(reference_env, "g2g_fading", DEFAULT_G2G_FADING)
    if min_elevation_deg is None:
        min_elevation_deg = getattr(reference_env, "min_elevation_deg", None)
    if allow_isl is None:
        allow_isl = getattr(reference_env, "allow_isl", True)
    if candidate_mode is None:
        candidate_mode = getattr(reference_env, "candidate_mode", "nearest")
    if observation_coordinate_profile is None:
        observation_coordinate_profile = getattr(
            reference_env,
            "observation_coordinate_profile",
            LEGACY_COORDINATE_PROFILE,
        )
    if observation_coordinate_reference_longitude_deg is None:
        observation_coordinate_reference_longitude_deg = getattr(
            reference_env,
            "observation_coordinate_reference_longitude_deg",
            None,
        )
    if observation_coordinate_reference_latitude_deg is None:
        observation_coordinate_reference_latitude_deg = getattr(
            reference_env,
            "observation_coordinate_reference_latitude_deg",
            None,
        )
    if observation_coordinate_scale_km is None:
        observation_coordinate_scale_km = getattr(
            reference_env,
            "observation_coordinate_scale_km",
            DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
        )

    env = make_env(
        snapshot,
        action_dim,
        node_types,
        destination_nodes,
        geometry_norm_scale=geometry_norm_scale,
        sync_slot_ms=sync_slot_ms,
        g2g_fading=g2g_fading,
        min_elevation_deg=min_elevation_deg,
        allow_isl=allow_isl,
        candidate_mode=candidate_mode,
        candidate_order_salt=candidate_order_salt,
        observation_coordinate_profile=observation_coordinate_profile,
        observation_coordinate_reference_longitude_deg=(
            observation_coordinate_reference_longitude_deg
        ),
        observation_coordinate_reference_latitude_deg=(
            observation_coordinate_reference_latitude_deg
        ),
        observation_coordinate_scale_km=observation_coordinate_scale_km,
    )
    env.distance = np.copy(reference_env.distance)
    env.distance2 = np.copy(reference_env.distance2)
    env.adjacent = np.copy(reference_env.adjacent)
    env.link_delay = np.copy(reference_env.link_delay)
    return refresh_routing_state(env)


def reset_with_nonzero_packets(env, source_nodes, initial_packet_counts):
    return env.reset_nonempty_packet_sources(source_nodes, initial_packet_counts)


def add_scheduled_packets_if_needed(env, source_nodes, scheduled_packet_batches, next_arrival_batch_idx):
    counts = scheduled_packet_batches[next_arrival_batch_idx]
    current_nodes, added_current_nodes = env.add_scheduled_packets(np.copy(source_nodes), *[int(x) for x in counts])
    return current_nodes, added_current_nodes


def finite_sim_time(env, alg_name):
    sim_time = float(np.sum(env.elapsed_time_history))
    if not np.isfinite(sim_time):
        raise RuntimeError(f"{alg_name}: non-finite simulation time detected: {sim_time}")
    return sim_time


def maybe_add_scheduled_packets(env, current_nodes, source_nodes, scheduled_packet_batches, next_arrival_batch_idx, last_arrival_time_ms, add_interval_ms, alg_name):
    sim_time = finite_sim_time(env, alg_name)
    if sim_time - last_arrival_time_ms > add_interval_ms or len(current_nodes) == 0:
        last_arrival_time_ms = sim_time
        if next_arrival_batch_idx < len(scheduled_packet_batches):
            current_nodes, _ = add_scheduled_packets_if_needed(env, source_nodes, scheduled_packet_batches, next_arrival_batch_idx)
        next_arrival_batch_idx += 1
    return current_nodes, next_arrival_batch_idx, last_arrival_time_ms


def validate_next_hops(env, current_nodes, next_hops, alg_name):
    if len(current_nodes) == 0:
        return
    if len(current_nodes) != len(next_hops):
        raise RuntimeError(f"{alg_name}: current_nodes/next_hops length mismatch.")
    for u, v in zip(current_nodes, next_hops):
        u = int(u)
        v = int(v)
        if v < 0 or v >= int(env.num_nodes):
            raise RuntimeError(f"{alg_name}: invalid next_hops={v} for current node={u}.")
        if not np.isfinite(env.link_delay[u, v]):
            raise RuntimeError(f"{alg_name}: non-finite link delay from {u} to {v}.")


def shortest_path_next_hops(env, current_nodes, path):
    next_hops = -np.ones_like(current_nodes, dtype=np.int32)
    selected_action_indices = np.zeros_like(current_nodes, dtype=np.int32)
    path_by_source = {}
    for p in path:
        p_arr = np.asarray(p, dtype=np.int32)
        if len(p_arr) > 0:
            path_by_source[int(p_arr[0])] = p_arr

    for x in range(len(current_nodes)):
        node = int(current_nodes[x])
        flow_src = int(env.node_table[node, NODE_PACKET_SOURCES_COL][0])
        if flow_src not in path_by_source:
            raise RuntimeError(f"ShortestPath: source {flow_src} not found in path_by_source.")
        p = path_by_source[flow_src]
        positions = np.where(p == node)[0]
        if len(positions) == 0:
            raise RuntimeError(f"ShortestPath: current node {node} not on path for source {flow_src}.")
        pos = int(positions[0])
        if pos + 1 >= len(p):
            raise RuntimeError(f"ShortestPath: current node {node} is already destination.")
        next_hops[x] = int(p[pos + 1])
    return next_hops, selected_action_indices


def get_shortest_paths_or_none(env, source_nodes):
    return compute_shortest_paths(env.link_delay, source_nodes, env.destination_nodes)


def run_shortest_path(env, logger, source_nodes, initial_packet_counts, scheduled_packet_batches, path, max_step, add_interval_ms):
    env.reset_backoff_retry_counter()
    delivered_count = 0
    current_nodes = reset_with_nonzero_packets(env, np.copy(source_nodes), np.copy(initial_packet_counts))
    last_arrival_time_ms = 0.0
    next_arrival_batch_idx = 0

    for t in range(max_step):
        indices = np.random.permutation(len(current_nodes))
        current_nodes = current_nodes[indices]
        env.event_delays = env.event_delays[indices]
        next_hops, selected_action_indices = shortest_path_next_hops(env, current_nodes, path)
        validate_next_hops(env, current_nodes, next_hops, SHORTEST_PATH)
        (
            _transition_delay_cost,
            current_nodes,
            _selected_packet_idx,
            elapsed_time_step,
            packet_loss_count,
            selected_packet_delivered,
            _selected_action_idx,
            _next_valid_action_mask,
            completed_packet_e2e_delay,
            queue_delay_step,
            backoff_delay_step,
            link_delay_step,
            sync_delay_step,
        ) = env.step(current_nodes, next_hops, selected_action_indices)
        current_nodes, next_arrival_batch_idx, last_arrival_time_ms = maybe_add_scheduled_packets(
            env, current_nodes, source_nodes, scheduled_packet_batches,
            next_arrival_batch_idx, last_arrival_time_ms, add_interval_ms, SHORTEST_PATH,
        )
        if selected_packet_delivered:
            delivered_count += 1
        _add_logger_metrics(
            logger,
            completed_packet_e2e_delay,
            0,
            t,
            1,
            0,
            packet_loss_count,
            current_nodes,
            delivered_count,
            elapsed_time_step,
            queue_delay_step,
            backoff_delay_step,
            link_delay_step,
            sync_delay_step,
        )
        if len(current_nodes) == 0:
            break
    return delivered_count


def run_dqn(
    env,
    logger,
    agent,
    source_nodes,
    initial_packet_counts,
    scheduled_packet_batches,
    action_dim,
    max_step,
    add_interval_ms,
    jitter=None,
    batch_forward=True,
    build_observations=None,
    algorithm=DQN_WO_MAC_RANDOM_ID,
):
    env.reset_backoff_retry_counter()
    current_nodes = reset_with_nonzero_packets(env, np.copy(source_nodes), np.copy(initial_packet_counts))
    if jitter is not None:
        jitter.reset_history()

    delivered_count = 0
    last_arrival_time_ms = 0.0
    next_arrival_batch_idx = 0
    if build_observations is None:
        build_observations = env.build_dqn_wo_mac_random_id_macro_observations
    candidate_node_sets, macro_observations = build_observations(current_nodes)

    for t in range(max_step):
        next_hops, selected_action_indices = env.pending_next_hops()
        indices = np.random.permutation(len(current_nodes))
        current_nodes = current_nodes[indices]
        next_hops = next_hops[indices]
        selected_action_indices = selected_action_indices[indices]
        env.event_delays = env.event_delays[indices]
        candidate_node_sets = [candidate_node_sets[c] for c in indices]
        macro_observations = [macro_observations[s] for s in indices]

        select_next_hops_from_candidates(
            env, agent, current_nodes, next_hops, selected_action_indices,
            candidate_node_sets, macro_observations, action_dim,
            batch_forward=batch_forward,
        )

        validate_next_hops(env, current_nodes, next_hops, algorithm)
        (
            _transition_delay_cost,
            current_nodes,
            _selected_packet_idx,
            elapsed_time_step,
            packet_loss_count,
            selected_packet_delivered,
            _selected_action_idx,
            _next_valid_action_mask,
            completed_packet_e2e_delay,
            queue_delay_step,
            backoff_delay_step,
            link_delay_step,
            sync_delay_step,
        ) = env.step(current_nodes, next_hops, selected_action_indices)
        current_nodes, next_arrival_batch_idx, last_arrival_time_ms = maybe_add_scheduled_packets(
            env, current_nodes, source_nodes, scheduled_packet_batches,
            next_arrival_batch_idx, last_arrival_time_ms, add_interval_ms, algorithm,
        )
        if jitter is not None:
            jitter.record()
        if selected_packet_delivered:
            delivered_count += 1
        _add_logger_metrics(
            logger,
            completed_packet_e2e_delay,
            0,
            t,
            1,
            0,
            packet_loss_count,
            current_nodes,
            delivered_count,
            elapsed_time_step,
            queue_delay_step,
            backoff_delay_step,
            link_delay_step,
            sync_delay_step,
        )
        if len(current_nodes) == 0:
            break
        candidate_node_sets, macro_observations = build_observations(current_nodes)
    return delivered_count


def run_graph_policy(
    env,
    logger,
    agent,
    source_nodes,
    initial_packet_counts,
    scheduled_packet_batches,
    action_dim,
    max_step,
    add_interval_ms,
    mode,
    jitter=None,
    batch_forward=True,
):
    alg_name = canonical_algorithm(MODE_ALIASES.get(mode, mode))
    if alg_name not in GRAPH_POLICY_CONFIG:
        raise ValueError(alg_name)
    config = GRAPH_POLICY_CONFIG[alg_name]
    update_obs = getattr(env, config["observation_method"])

    env.reset_backoff_retry_counter()
    current_nodes = reset_with_nonzero_packets(env, np.copy(source_nodes), np.copy(initial_packet_counts))
    if jitter is not None:
        jitter.reset_history()

    delivered_count = 0
    last_arrival_time_ms = 0.0
    next_arrival_batch_idx = 0
    candidate_node_sets, macro_observations, local_adjacencies = update_obs(current_nodes)

    for t in range(max_step):
        next_hops, selected_action_indices = env.pending_next_hops()
        indices = np.random.permutation(len(current_nodes))
        current_nodes = current_nodes[indices]
        next_hops = next_hops[indices]
        selected_action_indices = selected_action_indices[indices]
        env.event_delays = env.event_delays[indices]
        candidate_node_sets = [candidate_node_sets[c] for c in indices]
        macro_observations = [macro_observations[s] for s in indices]
        local_adjacencies = [local_adjacencies[e] for e in indices]

        select_next_hops_from_candidates(
            env, agent, current_nodes, next_hops, selected_action_indices,
            candidate_node_sets, macro_observations, action_dim,
            local_adjacencies=local_adjacencies, batch_forward=batch_forward,
        )

        validate_next_hops(env, current_nodes, next_hops, alg_name)
        (
            _transition_delay_cost,
            current_nodes,
            _selected_packet_idx,
            elapsed_time_step,
            packet_loss_count,
            selected_packet_delivered,
            _selected_action_idx,
            _next_valid_action_mask,
            completed_packet_e2e_delay,
            queue_delay_step,
            backoff_delay_step,
            link_delay_step,
            sync_delay_step,
        ) = env.step(current_nodes, next_hops, selected_action_indices)
        current_nodes, next_arrival_batch_idx, last_arrival_time_ms = maybe_add_scheduled_packets(
            env, current_nodes, source_nodes, scheduled_packet_batches,
            next_arrival_batch_idx, last_arrival_time_ms, add_interval_ms, alg_name,
        )
        if jitter is not None:
            jitter.record()
        if selected_packet_delivered:
            delivered_count += 1
        _add_logger_metrics(
            logger,
            completed_packet_e2e_delay,
            0,
            t,
            1,
            0,
            packet_loss_count,
            current_nodes,
            delivered_count,
            elapsed_time_step,
            queue_delay_step,
            backoff_delay_step,
            link_delay_step,
            sync_delay_step,
        )
        if len(current_nodes) == 0:
            break
        candidate_node_sets, macro_observations, local_adjacencies = update_obs(current_nodes)
    return delivered_count


def make_agent(alg_name, device, action_dim):
    alg_name = canonical_algorithm(alg_name)
    if alg_name == DQN_WO_MAC_RANDOM_ID:
        return DqnModel(
            4 * (action_dim + 1) + 3,
            action_dim,
            gamma=1,
            start_epsilon=0,
            end_epsilon=0,
            device=device,
            batch_size=32,
            tau=0,
            learning_rate=0,
        )
    if alg_name == GAT_NO_PE_WO_MAC_RANDOM_ID:
        return GatNoPeQNetwork(
            4,
            action_dim,
            gamma=1,
            start_epsilon=0,
            end_epsilon=0,
            device=device,
            batch_size=32,
            tau=0,
            learning_rate=0,
        )
    if alg_name in (AMG_RANDOM_ID, AMG_SYNC_RANDOM_ID):
        return GraphSageQNetwork(17, action_dim, gamma=1, start_epsilon=0, end_epsilon=0, device=device,
                                 batch_size=32, tau=0, learning_rate=0)
    if alg_name == AMG_WO_MAC_RANDOM_ID:
        return GraphSageQNetwork(11, action_dim, gamma=1, start_epsilon=0, end_epsilon=0, device=device,
                                 batch_size=32, tau=0, learning_rate=0)
    if alg_name == AMG_TOPOLOGY_ONLY_RANDOM_ID:
        return GraphSageQNetwork(9, action_dim, gamma=1, start_epsilon=0, end_epsilon=0, device=device,
                                 batch_size=32, tau=0, learning_rate=0)
    if alg_name == GAT_NO_PE_RANDOM_ID:
        return GatNoPeQNetwork(7, action_dim, gamma=1, start_epsilon=0, end_epsilon=0, device=device,
                               batch_size=32, tau=0, learning_rate=0)
    raise ValueError(alg_name)


def load_agents(args, device, action_dim):
    agents = {}
    algorithms = {canonical_algorithm(a) for a in args.algorithms}
    for algorithm in algorithms:
        if algorithm == SHORTEST_PATH:
            continue
        attr = CHECKPOINT_ATTRS[algorithm]
        checkpoint = getattr(args, attr, DEFAULT_CHECKPOINTS[algorithm])
        validate_checkpoint_coordinate_profile(
            checkpoint,
            getattr(
                args,
                "observation_coordinate_profile",
                LEGACY_COORDINATE_PROFILE,
            ),
            reference_longitude_deg=getattr(
                args,
                "observation_coordinate_reference_longitude_deg",
                None,
            ),
            reference_latitude_deg=getattr(
                args,
                "observation_coordinate_reference_latitude_deg",
                None,
            ),
            scale_km=getattr(
                args,
                "observation_coordinate_scale_km",
                DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
            ),
        )
        print(f"Loading {algorithm} checkpoint: {checkpoint}", flush=True)
        agents[algorithm] = make_agent(algorithm, device, action_dim)
        agents[algorithm].load(path=checkpoint)
    return agents


def run_one_algorithm(alg, env, logger, agents, source_nodes, initial_packet_counts, scheduled_packet_batches, paths, args, action_dim, jitter=None):
    alg = canonical_algorithm(alg)
    if alg == SHORTEST_PATH:
        delivered_count = run_shortest_path(
            env, logger, source_nodes, initial_packet_counts,
            scheduled_packet_batches, paths, args.max_step, args.add_interval_ms,
        )
    elif alg == DQN_WO_MAC_RANDOM_ID:
        delivered_count = run_dqn(
            env,
            logger,
            agents[alg],
            source_nodes,
            initial_packet_counts,
            scheduled_packet_batches,
            action_dim,
            args.max_step,
            args.add_interval_ms,
            jitter=jitter,
            batch_forward=getattr(args, "batch_forward", True),
            build_observations=env.build_dqn_wo_mac_random_id_macro_observations,
            algorithm=alg,
        )
    elif alg in GRAPH_POLICY_CONFIG:
        delivered_count = run_graph_policy(
            env,
            logger,
            agents[alg],
            source_nodes,
            initial_packet_counts,
            scheduled_packet_batches,
            action_dim,
            args.max_step,
            args.add_interval_ms,
            mode=alg,
            jitter=jitter,
            batch_forward=getattr(args, "batch_forward", True),
        )
    else:
        raise ValueError(alg)
    return delivered_count, logger.latest()
