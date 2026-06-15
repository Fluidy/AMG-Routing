"""Measure routing decision latency without running full routing episodes."""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

from amg_routing.runtime import apply_runtime_env, resolve_g2g_fading, set_runtime_env_defaults

set_runtime_env_defaults(1)

import numpy as np
import torch

from amg_routing.algorithms.ablations import PUBLIC_ABLATION_ALGORITHMS
from amg_routing.algorithms.registry import PUBLIC_LEARNED_ALGORITHMS
from amg_routing.env import NODE_PACKET_DESTINATIONS_COL, SaginRoutingEnv
from amg_routing.evaluation.failures import exception_message
from amg_routing.evaluation.rollout import make_agent
from amg_routing.names import (
    AMG_RANDOM_ID,
    AMG_SYNC_RANDOM_ID,
    AMG_TOPOLOGY_ONLY_RANDOM_ID,
    AMG_WO_MAC_RANDOM_ID,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    SHORTEST_PATH,
    canonical_algorithm,
    display_name,
)
from amg_routing.paper_defaults import PAPER_DEFAULT_CHECKPOINT_DIR
from amg_routing.results import args_metadata, write_standard_outputs
from amg_routing.seed import set_global_seed
from amg_routing.snapshots import (
    DEFAULT_BASE_SNAPSHOT,
    build_node_types,
    compute_shortest_paths,
    default_scaled_snapshot_path,
    source_destination_pools,
)
from amg_routing.torch_utils import configure_torch_threads
from amg_routing.validation.checkpoint_outputs import load_selected_checkpoint_payload, selected_checkpoint_paths


DEFAULT_POLICY_ALGORITHMS = list(PUBLIC_LEARNED_ALGORITHMS)
POLICY_ALGORITHMS = list(dict.fromkeys([*PUBLIC_LEARNED_ALGORITHMS, *PUBLIC_ABLATION_ALGORITHMS]))
BENCHMARK_ALGORITHMS = [SHORTEST_PATH] + POLICY_ALGORITHMS
SELECTED_CHECKPOINT_KEYS = {
    DQN_WO_MAC_RANDOM_ID: "dqn_wo_mac_random_id",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "gat_nope_wo_mac_random_id",
    AMG_RANDOM_ID: "amg_random_id",
    AMG_WO_MAC_RANDOM_ID: "amg_wo_mac_random_id",
    AMG_TOPOLOGY_ONLY_RANDOM_ID: "amg_topology_only_random_id",
    AMG_SYNC_RANDOM_ID: "amg_sync_random_id",
    GAT_NO_PE_RANDOM_ID: "gat_nope_random_id",
}
CHECKPOINT_ATTRS = {
    DQN_WO_MAC_RANDOM_ID: "dqn_wo_mac_random_id_ckpt",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "gat_nope_wo_mac_random_id_ckpt",
    AMG_RANDOM_ID: "amg_random_id_ckpt",
    AMG_WO_MAC_RANDOM_ID: "amg_wo_mac_random_id_ckpt",
    AMG_TOPOLOGY_ONLY_RANDOM_ID: "amg_topology_only_random_id_ckpt",
    AMG_SYNC_RANDOM_ID: "amg_sync_random_id_ckpt",
    GAT_NO_PE_RANDOM_ID: "gat_nope_random_id_ckpt",
}


@dataclass
class DecisionSample:
    macro_observation: np.ndarray
    adjacency: np.ndarray | None
    valid_action_mask: np.ndarray
    snapshot_idx: int
    flow_idx: int
    candidate_count: int


@dataclass
class ShortestPathSample:
    link_delay: np.ndarray
    source_nodes: np.ndarray
    destination_nodes: np.ndarray
    current_nodes: np.ndarray
    paths: list[np.ndarray]
    snapshot_idx: int
    flow_count: int


def parse_algorithms(values):
    algorithms = [canonical_algorithm(v) for v in values]
    unknown = [v for v in algorithms if v not in BENCHMARK_ALGORITHMS]
    if unknown:
        raise ValueError(f"Benchmark supports these algorithms: {BENCHMARK_ALGORITHMS}; got {unknown}")
    return algorithms


def policy_algorithms(algorithms):
    return [algorithm for algorithm in algorithms if algorithm in POLICY_ALGORITHMS]


def geometry_norm_scale_for_scale(value, scale):
    text = str(value).strip().lower()
    if text == "auto":
        return float(scale)
    norm_scale = float(text)
    if norm_scale <= 0:
        raise ValueError("--geometry-norm-scale must be > 0 or auto")
    return norm_scale


def snapshot_path_for_args(args):
    if args.snapshot_path:
        return args.snapshot_path
    if int(args.scale) == 1:
        return DEFAULT_BASE_SNAPSHOT
    return default_scaled_snapshot_path(int(args.scale))


def endpoint_pools_for_args(args):
    if int(args.scale) == 1:
        source_pool = np.arange(0, int(args.source_pool_size), dtype=np.int32)
        destination_pool = np.arange(int(args.dest_start), int(args.dest_end), dtype=np.int32)
        return source_pool, destination_pool
    pool_size = None if int(args.endpoint_pool_size) <= 0 else int(args.endpoint_pool_size)
    return source_destination_pools(
        int(args.scale),
        num_flows=int(args.num_flows),
        pool_size=pool_size,
        endpoint_mode=args.endpoint_mode,
        corner_block_cells=None,
    )


def make_env(snapshot, args, destination_nodes):
    node_types = build_node_types(snapshot, num_satellites=int(args.num_satellites))
    return SaginRoutingEnv(
        np.copy(snapshot),
        int(args.action_dim),
        node_types,
        destination_nodes=np.asarray(destination_nodes, dtype=np.int32),
        geometry_norm_scale=geometry_norm_scale_for_scale(args.geometry_norm_scale, args.scale),
        g2g_fading=bool(args.g2g_fading),
    )


def build_macro_observations_for_algorithm(env, current_nodes, algorithm):
    if algorithm == DQN_WO_MAC_RANDOM_ID:
        candidates, macro_observations = env.build_dqn_wo_mac_random_id_macro_observations(current_nodes)
        return candidates, macro_observations, [None] * len(macro_observations)
    if algorithm == AMG_RANDOM_ID:
        return env.build_amg_random_id_macro_observations(current_nodes)
    if algorithm == AMG_WO_MAC_RANDOM_ID:
        return env.build_amg_wo_mac_random_id_macro_observations(current_nodes)
    if algorithm == AMG_TOPOLOGY_ONLY_RANDOM_ID:
        return env.build_amg_topology_only_random_id_macro_observations(current_nodes)
    if algorithm == AMG_SYNC_RANDOM_ID:
        return env.build_amg_random_id_macro_observations(current_nodes)
    if algorithm == GAT_NO_PE_RANDOM_ID:
        return env.build_gat_random_id_macro_observations(current_nodes)
    if algorithm == GAT_NO_PE_WO_MAC_RANDOM_ID:
        return env.build_gat_wo_mac_random_id_macro_observations(current_nodes)
    raise ValueError(algorithm)


def collect_decision_samples(args, algorithms):
    snapshot_path = snapshot_path_for_args(args)
    if not os.path.exists(snapshot_path):
        raise FileNotFoundError(f"Missing snapshot file: {snapshot_path}")

    snapshots = np.load(snapshot_path, allow_pickle=True)
    test_start = int(args.test_start)
    test_end = int(args.test_end) if int(args.test_end) > 0 else len(snapshots)
    if test_start < 0 or test_end > len(snapshots) or test_start >= test_end:
        raise ValueError(f"Invalid snapshot range [{test_start}, {test_end}) for {len(snapshots)} snapshots.")

    rng = np.random.RandomState(int(args.seed))
    source_pool, destination_pool = endpoint_pools_for_args(args)
    policy_algs = policy_algorithms(algorithms)
    include_shortest_path = SHORTEST_PATH in algorithms
    samples = {alg: [] for alg in policy_algs}
    shortest_path_samples = []
    observation_rows = []
    plan = []
    attempts = 0
    max_attempts = int(args.num_samples) * int(args.max_attempts_factor)

    def complete():
        policy_complete = all(len(samples[alg]) >= int(args.num_samples) for alg in policy_algs)
        shortest_path_complete = (
            len(shortest_path_samples) >= int(args.num_samples)
            if include_shortest_path else True
        )
        return policy_complete and shortest_path_complete

    while not complete():
        attempts += 1
        if attempts > max_attempts:
            counts = {alg: len(rows) for alg, rows in samples.items()}
            if include_shortest_path:
                counts[SHORTEST_PATH] = len(shortest_path_samples)
            raise RuntimeError(f"Could not collect enough benchmark samples. counts={counts}, attempts={attempts}")

        split_idx = int(rng.randint(test_end - test_start))
        global_idx = int(test_start + split_idx)
        snapshot = snapshots[global_idx]
        source_nodes = rng.choice(source_pool, int(args.num_flows), replace=False).astype(np.int32)
        destination_nodes = rng.choice(destination_pool, int(args.num_flows), replace=False).astype(np.int32)

        env = make_env(snapshot, args, destination_nodes)
        current_nodes = env.reset(source_nodes, np.ones(int(args.num_flows), dtype=np.int32))
        plan.append({
            "attempt": int(attempts),
            "global_snapshot_idx": global_idx,
            "source_nodes": [int(x) for x in source_nodes],
            "destination_nodes": [int(x) for x in destination_nodes],
        })

        if include_shortest_path and len(shortest_path_samples) < int(args.num_samples):
            paths = compute_shortest_paths(env.link_delay, source_nodes, destination_nodes)
            if paths is not None:
                shortest_path_samples.append(ShortestPathSample(
                    link_delay=np.asarray(env.link_delay, dtype=np.float32).copy(),
                    source_nodes=np.asarray(source_nodes, dtype=np.int32).copy(),
                    destination_nodes=np.asarray(destination_nodes, dtype=np.int32).copy(),
                    current_nodes=np.asarray(current_nodes, dtype=np.int32).copy(),
                    paths=[np.asarray(path, dtype=np.int32).copy() for path in paths],
                    snapshot_idx=global_idx,
                    flow_count=int(len(source_nodes)),
                ))

        for algorithm in policy_algs:
            if len(samples[algorithm]) >= int(args.num_samples):
                continue

            start_ns = time.perf_counter_ns()
            candidates, macro_observations, adjacencies = build_macro_observations_for_algorithm(env, current_nodes, algorithm)
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6
            per_flow_ms = elapsed_ms / max(len(current_nodes), 1)
            observation_rows.append({
                "algorithm": algorithm,
                "algorithm_display": display_name(algorithm),
                "metric": "observation_build",
                "batch_size": 1,
                "repeat": len(observation_rows) + 1,
                "calls_per_repeat": 1,
                "latency_ms_per_batch": per_flow_ms,
                "latency_ms_per_decision": per_flow_ms,
                "snapshot_idx": global_idx,
                "flow_idx": -1,
                "candidate_count": np.nan,
                "status": "ok",
            })

            flow_order = np.arange(len(current_nodes))
            for flow_idx in flow_order:
                if len(samples[algorithm]) >= int(args.num_samples):
                    break
                candidate_list = candidates[int(flow_idx)]
                if len(candidate_list) == 0:
                    continue
                destination = int(env.node_table[int(current_nodes[int(flow_idx)]), NODE_PACKET_DESTINATIONS_COL][0])
                if not args.include_direct_destination and destination in candidate_list:
                    continue
                valid_action_mask = np.zeros(int(args.action_dim), dtype=np.float32)
                valid_action_mask[: len(candidate_list)] = 1.0
                samples[algorithm].append(DecisionSample(
                    macro_observation=np.asarray(macro_observations[int(flow_idx)], dtype=np.float32).copy(),
                    adjacency=None if adjacencies[int(flow_idx)] is None else np.asarray(adjacencies[int(flow_idx)], dtype=np.float32).copy(),
                    valid_action_mask=valid_action_mask,
                    snapshot_idx=global_idx,
                    flow_idx=int(flow_idx),
                    candidate_count=int(len(candidate_list)),
                ))

    return samples, shortest_path_samples, observation_rows, {
        "snapshot_path": snapshot_path,
        "test_start": test_start,
        "test_end": test_end,
        "attempts": attempts,
        "plan": plan,
    }


def resolve_checkpoint(args, algorithm):
    defaults = {
        DQN_WO_MAC_RANDOM_ID: "model_dqn_wo_mac_random_id001",
        GAT_NO_PE_WO_MAC_RANDOM_ID: "model_gat_nope_wo_mac_random_id001",
        AMG_RANDOM_ID: "model_amg_random_id001",
        AMG_WO_MAC_RANDOM_ID: "model_amg_wo_mac_random_id001",
        AMG_TOPOLOGY_ONLY_RANDOM_ID: "model_amg_topology_only_random_id001",
        AMG_SYNC_RANDOM_ID: "model_amg_sync_random_id001",
        GAT_NO_PE_RANDOM_ID: "model_gat_nope_random_id001",
    }
    attr = CHECKPOINT_ATTRS.get(algorithm)
    if attr is None:
        raise ValueError(algorithm)
    return getattr(args, attr) or str(Path(args.checkpoint_dir) / defaults[algorithm])


def apply_selected_checkpoints(args):
    if not args.selected_checkpoints:
        return
    selected_payload = load_selected_checkpoint_payload(args.selected_checkpoints)
    required_keys = [
        SELECTED_CHECKPOINT_KEYS[algorithm]
        for algorithm in policy_algorithms(args.algorithms)
        if algorithm in SELECTED_CHECKPOINT_KEYS
    ]
    selected_paths = selected_checkpoint_paths(selected_payload, required=required_keys)
    for algorithm, key in SELECTED_CHECKPOINT_KEYS.items():
        if key in selected_paths:
            setattr(args, CHECKPOINT_ATTRS[algorithm], selected_paths[key])
    print(f"[INFO] Loaded selected checkpoints from {args.selected_checkpoints}", flush=True)


def load_agents(args, algorithms, device):
    agents = {}
    checkpoints = {}
    for algorithm in algorithms:
        agent = make_agent(algorithm, device, int(args.action_dim))
        agent.q_net.eval()
        agent.target_q_net.eval()
        checkpoint = resolve_checkpoint(args, algorithm)
        if checkpoint and Path(checkpoint).exists():
            try:
                agent.load(checkpoint)
                checkpoint_status = "loaded"
                checkpoint_error = ""
            except Exception as exc:
                if args.require_checkpoints:
                    raise
                checkpoint_status = "incompatible_random_weights"
                checkpoint_error = exception_message(exc)
                print(
                    f"[WARN] Could not load checkpoint for {algorithm}; benchmarking randomly initialized weights: "
                    f"{checkpoint} ({checkpoint_error})",
                    flush=True,
                )
                agent = make_agent(algorithm, device, int(args.action_dim))
        elif args.require_checkpoints:
            raise FileNotFoundError(f"Missing checkpoint for {algorithm}: {checkpoint}")
        else:
            checkpoint_status = "random_weights"
            checkpoint_error = ""
            print(f"[WARN] Missing checkpoint for {algorithm}; benchmarking randomly initialized weights: {checkpoint}", flush=True)
        agent.q_net.eval()
        agent.target_q_net.eval()
        agents[algorithm] = agent
        checkpoints[algorithm] = {"path": checkpoint, "status": checkpoint_status, "error": checkpoint_error}
    return agents, checkpoints


def synchronize_if_needed(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def cycle_sample(samples, index):
    return samples[int(index) % len(samples)]


def shortest_path_next_hops_from_sample(sample):
    path_by_source = {}
    for path in sample.paths:
        path_arr = np.asarray(path, dtype=np.int32)
        if len(path_arr) > 0:
            path_by_source[int(path_arr[0])] = path_arr

    next_hops = -np.ones(len(sample.current_nodes), dtype=np.int32)
    for idx, node in enumerate(sample.current_nodes):
        node = int(node)
        flow_src = int(sample.source_nodes[idx])
        path = path_by_source[flow_src]
        positions = np.where(path == node)[0]
        if len(positions) == 0 or int(positions[0]) + 1 >= len(path):
            raise RuntimeError(f"ShortestPath lookup failed for source={flow_src}, current={node}.")
        next_hops[idx] = int(path[int(positions[0]) + 1])
    return next_hops


def warmup_shortest_path_compute(samples, iterations):
    for idx in range(int(iterations)):
        sample = cycle_sample(samples, idx)
        paths = compute_shortest_paths(sample.link_delay, sample.source_nodes, sample.destination_nodes)
        if paths is None:
            raise RuntimeError("ShortestPath warmup found an unreachable sample that passed collection.")


def warmup_shortest_path_lookup(samples, iterations):
    for idx in range(int(iterations)):
        shortest_path_next_hops_from_sample(cycle_sample(samples, idx))


def time_shortest_path_compute(samples, args):
    warmup_shortest_path_compute(samples, int(args.warmup))
    rows = []
    cursor = 0
    for repeat in range(int(args.repeats)):
        start_ns = time.perf_counter_ns()
        last_sample = None
        for _ in range(int(args.calls_per_repeat)):
            sample = cycle_sample(samples, cursor)
            last_sample = sample
            paths = compute_shortest_paths(sample.link_delay, sample.source_nodes, sample.destination_nodes)
            if paths is None:
                raise RuntimeError("ShortestPath timing found an unreachable sample that passed collection.")
            cursor += 1
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6
        calls = max(int(args.calls_per_repeat), 1)
        flow_count = max(int(last_sample.flow_count) if last_sample else 1, 1)
        rows.append({
            "algorithm": SHORTEST_PATH,
            "algorithm_display": display_name(SHORTEST_PATH),
            "metric": "shortest_path_compute",
            "batch_size": flow_count,
            "repeat": repeat + 1,
            "calls_per_repeat": int(args.calls_per_repeat),
            "latency_ms_per_batch": elapsed_ms / calls,
            "latency_ms_per_decision": elapsed_ms / (calls * flow_count),
            "snapshot_idx": int(last_sample.snapshot_idx) if last_sample else -1,
            "flow_idx": -1,
            "candidate_count": flow_count,
            "status": "ok",
        })
    print(f"[OK] {SHORTEST_PATH}: measured shortest_path_compute", flush=True)
    return rows


def time_shortest_path_lookup(samples, args):
    warmup_shortest_path_lookup(samples, int(args.warmup))
    rows = []
    cursor = 0
    for repeat in range(int(args.repeats)):
        start_ns = time.perf_counter_ns()
        last_sample = None
        for _ in range(int(args.calls_per_repeat)):
            sample = cycle_sample(samples, cursor)
            last_sample = sample
            shortest_path_next_hops_from_sample(sample)
            cursor += 1
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6
        calls = max(int(args.calls_per_repeat), 1)
        flow_count = max(int(last_sample.flow_count) if last_sample else 1, 1)
        rows.append({
            "algorithm": SHORTEST_PATH,
            "algorithm_display": display_name(SHORTEST_PATH),
            "metric": "shortest_path_next_hop",
            "batch_size": flow_count,
            "repeat": repeat + 1,
            "calls_per_repeat": int(args.calls_per_repeat),
            "latency_ms_per_batch": elapsed_ms / calls,
            "latency_ms_per_decision": elapsed_ms / (calls * flow_count),
            "snapshot_idx": int(last_sample.snapshot_idx) if last_sample else -1,
            "flow_idx": -1,
            "candidate_count": flow_count,
            "status": "ok",
        })
    print(f"[OK] {SHORTEST_PATH}: measured shortest_path_next_hop", flush=True)
    return rows


def take_policy_action(agent, sample):
    if sample.adjacency is None:
        agent.take_action(sample.macro_observation, sample.valid_action_mask)
    else:
        agent.take_action(sample.macro_observation, sample.adjacency, sample.valid_action_mask)


def take_policy_actions(agent, batch):
    macro_observations = [s.macro_observation for s in batch]
    valid_action_masks = [s.valid_action_mask for s in batch]
    if batch[0].adjacency is None:
        agent.take_actions(macro_observations, valid_action_masks)
    else:
        agent.take_actions(macro_observations, [s.adjacency for s in batch], valid_action_masks)


def warmup_single(agent, samples, device, iterations):
    for idx in range(int(iterations)):
        sample = cycle_sample(samples, idx)
        take_policy_action(agent, sample)
    synchronize_if_needed(device)


def time_single_decisions(agent, algorithm, samples, args, device):
    warmup_single(agent, samples, device, int(args.warmup))
    rows = []
    total_calls = int(args.repeats) * int(args.calls_per_repeat)
    cursor = 0
    for repeat in range(int(args.repeats)):
        start_ns = time.perf_counter_ns()
        last_sample = None
        for _ in range(int(args.calls_per_repeat)):
            sample = cycle_sample(samples, cursor)
            last_sample = sample
            take_policy_action(agent, sample)
            cursor += 1
        synchronize_if_needed(device)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6
        rows.append({
            "algorithm": algorithm,
            "algorithm_display": display_name(algorithm),
            "metric": "model_single",
            "batch_size": 1,
            "repeat": repeat + 1,
            "calls_per_repeat": int(args.calls_per_repeat),
            "latency_ms_per_batch": elapsed_ms,
            "latency_ms_per_decision": elapsed_ms / max(int(args.calls_per_repeat), 1),
            "snapshot_idx": int(last_sample.snapshot_idx) if last_sample else -1,
            "flow_idx": int(last_sample.flow_idx) if last_sample else -1,
            "candidate_count": int(last_sample.candidate_count) if last_sample else 0,
            "status": "ok",
        })
    print(f"[OK] {algorithm}: measured {total_calls} single decisions", flush=True)
    return rows


def warmup_batch(agent, samples, batch_size, device, iterations):
    for idx in range(int(iterations)):
        batch = [cycle_sample(samples, idx * batch_size + j) for j in range(batch_size)]
        take_policy_actions(agent, batch)
    synchronize_if_needed(device)


def time_batch_decisions(agent, algorithm, samples, args, device, batch_size):
    batch_size = int(batch_size)
    warmup_batch(agent, samples, batch_size, device, max(1, int(args.warmup) // max(batch_size, 1)))
    rows = []
    cursor = 0
    for repeat in range(int(args.repeats)):
        start_ns = time.perf_counter_ns()
        last_sample = None
        for _ in range(int(args.calls_per_repeat)):
            batch = [cycle_sample(samples, cursor + j) for j in range(batch_size)]
            last_sample = batch[-1]
            take_policy_actions(agent, batch)
            cursor += batch_size
        synchronize_if_needed(device)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6
        decisions = max(batch_size * int(args.calls_per_repeat), 1)
        rows.append({
            "algorithm": algorithm,
            "algorithm_display": display_name(algorithm),
            "metric": "model_batch",
            "batch_size": batch_size,
            "repeat": repeat + 1,
            "calls_per_repeat": int(args.calls_per_repeat),
            "latency_ms_per_batch": elapsed_ms / max(int(args.calls_per_repeat), 1),
            "latency_ms_per_decision": elapsed_ms / decisions,
            "snapshot_idx": int(last_sample.snapshot_idx) if last_sample else -1,
            "flow_idx": int(last_sample.flow_idx) if last_sample else -1,
            "candidate_count": int(last_sample.candidate_count) if last_sample else 0,
            "status": "ok",
        })
    print(f"[OK] {algorithm}: measured batch_size={batch_size}", flush=True)
    return rows


def parameter_count(agent):
    return int(sum(p.numel() for p in agent.q_net.parameters()))


def summarize(rows, agents):
    grouped = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        key = (row["algorithm"], row["metric"], int(row["batch_size"]))
        grouped.setdefault(key, []).append(row)

    summary = []
    for (algorithm, metric, batch_size), group in sorted(grouped.items()):
        values = np.asarray([float(r["latency_ms_per_decision"]) for r in group], dtype=float)
        batch_values = np.asarray([float(r["latency_ms_per_batch"]) for r in group], dtype=float)
        values = values[np.isfinite(values)]
        batch_values = batch_values[np.isfinite(batch_values)]
        if len(values) == 0:
            continue
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        sem = float(std / math.sqrt(len(values))) if len(values) > 1 else 0.0
        summary.append({
            "algorithm": algorithm,
            "algorithm_display": display_name(algorithm),
            "metric": metric,
            "batch_size": int(batch_size),
            "num_repeats": int(len(values)),
            "parameter_count": parameter_count(agents[algorithm]) if algorithm in agents else "",
            "latency_ms_mean": mean,
            "latency_ms_std": std,
            "latency_ms_sem": sem,
            "latency_ms_p50": float(np.percentile(values, 50)),
            "latency_ms_p95": float(np.percentile(values, 95)),
            "latency_ms_per_batch_mean": float(np.mean(batch_values)) if len(batch_values) else np.nan,
            "decisions_per_second": float(1000.0 / mean) if mean > 0 else np.nan,
        })
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results/benchmark/inference_latency")
    parser.add_argument("--snapshot-path", default=None)
    parser.add_argument("--checkpoint-dir", default=PAPER_DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--dqn-wo-mac-random-id-ckpt", default=None)
    parser.add_argument("--amg-random-id-ckpt", default=None)
    parser.add_argument("--amg-wo-mac-random-id-ckpt", default=None)
    parser.add_argument("--amg-topology-only-random-id-ckpt", default=None)
    parser.add_argument("--amg-sync-random-id-ckpt", default=None)
    parser.add_argument("--gat-nope-random-id-ckpt", default=None)
    parser.add_argument("--gat-nope-wo-mac-random-id-ckpt", default=None)
    parser.add_argument("--selected-checkpoints", default=None,
                        help="selected_checkpoints JSON produced by validation; overrides checkpoint paths for requested policy algorithms.")
    parser.add_argument("--require-checkpoints", action="store_true")

    parser.add_argument("--algorithms", nargs="+", default=DEFAULT_POLICY_ALGORITHMS)
    parser.add_argument("--scale", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--geometry-norm-scale", default="auto")
    parser.add_argument("--test-start", type=int, default=4500)
    parser.add_argument("--test-end", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--max-attempts-factor", type=int, default=200)
    parser.add_argument("--include-direct-destination", action="store_true",
                        help="Include cases where the destination is directly reachable and would normally bypass the policy.")

    parser.add_argument("--num-flows", type=int, default=6)
    parser.add_argument("--source-pool-size", type=int, default=30)
    parser.add_argument("--dest-start", type=int, default=78)
    parser.add_argument("--dest-end", type=int, default=108)
    parser.add_argument("--endpoint-mode", choices=["corner_block", "extreme"], default="corner_block")
    parser.add_argument("--endpoint-pool-size", type=int, default=0)
    parser.add_argument("--num-satellites", type=int, default=3)
    parser.add_argument("--action-dim", type=int, default=10)
    parser.add_argument("--no-g2g-fading", action="store_true",
                        help="Disable fading and use deterministic ground-to-ground links.")
    parser.add_argument("--g2g-fading", action="store_true",
                        help="Enable random ground-to-ground NLOS fading. This is the default.")

    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--calls-per-repeat", type=int, default=20)
    parser.add_argument("--batch-sizes", nargs="*", type=int, default=[],
                        help="Optional extra batched take_actions measurements. Single-decision timing is always measured.")
    return parser.parse_args()


def main():
    args = parse_args()
    args.algorithms = parse_algorithms(args.algorithms)
    args.g2g_fading = resolve_g2g_fading(args.g2g_fading, args.no_g2g_fading)
    apply_selected_checkpoints(args)
    apply_runtime_env(force_cpu=args.force_cpu, num_threads=args.torch_threads)
    set_global_seed(args.seed)
    configure_torch_threads(int(args.torch_threads), interop_threads=1)

    use_cuda = args.device == "cuda" and not args.force_cpu and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        print("[WARN] CUDA requested but unavailable or disabled; using CPU.", flush=True)
    print(
        f"[CONFIG] algorithms={args.algorithms}, device={device}, torch_threads={args.torch_threads}, "
        f"samples={args.num_samples}, repeats={args.repeats}, calls_per_repeat={args.calls_per_repeat}",
        flush=True,
    )

    policy_algs = policy_algorithms(args.algorithms)
    samples, shortest_path_samples, observation_rows, plan = collect_decision_samples(args, args.algorithms)
    sample_counts = [f"{alg}={len(samples[alg])}" for alg in policy_algs]
    if SHORTEST_PATH in args.algorithms:
        sample_counts.insert(0, f"{SHORTEST_PATH}={len(shortest_path_samples)}")
    print("[OK] Collected samples: " + ", ".join(sample_counts), flush=True)

    agents, checkpoints = load_agents(args, policy_algs, device)
    raw_rows = list(observation_rows)
    if SHORTEST_PATH in args.algorithms:
        raw_rows.extend(time_shortest_path_compute(shortest_path_samples, args))
        raw_rows.extend(time_shortest_path_lookup(shortest_path_samples, args))
    for algorithm in policy_algs:
        raw_rows.extend(time_single_decisions(agents[algorithm], algorithm, samples[algorithm], args, device))
        for batch_size in args.batch_sizes:
            if int(batch_size) <= 0:
                raise ValueError(f"Invalid batch size: {batch_size}")
            raw_rows.extend(time_batch_decisions(agents[algorithm], algorithm, samples[algorithm], args, device, int(batch_size)))

    metadata = args_metadata(
        args,
        experiment="inference_latency",
        scenario=f"scale_{int(args.scale)}x",
        extra={
            "device": str(device),
            "checkpoints": checkpoints,
            "benchmark_scope": (
                "Neural model decision timing excludes full episode simulation, packet arrivals, logging, and env.step. "
                "Observation build timing is reported separately. ShortestPath reports path-computation and "
                "known-path next-hop lookup timing as separate classical-baseline metrics."
            ),
        },
    )
    plan_payload = {
        "metadata": {
            "snapshot_path": plan["snapshot_path"],
            "test_start": plan["test_start"],
            "test_end": plan["test_end"],
            "attempts": plan["attempts"],
            "num_samples": int(args.num_samples),
        },
        "plan": plan["plan"],
    }
    summary_rows = summarize(raw_rows, agents)
    write_standard_outputs(
        args.results_dir,
        raw_rows=raw_rows,
        summary_rows=summary_rows,
        plan=plan_payload,
        metadata=metadata,
    )
    print(f"[OK] Saved benchmark outputs to {args.results_dir}", flush=True)


if __name__ == "__main__":
    main()
