"""Evaluate the three-domain 600 km bent-pipe scenario on held-out TLE epochs."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from amg_routing.algorithms.registry import PUBLIC_MAIN_ALGORITHMS
from amg_routing.evaluation.checkpoints import (
    MAIN_CHECKPOINT_ATTRS,
    add_main_checkpoint_args,
    apply_selected_main_checkpoints,
)
from amg_routing.evaluation.rollout import (
    InMemoryLogger,
    load_agents,
    make_env,
    make_env_with_reference_channel,
    run_one_algorithm,
)
from amg_routing.names import canonical_algorithm
from amg_routing.observation_coordinates import (
    DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
    LEGACY_COORDINATE_PROFILE,
    OBSERVATION_COORDINATE_PROFILES,
    WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE,
    coordinate_profile_metadata,
    wide_area_reference_from_metadata,
)
from amg_routing.results import args_metadata, write_standard_outputs
from amg_routing.runtime import apply_runtime_env, resolve_g2g_fading
from amg_routing.seed import set_global_seed
from amg_routing.snapshots import build_node_types, compute_shortest_paths
from amg_routing.traffic import make_poisson_arrival_counts
from amg_routing.wide_area_flows import (
    balanced_flow_pools_from_metadata,
    flow_pools_for_episode,
    flow_role_summary,
)


DEFAULT_ALGORITHMS = tuple(PUBLIC_MAIN_ALGORITHMS)
DEFAULT_LAMBDA_RATES = (50.0, 100.0, 150.0, 200.0)
DEFAULT_WIDE_CHECKPOINT_ROOT = "results/train/wide_area_600km/checkpoints"


def lambda_rate_seed_slot(lambda_rate):
    """Keep a load's rollout seed stable when evaluating a subset of loads."""
    lambda_rate = float(lambda_rate)
    for slot, default_rate in enumerate(DEFAULT_LAMBDA_RATES):
        if np.isclose(lambda_rate, default_rate, rtol=0.0, atol=1e-12):
            return int(slot)
    # Reserve non-overlapping deterministic slots for non-standard loads.
    return int(len(DEFAULT_LAMBDA_RATES) + round(lambda_rate * 1000.0))


def parse_algorithms(items):
    if not items:
        return DEFAULT_ALGORITHMS
    requested = {canonical_algorithm(item) for item in items}
    unknown = sorted(requested - set(DEFAULT_ALGORITHMS))
    if unknown:
        raise ValueError(
            f"Unknown algorithm(s): {', '.join(unknown)}. "
            f"Choices: {', '.join(DEFAULT_ALGORITHMS)}"
        )
    return tuple(algorithm for algorithm in DEFAULT_ALGORITHMS if algorithm in requested)


def _load_scenario_metadata(snapshot_path, metadata_path=None):
    metadata_file = Path(metadata_path) if metadata_path else Path(snapshot_path).with_suffix(".json")
    if not metadata_file.exists():
        raise FileNotFoundError(f"Missing wide-area snapshot metadata: {metadata_file}")
    with metadata_file.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    required = (
        "snapshot_tle_epoch_indices",
        "tle_epoch_timestamps",
        "train_split",
        "train_tle_epochs",
        "test_tle_epochs",
        "flow_pools",
    )
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(f"Wide-area metadata is missing required keys: {missing}")
    return metadata, metadata_file


def _sample_unique_role_nodes(rng, flow_pools, key):
    selected = []
    used = set()
    for flow_index, role in enumerate(flow_pools):
        pool = np.asarray(role[key], dtype=np.int32)
        available = np.asarray(
            [node for node in pool if int(node) not in used],
            dtype=np.int32,
        )
        if len(available) == 0:
            raise ValueError(f"Flow {flow_index} has no unused nodes in {key}")
        node = int(rng.choice(available))
        selected.append(node)
        used.add(node)
    return np.asarray(selected, dtype=np.int32)


def _select_epoch_ids(metadata, split, max_tle_epochs):
    split = str(split)
    tle_split = metadata.get("tle_split", {})
    split_epoch_ids = tle_split.get("epoch_ids", {})
    if split in split_epoch_ids and split_epoch_ids[split]:
        epoch_ids = np.asarray(split_epoch_ids[split], dtype=np.int32)
    elif split == "test":
        first_test_epoch = int(metadata["train_tle_epochs"])
        last_epoch = first_test_epoch + int(metadata["test_tle_epochs"])
        epoch_ids = np.arange(first_test_epoch, last_epoch, dtype=np.int32)
    else:
        raise ValueError(
            f"Snapshot metadata does not define a non-empty {split!r} TLE split"
        )
    limit = int(max_tle_epochs)
    if limit > 0 and limit < len(epoch_ids):
        positions = np.linspace(0, len(epoch_ids) - 1, num=limit)
        epoch_ids = epoch_ids[np.rint(positions).astype(np.int32)]
    return epoch_ids


def _snapshot_bounds_for_split(metadata, split):
    split = str(split)
    ranges = metadata.get("snapshot_split_ranges", {})
    if split in ranges:
        start, end = ranges[split]
        return int(start), int(end)
    if split == "test":
        return int(metadata["train_split"]), int(metadata["num_snapshots"])
    raise ValueError(f"Snapshot metadata does not define a {split!r} snapshot range")


def build_base_episode_plan(
    metadata,
    *,
    split,
    seed,
    traffic_seeds_per_epoch,
    max_tle_epochs,
    balanced_flow=False,
):
    """Pair endpoints and snapshots across all loads and algorithms."""
    epoch_by_snapshot = np.asarray(metadata["snapshot_tle_epoch_indices"], dtype=np.int32)
    split_start, split_end = _snapshot_bounds_for_split(metadata, split)
    epoch_ids = _select_epoch_ids(metadata, split, max_tle_epochs)
    rng = np.random.default_rng(int(seed) + 610001)
    flow_pools = list(metadata["flow_pools"])
    flow_pools_by_episode_parity = (
        balanced_flow_pools_from_metadata(metadata)
        if bool(balanced_flow)
        else None
    )
    base_plan = []

    for epoch_id in epoch_ids:
        candidates = np.flatnonzero(epoch_by_snapshot == int(epoch_id))
        candidates = candidates[
            (candidates >= int(split_start)) & (candidates < int(split_end))
        ]
        if len(candidates) == 0:
            raise ValueError(
                f"No {split} snapshot is mapped to TLE epoch {int(epoch_id)}"
            )
        for traffic_seed_index in range(int(traffic_seeds_per_epoch)):
            episode_number = len(base_plan) + 1
            episode_flow_pools, flow_pattern = flow_pools_for_episode(
                flow_pools,
                episode_number,
                flow_pools_by_episode_parity=flow_pools_by_episode_parity,
            )
            global_snapshot_idx = int(rng.choice(candidates))
            source_nodes = _sample_unique_role_nodes(
                rng, episode_flow_pools, "source_pool"
            )
            destination_nodes = _sample_unique_role_nodes(
                rng, episode_flow_pools, "destination_pool"
            )
            base_plan.append(
                {
                    "episode": episode_number,
                    "flow_pattern": flow_pattern,
                    "dataset_split": str(split),
                    "tle_epoch_index": int(epoch_id),
                    "tle_timestamp": metadata["tle_epoch_timestamps"][int(epoch_id)],
                    "traffic_seed_index": int(traffic_seed_index),
                    "global_snapshot_idx": global_snapshot_idx,
                    "source_nodes": source_nodes,
                    "destination_nodes": destination_nodes,
                }
            )
    return base_plan


def _checkpoint_for(args, algorithm):
    attr = MAIN_CHECKPOINT_ATTRS.get(algorithm)
    return "" if attr is None else str(getattr(args, attr))


def _raw_row(
    args,
    base_episode,
    lambda_rate,
    algorithm,
    checkpoint,
    delivered_count,
    metrics,
    usage,
    completion_metrics,
    initial_packet_counts,
    scheduled_packet_batches,
):
    offered_packets = int(np.sum(initial_packet_counts) + np.sum(scheduled_packet_batches))
    usage = dict(usage)
    completion_metrics = dict(completion_metrics)
    admitted_count = int(completion_metrics["admitted_count"])
    unique_delivered_count = int(completion_metrics["delivered_count"])
    if unique_delivered_count != int(delivered_count):
        raise RuntimeError(
            "Unique delivered packet accounting disagrees with rollout count: "
            f"{unique_delivered_count} != {delivered_count}"
        )
    unfinished_count = int(completion_metrics["unfinished_count"])
    return {
        "experiment": "wide_area_lambda_sweep",
        "scenario": "wide_area_600km_three_domain_bent_pipe",
        "seed": int(args.seed),
        "scale": 3,
        "scale_label": "three_9km_domains_600km_span",
        "sweep_parameter": "lambda_rate",
        "sweep_value": float(lambda_rate),
        "episode": int(base_episode["episode"]),
        "global_snapshot_idx": int(base_episode["global_snapshot_idx"]),
        "traffic_model": "poisson",
        "lambda_rate": float(lambda_rate),
        "algorithm": algorithm,
        "dataset_split": str(base_episode["dataset_split"]),
        "checkpoint": checkpoint,
        "delay": float(metrics["delay"]),
        "queue_delay": float(metrics["queue_delay"]),
        "backoff_delay": float(metrics["backoff_delay"]),
        "link_delay": float(metrics["link_delay"]),
        "sync_delay": float(metrics["sync_delay"]),
        "throughput": float(metrics["throughput"]),
        "loss_rate": float(metrics["loss_rate"]),
        "packet_loss_rate": float(metrics["loss_rate"]),
        "admitted_count": admitted_count,
        "delivered_count": unique_delivered_count,
        "unfinished_count": unfinished_count,
        "completed_packet_delay_ms": float(
            completion_metrics["completed_packet_delay_ms"]
        ),
        "deadline_capped_delay_ms": float(
            completion_metrics["deadline_capped_delay_ms"]
        ),
        "status": "ok",
        "tle_epoch_index": int(base_episode["tle_epoch_index"]),
        "tle_timestamp": str(base_episode["tle_timestamp"]),
        "traffic_seed_index": int(base_episode["traffic_seed_index"]),
        "flow_pattern": str(base_episode.get("flow_pattern", "fixed")),
        "offered_packets": offered_packets,
        "admitted_packets": admitted_count,
        "undelivered_count": unfinished_count,
        "completion_rate": float(completion_metrics["completion_rate"]),
        "injection_fraction": (
            float(admitted_count) / float(offered_packets)
            if offered_packets > 0
            else 0.0
        ),
        **usage,
    }


def _stats(rows, key):
    values = np.asarray([float(row[key]) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    sem = float(std / np.sqrt(len(values))) if len(values) > 1 else 0.0
    return float(np.mean(values)), std, sem


def summarize_raw_rows(raw_rows, algorithms, lambda_rates):
    summary = []
    metric_keys = (
        "delay",
        "queue_delay",
        "backoff_delay",
        "link_delay",
        "sync_delay",
        "throughput",
        "loss_rate",
        "packet_loss_rate",
        "admitted_count",
        "delivered_count",
        "unfinished_count",
        "completion_rate",
        "completed_packet_delay_ms",
        "deadline_capped_delay_ms",
        "injection_fraction",
        "undelivered_count",
        "satellite_transition_fraction",
        "satellite_transitions",
        "terrestrial_transitions",
        "unique_packets_using_satellite",
        "satellite_0_transitions",
        "satellite_1_transitions",
        "satellite_2_transitions",
        "satellite_0_share",
        "satellite_1_share",
        "satellite_2_share",
    )
    for lambda_rate in lambda_rates:
        for algorithm in algorithms:
            rows = [
                row
                for row in raw_rows
                if row["algorithm"] == algorithm
                and float(row["lambda_rate"]) == float(lambda_rate)
                and row.get("status") == "ok"
            ]
            if not rows:
                continue
            item = {
                "experiment": "wide_area_lambda_sweep",
                "scenario": "wide_area_600km_three_domain_bent_pipe",
                "seed": int(rows[0]["seed"]),
                "scale": 3,
                "scale_label": "three_9km_domains_600km_span",
                "sweep_parameter": "lambda_rate",
                "sweep_value": float(lambda_rate),
                "algorithm": algorithm,
                "num_episodes": len(rows),
                "num_ok": len(rows),
            }
            for key in metric_keys:
                mean, std, sem = _stats(rows, key)
                item[f"{key}_mean"] = mean
                item[f"{key}_std"] = std
                item[f"{key}_sem"] = sem
            summary.append(item)
    return summary


def _validate_paths(reference_env, source_nodes):
    paths = compute_shortest_paths(
        reference_env.link_delay,
        source_nodes,
        reference_env.destination_nodes,
    )
    if paths is None:
        raise RuntimeError("A held-out wide-area episode unexpectedly has an unreachable flow")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambda-rates", type=float, nargs="+", default=list(DEFAULT_LAMBDA_RATES))
    parser.add_argument("--results-dir", default="results/test/wide_area_600km")
    parser.add_argument("--snapshot-path", default="data/snapshots/sagin_wide_area_600km.npy")
    parser.add_argument("--snapshot-metadata", default=None)
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="test",
        help="Evaluate the metadata-defined validation or test TLE split.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--traffic-seeds-per-epoch", type=int, default=10)
    parser.add_argument(
        "--max-test-tle-epochs",
        "--max-tle-epochs",
        dest="max_tle_epochs",
        type=int,
        default=0,
        help="0 uses every epoch in the selected split; a positive value subsamples evenly.",
    )
    parser.add_argument("--max-step", type=int, default=2000)
    parser.add_argument("--add-interval-ms", type=float, default=30.0)
    parser.add_argument("--add-rounds", type=int, default=5)
    parser.add_argument("--initial-mode", choices=["fixed_mean", "poisson"], default="poisson")
    parser.add_argument(
        "--balanced-flow",
        action="store_true",
        help="Alternate balanced domain-pair roles by one-based episode parity.",
    )
    parser.add_argument("--num-satellites", type=int, default=3)
    parser.add_argument("--geometry-norm-scale", type=float, default=67.0)
    parser.add_argument(
        "--observation-coordinate-profile",
        choices=OBSERVATION_COORDINATE_PROFILES,
        default=LEGACY_COORDINATE_PROFILE,
    )
    parser.add_argument(
        "--observation-coordinate-scale-km",
        type=float,
        default=DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
    )
    parser.add_argument("--min-elevation-deg", type=float, default=5.0)
    parser.add_argument("--no-g2g-fading", action="store_true")
    parser.add_argument("--g2g-fading", action="store_true")
    add_main_checkpoint_args(parser)
    parser.set_defaults(
        dqn_wo_mac_random_id_ckpt=(
            f"{DEFAULT_WIDE_CHECKPOINT_ROOT}/model_dqn_wo_mac_random_id001"
        ),
        gat_nope_wo_mac_random_id_ckpt=(
            f"{DEFAULT_WIDE_CHECKPOINT_ROOT}/model_gat_nope_wo_mac_random_id001"
        ),
        amg_random_id_ckpt=f"{DEFAULT_WIDE_CHECKPOINT_ROOT}/model_amg_random_id001",
    )
    parser.add_argument("--algorithms", nargs="+", default=None)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--batch-forward", dest="batch_forward", action="store_true", default=True)
    parser.add_argument("--no-batch-forward", dest="batch_forward", action="store_false")
    args = parser.parse_args()

    if any(rate <= 0 for rate in args.lambda_rates):
        raise ValueError("--lambda-rates must all be positive")
    if int(args.traffic_seeds_per_epoch) <= 0:
        raise ValueError("--traffic-seeds-per-epoch must be positive")

    args.g2g_fading = resolve_g2g_fading(args.g2g_fading, args.no_g2g_fading)
    algorithms = parse_algorithms(args.algorithms)
    args.algorithms = list(algorithms)
    apply_selected_main_checkpoints(args, algorithms)
    apply_runtime_env(force_cpu=args.force_cpu)
    set_global_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    snapshot_file = Path(args.snapshot_path)
    if not snapshot_file.exists():
        raise FileNotFoundError(f"Missing wide-area snapshots: {snapshot_file}")
    snapshots = np.load(snapshot_file, allow_pickle=True)
    scenario_metadata, scenario_metadata_file = _load_scenario_metadata(
        snapshot_file,
        args.snapshot_metadata,
    )
    if len(snapshots) != int(scenario_metadata["num_snapshots"]):
        raise ValueError("Snapshot array length does not match its metadata")
    args.observation_coordinate_reference_longitude_deg = None
    args.observation_coordinate_reference_latitude_deg = None
    if (
        args.observation_coordinate_profile
        == WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE
    ):
        (
            args.observation_coordinate_reference_longitude_deg,
            args.observation_coordinate_reference_latitude_deg,
        ) = wide_area_reference_from_metadata(scenario_metadata)

    base_plan = build_base_episode_plan(
        scenario_metadata,
        split=args.split,
        seed=args.seed,
        traffic_seeds_per_epoch=args.traffic_seeds_per_epoch,
        max_tle_epochs=args.max_tle_epochs,
        balanced_flow=args.balanced_flow,
    )
    action_dim = int(scenario_metadata.get("action_dim", 10))
    flow_count = len(scenario_metadata["flow_pools"])
    balanced_flow_pools = (
        balanced_flow_pools_from_metadata(scenario_metadata)
        if args.balanced_flow
        else None
    )
    agents = load_agents(args, device, action_dim)
    raw_rows = []
    plan_records = []
    tic = time.time()
    total_rollouts = len(base_plan) * len(args.lambda_rates) * len(algorithms)
    completed_rollouts = 0

    print(
        f"[INFO] wide_area_lambda_sweep device={device}, epochs="
        f"{len({episode['tle_epoch_index'] for episode in base_plan})}, "
        f"base_episodes={len(base_plan)}, rates={args.lambda_rates}, "
        f"algorithms={list(algorithms)}, total_rollouts={total_rollouts}",
        flush=True,
    )

    for lambda_rate in args.lambda_rates:
        traffic_rng = np.random.default_rng(
            int(args.seed) + 700001 + int(round(float(lambda_rate) * 1000))
        )
        for base_index, base_episode in enumerate(base_plan):
            snapshot_idx = int(base_episode["global_snapshot_idx"])
            snapshot = snapshots[snapshot_idx]
            source_nodes = np.asarray(base_episode["source_nodes"], dtype=np.int32)
            destination_nodes = np.asarray(base_episode["destination_nodes"], dtype=np.int32)
            initial_packet_counts, scheduled_packet_batches = make_poisson_arrival_counts(
                float(lambda_rate),
                num_flows=flow_count,
                add_rounds=args.add_rounds,
                interval_ms=args.add_interval_ms,
                rng=traffic_rng,
                initial_mode=args.initial_mode,
            )

            channel_seed = int(args.seed) + 800003 + base_index * 97
            set_global_seed(channel_seed)
            node_types = build_node_types(snapshot, num_satellites=args.num_satellites)
            reference_env = make_env(
                snapshot,
                action_dim,
                node_types,
                destination_nodes,
                geometry_norm_scale=args.geometry_norm_scale,
                g2g_fading=args.g2g_fading,
                min_elevation_deg=args.min_elevation_deg,
                allow_isl=False,
                candidate_mode="visible_satellites_first",
                candidate_order_salt=f"wide_area_{args.split}",
                observation_coordinate_profile=(
                    args.observation_coordinate_profile
                ),
                observation_coordinate_reference_longitude_deg=(
                    args.observation_coordinate_reference_longitude_deg
                ),
                observation_coordinate_reference_latitude_deg=(
                    args.observation_coordinate_reference_latitude_deg
                ),
                observation_coordinate_scale_km=(
                    args.observation_coordinate_scale_km
                ),
            )
            paths = _validate_paths(reference_env, source_nodes)

            plan_records.append(
                {
                    "lambda_rate": float(lambda_rate),
                    **{
                        key: (
                            value.astype(int).tolist()
                            if isinstance(value, np.ndarray)
                            else value
                        )
                        for key, value in base_episode.items()
                    },
                    "channel_seed": channel_seed,
                    "initial_packet_counts": initial_packet_counts.astype(int).tolist(),
                    "scheduled_packet_batches": scheduled_packet_batches.astype(int).tolist(),
                }
            )

            for algorithm in algorithms:
                rollout_seed = (
                    int(args.seed)
                    + 900001
                    + lambda_rate_seed_slot(lambda_rate) * 100000
                    + base_index * 101
                )
                set_global_seed(rollout_seed)
                env = make_env_with_reference_channel(
                    snapshot,
                    action_dim,
                    node_types,
                    destination_nodes,
                    reference_env,
                    geometry_norm_scale=args.geometry_norm_scale,
                    g2g_fading=args.g2g_fading,
                    min_elevation_deg=args.min_elevation_deg,
                    allow_isl=False,
                    candidate_mode="visible_satellites_first",
                    candidate_order_salt=f"wide_area_{args.split}",
                    observation_coordinate_profile=(
                        args.observation_coordinate_profile
                    ),
                    observation_coordinate_reference_longitude_deg=(
                        args.observation_coordinate_reference_longitude_deg
                    ),
                    observation_coordinate_reference_latitude_deg=(
                        args.observation_coordinate_reference_latitude_deg
                    ),
                    observation_coordinate_scale_km=(
                        args.observation_coordinate_scale_km
                    ),
                )
                logger = InMemoryLogger(algorithm, args.max_step)
                delivered_count, metrics = run_one_algorithm(
                    algorithm,
                    env,
                    logger,
                    agents,
                    source_nodes,
                    initial_packet_counts,
                    scheduled_packet_batches,
                    paths,
                    args,
                    action_dim,
                )
                usage = env.routing_usage()
                completion_metrics = env.completion_metrics()
                if int(usage["isl_transitions"]) != 0:
                    raise RuntimeError(
                        f"{algorithm}: bent-pipe evaluation produced an ISL transition"
                    )
                raw_rows.append(
                    _raw_row(
                        args,
                        base_episode,
                        lambda_rate,
                        algorithm,
                        _checkpoint_for(args, algorithm),
                        delivered_count,
                        metrics,
                        usage,
                        completion_metrics,
                        initial_packet_counts,
                        scheduled_packet_batches,
                    )
                )
                completed_rollouts += 1

            if completed_rollouts % max(1, len(algorithms) * 5) == 0:
                print(
                    f"[PROGRESS] {completed_rollouts}/{total_rollouts} rollouts, "
                    f"elapsed={time.time() - tic:.1f}s",
                    flush=True,
                )

    summary_rows = summarize_raw_rows(raw_rows, algorithms, args.lambda_rates)
    metadata = args_metadata(
        args,
        experiment="wide_area_lambda_sweep",
        scenario="wide_area_600km_three_domain_bent_pipe",
        extra={
            "device": str(device),
            "scenario_metadata_path": str(scenario_metadata_file),
            "selected_algorithms": list(algorithms),
            "num_base_episodes": len(base_plan),
            "num_rollouts": len(raw_rows),
            "satellite_architecture": "bent_pipe",
            "allow_isl": False,
            "candidate_mode": "visible_satellites_first",
            "dataset_split": str(args.split),
            "balanced_flow": bool(args.balanced_flow),
            "flow_mix": flow_role_summary(scenario_metadata["flow_pools"]),
            "flow_mix_by_episode_parity": (
                {
                    parity: flow_role_summary(pools)
                    for parity, pools in balanced_flow_pools.items()
                }
                if balanced_flow_pools is not None
                else None
            ),
            **coordinate_profile_metadata(
                args.observation_coordinate_profile,
                reference_longitude_deg=(
                    args.observation_coordinate_reference_longitude_deg
                ),
                reference_latitude_deg=(
                    args.observation_coordinate_reference_latitude_deg
                ),
                scale_km=args.observation_coordinate_scale_km,
            ),
        },
    )
    written = write_standard_outputs(
        args.results_dir,
        raw_rows=raw_rows,
        summary_rows=summary_rows,
        plan={"episodes": plan_records},
        metadata=metadata,
    )
    print(f"[DONE] wrote {written}", flush=True)


if __name__ == "__main__":
    main()
