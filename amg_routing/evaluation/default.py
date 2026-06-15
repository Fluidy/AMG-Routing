"""Evaluate the public default 1x scenario under a Poisson load."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from amg_routing.runtime import apply_runtime_env, resolve_g2g_fading

import numpy as np
import torch

from amg_routing.algorithms.registry import PUBLIC_MAIN_ALGORITHMS
from amg_routing.evaluation.rollout import (
    make_env,
    make_env_with_reference_channel,
    load_agents,
    run_one_algorithm,
)
from amg_routing.experiment_defaults import DEFAULT_NUM_TEST
from amg_routing.evaluation.checkpoints import add_main_checkpoint_args, apply_selected_main_checkpoints
from amg_routing.evaluation_metrics import Logger
from amg_routing.names import canonical_algorithm
from amg_routing.results import args_metadata, write_standard_outputs
from amg_routing.seed import set_global_seed
from amg_routing.snapshots import build_node_types, compute_shortest_paths
from amg_routing.traffic import make_poisson_arrival_counts


DEFAULT_ALGORITHMS = PUBLIC_MAIN_ALGORITHMS


def parse_algorithms(items):
    if not items:
        return tuple(DEFAULT_ALGORITHMS)
    requested = {canonical_algorithm(item) for item in items}
    unknown = sorted(requested - set(DEFAULT_ALGORITHMS))
    if unknown:
        choices = ", ".join(DEFAULT_ALGORITHMS)
        raise ValueError(f"Unknown algorithm(s): {', '.join(unknown)}. Choices: {choices}")
    return tuple(algorithm for algorithm in DEFAULT_ALGORITHMS if algorithm in requested)


def latest_metrics(logger):
    if not logger.return_list:
        return {"delay": np.nan, "throughput": np.nan, "loss_rate": np.nan}
    return {
        "delay": float(logger.return_list[-1]),
        "throughput": float(logger.throughput_list[-1]),
        "loss_rate": float(logger.packet_loss_list[-1]),
    }


def make_raw_row(args, episode, global_snapshot_idx, algorithm, delivered_count, logger):
    metrics = latest_metrics(logger)
    return {
        "experiment": "default_poisson",
        "scenario": "default_1x",
        "seed": int(args.seed),
        "episode": int(episode),
        "global_snapshot_idx": int(global_snapshot_idx),
        "traffic_model": "poisson",
        "lambda_rate": float(args.lambda_rate),
        "algorithm": algorithm,
        "delay": metrics["delay"],
        "throughput": metrics["throughput"],
        "loss_rate": metrics["loss_rate"],
        "delivered_count": int(delivered_count),
        "status": "ok",
    }


def summarize_raw_rows(raw_rows):
    summary = []
    for alg in [algorithm for algorithm in DEFAULT_ALGORITHMS if any(row.get("algorithm") == algorithm for row in raw_rows)]:
        rows = [r for r in raw_rows if r["algorithm"] == alg]
        ok = [r for r in rows if r.get("status") == "ok"]

        def stats(key):
            values = np.asarray([float(r[key]) for r in ok], dtype=float)
            values = values[np.isfinite(values)]
            if len(values) == 0:
                return np.nan, np.nan, np.nan
            std = float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0
            sem = float(std / np.sqrt(len(values))) if len(values) > 1 else 0.0
            return float(np.nanmean(values)), std, sem

        delay_mean, delay_std, delay_sem = stats("delay")
        throughput_mean, throughput_std, throughput_sem = stats("throughput")
        loss_mean, loss_std, loss_sem = stats("loss_rate")
        summary.append({
            "experiment": "default_poisson",
            "scenario": "default_1x",
            "seed": int(raw_rows[0]["seed"]) if raw_rows else "",
            "algorithm": alg,
            "num_episodes": len(rows),
            "num_ok": len(ok),
            "delay_mean": delay_mean,
            "delay_std": delay_std,
            "delay_sem": delay_sem,
            "throughput_mean": throughput_mean,
            "throughput_std": throughput_std,
            "throughput_sem": throughput_sem,
            "loss_rate_mean": loss_mean,
            "loss_rate_std": loss_std,
            "loss_rate_sem": loss_sem,
        })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambda-rate", type=float, default=float(os.environ.get("AMG_LAMBDA_RATE", 100)))
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--snapshot-path", default="data/snapshots/sagin_default_1x.npy")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-test", type=int, default=DEFAULT_NUM_TEST)
    parser.add_argument("--test-start", type=int, default=4500)
    parser.add_argument("--test-end", type=int, default=0)
    parser.add_argument("--max-step", type=int, default=2000)
    parser.add_argument("--add-interval-ms", type=float, default=30.0)
    parser.add_argument("--add-rounds", type=int, default=5)
    parser.add_argument("--num-flows", type=int, default=6)
    parser.add_argument("--source-pool-size", type=int, default=30)
    parser.add_argument("--dest-start", type=int, default=78)
    parser.add_argument("--dest-end", type=int, default=108)
    parser.add_argument("--num-satellites", type=int, default=3)
    parser.add_argument("--initial-mode", choices=["fixed_mean", "poisson"], default="poisson")
    parser.add_argument("--no-g2g-fading", action="store_true")
    parser.add_argument("--g2g-fading", action="store_true")
    add_main_checkpoint_args(parser)
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=None,
        help="Algorithms to evaluate. Default: ShortestPath DQN_wo_MAC_randomID GAT_noPE_wo_MAC_randomID AMG_randomID.",
    )
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--batch-forward", dest="batch_forward", action="store_true", default=True)
    parser.add_argument("--no-batch-forward", dest="batch_forward", action="store_false")
    args = parser.parse_args()

    args.g2g_fading = resolve_g2g_fading(args.g2g_fading, args.no_g2g_fading)
    selected_algorithms = parse_algorithms(args.algorithms)
    apply_selected_main_checkpoints(args, selected_algorithms)

    args.algorithms = list(selected_algorithms)
    apply_runtime_env(force_cpu=args.force_cpu)

    seed = set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    print(
        f"[INFO] default_poisson seed={seed}, device={device}, "
        f"lambda={args.lambda_rate} packets/s per flow, "
        f"g2g_fading={args.g2g_fading}",
        flush=True,
    )

    action_dim = 10
    save_every_num = 1
    results_dir = args.results_dir or f"results/test/default_poisson_rate_{int(args.lambda_rate)}"
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    if not os.path.exists(args.snapshot_path):
        raise FileNotFoundError(f"Missing {args.snapshot_path}. Generate snapshots first.")
    snapshots = np.load(args.snapshot_path, allow_pickle=True)
    test_start = int(args.test_start)
    test_end = int(args.test_end) if int(args.test_end) > 0 else len(snapshots)
    if test_start < 0 or test_end > len(snapshots) or test_start >= test_end:
        raise ValueError(f"Invalid test snapshot range [{test_start}, {test_end}) for {len(snapshots)} snapshots.")
    test_snapshots = snapshots[test_start:test_end]

    loggers = {
        algorithm: Logger(algorithm, results_dir, save_every_num, args.max_step)
        for algorithm in selected_algorithms
    }
    agents = load_agents(args, device, action_dim)

    plan_rng = np.random.RandomState(seed)
    traffic_rng = np.random.RandomState(seed + int(round(args.lambda_rate * 1000)) + 1000003)

    plan_records = []
    raw_rows = []
    tic = time.time()
    episode = 0
    attempts = 0
    while episode < args.num_test:
        attempts += 1
        idx = int(plan_rng.randint(len(test_snapshots)))
        snapshot = test_snapshots[idx]
        node_types = build_node_types(snapshot, num_satellites=args.num_satellites)
        source_nodes = plan_rng.choice(args.source_pool_size, args.num_flows, replace=False).astype(np.int32)
        destination_nodes = plan_rng.choice(np.arange(args.dest_start, args.dest_end), args.num_flows, replace=False).astype(np.int32)

        initial_packet_counts, scheduled_packet_batches = make_poisson_arrival_counts(
            args.lambda_rate,
            num_flows=args.num_flows,
            add_rounds=args.add_rounds,
            interval_ms=args.add_interval_ms,
            rng=traffic_rng,
            initial_mode=args.initial_mode,
        )

        reference_env = make_env(snapshot, action_dim, node_types, destination_nodes, g2g_fading=args.g2g_fading)
        path = compute_shortest_paths(reference_env.link_delay, source_nodes, reference_env.destination_nodes)
        if path is None:
            continue

        episode += 1
        plan_records.append({
            "episode": int(episode),
            "test_snapshot_idx": int(idx),
            "global_snapshot_idx": int(test_start + idx),
            "source_nodes": [int(x) for x in source_nodes],
            "destination_nodes": [int(x) for x in destination_nodes],
            "initial_packet_counts": [int(x) for x in initial_packet_counts],
            "add_packets": scheduled_packet_batches.astype(int).tolist(),
        })
        print(
            f"[PLAN] episode {episode}/{args.num_test}, snapshot={idx}, lambda={args.lambda_rate}, "
            f"initial={initial_packet_counts.tolist()}, add={scheduled_packet_batches.tolist()}",
            flush=True,
        )

        for algorithm in selected_algorithms:
            env = make_env_with_reference_channel(
                snapshot,
                action_dim,
                node_types,
                destination_nodes,
                reference_env,
                g2g_fading=args.g2g_fading,
            )
            delivered_count, _metrics = run_one_algorithm(
                algorithm,
                env,
                loggers[algorithm],
                agents,
                source_nodes,
                initial_packet_counts,
                scheduled_packet_batches,
                path,
                args,
                action_dim,
            )
            raw_rows.append(make_raw_row(args, episode, test_start + idx, algorithm, delivered_count, loggers[algorithm]))

        if episode % 10 == 0:
            print(
                f"[PROGRESS] {episode}/{args.num_test} episodes, attempts={attempts}, elapsed={time.time() - tic:.1f}s",
                flush=True,
            )

    summary = summarize_raw_rows(raw_rows)
    metadata = args_metadata(
        args,
        experiment="default_poisson",
        scenario="default_1x",
        extra={
            "device": str(device),
            "attempts": int(attempts),
            "selected_algorithms": list(selected_algorithms),
        },
    )
    written = write_standard_outputs(
        results_dir,
        raw_rows=raw_rows,
        summary_rows=summary,
        plan={"episodes": plan_records},
        metadata=metadata,
    )
    print(f"[DONE] wrote {written}", flush=True)


if __name__ == "__main__":
    main()
