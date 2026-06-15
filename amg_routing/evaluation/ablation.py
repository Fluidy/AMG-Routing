"""Evaluate default 1x AMG ablations with multi-seed aggregation."""

import argparse
import math
import os
import sys
import time
from pathlib import Path

from amg_routing.runtime import apply_runtime_env, resolve_g2g_fading, set_runtime_env_defaults

set_runtime_env_defaults(1)

import numpy as np
import torch

from amg_routing.algorithms.ablations import DEFAULT_SYNC_ABLATION_SLOT_MS, PUBLIC_ABLATION_ALGORITHMS
from amg_routing.cli_utils import print_plot_command
from amg_routing.experiment_defaults import DEFAULT_NUM_TEST
from amg_routing.parallel_defaults import DEFAULT_PARALLELISM, DEFAULT_WORKER_THREADS
from amg_routing.evaluation.rollout import (
    ALG_CHOICES,
    InMemoryLogger,
    load_agents,
    make_env,
    make_env_with_reference_channel,
    run_one_algorithm,
)
from amg_routing.evaluation.failures import failed_route_result
from amg_routing.evaluation.parallel import read_part_csv_rows, run_subprocess_part_jobs
from amg_routing.episode_plan import (
    episode_plan_arrays,
    load_plan_bundle,
    load_plan_records,
    plan_chunk_records,
    plan_chunks,
)
from amg_routing.names import (
    AMG_RANDOM_ID,
    AMG_SYNC_RANDOM_ID,
    AMG_TOPOLOGY_ONLY_RANDOM_ID,
    AMG_WO_MAC_RANDOM_ID,
    GAT_NO_PE_RANDOM_ID,
    SHORTEST_PATH,
    canonical_algorithm,
)
from amg_routing.paper_defaults import (
    ABLATION_AMG_RANDOM_ID_CKPT,
    ABLATION_AMG_SYNC_RANDOM_ID_CKPT,
    ABLATION_AMG_TOPOLOGY_ONLY_RANDOM_ID_CKPT,
    ABLATION_AMG_WO_MAC_RANDOM_ID_CKPT,
    ABLATION_GAT_NOPE_RANDOM_ID_CKPT,
)
from amg_routing.results import args_metadata, read_csv, write_csv, write_json, write_standard_outputs
from amg_routing.snapshots import build_node_types, compute_shortest_paths
from amg_routing.seed import set_global_seed
from amg_routing.torch_utils import configure_torch_threads
from amg_routing.traffic import make_poisson_arrival_counts_from_args
from amg_routing.validation.checkpoint_outputs import load_selected_checkpoint_payload, selected_checkpoint


DEFAULT_ALGORITHMS = list(dict.fromkeys([SHORTEST_PATH, *PUBLIC_ABLATION_ALGORITHMS]))
METRICS = ("delay", "queue_delay", "backoff_delay", "link_delay", "sync_delay", "throughput", "loss_rate")

CHECKPOINT_CLI_ARGS = [
    ("--amg-random-id-ckpt", "amg_random_id_ckpt"),
    ("--amg-wo-mac-random-id-ckpt", "amg_wo_mac_random_id_ckpt"),
    ("--amg-topology-only-random-id-ckpt", "amg_topology_only_random_id_ckpt"),
    ("--amg-sync-random-id-ckpt", "amg_sync_random_id_ckpt"),
    ("--gat-nope-random-id-ckpt", "gat_nope_random_id_ckpt"),
]

CHECKPOINT_ATTRS = {
    AMG_RANDOM_ID: "amg_random_id_ckpt",
    AMG_WO_MAC_RANDOM_ID: "amg_wo_mac_random_id_ckpt",
    AMG_TOPOLOGY_ONLY_RANDOM_ID: "amg_topology_only_random_id_ckpt",
    AMG_SYNC_RANDOM_ID: "amg_sync_random_id_ckpt",
    GAT_NO_PE_RANDOM_ID: "gat_nope_random_id_ckpt",
}

CHECKPOINT_KEYS = {
    AMG_RANDOM_ID: "amg_random_id",
    AMG_WO_MAC_RANDOM_ID: "amg_wo_mac_random_id",
    AMG_TOPOLOGY_ONLY_RANDOM_ID: "amg_topology_only_random_id",
    AMG_SYNC_RANDOM_ID: "amg_sync_random_id",
    GAT_NO_PE_RANDOM_ID: "gat_nope_random_id",
}


def snapshot_count(snapshot_path):
    return int(len(np.load(snapshot_path, allow_pickle=True)))


def test_window(args, n_snapshots):
    start = int(args.test_start)
    if start < 0:
        start = 4500 if n_snapshots > 4500 else int(max(0, 0.8 * n_snapshots))
    end = int(args.test_end) if int(args.test_end) > 0 else int(n_snapshots)
    if start >= end:
        raise ValueError(f"test_start={start} >= test_end={end}")
    return start, end


def source_destination_pools(args):
    source_start = int(args.source_start)
    destination_start = int(args.destination_start)
    source_end = source_start + int(args.source_pool_size)
    destination_end = destination_start + int(args.destination_pool_size)
    return (
        np.arange(source_start, source_end, dtype=np.int32),
        np.arange(destination_start, destination_end, dtype=np.int32),
    )


def geometry_norm_scale(args):
    value = str(args.geometry_norm_scale).strip().lower()
    if value == "auto":
        return 1.0
    scale = float(value)
    if scale <= 0:
        raise ValueError("--geometry-norm-scale must be > 0 or auto")
    return scale


def apply_selected_checkpoints(args):
    if not args.selected_checkpoints:
        return
    payload = load_selected_checkpoint_payload(args.selected_checkpoints)
    selected = payload.get("selected_checkpoints", payload)
    missing = []
    loaded = []
    for algorithm in args.algorithms:
        key = CHECKPOINT_KEYS.get(algorithm)
        attr = CHECKPOINT_ATTRS.get(algorithm)
        if not key or not attr:
            continue
        checkpoint = selected_checkpoint(selected, key)
        if checkpoint:
            setattr(args, attr, checkpoint)
            loaded.append(algorithm)
        else:
            missing.append(key)
    if missing:
        raise KeyError(
            "Missing selected checkpoint(s) for requested ablation algorithm(s): "
            + ", ".join(missing)
        )
    print(
        f"[INFO] Loaded {len(loaded)} selected ablation checkpoint(s) from {args.selected_checkpoints}",
        flush=True,
    )


def effective_sync_slot_ms(args):
    return None if float(args.sync_slot_ms) <= 0 else float(args.sync_slot_ms)


def sync_slot_ms_for_algorithm(args, algorithm):
    """Apply synchronized decision timing only to sync ablations."""
    if canonical_algorithm(algorithm) != AMG_SYNC_RANDOM_ID:
        return None
    return effective_sync_slot_ms(args) or DEFAULT_SYNC_ABLATION_SLOT_MS


def sync_slot_value(sync_slot_ms):
    return 0.0 if sync_slot_ms is None else float(sync_slot_ms)


def build_plan(args, seed):
    n_snapshots = snapshot_count(args.snapshot_path)
    test_start, test_end = test_window(args, n_snapshots)
    test_size = test_end - test_start
    source_pool, destination_pool = source_destination_pools(args)
    if len(source_pool) < int(args.num_flows) or len(destination_pool) < int(args.num_flows):
        raise ValueError("Endpoint pools must be at least num_flows.")

    plan_rng = np.random.RandomState(int(seed) + 17001)
    traffic_rng = np.random.RandomState(int(seed) + 424242)
    plan = []
    attempts = 0
    start_time = time.time()
    last_print = start_time

    snapshots_for_check = None
    if args.check_path_in_plan:
        snapshots_for_check = np.load(args.snapshot_path, allow_pickle=True)

    while len(plan) < int(args.num_test):
        attempts += 1
        if attempts > int(args.num_test) * int(args.max_plan_attempts_factor):
            raise RuntimeError(f"Could not build {args.num_test} episodes after {attempts} attempts.")

        split_idx = int(plan_rng.randint(test_size))
        global_idx = int(test_start + split_idx)
        source_nodes = plan_rng.choice(source_pool, int(args.num_flows), replace=False).astype(np.int32)
        destination_nodes = plan_rng.choice(destination_pool, int(args.num_flows), replace=False).astype(np.int32)
        initial_packet_counts, scheduled_packet_batches = make_poisson_arrival_counts_from_args(args, traffic_rng)

        if args.check_path_in_plan:
            snapshot = snapshots_for_check[global_idx]
            node_types = build_node_types(snapshot, args.num_satellites)
            set_global_seed(int(seed) + 1000000 + global_idx + attempts)
            reference_env = make_env(
                snapshot,
                args.action_dim,
                node_types,
                destination_nodes,
                geometry_norm_scale=geometry_norm_scale(args),
                sync_slot_ms=None,
                g2g_fading=args.g2g_fading,
            )
            if compute_shortest_paths(reference_env.link_delay, source_nodes, destination_nodes) is None:
                continue

        episode_no = len(plan) + 1
        plan.append({
            "seed": int(seed),
            "snapshot_path": args.snapshot_path,
            "episode": int(episode_no),
            "split_snapshot_idx": int(split_idx),
            "global_snapshot_idx": int(global_idx),
            "source_nodes": [int(x) for x in source_nodes],
            "destination_nodes": [int(x) for x in destination_nodes],
            "initial_packet_counts": [int(x) for x in initial_packet_counts],
            "add_packets": scheduled_packet_batches.astype(int).tolist(),
            "episode_seed": int(seed + 100000 * episode_no + global_idx),
        })

        now = time.time()
        if (
            args.plan_progress_every > 0
            and (len(plan) % int(args.plan_progress_every) == 0 or len(plan) == int(args.num_test))
        ) or now - last_print >= float(args.plan_progress_seconds):
            elapsed = now - start_time
            eta = elapsed / max(len(plan), 1) * max(int(args.num_test) - len(plan), 0)
            print(
                f"[PLAN seed={seed}] accepted={len(plan)}/{args.num_test}, attempts={attempts}, "
                f"elapsed={elapsed/60:.1f} min, eta={eta/60:.1f} min",
                flush=True,
            )
            last_print = now

    return plan


def worker_main(args):
    apply_runtime_env(force_cpu=args.force_cpu, num_threads=args.worker_threads)
    configure_torch_threads(int(args.worker_threads))

    bundle = load_plan_bundle(args.plan_path)
    plan = plan_chunk_records(bundle, args.chunk_start, args.chunk_end)
    norm_scale = geometry_norm_scale(args)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    set_global_seed(args.seed)
    agents = load_agents(args, device, args.action_dim)
    loggers = {alg: InMemoryLogger(f"{alg}_ablation_1x", args.max_step) for alg in args.algorithms}

    snapshots = np.load(args.snapshot_path, allow_pickle=True)
    raw_rows = []
    start_time = time.time()
    print(
        f"[SEED {args.seed} PART {args.part_id}] start records {args.chunk_start+1}-{args.chunk_end}, device={device}",
        flush=True,
    )

    for local_i, rec in enumerate(plan, 1):
        snapshot = snapshots[int(rec["global_snapshot_idx"])]
        node_types = build_node_types(snapshot, args.num_satellites)
        source_nodes, destination_nodes, initial_packet_counts, scheduled_packet_batches = episode_plan_arrays(rec)

        set_global_seed(int(rec["episode_seed"]))
        reference_env = make_env(
            snapshot,
            args.action_dim,
            node_types,
            destination_nodes,
            geometry_norm_scale=norm_scale,
            sync_slot_ms=None,
            g2g_fading=args.g2g_fading,
        )
        paths = compute_shortest_paths(reference_env.link_delay, source_nodes, destination_nodes)
        if paths is None:
            for alg in args.algorithms:
                alg_sync_slot_ms = sync_slot_ms_for_algorithm(args, alg)
                raw_rows.append({
                    "seed": int(args.seed),
                    "episode": int(rec["episode"]),
                    "global_snapshot_idx": int(rec["global_snapshot_idx"]),
                    "geometry_norm_scale": norm_scale,
                    "sync_slot_ms": sync_slot_value(alg_sync_slot_ms),
                    "lambda_rate": float(args.lambda_rate),
                    "algorithm": alg,
                    "delay": np.nan,
                    "queue_delay": np.nan,
                    "backoff_delay": np.nan,
                    "link_delay": np.nan,
                    "sync_delay": np.nan,
                    "throughput": 0.0,
                    "loss_rate": 1.0,
                    "delivered_count": 0,
                    "status": "failed: no_shortest_path",
                })
            continue

        for alg in args.algorithms:
            alg_sync_slot_ms = sync_slot_ms_for_algorithm(args, alg)
            env = make_env_with_reference_channel(
                snapshot,
                args.action_dim,
                node_types,
                destination_nodes,
                reference_env,
                geometry_norm_scale=norm_scale,
                sync_slot_ms=alg_sync_slot_ms,
                g2g_fading=args.g2g_fading,
            )
            try:
                set_global_seed(int(rec["episode_seed"]) + ALG_CHOICES.index(alg))
                delivered_count, latest = run_one_algorithm(
                    alg,
                    env,
                    loggers[alg],
                    agents,
                    source_nodes,
                    initial_packet_counts,
                    scheduled_packet_batches,
                    paths,
                    args,
                    args.action_dim,
                    jitter=None,
                )
                status = "ok"
            except Exception as exc:
                delivered_count, latest, status = failed_route_result(exc)

            raw_rows.append({
                "seed": int(args.seed),
                "episode": int(rec["episode"]),
                "global_snapshot_idx": int(rec["global_snapshot_idx"]),
                "geometry_norm_scale": norm_scale,
                "sync_slot_ms": sync_slot_value(alg_sync_slot_ms),
                "lambda_rate": float(args.lambda_rate),
                "algorithm": alg,
                "delay": latest["delay"],
                "queue_delay": latest.get("queue_delay", np.nan),
                "backoff_delay": latest.get("backoff_delay", np.nan),
                "link_delay": latest.get("link_delay", np.nan),
                "sync_delay": latest.get("sync_delay", np.nan),
                "throughput": latest["throughput"],
                "loss_rate": latest["loss_rate"],
                "delivered_count": int(delivered_count),
                "status": status,
            })

        if args.progress_every > 0 and (local_i % int(args.progress_every) == 0 or local_i == len(plan)):
            elapsed = time.time() - start_time
            eta = elapsed / max(local_i, 1) * max(len(plan) - local_i, 0)
            print(
                f"[SEED {args.seed} PART {args.part_id}] {local_i}/{len(plan)} records, "
                f"elapsed={elapsed/60:.1f} min, eta={eta/60:.1f} min",
                flush=True,
            )

    write_csv(args.part_output, raw_rows, fieldnames=[
        "seed", "episode", "global_snapshot_idx", "geometry_norm_scale", "sync_slot_ms", "lambda_rate",
        "algorithm", "delay", "queue_delay", "backoff_delay", "link_delay", "sync_delay",
        "throughput", "loss_rate", "delivered_count", "status",
    ])
    print(f"[SEED {args.seed} PART {args.part_id}] finished: {args.part_output}", flush=True)


def finite_arr(rows, key):
    values = []
    for row in rows:
        try:
            value = float(row[key])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    return np.asarray(values, dtype=float)


def summarize_seed(raw_rows, seed):
    groups = {}
    for row in raw_rows:
        groups.setdefault(row["algorithm"], []).append(row)
    summary = []
    for alg, rows in sorted(groups.items(), key=lambda item: ALG_CHOICES.index(item[0])):
        ok = [r for r in rows if r.get("status") == "ok"]
        out = {
            "seed": int(seed),
            "algorithm": alg,
            "num_episodes": len(rows),
            "num_ok": len(ok),
            "geometry_norm_scale": rows[0].get("geometry_norm_scale", ""),
            "sync_slot_ms": rows[0].get("sync_slot_ms", ""),
        }
        for metric in METRICS:
            arr = finite_arr(ok, metric)
            out[f"{metric}_mean"] = float(np.nanmean(arr)) if len(arr) else np.nan
            out[f"{metric}_std"] = float(np.nanstd(arr)) if len(arr) else np.nan
        summary.append(out)
    return summary


def run_seed(args, seed):
    root = Path(args.results_dir)
    seed_dir = root / f"seed_{int(seed)}"
    parts_dir = seed_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    plan_path = seed_dir / "ablation_1x_plan.json"

    if args.reuse_plan and plan_path.exists():
        plan = load_plan_records(plan_path)
        print(f"[OK] seed={seed}: reusing plan {plan_path}", flush=True)
    else:
        print(f"[INFO] seed={seed}: building fixed 1x ablation test plan...", flush=True)
        plan = build_plan(args, int(seed))
        write_json(plan_path, {"args": vars(args), "seed": int(seed), "plan": plan})
        print(f"[OK] seed={seed}: saved plan {plan_path}", flush=True)

    chunks = plan_chunks(len(plan), args.num_parts)
    def build_cmd(part_id, start, end, out):
        cmd = [
            sys.executable,
            "-m",
            "amg_routing.evaluation.ablation",
            "--worker",
            "--seed", str(int(seed)),
            "--plan-path", str(plan_path),
            "--part-id", str(part_id),
            "--chunk-start", str(start),
            "--chunk-end", str(end),
            "--part-output", str(out),
        ]
        for key, val in [
            ("--snapshot-path", args.snapshot_path), ("--results-dir", args.results_dir),
            ("--test-start", args.test_start), ("--test-end", args.test_end),
            ("--lambda-rate", args.lambda_rate), ("--initial-mode", args.initial_mode),
            ("--max-step", args.max_step), ("--add-interval-ms", args.add_interval_ms),
            ("--add-rounds", args.add_rounds), ("--num-flows", args.num_flows),
            ("--source-start", args.source_start), ("--source-pool-size", args.source_pool_size),
            ("--destination-start", args.destination_start), ("--destination-pool-size", args.destination_pool_size),
            ("--num-satellites", args.num_satellites), ("--action-dim", args.action_dim),
            ("--geometry-norm-scale", args.geometry_norm_scale), ("--sync-slot-ms", args.sync_slot_ms),
            ("--worker-threads", args.worker_threads), ("--progress-every", args.progress_every),
        ]:
            cmd += [key, str(val)]
        for key, attr in CHECKPOINT_CLI_ARGS:
            cmd += [key, str(getattr(args, attr))]
        cmd += ["--algorithms"] + list(args.algorithms)
        if args.force_cpu:
            cmd += ["--force-cpu"]
        if args.g2g_fading:
            cmd += ["--g2g-fading"]
        else:
            cmd += ["--no-g2g-fading"]
        if not args.batch_forward:
            cmd += ["--no-batch-forward"]
        return cmd

    part_files = run_subprocess_part_jobs(
        chunks=chunks,
        parallel_parts=args.parallel_parts,
        output_for_part=lambda part_id, start, end: parts_dir / f"ablation_1x_raw_part_{part_id:02d}.csv",
        build_command=build_cmd,
        build_env=lambda: None,
        heartbeat_seconds=0,
        record_label="records",
        job_label=f"seed={seed}",
    )

    raw_rows = read_part_csv_rows(part_files)
    raw_csv = seed_dir / "ablation_1x_raw_results.csv"
    write_csv(raw_csv, raw_rows)

    seed_summary = summarize_seed(raw_rows, seed)
    summary_csv = seed_dir / "ablation_1x_summary.csv"
    write_csv(summary_csv, seed_summary)
    write_json(seed_dir / "ablation_1x_summary.json", seed_summary)

    print(f"[OK] seed={seed}: saved raw results {raw_csv}", flush=True)
    print(f"[OK] seed={seed}: saved summary {summary_csv}", flush=True)
    plan_payload = load_plan_bundle(plan_path)
    write_standard_outputs(
        seed_dir,
        raw_rows=raw_rows,
        summary_rows=seed_summary,
        plan=plan_payload,
        metadata=args_metadata(
            args,
            experiment="ablation_1x",
            scenario="ablation",
            extra={"seed": int(seed)},
        ),
    )
    print(f"[OK] seed={seed}: saved standard outputs", flush=True)
    return seed_summary


def aggregate_multiseed(args):
    root = Path(args.results_dir)
    raw_rows = []
    plans = {}
    seed_rows = []
    for seed in args.seeds:
        seed_dir = root / f"seed_{int(seed)}"
        raw_csv = seed_dir / "ablation_1x_raw_results.csv"
        if raw_csv.exists():
            raw_rows.extend(read_csv(raw_csv))
        plan_json = seed_dir / "ablation_1x_plan.json"
        if plan_json.exists():
            plans[str(int(seed))] = load_plan_bundle(plan_json)

        summary_csv = seed_dir / "ablation_1x_summary.csv"
        if not summary_csv.exists():
            print(f"[WARN] missing seed summary: {summary_csv}", flush=True)
            continue
        for row in read_csv(summary_csv):
            seed_rows.append(row)

    write_csv(root / "ablation_1x_seed_summaries.csv", seed_rows)
    groups = {}
    for row in seed_rows:
        groups.setdefault(row["algorithm"], []).append(row)

    summary = []
    for alg, rows in sorted(groups.items(), key=lambda item: ALG_CHOICES.index(item[0])):
        out = {
            "algorithm": alg,
            "num_seeds": len(rows),
            "seeds": " ".join(str(r["seed"]) for r in rows),
            "geometry_norm_scale": rows[0].get("geometry_norm_scale", ""),
            "sync_slot_ms": rows[0].get("sync_slot_ms", ""),
        }
        for metric in METRICS:
            arr = finite_arr(rows, f"{metric}_mean")
            out[f"{metric}_mean"] = float(np.mean(arr)) if len(arr) else np.nan
            out[f"{metric}_std"] = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            out[f"{metric}_sem"] = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
        summary.append(out)

    summary_csv = root / "ablation_1x_multiseed_summary.csv"
    write_csv(summary_csv, summary)
    write_json(root / "ablation_1x_multiseed_summary.json", summary)
    write_standard_outputs(
        root,
        raw_rows=raw_rows,
        summary_rows=summary,
        plan={"seeds": [int(s) for s in args.seeds], "plans": plans},
        metadata=args_metadata(
            args,
            experiment="ablation_1x_multiseed",
            scenario="ablation",
            extra={"seeds": [int(s) for s in args.seeds]},
        ),
    )
    print(f"[OK] Saved multiseed summary: {summary_csv}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--snapshot-path", default="data/snapshots/sagin_default_1x.npy")
    parser.add_argument("--results-dir", default="results/test/ablation_1x")
    parser.add_argument("--test-start", type=int, default=4500)
    parser.add_argument("--test-end", type=int, default=0)
    parser.add_argument("--num-test", type=int, default=DEFAULT_NUM_TEST)
    parser.add_argument("--lambda-rate", type=float, default=100.0)
    parser.add_argument("--initial-mode", choices=["fixed_mean", "poisson"], default="poisson")
    parser.add_argument("--max-step", type=int, default=2000)
    parser.add_argument("--add-interval-ms", type=float, default=30.0)
    parser.add_argument("--add-rounds", type=int, default=5)
    parser.add_argument("--num-flows", type=int, default=6)
    parser.add_argument("--source-start", type=int, default=0)
    parser.add_argument("--source-pool-size", type=int, default=30)
    parser.add_argument("--destination-start", type=int, default=78)
    parser.add_argument("--destination-pool-size", type=int, default=30)
    parser.add_argument("--num-satellites", type=int, default=3)
    parser.add_argument("--action-dim", type=int, default=10)
    parser.add_argument("--geometry-norm-scale", default="1")
    parser.add_argument(
        "--sync-slot-ms",
        type=float,
        default=0.0,
        help=f"For sync ablations, 0 means use the default {DEFAULT_SYNC_ABLATION_SLOT_MS:g} ms slot.",
    )
    parser.add_argument("--no-g2g-fading", action="store_true",
                        help="Disable fading and use deterministic ground-to-ground links.")
    parser.add_argument("--g2g-fading", action="store_true",
                        help="Enable random ground-to-ground NLOS fading. This is the default.")
    parser.add_argument("--max-plan-attempts-factor", type=int, default=200)
    parser.add_argument("--check-path-in-plan", action="store_true")
    parser.add_argument("--plan-progress-every", type=int, default=20)
    parser.add_argument("--plan-progress-seconds", type=float, default=60.0)
    parser.add_argument("--algorithms", nargs="+", choices=DEFAULT_ALGORITHMS, default=DEFAULT_ALGORITHMS)
    parser.add_argument(
        "--selected-checkpoints",
        default=None,
        help="selected_checkpoints JSON produced by validation; overrides checkpoint paths for requested algorithms.",
    )
    parser.add_argument("--amg-random-id-ckpt", default=os.environ.get("AMG_RANDOM_ID_CKPT", ABLATION_AMG_RANDOM_ID_CKPT))
    parser.add_argument("--amg-wo-mac-random-id-ckpt", default=os.environ.get("AMG_WO_MAC_RANDOM_ID_CKPT", ABLATION_AMG_WO_MAC_RANDOM_ID_CKPT))
    parser.add_argument("--amg-topology-only-random-id-ckpt", default=os.environ.get("AMG_TOPOLOGY_ONLY_RANDOM_ID_CKPT", ABLATION_AMG_TOPOLOGY_ONLY_RANDOM_ID_CKPT))
    parser.add_argument("--amg-sync-random-id-ckpt", default=os.environ.get("AMG_SYNC_RANDOM_ID_CKPT", ABLATION_AMG_SYNC_RANDOM_ID_CKPT))
    parser.add_argument("--gat-nope-random-id-ckpt", default=os.environ.get("AMG_GAT_NOPE_RANDOM_ID_CKPT", ABLATION_GAT_NOPE_RANDOM_ID_CKPT))
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--worker-threads", type=int, default=DEFAULT_WORKER_THREADS)
    parser.add_argument("--batch-forward", dest="batch_forward", action="store_true", default=True)
    parser.add_argument("--no-batch-forward", dest="batch_forward", action="store_false")
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--num-parts", type=int, default=6)
    parser.add_argument("--parallel-parts", type=int, default=DEFAULT_PARALLELISM)
    parser.add_argument("--reuse-plan", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=2026, help=argparse.SUPPRESS)
    parser.add_argument("--plan-path", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--part-id", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--chunk-start", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--chunk-end", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--part-output", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.g2g_fading = resolve_g2g_fading(args.g2g_fading, args.no_g2g_fading)
    args.algorithms = [canonical_algorithm(a) for a in args.algorithms]
    apply_selected_checkpoints(args)
    return args


def main():
    args = parse_args()
    geometry_norm_scale(args)
    if args.worker:
        worker_main(args)
        return

    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    if not args.aggregate_only:
        for seed in args.seeds:
            run_seed(args, int(seed))
    aggregate_multiseed(args)
    print_plot_command("ablation", args.results_dir)


if __name__ == "__main__":
    main()




