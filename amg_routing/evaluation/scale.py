"""
Network-scale zero-shot generalization test.

It evaluates checkpoints trained on the default 1x network directly on
1x/2x/3x scale-up SAGIN snapshots. Node density is unchanged; the scale-up is
implemented by adding horizontal grid cells.

This evaluator uses the curated AMG-Routing package utilities for
traffic generation, scale-aware endpoint pools, and static shortest paths.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from amg_routing.runtime import apply_runtime_env, resolve_g2g_fading, set_runtime_env_defaults

set_runtime_env_defaults(1)

import numpy as np
import torch

from amg_routing.cli_utils import print_plot_command
from amg_routing.experiment_defaults import DEFAULT_NUM_TEST
from amg_routing.parallel_defaults import DEFAULT_PARALLELISM, DEFAULT_WORKER_THREADS
from amg_routing.seed import set_global_seed
from amg_routing.traffic import make_poisson_arrival_counts_from_args
from amg_routing.snapshots import (
    build_node_types,
    compute_shortest_paths,
    default_scaled_snapshot_path,
    geometry_norm_scale_value,
    num_terrestrial_uav,
    source_destination_pools,
)

from amg_routing.evaluation.rollout import (
    ALG_ORDER,
    ALG_CHOICES,
    InMemoryLogger,
    make_env,
    make_env_with_reference_channel,
    run_one_algorithm,
    load_agents,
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
from amg_routing.names import canonical_algorithm
from amg_routing.evaluation.checkpoints import (
    add_main_checkpoint_args,
    apply_selected_main_checkpoints,
    main_checkpoint_cli_args,
)
from amg_routing.results import args_metadata, read_csv, write_csv, write_json, write_standard_outputs
from amg_routing.torch_utils import configure_torch_threads

def snapshot_path_for_scale(args, scale):
    if str(scale) in args.snapshot_paths:
        return args.snapshot_paths[str(scale)]
    return default_scaled_snapshot_path(int(scale))

def test_start_for_scale(args, scale, n_snapshots):
    if str(int(scale)) in args.test_starts:
        return int(args.test_starts[str(int(scale))])
    if int(n_snapshots) > 4500:
        return 4500
    if int(n_snapshots) > 800:
        return 800
    return int(max(0, int(0.8 * int(n_snapshots))))

def geometry_norm_scale_for_scale(args, scale):
    return geometry_norm_scale_value(args.geometry_norm_scale, scale)

def get_snapshot_count(snapshot_path):
    """Read the number of snapshots without loading huge generated 5x .npy files."""
    meta_path = Path(snapshot_path).with_suffix(".json")
    if meta_path.exists():
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            if "num_snapshots" in meta:
                return int(meta["num_snapshots"])
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return int(len(np.load(snapshot_path, allow_pickle=True)))

def build_plan_for_scale(args, scale, snapshot_path):
    """Build a deterministic test plan.

    The plan stage samples snapshot/source/destination/traffic records. Workers
    perform the reachability check once during evaluation, which avoids doing
    the same path computation both while planning and while testing.

    Use --check-path-in-plan only when plan-time feasibility checks are needed.
    """
    n_snapshots = get_snapshot_count(snapshot_path)
    test_start = test_start_for_scale(args, scale, n_snapshots)
    test_end = args.test_end if args.test_end and args.test_end > 0 else n_snapshots
    if test_start >= test_end:
        raise ValueError(f"test_start={test_start} >= test_end={test_end} for scale={scale}")
    test_size = int(test_end - test_start)

    endpoint_pool_size = None if int(args.endpoint_pool_size) <= 0 else int(args.endpoint_pool_size)
    source_pool, destination_pool = source_destination_pools(
        int(scale),
        num_flows=int(args.num_flows),
        pool_size=endpoint_pool_size,
        endpoint_mode=args.endpoint_mode,
        corner_block_cells=args.corner_block_cells,
    )
    plan_rng = np.random.RandomState(int(args.seed) + int(scale) * 10000)
    traffic_rng = np.random.RandomState(int(args.seed) + int(scale) * 10000 + 424242)

    snapshots_for_check = None
    if args.check_path_in_plan:
        print(f"[PLAN scale={scale}x] --check-path-in-plan enabled; this is slow for 5x.", flush=True)
        snapshots_for_check = np.load(snapshot_path, allow_pickle=True)

    plan = []
    attempts = 0
    start = time.time()
    last_print = start

    while len(plan) < int(args.num_test):
        attempts += 1
        if attempts > int(args.num_test) * int(args.max_plan_attempts_factor):
            raise RuntimeError(f"Could not build enough valid episodes for scale={scale}x")

        split_idx = int(plan_rng.randint(test_size))
        global_idx = int(test_start + split_idx)
        source_nodes = plan_rng.choice(source_pool, int(args.num_flows), replace=False).astype(np.int32)
        destination_nodes = plan_rng.choice(destination_pool, int(args.num_flows), replace=False).astype(np.int32)
        initial_packet_counts, scheduled_packet_batches = make_poisson_arrival_counts_from_args(args, traffic_rng)

        if args.check_path_in_plan:
            snapshot = snapshots_for_check[global_idx]
            node_types = build_node_types(snapshot, args.num_satellites)
            norm_scale = geometry_norm_scale_for_scale(args, scale)
            reference_env = make_env(
                snapshot,
                args.action_dim,
                node_types,
                destination_nodes,
                geometry_norm_scale=norm_scale,
                g2g_fading=args.g2g_fading,
            )
            paths = compute_shortest_paths(reference_env.link_delay, source_nodes, destination_nodes)
            if paths is None:
                now = time.time()
                if now - last_print >= float(args.plan_progress_seconds):
                    print(
                        f"[PLAN scale={scale}x] accepted={len(plan)}/{args.num_test}, attempts={attempts}, "
                        f"elapsed={(now-start)/60:.1f} min",
                        flush=True,
                    )
                    last_print = now
                continue

        plan.append({
            "scale": int(scale),
            "snapshot_path": snapshot_path,
            "endpoint_mode": args.endpoint_mode,
            "source_pool_size": int(len(source_pool)),
            "destination_pool_size": int(len(destination_pool)),
            "episode": int(len(plan) + 1),
            "split_snapshot_idx": split_idx,
            "global_snapshot_idx": global_idx,
            "source_nodes": [int(x) for x in source_nodes],
            "destination_nodes": [int(x) for x in destination_nodes],
            "initial_packet_counts": [int(x) for x in initial_packet_counts],
            "add_packets": scheduled_packet_batches.astype(int).tolist(),
            "episode_seed": int(args.seed + int(scale) * 1000000 + 100000 * (len(plan) + 1) + global_idx),
        })

        now = time.time()
        if (
            (args.plan_progress_every > 0 and len(plan) % args.plan_progress_every == 0)
            or now - last_print >= float(args.plan_progress_seconds)
            or len(plan) == int(args.num_test)
        ):
            elapsed = now - start
            eta = elapsed / max(len(plan), 1) * max(int(args.num_test) - len(plan), 0)
            print(
                f"[PLAN scale={scale}x] accepted={len(plan)}/{args.num_test}, attempts={attempts}, "
                f"elapsed={elapsed/60:.1f} min, eta={eta/60:.1f} min",
                flush=True,
            )
            last_print = now

    return plan

def build_parent_plan(args):
    all_plan = []
    for scale in args.scales:
        path = snapshot_path_for_scale(args, int(scale))
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Missing scale={scale}x snapshot file: {path}. "
                f"Run: python scripts/generate.py scale --scales {int(scale)}"
            )
        all_plan.extend(build_plan_for_scale(args, int(scale), path))
    return all_plan

def worker_main(args):
    apply_runtime_env(force_cpu=args.force_cpu, num_threads=args.worker_threads)
    configure_torch_threads(int(args.worker_threads))

    bundle = load_plan_bundle(args.plan_path)
    plan = plan_chunk_records(bundle, args.chunk_start, args.chunk_end)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    set_global_seed(args.seed)
    agents = load_agents(args, device, args.action_dim)
    loggers = {alg: InMemoryLogger(f"{alg}_scale", args.max_step) for alg in args.algorithms}

    snapshot_cache = {}
    raw_rows = []
    start_time = time.time()
    print(f"[PART {args.part_id}] start records {args.chunk_start+1}-{args.chunk_end}, device={device}", flush=True)

    for local_i, rec in enumerate(plan, 1):
        spath = rec["snapshot_path"]
        if spath not in snapshot_cache:
            snapshot_cache[spath] = np.load(spath, allow_pickle=True)
        snapshots = snapshot_cache[spath]
        snapshot = snapshots[int(rec["global_snapshot_idx"])]
        scale = int(rec["scale"])
        norm_scale = geometry_norm_scale_for_scale(args, scale)
        node_types = build_node_types(snapshot, args.num_satellites)
        source_nodes, destination_nodes, initial_packet_counts, scheduled_packet_batches = episode_plan_arrays(rec)

        sync_slot_ms = None if float(args.sync_slot_ms) <= 0 else float(args.sync_slot_ms)
        reference_env = make_env(
            snapshot,
            args.action_dim,
            node_types,
            destination_nodes,
            geometry_norm_scale=norm_scale,
            sync_slot_ms=sync_slot_ms,
            g2g_fading=args.g2g_fading,
        )
        paths = compute_shortest_paths(reference_env.link_delay, source_nodes, destination_nodes)
        if paths is None:
            for alg in args.algorithms:
                raw_rows.append({
                    "scale": scale,
                    "scale_label": f"{scale}x",
                    "geometry_norm_scale": norm_scale,
                    "sync_slot_ms": float(args.sync_slot_ms),
                    "num_terrestrial_uav": num_terrestrial_uav(scale),
                    "episode": int(rec["episode"]),
                    "global_snapshot_idx": int(rec["global_snapshot_idx"]),
                    "lambda_rate": float(args.lambda_rate),
                    "algorithm": alg,
                    "delay": np.nan,
                    "throughput": 0.0,
                    "loss_rate": 1.0,
                    "delivered_count": 0,
                    "status": "failed: no_shortest_path",
                })
            continue

        for alg in args.algorithms:
            env = make_env_with_reference_channel(
                snapshot,
                args.action_dim,
                node_types,
                destination_nodes,
                reference_env,
                geometry_norm_scale=norm_scale,
                sync_slot_ms=sync_slot_ms,
                g2g_fading=args.g2g_fading,
            )
            try:
                set_global_seed(int(rec["episode_seed"]) + ALG_CHOICES.index(alg))
                delivered_count, latest = run_one_algorithm(
                    alg, env, loggers[alg], agents, source_nodes, initial_packet_counts, scheduled_packet_batches, paths, args, args.action_dim, jitter=None
                )
                status = "ok"
            except Exception as exc:
                delivered_count, latest, status = failed_route_result(exc)

            raw_rows.append({
                "scale": scale,
                "scale_label": f"{scale}x",
                "geometry_norm_scale": norm_scale,
                "sync_slot_ms": float(args.sync_slot_ms),
                "num_terrestrial_uav": num_terrestrial_uav(scale),
                "episode": int(rec["episode"]),
                "global_snapshot_idx": int(rec["global_snapshot_idx"]),
                "lambda_rate": float(args.lambda_rate),
                "algorithm": alg,
                "delay": latest["delay"],
                "throughput": latest["throughput"],
                "loss_rate": latest["loss_rate"],
                "delivered_count": int(delivered_count),
                "status": status,
            })

        if args.progress_every > 0 and (local_i % args.progress_every == 0 or local_i == len(plan)):
            elapsed = time.time() - start_time
            eta = elapsed / max(local_i, 1) * max(len(plan) - local_i, 0)
            print(f"[PART {args.part_id}] {local_i}/{len(plan)} records, elapsed={elapsed/60:.1f} min, eta={eta/60:.1f} min", flush=True)

    out = Path(args.part_output)
    write_csv(out, raw_rows, fieldnames=[
        "scale", "scale_label", "geometry_norm_scale", "sync_slot_ms", "num_terrestrial_uav", "episode", "global_snapshot_idx",
        "lambda_rate", "algorithm", "delay", "throughput", "loss_rate", "delivered_count", "status"
    ])
    print(f"[PART {args.part_id}] finished: {out}", flush=True)

def summarize(raw_rows):
    groups = {}
    for r in raw_rows:
        groups.setdefault((r["scale_label"], r["algorithm"]), []).append(r)
    summary = []
    for (scale_label, alg), rows in sorted(groups.items(), key=lambda x: (int(str(x[0][0]).replace("x","")), ALG_CHOICES.index(x[0][1]))):
        ok = [r for r in rows if r.get("status") == "ok"]
        def arr(key):
            return np.asarray([float(r[key]) for r in ok], dtype=float)
        delay, thr, loss = arr("delay"), arr("throughput"), arr("loss_rate")
        summary.append({
            "scale_label": scale_label,
            "geometry_norm_scale": rows[0].get("geometry_norm_scale", ""),
            "sync_slot_ms": rows[0].get("sync_slot_ms", ""),
            "algorithm": alg,
            "num_episodes": len(rows),
            "num_ok": len(ok),
            "delay_mean": float(np.nanmean(delay)) if len(delay) else np.nan,
            "delay_std": float(np.nanstd(delay)) if len(delay) else np.nan,
            "throughput_mean": float(np.nanmean(thr)) if len(thr) else np.nan,
            "throughput_std": float(np.nanstd(thr)) if len(thr) else np.nan,
            "loss_rate_mean": float(np.nanmean(loss)) if len(loss) else np.nan,
            "loss_rate_std": float(np.nanstd(loss)) if len(loss) else np.nan,
        })
    return summary

def _scale_sort_key(row):
    scale_label = str(row.get("scale_label", f"{row.get('scale', '')}x"))
    try:
        scale_num = int(scale_label.replace("x", ""))
    except ValueError:
        scale_num = 0
    try:
        episode = int(row.get("episode", 0))
    except ValueError:
        episode = 0
    alg = row.get("algorithm", "")
    alg_order = ALG_CHOICES.index(alg) if alg in ALG_CHOICES else len(ALG_CHOICES)
    return scale_num, episode, alg_order

def merge_scale_raw_rows(results_dir, new_rows):
    """Merge sequential scale runs in one results directory.

    Re-running a scale replaces that scale's rows; other scale labels already
    present in the directory are preserved. This supports both one-shot
    ``--scales 2 3`` runs and step-by-step 2x then 3x runs.
    """
    existing_csv = Path(results_dir) / "scale_generalization_raw_results.csv"
    if not existing_csv.exists():
        return sorted(new_rows, key=_scale_sort_key)
    existing_rows = read_csv(existing_csv)
    new_labels = {str(r.get("scale_label")) for r in new_rows}
    kept_rows = [r for r in existing_rows if str(r.get("scale_label")) not in new_labels]
    return sorted(kept_rows + list(new_rows), key=_scale_sort_key)

def merge_scale_plan_payload(results_dir, current_payload, new_rows):
    existing_plan = Path(results_dir) / "plan.json"
    if not existing_plan.exists():
        return current_payload
    try:
        existing_plan_rows = load_plan_records(existing_plan)
    except (OSError, json.JSONDecodeError, AttributeError):
        existing_plan_rows = []
    new_labels = {str(r.get("scale_label")) for r in new_rows}
    kept_plan = []
    for rec in existing_plan_rows:
        label = f"{int(rec.get('scale'))}x" if "scale" in rec else str(rec.get("scale_label", ""))
        if label not in new_labels:
            kept_plan.append(rec)
    merged_payload = dict(current_payload)
    merged_payload["plan"] = kept_plan + list(current_payload.get("plan", []))
    return merged_payload

def run_parent(args):
    results_dir = Path(args.results_dir)
    parts_dir = results_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    plan_path = results_dir / "scale_test_plan.json"
    if args.reuse_plan and plan_path.exists():
        plan = load_plan_records(plan_path)
        print(f"[OK] Reusing plan: {plan_path}", flush=True)
    else:
        print("[INFO] Building fixed scale test plan...", flush=True)
        plan = build_parent_plan(args)
        plan_payload = {"args": vars(args), "plan": plan}
        write_json(plan_path, plan_payload)
        print(f"[OK] Saved test plan: {plan_path}", flush=True)

    chunks = plan_chunks(len(plan), args.num_parts)
    script = Path(__file__).resolve()

    def build_cmd(part_id, start, end, out):
        cmd = [sys.executable, str(script), "--worker", "--plan-path", str(plan_path),
               "--part-id", str(part_id), "--chunk-start", str(start), "--chunk-end", str(end),
               "--part-output", str(out)]
        for key, val in [
            ("--results-dir", args.results_dir), ("--seed", args.seed), ("--lambda-rate", args.lambda_rate),
            ("--max-step", args.max_step), ("--add-interval-ms", args.add_interval_ms), ("--add-rounds", args.add_rounds),
            ("--initial-mode", args.initial_mode), ("--num-flows", args.num_flows),
            ("--num-satellites", args.num_satellites), ("--action-dim", args.action_dim),
            ("--geometry-norm-scale", args.geometry_norm_scale),
            ("--sync-slot-ms", args.sync_slot_ms),
            ("--worker-threads", args.worker_threads), ("--progress-every", args.progress_every),
        ]:
            cmd += [key, str(val)]
        cmd += main_checkpoint_cli_args(args)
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
        output_for_part=lambda part_id, start, end: parts_dir / f"scale_raw_results_part_{part_id:02d}.csv",
        build_command=build_cmd,
        build_env=lambda: None,
        heartbeat_seconds=0,
        record_label="records",
    )

    raw_rows = read_part_csv_rows(part_files)
    current_raw_rows = list(raw_rows)
    raw_rows = merge_scale_raw_rows(results_dir, current_raw_rows)
    raw_csv = results_dir / "scale_generalization_raw_results.csv"
    write_csv(raw_csv, raw_rows)

    summary = summarize(raw_rows)
    summary_csv = results_dir / "scale_generalization_summary.csv"
    write_csv(summary_csv, summary)
    write_json(results_dir / "scale_generalization_summary.json", summary)

    print(f"[OK] Saved raw results: {raw_csv}", flush=True)
    print(f"[OK] Saved summary: {summary_csv}", flush=True)
    plan_payload = load_plan_bundle(plan_path)
    plan_payload = merge_scale_plan_payload(results_dir, plan_payload, current_raw_rows)
    write_standard_outputs(
        results_dir,
        raw_rows=raw_rows,
        summary_rows=summary,
        plan=plan_payload,
        metadata=args_metadata(args, experiment="scale_generalization", scenario="scale"),
    )
    print(f"[OK] Saved standard outputs: raw_results.csv, summary.csv, plan.json, metadata.json", flush=True)
    print_plot_command("scale", args.results_dir)

def parse_snapshot_paths(items):
    d = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError("--snapshot-paths entries must look like 2=path.npy")
        k, v = item.split("=", 1)
        d[str(int(k))] = v
    return d

def add_args(parser):
    parser.add_argument("--scales", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--snapshot-paths", nargs="*", default=[],
                        help="Optional overrides, e.g. --snapshot-paths 2=data/snapshots/sagin_scale_2x.npy")
    parser.add_argument("--results-dir", default="results/test/scale_generalization")
    parser.add_argument("--test-start", type=int, default=800, help=argparse.SUPPRESS)
    parser.add_argument("--test-starts", nargs="*", default=[],
                        help="Optional per-scale starts, e.g. --test-starts 1=4500 2=800 3=800. Defaults: 1x uses 4500 when available; generated 1001 files use 800.")
    parser.add_argument("--test-end", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-test", type=int, default=DEFAULT_NUM_TEST)
    parser.add_argument("--lambda-rate", type=float, default=100.0)
    parser.add_argument("--initial-mode", choices=["fixed_mean", "poisson"], default="fixed_mean")
    parser.add_argument("--max-step", type=int, default=2000)
    parser.add_argument("--add-interval-ms", type=float, default=30.0)
    parser.add_argument("--add-rounds", type=int, default=5)
    parser.add_argument("--num-flows", type=int, default=6)
    parser.add_argument(
        "--endpoint-mode",
        choices=["corner_block", "extreme"],
        default="extreme",
        help=(
            "Endpoint pool rule. extreme uses first/last-N terrestrial nodes and is the default, "
            "matching default/density 1x when N=30; corner_block keeps the scale-dependent corner blocks."
        ),
    )
    parser.add_argument("--endpoint-pool-size", type=int, default=0,
                        help="Use 0 for the full corner block, or for N=30 under --endpoint-mode extreme.")
    parser.add_argument(
        "--corner-block-cells",
        type=int,
        default=None,
        help="Override corner-block side length in small cells; used only with --endpoint-mode corner_block.",
    )
    parser.add_argument("--num-satellites", type=int, default=3)
    parser.add_argument("--action-dim", type=int, default=10)
    parser.add_argument("--geometry-norm-scale", default="1",
                        help="Observation geometry normalization scale. Use 1 for fixed 1x normalization, or auto to use each test scale.")
    parser.add_argument("--max-plan-attempts-factor", type=int, default=200)
    parser.add_argument("--plan-progress-every", type=int, default=20)
    parser.add_argument("--plan-progress-seconds", type=float, default=60.0)
    parser.add_argument("--check-path-in-plan", action="store_true",
                        help="Check Dijkstra feasibility during plan construction. Very slow for large scales.")
    parser.add_argument("--algorithms", nargs="+", choices=ALG_ORDER, default=ALG_ORDER)
    add_main_checkpoint_args(parser)
    parser.add_argument("--sync-slot-ms", type=float, default=0.0,
                        help="Use 0 for the original asynchronous environment; set e.g. 1.0 for slot-synchronous transmission.")
    parser.add_argument("--no-g2g-fading", action="store_true",
                        help="Disable fading and use deterministic ground-to-ground links.")
    parser.add_argument("--g2g-fading", action="store_true",
                        help="Enable random ground-to-ground NLOS fading. This is the default.")
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--worker-threads", type=int, default=DEFAULT_WORKER_THREADS)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--batch-forward", dest="batch_forward", action="store_true", default=True)
    parser.add_argument("--no-batch-forward", dest="batch_forward", action="store_false")
    parser.add_argument("--num-parts", type=int, default=6)
    parser.add_argument("--parallel-parts", type=int, default=DEFAULT_PARALLELISM,
                        help="Keep small for large scales because each worker loads large snapshot files.")
    parser.add_argument("--reuse-plan", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--plan-path", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--part-id", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--chunk-start", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--chunk-end", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--part-output", default=None, help=argparse.SUPPRESS)

def main():
    parser = argparse.ArgumentParser()
    add_args(parser)
    args = parser.parse_args()
    args.g2g_fading = resolve_g2g_fading(args.g2g_fading, args.no_g2g_fading)
    args.algorithms = [canonical_algorithm(a) for a in args.algorithms]
    apply_selected_main_checkpoints(args, args.algorithms)
    args.snapshot_paths = parse_snapshot_paths(args.snapshot_paths)
    args.test_starts = parse_snapshot_paths(args.test_starts)
    try:
        geometry_norm_scale_for_scale(args, 1)
    except ValueError as exc:
        parser.error(str(exc))

    if args.worker:
        worker_main(args)
    else:
        run_parent(args)

if __name__ == "__main__":
    main()




