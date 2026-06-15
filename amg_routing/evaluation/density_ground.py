"""Evaluate ground-node-density sensitivity while preserving the default 1x baseline."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from amg_routing.runtime import apply_runtime_env, build_child_env, resolve_g2g_fading, set_runtime_env_defaults

set_runtime_env_defaults(1)

import numpy as np
import torch

from amg_routing.algorithms.registry import PUBLIC_MAIN_ALGORITHMS
from amg_routing.cli_utils import print_plot_command
from amg_routing.experiment_defaults import DEFAULT_NUM_TEST
from amg_routing.masking import mask_inactive_nodes
from amg_routing.names import canonical_algorithm
from amg_routing.parallel_defaults import DEFAULT_PARALLELISM, DEFAULT_WORKER_THREADS
from amg_routing.results import args_metadata, write_csv, write_json, write_standard_outputs
from amg_routing.seed import set_global_seed
from amg_routing.snapshots import build_node_types
from amg_routing.torch_utils import configure_torch_threads
from amg_routing.traffic import make_poisson_arrival_counts_rounded_initial
from amg_routing.evaluation.density_common import cell_bounds, make_default_row, preserve_original_channel_in_extended
from amg_routing.env_constants import DEFAULT_G2G_FADING
from amg_routing.evaluation.failures import failed_route_result
from amg_routing.evaluation.parallel import read_part_csv_rows, run_subprocess_part_jobs
from amg_routing.episode_plan import (
    episode_plan_arrays,
    load_plan_bundle,
    plan_chunk_records,
    plan_chunks,
    plan_metadata,
)
from amg_routing.evaluation.rollout import (
    InMemoryLogger,
    get_shortest_paths_or_none,
    load_agents,
    make_env,
    make_env_with_reference_channel,
    run_one_algorithm,
)
from amg_routing.evaluation.summaries import print_status_counts, require_ok_status, summarize_ok_groups
from amg_routing.evaluation.checkpoints import (
    add_main_checkpoint_args,
    apply_selected_main_checkpoints,
    main_checkpoint_cli_args,
)

ALG_ORDER = list(PUBLIC_MAIN_ALGORITHMS)
DEFAULT_ALGORITHMS = ALG_ORDER


def build_selection_table(seed):
    rng = np.random.RandomState(int(seed) + 83001)
    table = {}
    for cell in range(9):
        table[f"{cell}_ground_perm"] = [int(x) for x in rng.permutation(4)]

        table[f"{cell}_ground"] = int(table[f"{cell}_ground_perm"][0])
    return table


def original_ground_nodes_per_grid(cell):
    base = int(cell) * 12
    return list(range(base, base + 4))


def active_original_nodes_for_ground_count(ground_count, selection_table, protected_nodes, num_satellites=3):
    """Active nodes for ground_count<=4 on original 111-node topology.

    UAV nodes and satellites are always active.
    In each ground grid, ground_count ground nodes are kept by a fixed seed.
    Any source/destination ground node in protected_nodes is also kept.

    For ground_count=4 this returns all original nodes, i.e. the default baseline.
    """
    ground_count = int(ground_count)
    if ground_count < 1 or ground_count > 4:
        raise ValueError(f"ground_count must be between 1 and 4 here, got {ground_count}")

    active = set()

    for cell in range(9):
        base = cell * 12

        ground_nodes = original_ground_nodes_per_grid(cell)
        ground_perm = selection_table[f"{cell}_ground_perm"]
        for idx in ground_perm[:ground_count]:
            active.add(ground_nodes[int(idx)])

        active.update(range(base + 4, base + 12))

    active.update(int(x) for x in protected_nodes)

    n_non_sat = 108
    active.update(range(n_non_sat, n_non_sat + int(num_satellites)))
    return sorted(active)


def build_extended_snapshot_ground_count(base_snapshot, global_snapshot_idx, args, ground_count):
    """Build extended topology for ground_count>4 per ground grid.

    Original node order is preserved as indices 0..107 for non-satellite nodes.
    New ground nodes are appended after original non-satellite nodes and before satellites:
        original 108 non-satellite nodes
        added ground nodes
        original 3 satellites

    For example:
        ground_count=8 adds 4 ground nodes per cell.
    """
    ground_count = int(ground_count)
    if ground_count <= 4:
        raise ValueError(f"Extended snapshot is only for ground_count>4, got {ground_count}")

    extra_per_grid = ground_count - 4

    base = np.asarray(base_snapshot, dtype=object)
    n_cols = base.shape[1]

    rows = []
    for i in range(108):
        rows.append(np.copy(base[i]))

    for cell in range(9):
        lon0, lon1, lat0, lat1 = cell_bounds(cell)
        for extra in range(extra_per_grid):
            rng = np.random.RandomState(
                int(args.seed) + int(global_snapshot_idx) * 1009 + cell * 97 + extra * 13 + 110000 + ground_count * 17
            )
            rows.append(make_default_row(
                n_cols,
                rng.uniform(lon0, lon1),
                rng.uniform(lat0, lat1),
                0.0,
            ))

    for s in range(args.num_satellites):
        rows.append(np.copy(base[-args.num_satellites + s]))

    return np.asarray(rows, dtype=object)


def make_reference_for_count(base_snapshot, global_idx, action_dim, destination_nodes, ground_count, selection_table, protected_nodes, args):
    ground_count = int(ground_count)
    g2g_fading = bool(getattr(args, "g2g_fading", DEFAULT_G2G_FADING))

    if ground_count <= 4:
        snapshot = np.copy(base_snapshot)
        node_types = build_node_types(snapshot, args.num_satellites)

        set_global_seed(int(args.seed) + int(global_idx))
        ref = make_env(
            snapshot,
            action_dim,
            node_types,
            destination_nodes,
            g2g_fading=g2g_fading,
        )

        if ground_count < 4:
            active = active_original_nodes_for_ground_count(ground_count, selection_table, protected_nodes, args.num_satellites)
            mask_inactive_nodes(ref, active)

        return snapshot, node_types, ref

    orig_snapshot = np.copy(base_snapshot)
    orig_node_types = build_node_types(orig_snapshot, args.num_satellites)
    set_global_seed(int(args.seed) + int(global_idx))
    orig_ref = make_env(
        orig_snapshot,
        action_dim,
        orig_node_types,
        destination_nodes,
        g2g_fading=g2g_fading,
    )

    ext_snapshot = build_extended_snapshot_ground_count(base_snapshot, global_idx, args, ground_count)
    ext_node_types = build_node_types(ext_snapshot, args.num_satellites)
    set_global_seed(int(args.seed) + int(global_idx) + 919000 + ground_count * 1000)
    ext_ref = make_env(
        ext_snapshot,
        action_dim,
        ext_node_types,
        destination_nodes,
        g2g_fading=g2g_fading,
    )
    preserve_original_channel_in_extended(ext_ref, orig_ref, original_n=111, num_satellites=args.num_satellites)
    return ext_snapshot, ext_node_types, ext_ref


def summarize_rows(raw_rows):
    return summarize_ok_groups(
        raw_rows,
        group_key=lambda row: (int(row["ground_per_grid"]), row["algorithm"]),
        row_fields=lambda key: {"ground_per_grid": key[0], "algorithm": key[1]},
    )


def build_test_plan(args, snapshots, test_snapshots, selection_table, action_dim):
    plan_rng = np.random.RandomState(args.seed)
    traffic_rng = np.random.RandomState(args.seed + int(round(args.lambda_rate * 1000)) + 1000003)

    plan = []
    attempts = 0
    start_time = time.time()
    last_print_time = start_time

    while len(plan) < args.num_test:
        attempts += 1
        if attempts > args.num_test * args.max_plan_attempts_factor:
            raise RuntimeError(
                f"Could not build {args.num_test} valid test episodes after {attempts} attempts. "
                f"Try --reachability-filter default4 or none."
            )

        split_idx = int(plan_rng.randint(len(test_snapshots)))
        global_idx = int(args.test_start + split_idx)
        base_snapshot = test_snapshots[split_idx]

        source_nodes = plan_rng.choice(args.source_pool_size, args.num_flows, replace=False).astype(np.int32)
        destination_nodes = plan_rng.choice(np.arange(args.dest_start, args.dest_end), args.num_flows, replace=False).astype(np.int32)

        initial_packet_counts, scheduled_packet_batches = make_poisson_arrival_counts_rounded_initial(
            args.lambda_rate, args.num_flows, args.add_rounds, args.add_interval_ms, traffic_rng, args.initial_mode
        )

        episode_seed = int(args.seed + 100000 * (len(plan) + 1) + global_idx)
        protected = set(int(x) for x in list(source_nodes) + list(destination_nodes))

        accepted = True
        counts_to_check = list(args.ground_counts)
        if args.reachability_filter == "default4":
            counts_to_check = [4]
        elif args.reachability_filter == "none":
            counts_to_check = []

        for ground_count in counts_to_check:
            set_global_seed(episode_seed + int(ground_count) * 1000)
            snapshot, node_types, ref = make_reference_for_count(
                base_snapshot, global_idx, action_dim, destination_nodes, int(ground_count), selection_table, protected, args
            )
            if get_shortest_paths_or_none(ref, source_nodes) is None:
                accepted = False
                break

        if accepted:
            plan.append({
                "episode": int(len(plan) + 1),
                "split_snapshot_idx": split_idx,
                "global_snapshot_idx": global_idx,
                "source_nodes": [int(x) for x in source_nodes],
                "destination_nodes": [int(x) for x in destination_nodes],
                "initial_packet_counts": [int(x) for x in initial_packet_counts],
                "add_packets": scheduled_packet_batches.astype(int).tolist(),
                "episode_seed": episode_seed,
            })

        now = time.time()
        should_print = False
        if args.plan_progress_every > 0 and accepted and (len(plan) % args.plan_progress_every == 0 or len(plan) == args.num_test):
            should_print = True
        if args.plan_attempt_progress_every > 0 and attempts % args.plan_attempt_progress_every == 0:
            should_print = True
        if now - last_print_time >= args.plan_progress_seconds:
            should_print = True
        if should_print:
            elapsed = now - start_time
            rate = len(plan) / max(attempts, 1)
            eta = elapsed / max(len(plan), 1) * max(args.num_test - len(plan), 0) if len(plan) else float("nan")
            print(f"[PLAN] accepted={len(plan)}/{args.num_test}, attempts={attempts}, accept_rate={100*rate:.1f}%, elapsed={elapsed/60:.1f} min, eta={eta/60:.1f} min", flush=True)
            last_print_time = now

    return plan, attempts


def worker_main(args):
    apply_runtime_env(force_cpu=args.force_cpu, num_threads=args.worker_threads)
    configure_torch_threads(int(args.worker_threads))

    bundle = load_plan_bundle(args.plan_path)
    plan = plan_chunk_records(bundle, args.chunk_start, args.chunk_end)
    selection_table = {}
    for k, v in plan_metadata(bundle)["selection_table"].items():
        if isinstance(v, list):
            selection_table[str(k)] = [int(x) for x in v]
        else:
            selection_table[str(k)] = int(v)
    for cell in range(9):
        if f"{cell}_ground_perm" not in selection_table:
            first = int(selection_table.get(f"{cell}_ground", 0))
            rest = [x for x in range(4) if x != first]
            selection_table[f"{cell}_ground_perm"] = [first] + rest

    snapshots = np.load(args.snapshot_path, allow_pickle=True)
    test_end = args.test_end if args.test_end and args.test_end > 0 else len(snapshots)
    test_snapshots = snapshots[args.test_start:test_end]

    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    set_global_seed(args.seed)
    action_dim = args.action_dim

    print(f"[PART {args.part_id}] Starting episodes {args.chunk_start + 1}-{args.chunk_end} ({len(plan)} episodes), device={device}", flush=True)
    agents = load_agents(args, device, action_dim)

    loggers = {}
    for ground_count in args.ground_counts:
        for alg in args.algorithms:
            loggers[(int(ground_count), alg)] = InMemoryLogger(f"{alg}_ground{ground_count}", args.max_step)

    raw_rows = []
    start = time.time()

    for local_i, rec in enumerate(plan, 1):
        base_snapshot = test_snapshots[int(rec["split_snapshot_idx"])]
        global_idx = int(rec["global_snapshot_idx"])
        source_nodes, destination_nodes, initial_packet_counts, scheduled_packet_batches = episode_plan_arrays(rec)
        protected = set(int(x) for x in list(source_nodes) + list(destination_nodes))

        for ground_count in args.ground_counts:
            ground_count = int(ground_count)
            set_global_seed(int(rec["episode_seed"]) + ground_count * 1000)
            snapshot, node_types, ref = make_reference_for_count(
                base_snapshot, global_idx, action_dim, destination_nodes, ground_count, selection_table, protected, args
            )
            paths = get_shortest_paths_or_none(ref, source_nodes)

            if paths is None and args.reachability_filter == "none":
                for alg in args.algorithms:
                    raw_rows.append({
                        "episode": int(rec["episode"]),
                        "global_snapshot_idx": global_idx,
                        "ground_per_grid": ground_count,
                        "algorithm": alg,
                        "delay": np.nan,
                        "throughput": 0.0,
                        "loss_rate": 1.0,
                        "delivered_count": 0,
                        "status": "no_shortest_path",
                    })
                continue
            if paths is None:
                raise RuntimeError(f"Unexpected no-path for ground={ground_count}, episode={rec['episode']}")

            for alg in args.algorithms:
                env = make_env_with_reference_channel(
                    snapshot,
                    action_dim,
                    node_types,
                    destination_nodes,
                    ref,
                )
                try:
                    set_global_seed(int(rec["episode_seed"]) + ground_count * 1000 + ALG_ORDER.index(alg))
                    delivered_count, latest = run_one_algorithm(
                        alg, env, loggers[(ground_count, alg)], agents, source_nodes, initial_packet_counts, scheduled_packet_batches, paths, args, action_dim
                    )
                    status = "ok"
                except Exception as exc:
                    delivered_count, latest, status = failed_route_result(exc)

                raw_rows.append({
                    "episode": int(rec["episode"]),
                    "global_snapshot_idx": global_idx,
                    "ground_per_grid": ground_count,
                    "algorithm": alg,
                    "delay": latest["delay"],
                    "throughput": latest["throughput"],
                    "loss_rate": latest["loss_rate"],
                    "delivered_count": int(delivered_count),
                    "status": status,
                })

        if args.progress_every > 0 and (local_i % args.progress_every == 0 or local_i == len(plan)):
            elapsed = time.time() - start
            avg = elapsed / max(local_i, 1)
            eta = avg * max(len(plan) - local_i, 0)
            print(f"[PART {args.part_id}] {local_i}/{len(plan)} episodes ({100*local_i/max(len(plan),1):.1f}%), elapsed={elapsed/60:.1f} min, eta={eta/60:.1f} min", flush=True)

    out_path = Path(args.part_output)
    write_csv(out_path, raw_rows, fieldnames=[
        "episode", "global_snapshot_idx", "ground_per_grid", "algorithm",
        "delay", "throughput", "loss_rate", "delivered_count", "status"
    ])

    print(f"[PART {args.part_id}] Finished. Output={out_path}", flush=True)
    print_status_counts(raw_rows, prefix=f"[PART {args.part_id}] status ", header=None, flush=True)


def build_parent_plan(args):
    apply_runtime_env(force_cpu=args.force_cpu)

    set_global_seed(args.seed)
    action_dim = args.action_dim
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    snapshots = np.load(args.snapshot_path, allow_pickle=True)
    test_end = args.test_end if args.test_end and args.test_end > 0 else len(snapshots)
    test_snapshots = snapshots[args.test_start:test_end]

    selection_table = build_selection_table(args.seed)

    print("Baseline-preserving ground sweep settings:")
    print(f"  ground_counts={args.ground_counts}")
    print(f"  source_pool=0..{args.source_pool_size-1}")
    print(f"  destination_pool={args.dest_start}..{args.dest_end-1}")
    print(f"  endpoint_policy=protect source/destination ground nodes from masking")
    print(f"  reachability_filter={args.reachability_filter}")
    print(f"  g2g_fading={args.g2g_fading}")
    print(f"  selection_table_for_ground1={selection_table}")

    print("[INFO] Building fixed ground test plan...")
    plan, attempts = build_test_plan(args, snapshots, test_snapshots, selection_table, action_dim)
    print(f"[OK] Built {len(plan)} test episodes after {attempts} attempts.")

    bundle = {
        "metadata": {
            "snapshot_path": args.snapshot_path,
            "total_snapshots": int(len(snapshots)),
            "test_start": int(args.test_start),
            "test_end": int(test_end),
            "num_test": int(args.num_test),
            "seed": int(args.seed),
            "lambda_rate": float(args.lambda_rate),
            "ground_counts": [int(x) for x in args.ground_counts],
            "source_pool": [0, int(args.source_pool_size) - 1],
            "destination_pool": [int(args.dest_start), int(args.dest_end) - 1],
            "endpoint_policy": "original endpoints; source/destination ground nodes are protected from masking",
            "baseline_policy": "ground=4 uses original 111-node topology; ground=2 masks original ground relays; ground=20 extends original topology",
            "selection_table": selection_table,
            "reachability_filter": args.reachability_filter,
            "g2g_fading": bool(args.g2g_fading),
        },
        "plan": plan,
    }

    plan_path = results_dir / "ground_test_plan.json"
    write_json(plan_path, bundle)
    print(f"[OK] Saved test plan: {plan_path}")
    return plan_path, plan


def run_subprocess_parts(args, plan_path, plan):
    results_dir = Path(args.results_dir)
    parts_dir = results_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    chunks = plan_chunks(len(plan), args.num_parts)

    def build_cmd(part_id, start, end, output):
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--worker",
            "--plan-path", str(plan_path),
            "--part-id", str(part_id),
            "--chunk-start", str(start),
            "--chunk-end", str(end),
            "--part-output", str(output),
            "--snapshot-path", args.snapshot_path,
            "--results-dir", args.results_dir,
            "--test-start", str(args.test_start),
            "--test-end", str(args.test_end),
            "--seed", str(args.seed),
            "--num-test", str(args.num_test),
            "--lambda-rate", str(args.lambda_rate),
            "--max-step", str(args.max_step),
            "--add-interval-ms", str(args.add_interval_ms),
            "--add-rounds", str(args.add_rounds),
            "--initial-mode", args.initial_mode,
            "--num-flows", str(args.num_flows),
            "--source-pool-size", str(args.source_pool_size),
            "--dest-start", str(args.dest_start),
            "--dest-end", str(args.dest_end),
            "--num-satellites", str(args.num_satellites),
            "--action-dim", str(args.action_dim),
            "--reachability-filter", args.reachability_filter,
            "--max-plan-attempts-factor", str(args.max_plan_attempts_factor),
            "--worker-threads", str(args.worker_threads),
            "--progress-every", str(args.progress_every),
        ]
        cmd.extend(main_checkpoint_cli_args(args))
        cmd.extend(["--ground-counts"] + [str(x) for x in args.ground_counts])
        cmd.extend(["--algorithms"] + list(args.algorithms))
        if args.force_cpu:
            cmd.append("--force-cpu")
        if args.g2g_fading:
            cmd.append("--g2g-fading")
        else:
            cmd.append("--no-g2g-fading")
        if not args.batch_forward:
            cmd.append("--no-batch-forward")
        return cmd

    return run_subprocess_part_jobs(
        chunks=chunks,
        parallel_parts=args.parallel_parts,
        output_for_part=lambda part_id, start, end: parts_dir / f"ground_sweep_raw_results_part_{part_id:02d}.csv",
        build_command=build_cmd,
        build_env=lambda: build_child_env(force_cpu=args.force_cpu, num_threads=args.worker_threads),
        heartbeat_seconds=args.parent_heartbeat_seconds,
    )


def merge_and_summarize(args, part_files):
    results_dir = Path(args.results_dir)
    all_rows = read_part_csv_rows(part_files)

    all_rows.sort(key=lambda r: (
        int(r["episode"]),
        int(r["ground_per_grid"]),
        ALG_ORDER.index(r["algorithm"]) if r["algorithm"] in ALG_ORDER else 999
    ))

    raw_csv = results_dir / "ground_sweep_raw_results.csv"
    write_csv(raw_csv, all_rows, fieldnames=[
        "episode", "global_snapshot_idx", "ground_per_grid", "algorithm",
        "delay", "throughput", "loss_rate", "delivered_count", "status"
    ])
    print(f"[OK] Saved merged raw results: {raw_csv}")

    require_ok_status(all_rows, raw_csv)

    summary = summarize_rows(all_rows)
    summary_csv = results_dir / "ground_sweep_summary.csv"
    write_csv(summary_csv, summary)
    print(f"[OK] Saved summary: {summary_csv}")

    write_json(results_dir / "ground_sweep_summary.json", {"summary": summary})
    print(f"[OK] Saved summary JSON: {results_dir / 'ground_sweep_summary.json'}")
    plan_payload = load_plan_bundle(results_dir / "ground_test_plan.json")
    write_standard_outputs(
        results_dir,
        raw_rows=all_rows,
        summary_rows=summary,
        plan=plan_payload,
        metadata=args_metadata(args, experiment="density_ground", scenario="ground_density"),
    )
    print("[OK] Saved standard outputs: raw_results.csv, summary.csv, plan.json, metadata.json")

    print("\nSelected summary:")
    for r in summary:
        print(f"ground={r['ground_per_grid']}, alg={r['algorithm']}: delay={float(r['delay_mean']):.4f}, throughput={float(r['throughput_mean']):.4f}, loss={float(r['loss_rate_mean']):.4f}, n={r['n']}")


def parent_main(args):
    print(f"Using seed={args.seed}")
    print(f"Parallel ground sweep: num_parts={args.num_parts}, parallel_parts={args.parallel_parts}")
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    plan_path, plan = build_parent_plan(args)
    part_files = run_subprocess_parts(args, plan_path, plan)
    merge_and_summarize(args, part_files)
    print_plot_command("density-ground", args.results_dir)


def add_common_args(parser):
    parser.add_argument("--snapshot-path", default="data/snapshots/sagin_default_1x.npy")
    parser.add_argument("--results-dir", default="results/test/density_ground")
    parser.add_argument("--test-start", type=int, default=4500)
    parser.add_argument("--test-end", type=int, default=0, help="Exclusive end index. 0 means end of file.")

    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-test", type=int, default=DEFAULT_NUM_TEST)
    parser.add_argument("--lambda-rate", type=float, default=100.0)
    parser.add_argument("--max-step", type=int, default=2000)
    parser.add_argument("--add-interval-ms", type=float, default=30.0)
    parser.add_argument("--add-rounds", type=int, default=5)
    parser.add_argument("--initial-mode", choices=["fixed_mean", "poisson"], default="fixed_mean")
    parser.add_argument("--no-g2g-fading", action="store_true",
                        help="Disable fading and use deterministic ground-to-ground links.")
    parser.add_argument("--g2g-fading", action="store_true",
                        help="Enable random ground-to-ground NLOS fading. This is the default.")

    parser.add_argument("--num-flows", type=int, default=6)
    parser.add_argument("--source-pool-size", type=int, default=30)
    parser.add_argument("--dest-start", type=int, default=78)
    parser.add_argument("--dest-end", type=int, default=108)
    parser.add_argument("--num-satellites", type=int, default=3)
    parser.add_argument("--action-dim", type=int, default=10)
    parser.add_argument("--ground-counts", type=int, nargs="+", default=[2, 4, 8])

    parser.add_argument("--reachability-filter", choices=["all", "default4", "none"], default="all",
                        help="all: require all ground counts reachable; default4: require only ground=4 reachable; none: do not filter.")
    parser.add_argument("--max-plan-attempts-factor", type=int, default=300)
    parser.add_argument("--plan-progress-every", type=int, default=25)
    parser.add_argument("--plan-attempt-progress-every", type=int, default=200)
    parser.add_argument("--plan-progress-seconds", type=float, default=60.0)

    parser.add_argument("--algorithms", nargs="+", choices=ALG_ORDER, default=DEFAULT_ALGORITHMS)
    add_main_checkpoint_args(parser)

    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--worker-threads", type=int, default=DEFAULT_WORKER_THREADS)
    parser.add_argument("--batch-forward", dest="batch_forward", action="store_true", default=True)
    parser.add_argument("--no-batch-forward", dest="batch_forward", action="store_false")
    parser.add_argument("--progress-every", type=int, default=10)


def main():
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--num-parts", type=int, default=10)
    parser.add_argument("--parallel-parts", type=int, default=DEFAULT_PARALLELISM)
    parser.add_argument("--parent-heartbeat-seconds", type=float, default=60.0)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--plan-path", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--part-id", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--chunk-start", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--chunk-end", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--part-output", default=None, help=argparse.SUPPRESS)

    args = parser.parse_args()
    args.algorithms = [canonical_algorithm(a) for a in args.algorithms]
    args.g2g_fading = resolve_g2g_fading(args.g2g_fading, args.no_g2g_fading)
    apply_selected_main_checkpoints(args, args.algorithms)
    if args.worker:
        worker_main(args)
    else:
        parent_main(args)


if __name__ == "__main__":
    main()
