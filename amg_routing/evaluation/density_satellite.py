"""Evaluate routing sensitivity to satellite availability."""

from __future__ import annotations

import argparse
import itertools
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
from amg_routing.traffic import make_poisson_arrival_counts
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


def satellite_nodes_for_snapshot(snapshot, num_satellites):
    n_nodes = len(snapshot)
    start = n_nodes - int(num_satellites)
    return list(range(start, n_nodes))


def build_satellite_combinations(all_satellites, counts, mode, rng):
    combos = []
    all_satellites = list(map(int, all_satellites))
    for count in counts:
        count = int(count)
        if count < 1 or count > len(all_satellites):
            raise ValueError(f"Invalid satellite count {count}; available satellites={all_satellites}")

        if mode == "all":
            selected = list(itertools.combinations(all_satellites, count))
        elif mode == "first":
            selected = [tuple(all_satellites[:count])]
        elif mode == "random":
            selected = [tuple(sorted(rng.choice(all_satellites, size=count, replace=False).astype(int).tolist()))]
        else:
            raise ValueError(mode)

        for combo in selected:
            combos.append({
                "sat_count": count,
                "active_sats": tuple(map(int, combo)),
                "active_sats_label": "-".join(map(str, combo)),
            })
    combos.sort(key=lambda x: (x["sat_count"], x["active_sats"]))
    return combos


def mask_inactive_satellites(env, active_sats, all_sats):
    active_sats = set(map(int, active_sats))
    all_sats = set(map(int, all_sats))
    inactive = sorted(all_sats - active_sats)
    return mask_inactive_nodes(env, inactive_nodes=inactive)


def satellite_combo_seed(episode_seed, active_sats):
    """Seed stochastic MAC events by episode and active-satellite combination."""
    seed = int(episode_seed) + 7000003
    for idx, sat in enumerate(active_sats):
        seed += (idx + 1) * 1009 * (int(sat) + 1)
    return int(seed)


def make_masked_reference(snapshot, action_dim, node_types, destination_nodes, reference_env, active_sats, all_sats):
    env = make_env_with_reference_channel(
        snapshot,
        action_dim,
        node_types,
        destination_nodes,
        reference_env,
        g2g_fading=getattr(reference_env, "g2g_fading", False),
    )
    mask_inactive_satellites(env, active_sats=active_sats, all_sats=all_sats)
    return env


def check_reachability_for_combos(snapshot, action_dim, node_types, destination_nodes, source_nodes, reference_env, combos, all_sats, filter_mode):
    if filter_mode == "none":
        return True

    combos_to_check = combos
    if filter_mode == "full":
        max_count = max(c["sat_count"] for c in combos)
        combos_to_check = [c for c in combos if c["sat_count"] == max_count]

    for c in combos_to_check:
        masked_ref = make_masked_reference(
            snapshot, action_dim, node_types, destination_nodes, reference_env,
            active_sats=c["active_sats"], all_sats=all_sats
        )
        paths = get_shortest_paths_or_none(masked_ref, source_nodes)
        if paths is None:
            return False
    return True


def build_test_plan(args, snapshots, test_snapshots, combos, all_sats, action_dim):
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
                f"Try reducing the strictness of reachability filtering, e.g. --reachability-filter full/none, "
                f"or increase --max-plan-attempts-factor."
            )

        split_idx = int(plan_rng.randint(len(test_snapshots)))
        global_idx = int(args.test_start + split_idx)
        snapshot = test_snapshots[split_idx]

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

        episode_seed = int(args.seed + 100000 * (len(plan) + 1) + global_idx)

        set_global_seed(episode_seed)
        reference_env = make_env(
            snapshot,
            action_dim,
            node_types,
            destination_nodes,
            g2g_fading=args.g2g_fading,
        )

        accepted = check_reachability_for_combos(
            snapshot, action_dim, node_types, destination_nodes, source_nodes, reference_env,
            combos=combos, all_sats=all_sats, filter_mode=args.reachability_filter
        )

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
            accept_rate = len(plan) / max(attempts, 1)
            if len(plan) > 0 and accept_rate > 0:
                eta = elapsed / len(plan) * max(args.num_test - len(plan), 0)
                eta_msg = f", eta={eta / 60:.1f} min"
            else:
                eta_msg = ", eta=unknown"

            print(
                f"[PLAN] accepted={len(plan)}/{args.num_test}, attempts={attempts}, "
                f"accept_rate={100.0 * accept_rate:.1f}%, elapsed={elapsed / 60:.1f} min{eta_msg}",
                flush=True,
            )
            last_print_time = now

    return plan, attempts

def summarize_rows(raw_rows):
    summary_rows = summarize_ok_groups(
        raw_rows,
        group_key=lambda row: (int(row["sat_count"]), row["algorithm"]),
        row_fields=lambda key: {"sat_count": key[0], "algorithm": key[1]},
    )
    combo_rows = summarize_ok_groups(
        raw_rows,
        group_key=lambda row: (int(row["sat_count"]), row["active_sats"], row["algorithm"]),
        row_fields=lambda key: {"sat_count": key[0], "active_sats": key[1], "algorithm": key[2]},
    )
    return summary_rows, combo_rows


def serialize_combos(combos):
    return [
        {
            "sat_count": int(c["sat_count"]),
            "active_sats": list(map(int, c["active_sats"])),
            "active_sats_label": c["active_sats_label"],
        }
        for c in combos
    ]


def deserialize_combos(payload):
    return [
        {
            "sat_count": int(c["sat_count"]),
            "active_sats": tuple(map(int, c["active_sats"])),
            "active_sats_label": c.get("active_sats_label", "-".join(map(str, c["active_sats"]))),
        }
        for c in payload
    ]


def add_common_args(parser):
    parser.add_argument("--snapshot-path", default="data/snapshots/sagin_default_1x.npy")
    parser.add_argument("--results-dir", default="results/test/density_satellite")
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
    parser.add_argument("--satellite-counts", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--combination-mode", choices=["all", "first", "random"], default="all")
    parser.add_argument("--reachability-filter", choices=["all", "full", "none"], default="all")
    parser.add_argument("--max-plan-attempts-factor", type=int, default=300)
    parser.add_argument("--plan-progress-every", type=int, default=25,
                        help="Print plan-building progress whenever this many valid episodes are accepted. Use 0 to disable.")
    parser.add_argument("--plan-attempt-progress-every", type=int, default=200,
                        help="Print plan-building progress every N candidate attempts. Use 0 to disable.")
    parser.add_argument("--plan-progress-seconds", type=float, default=60.0,
                        help="Print plan-building heartbeat at least every N seconds.")

    parser.add_argument("--algorithms", nargs="+", choices=ALG_ORDER, default=DEFAULT_ALGORITHMS)
    add_main_checkpoint_args(parser)

    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--worker-threads", type=int, default=DEFAULT_WORKER_THREADS)
    parser.add_argument("--batch-forward", dest="batch_forward", action="store_true", default=True)
    parser.add_argument("--no-batch-forward", dest="batch_forward", action="store_false")
    parser.add_argument("--progress-every", type=int, default=10)


def worker_main(args):
    apply_runtime_env(force_cpu=args.force_cpu, num_threads=args.worker_threads)

    configure_torch_threads(int(args.worker_threads))

    bundle = load_plan_bundle(args.plan_path)
    plan = plan_chunk_records(bundle, args.chunk_start, args.chunk_end)
    meta = plan_metadata(bundle)
    combos = deserialize_combos(meta["combinations"])
    all_sats = list(map(int, meta["all_satellite_nodes"]))

    snapshots = np.load(args.snapshot_path, allow_pickle=True)
    test_end = args.test_end if args.test_end and args.test_end > 0 else len(snapshots)
    test_snapshots = snapshots[args.test_start:test_end]

    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    action_dim = 10
    set_global_seed(args.seed)

    print(
        f"[PART {args.part_id}] Starting episodes {args.chunk_start + 1}-{args.chunk_end} "
        f"({len(plan)} episodes), device={device}",
        flush=True,
    )

    agents = load_agents(args, device, action_dim)

    loggers = {}
    for c in combos:
        for alg in args.algorithms:
            key = (c["active_sats_label"], alg)
            loggers[key] = InMemoryLogger(f"{alg}_{c['active_sats_label']}", args.max_step)

    raw_rows = []
    start = time.time()

    for local_i, rec in enumerate(plan, 1):
        set_global_seed(int(rec["episode_seed"]))

        snapshot = test_snapshots[int(rec["split_snapshot_idx"])]
        node_types = build_node_types(snapshot, num_satellites=args.num_satellites)
        source_nodes, destination_nodes, initial_packet_counts, scheduled_packet_batches = episode_plan_arrays(rec)

        reference_env = make_env(
            snapshot,
            action_dim,
            node_types,
            destination_nodes,
            g2g_fading=args.g2g_fading,
        )

        for c in combos:
            active_label = c["active_sats_label"]
            combo_seed = satellite_combo_seed(rec["episode_seed"], c["active_sats"])
            masked_ref = make_masked_reference(
                snapshot, action_dim, node_types, destination_nodes, reference_env,
                active_sats=c["active_sats"], all_sats=all_sats
            )
            paths = get_shortest_paths_or_none(masked_ref, source_nodes)

            if paths is None and args.reachability_filter == "none":
                for alg in args.algorithms:
                    raw_rows.append({
                        "episode": int(rec["episode"]),
                        "global_snapshot_idx": int(rec["global_snapshot_idx"]),
                        "sat_count": int(c["sat_count"]),
                        "active_sats": active_label,
                        "algorithm": alg,
                        "delay": np.nan,
                        "throughput": 0.0,
                        "loss_rate": 1.0,
                        "delivered_count": 0,
                        "status": "no_shortest_path",
                    })
                continue

            if paths is None:
                raise RuntimeError(
                    f"Unexpected no-path for combo={c['active_sats']}, episode={rec['episode']}."
                )

            for alg in args.algorithms:
                env = make_env_with_reference_channel(
                    snapshot,
                    action_dim,
                    node_types,
                    destination_nodes,
                    masked_ref,
                    g2g_fading=getattr(masked_ref, "g2g_fading", False),
                )
                logger_key = (active_label, alg)

                try:
                    set_global_seed(combo_seed + ALG_ORDER.index(alg))
                    delivered_count, latest = run_one_algorithm(
                        alg, env, loggers[logger_key], agents, source_nodes,
                        initial_packet_counts, scheduled_packet_batches, paths, args, action_dim
                    )
                    status = "ok"
                except Exception as exc:
                    delivered_count, latest, status = failed_route_result(exc)

                raw_rows.append({
                    "episode": int(rec["episode"]),
                    "global_snapshot_idx": int(rec["global_snapshot_idx"]),
                    "sat_count": int(c["sat_count"]),
                    "active_sats": active_label,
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
            print(
                f"[PART {args.part_id}] {local_i}/{len(plan)} episodes "
                f"({100.0 * local_i / max(len(plan), 1):.1f}%), "
                f"elapsed={elapsed / 60:.1f} min, eta={eta / 60:.1f} min",
                flush=True,
            )

    out_path = Path(args.part_output)
    write_csv(out_path, raw_rows, fieldnames=[
        "episode", "global_snapshot_idx", "sat_count", "active_sats",
        "algorithm", "delay", "throughput", "loss_rate", "delivered_count", "status"
    ])

    print(f"[PART {args.part_id}] Finished. Output={out_path}", flush=True)
    print_status_counts(raw_rows, prefix=f"[PART {args.part_id}] status ", header=None, flush=True)


def build_parent_plan(args):
    apply_runtime_env(force_cpu=args.force_cpu)

    set_global_seed(args.seed)
    action_dim = 10
    results_dir = Path(args.results_dir)
    parts_dir = results_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    snapshots = np.load(args.snapshot_path, allow_pickle=True)
    test_end = args.test_end if args.test_end and args.test_end > 0 else len(snapshots)
    if args.test_start < 0 or args.test_start >= test_end:
        raise ValueError(f"Invalid test split: start={args.test_start}, end={test_end}, total={len(snapshots)}")
    test_snapshots = snapshots[args.test_start:test_end]

    all_sats = satellite_nodes_for_snapshot(test_snapshots[0], args.num_satellites)
    combo_rng = np.random.RandomState(args.seed + 424242)
    combos = build_satellite_combinations(
        all_sats, counts=args.satellite_counts, mode=args.combination_mode, rng=combo_rng
    )

    print("Active satellite combinations:")
    for c in combos:
        print(f"  {c['sat_count']} sat: {c['active_sats']}")

    print("[INFO] Building fixed test plan...")
    plan, attempts = build_test_plan(args, snapshots, test_snapshots, combos, all_sats, action_dim)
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
            "num_satellites_in_snapshot": int(args.num_satellites),
            "all_satellite_nodes": all_sats,
            "satellite_counts": [int(x) for x in args.satellite_counts],
            "combination_mode": args.combination_mode,
            "reachability_filter": args.reachability_filter,
            "g2g_fading": bool(args.g2g_fading),
            "combinations": serialize_combos(combos),
        },
        "plan": plan,
    }

    plan_path = results_dir / "satellite_test_plan.json"
    write_json(plan_path, bundle)
    print(f"[OK] Saved test plan: {plan_path}")

    return plan_path, plan, combos


def run_subprocess_parts(args, plan_path, plan):
    results_dir = Path(args.results_dir)
    parts_dir = results_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    chunks = plan_chunks(len(plan), args.num_parts)
    if len(chunks) != args.num_parts:
        print(f"[WARN] Requested {args.num_parts} parts, created {len(chunks)} non-empty parts.")

    def build_cmd(part_id, start, end, part_output):
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--plan-path", str(plan_path),
            "--part-id", str(part_id),
            "--chunk-start", str(start),
            "--chunk-end", str(end),
            "--part-output", str(part_output),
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
            "--combination-mode", args.combination_mode,
            "--reachability-filter", args.reachability_filter,
            "--max-plan-attempts-factor", str(args.max_plan_attempts_factor),
            "--plan-progress-every", str(args.plan_progress_every),
            "--plan-attempt-progress-every", str(args.plan_attempt_progress_every),
            "--plan-progress-seconds", str(args.plan_progress_seconds),
            "--worker-threads", str(args.worker_threads),
            "--progress-every", str(args.progress_every),
        ]
        cmd.extend(main_checkpoint_cli_args(args))
        cmd.extend(["--satellite-counts"] + [str(x) for x in args.satellite_counts])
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
        output_for_part=lambda part_id, start, end: parts_dir / f"satellite_sweep_raw_results_part_{part_id:02d}.csv",
        build_command=build_cmd,
        build_env=lambda: build_child_env(
            force_cpu=args.force_cpu,
            num_threads=args.worker_threads,
            encoding=None,
        ),
        heartbeat_seconds=args.parent_heartbeat_seconds,
        include_part_time=True,
    )


def merge_and_summarize(args, part_files):
    results_dir = Path(args.results_dir)
    all_rows = read_part_csv_rows(part_files)

    all_rows.sort(
        key=lambda r: (
            int(r["episode"]),
            int(r["sat_count"]),
            r["active_sats"],
            ALG_ORDER.index(r["algorithm"]) if r["algorithm"] in ALG_ORDER else 999,
        )
    )

    raw_csv = results_dir / "satellite_sweep_raw_results.csv"
    write_csv(raw_csv, all_rows, fieldnames=[
        "episode", "global_snapshot_idx", "sat_count", "active_sats",
        "algorithm", "delay", "throughput", "loss_rate", "delivered_count", "status"
    ])
    print(f"[OK] Saved merged raw results: {raw_csv}")

    require_ok_status(all_rows, raw_csv)

    summary_rows, combo_rows = summarize_rows(all_rows)

    summary_csv = results_dir / "satellite_sweep_summary.csv"
    write_csv(summary_csv, summary_rows)
    print(f"[OK] Saved summary: {summary_csv}")

    combo_csv = results_dir / "satellite_sweep_by_combination.csv"
    write_csv(combo_csv, combo_rows)
    print(f"[OK] Saved combination summary: {combo_csv}")

    write_json(results_dir / "satellite_sweep_summary.json", {"summary": summary_rows, "by_combination": combo_rows})
    print(f"[OK] Saved summary JSON: {results_dir / 'satellite_sweep_summary.json'}")
    plan_payload = load_plan_bundle(results_dir / "satellite_test_plan.json")
    write_standard_outputs(
        results_dir,
        raw_rows=all_rows,
        summary_rows=summary_rows,
        plan=plan_payload,
        metadata=args_metadata(
            args,
            experiment="density_satellite",
            scenario="satellite_density",
            extra={"combination_summary_file": "satellite_sweep_by_combination.csv"},
        ),
    )
    print("[OK] Saved standard outputs: raw_results.csv, summary.csv, plan.json, metadata.json")

    print("\nSelected summary:")
    for r in summary_rows:
        print(
            f"sat={r['sat_count']}, alg={r['algorithm']}: "
            f"delay={float(r['delay_mean']):.4f}, throughput={float(r['throughput_mean']):.4f}, "
            f"loss={float(r['loss_rate_mean']):.4f}, n={r['n']}"
        )


def parent_main(args):
    print(f"Using seed={args.seed}")
    print(f"Parallel satellite sweep: num_parts={args.num_parts}, parallel_parts={args.parallel_parts}")
    print(f"Satellite counts={args.satellite_counts}, combination_mode={args.combination_mode}")
    print(f"Reachability filter={args.reachability_filter}")
    print(f"g2g_fading={args.g2g_fading}")

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    plan_path, plan, combos = build_parent_plan(args)
    part_files = run_subprocess_parts(args, plan_path, plan)
    merge_and_summarize(args, part_files)

    print_plot_command("density-satellite", args.results_dir)


def main():
    parser = argparse.ArgumentParser()
    add_common_args(parser)

    parser.add_argument("--num-parts", type=int, default=10)
    parser.add_argument("--parallel-parts", type=int, default=DEFAULT_PARALLELISM,
                        help="How many parts to run at the same time.")
    parser.add_argument("--parent-heartbeat-seconds", type=float, default=60.0,
                        help="Print parent heartbeat every N seconds while workers are running.")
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
