"""Evaluate routing under bursty two-state MMPP traffic."""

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
from amg_routing.names import canonical_algorithm
from amg_routing.parallel_defaults import DEFAULT_PARALLELISM, DEFAULT_WORKER_THREADS
from amg_routing.results import args_metadata, write_csv, write_json, write_standard_outputs
from amg_routing.seed import set_global_seed
from amg_routing.snapshots import build_node_types
from amg_routing.torch_utils import configure_torch_threads
from amg_routing.evaluation.checkpoints import (
    add_main_checkpoint_args,
    apply_selected_main_checkpoints,
    main_checkpoint_cli_args,
)
from amg_routing.evaluation.failures import failed_route_result
from amg_routing.evaluation.parallel import read_part_csv_rows, run_subprocess_part_jobs
from amg_routing.episode_plan import episode_plan_arrays, load_plan_bundle, plan_chunk_records, plan_chunks
from amg_routing.evaluation.rollout import (
    InMemoryLogger,
    get_shortest_paths_or_none,
    load_agents,
    make_env,
    make_env_with_reference_channel,
    run_one_algorithm,
)
from amg_routing.evaluation.summaries import print_status_counts, require_ok_status, summarize_ok_groups

ALG_ORDER = list(PUBLIC_MAIN_ALGORITHMS)
DEFAULT_ALGORITHMS = ALG_ORDER


def make_mmpp_traffic(args, rng):
    """Build one episode's packet-arrival plan using a two-state MMPP.

    States are encoded as 0=Normal and 1=Burst. Each flow has an independent
    Markov chain. One state is used for the initial packet generation interval,
    and args.add_rounds additional states are used for later traffic updates.
    """
    lambda_n = float(args.mmpp_lambda_normal)
    lambda_b = float(args.mmpp_lambda_burst)
    p_nb = float(args.mmpp_p_normal_to_burst)
    p_bn = float(args.mmpp_p_burst_to_normal)
    interval_s = float(args.add_interval_ms) / 1000.0
    num_intervals = int(args.add_rounds) + 1

    if p_nb + p_bn > 0:
        pi_b = p_nb / (p_nb + p_bn)
    else:
        pi_b = float(args.mmpp_pi_burst)
    pi_b = min(max(pi_b, 0.0), 1.0)

    states = np.zeros((num_intervals, int(args.num_flows)), dtype=np.int32)
    states[0, :] = (rng.rand(int(args.num_flows)) < pi_b).astype(np.int32)
    for t in range(1, num_intervals):
        prev = states[t - 1, :]
        r = rng.rand(int(args.num_flows))
        current_state = prev.copy()
        normal_mask = prev == 0
        burst_mask = prev == 1
        current_state[normal_mask & (r < p_nb)] = 1
        current_state[burst_mask & (r < p_bn)] = 0
        states[t, :] = current_state

    rates = np.where(states == 1, lambda_b, lambda_n)
    means = rates * interval_s
    counts = rng.poisson(lam=means).astype(np.int32)

    initial_packet_counts = counts[0, :].astype(np.int32)
    if args.ensure_initial_packet and initial_packet_counts.sum() == 0:
        initial_packet_counts[rng.randint(int(args.num_flows))] = 1
    scheduled_packet_batches = counts[1:, :].astype(np.int32)
    return initial_packet_counts, scheduled_packet_batches, states


def expected_mmpp_average_rate(args):
    p_nb = float(args.mmpp_p_normal_to_burst)
    p_bn = float(args.mmpp_p_burst_to_normal)
    if p_nb + p_bn > 0:
        pi_b = p_nb / (p_nb + p_bn)
    else:
        pi_b = float(args.mmpp_pi_burst)
    pi_n = 1.0 - pi_b
    return pi_n * float(args.mmpp_lambda_normal) + pi_b * float(args.mmpp_lambda_burst)


def summarize_rows(raw_rows):
    return summarize_ok_groups(
        raw_rows,
        group_key=lambda row: row["algorithm"],
        row_fields=lambda key: {"traffic_model": "MMPP", "algorithm": key},
        key_order=ALG_ORDER,
    )


def build_test_plan(args, snapshots, test_snapshots, action_dim):
    plan_rng = np.random.RandomState(args.seed)
    traffic_rng = np.random.RandomState(args.seed + 424242)
    plan = []
    attempts = 0
    start_time = time.time()
    last_print_time = start_time

    while len(plan) < args.num_test:
        attempts += 1
        if attempts > args.num_test * args.max_plan_attempts_factor:
            raise RuntimeError(f"Could not build {args.num_test} valid test episodes after {attempts} attempts.")

        split_idx = int(plan_rng.randint(len(test_snapshots)))
        global_idx = int(args.test_start + split_idx)
        snapshot = test_snapshots[split_idx]
        node_types = build_node_types(snapshot, args.num_satellites)

        source_nodes = plan_rng.choice(args.source_pool_size, args.num_flows, replace=False).astype(np.int32)
        destination_nodes = plan_rng.choice(np.arange(args.dest_start, args.dest_end), args.num_flows, replace=False).astype(np.int32)
        initial_packet_counts, scheduled_packet_batches, mmpp_states = make_mmpp_traffic(args, traffic_rng)

        set_global_seed(int(args.seed) + int(global_idx))
        reference_env = make_env(
            snapshot,
            action_dim,
            node_types,
            destination_nodes,
            g2g_fading=args.g2g_fading,
        )
        paths = get_shortest_paths_or_none(reference_env, source_nodes)
        if paths is None:
            continue

        episode_seed = int(args.seed + 100000 * (len(plan) + 1) + global_idx)
        plan.append({
            "episode": int(len(plan) + 1),
            "split_snapshot_idx": split_idx,
            "global_snapshot_idx": global_idx,
            "source_nodes": [int(x) for x in source_nodes],
            "destination_nodes": [int(x) for x in destination_nodes],
            "initial_packet_counts": [int(x) for x in initial_packet_counts],
            "add_packets": scheduled_packet_batches.astype(int).tolist(),
            "mmpp_states": mmpp_states.astype(int).tolist(),
            "episode_seed": episode_seed,
        })

        now = time.time()
        if (args.plan_progress_every > 0 and len(plan) % args.plan_progress_every == 0) or now - last_print_time >= args.plan_progress_seconds:
            elapsed = now - start_time
            eta = elapsed / max(len(plan), 1) * max(args.num_test - len(plan), 0)
            print(f"[PLAN] accepted={len(plan)}/{args.num_test}, attempts={attempts}, elapsed={elapsed/60:.1f} min, eta={eta/60:.1f} min", flush=True)
            last_print_time = now

    return plan, attempts


def worker_main(args):
    apply_runtime_env(force_cpu=args.force_cpu, num_threads=args.worker_threads)
    configure_torch_threads(int(args.worker_threads))

    bundle = load_plan_bundle(args.plan_path)
    plan = plan_chunk_records(bundle, args.chunk_start, args.chunk_end)

    snapshots = np.load(args.snapshot_path, allow_pickle=True)
    test_end = args.test_end if args.test_end and args.test_end > 0 else len(snapshots)
    test_snapshots = snapshots[args.test_start:test_end]

    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    set_global_seed(args.seed)
    action_dim = args.action_dim

    print(f"[PART {args.part_id}] Starting episodes {args.chunk_start + 1}-{args.chunk_end} ({len(plan)} episodes), device={device}", flush=True)
    agents = load_agents(args, device, action_dim)

    loggers = {alg: InMemoryLogger(f"{alg}_mmpp", args.max_step) for alg in args.algorithms}

    raw_rows = []
    start = time.time()

    for local_i, rec in enumerate(plan, 1):
        base_snapshot = test_snapshots[int(rec["split_snapshot_idx"])]
        global_idx = int(rec["global_snapshot_idx"])
        node_types = build_node_types(base_snapshot, args.num_satellites)
        source_nodes, destination_nodes, initial_packet_counts, scheduled_packet_batches = episode_plan_arrays(rec)

        set_global_seed(int(args.seed) + int(global_idx))
        reference_env = make_env(
            base_snapshot,
            action_dim,
            node_types,
            destination_nodes,
            g2g_fading=args.g2g_fading,
        )
        paths = get_shortest_paths_or_none(reference_env, source_nodes)
        if paths is None:
            raise RuntimeError(f"Unexpected no-path in worker for episode={rec['episode']}")

        for alg in args.algorithms:
            env = make_env_with_reference_channel(
                base_snapshot,
                action_dim,
                node_types,
                destination_nodes,
                reference_env,
                g2g_fading=args.g2g_fading,
            )
            try:
                set_global_seed(int(rec["episode_seed"]) + ALG_ORDER.index(alg))
                delivered_count, latest = run_one_algorithm(
                    alg, env, loggers[alg], agents, source_nodes, initial_packet_counts, scheduled_packet_batches, paths, args, action_dim, jitter=None
                )
                status = "ok"
            except Exception as exc:
                delivered_count, latest, status = failed_route_result(exc)

            raw_rows.append({
                "episode": int(rec["episode"]),
                "global_snapshot_idx": global_idx,
                "traffic_model": "MMPP",
                "avg_lambda": expected_mmpp_average_rate(args),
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
        "episode", "global_snapshot_idx", "traffic_model", "avg_lambda", "algorithm",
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

    print("MMPP sweep settings:")
    print(f"  traffic_model=MMPP")
    print(f"  lambda_N={args.mmpp_lambda_normal}, lambda_B={args.mmpp_lambda_burst}")
    print(f"  P(N->B)={args.mmpp_p_normal_to_burst}, P(B->N)={args.mmpp_p_burst_to_normal}")
    print(f"  average_lambda={expected_mmpp_average_rate(args)}")
    print(f"  source_pool=0..{args.source_pool_size-1}")
    print(f"  destination_pool={args.dest_start}..{args.dest_end-1}")
    print(f"  test_snapshots={args.test_start}:{test_end}")

    print("[INFO] Building fixed MMPP test plan...")
    plan, attempts = build_test_plan(args, snapshots, test_snapshots, action_dim)
    print(f"[OK] Built {len(plan)} test episodes after {attempts} attempts.")

    bundle = {
        "metadata": {
            "snapshot_path": args.snapshot_path,
            "total_snapshots": int(len(snapshots)),
            "test_start": int(args.test_start),
            "test_end": int(test_end),
            "num_test": int(args.num_test),
            "seed": int(args.seed),
            "traffic_model": "MMPP",
            "avg_lambda": float(expected_mmpp_average_rate(args)),
            "lambda_normal": float(args.mmpp_lambda_normal),
            "lambda_burst": float(args.mmpp_lambda_burst),
            "p_normal_to_burst": float(args.mmpp_p_normal_to_burst),
            "p_burst_to_normal": float(args.mmpp_p_burst_to_normal),
            "source_pool": [0, int(args.source_pool_size) - 1],
            "destination_pool": [int(args.dest_start), int(args.dest_end) - 1],
        },
        "plan": plan,
    }

    plan_path = results_dir / "mmpp_test_plan.json"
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
            "--mmpp-lambda-normal", str(args.mmpp_lambda_normal),
            "--mmpp-lambda-burst", str(args.mmpp_lambda_burst),
            "--mmpp-p-normal-to-burst", str(args.mmpp_p_normal_to_burst),
            "--mmpp-p-burst-to-normal", str(args.mmpp_p_burst_to_normal),
            "--mmpp-pi-burst", str(args.mmpp_pi_burst),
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
            "--worker-threads", str(args.worker_threads),
            "--progress-every", str(args.progress_every),
            "--max-plan-attempts-factor", str(args.max_plan_attempts_factor),
            "--plan-progress-every", str(args.plan_progress_every),
            "--plan-progress-seconds", str(args.plan_progress_seconds),
        ]
        cmd.extend(main_checkpoint_cli_args(args))
        cmd.extend(["--algorithms"] + list(args.algorithms))
        if args.selected_checkpoints:
            cmd.extend(["--selected-checkpoints", args.selected_checkpoints])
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
        output_for_part=lambda part_id, start, end: parts_dir / f"mmpp_raw_results_part_{part_id:02d}.csv",
        build_command=build_cmd,
        build_env=lambda: build_child_env(force_cpu=args.force_cpu, num_threads=args.worker_threads),
        heartbeat_seconds=args.parent_heartbeat_seconds,
    )


def merge_and_summarize(args, part_files):
    results_dir = Path(args.results_dir)
    all_rows = read_part_csv_rows(part_files)

    all_rows.sort(key=lambda r: (
        int(r["episode"]),
        ALG_ORDER.index(r["algorithm"]) if r["algorithm"] in ALG_ORDER else 999
    ))

    raw_csv = results_dir / "mmpp_raw_results.csv"
    write_csv(raw_csv, all_rows, fieldnames=[
        "episode", "global_snapshot_idx", "traffic_model", "avg_lambda", "algorithm",
        "delay", "throughput", "loss_rate", "delivered_count", "status"
    ])
    print(f"[OK] Saved merged raw results: {raw_csv}")

    require_ok_status(all_rows, raw_csv)

    summary = summarize_rows(all_rows)
    summary_csv = results_dir / "mmpp_summary.csv"
    write_csv(summary_csv, summary)
    print(f"[OK] Saved summary: {summary_csv}")

    write_json(results_dir / "mmpp_summary.json", {"summary": summary})
    print(f"[OK] Saved summary JSON: {results_dir / 'mmpp_summary.json'}")
    plan_payload = load_plan_bundle(results_dir / "mmpp_test_plan.json")
    write_standard_outputs(
        results_dir,
        raw_rows=all_rows,
        summary_rows=summary,
        plan=plan_payload,
        metadata=args_metadata(args, experiment="mmpp", scenario="mmpp"),
    )
    print("[OK] Saved standard outputs: raw_results.csv, summary.csv, plan.json, metadata.json")

    print("\nSelected summary:")
    for r in summary:
        print(f"alg={r['algorithm']}: delay={float(r['delay_mean']):.4f}, throughput={float(r['throughput_mean']):.4f}, loss={float(r['loss_rate_mean']):.4f}, n={r['n']}")


def parent_main(args):
    print(f"Using seed={args.seed}")
    print(f"Parallel MMPP test: num_parts={args.num_parts}, parallel_parts={args.parallel_parts}")
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    plan_path, plan = build_parent_plan(args)
    part_files = run_subprocess_parts(args, plan_path, plan)
    merge_and_summarize(args, part_files)
    print_plot_command("mmpp", args.results_dir)


def add_common_args(parser):
    parser.add_argument("--snapshot-path", default="data/snapshots/sagin_default_1x.npy")
    parser.add_argument("--results-dir", default="results/test/mmpp")
    parser.add_argument("--test-start", type=int, default=4500)
    parser.add_argument("--test-end", type=int, default=0, help="Exclusive end index. 0 means end of file.")

    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-test", type=int, default=DEFAULT_NUM_TEST)
    parser.add_argument("--lambda-rate", type=float, default=100.0, help="Accepted for CLI consistency; MMPP average is determined by the MMPP parameters.")
    parser.add_argument("--mmpp-lambda-normal", type=float, default=60.0)
    parser.add_argument("--mmpp-lambda-burst", type=float, default=260.0)
    parser.add_argument("--mmpp-p-normal-to-burst", type=float, default=0.125)
    parser.add_argument("--mmpp-p-burst-to-normal", type=float, default=0.5)
    parser.add_argument("--mmpp-pi-burst", type=float, default=0.2, help="Used only if both transition probabilities are zero.")
    parser.add_argument("--ensure-initial-packet", action="store_true", default=True)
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
    parser.add_argument("--max-plan-attempts-factor", type=int, default=300)
    parser.add_argument("--plan-progress-every", type=int, default=25)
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
    args.g2g_fading = resolve_g2g_fading(args.g2g_fading, args.no_g2g_fading)
    args.algorithms = [canonical_algorithm(a) for a in args.algorithms]
    apply_selected_main_checkpoints(args, args.algorithms)
    if args.worker:
        worker_main(args)
    else:
        parent_main(args)


if __name__ == "__main__":
    main()
