"""Evaluate stale hello-packet observations under the default physical scenario."""

from __future__ import annotations

import argparse
import bisect
import sys
import time
from pathlib import Path

from amg_routing.runtime import apply_runtime_env, build_child_env, resolve_g2g_fading, set_runtime_env_defaults

set_runtime_env_defaults(1)

import numpy as np
import torch

from amg_routing.algorithms.registry import PUBLIC_MAIN_ALGORITHMS
from amg_routing.cli_utils import print_plot_command
from amg_routing.env import NODE_PACKET_DESTINATIONS_COL
from amg_routing.experiment_defaults import DEFAULT_NUM_TEST
from amg_routing.names import canonical_algorithm
from amg_routing.parallel_defaults import DEFAULT_PARALLELISM, DEFAULT_WORKER_THREADS
from amg_routing.results import args_metadata, write_csv, write_json, write_standard_outputs
from amg_routing.seed import set_global_seed
from amg_routing.snapshots import build_node_types
from amg_routing.torch_utils import configure_torch_threads
from amg_routing.traffic import make_poisson_arrival_counts_rounded_initial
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


class HelloJitterObservation:
    """Install stale-observation adapters for neighbor dynamic states.

    This evaluation model does not change the physical environment or the actual
    queue/collision dynamics. It changes only the state observed by learned
    routing policies.
    """

    HELLO_COLS = [0, 1, 2, 3, 4, 5, 10]  # coordinate, queue length, silence, collision count, node state
    STALE_OBSERVATION_METHODS = (
        "build_dqn_wo_mac_random_id_macro_observations",
        "build_amg_random_id_macro_observations",
        "build_gat_wo_mac_random_id_macro_observations",
    )

    def __init__(self, env, max_jitter_ms=0.0, mode="uniform", rng=None):
        self.env = env
        self.max_jitter_ms = float(max_jitter_ms)
        self.mode = mode
        self.rng = rng if rng is not None else np.random.RandomState(0)
        self.times = []
        self.states = []
        self._orig_methods = {}

        for method_name in self.STALE_OBSERVATION_METHODS:
            if hasattr(env, method_name):
                self._install_stale_wrapper(method_name)

    def _install_stale_wrapper(self, method_name):
        original_func = getattr(self.env, method_name)
        self._orig_methods[method_name] = original_func

        def wrapped(current_nodes, *args, _original_func=original_func):
            return self._call_with_stale_neighbor_state(_original_func, current_nodes, *args)

        setattr(self.env, method_name, wrapped)

    def _sim_time(self):
        if not hasattr(self.env, "elapsed_time_history") or len(self.env.elapsed_time_history) == 0:
            return 0.0
        value = float(np.sum(self.env.elapsed_time_history))
        return value if np.isfinite(value) else 0.0

    def _capture_dynamic_state(self):
        arr = np.zeros((self.env.num_nodes, len(self.HELLO_COLS)), dtype=np.float32)
        for k, col in enumerate(self.HELLO_COLS):
            arr[:, k] = np.asarray(self.env.node_table[:, col], dtype=np.float32)
        return arr

    def reset_history(self):
        self.times = [0.0]
        self.states = [self._capture_dynamic_state()]

    def record(self):
        t = self._sim_time()
        if len(self.times) == 0 or t >= self.times[-1]:
            self.times.append(t)
            self.states.append(self._capture_dynamic_state())

    def _sample_age(self):
        if self.max_jitter_ms <= 0:
            return 0.0
        if self.mode == "fixed":
            return self.max_jitter_ms
        if self.mode == "uniform":
            return float(self.rng.uniform(0.0, self.max_jitter_ms))
        raise ValueError(f"Unknown jitter mode: {self.mode}")

    def _stale_state(self):
        if self.max_jitter_ms <= 0 or len(self.times) == 0:
            return None
        target_t = self._sim_time() - self._sample_age()
        if target_t <= self.times[0]:
            return self.states[0]
        idx = bisect.bisect_right(self.times, target_t) - 1
        idx = max(0, min(idx, len(self.states) - 1))
        return self.states[idx]

    def _protected_rows(self, current_nodes):
        protected = set()
        for u in np.asarray(current_nodes, dtype=np.int32).tolist():
            if 0 <= int(u) < self.env.num_nodes:
                protected.add(int(u))
                try:
                    d = int(self.env.node_table[int(u), NODE_PACKET_DESTINATIONS_COL][-1])
                    if 0 <= d < self.env.num_nodes:
                        protected.add(d)
                except (IndexError, TypeError, ValueError):
                    pass
        return list(protected)

    def _call_with_stale_neighbor_state(self, original_func, current_nodes, *args):
        stale = self._stale_state()
        if stale is None:
            return original_func(current_nodes, *args)

        current_node_table = self.env.node_table
        obs_node_table = np.array(current_node_table, dtype=object, copy=True)

        for k, col in enumerate(self.HELLO_COLS):
            obs_node_table[:, col] = stale[:, k]

        protected = self._protected_rows(current_nodes)
        if protected:
            obs_node_table[protected, :] = current_node_table[protected, :]

        self.env.node_table = obs_node_table
        try:
            return original_func(current_nodes, *args)
        finally:
            self.env.node_table = current_node_table


def summarize_rows(raw_rows):
    return summarize_ok_groups(
        raw_rows,
        group_key=lambda row: (float(row["hello_jitter_ms"]), row["algorithm"]),
        row_fields=lambda key: {"hello_jitter_ms": key[0], "algorithm": key[1]},
    )


def build_test_plan(args, snapshots, test_snapshots, action_dim):
    plan_rng = np.random.RandomState(args.seed)
    traffic_rng = np.random.RandomState(args.seed + int(round(args.lambda_rate * 1000)) + 1000003)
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
        initial_packet_counts, scheduled_packet_batches = make_poisson_arrival_counts_rounded_initial(
            args.lambda_rate, args.num_flows, args.add_rounds, args.add_interval_ms, traffic_rng, args.initial_mode
        )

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

    loggers = {}
    for jitter_ms in args.hello_jitters:
        for alg in args.algorithms:
            loggers[(float(jitter_ms), alg)] = InMemoryLogger(f"{alg}_hello_jitter_{jitter_ms}ms", args.max_step)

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

        for jitter_ms in args.hello_jitters:
            jitter_ms = float(jitter_ms)

            for alg in args.algorithms:
                env = make_env_with_reference_channel(
                    base_snapshot,
                    action_dim,
                    node_types,
                    destination_nodes,
                    reference_env,
                    g2g_fading=args.g2g_fading,
                )
                jitter = None
                if alg != "ShortestPath":
                    jitter_rng = np.random.RandomState(int(rec["episode_seed"]) + int(round(jitter_ms * 1000)) * 17 + ALG_ORDER.index(alg) * 100003)
                    jitter = HelloJitterObservation(env, max_jitter_ms=jitter_ms, mode=args.jitter_mode, rng=jitter_rng)

                try:
                    # Keep the physical/environment RNG paired across jitter
                    # levels. Only the stale-observation age sampler depends on
                    # jitter_ms, so ShortestPath remains a no-jitter control.
                    set_global_seed(int(rec["episode_seed"]) + ALG_ORDER.index(alg))
                    delivered_count, latest = run_one_algorithm(
                        alg, env, loggers[(jitter_ms, alg)], agents, source_nodes, initial_packet_counts, scheduled_packet_batches, paths, args, action_dim, jitter=jitter
                    )
                    status = "ok"
                except Exception as exc:
                    delivered_count, latest, status = failed_route_result(exc)

                raw_rows.append({
                    "episode": int(rec["episode"]),
                    "global_snapshot_idx": global_idx,
                    "hello_jitter_ms": jitter_ms,
                    "jitter_mode": args.jitter_mode,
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
        "episode", "global_snapshot_idx", "hello_jitter_ms", "jitter_mode", "algorithm",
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

    print("Hello-jitter sweep settings:")
    print(f"  hello_jitters_ms={args.hello_jitters}")
    print(f"  jitter_mode={args.jitter_mode}")
    print(f"  lambda={args.lambda_rate}")
    print(f"  g2g_fading={args.g2g_fading}")
    print(f"  source_pool=0..{args.source_pool_size-1}")
    print(f"  destination_pool={args.dest_start}..{args.dest_end-1}")
    print(f"  test_snapshots={args.test_start}:{test_end}")

    print("[INFO] Building fixed hello-jitter test plan...")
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
            "lambda_rate": float(args.lambda_rate),
            "g2g_fading": bool(args.g2g_fading),
            "hello_jitters_ms": [float(x) for x in args.hello_jitters],
            "jitter_mode": args.jitter_mode,
            "jitter_definition": "neighbor hello fields x(i), q(i), g(i), c(i), w(i) are delayed by Uniform(0,J) ms unless --jitter-mode fixed is used",
            "source_pool": [0, int(args.source_pool_size) - 1],
            "destination_pool": [int(args.dest_start), int(args.dest_end) - 1],
        },
        "plan": plan,
    }

    plan_path = results_dir / "hello_jitter_test_plan.json"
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
            "--worker-threads", str(args.worker_threads),
            "--progress-every", str(args.progress_every),
            "--jitter-mode", args.jitter_mode,
            "--max-plan-attempts-factor", str(args.max_plan_attempts_factor),
            "--plan-progress-every", str(args.plan_progress_every),
            "--plan-progress-seconds", str(args.plan_progress_seconds),
        ]
        cmd.extend(main_checkpoint_cli_args(args))
        cmd.extend(["--hello-jitters"] + [str(x) for x in args.hello_jitters])
        cmd.extend(["--algorithms"] + list(args.algorithms))
        if args.selected_checkpoints:
            cmd.extend(["--selected-checkpoints", args.selected_checkpoints])
        if args.force_cpu:
            cmd.append("--force-cpu")
        if args.g2g_fading:
            cmd.append("--g2g-fading")
        if not args.batch_forward:
            cmd.append("--no-batch-forward")
        return cmd

    return run_subprocess_part_jobs(
        chunks=chunks,
        parallel_parts=args.parallel_parts,
        output_for_part=lambda part_id, start, end: parts_dir / f"hello_jitter_raw_results_part_{part_id:02d}.csv",
        build_command=build_cmd,
        build_env=lambda: build_child_env(force_cpu=args.force_cpu, num_threads=args.worker_threads),
        heartbeat_seconds=args.parent_heartbeat_seconds,
    )


def merge_and_summarize(args, part_files):
    results_dir = Path(args.results_dir)
    all_rows = read_part_csv_rows(part_files)

    all_rows.sort(key=lambda r: (
        int(r["episode"]),
        float(r["hello_jitter_ms"]),
        ALG_ORDER.index(r["algorithm"]) if r["algorithm"] in ALG_ORDER else 999
    ))

    raw_csv = results_dir / "hello_jitter_raw_results.csv"
    write_csv(raw_csv, all_rows, fieldnames=[
        "episode", "global_snapshot_idx", "hello_jitter_ms", "jitter_mode", "algorithm",
        "delay", "throughput", "loss_rate", "delivered_count", "status"
    ])
    print(f"[OK] Saved merged raw results: {raw_csv}")

    require_ok_status(all_rows, raw_csv)

    summary = summarize_rows(all_rows)
    summary_csv = results_dir / "hello_jitter_summary.csv"
    write_csv(summary_csv, summary)
    print(f"[OK] Saved summary: {summary_csv}")

    write_json(results_dir / "hello_jitter_summary.json", {"summary": summary})
    print(f"[OK] Saved summary JSON: {results_dir / 'hello_jitter_summary.json'}")
    plan_payload = load_plan_bundle(results_dir / "hello_jitter_test_plan.json")
    write_standard_outputs(
        results_dir,
        raw_rows=all_rows,
        summary_rows=summary,
        plan=plan_payload,
        metadata=args_metadata(args, experiment="hello_jitter", scenario="hello_jitter"),
    )
    print("[OK] Saved standard outputs: raw_results.csv, summary.csv, plan.json, metadata.json")

    print("\nSelected summary:")
    for r in summary:
        print(f"jitter={r['hello_jitter_ms']} ms, alg={r['algorithm']}: delay={float(r['delay_mean']):.4f}, throughput={float(r['throughput_mean']):.4f}, loss={float(r['loss_rate_mean']):.4f}, n={r['n']}")


def parent_main(args):
    print(f"Using seed={args.seed}")
    print(f"Parallel hello-jitter sweep: num_parts={args.num_parts}, parallel_parts={args.parallel_parts}")
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    plan_path, plan = build_parent_plan(args)
    part_files = run_subprocess_parts(args, plan_path, plan)
    merge_and_summarize(args, part_files)
    print_plot_command("hello-jitter", args.results_dir)


def add_common_args(parser):
    parser.add_argument("--snapshot-path", default="data/snapshots/sagin_default_1x.npy")
    parser.add_argument("--results-dir", default="results/test/hello_jitter")
    parser.add_argument("--test-start", type=int, default=4500)
    parser.add_argument("--test-end", type=int, default=0, help="Exclusive end index. 0 means end of file.")

    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-test", type=int, default=DEFAULT_NUM_TEST)
    parser.add_argument("--lambda-rate", type=float, default=100.0)
    parser.add_argument(
        "--hello-jitters",
        type=float,
        nargs="+",
        default=[0.0, 1.0, 2.0, 5.0, 10.0, 100.0, 500.0],
    )
    parser.add_argument("--jitter-mode", choices=["uniform", "fixed"], default="uniform")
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
