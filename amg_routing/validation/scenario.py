"""Select checkpoints for one traffic-load and UAV-density validation scenario."""

import argparse
import json
import time
from pathlib import Path

from amg_routing.runtime import apply_runtime_env, build_child_env, resolve_g2g_fading, set_runtime_env_defaults

set_runtime_env_defaults(1, kmp_duplicate_lib_ok=False)

import numpy as np
import torch

from amg_routing.results import args_metadata, write_csv, write_json, write_standard_outputs
from amg_routing.paper_defaults import PAPER_DEFAULT_CHECKPOINT_DIR
from amg_routing.parallel_defaults import DEFAULT_PARALLELISM, DEFAULT_WORKER_THREADS
from amg_routing.seed import set_global_seed
from amg_routing.torch_utils import configure_torch_threads
from amg_routing.evaluation.failures import exception_message
from amg_routing.validation.checkpoints import discover_checkpoint_paths, model_id_from_path
from amg_routing.validation.checkpoint_outputs import (
    DEFAULT_SELECTION_RULE,
    selected_checkpoint_payload,
    selected_metric_checkpoint_record,
    select_checkpoint_by_delay,
    write_checkpoint_env_bat,
    write_selected_checkpoints_csv,
)
from amg_routing.validation.parallel import (
    failed_metric_worker_result,
    run_metric_worker_subprocesses,
)
from amg_routing.validation.plan_outputs import write_validation_plan
from amg_routing.validation.stats import safe_mean, safe_sem, safe_std, tail_metric_summary

from types import SimpleNamespace

from amg_routing.evaluation.rollout import (
    InMemoryLogger,
    get_shortest_paths_or_none,
    make_agent as make_rollout_agent,
    make_env_with_reference_channel,
    run_dqn,
    run_graph_policy,
)

from amg_routing.evaluation.density_uav_common import (
    build_selection_table,
    make_reference_for_count,
)
from amg_routing.episode_plan import episode_plan_arrays
from amg_routing.traffic import make_poisson_arrival_counts


PUBLIC_SCENARIO_ALGORITHMS = (
    "dqn_wo_mac_random_id",
    "amg_random_id",
    "gat_nope_wo_mac_random_id",
)

ALG_CONFIG = {
    "dqn_wo_mac_random_id": {
        "name": "DQN_wo_MAC_randomID",
        "prefix": "model_dqn_wo_mac_random_id",
    },
    "amg_random_id": {
        "name": "AMG_randomID",
        "prefix": "model_amg_random_id",
    },
    "gat_nope_wo_mac_random_id": {
        "name": "GAT_noPE_wo_MAC_randomID",
        "prefix": "model_gat_nope_wo_mac_random_id",
    },
}

RESULT_FIELDS = [
    "algorithm", "algorithm_label", "model_id", "checkpoint", "num_episodes",
    "delay_mean", "delay_std", "delay_sem",
    "delay_p95", "delay_p99", "delay_cvar95",
    "loss_rate_mean", "loss_rate_std",
    "loss_rate_p95", "loss_rate_p99", "loss_rate_cvar95",
    "throughput_mean", "throughput_std", "throughput_sem",
    "throughput_p01", "throughput_p05", "throughput_cvar05",
    "elapsed_sec", "status", "error",
]


def discover_checkpoints(checkpoint_dir: Path, alg: str, model_ids=None, max_model_id=None):
    return discover_checkpoint_paths(
        checkpoint_dir=checkpoint_dir,
        prefix=ALG_CONFIG[alg]["prefix"],
        model_ids=model_ids,
        max_model_id=max_model_id,
        warn_label=alg,
        flush=False,
    )


def load_snapshots(snapshot_path, val_start, val_end):
    snapshots = np.load(snapshot_path, allow_pickle=True)
    if val_end <= 0 or val_end > len(snapshots):
        val_end = len(snapshots)
    if val_start < 0 or val_start >= val_end:
        raise ValueError(f"Invalid validation split: start={val_start}, end={val_end}, total={len(snapshots)}")
    return snapshots[val_start:val_end], len(snapshots)


def build_one_plan_record(args, val_snapshots, split_idx, global_idx, episode_no, repeat_idx, plan_rng, traffic_rng):
    snapshot = val_snapshots[split_idx]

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

    episode_seed = int(args.seed + 100000 * (episode_no + 1) + 1000 * repeat_idx + global_idx)

    protected_nodes = set(int(x) for x in list(source_nodes) + list(destination_nodes))
    set_global_seed(episode_seed)
    _, _, reference_env = make_reference_for_count(
        snapshot,
        global_idx,
        args.action_dim,
        destination_nodes,
        int(args.uav_count),
        args.selection_table,
        protected_nodes,
        args,
    )

    if get_shortest_paths_or_none(reference_env, source_nodes) is None:
        return None

    return {
        "episode": int(episode_no),
        "split": "val",
        "repeat_idx": int(repeat_idx),
        "split_snapshot_idx": int(split_idx),
        "global_snapshot_idx": int(global_idx),
        "source_nodes": [int(x) for x in source_nodes],
        "destination_nodes": [int(x) for x in destination_nodes],
        "initial_packet_counts": [int(x) for x in initial_packet_counts],
        "add_packets": scheduled_packet_batches.astype(int).tolist(),
        "episode_seed": int(episode_seed),
    }


def build_validation_plan(args):
    """
    Build a fixed validation plan.

    --val-sampling random:
        Draw args.num_val reachable episodes randomly from the validation split.

    --val-sampling all:
        Visit every validation snapshot exactly args.repeats_per_snapshot times.
        If a generated source/destination plan is unreachable, resample for the
        same snapshot/repeat until reachable, up to a safety limit.
    """
    val_snapshots, total_snapshots = load_snapshots(args.snapshot_path, args.val_start, args.val_end)
    n_val_snapshots = len(val_snapshots)

    args.selection_table = build_selection_table(args.seed)

    plan_rng = np.random.RandomState(args.seed)
    traffic_rng = np.random.RandomState(args.seed + int(round(args.lambda_rate * 1000)) + 1000003)

    plan = []

    if args.val_sampling == "random":
        attempts = 0
        while len(plan) < args.num_val:
            attempts += 1
            if attempts > args.num_val * 300:
                raise RuntimeError(
                    f"Could not build {args.num_val} reachable validation episodes after {attempts} attempts."
                )

            split_idx = int(plan_rng.randint(n_val_snapshots))
            global_idx = int(args.val_start + split_idx)
            rec = build_one_plan_record(
                args, val_snapshots, split_idx, global_idx,
                episode_no=len(plan) + 1,
                repeat_idx=0,
                plan_rng=plan_rng,
                traffic_rng=traffic_rng,
            )
            if rec is not None:
                plan.append(rec)

    elif args.val_sampling == "all":
        episode_no = 0
        snapshot_indices = list(range(n_val_snapshots))
        if args.permute_snapshots:
            snapshot_indices = list(plan_rng.permutation(snapshot_indices))

        for repeat_idx in range(args.repeats_per_snapshot):
            for split_idx in snapshot_indices:
                global_idx = int(args.val_start + split_idx)

                rec = None
                attempts = 0
                while rec is None:
                    attempts += 1
                    if attempts > args.max_attempts_per_snapshot:
                        if args.allow_unreachable_skip:
                            print(
                                f"[WARN] Skipping unreachable validation snapshot "
                                f"global={global_idx}, repeat={repeat_idx}."
                            )
                            break
                        raise RuntimeError(
                            f"Could not create a reachable validation episode for "
                            f"global snapshot {global_idx}, repeat {repeat_idx}, after {attempts} attempts."
                        )

                    rec = build_one_plan_record(
                        args, val_snapshots, split_idx, global_idx,
                        episode_no=episode_no + 1,
                        repeat_idx=repeat_idx,
                        plan_rng=plan_rng,
                        traffic_rng=traffic_rng,
                    )

                if rec is not None:
                    episode_no += 1
                    rec["episode"] = int(episode_no)
                    plan.append(rec)

    else:
        raise ValueError(args.val_sampling)

    return plan, {
        "snapshot_path": args.snapshot_path,
        "total_snapshots": int(total_snapshots),
        "val_start": int(args.val_start),
        "val_end": int(args.val_end),
        "num_validation_snapshots": int(n_val_snapshots),
        "val_sampling": args.val_sampling,
        "num_val": int(len(plan)),
        "requested_num_val": int(args.num_val),
        "repeats_per_snapshot": int(args.repeats_per_snapshot),
        "seed": int(args.seed),
        "lambda_rate": float(args.lambda_rate),
        "uav_count": int(args.uav_count),
        "selection_table": args.selection_table,
        "source_pool_size": int(args.source_pool_size),
        "dest_start": int(args.dest_start),
        "dest_end": int(args.dest_end),
        "num_flows": int(args.num_flows),
        "add_interval_ms": float(args.add_interval_ms),
        "add_rounds": int(args.add_rounds),
        "initial_mode": args.initial_mode,
        "g2g_fading": bool(args.g2g_fading),
        "candidate_order_salt": "eval",
    }


def reconstruct_paths(reference_env, source_nodes):
    paths = get_shortest_paths_or_none(reference_env, source_nodes)
    if paths is None:
        raise RuntimeError("Validation plan became unreachable; check seed/snapshot/UAV consistency.")
    return paths


def evaluate_checkpoint_worker(task):
    alg = task["alg"]
    ckpt = Path(task["checkpoint"])
    args = task["args"]
    plan = task["plan"]

    apply_runtime_env(force_cpu=args["force_cpu"])

    configure_torch_threads(int(args["worker_threads"]))

    device = torch.device("cuda" if torch.cuda.is_available() and not args["force_cpu"] else "cpu")
    val_snapshots, _ = load_snapshots(args["snapshot_path"], args["val_start"], args["val_end"])

    agent = make_rollout_agent(ALG_CONFIG[alg]["name"], device=device, action_dim=args["action_dim"])
    agent.load(path=str(ckpt))

    logger = InMemoryLogger(ALG_CONFIG[alg]["name"], max_step=args["max_step"])

    start = time.time()
    status = "ok"
    error = ""

    try:
        total_plan = len(plan)
        progress_every = int(args.get("progress_every", 0) or 0)
        worker_progress = bool(args.get("worker_progress", True))
        last_progress_time = start

        for ep_idx, rec in enumerate(plan, 1):
            set_global_seed(int(rec["episode_seed"]))

            base_snapshot = val_snapshots[int(rec["split_snapshot_idx"])]
            global_idx = int(rec["global_snapshot_idx"])
            source_nodes, destination_nodes, initial_packet_counts, scheduled_packet_batches = episode_plan_arrays(rec)
            protected_nodes = set(int(x) for x in list(source_nodes) + list(destination_nodes))

            args_ns = SimpleNamespace(**args)
            snapshot, node_types, reference_env = make_reference_for_count(
                base_snapshot,
                global_idx,
                args["action_dim"],
                destination_nodes,
                int(args["uav_count"]),
                args["selection_table"],
                protected_nodes,
                args_ns,
            )
            reconstruct_paths(reference_env, source_nodes)

            env = make_env_with_reference_channel(
                snapshot,
                args["action_dim"],
                node_types,
                destination_nodes,
                reference_env,
                sync_slot_ms=None,
            )

            if alg == "dqn_wo_mac_random_id":
                run_dqn(
                    env,
                    logger,
                    agent,
                    source_nodes,
                    initial_packet_counts,
                    scheduled_packet_batches,
                    args["action_dim"],
                    args["max_step"],
                    args["add_interval_ms"],
                    batch_forward=args.get("batch_forward", True),
                    build_observations=env.build_dqn_wo_mac_random_id_macro_observations,
                    algorithm="DQN_wo_MAC_randomID",
                )
            elif alg in ("amg_random_id", "gat_nope_wo_mac_random_id"):
                run_graph_policy(
                    env, logger, agent, source_nodes, initial_packet_counts, scheduled_packet_batches, args["action_dim"],
                    args["max_step"], args["add_interval_ms"], mode=alg, batch_forward=args.get("batch_forward", True)
                )
            else:
                raise ValueError(alg)

            if worker_progress and progress_every > 0 and (ep_idx % progress_every == 0 or ep_idx == total_plan):
                now = time.time()
                elapsed_now = now - start
                avg_per_ep = elapsed_now / max(ep_idx, 1)
                eta_sec = avg_per_ep * max(total_plan - ep_idx, 0)
                print(
                    f"[PROGRESS] {alg} model {model_id_from_path(ckpt):03d}: "
                    f"{ep_idx}/{total_plan} episodes "
                    f"({100.0 * ep_idx / max(total_plan, 1):.1f}%), "
                    f"elapsed={elapsed_now / 60:.1f} min, eta={eta_sec / 60:.1f} min",
                    flush=True,
                )
                last_progress_time = now
    except Exception as exc:
        status = "failed"
        error = exception_message(exc)

    elapsed = time.time() - start

    returns = np.asarray(logger.return_list, dtype=float)
    losses = np.asarray(logger.packet_loss_rates, dtype=float)
    throughputs = np.asarray(logger.throughput_list, dtype=float)
    tail_metrics = tail_metric_summary(returns, losses, throughputs)

    return {
        "algorithm": alg,
        "algorithm_label": ALG_CONFIG[alg]["name"],
        "model_id": model_id_from_path(ckpt),
        "checkpoint": str(ckpt).replace("\\", "/"),
        "num_episodes": int(len(returns)),
        "delay_mean": safe_mean(returns),
        "delay_std": safe_std(returns),
        "loss_rate_mean": safe_mean(losses),
        "loss_rate_std": safe_std(losses),
        "throughput_mean": safe_mean(throughputs),
        "throughput_std": safe_std(throughputs),
        "delay_sem": safe_sem(returns),
        "throughput_sem": safe_sem(throughputs),
        **tail_metrics,
        "elapsed_sec": float(elapsed),
        "status": status,
        "error": error,
    }


def run_tasks(tasks, parallel_checkpoints):
    """
    Evaluate checkpoints.

    For parallel_checkpoints > 1, checkpoint workers run as plain Python
    subprocesses.
    """
    if parallel_checkpoints <= 1:
        results = []
        for i, task in enumerate(tasks, 1):
            print(f"[{i}/{len(tasks)}] Evaluating {task['alg']} {task['checkpoint']}", flush=True)
            res = evaluate_checkpoint_worker(task)
            print(
                f"    status={res['status']}, delay={res['delay_mean']:.4f}, "
                f"sem={res['delay_sem']:.4f}, loss={res['loss_rate_mean']:.4f}, "
                f"throughput={res['throughput_mean']:.4f}, time={res['elapsed_sec'] / 60:.2f} min",
                flush=True,
            )
            results.append(res)
        return results

    env_base = build_child_env(
        force_cpu=tasks[0]["args"].get("force_cpu", False),
        num_threads=tasks[0]["args"].get("worker_threads", 1),
        kmp_duplicate_lib_ok=False,
    )

    return run_metric_worker_subprocesses(
        tasks=tasks,
        max_parallel=parallel_checkpoints,
        worker_tmp_dir=Path(tasks[0]["args"].get("worker_tmp_dir", "results/validation/worker_tmp")),
        script_path=Path(__file__).resolve(),
        child_env=env_base,
        item_fields=lambda task, idx: {
            "idx": idx,
            "alg": task["alg"],
            "model_id": model_id_from_path(Path(task["checkpoint"])),
            "checkpoint": task["checkpoint"],
        },
        stem_for_item=lambda task, fields, idx: f"{idx:04d}_{fields['alg']}_{int(fields['model_id']):03d}",
        launch_message=lambda item, total: (
            f"[LAUNCH] {item['idx']}/{total} {item['alg']} model {item['model_id']:03d}"
        ),
        failure_message=lambda item, rc, elapsed_task: (
            f"[FAILED] {item['alg']} model {item['model_id']:03d}: "
            f"returncode={rc}, elapsed={elapsed_task / 60:.2f} min"
        ),
        failed_result=lambda item, rc, elapsed_task: failed_metric_worker_result(
            identity_fields={
                "algorithm": item["alg"],
                "algorithm_label": ALG_CONFIG[item["alg"]]["name"],
                "model_id": item["model_id"],
                "checkpoint": item["checkpoint"],
            },
            elapsed_sec=elapsed_task,
            error=f"worker subprocess returned {rc}",
        ),
        completion_message=lambda res, item, completed, total, elapsed_all, eta_sec: (
            f"[{completed}/{total}] {res['algorithm']} model {res['model_id']:03d}: "
            f"status={res['status']}, delay={res['delay_mean']:.4f}, "
            f"sem={res['delay_sem']:.4f}, loss={res['loss_rate_mean']:.4f}, "
            f"throughput={res['throughput_mean']:.4f}, task_time={res['elapsed_sec'] / 60:.2f} min, "
            f"overall_elapsed={elapsed_all / 60:.1f} min, rough_eta={eta_sec / 60:.1f} min"
        ),
        poll_seconds=2.0,
        heartbeat_seconds=60.0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-task-config", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-result-path", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--snapshot-path", default="data/snapshots/sagin_default_1x.npy")
    parser.add_argument("--checkpoint-dir", default=PAPER_DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--output-dir", default="results/validation/checkpoint_selection_scenario")

    parser.add_argument("--val-start", type=int, default=4000)
    parser.add_argument("--val-end", type=int, default=4500)

    parser.add_argument("--val-sampling", choices=["random", "all"], default="all")
    parser.add_argument("--num-val", type=int, default=100,
                        help="Used only when --val-sampling random.")
    parser.add_argument("--repeats-per-snapshot", type=int, default=1,
                        help="Used only when --val-sampling all.")
    parser.add_argument("--permute-snapshots", action="store_true",
                        help="Permute validation snapshot order while still covering all snapshots.")
    parser.add_argument("--max-attempts-per-snapshot", type=int, default=100)
    parser.add_argument("--allow-unreachable-skip", action="store_true")

    parser.add_argument("--lambda-rate", type=float, default=100.0)
    parser.add_argument("--uav-count", type=int, default=4, help="UAVs per aerial cube for this validation scenario. Use 4 for the original baseline.")
    parser.add_argument("--seed", type=int, default=2025)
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

    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=list(PUBLIC_SCENARIO_ALGORITHMS),
        default=list(PUBLIC_SCENARIO_ALGORITHMS),
    )
    parser.add_argument("--model-ids", type=int, nargs="+", default=None,
                        help="Explicit model ids to evaluate, e.g. --model-ids 1 2 3.")
    parser.add_argument("--max-model-id", type=int, default=None,
                        help="Evaluate 1..max-model-id. If omitted, discover existing checkpoints.")

    parser.add_argument("--max-loss-rate", type=float, default=0.05)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--worker-threads", type=int, default=DEFAULT_WORKER_THREADS)
    parser.add_argument("--progress-every", type=int, default=100,
                        help="Print one worker progress line every N validation episodes. Use 0 to disable.")
    parser.add_argument("--no-worker-progress", action="store_true",
                        help="Disable per-checkpoint worker progress. Completion and heartbeat logs remain.")

    parser.add_argument("--parallel-checkpoints", type=int, default=DEFAULT_PARALLELISM,
                        help="Evaluate this many checkpoints in parallel using subprocesses.")
    parser.add_argument("--batch-forward", dest="batch_forward", action="store_true", default=True)
    parser.add_argument("--no-batch-forward", dest="batch_forward", action="store_false")

    args = parser.parse_args()
    args.g2g_fading = resolve_g2g_fading(args.g2g_fading, args.no_g2g_fading)

    if args.worker_task_config:
        with Path(args.worker_task_config).open("r", encoding="utf-8") as f:
            task = json.load(f)
        res = evaluate_checkpoint_worker(task)
        result_path = Path(args.worker_result_path)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(result_path, res)
        print(
            f"[WORKER-DONE] {res['algorithm']} model {res['model_id']:03d}: "
            f"status={res['status']}, delay={res['delay_mean']:.4f}, "
            f"loss={res['loss_rate_mean']:.4f}, throughput={res['throughput_mean']:.4f}",
            flush=True,
        )
        return

    apply_runtime_env(force_cpu=args.force_cpu, num_threads=args.worker_threads)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[SCENARIO] lambda={args.lambda_rate}, uav_count={args.uav_count}, "
        f"g2g_fading={args.g2g_fading}, output={output_dir}"
    )
    print("[INFO] Building fixed validation plan...")
    plan, plan_meta = build_validation_plan(args)
    _, plan_payload = write_validation_plan(
        output_dir,
        "validation_plan.json",
        plan_meta,
        plan,
        flush=False,
    )

    common_args = {
        "snapshot_path": args.snapshot_path,
        "val_start": args.val_start,
        "val_end": args.val_end,
        "lambda_rate": args.lambda_rate,
        "uav_count": args.uav_count,
        "selection_table": plan_meta.get("selection_table"),
        "seed": args.seed,
        "max_step": args.max_step,
        "add_interval_ms": args.add_interval_ms,
        "num_satellites": args.num_satellites,
        "action_dim": args.action_dim,
        "force_cpu": args.force_cpu,
        "worker_threads": args.worker_threads,
        "progress_every": args.progress_every,
        "worker_progress": not args.no_worker_progress,
        "worker_tmp_dir": str(output_dir / "worker_tmp"),
        "g2g_fading": bool(args.g2g_fading),
        "batch_forward": bool(args.batch_forward),
    }

    selected = selected_checkpoint_payload(
        plan_metadata=plan_meta,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=output_dir,
        selection_rule=DEFAULT_SELECTION_RULE,
        max_loss_rate=args.max_loss_rate,
    )

    checkpoint_dir = Path(args.checkpoint_dir)

    all_rows = []

    for alg in args.algorithms:
        ckpts = discover_checkpoints(
            checkpoint_dir,
            alg,
            model_ids=args.model_ids,
            max_model_id=args.max_model_id,
        )

        if not ckpts:
            print(f"[WARN] No checkpoints found for {alg}; skipping.")
            continue

        print(f"\n[INFO] Evaluating {len(ckpts)} checkpoint(s) for {alg}...")
        tasks = [
            {
                "alg": alg,
                "checkpoint": str(p),
                "args": common_args,
                "plan": plan,
            }
            for p in ckpts
        ]

        rows = run_tasks(
            tasks,
            parallel_checkpoints=args.parallel_checkpoints,
        )

        rows = sorted(rows, key=lambda r: int(r["model_id"]))
        all_rows.extend(rows)
        csv_path = output_dir / f"validation_results_{alg}.csv"
        write_csv(csv_path, rows, fieldnames=RESULT_FIELDS)
        print(f"[OK] Saved {csv_path}")

        best, selection_info = select_checkpoint_by_delay(rows, max_loss_rate=args.max_loss_rate)
        selected["selection_results"][alg] = selection_info
        if best is None:
            print(f"[WARN] Could not select a valid checkpoint for {alg}.")
            continue

        selected["selected_checkpoints"][alg] = selected_metric_checkpoint_record(
            best,
            selection_info=selection_info,
        )

        print(
            f"[SELECTED] {alg}: model {best['model_id']:03d}, "
            f"delay={best['delay_mean']:.4f} +/- {best['delay_sem']:.4f} SEM, "
            f"loss={best['loss_rate_mean']:.4f}, throughput={best['throughput_mean']:.4f}"
        )

    selected_path = output_dir / "selected_checkpoints_validation.json"
    write_json(selected_path, selected)
    print(f"\n[OK] Saved selected checkpoints: {selected_path}")
    selected_csv = write_selected_checkpoints_csv(
        output_dir / "selected_checkpoints_validation.csv",
        selected["selected_checkpoints"],
    )
    print(f"[OK] Saved selected checkpoint CSV: {selected_csv}")
    write_standard_outputs(
        output_dir,
        raw_rows=all_rows,
        summary_rows=all_rows,
        plan=plan_payload,
        metadata=args_metadata(
            args,
            experiment="scenario_validation",
            scenario="checkpoint_selection",
            extra={"selection_policy": selected["metadata"]["selection_policy"]},
        ),
    )
    print("[OK] Saved standard validation outputs: raw_results.csv, summary.csv, plan.json, metadata.json")

    bat_path = output_dir / "use_selected_checkpoints.bat"
    write_checkpoint_env_bat(bat_path, selected["selected_checkpoints"])
    print(f"[OK] Saved helper bat: {bat_path}")


if __name__ == "__main__":
    main()




