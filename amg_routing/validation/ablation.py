"""Select checkpoints for 1x AMG-routing ablation variants."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

from amg_routing.runtime import apply_runtime_env, build_child_env, resolve_g2g_fading, set_runtime_env_defaults

set_runtime_env_defaults(1)

import numpy as np
import torch

from amg_routing.algorithms.ablations import DEFAULT_SYNC_ABLATION_SLOT_MS, PUBLIC_ABLATION_VARIANTS
from amg_routing.evaluation.rollout import (
    InMemoryLogger,
    make_agent,
    make_env,
    make_env_with_reference_channel,
    run_one_algorithm,
)
from amg_routing.evaluation.failures import exception_message
from amg_routing.episode_plan import episode_plan_arrays
from amg_routing.names import (
    AMG_RANDOM_ID,
    AMG_SYNC_RANDOM_ID,
    AMG_TOPOLOGY_ONLY_RANDOM_ID,
    AMG_WO_MAC_RANDOM_ID,
    GAT_NO_PE_RANDOM_ID,
    canonical_algorithm,
    display_name,
)
from amg_routing.parallel_defaults import DEFAULT_PARALLELISM, DEFAULT_WORKER_THREADS
from amg_routing.results import args_metadata, write_csv, write_json, write_standard_outputs
from amg_routing.seed import set_global_seed
from amg_routing.snapshots import build_node_types, compute_shortest_paths
from amg_routing.torch_utils import configure_torch_threads
from amg_routing.traffic import make_poisson_arrival_counts_from_args
from amg_routing.validation.checkpoints import discover_checkpoint_paths, model_id_from_path
from amg_routing.validation.checkpoint_outputs import (
    DEFAULT_SELECTION_RULE,
    selected_checkpoint_payload,
    selected_metric_checkpoint_record,
    select_checkpoint_by_delay,
    write_checkpoint_env_bat,
    write_single_checkpoint_env_bat,
    write_selected_checkpoints_csv,
)
from amg_routing.validation.parallel import (
    failed_metric_worker_result,
    run_metric_worker_subprocesses,
)
from amg_routing.validation.plan_outputs import write_validation_plan
from amg_routing.validation.stats import safe_mean, safe_sem, safe_std


VARIANT_CONFIG = {
    "full-random-id": {
        "algorithm": AMG_RANDOM_ID,
        "prefix": "model_amg_random_id",
        "env_var": "AMG_RANDOM_ID_CKPT",
        "default_checkpoint_dir": "results/train/ablation_1x/checkpoints",
        "default_output_dir": "results/validation/ablation_random_id",
    },
    "wo-mac-random-id": {
        "algorithm": AMG_WO_MAC_RANDOM_ID,
        "prefix": "model_amg_wo_mac_random_id",
        "env_var": "AMG_WO_MAC_RANDOM_ID_CKPT",
        "default_checkpoint_dir": "results/train/ablation_1x/checkpoints",
        "default_output_dir": "results/validation/ablation_wo_mac_random_id",
    },
    "topology-only-random-id": {
        "algorithm": AMG_TOPOLOGY_ONLY_RANDOM_ID,
        "prefix": "model_amg_topology_only_random_id",
        "env_var": "AMG_TOPOLOGY_ONLY_RANDOM_ID_CKPT",
        "default_checkpoint_dir": "results/train/ablation_1x/checkpoints",
        "default_output_dir": "results/validation/ablation_topology_only_random_id",
    },
    "sync-random-id": {
        "algorithm": AMG_SYNC_RANDOM_ID,
        "prefix": "model_amg_sync_random_id",
        "env_var": "AMG_SYNC_RANDOM_ID_CKPT",
        "default_checkpoint_dir": "results/train/ablation_1x/checkpoints",
        "default_output_dir": "results/validation/ablation_sync_random_id",
    },
    "gat-random-id": {
        "algorithm": GAT_NO_PE_RANDOM_ID,
        "prefix": "model_gat_nope_random_id",
        "env_var": "AMG_GAT_NOPE_RANDOM_ID_CKPT",
        "default_checkpoint_dir": "results/train/ablation_1x/checkpoints",
        "default_output_dir": "results/validation/ablation_gat_random_id",
    },
}

RESULT_FIELDS = [
    "variant",
    "algorithm",
    "algorithm_label",
    "model_id",
    "checkpoint",
    "num_episodes",
    "delay_mean",
    "delay_std",
    "delay_sem",
    "loss_rate_mean",
    "loss_rate_std",
    "throughput_mean",
    "throughput_std",
    "throughput_sem",
    "elapsed_sec",
    "status",
    "error",
]


def discover_checkpoints(args, variant: str) -> list[Path]:
    config = VARIANT_CONFIG[variant]
    return discover_checkpoint_paths(
        checkpoint_dir=Path(args.checkpoint_dir),
        prefix=config["prefix"],
        model_ids=args.model_ids,
        max_model_id=args.max_model_id,
        flush=True,
    )


def sync_slot_ms_for_variant(args, variant: str) -> float | None:
    if variant != "sync-random-id":
        return None
    if float(args.sync_slot_ms) > 0:
        return float(args.sync_slot_ms)
    return DEFAULT_SYNC_ABLATION_SLOT_MS


def sync_slot_value(sync_slot_ms: float | None) -> float:
    return 0.0 if sync_slot_ms is None else float(sync_slot_ms)


def variant_algorithms(variants: list[str]) -> list[str]:
    return [canonical_algorithm(VARIANT_CONFIG[variant]["algorithm"]) for variant in variants]


def sync_slot_by_variant(args, variants: list[str]) -> dict[str, float]:
    return {
        variant: sync_slot_value(sync_slot_ms_for_variant(args, variant))
        for variant in variants
    }


def load_snapshots(snapshot_path: str, val_start: int, val_end: int):
    snapshots = np.load(snapshot_path, allow_pickle=True)
    end = int(val_end) if int(val_end) > 0 else len(snapshots)
    end = min(end, len(snapshots))
    start = int(val_start)
    if start < 0 or start >= end:
        raise ValueError(f"Invalid validation split: start={start}, end={end}, total={len(snapshots)}")
    return snapshots, start, end


def source_destination_pools(args):
    source_start = int(args.source_start)
    destination_start = int(args.destination_start)
    source_pool = np.arange(source_start, source_start + int(args.source_pool_size), dtype=np.int32)
    destination_pool = np.arange(destination_start, destination_start + int(args.destination_pool_size), dtype=np.int32)
    if len(source_pool) < int(args.num_flows) or len(destination_pool) < int(args.num_flows):
        raise ValueError("Source and destination pools must each contain at least num_flows nodes.")
    return source_pool, destination_pool


def build_one_record(args, snapshots, global_idx, episode_no, repeat_idx, plan_rng, traffic_rng):
    source_pool, destination_pool = source_destination_pools(args)
    source_nodes = plan_rng.choice(source_pool, int(args.num_flows), replace=False).astype(np.int32)
    destination_nodes = plan_rng.choice(destination_pool, int(args.num_flows), replace=False).astype(np.int32)
    initial_packet_counts, scheduled_packet_batches = make_poisson_arrival_counts_from_args(args, traffic_rng)
    episode_seed = int(args.seed + 100000 * int(episode_no) + 1000 * int(repeat_idx) + int(global_idx))

    snapshot = snapshots[int(global_idx)]
    node_types = build_node_types(snapshot, num_satellites=int(args.num_satellites))
    set_global_seed(episode_seed)
    reference_env = make_env(
        snapshot,
        int(args.action_dim),
        node_types,
        destination_nodes,
        geometry_norm_scale=float(args.geometry_norm_scale),
        sync_slot_ms=None,
        g2g_fading=bool(args.g2g_fading),
    )
    paths = compute_shortest_paths(reference_env.link_delay, source_nodes, destination_nodes)
    if paths is None:
        return None

    return {
        "episode": int(episode_no),
        "repeat_idx": int(repeat_idx),
        "global_snapshot_idx": int(global_idx),
        "source_nodes": [int(x) for x in source_nodes],
        "destination_nodes": [int(x) for x in destination_nodes],
        "initial_packet_counts": [int(x) for x in initial_packet_counts],
        "add_packets": scheduled_packet_batches.astype(int).tolist(),
        "episode_seed": int(episode_seed),
    }


def build_validation_plan(args):
    snapshots, val_start, val_end = load_snapshots(args.snapshot_path, args.val_start, args.val_end)
    plan_rng = np.random.RandomState(int(args.seed) + 17001)
    traffic_rng = np.random.RandomState(int(args.seed) + int(round(args.lambda_rate * 1000)) + 424242)
    plan = []
    start_time = time.time()
    last_print = start_time

    if args.val_sampling == "random":
        attempts = 0
        max_attempts = int(args.num_val) * int(args.max_plan_attempts_factor)
        while len(plan) < int(args.num_val):
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(f"Could not build {args.num_val} reachable validation episodes after {attempts} attempts.")
            global_idx = int(plan_rng.randint(val_start, val_end))
            record = build_one_record(
                args,
                snapshots,
                global_idx,
                episode_no=len(plan) + 1,
                repeat_idx=0,
                plan_rng=plan_rng,
                traffic_rng=traffic_rng,
            )
            if record is None:
                continue
            plan.append(record)
            now = time.time()
            if (
                int(args.plan_progress_every) > 0
                and (len(plan) % int(args.plan_progress_every) == 0 or len(plan) == int(args.num_val))
            ) or now - last_print >= float(args.plan_progress_seconds):
                elapsed = now - start_time
                eta = elapsed / max(len(plan), 1) * max(int(args.num_val) - len(plan), 0)
                print(
                    f"[PLAN] accepted={len(plan)}/{args.num_val}, attempts={attempts}, "
                    f"elapsed={elapsed / 60:.1f} min, eta={eta / 60:.1f} min",
                    flush=True,
                )
                last_print = now
    else:
        episode_no = 0
        snapshot_indices = list(range(val_start, val_end))
        if args.permute_snapshots:
            snapshot_indices = list(plan_rng.permutation(snapshot_indices))
        for repeat_idx in range(int(args.repeats_per_snapshot)):
            for global_idx in snapshot_indices:
                record = None
                attempts = 0
                while record is None:
                    attempts += 1
                    if attempts > int(args.max_attempts_per_snapshot):
                        if args.allow_unreachable_skip:
                            print(f"[WARN] Skipping unreachable snapshot {global_idx}, repeat {repeat_idx}", flush=True)
                            break
                        raise RuntimeError(
                            f"Could not build a reachable validation episode for snapshot {global_idx}, "
                            f"repeat {repeat_idx}, after {attempts} attempts."
                        )
                    record = build_one_record(
                        args,
                        snapshots,
                        global_idx,
                        episode_no=episode_no + 1,
                        repeat_idx=repeat_idx,
                        plan_rng=plan_rng,
                        traffic_rng=traffic_rng,
                    )
                if record is not None:
                    episode_no += 1
                    record["episode"] = int(episode_no)
                    plan.append(record)

    variants = list(args.variants)
    algorithms = variant_algorithms(variants)
    is_single_variant = len(variants) == 1
    metadata = {
        "variant": variants[0] if is_single_variant else "",
        "variants": variants,
        "algorithm": algorithms[0] if is_single_variant else "",
        "algorithms": algorithms,
        "snapshot_path": args.snapshot_path,
        "total_snapshots": int(len(snapshots)),
        "val_start": int(val_start),
        "val_end": int(val_end),
        "num_validation_snapshots": int(val_end - val_start),
        "val_sampling": args.val_sampling,
        "num_val": int(len(plan)),
        "requested_num_val": int(args.num_val),
        "repeats_per_snapshot": int(args.repeats_per_snapshot),
        "seed": int(args.seed),
        "lambda_rate": float(args.lambda_rate),
        "initial_mode": args.initial_mode,
        "sync_slot_ms": sync_slot_by_variant(args, variants)[variants[0]] if is_single_variant else float(args.sync_slot_ms),
        "sync_slot_ms_by_variant": sync_slot_by_variant(args, variants),
        "g2g_fading": bool(args.g2g_fading),
        "source_start": int(args.source_start),
        "source_pool_size": int(args.source_pool_size),
        "destination_start": int(args.destination_start),
        "destination_pool_size": int(args.destination_pool_size),
        "num_flows": int(args.num_flows),
        "add_interval_ms": float(args.add_interval_ms),
        "add_rounds": int(args.add_rounds),
    }
    return plan, metadata


def evaluate_checkpoint(task):
    variant = task["variant"]
    algorithm = VARIANT_CONFIG[variant]["algorithm"]
    checkpoint = Path(task["checkpoint"])
    args = SimpleNamespace(**task["args"])
    plan = task["plan"]
    sync_slot_ms = task["sync_slot_ms"]

    apply_runtime_env(force_cpu=args.force_cpu)
    configure_torch_threads(int(args.worker_threads))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")

    snapshots, _, _ = load_snapshots(args.snapshot_path, args.val_start, args.val_end)
    agent = make_agent(algorithm, device=device, action_dim=int(args.action_dim))
    agent.load(path=str(checkpoint))
    agents = {algorithm: agent}
    logger = InMemoryLogger(algorithm, int(args.max_step))

    status = "ok"
    error = ""
    start = time.time()
    try:
        for ep_idx, record in enumerate(plan, 1):
            set_global_seed(int(record["episode_seed"]))
            snapshot = snapshots[int(record["global_snapshot_idx"])]
            node_types = build_node_types(snapshot, num_satellites=int(args.num_satellites))
            source_nodes, destination_nodes, initial_packet_counts, scheduled_packet_batches = episode_plan_arrays(record)

            reference_env = make_env(
                snapshot,
                int(args.action_dim),
                node_types,
                destination_nodes,
                geometry_norm_scale=float(args.geometry_norm_scale),
                sync_slot_ms=None,
                g2g_fading=bool(args.g2g_fading),
            )
            paths = compute_shortest_paths(reference_env.link_delay, source_nodes, destination_nodes)
            if paths is None:
                raise RuntimeError(f"Validation plan became unreachable at episode {ep_idx}.")

            env = make_env_with_reference_channel(
                snapshot,
                int(args.action_dim),
                node_types,
                destination_nodes,
                reference_env,
                geometry_norm_scale=float(args.geometry_norm_scale),
                sync_slot_ms=sync_slot_ms,
                g2g_fading=bool(args.g2g_fading),
            )
            run_one_algorithm(
                algorithm,
                env,
                logger,
                agents,
                source_nodes,
                initial_packet_counts,
                scheduled_packet_batches,
                paths,
                args,
                int(args.action_dim),
            )

            if int(args.progress_every) > 0 and (ep_idx % int(args.progress_every) == 0 or ep_idx == len(plan)):
                elapsed_now = time.time() - start
                eta = elapsed_now / max(ep_idx, 1) * max(len(plan) - ep_idx, 0)
                print(
                    f"[PROGRESS] {algorithm} model {model_id_from_path(checkpoint):03d}: "
                    f"{ep_idx}/{len(plan)}, elapsed={elapsed_now / 60:.1f} min, eta={eta / 60:.1f} min",
                    flush=True,
                )
    except Exception as exc:
        status = "failed"
        error = exception_message(exc)

    elapsed = time.time() - start
    delays = np.asarray(logger.return_list, dtype=float)
    losses = np.asarray(logger.packet_loss_rates, dtype=float)
    throughputs = np.asarray(logger.throughput_list, dtype=float)
    return {
        "variant": variant,
        "algorithm": algorithm,
        "algorithm_label": display_name(algorithm),
        "model_id": int(model_id_from_path(checkpoint)),
        "checkpoint": str(checkpoint).replace("\\", "/"),
        "num_episodes": int(len(delays)),
        "delay_mean": safe_mean(delays),
        "delay_std": safe_std(delays),
        "delay_sem": safe_sem(delays),
        "loss_rate_mean": safe_mean(losses),
        "loss_rate_std": safe_std(losses),
        "throughput_mean": safe_mean(throughputs),
        "throughput_std": safe_std(throughputs),
        "throughput_sem": safe_sem(throughputs),
        "elapsed_sec": float(elapsed),
        "status": status,
        "error": error,
    }


def run_tasks(tasks, parallel_checkpoints: int):
    if int(parallel_checkpoints) <= 1:
        rows = []
        for idx, task in enumerate(tasks, 1):
            print(f"[{idx}/{len(tasks)}] Evaluating {task['checkpoint']}", flush=True)
            row = evaluate_checkpoint(task)
            print(
                f"    status={row['status']}, delay={row['delay_mean']:.4f}, "
                f"loss={row['loss_rate_mean']:.4f}, throughput={row['throughput_mean']:.4f}, "
                f"time={row['elapsed_sec'] / 60:.2f} min",
                flush=True,
            )
            rows.append(row)
        return rows

    env = build_child_env(
        force_cpu=tasks[0]["args"].get("force_cpu", False),
        num_threads=tasks[0]["args"].get("worker_threads", 1),
    )

    return run_metric_worker_subprocesses(
        tasks=tasks,
        max_parallel=parallel_checkpoints,
        worker_tmp_dir=Path(tasks[0]["args"]["worker_tmp_dir"]),
        script_path=Path(__file__).resolve(),
        child_env=env,
        item_fields=lambda task, idx: {
            "idx": idx,
            "variant": task["variant"],
            "algorithm": VARIANT_CONFIG[task["variant"]]["algorithm"],
            "model_id": model_id_from_path(Path(task["checkpoint"])),
            "checkpoint": task["checkpoint"],
        },
        stem_for_item=lambda task, fields, idx: f"{idx:04d}_{int(fields['model_id']):03d}",
        launch_message=lambda item, total: f"[LAUNCH] {item['idx']}/{total} model {item['model_id']:03d}",
        failed_result=lambda item, ret, elapsed_task: failed_metric_worker_result(
            identity_fields={
                "variant": item["variant"],
                "algorithm": item["algorithm"],
                "algorithm_label": display_name(item["algorithm"]),
                "model_id": item["model_id"],
                "checkpoint": item["checkpoint"],
            },
            elapsed_sec=elapsed_task,
            error=f"worker subprocess returned {ret}",
        ),
        completion_message=lambda row, item, completed, total, elapsed, eta: (
            f"[{completed}/{total}] model {row['model_id']:03d}: status={row['status']}, "
            f"delay={row['delay_mean']:.4f}, throughput={row['throughput_mean']:.4f}, "
            f"elapsed={elapsed / 60:.1f} min, eta={eta / 60:.1f} min"
        ),
        poll_seconds=1.0,
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-task-config", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-result-path", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--variants", nargs="+", choices=PUBLIC_ABLATION_VARIANTS, default=None)
    parser.add_argument("--snapshot-path", default="data/snapshots/sagin_default_1x.npy")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--val-start", type=int, default=4000)
    parser.add_argument("--val-end", type=int, default=4500)
    parser.add_argument("--val-sampling", choices=["random", "all"], default="random")
    parser.add_argument("--num-val", type=int, default=100)
    parser.add_argument("--repeats-per-snapshot", type=int, default=1)
    parser.add_argument("--permute-snapshots", action="store_true")
    parser.add_argument("--max-attempts-per-snapshot", type=int, default=100)
    parser.add_argument("--allow-unreachable-skip", action="store_true")
    parser.add_argument("--max-plan-attempts-factor", type=int, default=300)
    parser.add_argument("--plan-progress-every", type=int, default=20)
    parser.add_argument("--plan-progress-seconds", type=float, default=60.0)
    parser.add_argument("--lambda-rate", type=float, default=100.0)
    parser.add_argument("--initial-mode", choices=["fixed_mean", "poisson"], default="poisson")
    parser.add_argument("--seed", type=int, default=2025)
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
    parser.add_argument("--geometry-norm-scale", type=float, default=1.0)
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
    parser.add_argument("--model-ids", type=int, nargs="+", default=None)
    parser.add_argument("--max-model-id", type=int, default=None)
    parser.add_argument("--max-loss-rate", type=float, default=0.05)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--worker-threads", type=int, default=DEFAULT_WORKER_THREADS)
    parser.add_argument("--parallel-checkpoints", type=int, default=DEFAULT_PARALLELISM)
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument("--batch-forward", dest="batch_forward", action="store_true", default=True)
    parser.add_argument("--no-batch-forward", dest="batch_forward", action="store_false")
    args = parser.parse_args()
    if args.worker_task_config:
        return args
    if not args.variants:
        parser.error("--variants is required unless --worker-task-config is provided.")
    args.variants = list(args.variants)
    args.g2g_fading = resolve_g2g_fading(args.g2g_fading, args.no_g2g_fading)
    if args.checkpoint_dir is None:
        args.checkpoint_dir = VARIANT_CONFIG[args.variants[0]]["default_checkpoint_dir"]
    if args.output_dir is None:
        args.output_dir = "results/validation/ablation_1x"
    return args


def main():
    args = parse_args()
    if args.worker_task_config:
        with Path(args.worker_task_config).open("r", encoding="utf-8") as f:
            task = json.load(f)
        row = evaluate_checkpoint(task)
        result_path = Path(args.worker_result_path)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(result_path, row)
        print(
            f"[WORKER-DONE] model {row['model_id']:03d}: status={row['status']}, "
            f"delay={row['delay_mean']:.4f}, throughput={row['throughput_mean']:.4f}",
            flush=True,
        )
        return

    apply_runtime_env(force_cpu=args.force_cpu)
    configure_torch_threads(int(args.worker_threads))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    variants = list(args.variants)
    algorithms = variant_algorithms(variants)
    is_single_variant = len(variants) == 1

    print(
        f"[ABLATION VALIDATION] variants={variants}, algorithms={algorithms}, "
        f"sync_slots={sync_slot_by_variant(args, variants)}, output={output_dir}",
        flush=True,
    )
    print("[INFO] Building fixed ablation validation plan...", flush=True)
    plan, plan_metadata = build_validation_plan(args)
    _, plan_payload = write_validation_plan(
        output_dir,
        "ablation_validation_plan.json",
        plan_metadata,
        plan,
        flush=True,
    )

    common_args = {
        key: value for key, value in vars(args).items()
        if key not in ("worker_task_config", "worker_result_path")
    }
    common_args["worker_tmp_dir"] = str(output_dir / "worker_tmp")
    tasks = []
    for variant in variants:
        checkpoints = discover_checkpoints(args, variant)
        if not checkpoints:
            print(f"[WARN] No {variant} checkpoints found in {args.checkpoint_dir}", flush=True)
        tasks.extend(
            {
                "variant": variant,
                "checkpoint": str(checkpoint),
                "args": common_args,
                "plan": plan,
                "sync_slot_ms": sync_slot_ms_for_variant(args, variant),
            }
            for checkpoint in checkpoints
        )
    rows = run_tasks(tasks, int(args.parallel_checkpoints)) if tasks else []
    variant_rank = {variant: idx for idx, variant in enumerate(variants)}
    rows = sorted(rows, key=lambda row: (variant_rank.get(row["variant"], 999), int(row["model_id"])))
    write_csv(output_dir / "validation_results_ablation.csv", rows, fieldnames=RESULT_FIELDS)
    if is_single_variant:
        write_csv(output_dir / f"validation_results_{algorithms[0]}.csv", rows, fieldnames=RESULT_FIELDS)
    else:
        for variant, algorithm in zip(variants, algorithms):
            variant_rows = [row for row in rows if row["variant"] == variant]
            write_csv(output_dir / f"validation_results_{algorithm}.csv", variant_rows, fieldnames=RESULT_FIELDS)

    selected = selected_checkpoint_payload(
        plan_metadata=plan_metadata,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=output_dir,
        selection_rule=DEFAULT_SELECTION_RULE,
        max_loss_rate=float(args.max_loss_rate),
    )
    for variant, algorithm in zip(variants, algorithms):
        variant_rows = [row for row in rows if row["variant"] == variant]
        best, selection_info = select_checkpoint_by_delay(variant_rows, max_loss_rate=args.max_loss_rate)
        selected["selection_results"][algorithm] = selection_info
        if best is None:
            print(f"[WARN] Could not select a valid checkpoint for {algorithm}.", flush=True)
            continue
        selected["selected_checkpoints"][algorithm] = selected_metric_checkpoint_record(
            best,
            selection_info=selection_info,
            variant=variant,
        )
        print(
            f"[SELECTED] {algorithm}: model {best['model_id']:03d}, "
            f"delay={best['delay_mean']:.4f}, loss={best['loss_rate_mean']:.4f}, "
            f"throughput={best['throughput_mean']:.4f}",
            flush=True,
        )

    if is_single_variant and selected["selected_checkpoints"]:
        variant = variants[0]
        algorithm = algorithms[0]
        helper_path = write_single_checkpoint_env_bat(
            output_dir / "use_selected_checkpoint.bat",
            env_var=VARIANT_CONFIG[variant]["env_var"],
            checkpoint=selected["selected_checkpoints"][algorithm]["checkpoint"],
            message="Selected ablation checkpoint has been set for this command prompt.",
        )
    else:
        helper_path = write_checkpoint_env_bat(
            output_dir / "use_selected_checkpoint.bat",
            selected["selected_checkpoints"],
            include_empty=False,
            message="Selected ablation checkpoints have been set for this command prompt.",
        )
    print(f"[OK] Saved helper bat: {helper_path}", flush=True)

    selected_path = output_dir / "selected_checkpoints_ablation.json"
    write_json(selected_path, selected)
    print(f"[OK] Saved selected checkpoints: {selected_path}", flush=True)
    selected_csv = write_selected_checkpoints_csv(
        output_dir / "selected_checkpoints_ablation.csv",
        selected["selected_checkpoints"],
    )
    print(f"[OK] Saved selected checkpoint CSV: {selected_csv}", flush=True)

    write_standard_outputs(
        output_dir,
        raw_rows=rows,
        summary_rows=rows,
        plan=plan_payload,
        metadata=args_metadata(
            args,
            experiment="ablation_validation",
            scenario=variants[0] if is_single_variant else "ablation_1x",
            extra={
                "variant": variants[0] if is_single_variant else "",
                "variants": variants,
                "algorithm": algorithms[0] if is_single_variant else "",
                "algorithms": algorithms,
                "sync_slot_ms": sync_slot_by_variant(args, variants)[variants[0]] if is_single_variant else float(args.sync_slot_ms),
                "sync_slot_ms_by_variant": sync_slot_by_variant(args, variants),
                "selection_policy": selected["metadata"]["selection_policy"],
                "selected_checkpoint": selected["selected_checkpoints"].get(algorithms[0], {}) if is_single_variant else {},
                "selected_checkpoints": selected["selected_checkpoints"],
            },
        ),
    )
    print("[OK] Saved standard validation outputs: raw_results.csv, summary.csv, plan.json, metadata.json", flush=True)


if __name__ == "__main__":
    main()
