"""Select checkpoints on scale-generalization validation sets."""

import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

from amg_routing.runtime import apply_runtime_env, build_child_env, resolve_g2g_fading, set_runtime_env_defaults

set_runtime_env_defaults(1)

import numpy as np
import torch

from amg_routing.algorithms.registry import PUBLIC_LEARNED_ALGORITHMS
from amg_routing.evaluation.rollout import (
    InMemoryLogger,
    make_agent,
    make_env,
    make_env_with_reference_channel,
    run_one_algorithm,
)
from amg_routing.evaluation.failures import exception_message
from amg_routing.episode_plan import episode_plan_arrays
from amg_routing.paper_defaults import PAPER_DEFAULT_CHECKPOINT_DIR
from amg_routing.parallel_defaults import DEFAULT_PARALLELISM, DEFAULT_WORKER_THREADS
from amg_routing.snapshots import (
    build_node_types,
    compute_shortest_paths,
    default_scaled_snapshot_path,
    geometry_norm_scale_value,
    source_destination_pools,
)
from amg_routing.seed import set_global_seed
from amg_routing.torch_utils import configure_torch_threads
from amg_routing.traffic import make_poisson_arrival_counts_from_args
from amg_routing.names import (
    AMG_RANDOM_ID,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
)
from amg_routing.results import args_metadata, write_csv, write_json, write_standard_outputs
from amg_routing.validation.checkpoints import discover_checkpoint_paths, model_id_from_path
from amg_routing.validation.checkpoint_outputs import (
    DEFAULT_SELECTION_RULE,
    select_checkpoint_by_delay,
    write_checkpoint_env_bat,
    write_selected_checkpoints_csv,
)
from amg_routing.validation.parallel import (
    annotate_worker_returncode,
    failed_validation_worker_result,
    launch_worker_subprocess,
    read_worker_result_json,
    run_worker_jobs,
    write_worker_task_item,
)
from amg_routing.validation.stats import safe_mean, safe_sem, safe_std, tail_metric_summary


ALG_CONFIG = {
    DQN_WO_MAC_RANDOM_ID: {"key": "dqn_wo_mac_random_id", "prefix": "model_dqn_wo_mac_random_id"},
    GAT_NO_PE_WO_MAC_RANDOM_ID: {"key": "gat_nope_wo_mac_random_id", "prefix": "model_gat_nope_wo_mac_random_id"},
    AMG_RANDOM_ID: {"key": "amg_random_id", "prefix": "model_amg_random_id"},
}
ALG_ALIASES = {
    DQN_WO_MAC_RANDOM_ID: DQN_WO_MAC_RANDOM_ID,
    "dqn_wo_mac_random_id": DQN_WO_MAC_RANDOM_ID,
    "dqn-wo-mac-random-id": DQN_WO_MAC_RANDOM_ID,
    "dqn_no_mac_random_id": DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID: GAT_NO_PE_WO_MAC_RANDOM_ID,
    "gat_nope_wo_mac_random_id": GAT_NO_PE_WO_MAC_RANDOM_ID,
    "gat_no_pe_wo_mac_random_id": GAT_NO_PE_WO_MAC_RANDOM_ID,
    "gat-wo-mac-random-id": GAT_NO_PE_WO_MAC_RANDOM_ID,
    AMG_RANDOM_ID: AMG_RANDOM_ID,
    "amg_random_id": AMG_RANDOM_ID,
    "amg-random-id": AMG_RANDOM_ID,
}
ALG_ORDER = list(PUBLIC_LEARNED_ALGORITHMS)


def discover_checkpoints(checkpoint_dir: Path, alg: str, model_ids=None, max_model_id=None):
    return discover_checkpoint_paths(
        checkpoint_dir=checkpoint_dir,
        prefix=ALG_CONFIG[alg]["prefix"],
        model_ids=model_ids,
        max_model_id=max_model_id,
        warn_label=alg,
        flush=True,
    )


def parse_algorithms(items):
    out = []
    for item in items:
        if item not in ALG_ALIASES:
            raise ValueError(f"Unknown algorithm {item!r}. Use one of: {', '.join(ALG_ORDER)}.")
        alg = ALG_ALIASES[item]
        if alg not in ALG_ORDER:
            raise ValueError(f"Algorithm {item!r} is not part of the public scale-validation registry. Use one of: {', '.join(ALG_ORDER)}.")
        if alg not in out:
            out.append(alg)
    return out


def parse_key_values(items):
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Expected key=value entry, got {item!r}")
        key, value = item.split("=", 1)
        out[str(int(key))] = value
    return out


def snapshot_path_for_scale(args, scale):
    key = str(int(scale))
    if key in args.snapshot_paths:
        return args.snapshot_paths[key]
    return default_scaled_snapshot_path(int(scale))


def get_snapshot_count(snapshot_path):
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


def geometry_norm_scale_for_scale(args, scale):
    return geometry_norm_scale_value(args.geometry_norm_scale, scale)


def endpoint_pool_size_arg(args):
    if args.endpoint_pool_size <= 0:
        return None
    return int(args.endpoint_pool_size)


def validate_scale_file(args, scale, path):
    if Path(path).exists():
        return
    if int(scale) == 1:
        raise FileNotFoundError(f"Missing 1x snapshot file: {path}")
    raise FileNotFoundError(
        f"Missing scale={scale}x snapshot file: {path}. "
        f"Generate it with: python scripts/generate.py scale --scales {int(scale)} --num-snapshots 5001"
    )


def build_scale_plan(args, scale):
    path = snapshot_path_for_scale(args, scale)
    validate_scale_file(args, scale, path)
    n_snapshots = get_snapshot_count(path)
    val_start = int(args.val_start)
    val_end = int(args.val_end) if int(args.val_end) > 0 else n_snapshots
    val_end = min(val_end, n_snapshots)
    if val_start < 0 or val_start >= val_end:
        raise ValueError(f"Invalid validation split for scale={scale}x: {val_start}:{val_end}, total={n_snapshots}")

    snapshots = np.load(path, allow_pickle=True)
    source_pool, destination_pool = source_destination_pools(
        int(scale),
        num_flows=int(args.num_flows),
        pool_size=endpoint_pool_size_arg(args),
        endpoint_mode=args.endpoint_mode,
    )

    plan_rng = np.random.RandomState(int(args.seed) + int(scale) * 10000)
    traffic_rng = np.random.RandomState(int(args.seed) + int(scale) * 10000 + 424242)
    norm_scale = geometry_norm_scale_for_scale(args, scale)

    plan = []
    attempts = 0
    start = time.time()
    last_print = start
    max_attempts = int(args.num_val) * int(args.max_plan_attempts_factor)

    while len(plan) < int(args.num_val):
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Could not build {args.num_val} reachable validation episodes for scale={scale}x "
                f"after {attempts} attempts."
            )

        global_idx = int(plan_rng.randint(val_start, val_end))
        source_nodes = plan_rng.choice(source_pool, int(args.num_flows), replace=False).astype(np.int32)
        destination_nodes = plan_rng.choice(destination_pool, int(args.num_flows), replace=False).astype(np.int32)
        initial_packet_counts, scheduled_packet_batches = make_poisson_arrival_counts_from_args(args, traffic_rng)

        snapshot = snapshots[global_idx]
        node_types = build_node_types(snapshot, args.num_satellites)
        set_global_seed(int(args.seed) + int(scale) * 1000000 + attempts + global_idx)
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
            continue

        episode_no = len(plan) + 1
        plan.append({
            "scale": int(scale),
            "scale_label": f"{int(scale)}x",
            "snapshot_path": path,
            "episode": int(episode_no),
            "global_snapshot_idx": int(global_idx),
            "source_nodes": [int(x) for x in source_nodes],
            "destination_nodes": [int(x) for x in destination_nodes],
            "initial_packet_counts": [int(x) for x in initial_packet_counts],
            "add_packets": scheduled_packet_batches.astype(int).tolist(),
            "episode_seed": int(args.seed + int(scale) * 1000000 + 100000 * episode_no + global_idx),
        })

        now = time.time()
        if (
            args.plan_progress_every > 0
            and (len(plan) % args.plan_progress_every == 0 or len(plan) == int(args.num_val))
        ) or now - last_print >= float(args.plan_progress_seconds):
            elapsed = now - start
            eta = elapsed / max(len(plan), 1) * max(int(args.num_val) - len(plan), 0)
            print(
                f"[PLAN scale={scale}x] accepted={len(plan)}/{args.num_val}, attempts={attempts}, "
                f"elapsed={elapsed/60:.1f} min, eta={eta/60:.1f} min",
                flush=True,
            )
            last_print = now

    return plan, {
        "scale": int(scale),
        "snapshot_path": path,
        "num_snapshots": int(n_snapshots),
        "val_start": int(val_start),
        "val_end": int(val_end),
        "num_val": int(len(plan)),
        "endpoint_mode": args.endpoint_mode,
        "endpoint_pool_size": endpoint_pool_size_arg(args),
        "source_pool_size": int(len(source_pool)),
        "destination_pool_size": int(len(destination_pool)),
            "geometry_norm_scale": float(norm_scale),
            "g2g_fading": bool(args.g2g_fading),
            "candidate_order_salt": "eval",
        }


def build_validation_plan(args):
    plan = []
    meta = []
    for scale in args.scales:
        scale_plan, scale_meta = build_scale_plan(args, int(scale))
        plan.extend(scale_plan)
        meta.append(scale_meta)
    return plan, meta


def summarize_episode_rows(rows, task):
    by_scale = {}
    for row in rows:
        by_scale.setdefault(int(row["scale"]), []).append(row)

    summary = []
    for scale, scale_rows in sorted(by_scale.items()):
        ok = [r for r in scale_rows if r.get("status") == "ok"]
        delays = [float(r["delay"]) for r in ok]
        throughputs = [float(r["throughput"]) for r in ok]
        losses = [float(r["loss_rate"]) for r in ok]
        tail_metrics = tail_metric_summary(delays, losses, throughputs)
        summary.append({
            "algorithm": task["alg"],
            "algorithm_key": ALG_CONFIG[task["alg"]]["key"],
            "model_id": int(task["model_id"]),
            "checkpoint": task["checkpoint"],
            "scale": int(scale),
            "scale_label": f"{int(scale)}x",
            "geometry_norm_scale": float(scale_rows[0].get("geometry_norm_scale", float("nan"))),
            "num_episodes": int(len(scale_rows)),
            "num_ok": int(len(ok)),
            "delay_mean": safe_mean(delays),
            "delay_std": safe_std(delays),
            "delay_sem": safe_sem(delays),
            "loss_rate_mean": safe_mean(losses),
            "loss_rate_std": safe_std(losses),
            "throughput_mean": safe_mean(throughputs),
            "throughput_std": safe_std(throughputs),
            "throughput_sem": safe_sem(throughputs),
            **tail_metrics,
            "status": "ok" if len(ok) == len(scale_rows) else ("partial" if len(ok) else "failed"),
        })
    return summary


def evaluate_checkpoint_worker(task):
    args = SimpleNamespace(**task["args"])
    alg = task["alg"]

    apply_runtime_env(force_cpu=args.force_cpu, num_threads=args.worker_threads)

    configure_torch_threads(int(args.worker_threads))

    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    agent = make_agent(alg, device, args.action_dim)
    agent.load(path=task["checkpoint"])
    agents = {alg: agent}

    runner_args = SimpleNamespace(
        max_step=args.max_step,
        add_interval_ms=args.add_interval_ms,
        batch_forward=getattr(args, "batch_forward", True),
    )
    snapshot_cache = {}
    detail_rows = []
    start = time.time()
    status = "ok"
    error = ""

    try:
        for ep_idx, rec in enumerate(task["plan"], 1):
            spath = rec["snapshot_path"]
            if spath not in snapshot_cache:
                snapshot_cache[spath] = np.load(spath, allow_pickle=True)
            snapshot = snapshot_cache[spath][int(rec["global_snapshot_idx"])]

            scale = int(rec["scale"])
            norm_scale = geometry_norm_scale_for_scale(args, scale)
            node_types = build_node_types(snapshot, args.num_satellites)
            source_nodes, destination_nodes, initial_packet_counts, scheduled_packet_batches = episode_plan_arrays(rec)

            row_status = "ok"
            row_error = ""
            delivered_count = 0
            latest = {"delay": float("nan"), "throughput": 0.0, "loss_rate": 1.0}

            try:
                set_global_seed(int(rec["episode_seed"]) + ALG_ORDER.index(alg))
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
                    row_status = "failed: no_shortest_path"
                else:
                    env = make_env_with_reference_channel(
                        snapshot,
                        args.action_dim,
                        node_types,
                        destination_nodes,
                        reference_env,
                        geometry_norm_scale=norm_scale,
                        sync_slot_ms=None,
                        g2g_fading=args.g2g_fading,
                    )
                    logger = InMemoryLogger(alg, args.max_step)
                    delivered_count, latest = run_one_algorithm(
                        alg,
                        env,
                        logger,
                        agents,
                        source_nodes,
                        initial_packet_counts,
                        scheduled_packet_batches,
                        paths,
                        runner_args,
                        args.action_dim,
                        jitter=None,
                    )
            except Exception as exc:
                row_status = "failed"
                row_error = exception_message(exc)

            detail_rows.append({
                "algorithm": alg,
                "algorithm_key": ALG_CONFIG[alg]["key"],
                "model_id": int(task["model_id"]),
                "checkpoint": task["checkpoint"],
                "scale": int(scale),
                "scale_label": rec["scale_label"],
                "geometry_norm_scale": float(norm_scale),
                "episode": int(rec["episode"]),
                "global_snapshot_idx": int(rec["global_snapshot_idx"]),
                "lambda_rate": float(args.lambda_rate),
                "delay": latest["delay"],
                "throughput": latest["throughput"],
                "loss_rate": latest["loss_rate"],
                "delivered_count": int(delivered_count),
                "status": row_status,
                "error": row_error,
            })

            if args.progress_every > 0 and (ep_idx % args.progress_every == 0 or ep_idx == len(task["plan"])):
                elapsed = time.time() - start
                eta = elapsed / max(ep_idx, 1) * max(len(task["plan"]) - ep_idx, 0)
                print(
                    f"[PROGRESS] {alg} model {task['model_id']:03d}: {ep_idx}/{len(task['plan'])}, "
                    f"elapsed={elapsed/60:.1f} min, eta={eta/60:.1f} min",
                    flush=True,
                )
    except Exception as exc:
        status = "failed"
        error = exception_message(exc)

    elapsed = time.time() - start
    summary_rows = summarize_episode_rows(detail_rows, task)
    return {
        "algorithm": alg,
        "algorithm_key": ALG_CONFIG[alg]["key"],
        "model_id": int(task["model_id"]),
        "checkpoint": task["checkpoint"],
        "elapsed_sec": float(elapsed),
        "status": status,
        "error": error,
        "detail_rows": detail_rows,
        "summary_rows": summary_rows,
    }


def checkpoint_worker_cli(task_path, output_path):
    if not task_path or not output_path:
        raise ValueError("--worker-task and --worker-output are required in checkpoint-worker mode.")
    with Path(task_path).open("r", encoding="utf-8") as f:
        task = json.load(f)
    result = evaluate_checkpoint_worker(task)
    result["worker_returncode"] = 0
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)


def read_worker_result(task, result_path, returncode):
    result_path = Path(result_path)
    if not result_path.exists():
        return failed_validation_worker_result(
            identity_fields={
                "algorithm": task["alg"],
                "algorithm_key": ALG_CONFIG[task["alg"]]["key"],
                "model_id": int(task["model_id"]),
                "checkpoint": task["checkpoint"],
            },
            error=f"checkpoint worker exited without writing result JSON, returncode={returncode}",
            returncode=returncode,
        )
    result = read_worker_result_json(result_path)
    return annotate_worker_returncode(
        result,
        returncode,
        ok_status_error=f"checkpoint worker returned nonzero exit code {returncode}",
    )


def start_checkpoint_subprocess(task, worker_dir, seq, total):
    worker_dir = Path(worker_dir)
    worker_dir.mkdir(parents=True, exist_ok=True)
    alg_key = ALG_CONFIG[task["alg"]]["key"]
    stem = f"{seq:04d}_{alg_key}_{int(task['model_id']):03d}"
    item = write_worker_task_item(
        task_dir=worker_dir,
        result_dir=worker_dir,
        stem=stem,
        task_filename=f"{stem}_task.json",
        result_filename=f"{stem}_result.json",
        task=task,
        seq=int(seq),
    )
    task_path = item["task_path"]
    result_path = item["result_path"]

    env = build_child_env(
        force_cpu=task["args"].get("force_cpu", False),
        num_threads=task["args"].get("worker_threads", 1),
    )

    print(f"[{seq}/{total}] Launching {task['alg']} model {int(task['model_id']):03d}", flush=True)
    proc = launch_worker_subprocess(
        script_path=Path(__file__).resolve(),
        task_path=task_path,
        result_path=result_path,
        child_env=env,
        worker_mode_flags=("--checkpoint-worker",),
        worker_task_arg="--worker-task",
        worker_result_arg="--worker-output",
        detach_stdin=False,
    )
    return {
        "proc": proc,
        "task": task,
        "seq": int(seq),
        "result_path": result_path,
    }


def run_tasks(tasks, parallel_checkpoints):
    max_parallel = max(1, int(parallel_checkpoints))
    worker_dir = Path(tasks[0]["args"]["output_dir"]) / "_checkpoint_workers" if tasks else Path("_checkpoint_workers")
    items = list(enumerate(tasks, 1))

    def launch(item):
        seq, task = item
        return start_checkpoint_subprocess(task, worker_dir, seq, len(tasks))

    def finish(job, returncode, completed_count):
        res = read_worker_result(job["task"], job["result_path"], returncode)
        print(f"[DONE {completed_count}/{len(tasks)}]", end=" ", flush=True)
        print_result_line(res)
        return res

    return run_worker_jobs(
        items=items,
        max_parallel=max_parallel,
        launch_item=launch,
        finish_job=finish,
        poll_seconds=1.0,
    )


def print_result_line(res):
    rows = [r for r in res.get("summary_rows", []) if r.get("status") == "ok"]
    if rows:
        avg_delay = safe_mean([float(r["delay_mean"]) for r in rows])
        avg_thr = safe_mean([float(r["throughput_mean"]) for r in rows])
        worst_loss = max(float(r["loss_rate_mean"]) for r in rows)
        msg = (
            f"{res['algorithm']} model {res['model_id']:03d}: status={res['status']}, "
            f"avg_delay={avg_delay:.4f}, avg_throughput={avg_thr:.4f}, "
            f"worst_loss={worst_loss:.4f}, time={res['elapsed_sec']/60:.2f} min"
        )
    else:
        msg = (
            f"{res['algorithm']} model {res['model_id']:03d}: status={res['status']}, "
            f"error={res.get('error', '')}"
        )
    print(msg, flush=True)


def is_ok_summary(row):
    try:
        return (
            row.get("status") == "ok"
            and int(row.get("num_ok", 0)) > 0
            and math.isfinite(float(row.get("delay_mean", float("nan"))))
            and math.isfinite(float(row.get("throughput_mean", float("nan"))))
            and float(row.get("throughput_mean", 0.0)) > 0
        )
    except (KeyError, TypeError, ValueError):
        return False


def aggregate_algorithm(args, alg, scale_rows):
    ok_rows = [r for r in scale_rows if is_ok_summary(r)]
    if not ok_rows:
        _, selection_info = select_checkpoint_by_delay([], max_loss_rate=args.max_loss_rate)
        return [], [], None, selection_info

    best_by_scale = {}
    for scale in sorted({int(r["scale"]) for r in scale_rows}):
        rows = [r for r in ok_rows if int(r["scale"]) == scale]
        if not rows:
            continue
        best_by_scale[scale] = {
            "delay": min(float(r["delay_mean"]) for r in rows),
            "throughput": max(float(r["throughput_mean"]) for r in rows),
        }

    scored_scale_rows = []
    for row in scale_rows:
        rr = dict(row)
        scale = int(rr["scale"])
        if is_ok_summary(rr) and scale in best_by_scale:
            best_delay = float(best_by_scale[scale]["delay"])
            best_thr = float(best_by_scale[scale]["throughput"])
            delay_ratio = float(rr["delay_mean"]) / best_delay if best_delay > 0 else float("nan")
            throughput_ratio = float(rr["throughput_mean"]) / best_thr if best_thr > 0 else float("nan")
            throughput_penalty = best_thr / float(rr["throughput_mean"]) if float(rr["throughput_mean"]) > 0 else float("nan")
            scale_score = (
                float(args.delay_score_weight) * delay_ratio
                + float(args.throughput_score_weight) * throughput_penalty
            )
            rr["delay_ratio_to_scale_best"] = delay_ratio
            rr["throughput_ratio_to_scale_best"] = throughput_ratio
            rr["throughput_penalty_to_scale_best"] = throughput_penalty
            rr["scale_score"] = scale_score
        else:
            rr["delay_ratio_to_scale_best"] = float("nan")
            rr["throughput_ratio_to_scale_best"] = float("nan")
            rr["throughput_penalty_to_scale_best"] = float("nan")
            rr["scale_score"] = float("nan")
        scored_scale_rows.append(rr)

    by_model = {}
    for row in scored_scale_rows:
        by_model.setdefault(int(row["model_id"]), []).append(row)

    model_rows = []
    expected_scales = set(int(x) for x in args.scales)
    for model_id, rows in sorted(by_model.items()):
        ok = [
            r for r in rows
            if is_ok_summary(r) and math.isfinite(float(r.get("scale_score", float("nan"))))
        ]
        ok_scales = set(int(r["scale"]) for r in ok)
        complete = ok_scales == expected_scales
        scores = np.asarray([float(r["scale_score"]) for r in ok], dtype=float)
        delay_ratios = np.asarray([float(r["delay_ratio_to_scale_best"]) for r in ok], dtype=float)
        thr_ratios = np.asarray([float(r["throughput_ratio_to_scale_best"]) for r in ok], dtype=float)
        losses = np.asarray([float(r["loss_rate_mean"]) for r in ok], dtype=float)
        delays = np.asarray([float(r["delay_mean"]) for r in ok], dtype=float)
        throughputs = np.asarray([float(r["throughput_mean"]) for r in ok], dtype=float)
        delay_p95s = np.asarray([float(r.get("delay_p95", r["delay_mean"])) for r in ok], dtype=float)
        delay_p99s = np.asarray([float(r.get("delay_p99", r["delay_mean"])) for r in ok], dtype=float)
        delay_cvar95s = np.asarray([float(r.get("delay_cvar95", r["delay_mean"])) for r in ok], dtype=float)
        loss_p95s = np.asarray([float(r.get("loss_rate_p95", r["loss_rate_mean"])) for r in ok], dtype=float)
        loss_p99s = np.asarray([float(r.get("loss_rate_p99", r["loss_rate_mean"])) for r in ok], dtype=float)
        loss_cvar95s = np.asarray([float(r.get("loss_rate_cvar95", r["loss_rate_mean"])) for r in ok], dtype=float)
        throughput_p01s = np.asarray([float(r.get("throughput_p01", r["throughput_mean"])) for r in ok], dtype=float)
        throughput_p05s = np.asarray([float(r.get("throughput_p05", r["throughput_mean"])) for r in ok], dtype=float)
        throughput_cvar05s = np.asarray([float(r.get("throughput_cvar05", r["throughput_mean"])) for r in ok], dtype=float)

        avg_score = float(np.nanmean(scores)) if len(scores) else float("nan")
        worst_score = float(np.nanmax(scores)) if len(scores) else float("nan")
        worst_thr_ratio = float(np.nanmin(thr_ratios)) if len(thr_ratios) else float("nan")
        throughput_floor_penalty = 0.0
        if math.isfinite(worst_thr_ratio) and float(args.throughput_floor_ratio) > 0:
            throughput_floor_penalty = (
                max(0.0, float(args.throughput_floor_ratio) - worst_thr_ratio)
                * float(args.throughput_floor_penalty_weight)
            )

        if math.isfinite(avg_score) and math.isfinite(worst_score):
            robust_score = (
                (1.0 - float(args.robustness_weight)) * avg_score
                + float(args.robustness_weight) * worst_score
                + throughput_floor_penalty
            )
        else:
            robust_score = float("nan")

        checkpoint = rows[0].get("checkpoint", "")
        delay_mean = float(np.nanmean(delays)) if len(delays) else float("nan")
        throughput_mean = float(np.nanmean(throughputs)) if len(throughputs) else float("nan")
        loss_rate_mean = float(np.nanmax(losses)) if len(losses) else float("nan")
        model_rows.append({
            "algorithm": alg,
            "algorithm_key": ALG_CONFIG[alg]["key"],
            "status": "ok" if complete else "incomplete",
            "model_id": int(model_id),
            "checkpoint": checkpoint,
            "complete_all_scales": bool(complete),
            "num_scales_ok": int(len(ok_scales)),
            "total_scales": int(len(expected_scales)),
            "scales_ok": " ".join(f"{int(s)}x" for s in sorted(ok_scales)),
            "pass_loss_all_scales": bool(complete and len(losses) and np.all(losses <= float(args.max_loss_rate))),
            "robust_selection_score": robust_score,
            "avg_scale_score": avg_score,
            "worst_scale_score": worst_score,
            "throughput_floor_penalty": throughput_floor_penalty,
            "avg_delay_ratio": float(np.nanmean(delay_ratios)) if len(delay_ratios) else float("nan"),
            "worst_delay_ratio": float(np.nanmax(delay_ratios)) if len(delay_ratios) else float("nan"),
            "avg_throughput_ratio": float(np.nanmean(thr_ratios)) if len(thr_ratios) else float("nan"),
            "worst_throughput_ratio": worst_thr_ratio,
            "avg_delay_mean": delay_mean,
            "worst_delay_mean": float(np.nanmax(delays)) if len(delays) else float("nan"),
            "avg_throughput_mean": throughput_mean,
            "worst_throughput_p01": float(np.nanmin(throughput_p01s)) if len(throughput_p01s) else float("nan"),
            "worst_throughput_p05": float(np.nanmin(throughput_p05s)) if len(throughput_p05s) else float("nan"),
            "worst_throughput_cvar05": float(np.nanmin(throughput_cvar05s)) if len(throughput_cvar05s) else float("nan"),
            "worst_delay_p95": float(np.nanmax(delay_p95s)) if len(delay_p95s) else float("nan"),
            "worst_delay_p99": float(np.nanmax(delay_p99s)) if len(delay_p99s) else float("nan"),
            "worst_delay_cvar95": float(np.nanmax(delay_cvar95s)) if len(delay_cvar95s) else float("nan"),
            "worst_loss_rate_p95": float(np.nanmax(loss_p95s)) if len(loss_p95s) else float("nan"),
            "worst_loss_rate_p99": float(np.nanmax(loss_p99s)) if len(loss_p99s) else float("nan"),
            "worst_loss_rate_cvar95": float(np.nanmax(loss_cvar95s)) if len(loss_cvar95s) else float("nan"),
            "avg_loss_rate": float(np.nanmean(losses)) if len(losses) else float("nan"),
            "worst_loss_rate": loss_rate_mean,
            "delay_mean": delay_mean,
            "throughput_mean": throughput_mean,
            "loss_rate_mean": loss_rate_mean,
        })

    best, selection_info = select_checkpoint_by_delay(model_rows, max_loss_rate=args.max_loss_rate)
    return scored_scale_rows, model_rows, best, selection_info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scales", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--snapshot-paths", nargs="*", default=[],
                        help="Optional overrides, e.g. 2=data/snapshots/sagin_scale_2x.npy")
    parser.add_argument("--checkpoint-dir", default=PAPER_DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--output-dir", default="results/validation/checkpoint_selection_scale_generalization")
    parser.add_argument("--val-start", type=int, default=4000)
    parser.add_argument("--val-end", type=int, default=4500)
    parser.add_argument("--num-val", type=int, default=100,
                        help="Number of reachable validation episodes per scale.")
    parser.add_argument("--lambda-rate", type=float, default=100.0)
    parser.add_argument("--initial-mode", choices=["fixed_mean", "poisson"], default="fixed_mean")
    parser.add_argument("--max-step", type=int, default=2000)
    parser.add_argument("--add-interval-ms", type=float, default=30.0)
    parser.add_argument("--add-rounds", type=int, default=5)
    parser.add_argument("--num-flows", type=int, default=6)
    parser.add_argument("--endpoint-mode", choices=["corner_block", "extreme"], default="corner_block")
    parser.add_argument("--endpoint-pool-size", type=int, default=0,
                        help="Use 0 for the full scale-dependent corner block. Set a positive value to subsample each endpoint pool.")
    parser.add_argument("--num-satellites", type=int, default=3)
    parser.add_argument("--action-dim", type=int, default=10)
    parser.add_argument("--geometry-norm-scale", default="auto",
                        help="Use auto for scale-aware normalization; use 1 for fixed 1x normalization.")
    parser.add_argument("--no-g2g-fading", action="store_true",
                        help="Disable fading and use deterministic ground-to-ground links.")
    parser.add_argument("--g2g-fading", action="store_true",
                        help="Enable random ground-to-ground NLOS fading. This is the default.")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--max-plan-attempts-factor", type=int, default=300)
    parser.add_argument("--plan-progress-every", type=int, default=20)
    parser.add_argument("--plan-progress-seconds", type=float, default=60.0)

    parser.add_argument("--algorithms", nargs="+", default=list(PUBLIC_LEARNED_ALGORITHMS))
    parser.add_argument("--model-ids", type=int, nargs="+", default=None)
    parser.add_argument("--max-model-id", type=int, default=None)
    parser.add_argument("--max-loss-rate", type=float, default=0.05)
    parser.add_argument("--delay-score-weight", type=float, default=0.5)
    parser.add_argument("--throughput-score-weight", type=float, default=0.5)
    parser.add_argument("--robustness-weight", type=float, default=0.3)
    parser.add_argument("--throughput-floor-ratio", type=float, default=0.85)
    parser.add_argument("--throughput-floor-penalty-weight", type=float, default=2.0)

    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--worker-threads", type=int, default=DEFAULT_WORKER_THREADS)
    parser.add_argument("--parallel-checkpoints", type=int, default=DEFAULT_PARALLELISM)
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument("--batch-forward", dest="batch_forward", action="store_true", default=True)
    parser.add_argument("--no-batch-forward", dest="batch_forward", action="store_false")
    parser.add_argument("--checkpoint-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-task", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.g2g_fading = resolve_g2g_fading(args.g2g_fading, args.no_g2g_fading)

    if args.checkpoint_worker:
        checkpoint_worker_cli(args.worker_task, args.worker_output)
        return

    args.snapshot_paths = parse_key_values(args.snapshot_paths)
    args.algorithms = parse_algorithms(args.algorithms)
    geometry_norm_scale_for_scale(args, 1)

    weight_sum = float(args.delay_score_weight) + float(args.throughput_score_weight)
    if weight_sum <= 0:
        raise ValueError("At least one of delay/throughput score weights must be positive.")
    args.delay_score_weight = float(args.delay_score_weight) / weight_sum
    args.throughput_score_weight = float(args.throughput_score_weight) / weight_sum

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Building fixed scale-validation plan...", flush=True)
    plan, plan_meta = build_validation_plan(args)
    plan_path = output_dir / "scale_validation_plan.json"
    plan_payload = {"args": vars(args), "scales": plan_meta, "plan": plan}
    write_json(plan_path, plan_payload)
    print(f"[OK] Saved validation plan: {plan_path}", flush=True)

    selected = {
        "metadata": {
            "selection_rule": DEFAULT_SELECTION_RULE,
            "selection_policy": {
                "selection_rule_key": "status_ok_loss_then_min_delay",
                "selection_rule": DEFAULT_SELECTION_RULE,
                "max_loss_rate": float(args.max_loss_rate),
                "delay_field": "delay_mean",
                "loss_field": "loss_rate_mean",
                "throughput_field": "throughput_mean",
            },
            "candidate_metrics_note": (
                "Scale score diagnostics remain in the candidate CSVs; selected checkpoints use "
                "the loss-filtered minimum average-delay rule."
            ),
            "scales": [int(x) for x in args.scales],
            "validation_split": [int(args.val_start), int(args.val_end)],
            "num_val_per_scale": int(args.num_val),
            "geometry_norm_scale": args.geometry_norm_scale,
            "g2g_fading": bool(args.g2g_fading),
            "candidate_order_salt": "eval",
            "delay_score_weight": float(args.delay_score_weight),
            "throughput_score_weight": float(args.throughput_score_weight),
            "robustness_weight": float(args.robustness_weight),
            "max_loss_rate": float(args.max_loss_rate),
            "endpoint_mode": args.endpoint_mode,
            "endpoint_pool_size": endpoint_pool_size_arg(args),
        },
        "selection_results": {},
        "selected_checkpoints": {},
    }

    all_detail_rows = []
    all_model_rows = []

    for alg in args.algorithms:
        ckpts = discover_checkpoints(
            Path(args.checkpoint_dir),
            alg,
            model_ids=args.model_ids,
            max_model_id=args.max_model_id,
        )
        if not ckpts:
            print(f"[WARN] No checkpoints found for {alg}; skipping.", flush=True)
            continue

        tasks = []
        for ckpt in ckpts:
            tasks.append({
                "alg": alg,
                "model_id": model_id_from_path(ckpt),
                "checkpoint": str(ckpt).replace("\\", "/"),
                "plan": plan,
                "args": vars(args),
            })

        print(f"\n[INFO] Evaluating {len(tasks)} checkpoint(s) for {alg}", flush=True)
        results = run_tasks(tasks, args.parallel_checkpoints)

        detail_rows = []
        scale_rows = []
        for res in results:
            detail_rows.extend(res.get("detail_rows", []))
            scale_rows.extend(res.get("summary_rows", []))

        alg_key = ALG_CONFIG[alg]["key"]
        detail_csv = output_dir / f"scale_validation_details_{alg_key}.csv"
        write_csv(detail_csv, detail_rows)
        print(f"[OK] Saved details: {detail_csv}", flush=True)

        scored_scale_rows, model_rows, best, selection_info = aggregate_algorithm(args, alg, scale_rows)
        all_detail_rows.extend(detail_rows)
        all_model_rows.extend(model_rows)
        scale_csv = output_dir / f"scale_validation_scale_summary_{alg_key}.csv"
        model_csv = output_dir / f"scale_validation_model_summary_{alg_key}.csv"
        write_csv(scale_csv, scored_scale_rows)
        write_csv(model_csv, model_rows)
        print(f"[OK] Saved scale summary: {scale_csv}", flush=True)
        print(f"[OK] Saved model summary: {model_csv}", flush=True)

        if best is None:
            selected["selection_results"][alg_key] = selection_info
            print(f"[WARN] No selectable checkpoint for {alg}", flush=True)
            continue

        selected["selection_results"][alg_key] = selection_info
        selected["selected_checkpoints"][alg_key] = {
            "algorithm": alg,
            "model_id": int(best["model_id"]),
            "checkpoint": best["checkpoint"],
            "selection_rule_key": selection_info.get("selection_rule_key"),
            "fallback_used": bool(selection_info.get("fallback_used", False)),
            "fallback_reason": selection_info.get("fallback_reason", ""),
            "status_ok_count": int(selection_info.get("status_ok_count", 0)),
            "loss_ok_count": int(selection_info.get("loss_ok_count", 0)),
            "selected_from_loss_filtered_pool": bool(selection_info.get("selected_from_loss_filtered_pool", False)),
            "complete_all_scales": bool(best["complete_all_scales"]),
            "pass_loss_all_scales": bool(best["pass_loss_all_scales"]),
            "robust_selection_score": best["robust_selection_score"],
            "avg_scale_score": best["avg_scale_score"],
            "worst_scale_score": best["worst_scale_score"],
            "avg_delay_ratio": best["avg_delay_ratio"],
            "worst_delay_ratio": best["worst_delay_ratio"],
            "avg_throughput_ratio": best["avg_throughput_ratio"],
            "worst_throughput_ratio": best["worst_throughput_ratio"],
            "avg_delay_mean": best["avg_delay_mean"],
            "worst_delay_mean": best["worst_delay_mean"],
            "avg_throughput_mean": best["avg_throughput_mean"],
            "worst_throughput_p01": best.get("worst_throughput_p01"),
            "worst_throughput_p05": best.get("worst_throughput_p05"),
            "worst_throughput_cvar05": best.get("worst_throughput_cvar05"),
            "worst_delay_p95": best.get("worst_delay_p95"),
            "worst_delay_p99": best.get("worst_delay_p99"),
            "worst_delay_cvar95": best.get("worst_delay_cvar95"),
            "avg_loss_rate": best["avg_loss_rate"],
            "worst_loss_rate": best["worst_loss_rate"],
            "worst_loss_rate_p95": best.get("worst_loss_rate_p95"),
            "worst_loss_rate_p99": best.get("worst_loss_rate_p99"),
            "worst_loss_rate_cvar95": best.get("worst_loss_rate_cvar95"),
        }
        print(
            f"[SELECTED] {alg}: model {best['model_id']:03d}, "
            f"robust_score={best['robust_selection_score']:.4f}, "
            f"avg_score={best['avg_scale_score']:.4f}, "
            f"worst_score={best['worst_scale_score']:.4f}, "
            f"avg_delay_ratio={best['avg_delay_ratio']:.4f}, "
            f"avg_throughput_ratio={best['avg_throughput_ratio']:.4f}, "
            f"worst_loss={best['worst_loss_rate']:.4f}",
            flush=True,
        )

    selected_path = output_dir / "selected_checkpoints_scale_generalization.json"
    write_json(selected_path, selected)
    print(f"\n[OK] Saved selected checkpoints: {selected_path}", flush=True)
    selected_csv = write_selected_checkpoints_csv(
        output_dir / "selected_checkpoints_scale_generalization.csv",
        selected["selected_checkpoints"],
    )
    print(f"[OK] Saved selected checkpoint CSV: {selected_csv}", flush=True)
    write_standard_outputs(
        output_dir,
        raw_rows=all_detail_rows,
        summary_rows=all_model_rows,
        plan=plan_payload,
        metadata=args_metadata(
            args,
            experiment="scale_validation",
            scenario="checkpoint_selection",
            extra={"selection_policy": selected["metadata"]["selection_policy"]},
        ),
    )
    print("[OK] Saved standard validation outputs: raw_results.csv, summary.csv, plan.json, metadata.json", flush=True)

    bat_path = output_dir / "use_selected_checkpoints.bat"
    write_checkpoint_env_bat(
        bat_path,
        selected["selected_checkpoints"],
        include_empty=False,
        message="Scale-generalization selected checkpoints have been set for this command prompt.",
        header_comment="Selected by AMG-Routing scale validation",
    )
    print(f"[OK] Saved environment helper: {bat_path}", flush=True)


if __name__ == "__main__":
    main()




