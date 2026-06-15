"""Unified checkpoint selection for the paper experiments.

The selector evaluates each checkpoint under four validation scenarios:

1. default topology with lambda=50,
2. default topology with lambda=250,
3. default topology with UAV count 3,
4. 3x topology.

It reuses the scenario validators and then combines their CSV summaries into
one selected checkpoint per algorithm.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

from amg_routing.cli_utils import PACKAGE_ROOT, PROJECT_ROOT
from amg_routing.paper_defaults import PAPER_DEFAULT_CHECKPOINT_DIR
from amg_routing.parallel_defaults import DEFAULT_PARALLELISM, DEFAULT_WORKER_THREADS
from amg_routing.results import args_metadata, read_csv as read_csv_file, write_csv, write_json, write_standard_outputs
from amg_routing.runtime import build_child_env, prepend_pythonpath, resolve_g2g_fading
from amg_routing.validation.checkpoint_outputs import (
    write_checkpoint_env_bat,
    write_selected_checkpoints_csv,
)

DEFAULT_SCORE_TOLERANCE = 0.003
UNIFIED_SELECTION_RULE_KEY = "risk_aware_score_tolerance_then_max_worst_throughput_cvar05"
SCENARIO_VALIDATIONS = [
    ("lambda50", 50.0, 4),
    ("lambda250", 250.0, 4),
    ("uav3", 100.0, 3),
]
SCALE_SCENARIO = "scale3"
VALIDATION_SCENARIOS = [name for name, _, _ in SCENARIO_VALIDATIONS] + [SCALE_SCENARIO]
UNIFIED_SELECTION_RULE = (
    "Evaluate lambda50, lambda250, uav3, and scale3. For each scenario, score = "
    "delay_weight*(delay/best_delay) + throughput_weight*(best_throughput/throughput). "
    "Consider only complete status=ok checkpoints, prefer checkpoints with loss_rate <= "
    "max_loss_rate in all scenarios, then find the best average unified_score. "
    "Among checkpoints within best_unified_score*(1+score_tolerance), choose the highest "
    "worst throughput_cvar05 across validation scenarios. If CVaR5 is unavailable, fall "
    "back to worst throughput_p05, then worst_throughput. "
    "If no complete status=ok checkpoint satisfies the loss constraint, fall back to all "
    "complete status=ok checkpoints before applying the same score-tolerance risk-aware rule. "
    "Ties use lower p95 loss, lower worst_loss, lower unified_score, lower worst_scenario_score, "
    "higher avg_throughput, lower avg_delay, then lower model id."
)

ALG_CONFIG = {
    "dqn_wo_mac_random_id": {
        "label": "DQN_wo_MAC_randomID",
        "scenario_csv": "validation_results_dqn_wo_mac_random_id.csv",
        "scale_csv": "scale_validation_model_summary_dqn_wo_mac_random_id.csv",
        "env": "AMG_DQN_WO_MAC_RANDOM_ID_CKPT",
    },
    "gat_nope_wo_mac_random_id": {
        "label": "GAT_noPE_wo_MAC_randomID",
        "scenario_csv": "validation_results_gat_nope_wo_mac_random_id.csv",
        "scale_csv": "scale_validation_model_summary_gat_nope_wo_mac_random_id.csv",
        "env": "AMG_GAT_NOPE_WO_MAC_RANDOM_ID_CKPT",
    },
    "amg_random_id": {
        "label": "AMG_randomID",
        "scenario_csv": "validation_results_amg_random_id.csv",
        "scale_csv": "scale_validation_model_summary_amg_random_id.csv",
        "env": "AMG_RANDOM_ID_CKPT",
    },
    "amg_wo_mac_random_id": {
        "label": "AMG_wo_MAC_randomID",
        "scenario_csv": "validation_results_amg_wo_mac_random_id.csv",
        "scale_csv": "scale_validation_model_summary_amg_wo_mac_random_id.csv",
        "env": "AMG_WO_MAC_RANDOM_ID_CKPT",
    },
    "amg_topology_only_random_id": {
        "label": "AMG_topology_only_randomID",
        "scenario_csv": "validation_results_amg_topology_only_random_id.csv",
        "scale_csv": "scale_validation_model_summary_amg_topology_only_random_id.csv",
        "env": "AMG_TOPOLOGY_ONLY_RANDOM_ID_CKPT",
    },
    "amg_sync_random_id": {
        "label": "AMG_sync_randomID",
        "scenario_csv": "validation_results_amg_sync_random_id.csv",
        "scale_csv": "scale_validation_model_summary_amg_sync_random_id.csv",
        "env": "AMG_SYNC_RANDOM_ID_CKPT",
    },
    "gat_nope_random_id": {
        "label": "GAT_noPE_randomID",
        "scenario_csv": "validation_results_gat_nope_random_id.csv",
        "scale_csv": "scale_validation_model_summary_gat_nope_random_id.csv",
        "env": "AMG_GAT_NOPE_RANDOM_ID_CKPT",
    },
}

DEFAULT_UNIFIED_ALGORITHMS = (
    "dqn_wo_mac_random_id",
    "amg_random_id",
    "gat_nope_wo_mac_random_id",
)


def parse_algorithms(items) -> tuple[str, ...]:
    if not items:
        return DEFAULT_UNIFIED_ALGORITHMS
    aliases = {
        "DQN_wo_MAC_randomID": "dqn_wo_mac_random_id",
        "dqn_wo_mac_random_id": "dqn_wo_mac_random_id",
        "dqn-wo-mac-random-id": "dqn_wo_mac_random_id",
        "GAT_noPE_wo_MAC_randomID": "gat_nope_wo_mac_random_id",
        "gat_nope_wo_mac_random_id": "gat_nope_wo_mac_random_id",
        "gat-wo-mac-random-id": "gat_nope_wo_mac_random_id",
        "AMG_randomID": "amg_random_id",
        "amg_random_id": "amg_random_id",
        "amg-random-id": "amg_random_id",
        "AMG_wo_MAC_randomID": "amg_wo_mac_random_id",
        "amg_wo_mac_random_id": "amg_wo_mac_random_id",
        "wo-mac-random-id": "amg_wo_mac_random_id",
        "AMG_topology_only_randomID": "amg_topology_only_random_id",
        "amg_topology_only_random_id": "amg_topology_only_random_id",
        "topology-only-random-id": "amg_topology_only_random_id",
        "AMG_sync_randomID": "amg_sync_random_id",
        "amg_sync_random_id": "amg_sync_random_id",
        "sync-random-id": "amg_sync_random_id",
        "GAT_noPE_randomID": "gat_nope_random_id",
        "gat_nope_random_id": "gat_nope_random_id",
        "gat-random-id": "gat_nope_random_id",
    }
    parsed = []
    for item in items:
        key = aliases.get(str(item), str(item).lower())
        if key not in ALG_CONFIG:
            choices = ", ".join(DEFAULT_UNIFIED_ALGORITHMS)
            raise ValueError(f"Unknown algorithm {item!r}; choose from {choices}")
        if key not in DEFAULT_UNIFIED_ALGORITHMS:
            choices = ", ".join(DEFAULT_UNIFIED_ALGORITHMS)
            raise ValueError(f"Algorithm {item!r} is not part of the public unified selector registry; choose from {choices}")
        if key not in parsed:
            parsed.append(key)
    return tuple(parsed)


def as_float(value, default=float("nan")):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "y")


def as_int(value, default=10**9) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def read_optional_csv(path: Path) -> list[dict]:
    if not path.exists():
        print(f"[WARN] Missing summary CSV, treating as empty: {path}", flush=True)
        return []
    return read_csv_file(path)


def run_command(cmd: list[str], dry_run: bool) -> None:
    print("[CMD] " + " ".join(str(x) for x in cmd), flush=True)
    if dry_run:
        return
    env = build_child_env(unbuffered=False, encoding=None, kmp_duplicate_lib_ok=False)
    prepend_pythonpath(env, PACKAGE_ROOT)
    subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, check=True)


def add_checkpoint_args(cmd: list[str], args) -> None:
    if args.model_ids:
        cmd.extend(["--model-ids"] + [str(x) for x in args.model_ids])
    if args.max_model_id is not None:
        cmd.extend(["--max-model-id", str(args.max_model_id)])


def add_common_validation_args(cmd: list[str], args) -> None:
    cmd.extend([
        "--checkpoint-dir", args.checkpoint_dir,
        "--algorithms", *args.algorithms,
        "--val-start", str(args.val_start),
        "--val-end", str(args.val_end),
        "--num-val", str(args.num_val),
        "--seed", str(args.seed),
        "--max-step", str(args.max_step),
        "--add-interval-ms", str(args.add_interval_ms),
        "--add-rounds", str(args.add_rounds),
        "--initial-mode", args.initial_mode,
        "--parallel-checkpoints", str(args.parallel_checkpoints),
        "--worker-threads", str(args.worker_threads),
        "--progress-every", str(args.progress_every),
        "--max-loss-rate", str(args.max_loss_rate),
    ])
    if args.force_cpu:
        cmd.append("--force-cpu")
    if args.g2g_fading and not args.no_g2g_fading:
        cmd.append("--g2g-fading")
    else:
        cmd.append("--no-g2g-fading")
    if not args.batch_forward:
        cmd.append("--no-batch-forward")
    add_checkpoint_args(cmd, args)


def run_validation_scenarios(args) -> None:
    output_dir = Path(args.output_dir)

    for name, lambda_rate, uav_count in SCENARIO_VALIDATIONS:
        cmd = [
            args.python,
            "-m",
            "amg_routing.validation.scenario",
            "--output-dir", str(output_dir / name),
            "--lambda-rate", str(lambda_rate),
            "--uav-count", str(uav_count),
            "--val-sampling", args.scenario_val_sampling,
            "--repeats-per-snapshot", str(args.repeats_per_snapshot),
        ]
        add_common_validation_args(cmd, args)
        run_command(cmd, args.dry_run)

    scale_cmd = [
        args.python,
        "-m",
        "amg_routing.validation.scale",
        "--output-dir", str(output_dir / SCALE_SCENARIO),
        "--scales", "3",
        "--lambda-rate", "100",
        "--geometry-norm-scale", "auto",
        "--delay-score-weight", str(args.delay_score_weight),
        "--throughput-score-weight", str(args.throughput_score_weight),
        "--robustness-weight", "0",
    ]
    add_common_validation_args(scale_cmd, args)
    run_command(scale_cmd, args.dry_run)


def load_metric_rows(output_dir: Path, alg_key: str) -> dict[str, dict[int, dict]]:
    config = ALG_CONFIG[alg_key]
    scenarios = {}

    for scenario, _, _ in SCENARIO_VALIDATIONS:
        rows = read_optional_csv(output_dir / scenario / config["scenario_csv"])
        scenarios[scenario] = {
            int(r["model_id"]): {
                "scenario": scenario,
                "model_id": int(r["model_id"]),
                "checkpoint": r.get("checkpoint", ""),
                "delay": as_float(r.get("delay_mean")),
                "throughput": as_float(r.get("throughput_mean")),
                "loss": as_float(r.get("loss_rate_mean")),
                "delay_p95": as_float(r.get("delay_p95"), as_float(r.get("delay_mean"))),
                "delay_p99": as_float(r.get("delay_p99"), as_float(r.get("delay_mean"))),
                "delay_cvar95": as_float(r.get("delay_cvar95"), as_float(r.get("delay_mean"))),
                "loss_rate_p95": as_float(r.get("loss_rate_p95"), as_float(r.get("loss_rate_mean"))),
                "loss_rate_p99": as_float(r.get("loss_rate_p99"), as_float(r.get("loss_rate_mean"))),
                "loss_rate_cvar95": as_float(r.get("loss_rate_cvar95"), as_float(r.get("loss_rate_mean"))),
                "throughput_p01": as_float(r.get("throughput_p01"), as_float(r.get("throughput_mean"))),
                "throughput_p05": as_float(r.get("throughput_p05"), as_float(r.get("throughput_mean"))),
                "throughput_cvar05": as_float(r.get("throughput_cvar05"), as_float(r.get("throughput_mean"))),
                "status": r.get("status", ""),
            }
            for r in rows
            if r.get("status") == "ok" and math.isfinite(as_float(r.get("delay_mean")))
        }

    rows = read_optional_csv(output_dir / SCALE_SCENARIO / config["scale_csv"])
    scenarios[SCALE_SCENARIO] = {
        int(r["model_id"]): {
            "scenario": SCALE_SCENARIO,
            "model_id": int(r["model_id"]),
            "checkpoint": r.get("checkpoint", ""),
            "delay": as_float(r.get("avg_delay_mean")),
            "throughput": as_float(r.get("avg_throughput_mean")),
            "loss": as_float(r.get("worst_loss_rate")),
            "delay_p95": as_float(r.get("worst_delay_p95"), as_float(r.get("avg_delay_mean"))),
            "delay_p99": as_float(r.get("worst_delay_p99"), as_float(r.get("avg_delay_mean"))),
            "delay_cvar95": as_float(r.get("worst_delay_cvar95"), as_float(r.get("avg_delay_mean"))),
            "loss_rate_p95": as_float(r.get("worst_loss_rate_p95"), as_float(r.get("worst_loss_rate"))),
            "loss_rate_p99": as_float(r.get("worst_loss_rate_p99"), as_float(r.get("worst_loss_rate"))),
            "loss_rate_cvar95": as_float(r.get("worst_loss_rate_cvar95"), as_float(r.get("worst_loss_rate"))),
            "throughput_p01": as_float(r.get("worst_throughput_p01"), as_float(r.get("avg_throughput_mean"))),
            "throughput_p05": as_float(r.get("worst_throughput_p05"), as_float(r.get("avg_throughput_mean"))),
            "throughput_cvar05": as_float(r.get("worst_throughput_cvar05"), as_float(r.get("avg_throughput_mean"))),
            "status": "ok" if as_bool(r.get("complete_all_scales")) else "incomplete",
        }
        for r in rows
        if as_bool(r.get("complete_all_scales")) and math.isfinite(as_float(r.get("avg_delay_mean")))
    }
    return scenarios


def tail_throughput_value(row: dict) -> float:
    for key in ("worst_throughput_cvar05", "worst_throughput_p05", "worst_throughput"):
        value = as_float(row.get(key))
        if math.isfinite(value):
            return value
    return float("nan")


def tail_loss_value(row: dict) -> float:
    for key in ("worst_loss_rate_p95", "worst_loss_rate_cvar95", "worst_loss"):
        value = as_float(row.get(key))
        if math.isfinite(value):
            return value
    return float("inf")


def risk_sort_key(row: dict) -> tuple[float, ...]:
    avg_throughput = as_float(row.get("avg_throughput"))
    tail_throughput = tail_throughput_value(row)
    return (
        -tail_throughput if math.isfinite(tail_throughput) else float("inf"),
        tail_loss_value(row),
        as_float(row.get("worst_loss")),
        as_float(row.get("unified_score")),
        as_float(row.get("worst_scenario_score")),
        -avg_throughput if math.isfinite(avg_throughput) else float("inf"),
        as_float(row.get("avg_delay")),
        as_int(row.get("model_id")),
    )


def select_by_risk_aware_unified_score(
    rows: list[dict],
    max_loss_rate: float,
    score_tolerance: float,
) -> tuple[dict | None, dict]:
    """Select by unified-score tolerance, then by tail-throughput robustness."""
    status_ok_rows = [
        row for row in rows
        if row.get("status") == "ok" and math.isfinite(as_float(row.get("unified_score")))
    ]
    loss_ok_rows = [
        row for row in status_ok_rows
        if bool(row.get("pass_loss_all_scenarios"))
    ]
    fallback_used = bool(status_ok_rows) and not bool(loss_ok_rows)
    pool = loss_ok_rows if loss_ok_rows else status_ok_rows
    info = {
        "selection_rule_key": UNIFIED_SELECTION_RULE_KEY,
        "selection_rule": UNIFIED_SELECTION_RULE,
        "max_loss_rate": float(max_loss_rate),
        "score_tolerance": float(score_tolerance),
        "status_ok_count": int(len(status_ok_rows)),
        "loss_ok_count": int(len(loss_ok_rows)),
        "fallback_used": bool(fallback_used),
        "fallback_reason": (
            "no_complete_status_ok_checkpoint_satisfies_max_loss_rate"
            if fallback_used else ""
        ),
        "score_field": "unified_score",
        "risk_field": "worst_throughput_cvar05",
        "risk_fallback_fields": ["worst_throughput_p05", "worst_throughput"],
    }
    if not pool:
        info["selected_from_loss_filtered_pool"] = False
        return None, info

    best_score = min(as_float(row.get("unified_score")) for row in pool)
    score_limit = best_score * (1.0 + float(score_tolerance))
    near_score_pool = [
        row for row in pool
        if as_float(row.get("unified_score")) <= score_limit
    ]
    best = sorted(near_score_pool, key=risk_sort_key)[0]
    info.update({
        "selected_from_loss_filtered_pool": bool(best in loss_ok_rows),
        "best_unified_score": float(best_score),
        "score_limit": float(score_limit),
        "near_score_count": int(len(near_score_pool)),
        "selected_model_id": int(best["model_id"]),
        "selected_unified_score": float(best["unified_score"]),
        "selected_worst_scenario_score": float(best["worst_scenario_score"]),
        "selected_worst_loss": float(best["worst_loss"]),
        "selected_worst_throughput": as_float(best.get("worst_throughput")),
        "selected_worst_throughput_p05": as_float(best.get("worst_throughput_p05")),
        "selected_worst_throughput_cvar05": as_float(best.get("worst_throughput_cvar05")),
        "selected_worst_loss_rate_p95": as_float(best.get("worst_loss_rate_p95")),
    })
    return best, info


def score_algorithm(args, alg_key: str) -> tuple[list[dict], dict | None, dict]:
    scenarios = load_metric_rows(Path(args.output_dir), alg_key)
    scenario_names = VALIDATION_SCENARIOS
    complete_models = set(scenarios[scenario_names[0]].keys())
    for name in scenario_names[1:]:
        complete_models &= set(scenarios[name].keys())

    rows = []
    best_delay = {}
    best_throughput = {}
    for name in scenario_names:
        values = scenarios[name].values()
        delays = [r["delay"] for r in values if math.isfinite(r["delay"]) and r["delay"] > 0]
        throughputs = [r["throughput"] for r in values if math.isfinite(r["throughput"]) and r["throughput"] > 0]
        best_delay[name] = min(delays) if delays else float("nan")
        best_throughput[name] = max(throughputs) if throughputs else float("nan")

    for model_id in sorted(complete_models):
        scenario_scores = []
        losses = []
        delays = []
        throughputs = []
        delay_p95s = []
        delay_p99s = []
        delay_cvar95s = []
        loss_p95s = []
        loss_p99s = []
        loss_cvar95s = []
        throughput_p01s = []
        throughput_p05s = []
        throughput_cvar05s = []
        checkpoint = ""
        for name in scenario_names:
            item = scenarios[name][model_id]
            checkpoint = checkpoint or item["checkpoint"]
            delay = item["delay"]
            throughput = item["throughput"]
            losses.append(item["loss"])
            delays.append(delay)
            throughputs.append(throughput)
            delay_p95s.append(item["delay_p95"])
            delay_p99s.append(item["delay_p99"])
            delay_cvar95s.append(item["delay_cvar95"])
            loss_p95s.append(item["loss_rate_p95"])
            loss_p99s.append(item["loss_rate_p99"])
            loss_cvar95s.append(item["loss_rate_cvar95"])
            throughput_p01s.append(item["throughput_p01"])
            throughput_p05s.append(item["throughput_p05"])
            throughput_cvar05s.append(item["throughput_cvar05"])

            delay_ratio = delay / best_delay[name] if best_delay[name] > 0 else float("inf")
            throughput_penalty = best_throughput[name] / throughput if throughput > 0 else float("inf")
            score = (
                float(args.delay_score_weight) * delay_ratio
                + float(args.throughput_score_weight) * throughput_penalty
            )
            scenario_scores.append(score)

        row = {
            "algorithm": ALG_CONFIG[alg_key]["label"],
            "algorithm_key": alg_key,
            "status": "ok",
            "model_id": model_id,
            "checkpoint": checkpoint,
            "complete_all_scenarios": True,
            "pass_loss_all_scenarios": all(loss <= float(args.max_loss_rate) for loss in losses),
            "unified_score": sum(scenario_scores) / len(scenario_scores),
            "worst_scenario_score": max(scenario_scores),
            "avg_delay": sum(delays) / len(delays),
            "worst_delay": max(delays),
            "avg_throughput": sum(throughputs) / len(throughputs),
            "worst_throughput": min(throughputs),
            "worst_throughput_p01": min(throughput_p01s),
            "worst_throughput_p05": min(throughput_p05s),
            "worst_throughput_cvar05": min(throughput_cvar05s),
            "avg_loss": sum(losses) / len(losses),
            "worst_loss": max(losses),
            "worst_loss_rate_p95": max(loss_p95s),
            "worst_loss_rate_p99": max(loss_p99s),
            "worst_loss_rate_cvar95": max(loss_cvar95s),
            "worst_delay_p95": max(delay_p95s),
            "worst_delay_p99": max(delay_p99s),
            "worst_delay_cvar95": max(delay_cvar95s),
            "delay_mean": sum(delays) / len(delays),
            "throughput_mean": sum(throughputs) / len(throughputs),
            "loss_rate_mean": max(losses),
        }
        for name in scenario_names:
            row[f"{name}_delay"] = scenarios[name][model_id]["delay"]
            row[f"{name}_throughput"] = scenarios[name][model_id]["throughput"]
            row[f"{name}_loss"] = scenarios[name][model_id]["loss"]
            row[f"{name}_throughput_p05"] = scenarios[name][model_id]["throughput_p05"]
            row[f"{name}_throughput_cvar05"] = scenarios[name][model_id]["throughput_cvar05"]
            row[f"{name}_loss_rate_p95"] = scenarios[name][model_id]["loss_rate_p95"]
            row[f"{name}_delay_p95"] = scenarios[name][model_id]["delay_p95"]
        rows.append(row)

    if not rows:
        _, selection_info = select_by_risk_aware_unified_score(
            rows,
            args.max_loss_rate,
            args.score_tolerance,
        )
        return rows, None, selection_info

    best, selection_info = select_by_risk_aware_unified_score(
        rows,
        args.max_loss_rate,
        args.score_tolerance,
    )
    return rows, best, selection_info


def aggregate(args) -> None:
    output_dir = Path(args.output_dir)
    selected = {
        "metadata": {
            "selection_rule": UNIFIED_SELECTION_RULE,
            "selection_policy": {
                "selection_rule_key": UNIFIED_SELECTION_RULE_KEY,
                "selection_rule": UNIFIED_SELECTION_RULE,
                "max_loss_rate": float(args.max_loss_rate),
                "score_tolerance": float(args.score_tolerance),
                "score_field": "unified_score",
                "risk_field": "worst_throughput_cvar05",
                "risk_fallback_fields": ["worst_throughput_p05", "worst_throughput"],
            },
            "checkpoint_dir": args.checkpoint_dir,
            "output_dir": args.output_dir,
            "algorithms": list(args.algorithms),
            "validation_scenarios": VALIDATION_SCENARIOS,
            "candidate_metrics_note": (
                "Candidate CSVs include per-scenario delay, throughput, loss, and unified-score diagnostics. "
                "Selected checkpoints use the loss-filtered score-tolerance risk-aware unified rule."
            ),
            "delay_score_weight": float(args.delay_score_weight),
            "throughput_score_weight": float(args.throughput_score_weight),
            "max_loss_rate": float(args.max_loss_rate),
            "score_tolerance": float(args.score_tolerance),
            "candidate_order_salt": "eval",
        },
        "selection_results": {},
        "selected_checkpoints": {},
    }

    all_rows = []

    for alg_key in args.algorithms:
        rows, best, selection_info = score_algorithm(args, alg_key)
        selected["selection_results"][alg_key] = selection_info
        all_rows.extend(rows)
        summary_csv = output_dir / f"unified_validation_model_summary_{alg_key}.csv"
        write_csv(summary_csv, rows)
        print(f"[OK] Saved {summary_csv}", flush=True)

        if best is None:
            print(f"[WARN] No complete unified validation rows for {alg_key}", flush=True)
            continue

        selected["selected_checkpoints"][alg_key] = {
            "algorithm": ALG_CONFIG[alg_key]["label"],
            "model_id": int(best["model_id"]),
            "checkpoint": best["checkpoint"],
            "selection_rule_key": selection_info.get("selection_rule_key"),
            "fallback_used": bool(selection_info.get("fallback_used", False)),
            "fallback_reason": selection_info.get("fallback_reason", ""),
            "status_ok_count": int(selection_info.get("status_ok_count", 0)),
            "loss_ok_count": int(selection_info.get("loss_ok_count", 0)),
            "near_score_count": int(selection_info.get("near_score_count", 0)),
            "selected_from_loss_filtered_pool": bool(selection_info.get("selected_from_loss_filtered_pool", False)),
            "score_tolerance": float(selection_info.get("score_tolerance", args.score_tolerance)),
            "best_unified_score": selection_info.get("best_unified_score"),
            "score_limit": selection_info.get("score_limit"),
            "unified_score": best["unified_score"],
            "worst_scenario_score": best["worst_scenario_score"],
            "pass_loss_all_scenarios": bool(best["pass_loss_all_scenarios"]),
            "avg_delay": best["avg_delay"],
            "avg_throughput": best["avg_throughput"],
            "avg_loss": best["avg_loss"],
            "worst_throughput": best["worst_throughput"],
            "worst_throughput_p05": best.get("worst_throughput_p05"),
            "worst_throughput_cvar05": best.get("worst_throughput_cvar05"),
            "worst_loss": best["worst_loss"],
            "worst_loss_rate_p95": best.get("worst_loss_rate_p95"),
            "worst_delay_p95": best.get("worst_delay_p95"),
        }
        print(
            f"[SELECTED] {ALG_CONFIG[alg_key]['label']}: model {best['model_id']:03d}, "
            f"score={best['unified_score']:.4f}, avg_throughput={best['avg_throughput']:.4f}, "
            f"worst_throughput_cvar05={best.get('worst_throughput_cvar05', float('nan')):.4f}, "
            f"worst_loss={best['worst_loss']:.6f}",
            flush=True,
        )

    selected_path = output_dir / "selected_checkpoints_unified.json"
    write_json(selected_path, selected)
    print(f"[OK] Saved {selected_path}", flush=True)
    selected_csv = write_selected_checkpoints_csv(
        output_dir / "selected_checkpoints_unified.csv",
        selected["selected_checkpoints"],
    )
    print(f"[OK] Saved selected checkpoint CSV: {selected_csv}", flush=True)
    write_standard_outputs(
        output_dir,
        raw_rows=all_rows,
        summary_rows=all_rows,
        plan=selected,
        metadata=args_metadata(
            args,
            experiment="unified_validation",
            scenario="checkpoint_selection",
            extra={"selection_policy": selected["metadata"]["selection_policy"]},
        ),
    )
    print("[OK] Saved standard validation outputs: raw_results.csv, summary.csv, plan.json, metadata.json", flush=True)

    bat_path = output_dir / "use_selected_checkpoints.bat"
    write_checkpoint_env_bat(
        bat_path,
        selected["selected_checkpoints"],
        env_by_key={alg_key: ALG_CONFIG[alg_key]["env"] for alg_key in args.algorithms},
        message="Unified paper checkpoints have been set for this command prompt.",
    )
    print(f"[OK] Saved {bat_path}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default=PAPER_DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--output-dir", default="results/validation/unified")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--val-start", type=int, default=4000)
    parser.add_argument("--val-end", type=int, default=4500)
    parser.add_argument("--num-val", type=int, default=100)
    parser.add_argument("--scenario-val-sampling", choices=["random", "all"], default="random")
    parser.add_argument("--repeats-per-snapshot", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--max-step", type=int, default=2000)
    parser.add_argument("--add-interval-ms", type=float, default=30.0)
    parser.add_argument("--add-rounds", type=int, default=5)
    parser.add_argument("--initial-mode", choices=["fixed_mean", "poisson"], default="poisson")
    parser.add_argument("--parallel-checkpoints", type=int, default=DEFAULT_PARALLELISM)
    parser.add_argument("--worker-threads", type=int, default=DEFAULT_WORKER_THREADS)
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument("--max-loss-rate", type=float, default=0.05)
    parser.add_argument(
        "--score-tolerance",
        type=float,
        default=DEFAULT_SCORE_TOLERANCE,
        help=(
            "Risk-aware selection tolerance around the best unified_score. "
            "Default 0.003 keeps checkpoints within 0.3%% of the best score."
        ),
    )
    parser.add_argument("--delay-score-weight", type=float, default=0.5)
    parser.add_argument("--throughput-score-weight", type=float, default=0.5)
    parser.add_argument("--algorithms", nargs="+", default=None,
                        help="Algorithms to validate. Default: all unified selector algorithms.")
    parser.add_argument("--model-ids", type=int, nargs="+", default=None)
    parser.add_argument("--max-model-id", type=int, default=None)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--no-g2g-fading", action="store_true",
                        help="Disable fading and use deterministic ground-to-ground links.")
    parser.add_argument("--g2g-fading", action="store_true",
                        help="Enable random ground-to-ground NLOS fading. This is the default.")
    parser.add_argument("--batch-forward", dest="batch_forward", action="store_true", default=True)
    parser.add_argument("--no-batch-forward", dest="batch_forward", action="store_false")
    parser.add_argument("--skip-run", action="store_true", help="Only aggregate existing scenario CSV files.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running validators.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.g2g_fading = resolve_g2g_fading(args.g2g_fading, args.no_g2g_fading)
    args.algorithms = parse_algorithms(args.algorithms)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    weight_sum = float(args.delay_score_weight) + float(args.throughput_score_weight)
    if weight_sum <= 0:
        raise ValueError("At least one score weight must be positive.")
    if float(args.score_tolerance) < 0:
        raise ValueError("--score-tolerance must be non-negative.")
    args.delay_score_weight = float(args.delay_score_weight) / weight_sum
    args.throughput_score_weight = float(args.throughput_score_weight) / weight_sum

    if not args.skip_run:
        run_validation_scenarios(args)
    if not args.dry_run:
        aggregate(args)


if __name__ == "__main__":
    main()
