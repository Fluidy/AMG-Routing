"""Run and aggregate wide-area evaluation for multiple trained model IDs."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from amg_routing.algorithms.registry import PUBLIC_LEARNED_ALGORITHMS, PUBLIC_MAIN_ALGORITHMS
from amg_routing.evaluation.parallel import run_seed_subprocess_jobs
from amg_routing.model_config import checkpoint_prefix_for
from amg_routing.names import (
    AMG_RANDOM_ID,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    SHORTEST_PATH,
)
from amg_routing.results import args_metadata, read_csv, write_standard_outputs
from amg_routing.runtime import build_child_env


CHECKPOINT_FLAGS = {
    DQN_WO_MAC_RANDOM_ID: "--dqn-wo-mac-random-id-ckpt",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "--gat-nope-wo-mac-random-id-ckpt",
    AMG_RANDOM_ID: "--amg-random-id-ckpt",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-ids", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--results-dir", default="results/test/wide_area_600km")
    parser.add_argument("--train-results-dir", default="results/train/wide_area_600km")
    parser.add_argument(
        "--checkpoint-suffix",
        default="",
        help="Optional suffix after the three-digit model ID, e.g. _ep0300.",
    )
    parser.add_argument("--parallel-models", type=int, default=3)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--stop-on-failure", action="store_true")
    args, forwarded = parser.parse_known_args(argv)
    blocked = {
        "--results-dir",
        "--seed",
        "--algorithms",
        "--dqn-wo-mac-random-id-ckpt",
        "--gat-nope-wo-mac-random-id-ckpt",
        "--amg-random-id-ckpt",
        "--selected-checkpoints",
    }
    conflicts = [item for item in forwarded if item.split("=", 1)[0] in blocked]
    if conflicts:
        parser.error(f"These child arguments are managed by the multimodel wrapper: {conflicts}")
    if not args.model_ids or any(int(model_id) <= 0 for model_id in args.model_ids):
        parser.error("--model-ids must contain positive integers")
    args.forwarded = forwarded
    return args


def model_output_dir(args, model_id):
    return Path(args.results_dir) / f"model_{int(model_id):03d}"


def checkpoint_path(args, algorithm, model_id):
    return (
        Path(args.train_results_dir)
        / "checkpoints"
        / (
            f"{checkpoint_prefix_for(algorithm)}{int(model_id):03d}"
            f"{args.checkpoint_suffix}"
        )
    )


def build_model_command(args, model_id, *, include_shortest):
    algorithms = list(PUBLIC_LEARNED_ALGORITHMS)
    if include_shortest:
        algorithms = [SHORTEST_PATH, *algorithms]
    command = [
        args.python,
        "-m",
        "amg_routing.evaluation.wide_area",
        "--results-dir",
        model_output_dir(args, model_id),
        "--seed",
        str(int(args.seed)),
        "--force-cpu",
        "--algorithms",
        *algorithms,
        *args.forwarded,
    ]
    for algorithm in PUBLIC_LEARNED_ALGORITHMS:
        path = checkpoint_path(args, algorithm, model_id)
        if not path.exists():
            raise FileNotFoundError(f"Missing model {model_id} checkpoint: {path}")
        command.extend([CHECKPOINT_FLAGS[algorithm], str(path)])
    return command


def run_models(args):
    jobs = []
    first_model_id = int(args.model_ids[0])
    for model_id in args.model_ids:
        out_dir = model_output_dir(args, model_id)
        summary_path = out_dir / "summary.csv"
        if args.reuse_existing and summary_path.exists():
            print(f"[SKIP] model={model_id}: existing {summary_path}", flush=True)
            continue
        command = build_model_command(
            args,
            int(model_id),
            include_shortest=int(model_id) == first_model_id,
        )
        jobs.append(
            {
                "seed": int(model_id),
                "cmd": command,
                "out_dir": out_dir,
            }
        )
    if not jobs:
        return
    failures = run_seed_subprocess_jobs(
        seed_jobs=jobs,
        parallel_seeds=args.parallel_models,
        stop_on_failure=args.stop_on_failure,
        env=build_child_env(force_cpu=True, num_threads=1),
        print_command=True,
    )
    if failures:
        raise RuntimeError(f"Wide-area model evaluation failures: {failures}")


def _finite(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _aggregate_metric(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    sem = float(std / np.sqrt(len(values))) if len(values) > 1 else 0.0
    return float(np.mean(values)), std, sem


def _t_critical_95(num_samples):
    """Two-sided 95% Student-t critical value for the small model counts used here."""
    table = {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        6: 2.447,
        7: 2.365,
        8: 2.306,
        9: 2.262,
        10: 2.228,
        11: 2.201,
        12: 2.179,
        13: 2.160,
        14: 2.145,
        15: 2.131,
        16: 2.120,
        17: 2.110,
        18: 2.101,
        19: 2.093,
        20: 2.086,
        25: 2.060,
        30: 2.042,
    }
    degrees_freedom = max(1, int(num_samples) - 1)
    if degrees_freedom in table:
        return table[degrees_freedom]
    lower_keys = [key for key in table if key <= degrees_freedom]
    if degrees_freedom <= 30 and lower_keys:
        return table[max(lower_keys)]
    return 1.96


def aggregate_model_summaries(model_summary_rows):
    buckets = {}
    for row in model_summary_rows:
        key = (float(row["sweep_value"]), row["algorithm"])
        buckets.setdefault(key, []).append(row)

    output = []
    for (sweep_value, algorithm), rows in sorted(
        buckets.items(),
        key=lambda item: (item[0][0], list(PUBLIC_MAIN_ALGORITHMS).index(item[0][1])),
    ):
        first = rows[0]
        item = {
            "experiment": "wide_area_lambda_sweep_multimodel",
            "scenario": first["scenario"],
            "seed": int(first["seed"]),
            "scale": first.get("scale", 3),
            "scale_label": first.get("scale_label", "three_9km_domains_600km_span"),
            "sweep_parameter": "lambda_rate",
            "sweep_value": sweep_value,
            "algorithm": algorithm,
            "num_training_models": len(rows),
            "training_model_ids": " ".join(
                str(int(row["training_model_id"])) for row in rows
            ),
            "num_episodes": sum(int(float(row.get("num_episodes", 0))) for row in rows),
            "num_ok": sum(int(float(row.get("num_ok", 0))) for row in rows),
        }
        metric_bases = sorted(
            {
                key[:-5]
                for row in rows
                for key in row
                if key.endswith("_mean") and _finite(row.get(key)) is not None
            }
        )
        for metric in metric_bases:
            if len(rows) == 1:
                mean = float(rows[0][f"{metric}_mean"])
                std = float(rows[0].get(f"{metric}_std") or 0.0)
                sem = float(rows[0].get(f"{metric}_sem") or 0.0)
            else:
                mean, std, sem = _aggregate_metric(
                    [
                        float(row[f"{metric}_mean"])
                        for row in rows
                        if _finite(row.get(f"{metric}_mean")) is not None
                    ]
                )
            item[f"{metric}_mean"] = mean
            item[f"{metric}_std"] = std
            item[f"{metric}_sem"] = sem
            item[f"{metric}_ci95"] = (
                1.96 * sem
                if len(rows) == 1
                else _t_critical_95(len(rows)) * sem
            )
        output.append(item)
    return output


def aggregate(args):
    all_raw_rows = []
    model_summary_rows = []
    child_plans = {}
    missing = []
    for model_id in args.model_ids:
        out_dir = model_output_dir(args, model_id)
        raw_path = out_dir / "raw_results.csv"
        summary_path = out_dir / "summary.csv"
        plan_path = out_dir / "plan.json"
        if not raw_path.exists() or not summary_path.exists():
            missing.append(int(model_id))
            continue
        for row in read_csv(raw_path):
            row = dict(row)
            row["training_model_id"] = int(model_id)
            all_raw_rows.append(row)
        for row in read_csv(summary_path):
            row = dict(row)
            row["training_model_id"] = int(model_id)
            model_summary_rows.append(row)
        if plan_path.exists():
            with plan_path.open("r", encoding="utf-8") as handle:
                child_plans[str(int(model_id))] = json.load(handle)
    if missing:
        raise FileNotFoundError(f"Missing evaluation outputs for model IDs: {missing}")

    summary_rows = aggregate_model_summaries(model_summary_rows)
    metadata = args_metadata(
        args,
        experiment="wide_area_lambda_sweep_multimodel",
        scenario="wide_area_600km_three_domain_bent_pipe",
        extra={
            "model_ids": [int(model_id) for model_id in args.model_ids],
            "train_results_dir": str(args.train_results_dir),
            "aggregation_unit": (
                "training-model mean for learned methods; held-out episode for "
                "the single deterministic shortest-path run"
            ),
        },
    )
    written = write_standard_outputs(
        args.results_dir,
        raw_rows=all_raw_rows,
        summary_rows=summary_rows,
        plan={
            "model_ids": [int(model_id) for model_id in args.model_ids],
            "child_plans": child_plans,
        },
        metadata=metadata,
    )
    print(f"[DONE] wrote multimodel outputs: {written}", flush=True)


def main():
    args = parse_args()
    if not args.aggregate_only:
        run_models(args)
    aggregate(args)


if __name__ == "__main__":
    main()
