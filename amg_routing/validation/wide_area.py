"""Validate and select wide-area checkpoints on stratified held-out TLE epochs."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from amg_routing.algorithms.registry import PUBLIC_LEARNED_ALGORITHMS
from amg_routing.cli_utils import PROJECT_ROOT
from amg_routing.model_config import checkpoint_prefix_for
from amg_routing.names import (
    AMG_RANDOM_ID,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
)
from amg_routing.observation_coordinates import (
    DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
    LEGACY_COORDINATE_PROFILE,
    OBSERVATION_COORDINATE_PROFILES,
    WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE,
    coordinate_profile_metadata,
    load_wide_area_reference,
)
from amg_routing.results import read_csv, write_csv, write_json
from amg_routing.runtime import build_child_env, prepend_pythonpath
from amg_routing.validation.checkpoint_outputs import write_selected_checkpoints_csv


ALGORITHM_KEYS = {
    DQN_WO_MAC_RANDOM_ID: "dqn_wo_mac_random_id",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "gat_nope_wo_mac_random_id",
    AMG_RANDOM_ID: "amg_random_id",
}
SELECTION_RULE_KEY = "completion_gate_unified_score_then_tail_throughput"
SELECTION_RULE = (
    "Evaluate every checkpoint on the fixed geometry-stratified validation TLE "
    "split at every requested validation load. Prefer checkpoints with mean admitted-"
    "packet completion >= the completion threshold at all loads. Within the "
    "eligible pool, retain checkpoints within score_tolerance of the best equal-"
    "weight normalized delay-throughput score and maximize the worst lower-tail "
    "throughput CVaR5. If no checkpoint passes all completion gates, maximize "
    "the worst-load completion first; among checkpoints within "
    "completion_fallback_tolerance of that value, minimize the unified score and "
    "then maximize worst throughput CVaR5."
)


def _finite(value, default=float("nan")) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _lower_tail_mean(values, fraction=0.05) -> float:
    values = np.asarray([_finite(value) for value in values], dtype=np.float64)
    values = np.sort(values[np.isfinite(values)])
    if len(values) == 0:
        return float("nan")
    count = max(1, int(math.ceil(float(fraction) * len(values))))
    return float(np.mean(values[:count]))


def _model_dir(evaluation_dir: Path, model_id: int) -> Path:
    return evaluation_dir / f"model_{int(model_id):03d}"


def _checkpoint_path(train_results_dir: Path, algorithm: str, model_id: int) -> Path:
    return (
        train_results_dir
        / "checkpoints"
        / f"{checkpoint_prefix_for(algorithm)}{int(model_id):03d}"
    )


def run_validation(args) -> None:
    evaluation_dir = Path(args.output_dir) / "evaluations"
    command = [
        args.python,
        "-m",
        "amg_routing.evaluation.wide_area_multimodel",
        "--model-ids",
        *[str(int(model_id)) for model_id in args.model_ids],
        "--results-dir",
        str(evaluation_dir),
        "--train-results-dir",
        str(args.train_results_dir),
        "--parallel-models",
        str(int(args.parallel_models)),
        "--seed",
        str(int(args.seed)),
        "--snapshot-path",
        str(args.snapshot_path),
        "--split",
        "validation",
        "--lambda-rates",
        *[str(float(rate)) for rate in args.lambda_rates],
        "--traffic-seeds-per-epoch",
        str(int(args.traffic_seeds_per_epoch)),
        "--max-step",
        str(int(args.max_step)),
        "--initial-mode",
        "poisson",
        "--observation-coordinate-profile",
        str(args.observation_coordinate_profile),
        "--observation-coordinate-scale-km",
        str(float(args.observation_coordinate_scale_km)),
    ]
    command.append("--g2g-fading" if args.g2g_fading else "--no-g2g-fading")
    if args.balanced_flow:
        command.append("--balanced-flow")
    if args.reuse_existing:
        command.append("--reuse-existing")
    print("[RUN] " + " ".join(command), flush=True)
    env = build_child_env(force_cpu=True, num_threads=1)
    env = prepend_pythonpath(env, PROJECT_ROOT)
    subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        env=env,
        check=True,
    )


def load_candidate_rows(args) -> list[dict]:
    evaluation_dir = Path(args.output_dir) / "evaluations"
    train_results_dir = Path(args.train_results_dir)
    lambda_rates = [float(rate) for rate in args.lambda_rates]
    by_algorithm = {algorithm: {} for algorithm in PUBLIC_LEARNED_ALGORITHMS}
    raw_by_model = {}

    for model_id in args.model_ids:
        model_id = int(model_id)
        model_dir = _model_dir(evaluation_dir, model_id)
        summary_path = model_dir / "summary.csv"
        raw_path = model_dir / "raw_results.csv"
        if not summary_path.exists() or not raw_path.exists():
            raise FileNotFoundError(
                f"Missing validation output for model {model_id}: {model_dir}"
            )
        raw_rows = read_csv(raw_path)
        raw_by_model[model_id] = raw_rows
        for row in read_csv(summary_path):
            algorithm = row.get("algorithm")
            if algorithm not in by_algorithm:
                continue
            rate = float(row["sweep_value"])
            by_algorithm[algorithm].setdefault(model_id, {})[rate] = row

    candidate_rows = []
    for algorithm in PUBLIC_LEARNED_ALGORITHMS:
        complete_models = [
            model_id
            for model_id in args.model_ids
            if all(
                rate in by_algorithm[algorithm].get(int(model_id), {})
                for rate in lambda_rates
            )
        ]
        if len(complete_models) != len(args.model_ids):
            missing = sorted(set(args.model_ids) - set(complete_models))
            raise RuntimeError(
                f"{algorithm} is missing validation loads for model IDs: {missing}"
            )

        best_delay = {}
        best_throughput = {}
        for rate in lambda_rates:
            rows = [
                by_algorithm[algorithm][int(model_id)][rate]
                for model_id in complete_models
            ]
            best_delay[rate] = min(_finite(row["delay_mean"]) for row in rows)
            best_throughput[rate] = max(
                _finite(row["throughput_mean"]) for row in rows
            )

        for model_id in complete_models:
            model_id = int(model_id)
            rows = by_algorithm[algorithm][model_id]
            scores = []
            completions = []
            tail_throughputs = []
            output = {
                "algorithm": algorithm,
                "algorithm_key": ALGORITHM_KEYS[algorithm],
                "model_id": model_id,
                "checkpoint": str(
                    _checkpoint_path(train_results_dir, algorithm, model_id)
                ).replace("\\", "/"),
                "status": "ok",
            }
            for rate in lambda_rates:
                row = rows[rate]
                delay = _finite(row["delay_mean"])
                throughput = _finite(row["throughput_mean"])
                completion = _finite(row["completion_rate_mean"])
                rate_raw = [
                    raw
                    for raw in raw_by_model[model_id]
                    if raw.get("algorithm") == algorithm
                    and float(raw["lambda_rate"]) == rate
                    and raw.get("status") == "ok"
                ]
                throughput_cvar05 = _lower_tail_mean(
                    [raw.get("throughput") for raw in rate_raw]
                )
                score = 0.5 * (
                    delay / best_delay[rate]
                    + best_throughput[rate] / throughput
                )
                rate_key = f"lambda{int(round(rate))}"
                output[f"{rate_key}_delay"] = delay
                output[f"{rate_key}_throughput"] = throughput
                output[f"{rate_key}_completion"] = completion
                output[f"{rate_key}_completion_rate"] = completion
                for metric in (
                    "admitted_count",
                    "delivered_count",
                    "unfinished_count",
                    "completed_packet_delay_ms",
                    "deadline_capped_delay_ms",
                    "packet_loss_rate",
                ):
                    output[f"{rate_key}_{metric}"] = _finite(
                        row[f"{metric}_mean"]
                    )
                output[f"{rate_key}_throughput_cvar05"] = throughput_cvar05
                scores.append(score)
                completions.append(completion)
                tail_throughputs.append(throughput_cvar05)
            output["unified_score"] = float(np.mean(scores))
            output["worst_completion"] = float(np.min(completions))
            output["worst_throughput_cvar05"] = float(
                np.nanmin(tail_throughputs)
            )
            output["passes_completion_gate"] = bool(
                all(
                    completion >= float(args.completion_threshold)
                    for completion in completions
                )
            )
            candidate_rows.append(output)
    return candidate_rows


def select_checkpoints(args, candidate_rows: list[dict]) -> tuple[dict, dict]:
    selected_checkpoints = {}
    selection_results = {}
    for algorithm in PUBLIC_LEARNED_ALGORITHMS:
        rows = [
            row
            for row in candidate_rows
            if row["algorithm"] == algorithm and row.get("status") == "ok"
        ]
        eligible = [row for row in rows if row["passes_completion_gate"]]
        fallback_used = not bool(eligible)
        if eligible:
            best_score = min(float(row["unified_score"]) for row in eligible)
            score_limit = best_score * (1.0 + float(args.score_tolerance))
            pool = [
                row
                for row in eligible
                if float(row["unified_score"]) <= score_limit
            ]
            best = sorted(
                pool,
                key=lambda row: (
                    -float(row["worst_throughput_cvar05"]),
                    -float(row["worst_completion"]),
                    float(row["unified_score"]),
                    int(row["model_id"]),
                ),
            )[0]
            fallback_best_completion = None
        else:
            fallback_best_completion = max(
                float(row["worst_completion"]) for row in rows
            )
            pool = [
                row
                for row in rows
                if float(row["worst_completion"])
                >= fallback_best_completion
                - float(args.completion_fallback_tolerance)
            ]
            best_score = min(float(row["unified_score"]) for row in pool)
            score_limit = best_score
            best = sorted(
                pool,
                key=lambda row: (
                    float(row["unified_score"]),
                    -float(row["worst_throughput_cvar05"]),
                    -float(row["worst_completion"]),
                    int(row["model_id"]),
                ),
            )[0]

        algorithm_key = ALGORITHM_KEYS[algorithm]
        selection_info = {
            "selection_rule_key": SELECTION_RULE_KEY,
            "fallback_used": bool(fallback_used),
            "fallback_reason": (
                "no_checkpoint_passes_completion_gate_at_all_validation_loads"
                if fallback_used
                else ""
            ),
            "candidate_count": len(rows),
            "completion_eligible_count": len(eligible),
            "selection_pool_count": len(pool),
            "completion_threshold": float(args.completion_threshold),
            "completion_fallback_tolerance": float(
                args.completion_fallback_tolerance
            ),
            "score_tolerance": float(args.score_tolerance),
            "best_unified_score": float(best_score),
            "score_limit": float(score_limit),
            "fallback_best_worst_completion": fallback_best_completion,
            "selected_model_id": int(best["model_id"]),
            "selected_worst_completion": float(best["worst_completion"]),
            "selected_unified_score": float(best["unified_score"]),
            "selected_worst_throughput_cvar05": float(
                best["worst_throughput_cvar05"]
            ),
        }
        selection_results[algorithm_key] = selection_info
        selected_checkpoints[algorithm_key] = {
            "algorithm": algorithm,
            "model_id": int(best["model_id"]),
            "checkpoint": best["checkpoint"],
            **selection_info,
            **{
                key: value
                for key, value in best.items()
                if key.startswith("lambda")
            },
        }
    return selected_checkpoints, selection_results


def write_outputs(args, candidate_rows, selected_checkpoints, selection_results):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_longitude_deg = None
    reference_latitude_deg = None
    if (
        args.observation_coordinate_profile
        == WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE
    ):
        (
            _scenario_metadata,
            _scenario_metadata_path,
            reference_longitude_deg,
            reference_latitude_deg,
        ) = load_wide_area_reference(args.snapshot_path)
    metadata = {
        "experiment": "wide_area_checkpoint_validation",
        "scenario": "wide_area_600km_geometry_stratified",
        "snapshot_path": str(args.snapshot_path).replace("\\", "/"),
        "train_results_dir": str(args.train_results_dir).replace("\\", "/"),
        "model_ids": [int(model_id) for model_id in args.model_ids],
        "validation_lambda_rates": [float(rate) for rate in args.lambda_rates],
        "traffic_seeds_per_epoch": int(args.traffic_seeds_per_epoch),
        "seed": int(args.seed),
        "selection_rule_key": SELECTION_RULE_KEY,
        "selection_rule": SELECTION_RULE,
        "completion_threshold": float(args.completion_threshold),
        "completion_fallback_tolerance": float(
            args.completion_fallback_tolerance
        ),
        "score_tolerance": float(args.score_tolerance),
        **coordinate_profile_metadata(
            args.observation_coordinate_profile,
            reference_longitude_deg=reference_longitude_deg,
            reference_latitude_deg=reference_latitude_deg,
            scale_km=args.observation_coordinate_scale_km,
        ),
    }
    payload = {
        "metadata": metadata,
        "selection_results": selection_results,
        "selected_checkpoints": selected_checkpoints,
    }
    write_csv(output_dir / "validation_candidates.csv", candidate_rows)
    write_json(output_dir / "selected_checkpoints_wide_area.json", payload)
    write_selected_checkpoints_csv(
        output_dir / "selected_checkpoints_wide_area.csv",
        selected_checkpoints,
    )
    write_json(output_dir / "metadata.json", metadata)
    print(
        f"[DONE] selected checkpoints: "
        f"{output_dir / 'selected_checkpoints_wide_area.json'}",
        flush=True,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-ids", type=int, nargs="+", required=True)
    parser.add_argument(
        "--output-dir",
        default="results/validation/wide_area_600km_stratified",
    )
    parser.add_argument(
        "--train-results-dir",
        default="results/train/wide_area_600km_stratified",
    )
    parser.add_argument(
        "--snapshot-path",
        default="data/snapshots/sagin_wide_area_600km_stratified.npy",
    )
    parser.add_argument("--lambda-rates", type=float, nargs="+", default=[50, 100])
    parser.add_argument(
        "--observation-coordinate-profile",
        choices=OBSERVATION_COORDINATE_PROFILES,
        default=LEGACY_COORDINATE_PROFILE,
    )
    parser.add_argument(
        "--observation-coordinate-scale-km",
        type=float,
        default=DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
    )
    parser.add_argument("--traffic-seeds-per-epoch", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--parallel-models", type=int, default=5)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--max-step", type=int, default=2000)
    parser.add_argument("--completion-threshold", type=float, default=0.95)
    parser.add_argument(
        "--completion-fallback-tolerance",
        type=float,
        default=0.01,
    )
    parser.add_argument("--score-tolerance", type=float, default=0.03)
    parser.add_argument("--g2g-fading", action="store_true", default=True)
    parser.add_argument("--no-g2g-fading", dest="g2g_fading", action="store_false")
    parser.add_argument(
        "--balanced-flow",
        action="store_true",
        help="Use the balanced odd/even wide-area flow schedule.",
    )
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--skip-run", action="store_true")
    args = parser.parse_args(argv)
    if any(int(model_id) <= 0 for model_id in args.model_ids):
        parser.error("--model-ids must contain positive integers")
    if len(set(args.model_ids)) != len(args.model_ids):
        parser.error("--model-ids must not contain duplicates")
    if any(float(rate) <= 0 for rate in args.lambda_rates):
        parser.error("--lambda-rates must all be positive")
    if not 0.0 < float(args.completion_threshold) <= 1.0:
        parser.error("--completion-threshold must be in (0, 1]")
    return args


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if not args.skip_run:
        run_validation(args)
    candidate_rows = load_candidate_rows(args)
    selected_checkpoints, selection_results = select_checkpoints(
        args,
        candidate_rows,
    )
    write_outputs(
        args,
        candidate_rows,
        selected_checkpoints,
        selection_results,
    )


if __name__ == "__main__":
    main()
