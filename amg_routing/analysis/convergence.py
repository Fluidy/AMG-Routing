"""Compute convergence episodes from completed training curves."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from amg_routing.names import (
    AMG_RANDOM_ID,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    canonical_algorithm,
)
from amg_routing.results import write_csv, write_json


DEFAULT_RESULTS_DIR = "results/train/default_1x"
DEFAULT_OUTPUT_DIR = "results/analysis/convergence_default_1x_v3"
DEFAULT_SCALE_RESULTS_DIRS = {
    "1x": "results/train/default_1x",
    "2x": "results/train/scale_2x",
    "3x": "results/train/scale_3x",
}
DEFAULT_ALGORITHMS = [
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    AMG_RANDOM_ID,
]

DISPLAY_NAMES = {
    DQN_WO_MAC_RANDOM_ID: "DQN-routing",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "GAT-routing",
    AMG_RANDOM_ID: "AMG-routing",
}


def rolling_mean_1d(values: np.ndarray, window: int) -> np.ndarray:
    """Return a trailing rolling mean with NaN before the first complete window."""
    values = np.asarray(values, dtype=float)
    if window <= 1:
        return values.copy()
    result = np.full(values.shape, np.nan, dtype=float)
    cumsum = np.cumsum(np.insert(values, 0, 0.0))
    result[window - 1 :] = (cumsum[window:] - cumsum[:-window]) / float(window)
    return result


def load_metric_matrix(results_dir: Path, metric: str, algorithm: str, *, max_mc: int, max_episode: int) -> np.ndarray:
    path = results_dir / f"{metric}_sum_{algorithm}.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing training curve array: {path}")
    matrix = np.asarray(np.load(path, allow_pickle=True), dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D MC-by-episode array in {path}, got shape {matrix.shape}")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"Empty training curve array: {path}")
    mc_count = min(int(max_mc), matrix.shape[0])
    episode_count = min(int(max_episode), matrix.shape[1])
    return matrix[:mc_count, :episode_count]


def smoothed_mean_curve(matrix: np.ndarray, *, rolling_window: int) -> np.ndarray:
    smoothed_runs = np.vstack([rolling_mean_1d(row, rolling_window) for row in matrix])
    valid = np.isfinite(smoothed_runs)
    counts = valid.sum(axis=0)
    sums = np.where(valid, smoothed_runs, 0.0).sum(axis=0)
    mean = np.full(smoothed_runs.shape[1], np.nan, dtype=float)
    mean[counts > 0] = sums[counts > 0] / counts[counts > 0]
    return mean


def convergence_episode(
    curve: np.ndarray,
    *,
    mode: str,
    max_episode: int,
    final_window: int,
    persistence_window: int,
    tolerance: float,
) -> tuple[Optional[int], float, float, int, int]:
    if final_window <= 0:
        raise ValueError("final_window must be positive")
    if persistence_window <= 0:
        raise ValueError("persistence_window must be positive")
    if max_episode < final_window:
        raise ValueError("max_episode must be at least final_window")

    final_start = max_episode - final_window + 1
    final_end = max_episode
    final_slice = curve[final_start - 1 : final_end]
    final_value = float(np.nanmean(final_slice))
    if not math.isfinite(final_value):
        return None, final_value, float("nan"), final_start, final_end

    if mode == "lower_is_better":
        threshold = final_value * (1.0 + tolerance)
        satisfied = curve <= threshold
    elif mode == "higher_is_better":
        threshold = final_value * (1.0 - tolerance)
        satisfied = curve >= threshold
    else:
        raise ValueError(f"Unknown convergence mode: {mode}")

    last_start = max_episode - persistence_window + 1
    for start_episode in range(1, last_start + 1):
        stop_episode = start_episode + persistence_window - 1
        window = satisfied[start_episode - 1 : stop_episode]
        if len(window) == persistence_window and bool(np.all(window)):
            return start_episode, final_value, float(threshold), final_start, final_end

    return None, final_value, float(threshold), final_start, final_end


def fmt_optional_episode(value: Optional[int]) -> str:
    return "not reached" if value is None else str(int(value))


def fmt_float(value: float, digits: int = 2) -> str:
    if not math.isfinite(value):
        return "--"
    return f"{value:.{digits}f}"


def latex_escape(text: str) -> str:
    return text.replace("_", r"\_")


def write_algorithm_latex_table(path: Path, rows: list[dict]) -> None:
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Method & Delay Conv. Ep. & Final Delay (ms) & Final Throughput (Mbps) & AMG Pre-conv. Win Rate \\",
        r"\midrule",
    ]
    for row in rows:
        win_rate = "--" if row["algorithm"] == AMG_RANDOM_ID else f"{float(row['amg_pre_convergence_delay_win_rate_pct']):.1f}\\%"
        lines.append(
            " & ".join(
                [
                    latex_escape(row["display_name"]),
                    row["delay_convergence_episode"],
                    fmt_float(float(row["delay_final_mean"]), 2),
                    fmt_float(float(row["throughput_final_mean"]), 2),
                    win_rate,
                ]
            )
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_scale_latex_table(path: Path, rows: list[dict]) -> None:
    lines = [
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Training Scale & Method & Delay Conv. Ep. & Final Delay (ms) & Final Throughput (Mbps) & AMG Pre-conv. Win Rate \\",
        r"\midrule",
    ]
    for row in rows:
        win_rate = "--" if row["algorithm"] == AMG_RANDOM_ID else f"{float(row['amg_pre_convergence_delay_win_rate_pct']):.1f}\\%"
        lines.append(
            " & ".join(
                [
                    latex_escape(row["setting"]),
                    latex_escape(row["display_name"]),
                    row["delay_convergence_episode"],
                    fmt_float(float(row["delay_final_mean"]), 2),
                    fmt_float(float(row["throughput_final_mean"]), 2),
                    win_rate,
                ]
            )
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def analyze_algorithm(
    results_dir: Path,
    algorithm: str,
    *,
    setting: str,
    max_mc: int,
    max_episode: int,
    rolling_window: int,
    final_window: int,
    persistence_window: int,
    delay_tolerance: float,
) -> dict:
    delay_matrix = load_metric_matrix(results_dir, "return", algorithm, max_mc=max_mc, max_episode=max_episode)
    throughput_matrix = load_metric_matrix(
        results_dir, "throughput", algorithm, max_mc=max_mc, max_episode=max_episode
    )
    common_mc = min(delay_matrix.shape[0], throughput_matrix.shape[0])
    delay_matrix = delay_matrix[:common_mc]
    throughput_matrix = throughput_matrix[:common_mc]
    delay_curve = smoothed_mean_curve(delay_matrix, rolling_window=rolling_window)
    throughput_curve = smoothed_mean_curve(throughput_matrix, rolling_window=rolling_window)

    delay_episode, delay_final, delay_threshold, final_start, final_end = convergence_episode(
        delay_curve,
        mode="lower_is_better",
        max_episode=max_episode,
        final_window=final_window,
        persistence_window=persistence_window,
        tolerance=delay_tolerance,
    )
    throughput_final = float(np.nanmean(throughput_curve[final_start - 1 : final_end]))

    return {
        "setting": setting,
        "algorithm": algorithm,
        "display_name": DISPLAY_NAMES.get(algorithm, algorithm),
        "used_mc": common_mc,
        "used_episodes": int(max_episode),
        "rolling_window": int(rolling_window),
        "final_window": int(final_window),
        "final_window_start_episode": int(final_start),
        "final_window_end_episode": int(final_end),
        "persistence_window": int(persistence_window),
        "delay_tolerance": float(delay_tolerance),
        "delay_convergence_episode": fmt_optional_episode(delay_episode),
        "delay_final_mean": float(delay_final),
        "delay_threshold": float(delay_threshold),
        "throughput_final_mean": float(throughput_final),
        "delay_curve": delay_curve,
    }


def parse_convergence_episode(value: str) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def annotate_pre_convergence_delay_win_rate(rows: list[dict]) -> None:
    """Add AMG-vs-baseline delay win rate before AMG reaches its final band."""
    amg_curve_by_setting = {}
    amg_convergence_by_setting = {}
    for row in rows:
        if row["algorithm"] == AMG_RANDOM_ID:
            amg_curve_by_setting[row["setting"]] = np.asarray(row["delay_curve"], dtype=float)
            amg_convergence_by_setting[row["setting"]] = parse_convergence_episode(row["delay_convergence_episode"])

    for row in rows:
        amg_curve = amg_curve_by_setting.get(row["setting"])
        amg_convergence_episode = amg_convergence_by_setting.get(row["setting"])
        own_curve = np.asarray(row["delay_curve"], dtype=float)
        if amg_curve is None or amg_curve.shape != own_curve.shape:
            row["amg_pre_convergence_delay_win_rate_pct"] = float("nan")
        else:
            valid = np.isfinite(amg_curve) & np.isfinite(own_curve)
            if amg_convergence_episode is not None:
                episode_numbers = np.arange(1, amg_curve.shape[0] + 1)
                valid &= episode_numbers < int(amg_convergence_episode)
            if not np.any(valid):
                row["amg_pre_convergence_delay_win_rate_pct"] = float("nan")
            elif row["algorithm"] == AMG_RANDOM_ID:
                row["amg_pre_convergence_delay_win_rate_pct"] = 0.0
            else:
                row["amg_pre_convergence_delay_win_rate_pct"] = float(
                    np.mean(amg_curve[valid] < own_curve[valid]) * 100.0
                )
        row.pop("delay_curve", None)


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--algorithms", nargs="+", default=DEFAULT_ALGORITHMS)
    parser.add_argument("--scale-results-dir-1x", default=DEFAULT_SCALE_RESULTS_DIRS["1x"])
    parser.add_argument("--scale-results-dir-2x", default=DEFAULT_SCALE_RESULTS_DIRS["2x"])
    parser.add_argument("--scale-results-dir-3x", default=DEFAULT_SCALE_RESULTS_DIRS["3x"])
    parser.add_argument("--scale-algorithms", nargs="+", default=DEFAULT_ALGORITHMS)
    parser.add_argument("--skip-scale", action="store_true")
    parser.add_argument("--max-mc", type=int, default=50)
    parser.add_argument("--max-episode", type=int, default=800)
    parser.add_argument("--rolling-window", type=int, default=20)
    parser.add_argument("--final-window", type=int, default=50)
    parser.add_argument("--persistence-window", type=int, default=50)
    parser.add_argument("--delay-tolerance", type=float, default=0.05)
    return parser.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    algorithms = [canonical_algorithm(item) for item in args.algorithms]
    algorithm_rows = [
        analyze_algorithm(
            results_dir,
            algorithm,
            setting="default_1x",
            max_mc=args.max_mc,
            max_episode=args.max_episode,
            rolling_window=args.rolling_window,
            final_window=args.final_window,
            persistence_window=args.persistence_window,
            delay_tolerance=args.delay_tolerance,
        )
        for algorithm in algorithms
    ]
    scale_rows = []
    if not args.skip_scale:
        scale_dirs = {
            "1x": Path(args.scale_results_dir_1x),
            "2x": Path(args.scale_results_dir_2x),
            "3x": Path(args.scale_results_dir_3x),
        }
        scale_algorithms = [canonical_algorithm(item) for item in args.scale_algorithms]
        scale_rows = [
            analyze_algorithm(
                scale_dir,
                algorithm,
                setting=scale,
                max_mc=args.max_mc,
                max_episode=args.max_episode,
                rolling_window=args.rolling_window,
                final_window=args.final_window,
                persistence_window=args.persistence_window,
                delay_tolerance=args.delay_tolerance,
            )
            for scale, scale_dir in scale_dirs.items()
            for algorithm in scale_algorithms
        ]
    annotate_pre_convergence_delay_win_rate(algorithm_rows)
    annotate_pre_convergence_delay_win_rate(scale_rows)
    rows = algorithm_rows + scale_rows

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "convergence_summary.csv", rows)
    write_csv(output_dir / "algorithm_convergence_summary.csv", algorithm_rows)
    if scale_rows:
        write_csv(output_dir / "scale_convergence_summary.csv", scale_rows)
    write_json(
        output_dir / "convergence_summary.json",
        {
            "results_dir": str(results_dir),
            "scale_results_dirs": {
                "1x": str(args.scale_results_dir_1x),
                "2x": str(args.scale_results_dir_2x),
                "3x": str(args.scale_results_dir_3x),
            },
            "rule": {
                "max_mc": int(args.max_mc),
                "max_episode": int(args.max_episode),
                "rolling_window": int(args.rolling_window),
                "final_window": int(args.final_window),
                "persistence_window": int(args.persistence_window),
                "delay_tolerance": float(args.delay_tolerance),
                "final_reference_window": [int(args.max_episode - args.final_window + 1), int(args.max_episode)],
                "delay_rule": "first 50-episode window whose smoothed mean delay stays within 5% above the final reference",
            },
            "algorithm_rows": algorithm_rows,
            "scale_rows": scale_rows,
        },
    )
    write_algorithm_latex_table(output_dir / "convergence_table.tex", algorithm_rows)
    if scale_rows:
        write_scale_latex_table(output_dir / "scale_convergence_table.tex", scale_rows)

    print("[OK] Saved convergence analysis:")
    print(f"  {output_dir / 'convergence_summary.csv'}")
    print(f"  {output_dir / 'convergence_summary.json'}")
    print(f"  {output_dir / 'convergence_table.tex'}")
    if scale_rows:
        print(f"  {output_dir / 'scale_convergence_table.tex'}")
    for row in rows:
        print(
            "  {setting}/{name}: delay_ep={delay_ep}, "
            "final_delay={delay:.2f} ms, final_throughput={throughput:.2f} Mbps, "
            "amg_pre_conv_delay_win_rate={win:.1f}%".format(
                setting=row["setting"],
                name=row["display_name"],
                delay_ep=row["delay_convergence_episode"],
                delay=float(row["delay_final_mean"]),
                throughput=float(row["throughput_final_mean"]),
                win=float(row["amg_pre_convergence_delay_win_rate_pct"]),
            )
        )


if __name__ == "__main__":
    main()
