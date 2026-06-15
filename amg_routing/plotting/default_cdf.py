"""Plot CDF curves from `test_default_cdf.py` outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from amg_routing.algorithms.registry import PUBLIC_MAIN_ALGORITHMS
from amg_routing.plotting.quicklook_style import (
    QUICKLOOK_CDF_FIGSIZE,
    add_quicklook_legend,
    configure_quicklook_matplotlib,
    quicklook_label,
    quicklook_line_kwargs,
    save_quicklook_figure,
    style_quicklook_axes,
)


ALG_FILES = list(PUBLIC_MAIN_ALGORITHMS)


def load_values(path: Path) -> np.ndarray:
    arr = np.asarray(np.load(path, allow_pickle=True), dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    return arr


def resolve_metric_path(results_dir: Path, metric: str, file_alg: str) -> Path:
    candidates = [
        results_dir / f"{metric}_{file_alg}.npy",
        results_dir / f"{metric}_sum_{file_alg}.npy",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(candidates[0])


def seed_result_dirs(results_dir: Path, seed_dir_prefix: str, seeds: list[int] | None) -> list[Path]:
    """Return seed output directories for a multiseed default-CDF run."""
    if seeds:
        candidates = [results_dir / f"{seed_dir_prefix}_{int(seed)}" for seed in seeds]
    else:
        candidates = sorted(
            path for path in results_dir.iterdir()
            if path.is_dir() and path.name.startswith(f"{seed_dir_prefix}_")
        )
    seed_dirs = [path for path in candidates if path.exists()]
    missing = [path for path in candidates if not path.exists()]
    for path in missing:
        print(f"[WARN] Missing seed result directory: {path}")
    if not seed_dirs:
        raise FileNotFoundError(
            f"No seed result directories found under {results_dir} with prefix {seed_dir_prefix!r}"
        )
    return seed_dirs


def load_metric_values(results_dirs: list[Path], metric: str, algorithm: str) -> np.ndarray:
    values = []
    for result_dir in results_dirs:
        try:
            path = resolve_metric_path(result_dir, metric, algorithm)
        except FileNotFoundError:
            continue
        arr = load_values(path)
        if arr.size:
            values.append(arr)
    if not values:
        return np.asarray([], dtype=float)
    return np.concatenate(values)


def has_metric_arrays(results_dir: Path) -> bool:
    for metric in ("return", "throughput"):
        for algorithm in ALG_FILES:
            try:
                resolve_metric_path(results_dir, metric, algorithm)
                return True
            except FileNotFoundError:
                continue
    return False


def has_seed_result_dirs(results_dir: Path, seed_dir_prefix: str) -> bool:
    if not results_dir.exists():
        return False
    return any(
        path.is_dir() and path.name.startswith(f"{seed_dir_prefix}_")
        for path in results_dir.iterdir()
    )


def plot_cdf(results_dir: Path, input_dirs: list[Path], metric: str, ylabel: str, output_stem: str) -> None:
    fig, ax = plt.subplots(figsize=QUICKLOOK_CDF_FIGSIZE)
    plotted = False
    for algorithm in ALG_FILES:
        values = load_metric_values(input_dirs, metric, algorithm)
        values = np.sort(values)
        if values.size == 0:
            continue
        y = np.arange(1, len(values) + 1) / float(len(values))
        ax.plot(values, y, label=quicklook_label(algorithm), linewidth=2, **quicklook_line_kwargs(algorithm))
        plotted = True

    if not plotted:
        raise FileNotFoundError(
            f"No {metric!r} arrays found in: {', '.join(str(path) for path in input_dirs)}"
        )

    ax.set_xlabel(ylabel)
    ax.set_ylabel("CDF")
    style_quicklook_axes(ax)
    add_quicklook_legend(ax)
    save_quicklook_figure(fig, results_dir / output_stem)
    plt.close(fig)


def main() -> None:
    configure_quicklook_matplotlib()
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/test/default_cdf")
    parser.add_argument(
        "--combine-seeds",
        action="store_true",
        help="Combine default-CDF arrays from seed_* subdirectories before plotting.",
    )
    parser.add_argument("--seed-dir-prefix", default="seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Optional explicit seed ids to combine, e.g. --seeds 2026 2027.")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    combine_seeds = args.combine_seeds or (
        not has_metric_arrays(results_dir)
        and has_seed_result_dirs(results_dir, args.seed_dir_prefix)
    )
    input_dirs = seed_result_dirs(results_dir, args.seed_dir_prefix, args.seeds) if combine_seeds else [results_dir]
    if combine_seeds:
        print(f"[INFO] Combining {len(input_dirs)} seed directories under {results_dir}")
    plot_cdf(results_dir, input_dirs, "return", "Average E2E delay (ms)", "cdf_delay_default")
    plot_cdf(results_dir, input_dirs, "throughput", "Average throughput (Mbps)", "cdf_throughput_default")


if __name__ == "__main__":
    main()



