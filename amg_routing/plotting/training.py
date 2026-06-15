"""Plot training curves from completed Monte Carlo training logs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

from amg_routing.algorithms.ablations import PUBLIC_ABLATION_ALGORITHMS
from amg_routing.algorithms.registry import PUBLIC_MAIN_ALGORITHMS
from amg_routing.names import (
    canonical_algorithm,
)
from amg_routing.paper_defaults import PAPER_DEFAULT_TRAIN_DIR
from amg_routing.plotting.quicklook_style import (
    QUICKLOOK_CDF_FIGSIZE,
    add_quicklook_legend,
    configure_quicklook_matplotlib,
    quicklook_color,
    quicklook_label,
    quicklook_line_kwargs,
    save_quicklook_figure,
    style_quicklook_axes,
)
from amg_routing.results import write_json


METRICS = {
    "return": {
        "stem": "training_return",
        "ylabel": "Average E2E Delay (ms)",
    },
    "throughput": {
        "stem": "training_throughput",
        "ylabel": "Throughput",
    },
    "packet_loss_rate": {
        "stem": "training_packet_loss_rate",
        "ylabel": "Packet loss rate",
    },
    "average_queue_delay": {
        "stem": "training_queue_delay",
        "ylabel": "Queueing delay (ms)",
    },
    "average_back_delay": {
        "stem": "training_back_delay",
        "ylabel": "Backoff delay (ms)",
    },
    "average_link_delay": {
        "stem": "training_link_delay",
        "ylabel": "Link delay (ms)",
    },
}

PLOT_ORDER = list(dict.fromkeys([*PUBLIC_MAIN_ALGORITHMS, *PUBLIC_ABLATION_ALGORITHMS]))


def load_run_files(results_dir: Path, metric: str, algorithm: str) -> list[np.ndarray]:
    metric_dir = results_dir / metric
    if not metric_dir.exists():
        return []

    pattern = re.compile(rf"^{re.escape(algorithm)}(\d+)\.npy$")
    files = []
    for path in metric_dir.glob("*.npy"):
        match = pattern.match(path.name)
        if match:
            files.append((int(match.group(1)), path))

    return [np.load(path, allow_pickle=True) for _, path in sorted(files)]


def load_metric_runs(results_dir: Path, metric: str, algorithm: str) -> np.ndarray | None:
    path = results_dir / f"{metric}_sum_{algorithm}.npy"
    if path.exists():
        data = np.load(path, allow_pickle=True)
    else:
        data = load_run_files(results_dir, metric, algorithm)
        if not data:
            return None

    runs = []
    for item in data:
        arr = np.asarray(item, dtype=float).reshape(-1)
        if len(arr) > 0 and np.all(np.isfinite(arr)):
            runs.append(arr)

    if not runs:
        return None

    lengths = [len(run) for run in runs]
    target_len = max(set(lengths), key=lengths.count)
    complete = [run for run in runs if len(run) == target_len]
    if not complete:
        return None

    return np.vstack(complete)


def discover_algorithms(results_dir: Path) -> list[str]:
    algorithms = []
    for algorithm in PLOT_ORDER:
        if any(load_metric_runs(results_dir, metric, algorithm) is not None for metric in METRICS):
            algorithms.append(algorithm)
    return algorithms


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    return pd.DataFrame(values).rolling(window=int(window), axis=1).mean().to_numpy(dtype=float)


def plot_metric(
    results_dir: Path,
    output_dir: Path,
    metric: str,
    algorithms: list[str],
    window: int,
    interval: int,
    band: str,
) -> dict:
    spec = METRICS[metric]
    fig, ax = plt.subplots(figsize=QUICKLOOK_CDF_FIGSIZE)

    metadata = {}
    plotted = 0
    for algorithm in algorithms:
        runs = load_metric_runs(results_dir, metric, algorithm)
        if runs is None:
            continue

        runs = smooth(runs, window)
        episode = np.arange(runs.shape[1])
        valid_columns = np.any(np.isfinite(runs), axis=0)
        runs_for_plot = runs[:, valid_columns]
        episode = episode[valid_columns]
        mean = np.nanmean(runs_for_plot, axis=0)[::interval]
        x = episode[::interval]
        ax.plot(x, mean, linewidth=2, label=quicklook_label(algorithm), **quicklook_line_kwargs(algorithm))

        if band != "none" and runs_for_plot.shape[0] > 1:
            spread = np.nanstd(runs_for_plot, axis=0)[::interval]
            if band == "sem":
                spread = spread / np.sqrt(runs_for_plot.shape[0])
            ax.fill_between(x, mean - spread, mean + spread, alpha=0.3, facecolor=quicklook_color(algorithm))

        metadata[algorithm] = {
            "num_runs": int(runs.shape[0]),
            "num_episodes": int(runs.shape[1]),
        }
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return {}

    ax.set_xlabel("Episode")
    ax.set_ylabel(spec["ylabel"])
    if max((info["num_episodes"] for info in metadata.values()), default=0) >= 850:
        ax.set_xlim([50, 850])
        ax.set_xticks(np.arange(50, 900, 100))
    ax.get_yaxis().set_major_formatter(ticker.ScalarFormatter())
    style_quicklook_axes(ax)
    add_quicklook_legend(ax, handlelength=2)
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.14, top=0.96)

    out_base = output_dir / spec["stem"]
    save_quicklook_figure(fig, out_base, tight=False)
    plt.close(fig)

    return metadata


def main() -> None:
    configure_quicklook_matplotlib()
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=PAPER_DEFAULT_TRAIN_DIR)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--window", type=int, default=50, help="Rolling smoothing window. Use 1 for raw curves.")
    parser.add_argument("--interval", type=int, default=50, help="Plot every N episodes after smoothing.")
    parser.add_argument("--band", choices=["std", "sem", "none"], default="std", help="Error band style.")
    parser.add_argument("--algorithms", nargs="*", default=None, help="Algorithms to plot. Defaults to auto-detecting result files.")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "training_curves"
    output_dir.mkdir(parents=True, exist_ok=True)
    algorithms = [canonical_algorithm(name) for name in args.algorithms] if args.algorithms else discover_algorithms(results_dir)

    all_metadata = {
        "results_dir": str(results_dir).replace("\\", "/"),
        "output_dir": str(output_dir).replace("\\", "/"),
        "window": int(args.window),
        "interval": int(args.interval),
        "band": args.band,
        "algorithms": algorithms,
        "metrics": {},
    }

    for metric in METRICS:
        meta = plot_metric(
            results_dir,
            output_dir,
            metric,
            algorithms,
            max(1, args.window),
            max(1, args.interval),
            all_metadata["band"],
        )
        if meta:
            all_metadata["metrics"][metric] = meta

    if not all_metadata["metrics"]:
        raise FileNotFoundError(f"No completed training summary arrays found in {results_dir}")

    write_json(output_dir / "training_curves_metadata.json", all_metadata)

    print(f"[OK] Training curves saved in {output_dir}")


if __name__ == "__main__":
    main()
