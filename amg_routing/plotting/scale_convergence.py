"""Plot matched-scale AMG convergence curves for 1x/2x/3x training."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from amg_routing.paper_defaults import PAPER_FIGURES_DIR
from amg_routing.plotting.paper_style import (
    configure_matplotlib,
    rolling_mean_1d,
    save_checked,
    style_axes,
)


DEFAULT_1X_DIR = "results/train/default_1x"
DEFAULT_2X_DIR = "results/train/scale_2x"
DEFAULT_3X_DIR = "results/train/scale_3x"
DEFAULT_OUTPUT_DIR = PAPER_FIGURES_DIR

SCALE_STYLES = [
    ("1x", "AMG-1x", "tab:orange", "-"),
    ("2x", "AMG-2x", "tab:blue", "--"),
    ("3x", "AMG-3x", "tab:purple", ":"),
]


def load_training_values(train_dir: Path, metric: str, *, max_mc: int) -> np.ndarray:
    path = train_dir / f"{metric}_sum_AMG_randomID.npy"
    if not path.exists():
        raise FileNotFoundError(f"Missing training array: {path}")
    values = np.load(path, allow_pickle=True).astype(float)
    if values.ndim != 2:
        raise ValueError(f"Expected 2D MC-by-episode array in {path}, got shape {values.shape}")
    if values.shape[0] < 2:
        raise ValueError(f"Need at least two Monte Carlo runs for shaded error bars: {path}")
    return values[: min(int(max_mc), values.shape[0])]


def scale_series(
    train_dir: Path,
    metric: str,
    *,
    max_mc: int,
    rolling_window: int,
    interval: int,
    start_episode: int,
    end_episode: Optional[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    values = load_training_values(train_dir, metric, max_mc=max_mc)
    smoothed = np.vstack([rolling_mean_1d(row, rolling_window) for row in values])
    max_episode = smoothed.shape[1] if end_episode is None else min(int(end_episode), smoothed.shape[1])
    first_episode = max(int(start_episode), int(rolling_window))
    episodes = np.arange(first_episode, max_episode + 1, int(interval))
    if episodes.size == 0:
        raise ValueError(
            f"No episodes selected: start={start_episode}, end={end_episode}, "
            f"window={rolling_window}, available={smoothed.shape[1]}"
        )
    sample = smoothed[:, episodes - 1]
    mean = np.nanmean(sample, axis=0)
    std = np.nanstd(sample, axis=0, ddof=1)
    return episodes, mean, std, values.shape[0]


def add_legend(ax: plt.Axes, loc: str) -> None:
    legend = ax.legend(
        loc=loc,
        frameon=True,
        fancybox=False,
        framealpha=0.82,
        edgecolor="black",
        borderpad=0.32,
        labelspacing=0.22,
        handlelength=2.4,
    )
    legend.get_frame().set_linewidth(0.8)


def parse_ylim(values: Optional[list[float]]) -> Optional[tuple[float, float]]:
    if values is None:
        return None
    if len(values) != 2:
        raise ValueError("Expected exactly two values for y-axis limits")
    return float(values[0]), float(values[1])


def parse_yticks(values: Optional[list[float]]) -> Optional[list[float]]:
    if values is None:
        return None
    return [float(value) for value in values]


def plot_metric(
    *,
    scale_dirs: dict[str, Path],
    metric: str,
    ylabel: str,
    output_stem: str,
    paper_name: str,
    output_dir: Path,
    dpi: int,
    max_mc: int,
    rolling_window: int,
    interval: int,
    start_episode: int,
    end_episode: Optional[int],
    figsize: tuple[float, float],
    axes_rect: Optional[list[float]],
    ylim: Optional[tuple[float, float]],
    yticks: Optional[list[float]],
    legend_loc: str,
) -> None:
    if axes_rect is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_axes(axes_rect)

    mc_counts = []
    x_max = start_episode
    for scale, label, color, linestyle in SCALE_STYLES:
        x, y, err, used_mc = scale_series(
            scale_dirs[scale],
            metric,
            max_mc=max_mc,
            rolling_window=rolling_window,
            interval=interval,
            start_episode=start_episode,
            end_episode=end_episode,
        )
        mc_counts.append(used_mc)
        x_max = max(x_max, int(x[-1]))
        ax.plot(x, y, color=color, linestyle=linestyle, linewidth=1.5, label=label)
        ax.fill_between(x, y - err, y + err, color=color, alpha=0.3, linewidth=0)

    ax.set_xlim(start_episode, x_max)
    tick_start = int(np.ceil(start_episode / 100.0) * 100)
    ax.set_xticks(np.arange(tick_start, x_max + 1, 100))
    if ylim is not None:
        ax.set_ylim(*ylim)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.set_xlabel("Episode", labelpad=4)
    ax.set_ylabel(ylabel, labelpad=6)
    style_axes(ax)
    add_legend(ax, legend_loc)
    if axes_rect is None:
        fig.tight_layout(pad=0.2)
    save_checked(fig, output_dir / paper_name, dpi=dpi)
    plt.close(fig)
    print(f"[OK] {output_stem}: used {min(mc_counts)} common MC run(s) per scale")


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir-1x", default=DEFAULT_1X_DIR)
    parser.add_argument("--train-dir-2x", default=DEFAULT_2X_DIR)
    parser.add_argument("--train-dir-3x", default=DEFAULT_3X_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-mc", type=int, default=50)
    parser.add_argument("--rolling-window", type=int, default=20)
    parser.add_argument("--interval", type=int, default=20)
    parser.add_argument("--start-episode", type=int, default=100)
    parser.add_argument("--end-episode", type=int, default=800)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--fig-width", type=float, default=5.0)
    parser.add_argument("--fig-height", type=float, default=4.0)
    parser.add_argument(
        "--axes-rect",
        nargs=4,
        type=float,
        default=[0.16, 0.15, 0.78, 0.78],
        metavar=("LEFT", "BOTTOM", "WIDTH", "HEIGHT"),
    )
    parser.add_argument("--delay-ylim", nargs=2, type=float, default=[6.0, 30.0])
    parser.add_argument("--delay-yticks", nargs="+", type=float, default=[6, 10, 14, 18, 22, 26, 30])
    parser.add_argument("--throughput-ylim", nargs=2, type=float, default=[5.0, 19.0])
    parser.add_argument("--throughput-yticks", nargs="+", type=float, default=[5, 7, 9, 11, 13, 15, 17, 19])
    return parser.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    configure_matplotlib()
    scale_dirs = {
        "1x": Path(args.train_dir_1x),
        "2x": Path(args.train_dir_2x),
        "3x": Path(args.train_dir_3x),
    }
    output_dir = Path(args.output_dir)
    figsize = (float(args.fig_width), float(args.fig_height))
    axes_rect = [float(value) for value in args.axes_rect] if args.axes_rect else None

    plot_metric(
        scale_dirs=scale_dirs,
        metric="return",
        ylabel="Average E2E Delay (ms)",
        output_stem="matched_scale_delay_convergence",
        paper_name="matched scale delay convergence.pdf",
        output_dir=output_dir,
        dpi=args.dpi,
        max_mc=args.max_mc,
        rolling_window=args.rolling_window,
        interval=args.interval,
        start_episode=args.start_episode,
        end_episode=args.end_episode,
        figsize=figsize,
        axes_rect=axes_rect,
        ylim=parse_ylim(args.delay_ylim),
        yticks=parse_yticks(args.delay_yticks),
        legend_loc="upper right",
    )
    plot_metric(
        scale_dirs=scale_dirs,
        metric="throughput",
        ylabel="Average Throughput (Mbps)",
        output_stem="matched_scale_throughput_convergence",
        paper_name="matched scale throughput convergence.pdf",
        output_dir=output_dir,
        dpi=args.dpi,
        max_mc=args.max_mc,
        rolling_window=args.rolling_window,
        interval=args.interval,
        start_episode=args.start_episode,
        end_episode=args.end_episode,
        figsize=figsize,
        axes_rect=axes_rect,
        ylim=parse_ylim(args.throughput_ylim),
        yticks=parse_yticks(args.throughput_yticks),
        legend_loc="lower right",
    )
    print(f"[OK] Saved matched-scale convergence figures to {output_dir}")


if __name__ == "__main__":
    main()
