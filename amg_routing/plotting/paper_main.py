"""Generate the main paper Fig. 5/6/7 PDFs with a shared frame style."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from amg_routing.paper_defaults import PAPER_FIGURES_DIR
from amg_routing.plotting.paper_style import (
    DEFAULT_ALGORITHMS,
    configure_matplotlib,
    plot_paper_cdf_from_values,
    rolling_mean_1d,
    save_checked,
    style_axes,
)


DEFAULT_TRAIN_DIR = "results/train/default_1x"
DEFAULT_TEST_DIR = "results/test/default_cdf_multiseed"
DEFAULT_LAMBDA_DIR = "results/test/lambda_sweep"
DEFAULT_PAPER_FIGURES_DIR = PAPER_FIGURES_DIR

LAMBDA_MARKERS = {
    "ShortestPath": "^",
    "DQN_wo_MAC_randomID": "s",
    "GAT_noPE_wo_MAC_randomID": "d",
    "AMG_randomID": "o",
}


def training_series(
    train_dir: Path,
    metric: str,
    algorithm: str,
    *,
    max_mc: int,
    rolling_window: int,
    interval: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.load(train_dir / f"{metric}_sum_{algorithm}.npy", allow_pickle=True).astype(float)
    values = values[:max_mc]
    smoothed = np.vstack([rolling_mean_1d(row, rolling_window) for row in values])
    episodes = np.arange(50, 851, interval)
    sample = smoothed[:, episodes - 1]
    mean = np.nanmean(sample, axis=0)
    std = np.nanstd(sample, axis=0, ddof=1)
    return episodes, mean, std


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


def plot_training_figure(
    *,
    train_dir: Path,
    paper_path: Path,
    algorithms: list[tuple[str, str, str, str]],
    metric: str,
    ylabel: str,
    axes_rect: list[float] | None,
    figsize: tuple[float, float],
    dpi: int,
    max_mc: int,
    rolling_window: int,
    interval: int,
    xlabel_pad: float,
    ylabel_pad: float,
    ylim: tuple[float, float] | None,
    yticks: list[float] | None,
    legend_loc: str,
) -> None:
    if axes_rect is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_axes(axes_rect)
    for algorithm, label, color, linestyle in algorithms:
        x, y, err = training_series(
            train_dir,
            metric,
            algorithm,
            max_mc=max_mc,
            rolling_window=rolling_window,
            interval=interval,
        )
        ax.plot(x, y, color=color, linestyle=linestyle, linewidth=1.5, label=label)
        ax.fill_between(x, y - err, y + err, color=color, alpha=0.3, linewidth=0)
    ax.set_xlim(100, 800)
    ax.set_xticks(np.arange(100, 801, 100))
    if ylim is not None:
        ax.set_ylim(*ylim)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.set_xlabel("Episode", labelpad=xlabel_pad)
    ax.set_ylabel(ylabel, labelpad=ylabel_pad)
    style_axes(ax)
    add_legend(ax, legend_loc)
    if axes_rect is None:
        fig.tight_layout(pad=0.2)
    save_checked(fig, paper_path, dpi=dpi)
    plt.close(fig)


def load_test_values(test_dir: Path, metric: str, algorithm: str) -> np.ndarray:
    values = []
    for seed_dir in sorted(test_dir.glob("seed_*")):
        path = seed_dir / f"{metric}_{algorithm}.npy"
        if path.exists():
            values.append(np.load(path, allow_pickle=True).astype(float).ravel())
    if not values:
        raise FileNotFoundError(f"No {metric} arrays found for {algorithm} under {test_dir}")
    return np.concatenate(values)


def plot_cdf_figure(
    *,
    test_dir: Path,
    output_dir: Path,
    paper_name: str,
    algorithms: list[tuple[str, str, str, str]],
    metric: str,
    xlabel: str,
    axes_rect: list[float] | None,
    figsize: tuple[float, float],
    dpi: int,
    xlabel_pad: float,
    ylabel_pad: float,
    xlim: tuple[float, float],
    legend_loc: str,
) -> None:
    values_by_algorithm = {
        algorithm: load_test_values(test_dir, metric, algorithm)
        for algorithm, _label, _color, _linestyle in algorithms
    }
    plot_paper_cdf_from_values(
        values_by_algorithm=values_by_algorithm,
        style_dir=output_dir,
        paper_path=None,
        algorithms=algorithms,
        xlabel=xlabel,
        output_stem=Path(paper_name).stem,
        axes_rect=axes_rect,
        figsize=figsize,
        dpi=dpi,
        xlabel_pad=xlabel_pad,
        ylabel_pad=ylabel_pad,
        xlim=xlim,
        legend_loc=legend_loc,
    )


def read_lambda_summary(lambda_dir: Path) -> list[dict[str, str]]:
    candidates = [
        lambda_dir / "lambda_sweep_summary" / "summary.csv",
        lambda_dir / "lambda_sweep_summary" / "lambda_sweep_summary.csv",
        lambda_dir / "summary.csv",
        lambda_dir / "lambda_sweep_summary.csv",
    ]
    for path in candidates:
        if path.exists():
            with path.open("r", newline="", encoding="utf-8") as handle:
                return list(csv.DictReader(handle))
    raise FileNotFoundError("Cannot find lambda sweep summary in " + str(lambda_dir))


def lambda_metric_table(
    lambda_dir: Path,
    algorithms: list[tuple[str, str, str, str]],
    metric: str,
) -> tuple[list[float], dict[str, list[float]]]:
    rows = read_lambda_summary(lambda_dir)
    if not rows:
        raise ValueError(f"Empty lambda summary under {lambda_dir}")

    alg_names = [item[0] for item in algorithms]
    if "algorithm" in rows[0]:
        lambdas = sorted({float(row.get("lambda_rate") or row.get("sweep_value") or row.get("lambda")) for row in rows})
        table = {alg: {lam: np.nan for lam in lambdas} for alg in alg_names}
        metric_key = f"{metric}_mean"
        for row in rows:
            alg = row.get("algorithm")
            if alg not in table:
                continue
            lam = float(row.get("lambda_rate") or row.get("sweep_value") or row.get("lambda"))
            table[alg][lam] = float(row[metric_key])
        return lambdas, {alg: [table[alg][lam] for lam in lambdas] for alg in alg_names}

    lambdas = sorted({float(row["lambda"]) for row in rows})
    table = {alg: {lam: np.nan for lam in lambdas} for alg in alg_names}
    for row in rows:
        lam = float(row["lambda"])
        for alg in alg_names:
            key = f"{metric}_{alg}"
            if key in row and row[key] != "":
                table[alg][lam] = float(row[key])
    return lambdas, {alg: [table[alg][lam] for lam in lambdas] for alg in alg_names}


def padded_ylim(values_by_alg: dict[str, list[float]], *, lower: float | None = None) -> tuple[float, float]:
    values = np.asarray([value for values in values_by_alg.values() for value in values], dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (0.0, 1.0)
    y_min = float(np.min(values)) if lower is None else float(lower)
    y_max = float(np.max(values))
    span = max(y_max - y_min, 1.0)
    return y_min, y_max + max(0.08 * span, 0.25)


def plot_lambda_figure(
    *,
    lambda_dir: Path,
    paper_path: Path,
    algorithms: list[tuple[str, str, str, str]],
    metric: str,
    ylabel: str,
    axes_rect: list[float] | None,
    figsize: tuple[float, float],
    dpi: int,
    xlabel_pad: float,
    ylabel_pad: float,
    ylim: tuple[float, float] | None,
    legend_loc: str,
) -> None:
    lambdas, values_by_alg = lambda_metric_table(lambda_dir, algorithms, metric)
    if axes_rect is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_axes(axes_rect)

    for algorithm, label, color, linestyle in algorithms:
        ax.plot(
            lambdas,
            values_by_alg[algorithm],
            color=color,
            linestyle=linestyle,
            linewidth=1.5,
            marker=LAMBDA_MARKERS.get(algorithm, "o"),
            label=label,
        )

    ax.set_xlim(50, 250)
    ax.set_xticks(lambdas)
    ax.set_xlabel("Packet arrival rate (packets/s)", labelpad=xlabel_pad)
    ax.set_ylabel(ylabel, labelpad=ylabel_pad)
    ax.set_ylim(*(ylim or padded_ylim(values_by_alg, lower=0.0)))
    style_axes(ax)
    add_legend(ax, legend_loc)
    if axes_rect is None:
        fig.tight_layout(pad=0.2)
    save_checked(fig, paper_path, dpi=dpi)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--test-dir", default=DEFAULT_TEST_DIR)
    parser.add_argument("--lambda-dir", default=DEFAULT_LAMBDA_DIR)
    parser.add_argument("--paper-figures-dir", default=DEFAULT_PAPER_FIGURES_DIR)
    parser.add_argument("--max-mc", type=int, default=50)
    parser.add_argument("--rolling-window", type=int, default=20)
    parser.add_argument("--interval", type=int, default=20)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--fig-width", type=float, default=5.0)
    parser.add_argument("--fig-height", type=float, default=4.0)
    parser.add_argument(
        "--axes-rect",
        type=float,
        nargs=4,
        default=None,
        metavar=("LEFT", "BOTTOM", "WIDTH", "HEIGHT"),
        help="Optional manual axes rectangle. By default, use JLK-style fig.tight_layout().",
    )
    parser.add_argument("--xlabel-pad", type=float, default=4.0)
    parser.add_argument("--ylabel-pad", type=float, default=4.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()

    train_dir = Path(args.train_dir)
    test_dir = Path(args.test_dir)
    lambda_dir = Path(args.lambda_dir)
    paper_figures_dir = Path(args.paper_figures_dir)
    figsize = (args.fig_width, args.fig_height)
    axes_rect = None if args.axes_rect is None else [float(x) for x in args.axes_rect]

    training_figures = [
        (
            "return",
            "Average E2E Delay (ms)",
            "average delay.pdf",
            (8, 16),
            [8, 10, 12, 14, 16],
            "upper right",
        ),
        (
            "throughput",
            "Average Throughput (Mbps)",
            "average throughput.pdf",
            (6, 18),
            [6, 8, 10, 12, 14, 16, 18],
            "lower right",
        ),
        (
            "average_queue_delay",
            "Average Queueing Delay (ms)",
            "average queuing delay.pdf",
            (1, 7),
            [1, 2, 3, 4, 5, 6, 7],
            "center right",
        ),
        (
            "average_back_delay",
            "Average Backoff Delay (ms)",
            "average back delay.pdf",
            (0, 3),
            [0, 1, 2, 3],
            "lower left",
        ),
        (
            "average_link_delay",
            "Average Link Delay (ms)",
            "average link delay.pdf",
            (3, 11),
            [3, 5, 7, 9, 11],
            "upper right",
        ),
    ]
    for metric, ylabel, paper_name, ylim, yticks, legend_loc in training_figures:
        plot_training_figure(
            train_dir=train_dir,
            paper_path=paper_figures_dir / paper_name,
            algorithms=DEFAULT_ALGORITHMS,
            metric=metric,
            ylabel=ylabel,
            axes_rect=axes_rect,
            figsize=figsize,
            dpi=args.dpi,
            max_mc=args.max_mc,
            rolling_window=args.rolling_window,
            interval=args.interval,
            xlabel_pad=args.xlabel_pad,
            ylabel_pad=args.ylabel_pad,
            ylim=ylim,
            yticks=yticks,
            legend_loc=legend_loc,
        )

    cdf_figures = [
        (
            "return",
            "Average E2E Delay (ms)",
            "delay cdf.pdf",
            (5, 25),
            "lower right",
        ),
        (
            "throughput",
            "Average Throughput (Mbps)",
            "throughput cdf.pdf",
            (0, 15),
            "lower right",
        ),
    ]
    for metric, xlabel, paper_name, xlim, legend_loc in cdf_figures:
        plot_cdf_figure(
            test_dir=test_dir,
            output_dir=paper_figures_dir,
            paper_name=paper_name,
            algorithms=DEFAULT_ALGORITHMS,
            metric=metric,
            xlabel=xlabel,
            axes_rect=axes_rect,
            figsize=figsize,
            dpi=args.dpi,
            xlabel_pad=args.xlabel_pad,
            ylabel_pad=args.ylabel_pad,
            xlim=xlim,
            legend_loc=legend_loc,
        )

    lambda_figures = [
        (
            "delay",
            "Average E2E Delay (ms)",
            "delay with different lambda.pdf",
            (0, 60),
            "upper left",
        ),
        (
            "throughput",
            "Average Throughput (Mbps)",
            "throughput with different lambda.pdf",
            (4, 16),
            "lower right",
        ),
    ]
    for metric, ylabel, paper_name, ylim, legend_loc in lambda_figures:
        plot_lambda_figure(
            lambda_dir=lambda_dir,
            paper_path=paper_figures_dir / paper_name,
            algorithms=DEFAULT_ALGORITHMS,
            metric=metric,
            ylabel=ylabel,
            axes_rect=axes_rect,
            figsize=figsize,
            dpi=args.dpi,
            xlabel_pad=args.xlabel_pad,
            ylabel_pad=args.ylabel_pad,
            ylim=ylim,
            legend_loc=legend_loc,
        )

    for path in sorted(paper_figures_dir.glob("*.pdf")):
        if path.name in {item[2] for item in training_figures + cdf_figures + lambda_figures}:
            print(f"[OK] {path}: {path.stat().st_size} bytes")
    print(f"[INFO] axes_rect={axes_rect}, figsize={figsize}, max_mc={args.max_mc}")


if __name__ == "__main__":
    main()
