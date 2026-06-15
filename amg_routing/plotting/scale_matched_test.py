"""Plot matched-scale 1x/2x/3x test bars with a shared test seed."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path
from typing import Iterable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from amg_routing.names import (
    AMG_RANDOM_ID,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    SHORTEST_PATH,
    canonical_algorithm,
)
from amg_routing.paper_defaults import PAPER_FIGURES_DIR
from amg_routing.plotting.layout import add_curve_matched_axes


DEFAULT_1X_DIR = "results/test/default_cdf_multiseed"
DEFAULT_2X_DIR = "results/test/scale_matched_2x"
DEFAULT_3X_DIR = "results/test/scale_matched_3x"
DEFAULT_OUTPUT_DIR = PAPER_FIGURES_DIR

LEARNED_ALGORITHMS = [
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    AMG_RANDOM_ID,
]

ALL_ALGORITHMS = [
    SHORTEST_PATH,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    AMG_RANDOM_ID,
]

LABELS = {
    SHORTEST_PATH: "Dijkstra",
    DQN_WO_MAC_RANDOM_ID: "DQN",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "GAT",
    AMG_RANDOM_ID: "AMG",
}

COLORS = {
    SHORTEST_PATH: "tab:red",
    DQN_WO_MAC_RANDOM_ID: "tab:cyan",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "tab:green",
    AMG_RANDOM_ID: "tab:orange",
}

HATCHES = {
    SHORTEST_PATH: "",
    DQN_WO_MAC_RANDOM_ID: "///",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "\\\\\\",
    AMG_RANDOM_ID: "xxx",
}

SCALE_SPECS = [
    ("1x", DEFAULT_1X_DIR),
    ("2x", DEFAULT_2X_DIR),
    ("3x", DEFAULT_3X_DIR),
]


def configure_matplotlib() -> None:
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "font.family": "Times New Roman",
            "font.size": 12,
            "axes.labelsize": 12,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "hatch.linewidth": 0.8,
        }
    )


def read_summary(results_dir: Path) -> pd.DataFrame:
    for filename in ("summary.csv", "scale_generalization_summary.csv", "multiseed_summary.csv"):
        path = results_dir / filename
        if path.exists():
            summary = pd.read_csv(path)
            summary["algorithm"] = summary["algorithm"].map(canonical_algorithm)
            return summary
    raise FileNotFoundError(f"Cannot find summary CSV under {results_dir}")


def metric_value(summary: pd.DataFrame, algorithm: str, metric: str) -> float:
    rows = summary[summary["algorithm"] == algorithm]
    if rows.empty:
        return float("nan")
    return float(rows.iloc[0][f"{metric}_mean"])


def metric_sem(summary: pd.DataFrame, algorithm: str, metric: str) -> float:
    rows = summary[summary["algorithm"] == algorithm]
    if rows.empty:
        return float("nan")
    column = f"{metric}_sem"
    return float(rows.iloc[0][column]) if column in rows.columns else float("nan")


def style_axes(ax: plt.Axes) -> None:
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    ax.tick_params(width=0.8, length=3.5, direction="in", pad=6)


def add_legend(ax: plt.Axes, *, loc: str) -> None:
    legend = ax.legend(
        loc=loc,
        ncol=1,
        frameon=True,
        fancybox=False,
        framealpha=0.82,
        edgecolor="black",
        borderpad=0.32,
        labelspacing=0.22,
        handlelength=1.2,
        columnspacing=0.9,
    )
    legend.get_frame().set_linewidth(0.8)


def save_checked(fig: plt.Figure, pdf_path: Path, *, dpi: int) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_pdf = Path(tmp.name)
    try:
        fig.savefig(tmp_pdf, format="pdf", dpi=dpi, bbox_inches=None, pad_inches=0.0)
        data = tmp_pdf.read_bytes()
        if not data.startswith(b"%PDF") or b"%%EOF" not in data[-2048:]:
            raise RuntimeError(f"Generated invalid PDF: {tmp_pdf}")
        shutil.copyfile(tmp_pdf, pdf_path)
    finally:
        try:
            tmp_pdf.unlink()
        except FileNotFoundError:
            pass


def plot_metric(
    *,
    summaries: dict[str, pd.DataFrame],
    algorithms: list[str],
    metric: str,
    ylabel: str,
    output_stem: str,
    output_dir: Path,
    dpi: int,
    figsize: tuple[float, float],
    ylim: tuple[float, float],
    yticks: np.ndarray,
    legend_loc: str,
    error_bars: str,
) -> None:
    labels = [label for label, _ in SCALE_SPECS]
    x = np.arange(len(labels), dtype=float)
    width = 0.76 / len(algorithms)

    fig = plt.figure(figsize=figsize)
    ax = add_curve_matched_axes(fig)
    for index, algorithm in enumerate(algorithms):
        offsets = x + (index - (len(algorithms) - 1) / 2.0) * width
        values = [metric_value(summaries[label], algorithm, metric) for label in labels]
        yerr = None
        if error_bars == "sem":
            yerr = [metric_sem(summaries[label], algorithm, metric) for label in labels]
        for bar_index, (offset, value) in enumerate(zip(offsets, values)):
            ax.bar(
                float(offset),
                float(value),
                width=width,
                yerr=None if yerr is None else float(yerr[bar_index]),
                capsize=2 if yerr is not None else 0,
                color=COLORS[algorithm],
                edgecolor="black",
                linewidth=0.8,
                hatch=HATCHES[algorithm],
                label=LABELS[algorithm] if bar_index == 0 else None,
            )

    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    style_axes(ax)
    add_legend(ax, loc=legend_loc)

    save_checked(fig, output_dir / f"{output_stem}.pdf", dpi=dpi)
    plt.close(fig)


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale-1x-results-dir", default=DEFAULT_1X_DIR)
    parser.add_argument("--scale-2x-results-dir", default=DEFAULT_2X_DIR)
    parser.add_argument("--scale-3x-results-dir", default=DEFAULT_3X_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--include-shortest-path",
        action="store_true",
        help="Include Dijkstra. By default, matched-scale bars focus on learned policies.",
    )
    parser.add_argument("--error-bars", choices=["none", "sem"], default="none")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--fig-width", type=float, default=5.0)
    parser.add_argument("--fig-height", type=float, default=4.0)
    parser.add_argument("--delay-ymax", type=float, default=30.0)
    parser.add_argument("--throughput-ymax", type=float, default=12.0)
    return parser.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    configure_matplotlib()

    dirs = {
        "1x": Path(args.scale_1x_results_dir),
        "2x": Path(args.scale_2x_results_dir),
        "3x": Path(args.scale_3x_results_dir),
    }
    summaries = {label: read_summary(path) for label, path in dirs.items()}
    algorithms = ALL_ALGORITHMS if args.include_shortest_path else LEARNED_ALGORITHMS

    output_dir = Path(args.output_dir)
    figsize = (args.fig_width, args.fig_height)
    suffix = "with_dijkstra" if args.include_shortest_path else "learned"

    plot_metric(
        summaries=summaries,
        algorithms=algorithms,
        metric="delay",
        ylabel="Average E2E Delay (ms)",
        output_stem=f"matched_scale_test_delay_{suffix}",
        output_dir=output_dir,
        dpi=args.dpi,
        figsize=figsize,
        ylim=(0, args.delay_ymax),
        yticks=np.arange(0, args.delay_ymax + 0.1, 5),
        legend_loc="upper left",
        error_bars=args.error_bars,
    )
    plot_metric(
        summaries=summaries,
        algorithms=algorithms,
        metric="throughput",
        ylabel="Average Throughput (Mbps)",
        output_stem=f"matched_scale_test_throughput_{suffix}",
        output_dir=output_dir,
        dpi=args.dpi,
        figsize=figsize,
        ylim=(0, args.throughput_ymax),
        yticks=np.arange(0, args.throughput_ymax + 0.1, 2),
        legend_loc="upper right",
        error_bars=args.error_bars,
    )
    print(f"[OK] Saved matched-scale test figures to {output_dir}")


if __name__ == "__main__":
    main()
