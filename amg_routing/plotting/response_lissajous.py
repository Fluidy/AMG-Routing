"""Plot response-ready Lissajous UAV mobility bars."""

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
from amg_routing.plotting.layout import add_curve_matched_axes


DEFAULT_DEFAULT_DIR = "results/test/default_cdf_multiseed"
DEFAULT_LISSAJOUS_DIR = "results/test/uav_lissajous"
DEFAULT_OUTPUT_DIR = "results/figures"

ALGORITHMS = [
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

SCENARIOS = [
    ("Default", "default"),
    ("Lissajous", "lissajous"),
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
    for filename in ("multiseed_summary.csv", "summary.csv", "default_cdf_summary.csv"):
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
    row = rows.iloc[0]
    column = f"{metric}_mean"
    if column in row:
        return float(row[column])
    if metric in row:
        return float(row[metric])
    raise KeyError(f"Missing metric column {column!r} in summary.")


def metric_sem(summary: pd.DataFrame, algorithm: str, metric: str) -> float:
    rows = summary[summary["algorithm"] == algorithm]
    if rows.empty:
        return float("nan")
    column = f"{metric}_sem"
    return float(rows.iloc[0][column]) if column in rows.columns else 0.0


def style_axes(ax: plt.Axes) -> None:
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    ax.tick_params(width=0.8, length=3.5, direction="in", pad=6)


def add_legend(fig: plt.Figure, handles, labels) -> None:
    legend = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=len(ALGORITHMS),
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
    metric: str,
    ylabel: str,
    output_stem: str,
    output_dir: Path,
    dpi: int,
    error_bars: str,
    figsize: tuple[float, float],
    include_default: bool,
    ylim: tuple[float, float],
    yticks: np.ndarray,
) -> None:
    scenarios = SCENARIOS if include_default else [("Lissajous", "lissajous")]

    fig = plt.figure(figsize=figsize)
    ax = add_curve_matched_axes(fig)
    if include_default:
        labels = [label for label, _ in scenarios]
        x = np.arange(len(labels), dtype=float)
        width = 0.76 / len(ALGORITHMS)
        for index, algorithm in enumerate(ALGORITHMS):
            offsets = x + (index - (len(ALGORITHMS) - 1) / 2.0) * width
            values = [metric_value(summaries[key], algorithm, metric) for _, key in scenarios]
            yerr = None
            if error_bars == "sem":
                yerr = [metric_sem(summaries[key], algorithm, metric) for _, key in scenarios]
            ax.bar(
                offsets,
                values,
                width=width,
                yerr=yerr,
                capsize=2 if yerr is not None else 0,
                color=COLORS[algorithm],
                edgecolor="black",
                linewidth=0.8,
                hatch=HATCHES[algorithm],
                label=LABELS[algorithm],
            )
        ax.set_xlim(-0.5, len(scenarios) - 0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
    else:
        x = np.arange(len(ALGORITHMS), dtype=float)
        values = [metric_value(summaries["lissajous"], algorithm, metric) for algorithm in ALGORITHMS]
        yerr = None
        if error_bars == "sem":
            yerr = [metric_sem(summaries["lissajous"], algorithm, metric) for algorithm in ALGORITHMS]
        for index, (algorithm, value) in enumerate(zip(ALGORITHMS, values)):
            ax.bar(
                x[index],
                value,
                width=0.62,
                yerr=None if yerr is None else yerr[index],
                capsize=2 if yerr is not None else 0,
                color=COLORS[algorithm],
                edgecolor="black",
                linewidth=0.8,
                hatch=HATCHES[algorithm],
            )
        ax.set_xlim(-0.6, len(ALGORITHMS) - 0.4)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[algorithm] for algorithm in ALGORITHMS])

    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_ylabel(ylabel)
    style_axes(ax)
    if include_default:
        handles, labels = ax.get_legend_handles_labels()
        add_legend(fig, handles, labels)

    save_checked(fig, output_dir / f"{output_stem}.pdf", dpi=dpi)
    plt.close(fig)


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--default-results-dir", default=DEFAULT_DEFAULT_DIR)
    parser.add_argument("--lissajous-results-dir", default=DEFAULT_LISSAJOUS_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--include-default",
        action="store_true",
        help="Also include the default UAV mobility setting as a second x-axis scenario.",
    )
    parser.add_argument(
        "--error-bars",
        choices=["none", "sem"],
        default="none",
        help="Use none for single-seed bars; sem uses the summary *_sem columns when available.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--fig-width", type=float, default=5.0)
    parser.add_argument("--fig-height", type=float, default=4.0)
    return parser.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    configure_matplotlib()

    summaries = {"lissajous": read_summary(Path(args.lissajous_results_dir))}
    if args.include_default:
        summaries["default"] = read_summary(Path(args.default_results_dir))

    output_dir = Path(args.output_dir)
    figsize = (args.fig_width, args.fig_height)

    plot_metric(
        summaries=summaries,
        metric="delay",
        ylabel="Average E2E Delay (ms)",
        output_stem="lissajous_delay_bar",
        output_dir=output_dir,
        dpi=args.dpi,
        error_bars=args.error_bars,
        figsize=figsize,
        include_default=args.include_default,
        ylim=(0, 18),
        yticks=np.arange(0, 19, 3),
    )
    plot_metric(
        summaries=summaries,
        metric="throughput",
        ylabel="Average Throughput (Mbps)",
        output_stem="lissajous_throughput_bar",
        output_dir=output_dir,
        dpi=args.dpi,
        error_bars=args.error_bars,
        figsize=figsize,
        include_default=args.include_default,
        ylim=(0, 12),
        yticks=np.arange(0, 13, 2),
    )
    print(f"[OK] Saved response Lissajous figures to {output_dir}")


if __name__ == "__main__":
    main()
