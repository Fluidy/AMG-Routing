"""Plot hello-packet jitter sweep results."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from amg_routing.names import (
    AMG_RANDOM_ID,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    SHORTEST_PATH,
    canonical_algorithm,
    display_name,
)
from amg_routing.paper_defaults import PAPER_FIGURES_DIR
from amg_routing.plotting.layout import add_curve_matched_axes
from amg_routing.plotting.paper_style import (
    configure_matplotlib as configure_paper_matplotlib,
    save_checked as save_paper_figure,
    style_axes as style_paper_axes,
)
from amg_routing.plotting.quicklook_style import (
    QUICKLOOK_BAR_FIGSIZE,
    configure_quicklook_matplotlib,
    add_quicklook_legend,
    quicklook_bar_kwargs,
    quicklook_label,
    save_quicklook_figure,
    style_quicklook_axes,
)

DEFAULT_OUTPUT_DIR = PAPER_FIGURES_DIR

FIG1_ORDER = [
    SHORTEST_PATH,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    AMG_RANDOM_ID,
]

FIG1_LABELS = {
    SHORTEST_PATH: "Dijkstra",
    DQN_WO_MAC_RANDOM_ID: "DQN",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "GAT",
    AMG_RANDOM_ID: "AMG",
}

FIG1_COLORS = {
    SHORTEST_PATH: "tab:red",
    DQN_WO_MAC_RANDOM_ID: "tab:cyan",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "tab:green",
    AMG_RANDOM_ID: "tab:orange",
}

FIG1_HATCHES = {
    SHORTEST_PATH: "",
    DQN_WO_MAC_RANDOM_ID: "///",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "\\\\\\",
    AMG_RANDOM_ID: "xxx",
}


def fig1_label(algorithm: str) -> str:
    return FIG1_LABELS.get(algorithm, display_name(algorithm, short=True))


def configure_paper_bars() -> None:
    configure_paper_matplotlib()
    matplotlib.rcParams.update({"hatch.linewidth": 0.8})


def add_paper_bar_legend(ax, algs) -> None:
    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=len(algs),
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


def plot_metric(df, metric, ylabel, out_base, *, paper_style: bool = False):
    jitters = sorted(df["hello_jitter_ms"].unique())
    available = set(df["algorithm"])
    algs = [a for a in FIG1_ORDER if a in available]
    x = np.arange(len(jitters), dtype=float)
    width = 0.8 / max(len(algs), 1)

    if paper_style:
        fig = plt.figure(figsize=(5.0, 4.0))
        ax = add_curve_matched_axes(fig)
    else:
        fig, ax = plt.subplots(figsize=QUICKLOOK_BAR_FIGSIZE)

    max_mean = 0.0
    for i, alg in enumerate(algs):
        means = []
        for j in jitters:
            row = df[(df["hello_jitter_ms"] == j) & (df["algorithm"] == alg)]
            if len(row) == 0:
                means.append(np.nan)
            else:
                means.append(float(row.iloc[0][f"{metric}_mean"]))
        finite_means = [value for value in means if np.isfinite(value)]
        if finite_means:
            max_mean = max(max_mean, max(finite_means))

        offset = (i - (len(algs) - 1) / 2.0) * width
        bar_kwargs = {} if paper_style else quicklook_bar_kwargs(alg)
        ax.bar(
            x + offset,
            means,
            width=width,
            color=FIG1_COLORS.get(alg) if paper_style else bar_kwargs.pop("color", None),
            edgecolor="black",
            linewidth=0.8,
            hatch=FIG1_HATCHES.get(alg, ""),
            label=fig1_label(alg) if paper_style else quicklook_label(alg),
            **bar_kwargs,
        )

    ax.set_xlabel("Hello Packet Jitter Bound (ms)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(j)) if float(j).is_integer() else str(j) for j in jitters])
    if metric == "delay":
        ax.set_ylim(0, 20)
        ax.set_yticks(np.arange(0, 21, 5))
    elif metric == "throughput":
        ax.set_ylim(0, 12)
        ax.set_yticks(np.arange(0, 13, 2))
    elif max_mean > 0:
        ax.set_ylim(top=max_mean * 1.32)
    if paper_style:
        style_paper_axes(ax)
        add_paper_bar_legend(ax, algs)
        save_paper_figure(fig, out_base.with_suffix(".pdf"), dpi=300)
    else:
        style_quicklook_axes(ax, grid_axis="y")
        add_quicklook_legend(ax, ncol=2)
        save_quicklook_figure(fig, out_base)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--paper-style", action="store_true")
    args = parser.parse_args()

    if args.paper_style:
        configure_paper_bars()
    else:
        configure_quicklook_matplotlib()

    results_dir = Path(args.results_dir)
    summary_csv = results_dir / "hello_jitter_summary.csv"
    if not summary_csv.exists():
        summary_csv = results_dir / "summary.csv"
    if not summary_csv.exists():
        raise FileNotFoundError(f"Cannot find summary CSV: {summary_csv}")

    df = pd.read_csv(summary_csv)
    df["algorithm"] = df["algorithm"].map(canonical_algorithm)
    if args.paper_style:
        output_dir = Path(args.output_dir)
        plot_metric(
            df,
            "delay",
            "Average E2E Delay (ms)",
            output_dir / "hello_jitter_delay_bar",
            paper_style=True,
        )
        plot_metric(
            df,
            "throughput",
            "Average Throughput (Mbps)",
            output_dir / "hello_jitter_throughput_bar",
            paper_style=True,
        )
        print(f"[OK] Saved paper hello-jitter figures to {output_dir}")
        return

    plot_metric(df, "delay", "Average E2E Delay (ms)", results_dir / "delay_with_different_hello_jitter")
    plot_metric(df, "throughput", "Average Throughput (Mbps)", results_dir / "throughput_with_different_hello_jitter")
    plot_metric(df, "loss_rate", "Packet Loss Rate", results_dir / "loss_rate_with_different_hello_jitter")
    print(f"[OK] Saved quick-look hello-jitter figures to {results_dir}")


if __name__ == "__main__":
    main()
