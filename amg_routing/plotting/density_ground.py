"""
Plot baseline-preserving ground-node-density sweep results.

Usage:
    python scripts/plot.py density-ground --results-dir results/test/density_ground
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from amg_routing.algorithms.registry import PUBLIC_MAIN_ALGORITHMS
from amg_routing.names import (
    canonical_algorithm,
)
from amg_routing.plotting.quicklook_style import (
    QUICKLOOK_BAR_FIGSIZE,
    add_quicklook_legend,
    configure_quicklook_matplotlib,
    quicklook_bar_kwargs,
    quicklook_label,
    save_quicklook_figure,
    style_quicklook_axes,
)

ALG_ORDER = list(PUBLIC_MAIN_ALGORITHMS)


def plot_metric(df, metric, ylabel, out_base):
    ground_counts = sorted(df["ground_per_grid"].unique())
    algs = [a for a in ALG_ORDER if a in set(df["algorithm"])]
    x = np.arange(len(ground_counts), dtype=float)
    width = 0.8 / max(len(algs), 1)

    fig, ax = plt.subplots(figsize=QUICKLOOK_BAR_FIGSIZE)
    for i, alg in enumerate(algs):
        means = []
        for c in ground_counts:
            row = df[(df["ground_per_grid"] == c) & (df["algorithm"] == alg)]
            if len(row) == 0:
                means.append(np.nan)
            else:
                means.append(float(row.iloc[0][f"{metric}_mean"]))

        offset = (i - (len(algs) - 1) / 2.0) * width
        ax.bar(x + offset, means, width=width, label=quicklook_label(alg), **quicklook_bar_kwargs(alg))

    ax.set_xlabel("Number of ground nodes per ground grid")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in ground_counts])
    style_quicklook_axes(ax, grid_axis="y")
    add_quicklook_legend(ax)
    save_quicklook_figure(fig, out_base)
    plt.close(fig)


def main():
    configure_quicklook_matplotlib()
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    summary_csv = results_dir / "ground_sweep_summary.csv"
    if not summary_csv.exists():
        summary_csv = results_dir / "summary.csv"
    if not summary_csv.exists():
        raise FileNotFoundError(f"Cannot find summary CSV: {summary_csv}")

    df = pd.read_csv(summary_csv)
    df["algorithm"] = df["algorithm"].map(canonical_algorithm)
    plot_metric(df, "delay", "Average E2E delay", results_dir / "delay_with_different_ground_density")
    plot_metric(df, "throughput", "Throughput", results_dir / "throughput_with_different_ground_density")
    plot_metric(df, "loss_rate", "Packet loss rate", results_dir / "loss_rate_with_different_ground_density")
    print(f"[OK] Saved figures to {results_dir}")


if __name__ == "__main__":
    main()
