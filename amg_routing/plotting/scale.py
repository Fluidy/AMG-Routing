import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from amg_routing.algorithms.registry import PUBLIC_MAIN_ALGORITHMS
from amg_routing.names import (
    algorithm_sort_key,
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

def plot_metric(df, metric, ylabel, out_prefix):
    scales = list(df["scale_label"].drop_duplicates())
    algs = [a for a in ALG_ORDER if a in set(df["algorithm"])]
    x = np.arange(len(scales))
    width = 0.8 / max(len(algs), 1)

    fig, ax = plt.subplots(figsize=QUICKLOOK_BAR_FIGSIZE)
    for i, alg in enumerate(algs):
        vals = []
        for s in scales:
            row = df[(df["scale_label"] == s) & (df["algorithm"] == alg)]
            vals.append(float(row[f"{metric}_mean"].iloc[0]) if len(row) else np.nan)
        ax.bar(
            x + (i - (len(algs)-1)/2) * width,
            vals,
            width,
            label=quicklook_label(alg),
            **quicklook_bar_kwargs(alg),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.set_xlabel("Network scale")
    ax.set_ylabel(ylabel)
    style_quicklook_axes(ax, grid_axis="y")
    add_quicklook_legend(ax)
    save_quicklook_figure(fig, out_prefix)
    plt.close(fig)

def main():
    configure_quicklook_matplotlib()
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/test/scale_generalization")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    summary_csv = results_dir / "scale_generalization_summary.csv"
    if not summary_csv.exists():
        summary_csv = results_dir / "summary.csv"
    if not summary_csv.exists():
        raise FileNotFoundError(f"Cannot find {summary_csv}")
    df = pd.read_csv(summary_csv)
    df["algorithm"] = df["algorithm"].map(canonical_algorithm)

    df["_scale_num"] = df["scale_label"].astype(str).str.replace("x", "", regex=False).astype(int)
    df["_alg_order"] = df["algorithm"].map(algorithm_sort_key)
    df = df.sort_values(["_scale_num", "_alg_order"])

    plot_metric(df, "delay", "Average E2E delay (ms)", str(results_dir / "delay_with_different_network_scale"))
    plot_metric(df, "throughput", "Throughput", str(results_dir / "throughput_with_different_network_scale"))
    plot_metric(df, "loss_rate", "Packet loss rate", str(results_dir / "loss_rate_with_different_network_scale"))
    print(f"[OK] Figures saved in {results_dir}")

if __name__ == "__main__":
    main()
