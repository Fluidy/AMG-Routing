"""
Plot satellite-sweep results from CSV.

This script is intentionally separated from the simulation runner.
Run the experiment first:

    python scripts/test.py density satellite

Then plot from the saved summary CSV:

    python scripts/plot.py density-satellite --results-dir results/test/density_satellite

Input:
    satellite_sweep_summary.csv

Outputs:
    satellite_sweep_e2e_delay.png
    satellite_sweep_throughput.png
    satellite_sweep_packet_loss.png
"""

import argparse
import csv
from pathlib import Path

from amg_routing.runtime import set_runtime_env_defaults

set_runtime_env_defaults(1)

import numpy as np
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

DEFAULT_ALG_ORDER = list(PUBLIC_MAIN_ALGORITHMS)


def read_summary(csv_path):
    rows = []
    with Path(csv_path).open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["sat_count"] = int(row["sat_count"])
            row["algorithm"] = canonical_algorithm(row["algorithm"])
            for key in [
                "delay_mean", "delay_std", "delay_sem",
                "throughput_mean", "throughput_std", "throughput_sem",
                "loss_rate_mean", "loss_rate_std",
            ]:
                if key in row and row[key] not in ("", None):
                    row[key] = float(row[key])
            rows.append(row)
    return rows


def plot_grouped_bar(rows, metric_key, ylabel, out_prefix, algorithms):
    sat_counts = sorted(set(int(r["sat_count"]) for r in rows))
    by_alg = {alg: {} for alg in algorithms}

    for r in rows:
        alg = r["algorithm"]
        if alg not in by_alg:
            continue
        sat_count = int(r["sat_count"])
        by_alg[alg][sat_count] = float(r[metric_key])

    x = np.arange(len(sat_counts), dtype=float)
    width = 0.8 / max(len(algorithms), 1)

    fig, ax = plt.subplots(figsize=QUICKLOOK_BAR_FIGSIZE)

    for i, alg in enumerate(algorithms):
        vals = [by_alg[alg].get(c, np.nan) for c in sat_counts]
        offset = (i - (len(algorithms) - 1) / 2.0) * width

        ax.bar(
            x + offset,
            vals,
            width=width,
            label=quicklook_label(alg),
            **quicklook_bar_kwargs(alg),
        )

    ax.set_xlabel("Number of available satellites")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in sat_counts])
    style_quicklook_axes(ax, grid_axis="y")
    add_quicklook_legend(ax)
    save_quicklook_figure(fig, out_prefix)
    plt.close(fig)


def main():
    configure_quicklook_matplotlib()
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/test/density_satellite")
    parser.add_argument("--summary-csv", default=None)
    parser.add_argument("--algorithms", nargs="+", default=DEFAULT_ALG_ORDER,
                        choices=DEFAULT_ALG_ORDER)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    summary_csv = Path(args.summary_csv) if args.summary_csv else results_dir / "satellite_sweep_summary.csv"
    if not summary_csv.exists() and args.summary_csv is None:
        summary_csv = results_dir / "summary.csv"

    if not summary_csv.exists():
        raise FileNotFoundError(f"Cannot find summary CSV: {summary_csv}")

    rows = read_summary(summary_csv)
    if not rows:
        raise RuntimeError(f"No rows found in {summary_csv}")

    algorithms = [alg for alg in args.algorithms if any(r["algorithm"] == alg for r in rows)]

    print(f"[INFO] Reading {summary_csv}")
    print(f"[INFO] Algorithms: {algorithms}")

    plot_grouped_bar(
        rows,
        metric_key="delay_mean",
        ylabel="Average E2E Delay (ms)",
        out_prefix=results_dir / "satellite_sweep_e2e_delay",
        algorithms=algorithms,
    )

    plot_grouped_bar(
        rows,
        metric_key="throughput_mean",
        ylabel="Average Throughput (Mbps)",
        out_prefix=results_dir / "satellite_sweep_throughput",
        algorithms=algorithms,
    )

    plot_grouped_bar(
        rows,
        metric_key="loss_rate_mean",
        ylabel="Packet Loss Rate",
        out_prefix=results_dir / "satellite_sweep_packet_loss",
        algorithms=algorithms,
    )


if __name__ == "__main__":
    main()
