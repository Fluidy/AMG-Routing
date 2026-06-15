"""Plot 1x AMG ablation results from a standard summary CSV."""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from amg_routing.names import ABLATION_ALGORITHMS, SHORTEST_PATH, canonical_algorithm
from amg_routing.plotting.quicklook_style import (
    configure_quicklook_matplotlib,
    quicklook_bar_kwargs,
    quicklook_label,
    save_quicklook_figure,
    style_quicklook_axes,
)


METRICS = (
    ("delay", "Average E2E delay", "ablation_delay"),
    ("throughput", "Throughput", "ablation_throughput"),
    ("loss_rate", "Packet loss rate", "ablation_loss_rate"),
)


def tick_label(label: str) -> str:
    """Wrap long algorithm names at natural separators for bar charts."""
    normalized = label.replace("/", "/ ").replace("-", "- ")
    lines = textwrap.wrap(
        normalized,
        width=14,
        break_long_words=False,
        break_on_hyphens=False,
    )
    if not lines:
        return label
    return "\n".join(line.replace("/ ", "/").replace("- ", "-") for line in lines)


def resolve_summary_path(results_dir: Path, summary_csv: str | None) -> Path:
    if summary_csv:
        path = Path(summary_csv)
        if path.exists():
            return path
        raise FileNotFoundError(f"Cannot find summary CSV: {path}")

    candidates = [
        results_dir / "summary.csv",
        results_dir / "ablation_1x_multiseed_summary.csv",
        results_dir / "ablation_1x_summary.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Cannot find any ablation summary CSV in {results_dir}")


def plot_metric(summary: pd.DataFrame, metric: str, ylabel: str, out_base: Path, algorithms: list[str]) -> None:
    algs = [alg for alg in algorithms if alg in set(summary["algorithm"])]
    if not algs:
        raise RuntimeError("No requested ablation algorithms are present in the summary CSV.")

    x = np.arange(len(algs), dtype=float)
    means = []
    for alg in algs:
        row = summary[summary["algorithm"] == alg].iloc[0]
        means.append(float(row[f"{metric}_mean"]))

    fig_width = max(7.2, 1.35 * len(algs) + 1.8)
    fig, ax = plt.subplots(figsize=(fig_width, 5.0))
    ax.bar(x, means, color=[quicklook_bar_kwargs(alg).get("color") for alg in algs])
    ax.set_xticks(x)
    rotation = 35 if len(algs) > 4 else 0
    alignment = "right" if rotation else "center"
    ax.set_xticklabels(
        [tick_label(quicklook_label(alg)) for alg in algs],
        rotation=rotation,
        ha=alignment,
    )
    ax.tick_params(axis="x", labelsize=10)
    ax.set_ylabel(ylabel)
    style_quicklook_axes(ax, grid_axis="y")
    bottom = 0.38 if len(algs) > 4 else 0.18
    fig.subplots_adjust(left=0.13, right=0.98, bottom=bottom, top=0.96)
    save_quicklook_figure(fig, out_base, tight=False)
    plt.close(fig)


def main() -> None:
    configure_quicklook_matplotlib()
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--summary-csv", default=None)
    parser.add_argument("--algorithms", nargs="+", default=[SHORTEST_PATH, *ABLATION_ALGORITHMS])
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    summary_path = resolve_summary_path(results_dir, args.summary_csv)
    summary = pd.read_csv(summary_path)
    summary["algorithm"] = summary["algorithm"].map(canonical_algorithm)
    algorithms = [canonical_algorithm(a) for a in args.algorithms]

    for metric, ylabel, output_stem in METRICS:
        plot_metric(summary, metric, ylabel, results_dir / output_stem, algorithms)
    print(f"[OK] Saved ablation figures to {results_dir}")


if __name__ == "__main__":
    main()
