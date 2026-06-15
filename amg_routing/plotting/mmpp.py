"""Plot MMPP traffic test results.

The default mode is a quick-look plot for checking generated results. Use
``--paper-style`` through ``scripts/plot.py paper-mmpp`` for publication figures.
"""

from __future__ import annotations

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
from amg_routing.paper_defaults import PAPER_FIGURES_DIR
from amg_routing.plotting.paper_style import (
    DEFAULT_ALGORITHMS,
    configure_matplotlib,
    plot_paper_cdf_from_values,
)
from amg_routing.plotting.quicklook_style import (
    QUICKLOOK_CDF_FIGSIZE,
    add_quicklook_legend,
    configure_quicklook_matplotlib,
    quicklook_label,
    quicklook_line_kwargs,
    save_quicklook_figure,
    style_quicklook_axes,
)

QUICKLOOK_ALGORITHMS = list(PUBLIC_MAIN_ALGORITHMS)


def prepare_raw(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.copy()
    raw["algorithm"] = raw["algorithm"].map(canonical_algorithm)
    if "status" not in raw.columns:
        raw["status"] = "ok"
    return raw


def metric_values(raw: pd.DataFrame, algorithm: str, metric: str) -> np.ndarray:
    candidates = ["delay", "return"] if metric == "delay" else [metric]
    column = next((name for name in candidates if name in raw.columns), None)
    if column is None:
        raise KeyError(f"Cannot find any of {candidates} in columns: {list(raw.columns)}")
    sub = raw[(raw["algorithm"] == algorithm) & (raw["status"].fillna("ok") == "ok")]
    values = pd.to_numeric(sub[column], errors="coerce").to_numpy(dtype=float)
    return np.sort(values[np.isfinite(values)])


def plot_paper_style_cdf(
    raw: pd.DataFrame,
    *,
    metric: str,
    xlabel: str,
    output_path: Path,
    xlim: tuple[float, float],
    dpi: int,
    figsize: tuple[float, float],
) -> None:
    values_by_algorithm = {
        algorithm: metric_values(raw, algorithm, metric)
        for algorithm, _label, _color, _linestyle in DEFAULT_ALGORITHMS
    }
    plot_paper_cdf_from_values(
        values_by_algorithm=values_by_algorithm,
        style_dir=output_path.parent,
        paper_path=None,
        algorithms=DEFAULT_ALGORITHMS,
        xlabel=xlabel,
        output_stem=output_path.stem,
        axes_rect=None,
        figsize=figsize,
        dpi=dpi,
        xlabel_pad=4.0,
        ylabel_pad=4.0,
        xlim=xlim,
        legend_loc="lower right",
    )


def plot_quicklook_cdf(
    raw: pd.DataFrame,
    *,
    metric: str,
    xlabel: str,
    output_stem: str,
    results_dir: Path,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=QUICKLOOK_CDF_FIGSIZE)
    plotted = False
    for algorithm in QUICKLOOK_ALGORITHMS:
        values = metric_values(raw, algorithm, metric)
        if values.size == 0:
            continue
        y_values = np.arange(1, values.size + 1, dtype=float) / float(values.size)
        ax.plot(
            values,
            y_values,
            linewidth=2.0,
            label=quicklook_label(algorithm),
            **quicklook_line_kwargs(algorithm),
        )
        plotted = True
    if not plotted:
        raise FileNotFoundError(f"No values for {metric!r} in {results_dir}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("CDF")
    style_quicklook_axes(ax)
    add_quicklook_legend(ax)
    save_quicklook_figure(fig, results_dir / output_stem, dpi=dpi)
    plt.close(fig)


def load_mmpp_raw_results(results_dir):
    raw_csv = results_dir / "mmpp_raw_results.csv"
    if raw_csv.exists():
        return pd.read_csv(raw_csv)

    seed_raw_paths = sorted(results_dir.glob("seed_*/mmpp_raw_results.csv"))
    if seed_raw_paths:
        frames = []
        for path in seed_raw_paths:
            frame = pd.read_csv(path)
            if "seed" not in frame.columns:
                try:
                    frame.insert(0, "seed", int(path.parent.name.split("_", 1)[1]))
                except (IndexError, ValueError):
                    frame.insert(0, "seed", path.parent.name)
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    standard_raw = results_dir / "raw_results.csv"
    if standard_raw.exists():
        raw = pd.read_csv(standard_raw)
        if {"delay", "throughput", "loss_rate", "status"}.issubset(raw.columns):
            return raw

    raise FileNotFoundError(
        f"Cannot find MMPP episode raw results under {results_dir}. "
        "Expected mmpp_raw_results.csv or seed_*/mmpp_raw_results.csv."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument(
        "--paper-style",
        action="store_true",
        help=f"Generate publication-style MMPP figures under {PAPER_FIGURES_DIR}.",
    )
    parser.add_argument(
        "--paper-figures-dir",
        default=None,
        help=f"Paper-style only: output directory for PDFs. Defaults to {PAPER_FIGURES_DIR}.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    raw = prepare_raw(load_mmpp_raw_results(results_dir))
    if not args.paper_style:
        configure_quicklook_matplotlib()
        if args.paper_figures_dir:
            print("[WARN] --paper-figures-dir is used only with --paper-style.")
        plot_quicklook_cdf(
            raw,
            metric="delay",
            xlabel="Average E2E delay (ms)",
            output_stem="cdf_delay_mmpp",
            results_dir=results_dir,
            dpi=args.dpi,
        )
        plot_quicklook_cdf(
            raw,
            metric="throughput",
            xlabel="Average throughput (Mbps)",
            output_stem="cdf_throughput_mmpp",
            results_dir=results_dir,
            dpi=args.dpi,
        )
        print(f"[OK] Saved quick-look MMPP figures to {results_dir}")
        return

    configure_matplotlib()
    paper_figures_dir = Path(args.paper_figures_dir or PAPER_FIGURES_DIR)
    plot_paper_style_cdf(
        raw,
        metric="delay",
        xlabel="Average E2E Delay (ms)",
        output_path=paper_figures_dir / "mmpp delay cdf.pdf",
        xlim=(5, 25),
        dpi=args.dpi,
        figsize=(5.0, 4.0),
    )
    plot_paper_style_cdf(
        raw,
        metric="throughput",
        xlabel="Average Throughput (Mbps)",
        output_path=paper_figures_dir / "mmpp throughput cdf.pdf",
        xlim=(0, 15),
        dpi=args.dpi,
        figsize=(5.0, 4.0),
    )
    print(f"[OK] Saved paper MMPP figures to {paper_figures_dir}")


if __name__ == "__main__":
    main()



