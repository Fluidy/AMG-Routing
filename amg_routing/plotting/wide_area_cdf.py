"""Create paper-style CDF figures for one wide-area traffic load."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# Plotting does not benefit from BLAS parallelism, and keeping it single-threaded
# avoids competing with concurrently running simulation workers on Windows.
for _thread_env in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thread_env, "1")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from amg_routing.names import canonical_algorithm
from amg_routing.plotting.paper_style import (
    DEFAULT_ALGORITHMS,
    add_paper_legend,
    configure_matplotlib,
    save_checked,
    style_axes,
)
from amg_routing.results import read_csv


def _load_values(
    raw_csvs: list[Path],
    lambda_rate: float,
) -> dict[str, dict[str, np.ndarray]]:
    values = {
        algorithm: {"delay": [], "throughput": []}
        for algorithm, _label, _color, _linestyle in DEFAULT_ALGORITHMS
    }
    for raw_csv in raw_csvs:
        for row in read_csv(raw_csv):
            if str(row.get("status", "")).strip().lower() != "ok":
                continue
            row_rate = float(row.get("lambda_rate") or row.get("sweep_value"))
            if abs(row_rate - float(lambda_rate)) > 1e-9:
                continue
            algorithm = canonical_algorithm(row["algorithm"])
            if algorithm not in values:
                continue
            for metric in ("delay", "throughput"):
                value = float(row[metric])
                if np.isfinite(value):
                    values[algorithm][metric].append(value)

    arrays = {
        algorithm: {
            metric: np.asarray(metric_values, dtype=float)
            for metric, metric_values in by_metric.items()
        }
        for algorithm, by_metric in values.items()
    }
    missing = [
        algorithm
        for algorithm, by_metric in arrays.items()
        if any(metric_values.size == 0 for metric_values in by_metric.values())
    ]
    if missing:
        raise ValueError(
            f"No complete lambda={lambda_rate:g} CDF samples for: {', '.join(missing)}"
        )
    return arrays


def _plot_cdf(
    *,
    values_by_algorithm: dict[str, dict[str, np.ndarray]],
    metric: str,
    xlabel: str,
    xlim: tuple[float, float],
    xticks: np.ndarray,
    output_dir: Path,
    output_stem: str,
    figsize: tuple[float, float],
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    for algorithm, label, color, linestyle in DEFAULT_ALGORITHMS:
        values = np.sort(values_by_algorithm[algorithm][metric])
        probabilities = np.arange(1, values.size + 1, dtype=float) / float(values.size)
        ax.plot(
            values,
            probabilities,
            color=color,
            linestyle=linestyle,
            linewidth=1.5,
            label=label,
        )

    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.set_xlabel(xlabel, labelpad=4.0)
    ax.set_ylabel("CDF", labelpad=4.0)
    style_axes(ax)
    add_paper_legend(ax, "lower right")
    fig.tight_layout(pad=0.2)

    output_dir.mkdir(parents=True, exist_ok=True)
    save_checked(fig, output_dir / f"{output_stem}.pdf", dpi=dpi)
    fig.savefig(
        output_dir / f"{output_stem}.png",
        format="png",
        dpi=dpi,
        bbox_inches=None,
        pad_inches=0.0,
    )
    plt.close(fig)


def create_figures(
    *,
    results_dir: Path,
    output_dir: Path,
    lambda_rate: float,
    figsize: tuple[float, float] = (5.0, 4.0),
    dpi: int = 600,
    delay_xlim: tuple[float, float] = (15.0, 125.0),
    throughput_xlim: tuple[float, float] = (0.0, 2.6),
) -> None:
    seed_raw_csvs = sorted(results_dir.glob("seed_*/raw_results.csv"))
    raw_csvs = seed_raw_csvs or [results_dir / "raw_results.csv"]
    missing_raw_csvs = [path for path in raw_csvs if not path.exists()]
    if missing_raw_csvs:
        raise FileNotFoundError(
            "Missing raw wide-area results: "
            + ", ".join(str(path) for path in missing_raw_csvs)
        )

    configure_matplotlib()
    values = _load_values(raw_csvs, lambda_rate)
    rate_label = f"{lambda_rate:g}".replace(".", "p")

    _plot_cdf(
        values_by_algorithm=values,
        metric="delay",
        xlabel="Average E2E Delay (ms)",
        xlim=delay_xlim,
        xticks=np.arange(
            np.ceil(delay_xlim[0] / 20.0) * 20.0,
            delay_xlim[1] + 1e-9,
            20.0,
        ),
        output_dir=output_dir,
        output_stem=f"wide_area_lambda{rate_label}_delay_cdf",
        figsize=figsize,
        dpi=dpi,
    )
    _plot_cdf(
        values_by_algorithm=values,
        metric="throughput",
        xlabel="Average Throughput (Mbps)",
        xlim=throughput_xlim,
        xticks=np.arange(
            np.ceil(throughput_xlim[0] / 0.5) * 0.5,
            throughput_xlim[1] + 1e-9,
            0.5,
        ),
        output_dir=output_dir,
        output_stem=f"wide_area_lambda{rate_label}_throughput_cdf",
        figsize=figsize,
        dpi=dpi,
    )

    for algorithm, label, _color, _linestyle in DEFAULT_ALGORITHMS:
        print(f"[INFO] {label}: {values[algorithm]['delay'].size} samples")
    print(f"[INFO] Wrote wide-area lambda={lambda_rate:g} CDFs to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        default="results/test/wide_area_600km_nonsaturated",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--lambda-rate", type=float, default=50.0)
    parser.add_argument("--fig-width", type=float, default=5.0)
    parser.add_argument("--fig-height", type=float, default=4.0)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--delay-xlim", type=float, nargs=2, default=(15.0, 125.0))
    parser.add_argument("--throughput-xlim", type=float, nargs=2, default=(0.0, 2.6))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else results_dir / "figures"
    )
    create_figures(
        results_dir=results_dir,
        output_dir=output_dir,
        lambda_rate=args.lambda_rate,
        figsize=(args.fig_width, args.fig_height),
        dpi=args.dpi,
        delay_xlim=tuple(args.delay_xlim),
        throughput_xlim=tuple(args.throughput_xlim),
    )


if __name__ == "__main__":
    main()
