"""Plot topology-generalization bars from density, mobility, and scale tests."""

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


DEFAULT_DEFAULT_DIR = "results/test/default_cdf_multiseed"
DEFAULT_LISSAJOUS_DIR = "results/test/uav_lissajous"
DEFAULT_SATELLITE_DIR = "results/test/density_satellite"
DEFAULT_UAV_DIR = "results/test/density_uav"
DEFAULT_GROUND_DIR = "results/test/density_ground"
DEFAULT_SCALE_DIR = "results/test/scale_generalization"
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

SWEEP_SPECS = {
    "satellite": ("sat_count", ("satellite_sweep_summary.csv", "summary.csv")),
    "uav": ("uav_per_cube", ("uav_sweep_summary.csv", "summary.csv")),
    "ground": ("ground_per_grid", ("ground_sweep_summary.csv", "summary.csv")),
}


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


def read_algorithm_summary(results_dir: Path) -> pd.DataFrame:
    for filename in ("multiseed_summary.csv", "summary.csv", "default_cdf_summary.csv"):
        path = results_dir / filename
        if path.exists():
            df = pd.read_csv(path)
            df["algorithm"] = df["algorithm"].map(canonical_algorithm)
            return df
    raise FileNotFoundError(f"Cannot find summary CSV under {results_dir}")


def read_density_summary(results_dir: Path, sweep: str) -> pd.DataFrame:
    value_col, candidates = SWEEP_SPECS[sweep]
    for filename in candidates:
        path = results_dir / filename
        if path.exists():
            df = pd.read_csv(path)
            df["algorithm"] = df["algorithm"].map(canonical_algorithm)
            if value_col not in df.columns:
                raise ValueError(f"{path} does not contain required column {value_col!r}")
            return df
    tried = ", ".join(str(results_dir / name) for name in candidates)
    raise FileNotFoundError(f"Cannot find {sweep} summary CSV; tried {tried}")


def read_scale_summary(results_dir: Path) -> pd.DataFrame:
    for filename in ("scale_generalization_summary.csv", "summary.csv"):
        path = results_dir / filename
        if path.exists():
            df = pd.read_csv(path)
            df["algorithm"] = df["algorithm"].map(canonical_algorithm)
            if "scale_label" not in df.columns:
                raise ValueError(f"{path} does not contain required column 'scale_label'")
            return df
    raise FileNotFoundError(f"Cannot find scale summary CSV under {results_dir}")


def summary_metric(df: pd.DataFrame, algorithm: str, metric: str) -> float:
    rows = df[df["algorithm"] == algorithm]
    if rows.empty:
        return float("nan")
    return float(rows.iloc[0][f"{metric}_mean"])


def density_metric(df: pd.DataFrame, sweep: str, value: int, algorithm: str, metric: str) -> float:
    value_col = SWEEP_SPECS[sweep][0]
    rows = df[(df[value_col].astype(int) == int(value)) & (df["algorithm"] == algorithm)]
    if rows.empty:
        return float("nan")
    return float(rows.iloc[0][f"{metric}_mean"])


def scale_metric(df: pd.DataFrame, scale_label: str, algorithm: str, metric: str) -> float:
    rows = df[(df["scale_label"].astype(str) == scale_label) & (df["algorithm"] == algorithm)]
    if rows.empty:
        return float("nan")
    return float(rows.iloc[0][f"{metric}_mean"])


def build_rows(
    summaries: dict[str, pd.DataFrame],
    *,
    algorithms: list[str],
    include_lissajous: bool,
    drop_sat_2: bool,
    metric: str,
) -> tuple[list[str], dict[str, list[float]]]:
    default_label = "Base" if include_lissajous else "Default"
    scenarios: list[tuple[str, str, object]] = [(default_label, "default", None)]
    if include_lissajous:
        scenarios.append(("Mission", "lissajous", None))
    scenarios.extend(
        [
            ("Sat-1", "satellite", 1),
            ("UAV-2", "uav", 2),
            ("UAV-8", "uav", 8),
            ("Gnd-2", "ground", 2),
            ("Gnd-8", "ground", 8),
            ("2x", "scale", "2x"),
            ("3x", "scale", "3x"),
        ]
    )
    if not drop_sat_2:
        scenarios.insert(3 if include_lissajous else 2, ("Sat-2", "satellite", 2))

    labels = [label for label, _, _ in scenarios]
    values = {algorithm: [] for algorithm in algorithms}
    for _, kind, value in scenarios:
        for algorithm in algorithms:
            if kind in ("default", "lissajous"):
                metric_value = summary_metric(summaries[kind], algorithm, metric)
            elif kind in SWEEP_SPECS:
                metric_value = density_metric(summaries[kind], kind, int(value), algorithm, metric)
            elif kind == "scale":
                metric_value = scale_metric(summaries[kind], str(value), algorithm, metric)
            else:
                raise ValueError(f"Unknown scenario kind: {kind}")
            values[algorithm].append(metric_value)
    return labels, values


def style_axes(ax: plt.Axes) -> None:
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    ax.tick_params(width=0.8, length=3.5, direction="in", pad=6)


def add_group_separators(ax: plt.Axes, *, include_lissajous: bool, drop_sat_2: bool) -> None:
    positions = [0.5]
    if include_lissajous:
        positions.extend([1.5, 2.5 if drop_sat_2 else 3.5, 4.5 if drop_sat_2 else 5.5, 6.5 if drop_sat_2 else 7.5])
    else:
        positions.extend([1.5 if drop_sat_2 else 2.5, 3.5 if drop_sat_2 else 4.5, 5.5 if drop_sat_2 else 6.5])
    for xpos in positions:
        ax.axvline(xpos, color="0.7", linestyle="--", linewidth=0.8, zorder=0)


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
    metric: str,
    ylabel: str,
    output_stem: str,
    output_dir: Path,
    dpi: int,
    algorithms: list[str],
    include_lissajous: bool,
    drop_sat_2: bool,
    figsize: tuple[float, float],
    ylim: tuple[float, float],
    yticks: np.ndarray,
    legend_loc: str,
) -> None:
    x_labels, values = build_rows(
        summaries,
        algorithms=algorithms,
        include_lissajous=include_lissajous,
        drop_sat_2=drop_sat_2,
        metric=metric,
    )
    x = np.arange(len(x_labels), dtype=float)
    width = 0.76 / len(algorithms)

    fig = plt.figure(figsize=figsize)
    ax = add_curve_matched_axes(fig)
    for index, algorithm in enumerate(algorithms):
        y_values = values[algorithm]
        offsets = x + (index - (len(algorithms) - 1) / 2.0) * width
        for bar_index, (offset, value) in enumerate(zip(offsets, y_values)):
            ax.bar(
                float(offset),
                float(value),
                width=width,
                color=COLORS[algorithm],
                edgecolor="black",
                linewidth=0.8,
                hatch=HATCHES[algorithm],
                label=LABELS[algorithm] if bar_index == 0 else None,
            )

    ax.set_xlim(-0.5, len(x_labels) - 0.5)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel(ylabel)
    style_axes(ax)
    add_group_separators(ax, include_lissajous=include_lissajous, drop_sat_2=drop_sat_2)
    add_legend(ax, loc=legend_loc)

    save_checked(fig, output_dir / f"{output_stem}.pdf", dpi=dpi)
    plt.close(fig)


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--default-results-dir", default=DEFAULT_DEFAULT_DIR)
    parser.add_argument("--lissajous-results-dir", default=DEFAULT_LISSAJOUS_DIR)
    parser.add_argument("--satellite-results-dir", default=DEFAULT_SATELLITE_DIR)
    parser.add_argument("--uav-results-dir", default=DEFAULT_UAV_DIR)
    parser.add_argument("--ground-results-dir", default=DEFAULT_GROUND_DIR)
    parser.add_argument("--scale-results-dir", default=DEFAULT_SCALE_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--include-lissajous", action="store_true")
    parser.add_argument(
        "--drop-sat-2",
        action="store_true",
        help="Omit the Sat-2 scenario. This is implied by --include-lissajous unless --keep-sat-2 is set.",
    )
    parser.add_argument(
        "--keep-sat-2",
        action="store_true",
        help="Keep Sat-2 even when --include-lissajous is set, producing the full but more crowded bar figure.",
    )
    parser.add_argument(
        "--include-shortest-path",
        action="store_true",
        help="Include the static Dijkstra shortest-path baseline. By default, topology-generalization bars focus on learned policies.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--fig-width", type=float, default=5.0)
    parser.add_argument("--fig-height", type=float, default=4.0)
    return parser.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    configure_matplotlib()
    summaries = {
        "default": read_algorithm_summary(Path(args.default_results_dir)),
        "satellite": read_density_summary(Path(args.satellite_results_dir), "satellite"),
        "uav": read_density_summary(Path(args.uav_results_dir), "uav"),
        "ground": read_density_summary(Path(args.ground_results_dir), "ground"),
        "scale": read_scale_summary(Path(args.scale_results_dir)),
    }
    if args.include_lissajous:
        summaries["lissajous"] = read_algorithm_summary(Path(args.lissajous_results_dir))

    algorithms = ALL_ALGORITHMS if args.include_shortest_path else LEARNED_ALGORITHMS
    output_dir = Path(args.output_dir)
    figsize = (args.fig_width, args.fig_height)
    drop_sat_2 = args.drop_sat_2 or (args.include_lissajous and not args.keep_sat_2)
    suffix = "with_lissajous" if args.include_lissajous else "density_scale"
    if drop_sat_2:
        suffix = f"{suffix}_no_sat2"
    plot_metric(
        summaries=summaries,
        metric="delay",
        ylabel="Average E2E Delay (ms)",
        output_stem=f"topology_generalization_delay_{suffix}",
        output_dir=output_dir,
        dpi=args.dpi,
        algorithms=algorithms,
        include_lissajous=args.include_lissajous,
        drop_sat_2=drop_sat_2,
        figsize=figsize,
        ylim=(0, 30),
        yticks=np.arange(0, 31, 5),
        legend_loc="upper left",
    )
    plot_metric(
        summaries=summaries,
        metric="throughput",
        ylabel="Average Throughput (Mbps)",
        output_stem=f"topology_generalization_throughput_{suffix}",
        output_dir=output_dir,
        dpi=args.dpi,
        algorithms=algorithms,
        include_lissajous=args.include_lissajous,
        drop_sat_2=drop_sat_2,
        figsize=figsize,
        ylim=(0, 12),
        yticks=np.arange(0, 13, 2),
        legend_loc="upper right",
    )
    print(f"[OK] Saved topology-generalization figures to {output_dir}")


if __name__ == "__main__":
    main()
