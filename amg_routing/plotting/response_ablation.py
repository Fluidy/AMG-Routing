"""Plot paper-ready AMG ablation bars."""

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
    AMG_SYNC_RANDOM_ID,
    AMG_WO_MAC_RANDOM_ID,
    GAT_NO_PE_RANDOM_ID,
    SHORTEST_PATH,
    canonical_algorithm,
)
from amg_routing.paper_defaults import PAPER_FIGURES_DIR
from amg_routing.plotting.layout import add_curve_matched_axes


DEFAULT_RESULTS_DIR = "results/test/ablation_1x"
DEFAULT_PAPER_FIGURES_DIR = PAPER_FIGURES_DIR

ABLATION_BARS = [
    (SHORTEST_PATH, "Dijkstra", "tab:red", ""),
    (GAT_NO_PE_RANDOM_ID, "AMG\nw/o PE", "tab:green", "\\\\\\"),
    (AMG_WO_MAC_RANDOM_ID, "AMG\nw/o MAC", "tab:cyan", "///"),
    (AMG_SYNC_RANDOM_ID, "AMG-\nSync", "tab:blue", "+++"),
    (AMG_RANDOM_ID, "AMG", "tab:orange", "xxx"),
]

METRICS = [
    ("delay", "Average E2E Delay (ms)", "delay ablation", (7, 17), np.arange(7, 18, 2)),
    ("throughput", "Average Throughput (Mbps)", "throughput ablation", (6, 12), np.arange(6, 13, 2)),
]

CONTRIBUTION_VARIANTS = [
    (GAT_NO_PE_RANDOM_ID, "AMG\nw/o PE", "tab:green", "\\\\\\"),
    (AMG_WO_MAC_RANDOM_ID, "AMG\nw/o MAC", "tab:cyan", "///"),
    (AMG_SYNC_RANDOM_ID, "AMG-\nSync", "tab:blue", "+++"),
    (SHORTEST_PATH, "Shortest\nPath", "0.82", "xx"),
]

DELAY_COMPONENTS = [
    ("link_delay", "Link", "tab:brown", "xxx"),
    ("backoff_delay", "Backoff", "tab:olive", "\\\\\\"),
    ("queue_delay", "Queueing", "tab:purple", "///"),
    ("sync_delay", "Sync", "tab:gray", "+++"),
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


def resolve_summary_path(results_dir: Path, summary_csv: Optional[str]) -> Path:
    if summary_csv:
        path = Path(summary_csv)
        if path.exists():
            return path
        candidate = results_dir / summary_csv
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Cannot find summary CSV: {path}")

    candidates = [
        results_dir / "summary.csv",
        results_dir / "ablation_1x_multiseed_summary.csv",
        results_dir / "ablation_1x_summary.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Cannot find ablation summary CSV in {results_dir}")


def load_summary(path: Path) -> pd.DataFrame:
    summary = pd.read_csv(path)
    summary["algorithm"] = summary["algorithm"].map(canonical_algorithm)
    return summary


def has_component_metrics(summary: pd.DataFrame) -> bool:
    return all(
        f"{metric}_mean" in summary.columns
        for metric, _, _, _ in DELAY_COMPONENTS
        if metric != "sync_delay"
    )


def enrich_summary_from_raw(results_dir: Path, summary: pd.DataFrame) -> pd.DataFrame:
    if has_component_metrics(summary):
        return summary

    for filename in ("raw_results.csv", "ablation_1x_raw_results.csv"):
        raw_path = results_dir / filename
        if not raw_path.exists():
            continue

        raw = pd.read_csv(raw_path)
        raw["algorithm"] = raw["algorithm"].map(canonical_algorithm)
        if "status" in raw.columns:
            raw = raw[raw["status"] == "ok"]

        required = {
            metric
            for metric, _, _, _ in DELAY_COMPONENTS
            if metric != "sync_delay"
        }
        if not required.issubset(raw.columns):
            continue
        if "sync_delay" not in raw.columns:
            raw["sync_delay"] = 0.0

        metrics = [metric for metric, _, _, _ in DELAY_COMPONENTS]
        grouped = raw.groupby("algorithm", as_index=False)[metrics].mean()
        enriched = summary.copy()
        for metric in metrics:
            column = f"{metric}_mean"
            if column not in enriched.columns:
                enriched[column] = np.nan
        for _, row in grouped.iterrows():
            mask = enriched["algorithm"] == row["algorithm"]
            for metric in metrics:
                enriched.loc[mask, f"{metric}_mean"] = float(row[metric])
        return enriched

    return summary


def metric_value(summary: pd.DataFrame, algorithm: str, metric: str) -> float:
    rows = summary[summary["algorithm"] == algorithm]
    if rows.empty:
        raise KeyError(f"Missing algorithm {algorithm!r} in ablation summary")
    column = f"{metric}_mean"
    if column not in summary.columns and metric == "sync_delay":
        return 0.0
    return float(rows.iloc[0][column])


def available_bars(summary: pd.DataFrame, bars: list[tuple[str, str, str, str]]) -> list[tuple[str, str, str, str]]:
    present = set(summary["algorithm"])
    return [bar for bar in bars if bar[0] in present]


def missing_algorithms(summary: pd.DataFrame, bars: list[tuple[str, str, str, str]]) -> list[str]:
    present = set(summary["algorithm"])
    return [algorithm for algorithm, _, _, _ in bars if algorithm not in present]


def style_axes(ax: plt.Axes) -> None:
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    ax.tick_params(width=0.8, length=3.5, direction="in", pad=6)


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
    summary: pd.DataFrame,
    *,
    metric: str,
    ylabel: str,
    output_stem: str,
    ylim: tuple[float, float],
    yticks: np.ndarray,
    output_dir: Path,
    dpi: int,
) -> None:
    bars = available_bars(summary, ABLATION_BARS)
    if not bars:
        print(f"[WARN] No algorithms available for {output_stem}; skipped.")
        return
    missing = missing_algorithms(summary, ABLATION_BARS)
    if missing:
        print(f"[WARN] Missing algorithms {missing}; plotting available bars for {output_stem}.")

    labels = [label for _, label, _, _ in bars]
    values = [metric_value(summary, algorithm, metric) for algorithm, _, _, _ in bars]
    x = np.arange(len(labels), dtype=float)

    fig = plt.figure(figsize=(5.0, 4.0))
    ax = add_curve_matched_axes(fig)
    for index, ((_, _, color, hatch), value) in enumerate(zip(bars, values)):
        ax.bar(
            x[index],
            value,
            width=0.62,
            color=color,
            edgecolor="black",
            linewidth=0.8,
            hatch=hatch,
        )

    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", labelsize=12)
    ax.set_ylabel(ylabel, labelpad=2)
    style_axes(ax)

    save_checked(fig, output_dir / f"{output_stem}.pdf", dpi=dpi)
    plt.close(fig)


def _plot_clipped_stack(
    ax: plt.Axes,
    xpos: float,
    values: list[float],
    width: float,
    positive_limit: float,
    *,
    reference: bool,
) -> float:
    if reference:
        positive_values = [max(float(value), 0.0) for value in values]
        positive_total = sum(positive_values)
        scale = positive_limit / positive_total if positive_total > positive_limit and positive_total > 0 else 1.0
        plot_values = [float(value) * scale if float(value) > 0 else float(value) for value in values]
    else:
        plot_values = [float(value) for value in values]

    positive_bottom = 0.0
    negative_bottom = 0.0
    total = float(sum(max(value, 0.0) for value in values))
    for value, (_, _, color, hatch) in zip(plot_values, DELAY_COMPONENTS):
        value = float(value)
        if value >= 0:
            if positive_bottom >= positive_limit:
                continue
            plot_height = min(value, positive_limit - positive_bottom)
            bottom = positive_bottom
            positive_bottom += plot_height
        else:
            if negative_bottom <= -positive_limit:
                continue
            plot_height = max(value, -positive_limit - negative_bottom)
            bottom = negative_bottom
            negative_bottom += plot_height

        if abs(plot_height) <= 0:
            continue
        ax.bar(
            xpos,
            plot_height,
            bottom=bottom,
            width=width,
            color=color,
            edgecolor="black",
            linewidth=0.8,
            hatch=hatch,
            zorder=3,
        )
    return total


def plot_bidirectional_contribution(
    summary: pd.DataFrame,
    *,
    output_dir: Path,
    dpi: int,
) -> None:
    if not has_component_metrics(summary):
        raise ValueError(
            "Ablation component metrics are absent. Re-run scripts/test.py ablation with "
            "the current evaluation code so summary/raw_results include queue_delay, "
            "backoff_delay, link_delay, and sync_delay."
        )
    if AMG_RANDOM_ID not in set(summary["algorithm"]):
        raise KeyError("Missing AMG_randomID in ablation summary")

    variants = available_bars(summary, CONTRIBUTION_VARIANTS)
    missing = missing_algorithms(summary, CONTRIBUTION_VARIANTS)
    if missing:
        print(f"[WARN] Missing algorithms {missing}; plotting available contribution variants.")
    if not variants:
        raise KeyError("No paper ablation contribution variants are present in the summary.")

    labels = [label for _, label, _, _ in variants]
    x = np.arange(len(labels), dtype=float)
    width = 0.34
    pair_offset = 0.17
    positive_limit = 25.0
    negative_limit = -25.0

    amg_delay = metric_value(summary, AMG_RANDOM_ID, "delay")
    amg_throughput = metric_value(summary, AMG_RANDOM_ID, "throughput")
    if not np.isfinite(amg_delay) or abs(amg_delay) <= 0:
        raise ValueError("AMG delay baseline is not finite or is zero.")
    if not np.isfinite(amg_throughput) or abs(amg_throughput) <= 0:
        raise ValueError("AMG throughput baseline is not finite or is zero.")

    component_values = []
    total_delay_change = []
    throughput_change = []
    for algorithm, _, _, _ in variants:
        total_delay_change.append((metric_value(summary, algorithm, "delay") / amg_delay - 1.0) * 100.0)
        throughput_change.append((metric_value(summary, algorithm, "throughput") / amg_throughput - 1.0) * 100.0)
        component_values.append(
            [
                (metric_value(summary, algorithm, metric) - metric_value(summary, AMG_RANDOM_ID, metric))
                / amg_delay
                * 100.0
                for metric, _, _, _ in DELAY_COMPONENTS
            ]
        )

    fig = plt.figure(figsize=(5.0, 4.0))
    ax = add_curve_matched_axes(fig)

    for idx, (xpos, values, delay_total, (algorithm, _, _, _)) in enumerate(
        zip(x, component_values, total_delay_change, variants)
    ):
        is_reference = algorithm == SHORTEST_PATH
        delay_x = xpos - pair_offset
        throughput_x = xpos + pair_offset

        plotted_total = _plot_clipped_stack(
            ax,
            delay_x,
            values,
            width,
            positive_limit,
            reference=is_reference,
        )
        label_y = min(max(plotted_total, 0.0), positive_limit) + 1.0
        if delay_total > positive_limit or plotted_total > positive_limit:
            ax.text(
                delay_x,
                positive_limit - 4.0,
                f"+{delay_total:.1f}%",
                ha="center",
                va="center",
                fontsize=10,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.4},
                zorder=6,
            )
            ax.text(
                delay_x,
                positive_limit - 0.25,
                "//",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.2},
                zorder=6,
            )
        elif delay_total >= 0:
            ax.text(delay_x, label_y, f"+{delay_total:.1f}%", ha="center", va="bottom", fontsize=10)

        thr = float(throughput_change[idx])
        thr_plot = max(thr, negative_limit)
        ax.bar(
            throughput_x,
            thr_plot,
            width=width,
            color="0.88",
            edgecolor="black",
            linewidth=0.8,
            hatch="xx",
            zorder=3,
        )
        label_y = thr_plot - 1.2 if thr_plot > negative_limit else negative_limit + 1.0
        va = "top" if thr_plot > negative_limit else "bottom"
        if thr < negative_limit:
            label_y = negative_limit + 4.0
            va = "center"
        ax.text(
            throughput_x,
            label_y,
            f"{thr:.1f}%",
            ha="center",
            va=va,
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.4}
            if thr < negative_limit
            else None,
            zorder=6,
        )
        if thr < negative_limit:
            ax.text(
                throughput_x,
                negative_limit + 0.25,
                "//",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.2},
                zorder=6,
            )

    ax.axhline(0, color="black", linewidth=0.9, zorder=4)
    ax.set_xlim(-0.65, len(labels) - 0.35)
    ax.set_ylim(negative_limit, positive_limit)
    ax.set_yticks(np.arange(negative_limit, positive_limit + 1, 10))
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", labelsize=12)
    ax.set_ylabel("Relative Change from AMG (%)", labelpad=-8)
    style_axes(ax)

    legend_order = [
        ("sync_delay", "Sync", "tab:gray", "+++"),
        ("queue_delay", "Queueing", "tab:purple", "///"),
        ("backoff_delay", "Backoff", "tab:olive", "\\\\\\"),
        ("link_delay", "Link", "tab:brown", "xxx"),
    ]
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="black", linewidth=0.8, hatch=hatch)
        for _, _, color, hatch in legend_order
    ]
    legend_handles.append(
        plt.Rectangle((0, 0), 1, 1, facecolor="0.85", edgecolor="black", linewidth=0.8, hatch="xx")
    )
    legend_labels = [label for _, label, _, _ in legend_order] + ["Throughput"]
    legend = ax.legend(
        legend_handles,
        legend_labels,
        loc="lower left",
        ncol=1,
        frameon=True,
        framealpha=0.82,
        edgecolor="black",
        fancybox=False,
        handlelength=1.8,
        handleheight=0.9,
        borderpad=0.32,
        labelspacing=0.22,
        columnspacing=0.7,
        fontsize=10,
    )
    legend.get_frame().set_linewidth(0.8)

    for stem in ("ablation contribution", "response_ablation_contribution", "relative ablation"):
        save_checked(fig, output_dir / f"{stem}.pdf", dpi=dpi)
    plt.close(fig)


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--summary-csv", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--paper-figures-dir", default=DEFAULT_PAPER_FIGURES_DIR)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    configure_matplotlib()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else Path(args.paper_figures_dir)
    summary = load_summary(resolve_summary_path(results_dir, args.summary_csv))
    summary = enrich_summary_from_raw(results_dir, summary)

    for metric, ylabel, output_stem, ylim, yticks in METRICS:
        plot_metric(
            summary,
            metric=metric,
            ylabel=ylabel,
            output_stem=output_stem,
            ylim=ylim,
            yticks=yticks,
            output_dir=output_dir,
            dpi=args.dpi,
        )

    plot_bidirectional_contribution(summary, output_dir=output_dir, dpi=args.dpi)
    print(f"[OK] Saved paper ablation figures to {output_dir}")


if __name__ == "__main__":
    main()
