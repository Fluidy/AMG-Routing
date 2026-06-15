"""Shared helpers for paper-facing curve and CDF figures."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_ALGORITHMS = [
    ("ShortestPath", "Dijkstra", "tab:red", "-"),
    ("DQN_wo_MAC_randomID", "DQN", "tab:cyan", "-."),
    ("GAT_noPE_wo_MAC_randomID", "GAT", "tab:green", "--"),
    ("AMG_randomID", "AMG", "tab:orange", ":"),
]


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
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
            "savefig.bbox": None,
            "savefig.pad_inches": 0.0,
        }
    )


def rolling_mean_1d(values: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if window <= 1:
        return values.copy()
    result = np.full_like(values, np.nan, dtype=float)
    cumsum = np.cumsum(np.insert(values, 0, 0.0))
    result[window - 1 :] = (cumsum[window:] - cumsum[:-window]) / float(window)
    return result


def style_axes(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", linewidth=0.8, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    ax.tick_params(width=0.8, length=3.5, direction="in", pad=6)


def add_paper_legend(ax: plt.Axes, loc: str) -> None:
    legend = ax.legend(
        loc=loc,
        frameon=True,
        fancybox=False,
        framealpha=0.82,
        edgecolor="black",
        borderpad=0.32,
        labelspacing=0.22,
        handlelength=2.4,
    )
    legend.get_frame().set_linewidth(0.8)


def save_checked(fig: plt.Figure, pdf_path: Path, *, dpi: int) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_pdf = Path(tmp.name)
    try:
        fig.savefig(tmp_pdf, format="pdf", bbox_inches=None, pad_inches=0.0)
        data = tmp_pdf.read_bytes()
        if not data.startswith(b"%PDF") or b"%%EOF" not in data[-2048:]:
            raise RuntimeError(f"Generated invalid PDF: {tmp_pdf}")
        shutil.copyfile(tmp_pdf, pdf_path)
    finally:
        try:
            tmp_pdf.unlink()
        except FileNotFoundError:
            pass


def plot_paper_cdf_from_values(
    *,
    values_by_algorithm: dict[str, np.ndarray],
    style_dir: Path,
    paper_path: Path | None,
    algorithms: list[tuple[str, str, str, str]],
    xlabel: str,
    output_stem: str,
    axes_rect: list[float] | None,
    figsize: tuple[float, float],
    dpi: int,
    xlabel_pad: float,
    ylabel_pad: float,
    xlim: tuple[float, float],
    legend_loc: str,
) -> None:
    if axes_rect is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_axes(axes_rect)

    plotted = False
    for algorithm, label, color, linestyle in algorithms:
        values = np.sort(np.asarray(values_by_algorithm.get(algorithm, []), dtype=float))
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        y_values = np.arange(1, len(values) + 1, dtype=float) / float(len(values))
        ax.plot(values, y_values, color=color, linestyle=linestyle, linewidth=1.5, label=label)
        plotted = True
    if not plotted:
        raise FileNotFoundError(f"No values available for paper CDF: {output_stem}")

    ax.set_xlim(*xlim)
    ax.set_xticks(np.arange(xlim[0], xlim[1] + 0.1, 5))
    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_xlabel(xlabel, labelpad=xlabel_pad)
    ax.set_ylabel("CDF", labelpad=ylabel_pad)
    style_axes(ax)
    add_paper_legend(ax, legend_loc)
    if axes_rect is None:
        fig.tight_layout(pad=0.2)

    save_checked(fig, style_dir / f"{output_stem}.pdf", dpi=dpi)
    if paper_path is not None:
        save_checked(fig, paper_path, dpi=dpi)
    plt.close(fig)
