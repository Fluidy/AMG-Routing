"""Shared styling for quick-look figures used to inspect experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from amg_routing.names import (
    AMG_RANDOM_ID,
    AMG_SYNC_RANDOM_ID,
    AMG_TOPOLOGY_ONLY_RANDOM_ID,
    AMG_WO_MAC_RANDOM_ID,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    SHORTEST_PATH,
    canonical_algorithm,
    display_name,
)


QUICKLOOK_DPI = 300
QUICKLOOK_CDF_FIGSIZE = (5.0, 4.0)
QUICKLOOK_BAR_FIGSIZE = (7.2, 4.8)

QUICKLOOK_ALGORITHM_STYLES = {
    SHORTEST_PATH: {"color": "tab:red", "linestyle": "-", "marker": "^"},
    DQN_WO_MAC_RANDOM_ID: {"color": "tab:blue", "linestyle": "--", "marker": "*"},
    GAT_NO_PE_WO_MAC_RANDOM_ID: {"color": "tab:green", "linestyle": "-.", "marker": "<"},
    AMG_RANDOM_ID: {"color": "tab:orange", "linestyle": "-", "marker": "o"},
    AMG_WO_MAC_RANDOM_ID: {"color": "tab:cyan", "linestyle": ":", "marker": "s"},
    AMG_TOPOLOGY_ONLY_RANDOM_ID: {"color": "tab:purple", "linestyle": "--", "marker": "D"},
    AMG_SYNC_RANDOM_ID: {"color": "tab:brown", "linestyle": ":", "marker": "P"},
    GAT_NO_PE_RANDOM_ID: {"color": "tab:pink", "linestyle": "-.", "marker": "v"},
}


def quicklook_label(algorithm: str) -> str:
    return display_name(canonical_algorithm(algorithm), short=True)


def quicklook_color(algorithm: str) -> str | None:
    style = QUICKLOOK_ALGORITHM_STYLES.get(canonical_algorithm(algorithm), {})
    return style.get("color")


def quicklook_line_kwargs(algorithm: str, *, marker: bool = False) -> dict[str, str]:
    style = QUICKLOOK_ALGORITHM_STYLES.get(canonical_algorithm(algorithm), {})
    keys = ("color", "linestyle", "marker") if marker else ("color", "linestyle")
    return {key: style[key] for key in keys if key in style}


def quicklook_bar_kwargs(algorithm: str) -> dict[str, str]:
    color = quicklook_color(algorithm)
    return {"color": color} if color else {}


def configure_quicklook_matplotlib() -> None:
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "font.size": 12,
            "axes.labelsize": 12,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_quicklook_axes(ax: plt.Axes, *, grid_axis: str = "both") -> None:
    ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.4)


def add_quicklook_legend(ax: plt.Axes, **kwargs) -> None:
    options = {"frameon": False}
    options.update(kwargs)
    ax.legend(**options)


def save_quicklook_figure(
    fig: plt.Figure,
    out_base: str | Path,
    *,
    dpi: int = QUICKLOOK_DPI,
    tight: bool = True,
) -> None:
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    out = out_base.with_suffix(".png")
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    print(f"[OK] Saved {out}")
