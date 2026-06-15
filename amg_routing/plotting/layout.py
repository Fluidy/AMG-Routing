"""Shared layout helpers for paper bar figures."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt


CURVE_MATCHED_BAR_AXES_RECT = [0.104, 0.123, 0.868, 0.854]


def add_curve_matched_axes(
    fig: plt.Figure,
    rect: Sequence[float] | None = None,
) -> plt.Axes:
    """Add an axes rectangle matched to the paper curve figures."""
    return fig.add_axes(list(rect or CURVE_MATCHED_BAR_AXES_RECT))
