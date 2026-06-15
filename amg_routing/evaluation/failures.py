"""Failure-record helpers for evaluation and validation rollouts."""

from __future__ import annotations

import numpy as np


def exception_message(exc: BaseException) -> str:
    """Return a concise, stable exception description for result files."""
    message = str(exc)
    if message:
        return f"{type(exc).__name__}: {message}"
    return type(exc).__name__


def failed_status(exc: BaseException) -> str:
    """Encode a rollout exception in the existing status field."""
    return f"failed: {exception_message(exc)}"


def failed_metrics() -> dict[str, float]:
    """Return the standard failed-rollout metric payload."""
    return {
        "delay": np.nan,
        "queue_delay": np.nan,
        "backoff_delay": np.nan,
        "link_delay": np.nan,
        "sync_delay": np.nan,
        "throughput": 0.0,
        "loss_rate": 1.0,
    }


def failed_route_result(exc: BaseException) -> tuple[int, dict[str, float], str]:
    """Return delivered count, metrics, and status for a failed rollout."""
    return 0, failed_metrics(), failed_status(exc)
