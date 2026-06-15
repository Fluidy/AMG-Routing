"""Small numeric helpers shared by validation drivers."""

from __future__ import annotations

import math

import numpy as np


def finite_array(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def safe_mean(values) -> float:
    arr = finite_array(values)
    return float(np.nanmean(arr)) if len(arr) else float("nan")


def safe_std(values) -> float:
    arr = finite_array(values)
    return float(np.nanstd(arr)) if len(arr) else float("nan")


def safe_sem(values) -> float:
    arr = finite_array(values)
    return float(np.nanstd(arr) / math.sqrt(len(arr))) if len(arr) else float("nan")


def safe_quantile(values, q: float) -> float:
    arr = finite_array(values)
    if not len(arr):
        return float("nan")
    return float(np.nanquantile(arr, float(q)))


def safe_cvar(values, q: float, *, lower_tail: bool) -> float:
    arr = finite_array(values)
    if not len(arr):
        return float("nan")
    threshold = np.nanquantile(arr, float(q))
    tail = arr[arr <= threshold] if lower_tail else arr[arr >= threshold]
    return float(np.nanmean(tail)) if len(tail) else float("nan")


def tail_metric_summary(delays, losses, throughputs) -> dict[str, float]:
    """Validation tail metrics used for checkpoint selection risk controls."""
    return {
        "delay_p95": safe_quantile(delays, 0.95),
        "delay_p99": safe_quantile(delays, 0.99),
        "delay_cvar95": safe_cvar(delays, 0.95, lower_tail=False),
        "loss_rate_p95": safe_quantile(losses, 0.95),
        "loss_rate_p99": safe_quantile(losses, 0.99),
        "loss_rate_cvar95": safe_cvar(losses, 0.95, lower_tail=False),
        "throughput_p01": safe_quantile(throughputs, 0.01),
        "throughput_p05": safe_quantile(throughputs, 0.05),
        "throughput_cvar05": safe_cvar(throughputs, 0.05, lower_tail=True),
    }
