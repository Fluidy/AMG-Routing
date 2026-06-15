"""Shared summary helpers for evaluation sweeps."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Iterable, Mapping, TypeVar

from amg_routing.evaluation.rollout import metric_summary_stats


Key = TypeVar("Key")


def count_statuses(rows: Iterable[Mapping], status_key: str = "status") -> dict[str, int]:
    """Count evaluation row statuses for progress and failure checks."""
    counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get(status_key, "unknown"))
        counts[status] = counts.get(status, 0) + 1
    return counts


def print_status_counts(
    rows: Iterable[Mapping],
    *,
    prefix: str = "  ",
    header: str | None = "[INFO] Status counts:",
    status_key: str = "status",
    flush: bool = False,
) -> dict[str, int]:
    """Print sorted status counts and return them for follow-up checks."""
    counts = count_statuses(rows, status_key=status_key)
    if header:
        print(header, flush=flush)
    for status, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        print(f"{prefix}{status}: {count}", flush=flush)
    return counts


def require_ok_status(rows: Iterable[Mapping], raw_csv) -> dict[str, int]:
    """Print status counts and fail if a sweep produced no successful rows."""
    status_counts = print_status_counts(rows)
    if status_counts.get("ok", 0) == 0:
        raise RuntimeError(f"All runs failed. Check {raw_csv}")
    return status_counts


def summarize_ok_groups(
    raw_rows: Iterable[Mapping],
    group_key: Callable[[Mapping], Key],
    row_fields: Callable[[Key], dict],
    key_order: Iterable[Key] | None = None,
):
    """Summarize successful raw rows grouped by a scenario-specific key."""
    grouped = defaultdict(list)
    for row in raw_rows:
        if row["status"] == "ok":
            grouped[group_key(row)].append(row)

    keys = list(key_order) if key_order is not None else sorted(grouped.keys())
    summary = []
    for key in keys:
        if key not in grouped:
            continue
        summary.append({**row_fields(key), **metric_summary_stats(grouped[key])})
    return summary
