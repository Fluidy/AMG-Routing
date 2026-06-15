"""Standard output schema for paper experiment runs.

Every public experiment directory should expose these stable filenames:

``raw_results.csv``
    Per-episode or per-run records.
``summary.csv``
    Aggregated metrics used by plots and tables.
``plan.json``
    The deterministic evaluation or validation plan.
``metadata.json``
    Run configuration and schema metadata.

Experiment entry points should write these canonical files for downstream
validation, plotting, and release packaging.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


SCHEMA_VERSION = "amg_routing_v2"

RAW_RESULTS_FILE = "raw_results.csv"
SUMMARY_FILE = "summary.csv"
PLAN_FILE = "plan.json"
METADATA_FILE = "metadata.json"

RAW_RESULT_COLUMNS = (
    "experiment",
    "scenario",
    "seed",
    "scale",
    "scale_label",
    "sweep_parameter",
    "sweep_value",
    "episode",
    "global_snapshot_idx",
    "traffic_model",
    "lambda_rate",
    "algorithm",
    "checkpoint",
    "delay",
    "queue_delay",
    "backoff_delay",
    "link_delay",
    "sync_delay",
    "throughput",
    "loss_rate",
    "delivered_count",
    "status",
)

SUMMARY_COLUMNS = (
    "experiment",
    "scenario",
    "seed",
    "scale",
    "scale_label",
    "sweep_parameter",
    "sweep_value",
    "algorithm",
    "num_episodes",
    "num_ok",
    "delay_mean",
    "delay_std",
    "delay_sem",
    "queue_delay_mean",
    "queue_delay_std",
    "queue_delay_sem",
    "backoff_delay_mean",
    "backoff_delay_std",
    "backoff_delay_sem",
    "link_delay_mean",
    "link_delay_std",
    "link_delay_sem",
    "sync_delay_mean",
    "sync_delay_std",
    "sync_delay_sem",
    "throughput_mean",
    "throughput_std",
    "throughput_sem",
    "loss_rate_mean",
    "loss_rate_std",
    "loss_rate_sem",
)


def json_safe(value):
    """Convert NumPy/scalar values into JSON-serializable Python objects."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, "tolist"):
        return json_safe(value.tolist())
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except (TypeError, ValueError):
            pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def ordered_fieldnames(rows, preferred=()):
    """Return a stable CSV column order that preserves unknown extra fields."""
    fieldnames = []
    for key in preferred:
        if any(key in row for row in rows):
            fieldnames.append(key)
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    return fieldnames


def write_csv(path, rows, fieldnames=None, preferred=()):
    """Write rows to CSV with parent directories created automatically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows or [])
    if fieldnames is None:
        fieldnames = ordered_fieldnames(rows, preferred=preferred)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        if rows:
            writer.writerows(rows)


def read_csv(path):
    """Read a CSV file into a list of dictionaries."""
    with Path(path).open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_json(path, payload):
    """Write JSON with NumPy-safe conversion."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(payload), f, indent=2)


def args_metadata(args, *, experiment, scenario=None, extra=None):
    """Build a standard metadata payload from an argparse namespace."""
    arg_dict = vars(args).copy() if args is not None else {}
    payload = {
        "schema_version": SCHEMA_VERSION,
        "experiment": experiment,
        "scenario": scenario or experiment,
        "args": json_safe(arg_dict),
    }
    if extra:
        payload.update(json_safe(extra))
    return payload


def write_standard_outputs(
    results_dir,
    *,
    raw_rows=None,
    summary_rows=None,
    plan=None,
    metadata=None,
    raw_fieldnames=None,
    summary_fieldnames=None,
):
    """Write the public standard output files when corresponding data exists."""
    root = Path(results_dir)
    root.mkdir(parents=True, exist_ok=True)
    written = {}

    if raw_rows is not None:
        path = root / RAW_RESULTS_FILE
        write_csv(path, raw_rows, fieldnames=raw_fieldnames, preferred=RAW_RESULT_COLUMNS)
        written["raw_results"] = str(path)

    if summary_rows is not None:
        path = root / SUMMARY_FILE
        write_csv(path, summary_rows, fieldnames=summary_fieldnames, preferred=SUMMARY_COLUMNS)
        written["summary"] = str(path)

    if plan is not None:
        path = root / PLAN_FILE
        write_json(path, plan)
        written["plan"] = str(path)

    if metadata is not None:
        path = root / METADATA_FILE
        write_json(path, metadata)
        written["metadata"] = str(path)

    return written
