"""Training metric summary helpers."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np

from amg_routing.algorithms.registry import PUBLIC_MAIN_ALGORITHMS


DEFAULT_TRAINING_ALGORITHMS = PUBLIC_MAIN_ALGORITHMS
DEFAULT_TRAINING_METRICS = (
    ("return", "return_sum"),
    ("packet_loss_rate", "packet_loss_rate_sum"),
    ("throughput", "throughput_sum"),
    ("average_queue_delay", "average_queue_delay_sum"),
    ("average_back_delay", "average_back_delay_sum"),
    ("average_link_delay", "average_link_delay_sum"),
)

COMPLETION_AWARE_TRAINING_METRICS = (
    ("admitted_count", "admitted_count_sum"),
    ("delivered_count", "delivered_count_sum"),
    ("unfinished_count", "unfinished_count_sum"),
    ("completion_rate", "completion_rate_sum"),
    ("completed_packet_delay_ms", "completed_packet_delay_ms_sum"),
    ("deadline_capped_delay_ms", "deadline_capped_delay_ms_sum"),
)


def save_training_summaries(results_dir, algorithms=DEFAULT_TRAINING_ALGORITHMS, metrics=DEFAULT_TRAINING_METRICS):
    """Aggregate per-run metric files into one summary file per algorithm.

    The helper reads whatever has been flushed so far.  This makes short
    verification runs useful: even fewer than ten episodes produce non-empty
    summary arrays.
    """
    root = Path(results_dir)
    for metric_dir, output_prefix in metrics:
        grouped = {alg: [] for alg in algorithms}
        full_dir = root / metric_dir
        if not full_dir.exists():
            continue
        for path in sorted(full_dir.iterdir()):
            if not path.name.endswith(".npy"):
                continue
            alg = next((name for name in algorithms if path.name.startswith(name)), None)
            if alg is None:
                continue
            if path.stat().st_size == 0:
                print(f"Skipping empty training metric file: {path}", flush=True)
                continue
            try:
                grouped[alg].append(np.load(path, allow_pickle=True))
            except (EOFError, OSError, ValueError, pickle.UnpicklingError) as exc:
                print(f"Skipping unreadable training metric file {path}: {exc}", flush=True)
        for alg, arrays in grouped.items():
            np.save(root / f"{output_prefix}_{alg}", np.asarray(arrays, dtype=object))


def ensure_training_dirs(results_dir, metrics=DEFAULT_TRAINING_METRICS):
    """Create the standard training output directories."""
    root = Path(results_dir)
    os.makedirs(root, exist_ok=True)
    os.makedirs(root / "checkpoints", exist_ok=True)
    for metric_dir, _ in metrics:
        os.makedirs(root / metric_dir, exist_ok=True)


def training_metric_file_readable(path: Path) -> bool:
    """Return whether a per-run metric file is present and loadable."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        np.load(path, allow_pickle=True)
    except (EOFError, OSError, ValueError, pickle.UnpicklingError):
        return False
    return True


def build_model_id_range(total_models, start_model=1, end_model=None):
    """Return 1-based Monte Carlo model ids selected for this run."""
    total_models = int(total_models)
    start_model = int(start_model)
    end_model = total_models if end_model is None else int(end_model)
    if total_models < 1:
        raise ValueError(f"total_models must be positive, got {total_models}")
    if start_model < 1 or end_model < start_model or end_model > total_models:
        raise ValueError(
            f"Model range must satisfy 1 <= start <= end <= {total_models}, "
            f"got start={start_model}, end={end_model}"
        )
    return list(range(start_model, end_model + 1))


def training_outputs_complete(results_dir, model_id, algorithms, checkpoint_prefixes, metrics=None):
    """Check whether one Monte Carlo model has both checkpoint and metric files."""
    root = Path(results_dir)
    checkpoint_suffix = f"{int(model_id):03d}"
    metric_suffix = str(int(model_id))
    metric_dirs = tuple(metric_dir for metric_dir, _ in metrics) if metrics is not None else ("return",)
    for prefix in checkpoint_prefixes:
        if not (root / "checkpoints" / f"{prefix}{checkpoint_suffix}").exists():
            return False
    for algorithm in algorithms:
        for metric_dir in metric_dirs:
            metric_path = root / metric_dir / f"{algorithm}{metric_suffix}.npy"
            if not training_metric_file_readable(metric_path):
                return False
    return True


def filter_existing_model_ids(results_dir, model_ids, algorithms, checkpoint_prefixes, skip_existing=False, metrics=None):
    """Drop already completed model ids when resume mode is enabled."""
    if not skip_existing:
        return list(model_ids), []
    selected = []
    skipped = []
    for model_id in model_ids:
        if training_outputs_complete(results_dir, model_id, algorithms, checkpoint_prefixes, metrics=metrics):
            skipped.append(model_id)
        else:
            selected.append(model_id)
    return selected, skipped
