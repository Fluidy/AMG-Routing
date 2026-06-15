"""Checkpoint path helpers shared by validation commands."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

from amg_routing.progress import warn


def model_id_from_path(path: Path) -> int:
    """Return a trailing numeric model id from a checkpoint path, or -1."""
    match = re.search(r"(\d+)$", Path(path).name)
    return int(match.group(1)) if match else -1


def checkpoint_path(checkpoint_dir: Path, prefix: str, model_id: int) -> Path:
    """Build a zero-padded checkpoint path for one model id."""
    return Path(checkpoint_dir) / f"{prefix}{int(model_id):03d}"


def discover_checkpoint_paths(
    *,
    checkpoint_dir: Path,
    prefix: str,
    model_ids: Sequence[int] | None = None,
    max_model_id: int | None = None,
    warn_label: str | None = None,
    flush: bool = True,
) -> list[Path]:
    """Discover existing checkpoint paths and warn about requested missing ids."""
    checkpoint_dir = Path(checkpoint_dir)
    if model_ids:
        paths = [checkpoint_path(checkpoint_dir, prefix, int(i)) for i in model_ids]
    elif max_model_id:
        paths = [checkpoint_path(checkpoint_dir, prefix, i) for i in range(1, int(max_model_id) + 1)]
    else:
        paths = sorted(checkpoint_dir.glob(prefix + "*"), key=model_id_from_path)

    existing = []
    missing = []
    for path in paths:
        if path.exists():
            existing.append(path)
        else:
            missing.append(str(path))

    if missing:
        label = f"{warn_label}: " if warn_label else ""
        warn(f"{label}{len(missing)} missing checkpoint(s). First: {missing[:3]}", flush=flush)
    return existing
