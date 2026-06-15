"""Helpers for consuming generated episode-plan records."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np


def load_plan_bundle(path):
    """Load a JSON plan bundle written by one of the experiment drivers."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def plan_records(bundle: Mapping[str, object]) -> list[Mapping[str, object]]:
    """Return the canonical list of episode records from a plan bundle."""
    records = bundle.get("plan")
    if not isinstance(records, list):
        raise ValueError("Plan bundle must contain a list-valued 'plan' field.")
    return records


def plan_metadata(bundle: Mapping[str, object]) -> Mapping[str, object]:
    """Return optional plan metadata without assuming it is present."""
    metadata = bundle.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("Plan bundle 'metadata' field must be an object when present.")
    return metadata


def load_plan_records(path) -> list[Mapping[str, object]]:
    """Load only the episode records from a JSON plan bundle."""
    return plan_records(load_plan_bundle(path))


def plan_chunk_records(
    bundle_or_records: Mapping[str, object] | Sequence[Mapping[str, object]],
    chunk_start: int,
    chunk_end: int,
) -> list[Mapping[str, object]]:
    """Return the contiguous record slice assigned to one worker."""
    if isinstance(bundle_or_records, Mapping):
        records = plan_records(bundle_or_records)
    else:
        records = list(bundle_or_records)
    return records[int(chunk_start):int(chunk_end)]


def plan_chunks(plan_len, num_parts):
    """Split a plan length into non-empty contiguous part ranges."""
    chunks = []
    num_parts = int(num_parts)
    for part_id in range(num_parts):
        start = int(math.floor(part_id * plan_len / num_parts))
        end = int(math.floor((part_id + 1) * plan_len / num_parts))
        if start < end:
            chunks.append((part_id, start, end))
    return chunks


def episode_plan_arrays(record: Mapping[str, object]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return source, destination, initial-queue, and scheduled-arrival arrays."""
    return (
        np.asarray(record["source_nodes"], dtype=np.int32),
        np.asarray(record["destination_nodes"], dtype=np.int32),
        np.asarray(record["initial_packet_counts"], dtype=np.int32),
        np.asarray(record["add_packets"], dtype=np.int32),
    )
