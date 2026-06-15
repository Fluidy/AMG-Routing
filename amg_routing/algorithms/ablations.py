"""Paper-facing ablation registry."""

from __future__ import annotations

from amg_routing.names import ABLATION_ALGORITHMS


DEFAULT_SYNC_ABLATION_SLOT_MS = 0.5


PUBLIC_ABLATION_VARIANTS = (
    "full-random-id",
    "wo-mac-random-id",
    "topology-only-random-id",
    "sync-random-id",
    "gat-random-id",
)

PUBLIC_ABLATION_ALGORITHMS = tuple(ABLATION_ALGORITHMS)
