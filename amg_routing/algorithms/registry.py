"""Paper-facing main algorithm registry."""

from __future__ import annotations

from amg_routing.names import CORE_ALGORITHMS, SHORTEST_PATH


PUBLIC_MAIN_ALGORITHMS = tuple(CORE_ALGORITHMS)
PUBLIC_LEARNED_ALGORITHMS = tuple(
    algorithm for algorithm in PUBLIC_MAIN_ALGORITHMS if algorithm != SHORTEST_PATH
)
