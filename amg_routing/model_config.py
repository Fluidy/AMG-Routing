"""Shared public model architecture and optimizer defaults."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from amg_routing.algorithms.registry import PUBLIC_MAIN_ALGORITHMS
from amg_routing.names import (
    AMG_RANDOM_ID,
    AMG_SYNC_RANDOM_ID,
    AMG_TOPOLOGY_ONLY_RANDOM_ID,
    AMG_WO_MAC_RANDOM_ID,
    DQN_WO_MAC_RANDOM_ID,
    GAT_NO_PE_RANDOM_ID,
    GAT_NO_PE_WO_MAC_RANDOM_ID,
    SHORTEST_PATH,
    canonical_algorithm,
)
from amg_routing.regularization import normalize_regularization_mode


@dataclass(frozen=True)
class ModelArchitecture:
    hidden_1: int
    hidden_2: int
    hidden_middle: Optional[int] = None
    num_heads: int = 1


@dataclass(frozen=True)
class ModelRegularization:
    regularization: str
    regularization_coef: float
    weight_decay: float


DEFAULT_ARCHITECTURES = {
    DQN_WO_MAC_RANDOM_ID: ModelArchitecture(hidden_1=256, hidden_2=256),
    GAT_NO_PE_WO_MAC_RANDOM_ID: ModelArchitecture(hidden_1=256, hidden_2=32),
    AMG_RANDOM_ID: ModelArchitecture(hidden_1=256, hidden_2=256),
    AMG_WO_MAC_RANDOM_ID: ModelArchitecture(hidden_1=256, hidden_2=256),
    AMG_TOPOLOGY_ONLY_RANDOM_ID: ModelArchitecture(hidden_1=256, hidden_2=256),
    AMG_SYNC_RANDOM_ID: ModelArchitecture(hidden_1=256, hidden_2=256),
    GAT_NO_PE_RANDOM_ID: ModelArchitecture(hidden_1=256, hidden_2=32),
}

DEFAULT_REGULARIZATION = {
    algorithm: ModelRegularization("none", 0.0, 1e-3)
    for algorithm in DEFAULT_ARCHITECTURES
}

DEFAULT_TRAINING_ALGORITHMS = PUBLIC_MAIN_ALGORITHMS

CHECKPOINT_PREFIXES = {
    DQN_WO_MAC_RANDOM_ID: "model_dqn_wo_mac_random_id",
    GAT_NO_PE_WO_MAC_RANDOM_ID: "model_gat_nope_wo_mac_random_id",
    AMG_RANDOM_ID: "model_amg_random_id",
    AMG_WO_MAC_RANDOM_ID: "model_amg_wo_mac_random_id",
    AMG_TOPOLOGY_ONLY_RANDOM_ID: "model_amg_topology_only_random_id",
    AMG_SYNC_RANDOM_ID: "model_amg_sync_random_id",
    GAT_NO_PE_RANDOM_ID: "model_gat_nope_random_id",
}


def _not_none(value):
    return value is not None and str(value) != ""


def architecture_for(algorithm: str, hidden_1=None, hidden_2=None, hidden_middle=None, num_heads=None) -> ModelArchitecture:
    algorithm = canonical_algorithm(algorithm)
    defaults = DEFAULT_ARCHITECTURES[algorithm]
    return ModelArchitecture(
        hidden_1=int(hidden_1) if _not_none(hidden_1) else defaults.hidden_1,
        hidden_2=int(hidden_2) if _not_none(hidden_2) else defaults.hidden_2,
        hidden_middle=int(hidden_middle) if _not_none(hidden_middle) else defaults.hidden_middle,
        num_heads=int(num_heads) if _not_none(num_heads) else defaults.num_heads,
    )


def regularization_for(
    algorithm: str,
    *,
    global_regularization=None,
    global_regularization_coef=None,
    global_weight_decay=None,
    regularization=None,
    regularization_coef=None,
    weight_decay=None,
) -> ModelRegularization:
    algorithm = canonical_algorithm(algorithm)
    defaults = DEFAULT_REGULARIZATION[algorithm]
    mode = regularization if _not_none(regularization) else (
        global_regularization if _not_none(global_regularization) else defaults.regularization
    )
    coef = regularization_coef if _not_none(regularization_coef) else (
        global_regularization_coef if _not_none(global_regularization_coef) else defaults.regularization_coef
    )
    decay = weight_decay if _not_none(weight_decay) else (
        global_weight_decay if _not_none(global_weight_decay) else defaults.weight_decay
    )
    return ModelRegularization(
        normalize_regularization_mode(mode),
        float(coef),
        float(decay),
    )


def checkpoint_prefix_for(algorithm: str) -> str:
    algorithm = canonical_algorithm(algorithm)
    return CHECKPOINT_PREFIXES[algorithm]


def checkpoint_prefixes_for(algorithms) -> list[str]:
    return [checkpoint_prefix_for(algorithm) for algorithm in algorithms if canonical_algorithm(algorithm) != SHORTEST_PATH]


def parse_algorithm_list(value: str | list[str] | tuple[str, ...] | None, default=DEFAULT_TRAINING_ALGORITHMS):
    if value is None or str(value).strip() == "":
        return tuple(default)
    if isinstance(value, (list, tuple)):
        raw_items = []
        for item in value:
            raw_items.extend(re.split(r"[\s,]+", str(item).strip()))
        items = raw_items
    else:
        items = re.split(r"[\s,]+", str(value).strip())
    return tuple(canonical_algorithm(item) for item in items if item)
