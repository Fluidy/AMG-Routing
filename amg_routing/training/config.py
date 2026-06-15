"""Shared configuration helpers for training drivers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional, TypeVar

from amg_routing.parallel_defaults import DEFAULT_PARALLELISM


T = TypeVar("T")


@dataclass(frozen=True)
class EpisodeSchedule:
    pre_train: int
    anneal: int
    train: int
    test: int
    max_step: int

    @property
    def num_episodes(self) -> int:
        return self.pre_train + self.anneal + self.train + self.test


@dataclass(frozen=True)
class ModelIdRunConfig:
    total_models: int
    parallel_jobs: int
    start_model: int
    end_model: Optional[int]


def optional_env(name: str, cast: Callable[[str], T] = str) -> Optional[T]:
    value = os.getenv(name)
    if value is None or value == "":
        return None
    return cast(value)


def env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def env_str(name: str, default: str) -> str:
    return os.getenv(name, default)


def episode_schedule_from_env(
    *,
    pre_train: int = 50,
    anneal: int = 200,
    train: int = 600,
    test: int = 50,
    max_step: int = 300,
) -> EpisodeSchedule:
    return EpisodeSchedule(
        pre_train=env_int("AMG_PRE_TRAIN", pre_train),
        anneal=env_int("AMG_ANNEAL", anneal),
        train=env_int("AMG_TRAIN", train),
        test=env_int("AMG_TEST", test),
        max_step=env_int("AMG_MAX_STEP", max_step),
    )


def epsilon_for_episode_index(
    episode_index: int,
    schedule: EpisodeSchedule,
    *,
    start_epsilon: float = 1.0,
    end_epsilon: float = 0.1,
) -> float:
    """Return the paired-protocol epsilon value for a zero-based episode."""
    if episode_index < schedule.pre_train:
        return float(start_epsilon)
    if episode_index < schedule.pre_train + schedule.anneal:
        step = episode_index - schedule.pre_train + 1
        return float(start_epsilon) - step * (float(start_epsilon) - float(end_epsilon)) / float(schedule.anneal)
    if episode_index < schedule.pre_train + schedule.anneal + schedule.train:
        return float(end_epsilon)
    return 0.0


def is_training_episode(episode_index: int, schedule: EpisodeSchedule) -> bool:
    return episode_index < schedule.pre_train + schedule.anneal + schedule.train


def model_id_run_config_from_env(
    *,
    default_total_models: int,
    default_parallel_jobs: int = DEFAULT_PARALLELISM,
) -> ModelIdRunConfig:
    end_model = optional_env("END_MODEL", int)
    return ModelIdRunConfig(
        total_models=env_int("TOTAL_MODELS", default_total_models),
        parallel_jobs=max(1, env_int("PARALLEL_JOBS", default_parallel_jobs)),
        start_model=env_int("START_MODEL", 1),
        end_model=end_model,
    )
