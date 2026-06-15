from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Type

import numpy as np

from amg_routing.env_constants import DEFAULT_G2G_FADING


ENV_CACHE_SCHEMA_VERSION = "env_topology_v2_altitude_km_distance_km"


def env_cache_path(
    cache_dir: str,
    namespace: str,
    scale: int,
    snapshot_index: int,
    include_link_delay: bool,
    g2g_fading: bool = DEFAULT_G2G_FADING,
) -> Path:
    if include_link_delay:
        mode = "link_delay_g2g_fading" if g2g_fading else "link_delay_deterministic_g2g"
    else:
        mode = "topology"
    safe_namespace = str(namespace).replace(" ", "_")
    return (
        Path(cache_dir)
        / ENV_CACHE_SCHEMA_VERSION
        / safe_namespace
        / f"scale{int(scale)}x"
        / mode
        / f"snapshot_{int(snapshot_index):05d}.npz"
    )


def load_env_topology(path: Path, include_link_delay: bool) -> Optional[Dict[str, np.ndarray]]:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            topology = {
                "distance": np.asarray(data["distance"], dtype=np.float32),
                "distance2": np.asarray(data["distance2"], dtype=np.float32),
                "adjacent": np.asarray(data["adjacent"], dtype=np.int32),
            }
            if include_link_delay:
                topology["link_delay"] = np.asarray(data["link_delay"], dtype=np.float32)
            return topology
    except (OSError, EOFError, KeyError, ValueError):
        return None


def save_env_topology(path: Path, env: Any, include_link_delay: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cache_schema_version": np.asarray(ENV_CACHE_SCHEMA_VERSION),
        "distance": np.asarray(env.distance, dtype=np.float32),
        "distance2": np.asarray(env.distance2, dtype=np.float32),
        "adjacent": np.asarray(env.adjacent, dtype=np.int32),
    }
    if include_link_delay:
        payload["link_delay"] = np.asarray(env.link_delay, dtype=np.float32)

    tmp_path = path.parent / f"{path.stem}.{os.getpid()}.tmp.npz"
    np.savez(tmp_path, **payload)
    os.replace(tmp_path, path)


def build_env_with_cache(
    env_cls: Type,
    snapshot: np.ndarray,
    action_dim: int,
    node_types: list[int],
    cache_dir: str,
    namespace: str,
    scale: int,
    snapshot_index: int,
    include_link_delay: bool,
    **env_kwargs: Any,
) -> Any:
    g2g_fading = bool(env_kwargs.get("g2g_fading", DEFAULT_G2G_FADING))

    path = env_cache_path(
        cache_dir,
        namespace,
        scale,
        snapshot_index,
        include_link_delay,
        g2g_fading=g2g_fading,
    )
    topology = load_env_topology(path, include_link_delay)
    if topology is not None:
        return env_cls(snapshot, action_dim, node_types, precomputed_topology=topology, **env_kwargs)

    env = env_cls(snapshot, action_dim, node_types, **env_kwargs)
    save_env_topology(path, env, include_link_delay)
    return env



