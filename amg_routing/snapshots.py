"""
Utilities for network-scale scalability experiments in AMG-Routing.

Scale definition:
  1x:  3 x 3 horizontal cubes, 108 terrestrial/UAV nodes + 3 satellites
  2x:  6 x 6 horizontal cubes, 432 terrestrial/UAV nodes + 3 satellites
  3x:  9 x 9 horizontal cubes, 972 terrestrial/UAV nodes + 3 satellites
  4x: 12 x 12 horizontal cubes, 1728 terrestrial/UAV nodes + 3 satellites
  5x: 15 x 15 horizontal cubes, 2700 terrestrial/UAV nodes + 3 satellites

The per-cube node density is unchanged:
  4 ground nodes + 4 lower-layer UAVs + 4 upper-layer UAVs per horizontal grid cell.

Source/destination pools use diagonal corner blocks by default:
  source pool      = low-index corner cells
  destination pool = opposite high-index corner cells
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from amg_routing.numba_config import ensure_numba_cache_dir
from amg_routing.results import write_json

ensure_numba_cache_dir()

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]

        def decorator(func):
            return func

        return decorator


LON0 = 91.38506
LAT0 = 36.94684
CELL_LON = 0.03382
CELL_LAT = 0.02715
BASE_SIDE = 3
N_PER_CELL = 12
GROUND_PER_CELL = 4
UAV_PER_LAYER_PER_CELL = 4
NUM_SATELLITES = 3
DEFAULT_SNAPSHOT_DIR = "data/snapshots"
DEFAULT_BASE_SNAPSHOT = f"{DEFAULT_SNAPSHOT_DIR}/sagin_default_1x.npy"
SNAPSHOT_UNIT_SCHEMA_VERSION = "snapshot_units_v2_altitude_km"
SATELLITE_ALTITUDE_METER_THRESHOLD_KM = 10000.0


def side_cells(scale: int) -> int:
    return int(BASE_SIDE * int(scale))


def num_terrestrial_uav(scale: int) -> int:
    s = side_cells(scale)
    return int(s * s * N_PER_CELL)


def num_total_nodes(scale: int, num_satellites: int = NUM_SATELLITES) -> int:
    return int(num_terrestrial_uav(scale) + int(num_satellites))


def default_scaled_snapshot_path(scale: int) -> str:
    if int(scale) == 1:
        return DEFAULT_BASE_SNAPSHOT
    return f"{DEFAULT_SNAPSHOT_DIR}/sagin_scale_{int(scale)}x.npy"


def geometry_norm_scale_value(value, scale: int) -> float:
    normalized = str(value).strip().lower()
    if normalized == "auto":
        return float(scale)
    norm_scale = float(normalized)
    if norm_scale <= 0:
        raise ValueError("--geometry-norm-scale must be > 0 or auto")
    return norm_scale


def normalize_satellite_altitudes_km(satellite_coords: np.ndarray) -> np.ndarray:
    """Return satellite lon/lat/alt rows with altitude stored in km.

    Historical Skyfield-derived inputs can store satellite altitude in meters
    while topology construction expects km.  This helper is intentionally only
    applied to satellite rows/tails so ground and UAV altitudes are never
    converted by magnitude alone.
    """
    coords = np.asarray(satellite_coords).copy()
    if coords.shape[-1] < 3:
        raise ValueError(f"Expected lon/lat/alt coordinates with last dimension >= 3, got {coords.shape}")
    alt = np.asarray(coords[..., 2], dtype=np.float64)
    meter_mask = alt > SATELLITE_ALTITUDE_METER_THRESHOLD_KM
    if np.any(meter_mask):
        coords[..., 2] = np.where(meter_mask, alt / 1000.0, alt).astype(coords[..., 2].dtype, copy=False)
    return coords


def normalize_snapshot_satellite_altitudes_km(
    snapshot: np.ndarray,
    node_types: Optional[Sequence[int]] = None,
    num_satellites: int = NUM_SATELLITES,
) -> np.ndarray:
    """Return one snapshot with satellite altitude normalized to km."""
    arr = np.array(snapshot, copy=True)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"Expected one snapshot with shape (nodes, columns>=3), got {arr.shape}")

    if node_types is None:
        sat_mask = np.zeros(arr.shape[0], dtype=bool)
        sat_mask[arr.shape[0] - int(num_satellites):] = True
    else:
        sat_mask = np.asarray(node_types, dtype=np.int32) == 2
        if len(sat_mask) != arr.shape[0]:
            raise ValueError(f"node_types length {len(sat_mask)} does not match snapshot nodes {arr.shape[0]}")

    sat_idx = np.nonzero(sat_mask)[0]
    if len(sat_idx) == 0:
        return arr

    alt = np.asarray(arr[sat_idx, 2], dtype=np.float64)
    meter_mask = alt > SATELLITE_ALTITUDE_METER_THRESHOLD_KM
    if np.any(meter_mask):
        arr[sat_idx[meter_mask], 2] = alt[meter_mask] / 1000.0
    return arr


def _cell_nodes(row: int, col: int, side: int) -> np.ndarray:
    cell = int(row) * int(side) + int(col)
    start = cell * N_PER_CELL
    return np.arange(start, start + N_PER_CELL, dtype=np.int32)


def _corner_block_nodes(row_range: range, col_range: range, side: int) -> np.ndarray:
    nodes = [_cell_nodes(row, col, side) for row in row_range for col in col_range]
    return np.concatenate(nodes).astype(np.int32)


def source_destination_pools(
    scale: int,
    num_flows: int = 6,
    pool_size: Optional[int] = None,
    endpoint_mode: str = "corner_block",
    corner_block_cells: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return source/destination candidate pools for scale experiments.

    ``corner_block`` samples from opposite diagonal blocks.  For scale=5 this
    means 5x5 small cells in each corner, matching the student 5x block idea
    while keeping our finer 15x15 topology.  ``extreme`` provides the
    first/last-N-node stress setting.
    """
    scale = int(scale)
    side = side_cells(scale)
    n_terr = num_terrestrial_uav(scale)
    mode = str(endpoint_mode).lower()

    if mode == "extreme":
        effective_pool_size = 30 if pool_size is None else int(pool_size)
        if n_terr < 2 * effective_pool_size:
            raise ValueError(f"Network too small for pool_size={effective_pool_size}: n_terr={n_terr}")
        source_pool = np.arange(0, effective_pool_size, dtype=np.int32)
        destination_pool = np.arange(n_terr - effective_pool_size, n_terr, dtype=np.int32)
    elif mode == "corner_block":
        block = scale if corner_block_cells is None else int(corner_block_cells)
        if block <= 0 or block > side:
            raise ValueError(f"corner_block_cells must be in [1, {side}], got {block}")
        source_pool = _corner_block_nodes(range(0, block), range(0, block), side)
        destination_pool = _corner_block_nodes(range(side - block, side), range(side - block, side), side)
        if pool_size is not None:
            effective_pool_size = int(pool_size)
            if effective_pool_size < num_flows:
                raise ValueError(f"pool_size must be >= num_flows={num_flows}, got {effective_pool_size}")
            if effective_pool_size > len(source_pool) or effective_pool_size > len(destination_pool):
                raise ValueError(
                    f"pool_size={effective_pool_size} exceeds corner block pool sizes "
                    f"source={len(source_pool)}, destination={len(destination_pool)}"
                )
            source_pool = source_pool[np.linspace(0, len(source_pool) - 1, effective_pool_size, dtype=np.int32)]
            destination_pool = destination_pool[
                np.linspace(0, len(destination_pool) - 1, effective_pool_size, dtype=np.int32)
            ]
    else:
        raise ValueError(f"Unsupported endpoint_mode={endpoint_mode!r}; use 'corner_block' or 'extreme'")

    if len(source_pool) < num_flows or len(destination_pool) < num_flows:
        raise ValueError(
            f"Endpoint pools must contain at least num_flows={num_flows}; "
            f"got source={len(source_pool)}, destination={len(destination_pool)}"
        )
    return source_pool.astype(np.int32), destination_pool.astype(np.int32)


def build_node_types(snapshot: np.ndarray, num_satellites: int = NUM_SATELLITES) -> list[int]:
    n_nodes = len(snapshot)
    sat_start = n_nodes - int(num_satellites)
    node_types = []
    for j in range(n_nodes):
        if j >= sat_start:
            node_types.append(2)
        elif float(snapshot[j][2]) > 0:
            node_types.append(1)
        else:
            node_types.append(0)
    return node_types


def _load_satellite_tail(base_snapshot_path: str, num_snapshots: int, num_satellites: int) -> np.ndarray:
    base = np.load(base_snapshot_path, allow_pickle=True)
    if len(base) < num_snapshots:
        reps = int(np.ceil(num_snapshots / len(base)))
        sat = np.tile(base[:, -num_satellites:, :3], (reps, 1, 1))[:num_snapshots]
    else:
        sat = base[:num_snapshots, -num_satellites:, :3]
    return normalize_satellite_altitudes_km(np.asarray(sat, dtype=np.float32))


def generate_scaled_snapshots(
    scale: int,
    num_snapshots: int = 5001,
    output_path: Optional[str] = None,
    base_snapshot_path: str = DEFAULT_BASE_SNAPSHOT,
    seed: int = 2026,
    num_satellites: int = NUM_SATELLITES,
) -> Path:
    """Generate scale-up SAGIN snapshots with unchanged node density.

    The default num_snapshots=5001 matches the original 1x train/heldout split.
    Use fewer snapshots only for short verification runs or when 5x disk/RAM
    cost is too high.
    """
    scale = int(scale)
    if output_path is None:
        output_path = default_scaled_snapshot_path(scale)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if scale == 1:
        raise ValueError("Use scripts/generate.py default for the 1x snapshot file.")

    rng = np.random.RandomState(int(seed) + 1000 * scale)
    side = side_cells(scale)
    n_terr = num_terrestrial_uav(scale)
    n_total = n_terr + int(num_satellites)

    base_center_lon = LON0 + BASE_SIDE * CELL_LON / 2.0
    base_center_lat = LAT0 + BASE_SIDE * CELL_LAT / 2.0
    lon_start = base_center_lon - side * CELL_LON / 2.0
    lat_start = base_center_lat - side * CELL_LAT / 2.0

    coords = np.zeros((int(num_snapshots), n_terr, 3), dtype=np.float32)
    lon_min = np.zeros(n_terr, dtype=np.float32)
    lon_max = np.zeros(n_terr, dtype=np.float32)
    lat_min = np.zeros(n_terr, dtype=np.float32)
    lat_max = np.zeros(n_terr, dtype=np.float32)
    speed = np.zeros(n_terr, dtype=np.float32)

    node = 0
    for row in range(side):
        for col in range(side):
            lo0 = lon_start + col * CELL_LON
            la0 = lat_start + row * CELL_LAT
            for local in range(N_PER_CELL):
                if local < 4:
                    z_low, z_high = 0.0, 0.0
                    step = 0.0000256
                elif local < 8:
                    z_low, z_high = 3.0, 6.0
                    step = 0.0000512
                else:
                    z_low, z_high = 6.0, 9.0
                    step = 0.0000512

                coords[0, node, 0] = rng.uniform(lo0, lo0 + CELL_LON)
                coords[0, node, 1] = rng.uniform(la0, la0 + CELL_LAT)
                coords[0, node, 2] = 0.0 if local < 4 else rng.uniform(z_low, z_high)
                lon_min[node], lon_max[node] = lo0, lo0 + CELL_LON
                lat_min[node], lat_max[node] = la0, la0 + CELL_LAT
                speed[node] = step
                node += 1

    for t in range(1, int(num_snapshots)):
        prev = coords[t - 1, :, :]
        prop = prev.copy()
        prop[:, 0] += rng.uniform(-speed, speed)
        prop[:, 1] += rng.uniform(-speed, speed)
        ok = (prop[:, 0] >= lon_min) & (prop[:, 0] <= lon_max) & (prop[:, 1] >= lat_min) & (prop[:, 1] <= lat_max)
        coords[t] = prev
        coords[t, ok, 0:2] = prop[ok, 0:2]

    sat_coords = _load_satellite_tail(base_snapshot_path, int(num_snapshots), int(num_satellites))
    all_coords = np.concatenate([coords, sat_coords], axis=1)

    arr = np.empty((int(num_snapshots), n_total, 12), dtype=object)
    arr[:, :, 0] = all_coords[:, :, 0]
    arr[:, :, 1] = all_coords[:, :, 1]
    arr[:, :, 2] = all_coords[:, :, 2]
    arr[:, :, 3] = 0
    arr[:, :, 4] = 0
    arr[:, :, 5] = 0
    for col in [6, 7, 8, 9, 11]:
        vals = np.empty((int(num_snapshots), n_total), dtype=object)
        for t in range(int(num_snapshots)):
            vals[t, :] = [[-1] for _ in range(n_total)]
        arr[:, :, col] = vals
    arr[:, :, 10] = 0

    np.save(out, arr)

    meta = {
        "scale": scale,
        "side_cells": side,
        "num_snapshots": int(num_snapshots),
        "num_terrestrial_uav": int(n_terr),
        "num_satellites": int(num_satellites),
        "num_total_nodes": int(n_total),
        "snapshot_unit_schema": SNAPSHOT_UNIT_SCHEMA_VERSION,
        "coordinate_units": {"lon": "degree", "lat": "degree", "altitude": "km"},
        "topology_distance_unit": "km",
        "endpoint_mode": "corner_block",
        "corner_block_cells": int(scale),
        "source_pool": source_destination_pools(scale)[0].tolist(),
        "destination_pool": source_destination_pools(scale)[1].tolist(),
        "density_rule": "same per-cube density as default; expanded by adding horizontal grid cells",
    }
    write_json(out.with_suffix(".json"), meta)
    return out


@njit(cache=True)
def _dijkstra_prev_dense(link_delay: np.ndarray, source_node: int, destination_node: int):
    n = int(link_delay.shape[0])
    dist = np.full(n, np.inf, dtype=np.float64)
    prev = np.full(n, -1, dtype=np.int32)
    visited = np.zeros(n, dtype=np.bool_)
    dist[source_node] = 0.0

    for _ in range(n):
        current_node = -1
        best = np.inf
        for node in range(n):
            if not visited[node] and dist[node] < best:
                best = dist[node]
                current_node = node

        if current_node == -1 or current_node == destination_node:
            break

        visited[current_node] = True
        row = link_delay[current_node]
        for neighbor_node in range(n):
            if visited[neighbor_node]:
                continue
            weight = row[neighbor_node]
            if weight > 0.0 and weight < np.inf:
                new_dist = best + float(weight)
                if new_dist < dist[neighbor_node]:
                    dist[neighbor_node] = new_dist
                    prev[neighbor_node] = current_node

    return prev, dist[destination_node] < np.inf


def dijkstra_next_path(link_delay: np.ndarray, source_node: int, destination_node: int) -> Optional[np.ndarray]:
    """Shortest path using numba dense Dijkstra over finite positive link_delay entries."""
    source_node = int(source_node)
    destination_node = int(destination_node)
    if source_node == destination_node:
        return np.asarray([source_node], dtype=np.int32)

    prev, reachable = _dijkstra_prev_dense(np.asarray(link_delay, dtype=np.float32), source_node, destination_node)
    if not reachable:
        return None

    path = []
    current_node = destination_node
    while current_node != -1:
        path.append(int(current_node))
        if current_node == source_node:
            break
        current_node = int(prev[current_node])
    if not path or path[-1] != source_node:
        return None
    return np.asarray(path[::-1], dtype=np.int32)


def compute_shortest_paths(
    link_delay: np.ndarray,
    source_nodes: Sequence[int],
    destination_nodes: Sequence[int],
) -> Optional[list[np.ndarray]]:
    paths = []
    for source_node, destination_node in zip(source_nodes, destination_nodes):
        p = dijkstra_next_path(link_delay, int(source_node), int(destination_node))
        if p is None or len(p) < 2:
            return None
        paths.append(p)
    return paths



