"""Generate the default 1x SAGIN snapshot file."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from amg_routing.results import write_json
from amg_routing.snapshots import (
    BASE_SIDE,
    CELL_LAT,
    CELL_LON,
    DEFAULT_BASE_SNAPSHOT,
    GROUND_PER_CELL,
    LAT0,
    LON0,
    N_PER_CELL,
    NUM_SATELLITES,
    SNAPSHOT_UNIT_SCHEMA_VERSION,
    normalize_satellite_altitudes_km,
    UAV_PER_LAYER_PER_CELL,
    num_terrestrial_uav,
    num_total_nodes,
)


def _generate_terrestrial_coords(num_snapshots: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(int(seed))
    side = BASE_SIDE
    n_terr = num_terrestrial_uav(scale=1)
    coords = np.zeros((int(num_snapshots), n_terr, 3), dtype=np.float32)
    lon_min = np.zeros(n_terr, dtype=np.float32)
    lon_max = np.zeros(n_terr, dtype=np.float32)
    lat_min = np.zeros(n_terr, dtype=np.float32)
    lat_max = np.zeros(n_terr, dtype=np.float32)
    speed = np.zeros(n_terr, dtype=np.float32)

    node = 0
    for row in range(side):
        for col in range(side):
            lo0 = LON0 + col * CELL_LON
            la0 = LAT0 + row * CELL_LAT
            for local in range(N_PER_CELL):
                if local < GROUND_PER_CELL:
                    z_low, z_high = 0.0, 0.0
                    step = 0.0000256
                elif local < GROUND_PER_CELL + UAV_PER_LAYER_PER_CELL:
                    z_low, z_high = 3.0, 6.0
                    step = 0.0000512
                else:
                    z_low, z_high = 6.0, 9.0
                    step = 0.0000512

                coords[0, node, 0] = rng.uniform(lo0, lo0 + CELL_LON)
                coords[0, node, 1] = rng.uniform(la0, la0 + CELL_LAT)
                coords[0, node, 2] = 0.0 if z_high == 0.0 else rng.uniform(z_low, z_high)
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

    return coords


def _generate_lissajous_terrestrial_coords(
    num_snapshots: int,
    seed: int,
    uav_amp_lon_fraction: float = 0.40,
    uav_amp_lat_fraction: float = 0.40,
    uav_frequency_lon: float = 3.0,
    uav_frequency_lat: float = 2.0,
    uav_angular_speed: float = 0.02,
    uav_phase_delta: float = math.pi / 2.0,
) -> np.ndarray:
    """Generate the 1x terrestrial/UAV tail with Lissajous UAV patrols.

    The node count, node ordering, cell layout, altitude bands, and ground-node
    mobility match the default snapshot generator. Only UAV horizontal motion
    is replaced by deterministic cell-local Lissajous curves, which isolates
    UAV trajectory sensitivity.
    """
    rng = np.random.RandomState(int(seed))
    side = BASE_SIDE
    n_terr = num_terrestrial_uav(scale=1)
    coords = np.zeros((int(num_snapshots), n_terr, 3), dtype=np.float32)
    lon_min = np.zeros(n_terr, dtype=np.float32)
    lon_max = np.zeros(n_terr, dtype=np.float32)
    lat_min = np.zeros(n_terr, dtype=np.float32)
    lat_max = np.zeros(n_terr, dtype=np.float32)
    speed = np.zeros(n_terr, dtype=np.float32)
    cell_center_lon = np.zeros(n_terr, dtype=np.float32)
    cell_center_lat = np.zeros(n_terr, dtype=np.float32)
    phase = np.zeros(n_terr, dtype=np.float32)
    is_uav = np.zeros(n_terr, dtype=bool)

    amp_lon = float(uav_amp_lon_fraction) * CELL_LON
    amp_lat = float(uav_amp_lat_fraction) * CELL_LAT
    if amp_lon <= 0 or amp_lat <= 0:
        raise ValueError("Lissajous UAV amplitudes must be positive.")
    if amp_lon >= CELL_LON / 2.0 or amp_lat >= CELL_LAT / 2.0:
        raise ValueError("Lissajous UAV amplitudes must be smaller than half a cell.")
    if uav_frequency_lon <= 0 or uav_frequency_lat <= 0 or uav_angular_speed <= 0:
        raise ValueError("Lissajous UAV frequencies and angular speed must be positive.")

    node = 0
    for row in range(side):
        for col in range(side):
            lo0 = LON0 + col * CELL_LON
            la0 = LAT0 + row * CELL_LAT
            center_lon = lo0 + CELL_LON / 2.0
            center_lat = la0 + CELL_LAT / 2.0
            cell_phase = rng.uniform(0.0, 2.0 * math.pi)
            for local in range(N_PER_CELL):
                if local < GROUND_PER_CELL:
                    z_low, z_high = 0.0, 0.0
                    step = 0.0000256
                    local_phase = 0.0
                elif local < GROUND_PER_CELL + UAV_PER_LAYER_PER_CELL:
                    z_low, z_high = 3.0, 6.0
                    step = 0.0000512
                    local_phase = (local - GROUND_PER_CELL) * (math.pi / 2.0)
                    is_uav[node] = True
                else:
                    z_low, z_high = 6.0, 9.0
                    step = 0.0000512
                    local_phase = (
                        (local - GROUND_PER_CELL - UAV_PER_LAYER_PER_CELL) * (math.pi / 2.0)
                        + math.pi / 4.0
                    )
                    is_uav[node] = True

                coords[0, node, 0] = rng.uniform(lo0, lo0 + CELL_LON)
                coords[0, node, 1] = rng.uniform(la0, la0 + CELL_LAT)
                coords[0, node, 2] = 0.0 if z_high == 0.0 else rng.uniform(z_low, z_high)
                lon_min[node], lon_max[node] = lo0, lo0 + CELL_LON
                lat_min[node], lat_max[node] = la0, la0 + CELL_LAT
                speed[node] = step
                cell_center_lon[node] = center_lon
                cell_center_lat[node] = center_lat
                phase[node] = cell_phase + local_phase
                node += 1

    for t in range(int(num_snapshots)):
        if t > 0:
            prev = coords[t - 1, :, :]
            prop = prev.copy()
            prop[:, 0] += rng.uniform(-speed, speed)
            prop[:, 1] += rng.uniform(-speed, speed)
            ok = (
                (prop[:, 0] >= lon_min)
                & (prop[:, 0] <= lon_max)
                & (prop[:, 1] >= lat_min)
                & (prop[:, 1] <= lat_max)
            )
            coords[t] = prev
            ground_ok = ok & ~is_uav
            coords[t, ground_ok, 0:2] = prop[ground_ok, 0:2]

        time_phase = float(uav_angular_speed) * t
        uav_phase = phase[is_uav]
        coords[t, is_uav, 0] = (
            cell_center_lon[is_uav]
            + amp_lon * np.sin(float(uav_frequency_lon) * time_phase + uav_phase)
        )
        coords[t, is_uav, 1] = (
            cell_center_lat[is_uav]
            + amp_lat * np.sin(float(uav_frequency_lat) * time_phase + uav_phase + float(uav_phase_delta))
        )

    return coords


def _load_satellite_coords(sat_data_path: str, num_snapshots: int, repeat: int = 50) -> np.ndarray:
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("pandas is required to generate default snapshots from satellite pickle data.") from exc

    sat_path = Path(sat_data_path)
    if not sat_path.exists():
        raise FileNotFoundError(f"Missing satellite snapshot source: {sat_path}")

    sat_data = pd.read_pickle(sat_path)
    sat_data_np = sat_data.iloc[:, 1:4].to_numpy(dtype=np.float32)
    streams = [sat_data_np[i::NUM_SATELLITES, :].copy() for i in range(NUM_SATELLITES)]
    selected = [[] for _ in range(NUM_SATELLITES)]

    for i in range(min(len(stream) for stream in streams)):
        rows = [stream[i].copy() for stream in streams]
        if all(abs(float(row[0]) - 37.0) < 20.0 and abs(float(row[1]) - 91.0) < 20.0 for row in rows):
            for row in rows:
                row[0], row[1] = row[1], row[0]
            for _ in range(int(repeat)):
                for sat_id, row in enumerate(rows):
                    selected[sat_id].append(row.copy())
            if len(selected[0]) >= int(num_snapshots):
                break

    if any(len(rows) < int(num_snapshots) for rows in selected):
        counts = [len(rows) for rows in selected]
        raise ValueError(f"Satellite source produced too few usable snapshots: {counts}, need {num_snapshots}.")

    satellites = np.stack([np.asarray(rows[: int(num_snapshots)], dtype=np.float32) for rows in selected], axis=1)
    return normalize_satellite_altitudes_km(satellites)


def _with_snapshot_columns(coords: np.ndarray) -> np.ndarray:
    num_snapshots, n_nodes, _ = coords.shape
    arr = np.empty((num_snapshots, n_nodes, 12), dtype=object)
    arr[:, :, 0] = coords[:, :, 0]
    arr[:, :, 1] = coords[:, :, 1]
    arr[:, :, 2] = coords[:, :, 2]
    arr[:, :, 3] = 0
    arr[:, :, 4] = 0
    arr[:, :, 5] = 0
    for col in [6, 7, 8, 9, 11]:
        vals = np.empty((num_snapshots, n_nodes), dtype=object)
        for t in range(num_snapshots):
            vals[t, :] = [[-1] for _ in range(n_nodes)]
        arr[:, :, col] = vals
    arr[:, :, 10] = 0
    return arr


def generate_default_snapshots(
    num_snapshots: int = 5001,
    output_path: str = DEFAULT_BASE_SNAPSHOT,
    sat_data_path: str = "data/sat_snapshots/Iridium-NEXT",
    seed: int = 2026,
) -> Path:
    """Generate the default 111-node 1x snapshot file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    terrestrial = _generate_terrestrial_coords(int(num_snapshots), int(seed))
    satellites = _load_satellite_coords(sat_data_path, int(num_snapshots))
    coords = np.concatenate([terrestrial, satellites], axis=1)
    snapshots = _with_snapshot_columns(coords)
    np.save(out, snapshots)

    meta = {
        "scale": 1,
        "side_cells": BASE_SIDE,
        "num_snapshots": int(num_snapshots),
        "num_terrestrial_uav": int(num_terrestrial_uav(scale=1)),
        "num_satellites": NUM_SATELLITES,
        "num_total_nodes": int(num_total_nodes(scale=1)),
        "sat_data_path": str(sat_data_path),
        "seed": int(seed),
        "snapshot_unit_schema": SNAPSHOT_UNIT_SCHEMA_VERSION,
        "coordinate_units": {"lon": "degree", "lat": "degree", "altitude": "km"},
        "topology_distance_unit": "km",
    }
    write_json(out.with_suffix(".json"), meta)
    return out


def generate_lissajous_snapshots(
    num_snapshots: int = 5001,
    output_path: str = "data/snapshots/sagin_lissajous_1x.npy",
    sat_data_path: str = "data/sat_snapshots/Iridium-NEXT",
    seed: int = 2026,
    uav_amp_lon_fraction: float = 0.40,
    uav_amp_lat_fraction: float = 0.40,
    uav_frequency_lon: float = 3.0,
    uav_frequency_lat: float = 2.0,
    uav_angular_speed: float = 0.02,
    uav_phase_delta: float = math.pi / 2.0,
) -> Path:
    """Generate a 111-node 1x snapshot file with Lissajous UAV mobility."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    terrestrial = _generate_lissajous_terrestrial_coords(
        int(num_snapshots),
        int(seed),
        uav_amp_lon_fraction=float(uav_amp_lon_fraction),
        uav_amp_lat_fraction=float(uav_amp_lat_fraction),
        uav_frequency_lon=float(uav_frequency_lon),
        uav_frequency_lat=float(uav_frequency_lat),
        uav_angular_speed=float(uav_angular_speed),
        uav_phase_delta=float(uav_phase_delta),
    )
    satellites = _load_satellite_coords(sat_data_path, int(num_snapshots))
    coords = np.concatenate([terrestrial, satellites], axis=1)
    snapshots = _with_snapshot_columns(coords)
    np.save(out, snapshots)

    meta = {
        "scale": 1,
        "side_cells": BASE_SIDE,
        "num_snapshots": int(num_snapshots),
        "num_terrestrial_uav": int(num_terrestrial_uav(scale=1)),
        "num_satellites": NUM_SATELLITES,
        "num_total_nodes": int(num_total_nodes(scale=1)),
        "sat_data_path": str(sat_data_path),
        "seed": int(seed),
        "snapshot_unit_schema": SNAPSHOT_UNIT_SCHEMA_VERSION,
        "coordinate_units": {"lon": "degree", "lat": "degree", "altitude": "km"},
        "topology_distance_unit": "km",
        "mobility_model": "lissajous_uav",
        "ground_mobility_model": "default_random_walk",
        "uav_amp_lon_fraction": float(uav_amp_lon_fraction),
        "uav_amp_lat_fraction": float(uav_amp_lat_fraction),
        "uav_frequency_lon": float(uav_frequency_lon),
        "uav_frequency_lat": float(uav_frequency_lat),
        "uav_angular_speed": float(uav_angular_speed),
        "uav_phase_delta": float(uav_phase_delta),
        "trajectory_scope": (
            "UAV horizontal coordinates only; topology, node ordering, altitude bands, "
            "and satellite tail match default 1x."
        ),
    }
    write_json(out.with_suffix(".json"), meta)
    return out
