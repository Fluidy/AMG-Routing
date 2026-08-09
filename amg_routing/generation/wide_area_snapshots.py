"""Generate a three-domain wide-area SAGIN snapshot trace."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from amg_routing.generation.default_snapshots import (
    _generate_terrestrial_coords,
    _with_snapshot_columns,
)
from amg_routing.geometry import (
    elevation_angle_deg,
    free_space_path_loss_db,
    geodetic_to_ecef_km,
)
from amg_routing.results import write_json
from amg_routing.snapshots import (
    BASE_SIDE,
    CELL_LAT,
    CELL_LON,
    LAT0,
    LON0,
    NUM_SATELLITES,
    SNAPSHOT_UNIT_SCHEMA_VERSION,
    normalize_satellite_altitudes_km,
    num_terrestrial_uav,
)
from amg_routing.topology import EARTH_RADIUS_KM


DEFAULT_WIDE_AREA_SNAPSHOT = "data/snapshots/sagin_wide_area_600km.npy"
DEFAULT_DOMAIN_NAMES = ("A", "B", "C")
DEFAULT_DOMAIN_SPACING_KM = 300.0
DEFAULT_MIN_ELEVATION_DEG = 5.0
DEFAULT_COMMON_SATELLITES = 2
DEFAULT_TLE_EPOCHS = 100
DEFAULT_TRAIN_TLE_EPOCHS = 80
DEFAULT_TLE_SPLIT_SEED = 2025
DEFAULT_TLE_STRATA = 10


def default_domain_centers(domain_spacing_km: float = DEFAULT_DOMAIN_SPACING_KM) -> np.ndarray:
    """Return A/B/C centre coordinates separated east-west at the default latitude."""
    center_lon = LON0 + BASE_SIDE * CELL_LON / 2.0
    center_lat = LAT0 + BASE_SIDE * CELL_LAT / 2.0
    km_per_lon_degree = np.pi * EARTH_RADIUS_KM / 180.0 * np.cos(np.radians(center_lat))
    if km_per_lon_degree <= 0.0:
        raise ValueError("Invalid domain-centre latitude for longitude spacing")
    delta_lon = float(domain_spacing_km) / km_per_lon_degree
    return np.asarray(
        (
            (center_lon - delta_lon, center_lat, 0.0),
            (center_lon, center_lat, 0.0),
            (center_lon + delta_lon, center_lat, 0.0),
        ),
        dtype=np.float64,
    )


def load_tle_satellite_trace(sat_data_path: str):
    """Load timestamped satellite lon/lat/alt coordinates from the public pickle."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("pandas is required to load the TLE satellite trace") from exc

    path = Path(sat_data_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing satellite snapshot source: {path}")

    data = pd.read_pickle(path).reset_index()
    required = {"Name", "Time", "Longitude", "Latitude", "Altitude"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Satellite trace is missing columns: {sorted(missing)}")

    satellite_names = tuple(dict.fromkeys(data["Name"].astype(str).tolist()))
    if len(satellite_names) != NUM_SATELLITES:
        raise ValueError(
            f"Expected {NUM_SATELLITES} satellite streams, found {len(satellite_names)}: "
            f"{satellite_names}"
        )

    streams = []
    reference_times = None
    for name in satellite_names:
        stream = data[data["Name"].astype(str) == name].sort_values("Time")
        times = stream["Time"].to_numpy()
        if reference_times is None:
            reference_times = times
        elif len(times) != len(reference_times) or not np.array_equal(times, reference_times):
            raise ValueError(f"Satellite stream {name!r} does not share the common timestamp grid")
        streams.append(
            stream[["Longitude", "Latitude", "Altitude"]].to_numpy(dtype=np.float64)
        )

    coordinates = np.stack(streams, axis=1)
    coordinates = normalize_satellite_altitudes_km(coordinates)
    return np.asarray(reference_times), satellite_names, np.asarray(coordinates, dtype=np.float64)


def domain_satellite_elevations(domain_centers: np.ndarray, satellite_coords: np.ndarray) -> np.ndarray:
    """Return elevations with shape ``(epochs, domains, satellites)``."""
    centers = np.asarray(domain_centers, dtype=np.float64)
    satellites = np.asarray(satellite_coords, dtype=np.float64)
    return elevation_angle_deg(
        centers[None, :, None, 0],
        centers[None, :, None, 1],
        centers[None, :, None, 2],
        satellites[:, None, :, 0],
        satellites[:, None, :, 1],
        satellites[:, None, :, 2],
    )


def contiguous_visibility_windows(
    timestamps,
    elevations: np.ndarray,
    *,
    min_elevation_deg: float,
    min_common_satellites: int,
) -> list[tuple[int, int]]:
    """Return inclusive index ranges with consecutive valid one-second epochs."""
    timestamps = np.asarray(timestamps)
    elevations = np.asarray(elevations, dtype=np.float64)
    common_count = np.sum(
        np.all(elevations >= float(min_elevation_deg), axis=1),
        axis=1,
    )
    valid = common_count >= int(min_common_satellites)
    windows = []
    start = None
    previous_time = None
    for index, (timestamp, is_valid) in enumerate(zip(timestamps, valid)):
        consecutive = (
            previous_time is not None
            and (timestamp - previous_time) / np.timedelta64(1, "s") == 1
        )
        if is_valid:
            if start is None or not consecutive:
                if start is not None:
                    windows.append((start, index - 1))
                start = index
        elif start is not None:
            windows.append((start, index - 1))
            start = None
        previous_time = timestamp
    if start is not None:
        windows.append((start, len(timestamps) - 1))
    return windows


def select_tle_window(
    timestamps,
    satellite_coords: np.ndarray,
    domain_centers: np.ndarray,
    *,
    num_tle_epochs: int = DEFAULT_TLE_EPOCHS,
    min_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
    min_common_satellites: int = DEFAULT_COMMON_SATELLITES,
    start_time: Optional[str] = None,
):
    """Select a reproducible TLE window using visibility-only criteria."""
    timestamps = np.asarray(timestamps)
    satellite_coords = np.asarray(satellite_coords, dtype=np.float64)
    elevations = domain_satellite_elevations(domain_centers, satellite_coords)
    num_tle_epochs = int(num_tle_epochs)
    if num_tle_epochs <= 0:
        raise ValueError("num_tle_epochs must be positive")

    if start_time is not None:
        start_value = np.datetime64(str(start_time))
        matches = np.flatnonzero(timestamps == start_value)
        if len(matches) != 1:
            raise ValueError(f"TLE start time {start_time!r} was not found exactly once")
        start = int(matches[0])
        end = start + num_tle_epochs - 1
        if end >= len(timestamps):
            raise ValueError("Requested TLE window extends beyond the trace")
        selected_elevations = elevations[start : end + 1]
        common_count = np.sum(
            np.all(selected_elevations >= float(min_elevation_deg), axis=1),
            axis=1,
        )
        if np.any(common_count < int(min_common_satellites)):
            bad = int(np.flatnonzero(common_count < int(min_common_satellites))[0])
            raise ValueError(
                f"Explicit TLE window fails the common-visibility requirement at offset {bad}"
            )
    else:
        windows = contiguous_visibility_windows(
            timestamps,
            elevations,
            min_elevation_deg=float(min_elevation_deg),
            min_common_satellites=int(min_common_satellites),
        )
        eligible = [
            (start, end)
            for start, end in windows
            if end - start + 1 >= num_tle_epochs
        ]
        if not eligible:
            longest = max((end - start + 1 for start, end in windows), default=0)
            raise ValueError(
                "No contiguous TLE window satisfies the visibility requirement: "
                f"need {num_tle_epochs} epochs, longest valid run is {longest}"
            )
        # Longest run first, then earliest timestamp.  The selection depends
        # only on visibility and is fixed before routing methods are compared.
        selected_run = min(eligible, key=lambda item: (-(item[1] - item[0] + 1), item[0]))
        start = int(selected_run[0])
        end = start + num_tle_epochs - 1

    indices = np.arange(start, end + 1, dtype=np.int32)
    return {
        "indices": indices,
        "timestamps": timestamps[indices],
        "satellite_coords": satellite_coords[indices],
        "elevations": elevations[indices],
    }


def _snapshot_tle_epoch_indices(
    num_snapshots: int,
    train_split: int,
    num_tle_epochs: int,
    train_tle_epochs: int,
) -> np.ndarray:
    if not 0 < int(train_split) < int(num_snapshots):
        raise ValueError("train_split must be strictly between 0 and num_snapshots")
    if not 0 < int(train_tle_epochs) < int(num_tle_epochs):
        raise ValueError("train_tle_epochs must be strictly between 0 and num_tle_epochs")

    train_count = int(train_split)
    test_count = int(num_snapshots) - train_count
    train_map = np.floor(
        np.arange(train_count, dtype=np.float64) * int(train_tle_epochs) / train_count
    ).astype(np.int32)
    test_tle_epochs = int(num_tle_epochs) - int(train_tle_epochs)
    test_map = int(train_tle_epochs) + np.floor(
        np.arange(test_count, dtype=np.float64) * test_tle_epochs / test_count
    ).astype(np.int32)
    return np.concatenate((train_map, test_map))


def epoch_geometry_features(
    domain_centers: np.ndarray,
    satellite_coords: np.ndarray,
    *,
    min_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
) -> list[dict]:
    """Return one spatial-geometry feature record per TLE epoch."""
    centers = np.asarray(domain_centers, dtype=np.float64)
    satellites = np.asarray(satellite_coords, dtype=np.float64)
    elevations = domain_satellite_elevations(centers, satellites)
    center_ecef = geodetic_to_ecef_km(
        centers[:, 0],
        centers[:, 1],
        centers[:, 2],
    )
    satellite_ecef = geodetic_to_ecef_km(
        satellites[:, :, 0],
        satellites[:, :, 1],
        satellites[:, :, 2],
    )
    slant_ranges = np.linalg.norm(
        satellite_ecef[:, None, :, :] - center_ecef[None, :, None, :],
        axis=-1,
    )
    path_losses = free_space_path_loss_db(slant_ranges)
    records = []
    for epoch_index in range(len(satellites)):
        common_visible = np.all(
            elevations[epoch_index] >= float(min_elevation_deg),
            axis=0,
        )
        elevation_spreads = np.ptp(elevations[epoch_index], axis=0)[common_visible]
        path_loss_spreads = np.ptp(path_losses[epoch_index], axis=0)[common_visible]
        if len(elevation_spreads) == 0:
            raise ValueError(
                f"TLE epoch {epoch_index} has no satellite visible from all domains"
            )
        records.append(
            {
                "tle_epoch_index": int(epoch_index),
                "common_visible_satellites": int(np.count_nonzero(common_visible)),
                "median_spatial_elevation_spread_deg": float(
                    np.median(elevation_spreads)
                ),
                "median_spatial_path_loss_spread_db": float(
                    np.median(path_loss_spreads)
                ),
            }
        )
    return records


def stratified_tle_epoch_split(
    feature_records: Iterable[dict],
    *,
    train_tle_epochs: int,
    validation_tle_epochs: int,
    test_tle_epochs: int,
    seed: int = DEFAULT_TLE_SPLIT_SEED,
    num_strata: int = DEFAULT_TLE_STRATA,
) -> dict:
    """Create a fixed geometry-stratified train/validation/test TLE split."""
    records = [dict(record) for record in feature_records]
    num_epochs = len(records)
    split_counts = {
        "train": int(train_tle_epochs),
        "validation": int(validation_tle_epochs),
        "test": int(test_tle_epochs),
    }
    if sum(split_counts.values()) != num_epochs:
        raise ValueError(
            "TLE split counts must sum to the number of feature records: "
            f"counts={split_counts}, records={num_epochs}"
        )
    if any(count <= 0 for count in split_counts.values()):
        raise ValueError(f"All TLE split counts must be positive: {split_counts}")
    num_strata = int(num_strata)
    if num_strata <= 0 or num_epochs % num_strata != 0:
        raise ValueError(
            f"num_epochs={num_epochs} must be divisible by num_strata={num_strata}"
        )
    if any(count % num_strata != 0 for count in split_counts.values()):
        raise ValueError(
            "Each split count must be divisible by num_strata for exact allocation: "
            f"counts={split_counts}, strata={num_strata}"
        )

    elevation = np.asarray(
        [record["median_spatial_elevation_spread_deg"] for record in records],
        dtype=np.float64,
    )
    path_loss = np.asarray(
        [record["median_spatial_path_loss_spread_db"] for record in records],
        dtype=np.float64,
    )

    def percentile_ranks(values: np.ndarray) -> np.ndarray:
        order = np.argsort(values, kind="mergesort")
        ranks = np.empty(len(values), dtype=np.float64)
        ranks[order] = np.arange(len(values), dtype=np.float64)
        denominator = max(1, len(values) - 1)
        return ranks / float(denominator)

    composite_score = 0.5 * (
        percentile_ranks(elevation) + percentile_ranks(path_loss)
    )
    ordered = np.argsort(composite_score, kind="mergesort")
    strata = np.array_split(ordered, num_strata)
    per_stratum = {
        split: count // num_strata
        for split, count in split_counts.items()
    }
    rng = np.random.default_rng(int(seed))
    split_ids = {split: [] for split in split_counts}
    stratum_by_epoch = {}
    split_by_epoch = {}
    for stratum_index, stratum in enumerate(strata):
        shuffled = rng.permutation(np.asarray(stratum, dtype=np.int32))
        offset = 0
        for split in ("train", "validation", "test"):
            count = per_stratum[split]
            selected = shuffled[offset : offset + count]
            offset += count
            for epoch_id in selected:
                epoch_id = int(epoch_id)
                split_ids[split].append(epoch_id)
                stratum_by_epoch[epoch_id] = int(stratum_index)
                split_by_epoch[epoch_id] = split

    for split in split_ids:
        split_ids[split] = sorted(split_ids[split])
    for epoch_index, record in enumerate(records):
        record["geometry_composite_percentile_score"] = float(
            composite_score[epoch_index]
        )
        record["geometry_stratum"] = int(stratum_by_epoch[epoch_index])
        record["split"] = split_by_epoch[epoch_index]
    return {
        "mode": "geometry_stratified_random",
        "seed": int(seed),
        "num_strata": int(num_strata),
        "stratification_features": [
            "median_spatial_elevation_spread_deg",
            "median_spatial_path_loss_spread_db",
        ],
        "epoch_ids": split_ids,
        "epoch_features": records,
    }


def _map_snapshot_range_to_epoch_ids(
    count: int,
    epoch_ids: Iterable[int],
) -> np.ndarray:
    epoch_ids = np.asarray(list(epoch_ids), dtype=np.int32)
    if int(count) <= 0 or len(epoch_ids) == 0:
        raise ValueError("Snapshot count and epoch ID list must both be non-empty")
    positions = np.floor(
        np.arange(int(count), dtype=np.float64) * len(epoch_ids) / int(count)
    ).astype(np.int32)
    return epoch_ids[positions]


def _stratified_snapshot_tle_epoch_indices(
    *,
    num_snapshots: int,
    train_split: int,
    validation_split: int,
    split_epoch_ids: dict,
) -> np.ndarray:
    if not 0 < int(train_split) < int(validation_split) < int(num_snapshots):
        raise ValueError(
            "Expected 0 < train_split < validation_split < num_snapshots"
        )
    return np.concatenate(
        (
            _map_snapshot_range_to_epoch_ids(
                int(train_split),
                split_epoch_ids["train"],
            ),
            _map_snapshot_range_to_epoch_ids(
                int(validation_split) - int(train_split),
                split_epoch_ids["validation"],
            ),
            _map_snapshot_range_to_epoch_ids(
                int(num_snapshots) - int(validation_split),
                split_epoch_ids["test"],
            ),
        )
    )


def wide_area_flow_pools(nodes_per_domain: int) -> list[dict]:
    """Return the six fixed domain-pair flow pools used by the experiment."""
    domain_starts = {
        name: index * int(nodes_per_domain)
        for index, name in enumerate(DEFAULT_DOMAIN_NAMES)
    }

    def pool(domain: str, start: int, stop: int) -> list[int]:
        offset = domain_starts[domain]
        return list(range(offset + int(start), offset + int(stop)))

    roles = (("A", "C"), ("C", "A"), ("A", "B"), ("B", "C"), ("A", "A"), ("C", "C"))
    return [
        {
            "flow": index,
            "source_domain": source_domain,
            "destination_domain": destination_domain,
            "source_pool": pool(source_domain, 0, 30),
            "destination_pool": pool(destination_domain, 78, 108),
        }
        for index, (source_domain, destination_domain) in enumerate(roles)
    ]


def generate_wide_area_snapshots(
    *,
    num_snapshots: int = 5001,
    train_split: int = 4000,
    validation_split: int = 4500,
    num_tle_epochs: int = DEFAULT_TLE_EPOCHS,
    train_tle_epochs: int = DEFAULT_TRAIN_TLE_EPOCHS,
    validation_tle_epochs: int = 0,
    tle_split_mode: str = "chronological",
    tle_split_seed: int = DEFAULT_TLE_SPLIT_SEED,
    tle_split_strata: int = DEFAULT_TLE_STRATA,
    output_path: str = DEFAULT_WIDE_AREA_SNAPSHOT,
    sat_data_path: str = "data/sat_snapshots/Iridium-NEXT",
    seed: int = 2026,
    domain_spacing_km: float = DEFAULT_DOMAIN_SPACING_KM,
    min_elevation_deg: float = DEFAULT_MIN_ELEVATION_DEG,
    min_common_satellites: int = DEFAULT_COMMON_SATELLITES,
    tle_start_time: Optional[str] = None,
) -> Path:
    """Generate the 327-node, three-domain wide-area snapshot trace."""
    num_snapshots = int(num_snapshots)
    train_split = int(train_split)
    validation_split = int(validation_split)
    num_tle_epochs = int(num_tle_epochs)
    train_tle_epochs = int(train_tle_epochs)
    validation_tle_epochs = int(validation_tle_epochs)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    centers = default_domain_centers(float(domain_spacing_km))
    timestamps, satellite_names, full_satellite_trace = load_tle_satellite_trace(sat_data_path)
    selected = select_tle_window(
        timestamps,
        full_satellite_trace,
        centers,
        num_tle_epochs=num_tle_epochs,
        min_elevation_deg=float(min_elevation_deg),
        min_common_satellites=int(min_common_satellites),
        start_time=tle_start_time,
    )
    geometry_features = epoch_geometry_features(
        centers,
        selected["satellite_coords"],
        min_elevation_deg=float(min_elevation_deg),
    )
    if tle_split_mode == "geometry_stratified_random":
        test_tle_epochs = (
            num_tle_epochs - train_tle_epochs - validation_tle_epochs
        )
        tle_split = stratified_tle_epoch_split(
            geometry_features,
            train_tle_epochs=train_tle_epochs,
            validation_tle_epochs=validation_tle_epochs,
            test_tle_epochs=test_tle_epochs,
            seed=int(tle_split_seed),
            num_strata=int(tle_split_strata),
        )
        snapshot_epoch_indices = _stratified_snapshot_tle_epoch_indices(
            num_snapshots=num_snapshots,
            train_split=train_split,
            validation_split=validation_split,
            split_epoch_ids=tle_split["epoch_ids"],
        )
        snapshot_split_ranges = {
            "train": [0, train_split],
            "validation": [train_split, validation_split],
            "test": [validation_split, num_snapshots],
        }
    elif tle_split_mode == "chronological":
        snapshot_epoch_indices = _snapshot_tle_epoch_indices(
            num_snapshots,
            train_split,
            num_tle_epochs,
            train_tle_epochs,
        )
        tle_split = {
            "mode": "chronological",
            "seed": None,
            "num_strata": None,
            "stratification_features": [],
            "epoch_ids": {
                "train": list(range(train_tle_epochs)),
                "validation": [],
                "test": list(range(train_tle_epochs, num_tle_epochs)),
            },
            "epoch_features": geometry_features,
        }
        snapshot_split_ranges = {
            "train": [0, train_split],
            "validation": [train_split, train_split],
            "test": [train_split, num_snapshots],
        }
        validation_tle_epochs = 0
        test_tle_epochs = num_tle_epochs - train_tle_epochs
    else:
        raise ValueError(f"Unknown tle_split_mode: {tle_split_mode!r}")

    nodes_per_domain = int(num_terrestrial_uav(scale=1))
    default_center_lon = LON0 + BASE_SIDE * CELL_LON / 2.0
    terrestrial_domains = []
    domain_records = []
    for domain_index, (domain_name, center) in enumerate(zip(DEFAULT_DOMAIN_NAMES, centers)):
        coordinates = _generate_terrestrial_coords(
            num_snapshots,
            int(seed) + domain_index * 1000,
        )
        coordinates[:, :, 0] += float(center[0] - default_center_lon)
        start_node = domain_index * nodes_per_domain
        end_node = start_node + nodes_per_domain
        terrestrial_domains.append(coordinates)
        domain_records.append(
            {
                "name": domain_name,
                "center": {
                    "longitude_deg": float(center[0]),
                    "latitude_deg": float(center[1]),
                    "altitude_km": float(center[2]),
                },
                "node_start_inclusive": int(start_node),
                "node_end_exclusive": int(end_node),
                "num_ground_nodes": 36,
                "num_uav_nodes": 72,
                "horizontal_layout": "same 3x3 cells as default 1x",
            }
        )

    terrestrial = np.concatenate(terrestrial_domains, axis=1)
    satellite_coords = selected["satellite_coords"][snapshot_epoch_indices]
    all_coords = np.concatenate((terrestrial, satellite_coords), axis=1)
    snapshots = _with_snapshot_columns(all_coords)
    np.save(out, snapshots)

    selected_timestamps = [
        str(np.datetime_as_string(value, unit="s"))
        for value in np.asarray(selected["timestamps"], dtype="datetime64[s]")
    ]
    total_ground_uav = int(terrestrial.shape[1])
    metadata = {
        "scenario": "wide_area_600km_three_domain_bent_pipe",
        "num_snapshots": num_snapshots,
        "train_split": train_split,
        "validation_split": validation_split,
        "num_tle_epochs": num_tle_epochs,
        "train_tle_epochs": train_tle_epochs,
        "validation_tle_epochs": validation_tle_epochs,
        "test_tle_epochs": test_tle_epochs,
        "tle_split": tle_split,
        "snapshot_split_ranges": snapshot_split_ranges,
        "tle_epoch_timestamps": selected_timestamps,
        "snapshot_tle_epoch_indices": snapshot_epoch_indices.tolist(),
        "satellite_names": list(satellite_names),
        "sat_data_path": str(sat_data_path),
        "seed": int(seed),
        "num_domains": len(DEFAULT_DOMAIN_NAMES),
        "domain_spacing_km": float(domain_spacing_km),
        "overall_center_span_km": float(domain_spacing_km) * 2.0,
        "domains": domain_records,
        "num_ground_nodes": 108,
        "num_uav_nodes": 216,
        "num_terrestrial_uav": total_ground_uav,
        "num_satellites": NUM_SATELLITES,
        "num_total_nodes": int(all_coords.shape[1]),
        "satellite_architecture": "bent_pipe",
        "allow_isl": False,
        "min_elevation_deg": float(min_elevation_deg),
        "min_common_satellites": int(min_common_satellites),
        "candidate_mode": "visible_satellites_first",
        "action_dim": 10,
        "flow_pools": wide_area_flow_pools(nodes_per_domain),
        "snapshot_unit_schema": SNAPSHOT_UNIT_SCHEMA_VERSION,
        "coordinate_units": {"lon": "degree", "lat": "degree", "altitude": "km"},
        "topology_distance_unit": "km",
        "tle_window_selection": (
            "explicit exact start time"
            if tle_start_time is not None
            else "first requested epochs of the longest contiguous window satisfying common visibility"
        ),
    }
    write_json(out.with_suffix(".json"), metadata)
    return out
