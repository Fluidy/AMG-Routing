"""Run lightweight geometry/channel unit sanity checks."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

try:
    from _bootstrap import ensure_amg_routing_importable
except ModuleNotFoundError:
    def ensure_amg_routing_importable() -> None:
        return None

ensure_amg_routing_importable()

from amg_routing.channel import C, compute_link_delay_matrix
from amg_routing.cli_utils import bootstrap
from amg_routing.env_constants import (
    GEOMETRY_LAT_SPAN,
    GEOMETRY_LON_SPAN,
    HIGH_ALTITUDE_ALT_SCALE,
    HIGH_ALTITUDE_THRESHOLD,
    LOW_ALTITUDE_ALT_SCALE,
)
from amg_routing.env_features import normalize_flat_position_group, normalize_matrix_position_group
from amg_routing.snapshots import (
    DEFAULT_BASE_SNAPSHOT,
    NUM_SATELLITES,
    SATELLITE_ALTITUDE_METER_THRESHOLD_KM,
    normalize_satellite_altitudes_km,
    normalize_snapshot_satellite_altitudes_km,
)
from amg_routing.topology import EARTH_RADIUS_KM, compute_topology_matrices


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def check_synthetic_geometry() -> None:
    sat = np.asarray([[[91.0, 37.0, 780000.0], [91.1, 37.1, 780.0]]], dtype=np.float32)
    normalized = normalize_satellite_altitudes_km(sat)
    _require(700.0 <= float(normalized[0, 0, 2]) <= 900.0, "meter satellite altitude was not converted to km")
    _require(float(normalized[0, 1, 2]) == 780.0, "km satellite altitude should remain unchanged")

    snapshot = np.zeros((3, 12), dtype=object)
    snapshot[:, 2] = [0.0, 5.0, 780000.0]
    normalized_snapshot = normalize_snapshot_satellite_altitudes_km(snapshot, node_types=[0, 1, 2])
    _require(float(normalized_snapshot[0, 2]) == 0.0, "ground altitude should not be converted")
    _require(float(normalized_snapshot[1, 2]) == 5.0, "UAV altitude should not be converted")
    _require(
        700.0 <= float(normalized_snapshot[2, 2]) <= 900.0,
        "satellite snapshot altitude was not converted to km",
    )

    distance, _, _ = compute_topology_matrices(
        np.asarray([0.0, 0.0], dtype=np.float64),
        np.asarray([0.0, 0.0], dtype=np.float64),
        np.asarray([0.0, 780.0], dtype=np.float64),
    )
    overhead_km = float(distance[0, 1])
    _require(abs(overhead_km - 780.0) < 0.01, f"overhead slant range should be 780 km, got {overhead_km}")

    link_delay, adjacent = compute_link_delay_matrix(distance, [0, 2], 0.0, g2g_fading=False)
    expected_ms = (780000.0 / C) * 1000.0
    measured_ms = float(link_delay[0, 1])
    _require(int(adjacent[0, 1]) == 1, "overhead satellite link should be adjacent in sanity check")
    _require(abs(measured_ms - expected_ms) < 0.05, f"overhead propagation delay {measured_ms} ms != {expected_ms} ms")

    angle_deg = 10.0
    slant, _, _ = compute_topology_matrices(
        np.asarray([0.0, angle_deg], dtype=np.float64),
        np.asarray([0.0, 0.0], dtype=np.float64),
        np.asarray([0.0, 780.0], dtype=np.float64),
    )
    theta = math.radians(angle_deg)
    expected_slant_km = math.sqrt(
        EARTH_RADIUS_KM ** 2
        + (EARTH_RADIUS_KM + 780.0) ** 2
        - 2.0 * EARTH_RADIUS_KM * (EARTH_RADIUS_KM + 780.0) * math.cos(theta)
    )
    measured_slant_km = float(slant[0, 1])
    _require(
        abs(measured_slant_km - expected_slant_km) < 0.05,
        f"non-overhead slant range {measured_slant_km} km != {expected_slant_km} km",
    )
    print(
        "[OK] synthetic unit sanity: "
        f"overhead_delay={measured_ms:.3f} ms, slant_10deg={measured_slant_km:.3f} km",
        flush=True,
    )


def check_observation_normalization() -> None:
    _require(HIGH_ALTITUDE_THRESHOLD == 100.0, "high-altitude threshold should be km-scale")
    _require(HIGH_ALTITUDE_ALT_SCALE == 700.0, "high-altitude altitude scale should be km-scale")

    ground = np.asarray([91.40, 36.95, 0.0], dtype=np.float32)
    normalize_flat_position_group(ground, 0, GEOMETRY_LON_SPAN, GEOMETRY_LAT_SPAN)
    _require(abs(float(ground[2])) < 1e-6, f"ground normalized altitude should stay near 0, got {ground[2]}")

    uav = np.asarray([91.40, 36.95, 6.0], dtype=np.float32)
    normalize_flat_position_group(uav, 0, GEOMETRY_LON_SPAN, GEOMETRY_LAT_SPAN)
    expected_uav_alt = 6.0 / LOW_ALTITUDE_ALT_SCALE
    _require(abs(float(uav[2]) - expected_uav_alt) < 1e-6, f"UAV altitude normalization changed: {uav[2]}")
    _require(float(uav[2]) < 1.0, f"UAV altitude should remain below the satellite range, got {uav[2]}")

    satellite = np.asarray([91.0, 37.0, 780.0], dtype=np.float32)
    normalize_flat_position_group(satellite, 0, GEOMETRY_LON_SPAN, GEOMETRY_LAT_SPAN)
    expected_sat_alt = 780.0 / HIGH_ALTITUDE_ALT_SCALE
    _require(
        abs(float(satellite[2]) - expected_sat_alt) < 1e-6,
        f"satellite altitude should normalize to {expected_sat_alt}, got {satellite[2]}",
    )
    _require(
        1.0 <= float(satellite[2]) <= 1.3,
        f"satellite normalized altitude should be around 1, not meter-scale: {satellite[2]}",
    )

    meter_altitude_snapshot = np.zeros((3, 12), dtype=object)
    meter_altitude_snapshot[:, 2] = [0.0, 6.0, 780000.0]
    normalized_snapshot = normalize_snapshot_satellite_altitudes_km(
        meter_altitude_snapshot,
        node_types=[0, 1, 2],
    )
    sat_from_meter_input = np.asarray(normalized_snapshot[2, :3], dtype=np.float32)
    normalize_flat_position_group(sat_from_meter_input, 0, GEOMETRY_LON_SPAN, GEOMETRY_LAT_SPAN)
    _require(
        abs(float(sat_from_meter_input[2]) - expected_sat_alt) < 1e-6,
        f"meter-unit satellite snapshot did not normalize to km-scale observation: {sat_from_meter_input[2]}",
    )

    rows_1x = np.asarray(
        [
            [91.40, 36.95, 6.0],
            [91.0, 37.0, 780.0],
        ],
        dtype=np.float32,
    )
    rows_3x = rows_1x.copy()
    normalize_matrix_position_group(rows_1x, 0, GEOMETRY_LON_SPAN, GEOMETRY_LAT_SPAN)
    normalize_matrix_position_group(rows_3x, 0, GEOMETRY_LON_SPAN * 3.0, GEOMETRY_LAT_SPAN * 3.0)
    _require(
        abs(float(rows_1x[1, 2]) - float(rows_3x[1, 2])) < 1e-6,
        "satellite altitude normalization should not change with geometry_norm_scale",
    )
    _require(
        abs(float(rows_1x[0, 2]) - float(rows_3x[0, 2])) < 1e-6,
        "ground/UAV altitude normalization should not change with geometry_norm_scale",
    )
    print(
        "[OK] observation sanity: "
        f"uav_alt={float(uav[2]):.3f}, satellite_alt={float(satellite[2]):.3f}",
        flush=True,
    )


def check_snapshot(path: Path, num_satellites: int) -> None:
    arr = np.load(path, allow_pickle=True)
    _require(arr.ndim == 3 and arr.shape[2] >= 3, f"unexpected snapshot shape: {arr.shape}")
    sat_alt = np.asarray(arr[0, -int(num_satellites):, 2], dtype=np.float64)
    _require(
        np.all(sat_alt < SATELLITE_ALTITUDE_METER_THRESHOLD_KM),
        f"satellite altitude still looks like meters in {path}: {sat_alt.tolist()}",
    )
    _require(
        np.all((sat_alt >= 100.0) & (sat_alt <= 2000.0)),
        f"satellite altitude should be plausible LEO km values in {path}: {sat_alt.tolist()}",
    )
    sat_features = np.asarray(arr[0, -int(num_satellites):, :3], dtype=np.float32)
    normalize_matrix_position_group(sat_features, 0, GEOMETRY_LON_SPAN, GEOMETRY_LAT_SPAN)
    _require(
        np.all((sat_features[:, 2] >= 1.0) & (sat_features[:, 2] <= 1.3)),
        f"satellite observation altitude should be around 1 after km-scale normalization: {sat_features[:, 2].tolist()}",
    )
    print(f"[OK] snapshot satellite altitude is km: {path} -> {sat_alt.tolist()}", flush=True)


def main() -> None:
    bootstrap()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-path", default=None, help="Optional generated snapshot to verify.")
    parser.add_argument("--num-satellites", type=int, default=NUM_SATELLITES)
    parser.add_argument(
        "--check-default-snapshot",
        action="store_true",
        help="Check the default snapshot path if --snapshot-path is not supplied.",
    )
    args = parser.parse_args()

    check_synthetic_geometry()
    check_observation_normalization()

    snapshot_path = args.snapshot_path
    if snapshot_path is None and args.check_default_snapshot:
        snapshot_path = DEFAULT_BASE_SNAPSHOT
    if snapshot_path is not None:
        check_snapshot(Path(snapshot_path), int(args.num_satellites))


if __name__ == "__main__":
    main()
