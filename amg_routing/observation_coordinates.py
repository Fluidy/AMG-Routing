"""Coordinate profiles for routing observations.

The legacy profile deliberately delegates to the unchanged historical
normalizers.  The wide-area profile changes only longitude and latitude;
altitude keeps the historical low-/high-altitude scaling.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from amg_routing.env_constants import (
    HIGH_ALTITUDE_ALT_SCALE,
    HIGH_ALTITUDE_THRESHOLD,
    LOW_ALTITUDE_ALT_SCALE,
)


LEGACY_COORDINATE_PROFILE = "legacy"
WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE = "wide_area_common_enu"
OBSERVATION_COORDINATE_PROFILES = (
    LEGACY_COORDINATE_PROFILE,
    WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE,
)
DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM = 600.0


def normalize_coordinate_profile(profile) -> str:
    value = str(profile or LEGACY_COORDINATE_PROFILE).strip().lower()
    if value not in OBSERVATION_COORDINATE_PROFILES:
        raise ValueError(
            "observation_coordinate_profile must be one of "
            f"{OBSERVATION_COORDINATE_PROFILES}, got {profile!r}"
        )
    return value


def wrap_longitude_delta(longitude_delta_deg):
    """Wrap a longitude difference to [-180, 180) degrees."""
    return (np.asarray(longitude_delta_deg) + 180.0) % 360.0 - 180.0


def common_enu_lon_lat(
    longitude_deg,
    latitude_deg,
    *,
    reference_longitude_deg,
    reference_latitude_deg,
    scale_km=DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
):
    scale_km = float(scale_km)
    if not math.isfinite(scale_km) or scale_km <= 0:
        raise ValueError(f"coordinate scale must be positive and finite, got {scale_km}")
    east_km = (
        111.32
        * math.cos(math.radians(float(reference_latitude_deg)))
        * wrap_longitude_delta(
            np.asarray(longitude_deg, dtype=np.float64)
            - float(reference_longitude_deg)
        )
    )
    north_km = (
        111.32
        * (
            np.asarray(latitude_deg, dtype=np.float64)
            - float(reference_latitude_deg)
        )
    )
    return east_km / scale_km, north_km / scale_km


def normalize_common_enu_flat_position_group(
    feature_vector,
    base_idx,
    *,
    reference_longitude_deg,
    reference_latitude_deg,
    scale_km=DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
):
    """Normalize one lon/lat/alt group in place without changing its width."""
    lon_idx = int(base_idx)
    lat_idx = lon_idx + 1
    alt_idx = lon_idx + 2
    longitude = float(feature_vector[lon_idx])
    latitude = float(feature_vector[lat_idx])
    altitude = float(feature_vector[alt_idx])
    # Candidate padding is represented by an all-zero position group.
    if longitude == 0.0 and latitude == 0.0 and altitude == 0.0:
        return
    east_norm, north_norm = common_enu_lon_lat(
        longitude,
        latitude,
        reference_longitude_deg=reference_longitude_deg,
        reference_latitude_deg=reference_latitude_deg,
        scale_km=scale_km,
    )
    feature_vector[lon_idx] = east_norm
    feature_vector[lat_idx] = north_norm
    feature_vector[alt_idx] = altitude / (
        HIGH_ALTITUDE_ALT_SCALE
        if altitude > HIGH_ALTITUDE_THRESHOLD
        else LOW_ALTITUDE_ALT_SCALE
    )


def normalize_common_enu_matrix_position_group(
    feature_matrix,
    base_idx,
    *,
    reference_longitude_deg,
    reference_latitude_deg,
    scale_km=DEFAULT_WIDE_AREA_COORDINATE_SCALE_KM,
):
    """Normalize matrix lon/lat/alt groups in place, preserving padded rows."""
    lon_col = int(base_idx)
    lat_col = lon_col + 1
    alt_col = lon_col + 2
    valid = (
        (feature_matrix[:, lon_col] != 0)
        | (feature_matrix[:, lat_col] != 0)
        | (feature_matrix[:, alt_col] != 0)
    )
    if not np.any(valid):
        return
    longitude = feature_matrix[valid, lon_col].astype(np.float64)
    latitude = feature_matrix[valid, lat_col].astype(np.float64)
    altitude = feature_matrix[valid, alt_col].astype(np.float64)
    east_norm, north_norm = common_enu_lon_lat(
        longitude,
        latitude,
        reference_longitude_deg=reference_longitude_deg,
        reference_latitude_deg=reference_latitude_deg,
        scale_km=scale_km,
    )
    feature_matrix[valid, lon_col] = east_norm
    feature_matrix[valid, lat_col] = north_norm
    high_altitude = altitude > HIGH_ALTITUDE_THRESHOLD
    altitude_norm = altitude / LOW_ALTITUDE_ALT_SCALE
    altitude_norm[high_altitude] = (
        altitude[high_altitude] / HIGH_ALTITUDE_ALT_SCALE
    )
    feature_matrix[valid, alt_col] = altitude_norm


def wide_area_reference_from_metadata(metadata, domain_name="B"):
    for domain in metadata.get("domains", []):
        if str(domain.get("name", "")).upper() != str(domain_name).upper():
            continue
        center = domain["center"]
        return (
            float(center["longitude_deg"]),
            float(center["latitude_deg"]),
        )
    raise ValueError(f"Wide-area metadata does not define domain {domain_name!r}")


def load_wide_area_reference(snapshot_path, metadata_path=None):
    path = (
        Path(metadata_path)
        if metadata_path is not None
        else Path(snapshot_path).with_suffix(".json")
    )
    with path.open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)
    longitude, latitude = wide_area_reference_from_metadata(metadata)
    return metadata, path, longitude, latitude


def coordinate_profile_metadata(
    profile,
    *,
    reference_longitude_deg=None,
    reference_latitude_deg=None,
    scale_km=None,
):
    profile = normalize_coordinate_profile(profile)
    if profile == LEGACY_COORDINATE_PROFILE:
        return {
            "observation_coordinate_profile": profile,
            "observation_coordinate_reference": None,
            "observation_coordinate_scale_km": None,
        }
    if reference_longitude_deg is None or reference_latitude_deg is None:
        raise ValueError("wide_area_common_enu requires a longitude/latitude reference")
    return {
        "observation_coordinate_profile": profile,
        "observation_coordinate_reference": {
            "domain": "B",
            "longitude_deg": float(reference_longitude_deg),
            "latitude_deg": float(reference_latitude_deg),
        },
        "observation_coordinate_scale_km": float(scale_km),
    }


def checkpoint_training_config_path(checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    candidate = checkpoint_path.parent.parent / "config.json"
    return candidate if candidate.exists() else None


def validate_checkpoint_coordinate_profile(
    checkpoint_path,
    requested_profile,
    *,
    reference_longitude_deg=None,
    reference_latitude_deg=None,
    scale_km=None,
):
    """Reject legacy/common-ENU checkpoint mixing before model loading."""
    requested_profile = normalize_coordinate_profile(requested_profile)
    config_path = checkpoint_training_config_path(checkpoint_path)
    config = {}
    if config_path is not None:
        with config_path.open("r", encoding="utf-8") as stream:
            config = json.load(stream)
    checkpoint_profile = normalize_coordinate_profile(
        config.get("observation_coordinate_profile", LEGACY_COORDINATE_PROFILE)
    )
    if checkpoint_profile != requested_profile:
        raise ValueError(
            f"Checkpoint coordinate profile mismatch: {checkpoint_path} was "
            f"trained with {checkpoint_profile!r}, requested {requested_profile!r}"
        )
    if requested_profile == LEGACY_COORDINATE_PROFILE:
        return
    expected = coordinate_profile_metadata(
        requested_profile,
        reference_longitude_deg=reference_longitude_deg,
        reference_latitude_deg=reference_latitude_deg,
        scale_km=scale_km,
    )
    actual_reference = config.get("observation_coordinate_reference")
    actual_scale = config.get("observation_coordinate_scale_km")
    if actual_reference != expected["observation_coordinate_reference"]:
        raise ValueError(
            f"Checkpoint coordinate reference mismatch: {checkpoint_path}"
        )
    if actual_scale is None or not math.isclose(
        float(actual_scale),
        float(expected["observation_coordinate_scale_km"]),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError(f"Checkpoint coordinate scale mismatch: {checkpoint_path}")
