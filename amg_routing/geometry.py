"""Satellite-link geometry helpers for wide-area SAGIN experiments.

The simulator's topology module uses a spherical Earth and stores longitude
and latitude in degrees and altitude in kilometres.  The helpers here follow
the same convention so elevation, slant range, and channel availability remain
consistent with the existing distance model.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from amg_routing.topology import EARTH_RADIUS_KM


def geodetic_to_ecef_km(lon, lat, alt) -> np.ndarray:
    """Convert spherical lon/lat/alt coordinates to ECEF kilometres."""
    lon_rad = np.radians(np.asarray(lon, dtype=np.float64))
    lat_rad = np.radians(np.asarray(lat, dtype=np.float64))
    radius = EARTH_RADIUS_KM + np.asarray(alt, dtype=np.float64)
    cos_lat = np.cos(lat_rad)
    return np.stack(
        (
            radius * cos_lat * np.cos(lon_rad),
            radius * cos_lat * np.sin(lon_rad),
            radius * np.sin(lat_rad),
        ),
        axis=-1,
    )


def elevation_angle_deg(observer_lon, observer_lat, observer_alt, target_lon, target_lat, target_alt):
    """Return target elevation angle(s) at the observer in degrees.

    Inputs follow NumPy broadcasting rules.  The local zenith is the radial
    direction of the spherical-Earth observer.
    """
    observer = geodetic_to_ecef_km(observer_lon, observer_lat, observer_alt)
    target = geodetic_to_ecef_km(target_lon, target_lat, target_alt)
    line_of_sight = target - observer
    line_norm = np.linalg.norm(line_of_sight, axis=-1)
    observer_norm = np.linalg.norm(observer, axis=-1)

    safe_line_norm = np.where(line_norm > 0.0, line_norm, 1.0)
    safe_observer_norm = np.where(observer_norm > 0.0, observer_norm, 1.0)
    line_unit = line_of_sight / np.expand_dims(safe_line_norm, axis=-1)
    zenith_unit = observer / np.expand_dims(safe_observer_norm, axis=-1)
    sine_elevation = np.sum(line_unit * zenith_unit, axis=-1)
    elevation = np.degrees(np.arcsin(np.clip(sine_elevation, -1.0, 1.0)))
    return np.where(line_norm > 0.0, elevation, np.nan)


def satellite_elevation_matrix(lon, lat, alt, node_types) -> np.ndarray:
    """Return a symmetric matrix of terrestrial-end S2X elevation angles.

    Entries for non-satellite pairs and satellite-satellite pairs are NaN.
    For a terrestrial-satellite pair, both matrix directions contain the
    elevation measured at the terrestrial/UAV endpoint.
    """
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    alt = np.asarray(alt, dtype=np.float64)
    node_types = np.asarray(node_types, dtype=np.int32)
    if not (len(lon) == len(lat) == len(alt) == len(node_types)):
        raise ValueError("lon, lat, alt, and node_types must have equal lengths")

    n = len(node_types)
    result = np.full((n, n), np.nan, dtype=np.float64)
    satellite_nodes = np.flatnonzero(node_types == 2)
    terrestrial_nodes = np.flatnonzero(node_types != 2)
    if len(satellite_nodes) == 0 or len(terrestrial_nodes) == 0:
        return result

    observers = geodetic_to_ecef_km(
        lon[terrestrial_nodes],
        lat[terrestrial_nodes],
        alt[terrestrial_nodes],
    )
    targets = geodetic_to_ecef_km(
        lon[satellite_nodes],
        lat[satellite_nodes],
        alt[satellite_nodes],
    )
    line_of_sight = targets[None, :, :] - observers[:, None, :]
    line_norm = np.linalg.norm(line_of_sight, axis=-1)
    zenith = observers / np.linalg.norm(observers, axis=-1, keepdims=True)
    sine_elevation = np.sum(
        line_of_sight / np.maximum(line_norm[..., None], 1e-12)
        * zenith[:, None, :],
        axis=-1,
    )
    elevations = np.degrees(np.arcsin(np.clip(sine_elevation, -1.0, 1.0)))
    result[np.ix_(terrestrial_nodes, satellite_nodes)] = elevations
    result[np.ix_(satellite_nodes, terrestrial_nodes)] = elevations.T
    return result


def satellite_link_allowed_matrix(
    lon,
    lat,
    alt,
    node_types,
    *,
    min_elevation_deg: Optional[float] = None,
    allow_isl: bool = True,
) -> np.ndarray:
    """Return a symmetric channel-eligibility matrix.

    Terrestrial-terrestrial pairs remain eligible for the existing channel
    model.  S2X pairs are filtered by ``min_elevation_deg`` when provided.
    Satellite-satellite pairs follow ``allow_isl``.
    """
    node_types = np.asarray(node_types, dtype=np.int32)
    n = len(node_types)
    allowed = np.ones((n, n), dtype=np.bool_)
    satellite_mask = node_types == 2
    isl_pairs = satellite_mask[:, None] & satellite_mask[None, :]
    if not bool(allow_isl):
        allowed[isl_pairs] = False

    if min_elevation_deg is not None:
        elevations = satellite_elevation_matrix(lon, lat, alt, node_types)
        s2x_pairs = satellite_mask[:, None] ^ satellite_mask[None, :]
        allowed[s2x_pairs] = elevations[s2x_pairs] >= float(min_elevation_deg)

    np.fill_diagonal(allowed, True)
    return allowed


def free_space_path_loss_db(distance_km, wavelength_m: float = 0.025):
    """Return free-space path loss in dB for distance in kilometres."""
    distance_m = np.asarray(distance_km, dtype=np.float64) * 1000.0
    wavelength_m = float(wavelength_m)
    if wavelength_m <= 0.0:
        raise ValueError("wavelength_m must be positive")
    ratio = 4.0 * np.pi * distance_m / wavelength_m
    with np.errstate(divide="ignore", invalid="ignore"):
        result = 20.0 * np.log10(ratio)
    return np.where(distance_m > 0.0, result, -np.inf)
