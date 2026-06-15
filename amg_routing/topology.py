"""Topology matrix construction for SAGIN snapshots."""

from __future__ import annotations

import numpy as np

from amg_routing.numba_config import ensure_numba_cache_dir

ensure_numba_cache_dir()

from numba import njit, prange


EARTH_RADIUS_KM = 6371.0


@njit(cache=True, fastmath=True, parallel=True)
def _compute_topology_numba(lon_rad, lat_rad, alt):
    n = len(lon_rad)
    distance = np.empty((n, n), dtype=np.float32)
    surface_distance = np.empty((n, n), dtype=np.float32)
    adjacent = np.empty((n, n), dtype=np.int32)

    for i in prange(n):
        radius_i = EARTH_RADIUS_KM + alt[i]
        for j in range(n):
            dlon = lon_rad[j] - lon_rad[i]
            dlat = lat_rad[j] - lat_rad[i]
            a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_rad[i]) * np.cos(lat_rad[j]) * np.sin(dlon / 2.0) ** 2
            if a < 0.0:
                a = 0.0
            elif a > 1.0:
                a = 1.0
            theta = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))

            radius_j = EARTH_RADIUS_KM + alt[j]
            dist_sq = radius_i ** 2 + radius_j ** 2 - 2.0 * radius_i * radius_j * np.cos(theta)
            if dist_sq < 0.0:
                dist_sq = 0.0
            dist = np.sqrt(dist_sq)

            surface_sq = 2.0 * EARTH_RADIUS_KM ** 2 * (1.0 - np.cos(theta))
            if surface_sq < 0.0:
                surface_sq = 0.0

            distance[i, j] = dist
            surface_distance[i, j] = np.sqrt(surface_sq)
            adjacent[i, j] = 1 if dist <= 2.0 or dist >= 10000.0 else 0

    last = n - 1
    for i in prange(n):
        adjacent[last, i] = 1
        adjacent[i, last] = 1
    adjacent[last, last] = 1
    return distance, surface_distance, adjacent


def compute_topology_matrices(lon, lat, alt):
    """Return 3D distance, surface distance, and geometric adjacency in km."""
    lon_rad = np.radians(np.asarray(lon, dtype=np.float64))
    lat_rad = np.radians(np.asarray(lat, dtype=np.float64))
    alt = np.asarray(alt, dtype=np.float64)
    return _compute_topology_numba(lon_rad, lat_rad, alt)


