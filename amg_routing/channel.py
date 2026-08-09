from __future__ import annotations

from typing import Optional

import numpy as np

from amg_routing.numba_config import ensure_numba_cache_dir

ensure_numba_cache_dir()

from numba import njit, prange

from amg_routing.env_constants import DEFAULT_G2G_FADING
from amg_routing.geometry import satellite_link_allowed_matrix
from amg_routing.topology import compute_topology_matrices as _compute_topology_matrices


K0 = 5.0
B = 10.0
B_LEO = 30.0
PT = 0.5
GT = 10.0 ** 4
GR = 10.0 ** 4
C = 299792458.0
NOISE = 10.0 ** (-13)
LAM0 = -40.0
YETA = -10.0
WAVELENGTH = 0.025


@njit(cache=True, fastmath=True, parallel=True)
def _compute_link_delay_numba(
    distance,
    node_types,
    packet_size,
    fading_random,
    g2g_fading,
    satellite_link_allowed,
):
    n = distance.shape[0]
    link_delay = np.empty((n, n), dtype=np.float32)
    adjacent = np.zeros((n, n), dtype=np.int32)

    los_factor = np.sqrt(10.0 ** (LAM0 / 10.0))
    nlos_factor = np.sqrt((10.0 ** (YETA / 10.0)) * (10.0 ** (LAM0 / 10.0)))
    rice_sum = np.sqrt(K0 / (1.0 + K0)) + np.sqrt(1.0 / (1.0 + K0))

    for i in prange(n):
        link_delay[i, i] = 0.0
        adjacent[i, i] = 1
        for j in range(i + 1, n):
            dist = distance[i, j]
            ci = node_types[i]
            cj = node_types[j]

            if (ci == 2 or cj == 2) and not satellite_link_allowed[i, j]:
                adjacent[i, j] = 0
                adjacent[j, i] = 0
                link_delay[i, j] = np.inf
                link_delay[j, i] = np.inf
                continue

            if (ci ^ cj) == 1:
                dist_m = dist * 1000.0
                prop_delay = (dist_m / C) * 1000.0
                if fading_random[i, j] < 0.95:
                    cfc = los_factor * (dist_m ** (-1.2)) * rice_sum
                else:
                    cfc = nlos_factor * (dist_m ** (-1.75))
            elif ci == 0 and cj == 0:
                dist_m = dist * 1000.0
                prop_delay = (dist_m / C) * 1000.0
                if g2g_fading:
                    u = fading_random[i, j]
                    if u < 1e-12:
                        u = 1e-12
                    cfc = nlos_factor * (dist_m ** (-1.75)) * np.sqrt(-np.log(u))
                else:
                    cfc = nlos_factor * (dist_m ** (-1.75))
            elif ci == 1 and cj == 1:
                dist_m = dist * 1000.0
                prop_delay = (dist_m / C) * 1000.0
                cfc = los_factor * (dist_m ** (-1.2))
            elif ci == 2 or cj == 2:
                dist_m = dist * 1000.0
                prop_delay = (dist_m / C) * 1000.0
                denom = (4.0 * np.pi * dist_m) ** 2
                cfc = np.sqrt((GT * GR * WAVELENGTH * WAVELENGTH) / denom) if denom > 0.0 else 0.0
            else:
                prop_delay = 0.0
                cfc = 0.0

            sn = ((cfc ** 2) * PT) / NOISE
            if sn <= 1.0:
                adjacent[i, j] = 0
                adjacent[j, i] = 0
                link_delay[i, j] = np.inf
                link_delay[j, i] = np.inf
            else:
                adjacent[i, j] = 1
                adjacent[j, i] = 1
                bandwidth = B_LEO if ci == 2 or cj == 2 else B
                rate = (bandwidth * (10.0 ** 6) * np.log(1.0 + sn)) / (8.0 * 1024.0)
                delay = (packet_size / rate) * 1000.0 + prop_delay
                link_delay[i, j] = delay
                link_delay[j, i] = delay

    return link_delay, adjacent


def compute_topology_matrices(lon, lat, alt):
    return _compute_topology_matrices(lon, lat, alt)


def compute_link_delay_matrix(
    distance,
    node_types,
    packet_size,
    g2g_fading=DEFAULT_G2G_FADING,
    satellite_link_allowed: Optional[np.ndarray] = None,
):
    node_types = np.asarray(node_types, dtype=np.int32)
    distance = np.asarray(distance, dtype=np.float32)
    if satellite_link_allowed is None:
        satellite_link_allowed = np.ones(distance.shape, dtype=np.bool_)
    else:
        satellite_link_allowed = np.asarray(satellite_link_allowed, dtype=np.bool_)
        if satellite_link_allowed.shape != distance.shape:
            raise ValueError(
                "satellite_link_allowed shape "
                f"{satellite_link_allowed.shape} does not match distance shape {distance.shape}"
            )
    fading_random = np.random.random(distance.shape).astype(np.float32)
    return _compute_link_delay_numba(
        distance,
        node_types,
        float(packet_size),
        fading_random,
        bool(g2g_fading),
        satellite_link_allowed,
    )


def compute_environment_matrices(
    lon,
    lat,
    alt,
    node_types,
    packet_size,
    g2g_fading=DEFAULT_G2G_FADING,
    min_elevation_deg: Optional[float] = None,
    allow_isl: bool = True,
):
    # Topology distances are km; channel propagation/path-loss branches convert
    # to meters locally before applying speed-of-light and Friis equations.
    distance, distance2, adjacent = compute_topology_matrices(lon, lat, alt)
    satellite_link_allowed = satellite_link_allowed_matrix(
        lon,
        lat,
        alt,
        node_types,
        min_elevation_deg=min_elevation_deg,
        allow_isl=allow_isl,
    )
    link_delay, adjacent = compute_link_delay_matrix(
        distance,
        node_types,
        packet_size,
        g2g_fading=g2g_fading,
        satellite_link_allowed=satellite_link_allowed,
    )
    return distance, distance2, adjacent, link_delay



