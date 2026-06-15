"""Observation feature helpers for the SAGIN routing environment."""

from __future__ import annotations

import numpy as np

from amg_routing.env_constants import (
    GEOMETRY_LAT0,
    GEOMETRY_LON0,
    HIGH_ALTITUDE_ALT_SCALE,
    HIGH_ALTITUDE_LON_LAT_SCALE,
    HIGH_ALTITUDE_THRESHOLD,
    LOW_ALTITUDE_ALT_SCALE,
)


def normalize_flat_position_group(feature_vector, base_idx, geometry_lon_span, geometry_lat_span):
    """Normalize one lon/lat/alt group.

    Altitude is in km.  Ground/UAV rows use the local geometry span, while
    satellite rows use the fixed high-altitude scaling inherited from JLK.
    """
    lon_idx = base_idx
    lat_idx = base_idx + 1
    alt_idx = base_idx + 2
    if feature_vector[alt_idx] > HIGH_ALTITUDE_THRESHOLD:
        feature_vector[lon_idx] = feature_vector[lon_idx] / HIGH_ALTITUDE_LON_LAT_SCALE
        feature_vector[lat_idx] = feature_vector[lat_idx] / HIGH_ALTITUDE_LON_LAT_SCALE
        feature_vector[alt_idx] = feature_vector[alt_idx] / HIGH_ALTITUDE_ALT_SCALE
    else:
        feature_vector[alt_idx] /= LOW_ALTITUDE_ALT_SCALE
        if feature_vector[lon_idx] != 0:
            feature_vector[lon_idx] = (feature_vector[lon_idx] - GEOMETRY_LON0) / geometry_lon_span
            feature_vector[lat_idx] = (feature_vector[lat_idx] - GEOMETRY_LAT0) / geometry_lat_span


def normalize_matrix_position_group(feature_matrix, base_idx, geometry_lon_span, geometry_lat_span):
    """Normalize a matrix of lon/lat/alt groups with altitude in km."""
    lon_col = base_idx
    lat_col = base_idx + 1
    alt_col = base_idx + 2
    low_altitude_mask = (
        (feature_matrix[:, lon_col] != 0)
        & (feature_matrix[:, alt_col] < HIGH_ALTITUDE_THRESHOLD)
    )
    feature_matrix[low_altitude_mask, lon_col] = (
        feature_matrix[low_altitude_mask, lon_col] - GEOMETRY_LON0
    ) / geometry_lon_span
    feature_matrix[low_altitude_mask, lat_col] = (
        feature_matrix[low_altitude_mask, lat_col] - GEOMETRY_LAT0
    ) / geometry_lat_span
    feature_matrix[low_altitude_mask, alt_col] = (
        feature_matrix[low_altitude_mask, alt_col] / LOW_ALTITUDE_ALT_SCALE
    )

    high_altitude_mask = feature_matrix[:, alt_col] > HIGH_ALTITUDE_THRESHOLD
    feature_matrix[high_altitude_mask, lon_col] = (
        feature_matrix[high_altitude_mask, lon_col] / HIGH_ALTITUDE_LON_LAT_SCALE
    )
    feature_matrix[high_altitude_mask, lat_col] = (
        feature_matrix[high_altitude_mask, lat_col] / HIGH_ALTITUDE_LON_LAT_SCALE
    )
    feature_matrix[high_altitude_mask, alt_col] = (
        feature_matrix[high_altitude_mask, alt_col] / HIGH_ALTITUDE_ALT_SCALE
    )


def candidate_feature_matrix(node_table, candidate_nodes, feature_cols, action_dim):
    candidate_features = np.zeros((action_dim, len(feature_cols)), dtype=np.float32)
    if len(candidate_nodes) > 0:
        candidate_features[:len(candidate_nodes)] = (
            node_table[candidate_nodes][:, feature_cols].astype(np.float32)
        )
    return candidate_features


def tiled_action_feature_matrix(feature_vector, action_dim, num_active_rows):
    tiled_features = np.tile(feature_vector, (num_active_rows, 1))
    if len(tiled_features) < action_dim:
        tiled_features = np.pad(
            tiled_features,
            ((0, action_dim - len(tiled_features)), (0, 0)),
            "constant",
        )
    return tiled_features
