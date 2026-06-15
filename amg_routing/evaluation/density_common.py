"""Shared topology helpers for density-sweep evaluators."""

from __future__ import annotations

import numpy as np

from amg_routing.masking import refresh_routing_state


def make_default_row(n_cols, lon, lat, alt):
    row = np.empty(n_cols, dtype=object)
    row[0] = float(lon)
    row[1] = float(lat)
    row[2] = float(alt)
    defaults = [0, 0, 0, [-1], [-1], [-1], [-1], 0, [-1]]
    for i in range(3, n_cols):
        row[i] = defaults[i - 3] if i - 3 < len(defaults) else [-1]
    return row


def cell_bounds(cell):
    row = int(cell // 3)
    col = int(cell % 3)
    lon0 = 91.38506 + col * 0.03382
    lon1 = lon0 + 0.03382
    lat0 = 36.94684 + row * 0.02715
    lat1 = lat0 + 0.02715
    return lon0, lon1, lat0, lat1


def preserve_original_channel_in_extended(extended_env, original_env, original_n=111, num_satellites=3):
    """Preserve original channel matrices inside an extended density environment."""
    ext_n = extended_env.num_nodes
    ext_sat_start = ext_n - int(num_satellites)

    mapping = list(range(108)) + list(range(ext_sat_start, ext_sat_start + int(num_satellites)))
    mapping = np.asarray(mapping, dtype=np.int64)

    for name in ["distance", "distance2", "adjacent", "link_delay"]:
        if hasattr(extended_env, name) and hasattr(original_env, name):
            ext_mat = getattr(extended_env, name)
            orig_mat = getattr(original_env, name)
            ext_mat[np.ix_(mapping, mapping)] = orig_mat[:original_n, :original_n]
            setattr(extended_env, name, ext_mat)

    return refresh_routing_state(extended_env)
