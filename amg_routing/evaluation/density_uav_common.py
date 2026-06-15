"""Shared UAV-density topology helpers for evaluation and validation."""

from __future__ import annotations

import numpy as np

from amg_routing.env_constants import DEFAULT_G2G_FADING
from amg_routing.masking import mask_inactive_nodes
from amg_routing.seed import set_global_seed
from amg_routing.snapshots import build_node_types
from amg_routing.evaluation.density_common import cell_bounds, make_default_row, preserve_original_channel_in_extended
from amg_routing.evaluation.rollout import make_env


def build_selection_table(seed):
    rng = np.random.RandomState(int(seed) + 73001)
    table = {}
    for cell in range(9):
        table[f"{cell}_lower_perm"] = [int(x) for x in rng.permutation(4)]
        table[f"{cell}_upper_perm"] = [int(x) for x in rng.permutation(4)]

        table[f"{cell}_lower"] = int(table[f"{cell}_lower_perm"][0])
        table[f"{cell}_upper"] = int(table[f"{cell}_upper_perm"][0])
    return table


def original_uav_nodes_per_layer(cell):
    base = int(cell) * 12
    lower = list(range(base + 4, base + 8))
    upper = list(range(base + 8, base + 12))
    return lower, upper


def active_original_nodes_for_uav_count(uav_count, selection_table, protected_nodes, num_satellites=3):
    """Active nodes for UAV<=4 on original 111-node topology."""
    uav_count = int(uav_count)
    if uav_count < 1 or uav_count > 4:
        raise ValueError(f"uav_count must be between 1 and 4 here, got {uav_count}")

    active = set()

    for cell in range(9):
        base = cell * 12
        active.update(range(base, base + 4))

        lower, upper = original_uav_nodes_per_layer(cell)

        lower_perm = selection_table[f"{cell}_lower_perm"]
        upper_perm = selection_table[f"{cell}_upper_perm"]

        for idx in lower_perm[:uav_count]:
            active.add(lower[int(idx)])
        for idx in upper_perm[:uav_count]:
            active.add(upper[int(idx)])

    active.update(int(x) for x in protected_nodes)

    n_non_sat = 108
    active.update(range(n_non_sat, n_non_sat + int(num_satellites)))
    return sorted(active)


def build_extended_snapshot_uav_count(base_snapshot, global_snapshot_idx, args, uav_count):
    """Build extended topology for UAV>4 per air cube."""
    uav_count = int(uav_count)
    if uav_count <= 4:
        raise ValueError(f"Extended snapshot is only for uav_count>4, got {uav_count}")

    extra_per_air_cube = uav_count - 4

    base = np.asarray(base_snapshot, dtype=object)
    n_cols = base.shape[1]

    rows = []
    for i in range(108):
        rows.append(np.copy(base[i]))

    for cell in range(9):
        lon0, lon1, lat0, lat1 = cell_bounds(cell)

        for extra in range(extra_per_air_cube):
            rng = np.random.RandomState(
                int(args.seed) + int(global_snapshot_idx) * 1009 + cell * 97 + extra * 13 + 310000 + uav_count * 17
            )
            rows.append(make_default_row(
                n_cols,
                rng.uniform(lon0, lon1),
                rng.uniform(lat0, lat1),
                rng.uniform(3.0, 6.0),
            ))

        for extra in range(extra_per_air_cube):
            rng = np.random.RandomState(
                int(args.seed) + int(global_snapshot_idx) * 1009 + cell * 97 + extra * 13 + 620000 + uav_count * 17
            )
            rows.append(make_default_row(
                n_cols,
                rng.uniform(lon0, lon1),
                rng.uniform(lat0, lat1),
                rng.uniform(6.0, 9.0),
            ))

    for s in range(args.num_satellites):
        rows.append(np.copy(base[-args.num_satellites + s]))

    return np.asarray(rows, dtype=object)


def make_reference_for_count(base_snapshot, global_idx, action_dim, destination_nodes, uav_count, selection_table, protected_nodes, args):
    uav_count = int(uav_count)
    g2g_fading = bool(getattr(args, "g2g_fading", DEFAULT_G2G_FADING))

    if uav_count <= 4:
        snapshot = np.copy(base_snapshot)
        node_types = build_node_types(snapshot, args.num_satellites)

        set_global_seed(int(args.seed) + int(global_idx))
        ref = make_env(
            snapshot,
            action_dim,
            node_types,
            destination_nodes,
            g2g_fading=g2g_fading,
        )

        if uav_count < 4:
            active = active_original_nodes_for_uav_count(uav_count, selection_table, protected_nodes, args.num_satellites)
            mask_inactive_nodes(ref, active)

        return snapshot, node_types, ref

    orig_snapshot = np.copy(base_snapshot)
    orig_node_types = build_node_types(orig_snapshot, args.num_satellites)
    set_global_seed(int(args.seed) + int(global_idx))
    orig_ref = make_env(
        orig_snapshot,
        action_dim,
        orig_node_types,
        destination_nodes,
        g2g_fading=g2g_fading,
    )

    ext_snapshot = build_extended_snapshot_uav_count(base_snapshot, global_idx, args, uav_count)
    ext_node_types = build_node_types(ext_snapshot, args.num_satellites)
    set_global_seed(int(args.seed) + int(global_idx) + 909000 + uav_count * 1000)
    ext_ref = make_env(
        ext_snapshot,
        action_dim,
        ext_node_types,
        destination_nodes,
        g2g_fading=g2g_fading,
    )
    preserve_original_channel_in_extended(ext_ref, orig_ref, original_n=111, num_satellites=args.num_satellites)
    return ext_snapshot, ext_node_types, ext_ref
