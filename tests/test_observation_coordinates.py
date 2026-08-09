from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
import tempfile
import unittest

import numpy as np

from amg_routing.env import SaginRoutingEnv
from amg_routing.generation.wide_area_snapshots import (
    generate_wide_area_snapshots,
)
from amg_routing.observation_coordinates import (
    LEGACY_COORDINATE_PROFILE,
    WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE,
    common_enu_lon_lat,
    normalize_common_enu_matrix_position_group,
    validate_checkpoint_coordinate_profile,
    wide_area_reference_from_metadata,
)
from amg_routing.snapshots import build_node_types


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SATELLITE_TRACE_PATH = REPOSITORY_ROOT / "data" / "sat_snapshots" / "Iridium-NEXT"


@lru_cache(maxsize=1)
def _generated_snapshot_paths():
    temporary_directory = tempfile.TemporaryDirectory(
        prefix="amg-routing-wide-area-tests-"
    )
    snapshot_path = (
        Path(temporary_directory.name) / "sagin_wide_area_600km_stratified.npy"
    )
    generate_wide_area_snapshots(
        num_snapshots=3,
        train_split=1,
        validation_split=2,
        num_tle_epochs=100,
        train_tle_epochs=80,
        validation_tle_epochs=10,
        tle_split_mode="geometry_stratified_random",
        output_path=str(snapshot_path),
        sat_data_path=str(SATELLITE_TRACE_PATH),
    )
    return temporary_directory, snapshot_path, snapshot_path.with_suffix(".json")


@lru_cache(maxsize=1)
def _wide_area_fixture():
    _temporary_directory, snapshot_path, metadata_path = (
        _generated_snapshot_paths()
    )
    snapshots = np.load(snapshot_path, allow_pickle=True)
    snapshot = np.asarray(snapshots[0], dtype=object)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    reference_lon, reference_lat = wide_area_reference_from_metadata(metadata)
    source_nodes = np.asarray([0, 108, 216, 1, 109, 217], dtype=np.int32)
    destination_nodes = np.asarray([108, 216, 0, 2, 110, 218], dtype=np.int32)
    return (
        snapshot,
        metadata,
        reference_lon,
        reference_lat,
        source_nodes,
        destination_nodes,
    )


def _make_env(profile):
    (
        snapshot,
        _metadata,
        reference_lon,
        reference_lat,
        source_nodes,
        destination_nodes,
    ) = _wide_area_fixture()
    np.random.seed(13579)
    env = SaginRoutingEnv(
        snapshot,
        10,
        list(build_node_types(snapshot, num_satellites=3)),
        destination_nodes=destination_nodes,
        geometry_norm_scale=67.0,
        g2g_fading=False,
        min_elevation_deg=5.0,
        allow_isl=False,
        candidate_mode="visible_satellites_first",
        candidate_order_salt="coordinate_profile_test",
        observation_coordinate_profile=profile,
        observation_coordinate_reference_longitude_deg=reference_lon,
        observation_coordinate_reference_latitude_deg=reference_lat,
        observation_coordinate_scale_km=600.0,
    )
    current_nodes = env.reset(source_nodes, np.ones(6, dtype=np.int32))
    return env, current_nodes


def _assert_candidates_equal(left, right):
    assert len(left) == len(right)
    for left_row, right_row in zip(left, right):
        np.testing.assert_array_equal(left_row, right_row)


def _assert_only_columns_change(legacy, common, allowed_columns):
    legacy = np.asarray(legacy)
    common = np.asarray(common)
    assert legacy.shape == common.shape
    other_columns = [
        column
        for column in range(legacy.shape[-1])
        if column not in set(allowed_columns)
    ]
    np.testing.assert_array_equal(
        legacy[..., other_columns],
        common[..., other_columns],
    )
    assert np.isfinite(common).all()


def _check_domain_centers_map_to_minus_half_zero_plus_half():
    _temporary_directory, _snapshot_path, metadata_path = (
        _generated_snapshot_paths()
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    reference_lon, reference_lat = wide_area_reference_from_metadata(metadata)
    centers = [domain["center"] for domain in metadata["domains"]]
    east, north = common_enu_lon_lat(
        [center["longitude_deg"] for center in centers],
        [center["latitude_deg"] for center in centers],
        reference_longitude_deg=reference_lon,
        reference_latitude_deg=reference_lat,
        scale_km=600.0,
    )
    np.testing.assert_allclose(east, [-0.5, 0.0, 0.5], atol=1e-3)
    np.testing.assert_allclose(north, [0.0, 0.0, 0.0], atol=1e-12)


def _check_ground_and_leo_share_the_same_common_lon_lat_transform():
    rows = np.asarray(
        [
            [91.5, 37.0, 0.0],
            [91.5, 37.0, 780.0],
        ],
        dtype=np.float32,
    )
    normalize_common_enu_matrix_position_group(
        rows,
        0,
        reference_longitude_deg=91.43579,
        reference_latitude_deg=36.987565,
        scale_km=600.0,
    )
    np.testing.assert_array_equal(rows[0, :2], rows[1, :2])
    assert rows[0, 2] == 0.0
    np.testing.assert_allclose(rows[1, 2], 780.0 / 700.0)


def _check_common_enu_changes_only_lon_lat_for_dqn_gat_and_amg():
    legacy_env, legacy_nodes = _make_env(LEGACY_COORDINATE_PROFILE)
    common_env, common_nodes = _make_env(
        WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE
    )
    np.testing.assert_array_equal(legacy_nodes, common_nodes)
    np.testing.assert_array_equal(
        legacy_env.node_table[:, :3],
        common_env.node_table[:, :3],
    )
    np.testing.assert_array_equal(legacy_env.distance, common_env.distance)
    np.testing.assert_array_equal(legacy_env.adjacent, common_env.adjacent)
    np.testing.assert_array_equal(legacy_env.link_delay, common_env.link_delay)

    legacy_candidates, legacy_dqn = (
        legacy_env.build_dqn_wo_mac_random_id_macro_observations(legacy_nodes)
    )
    common_candidates, common_dqn = (
        common_env.build_dqn_wo_mac_random_id_macro_observations(common_nodes)
    )
    _assert_candidates_equal(legacy_candidates, common_candidates)
    dqn_allowed = []
    for base in [*range(0, 44, 4), 44]:
        dqn_allowed.extend([base, base + 1])
    _assert_only_columns_change(
        np.stack(legacy_dqn),
        np.stack(common_dqn),
        dqn_allowed,
    )

    legacy_candidates, legacy_gat, legacy_gat_adj = (
        legacy_env.build_gat_wo_mac_random_id_macro_observations(legacy_nodes)
    )
    common_candidates, common_gat, common_gat_adj = (
        common_env.build_gat_wo_mac_random_id_macro_observations(common_nodes)
    )
    _assert_candidates_equal(legacy_candidates, common_candidates)
    np.testing.assert_array_equal(
        np.stack(legacy_gat_adj),
        np.stack(common_gat_adj),
    )
    _assert_only_columns_change(
        np.stack(legacy_gat),
        np.stack(common_gat),
        [0, 1],
    )

    legacy_candidates, legacy_amg, legacy_amg_adj = (
        legacy_env.build_amg_random_id_macro_observations(legacy_nodes)
    )
    common_candidates, common_amg, common_amg_adj = (
        common_env.build_amg_random_id_macro_observations(common_nodes)
    )
    _assert_candidates_equal(legacy_candidates, common_candidates)
    np.testing.assert_array_equal(
        np.stack(legacy_amg_adj),
        np.stack(common_amg_adj),
    )
    _assert_only_columns_change(
        np.stack(legacy_amg),
        np.stack(common_amg),
        [0, 1, 7, 8, 14, 15],
    )


def _check_completion_metrics_use_unique_admitted_packet_ids():
    env, current_nodes = _make_env(WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE)
    assert len(current_nodes) == 6
    assert env.completion_metrics()["admitted_count"] == 6
    env.add_scheduled_packets(
        np.asarray([0, 108, 216, 1, 109, 217], dtype=np.int32),
        1,
        0,
        0,
        0,
        0,
        1,
    )
    empty_delivery = env.completion_metrics()
    assert empty_delivery["admitted_count"] == 8
    assert empty_delivery["unfinished_count"] == 8
    assert np.isnan(empty_delivery["completed_packet_delay_ms"])
    assert empty_delivery["deadline_capped_delay_ms"] == 200.0

    env.delivered_packet_ids.update({0, 1})
    env.delivered_packet_delay_by_id.update({0: 20.0, 1: 40.0})
    metrics = env.completion_metrics()
    assert metrics["delivered_count"] == 2
    assert metrics["unfinished_count"] == 6
    assert metrics["completion_rate"] == 0.25
    assert metrics["completed_packet_delay_ms"] == 30.0
    assert metrics["deadline_capped_delay_ms"] == 157.5


def _check_old_main_checkpoint_is_legacy_and_rejects_common_enu():
    checkpoint = Path(
        "results/train/default_1x/checkpoints/model_amg_random_id001"
    )
    validate_checkpoint_coordinate_profile(
        checkpoint,
        LEGACY_COORDINATE_PROFILE,
    )
    with unittest.TestCase().assertRaisesRegex(ValueError, "profile mismatch"):
        validate_checkpoint_coordinate_profile(
            checkpoint,
            WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE,
            reference_longitude_deg=91.43579,
            reference_latitude_deg=36.987565,
            scale_km=600.0,
        )


def _check_common_enu_checkpoint_requires_matching_reference_and_scale(
    tmp_path,
):
    root = Path(tmp_path) / "train"
    checkpoint = root / "checkpoints" / "model"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    (root / "config.json").write_text(
        json.dumps(
            {
                "observation_coordinate_profile": (
                    WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE
                ),
                "observation_coordinate_reference": {
                    "domain": "B",
                    "longitude_deg": 91.43579,
                    "latitude_deg": 36.987565,
                },
                "observation_coordinate_scale_km": 600.0,
            }
        ),
        encoding="utf-8",
    )
    validate_checkpoint_coordinate_profile(
        checkpoint,
        WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE,
        reference_longitude_deg=91.43579,
        reference_latitude_deg=36.987565,
        scale_km=600.0,
    )
    with unittest.TestCase().assertRaisesRegex(ValueError, "scale mismatch"):
        validate_checkpoint_coordinate_profile(
            checkpoint,
            WIDE_AREA_COMMON_ENU_COORDINATE_PROFILE,
            reference_longitude_deg=91.43579,
            reference_latitude_deg=36.987565,
            scale_km=300.0,
        )


class ObservationCoordinateTests(unittest.TestCase):
    def test_domain_centers_map_to_minus_half_zero_plus_half(self):
        _check_domain_centers_map_to_minus_half_zero_plus_half()

    def test_ground_and_leo_share_common_lon_lat_transform(self):
        _check_ground_and_leo_share_the_same_common_lon_lat_transform()

    def test_only_lon_lat_change_for_dqn_gat_and_amg(self):
        _check_common_enu_changes_only_lon_lat_for_dqn_gat_and_amg()

    def test_completion_metrics_use_unique_packet_ids(self):
        _check_completion_metrics_use_unique_admitted_packet_ids()

    def test_old_main_checkpoint_is_legacy(self):
        _check_old_main_checkpoint_is_legacy_and_rejects_common_enu()

    def test_common_checkpoint_reference_and_scale_match(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            _check_common_enu_checkpoint_requires_matching_reference_and_scale(
                temp_dir
            )


if __name__ == "__main__":
    unittest.main()
