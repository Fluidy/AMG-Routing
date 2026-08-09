"""Regression tests for the wide-area SAGIN extensions."""

from __future__ import annotations

import unittest

import numpy as np

from amg_routing.channel import compute_environment_matrices
from amg_routing.env import SaginRoutingEnv
from amg_routing.evaluation.wide_area import (
    build_base_episode_plan,
    lambda_rate_seed_slot,
)
from amg_routing.generation.default_snapshots import _with_snapshot_columns
from amg_routing.generation.wide_area_snapshots import (
    _stratified_snapshot_tle_epoch_indices,
    stratified_tle_epoch_split,
)
from amg_routing.geometry import elevation_angle_deg, free_space_path_loss_db
from amg_routing.validation.unified import DEFAULT_SCORE_TOLERANCE
from amg_routing.validation.wide_area import parse_args as parse_validation_args
from amg_routing.wide_area_flows import (
    BALANCED_FLOW_ROLES,
    balanced_flow_pools_from_metadata,
    flow_pools_for_episode,
)


class ValidationSelectionDefaultTests(unittest.TestCase):
    def test_unified_validation_uses_three_percent_score_tolerance(self):
        self.assertEqual(DEFAULT_SCORE_TOLERANCE, 0.03)

    def test_wide_area_validation_uses_three_percent_score_tolerance(self):
        args = parse_validation_args(["--model-ids", "1"])
        self.assertEqual(args.score_tolerance, 0.03)


class GeometryTests(unittest.TestCase):
    def test_overhead_satellite_has_ninety_degree_elevation(self):
        elevation = elevation_angle_deg(91.0, 37.0, 0.0, 91.0, 37.0, 780.0)
        self.assertAlmostEqual(float(elevation), 90.0, places=8)

    def test_free_space_path_loss_increases_with_distance(self):
        values = free_space_path_loss_db(np.asarray([500.0, 1000.0]))
        self.assertGreater(float(values[1]), float(values[0]))
        self.assertAlmostEqual(float(values[1] - values[0]), 6.0206, places=3)


class TleSplitTests(unittest.TestCase):
    @staticmethod
    def _feature_records():
        return [
            {
                "tle_epoch_index": epoch_id,
                "common_visible_satellites": 2 + epoch_id % 2,
                "median_spatial_elevation_spread_deg": 1.0 + 0.1 * epoch_id,
                "median_spatial_path_loss_spread_db": 0.5 + 0.02 * epoch_id,
            }
            for epoch_id in range(100)
        ]

    def test_geometry_stratified_split_is_deterministic_disjoint_and_balanced(self):
        kwargs = {
            "train_tle_epochs": 80,
            "validation_tle_epochs": 10,
            "test_tle_epochs": 10,
            "seed": 2025,
            "num_strata": 10,
        }
        first = stratified_tle_epoch_split(self._feature_records(), **kwargs)
        second = stratified_tle_epoch_split(self._feature_records(), **kwargs)
        self.assertEqual(first["epoch_ids"], second["epoch_ids"])

        split_ids = {
            split: set(epoch_ids)
            for split, epoch_ids in first["epoch_ids"].items()
        }
        self.assertEqual(
            {split: len(epoch_ids) for split, epoch_ids in split_ids.items()},
            {"train": 80, "validation": 10, "test": 10},
        )
        self.assertFalse(split_ids["train"] & split_ids["validation"])
        self.assertFalse(split_ids["train"] & split_ids["test"])
        self.assertFalse(split_ids["validation"] & split_ids["test"])
        self.assertEqual(set.union(*split_ids.values()), set(range(100)))

        counts = {
            split: {stratum: 0 for stratum in range(10)}
            for split in split_ids
        }
        for record in first["epoch_features"]:
            counts[record["split"]][record["geometry_stratum"]] += 1
        self.assertEqual(set(counts["train"].values()), {8})
        self.assertEqual(set(counts["validation"].values()), {1})
        self.assertEqual(set(counts["test"].values()), {1})

    def test_snapshot_ranges_only_use_their_assigned_tle_epochs(self):
        split = stratified_tle_epoch_split(
            self._feature_records(),
            train_tle_epochs=80,
            validation_tle_epochs=10,
            test_tle_epochs=10,
            seed=2025,
            num_strata=10,
        )
        indices = _stratified_snapshot_tle_epoch_indices(
            num_snapshots=5001,
            train_split=4000,
            validation_split=4500,
            split_epoch_ids=split["epoch_ids"],
        )
        self.assertEqual(len(indices), 5001)
        ranges = {
            "train": (0, 4000),
            "validation": (4000, 4500),
            "test": (4500, 5001),
        }
        for name, (start, stop) in ranges.items():
            self.assertEqual(
                set(indices[start:stop]),
                set(split["epoch_ids"][name]),
            )

    def test_validation_episode_plan_cannot_read_test_snapshots(self):
        epoch_indices = np.asarray(
            [0, 0, 1, 1, 2, 2, 3, 3],
            dtype=np.int32,
        )
        metadata = {
            "snapshot_tle_epoch_indices": epoch_indices.tolist(),
            "snapshot_split_ranges": {
                "train": [0, 4],
                "validation": [4, 6],
                "test": [6, 8],
            },
            "tle_split": {
                "epoch_ids": {
                    "train": [0, 1],
                    "validation": [2],
                    "test": [3],
                }
            },
            "tle_epoch_timestamps": [
                "2025-01-01T00:00:00",
                "2025-01-01T00:00:01",
                "2025-01-01T00:00:02",
                "2025-01-01T00:00:03",
            ],
            "flow_pools": [
                {
                    "source_pool": [0, 1],
                    "destination_pool": [2, 3],
                }
            ],
        }
        plan = build_base_episode_plan(
            metadata,
            split="validation",
            seed=2025,
            traffic_seeds_per_epoch=5,
            max_tle_epochs=0,
        )
        self.assertEqual(len(plan), 5)
        self.assertEqual({row["tle_epoch_index"] for row in plan}, {2})
        self.assertTrue(
            all(4 <= row["global_snapshot_idx"] < 6 for row in plan)
        )

    def test_balanced_flow_schedule_uses_one_based_episode_parity(self):
        metadata = {
            "num_domains": 3,
            "num_terrestrial_uav": 324,
        }
        schedules = balanced_flow_pools_from_metadata(metadata)
        default = schedules["odd"]

        first, first_pattern = flow_pools_for_episode(
            default,
            1,
            flow_pools_by_episode_parity=schedules,
        )
        second, second_pattern = flow_pools_for_episode(
            default,
            2,
            flow_pools_by_episode_parity=schedules,
        )

        self.assertEqual(first_pattern, "odd")
        self.assertEqual(second_pattern, "even")
        self.assertEqual(
            tuple(
                (role["source_domain"], role["destination_domain"])
                for role in first
            ),
            BALANCED_FLOW_ROLES["odd"],
        )
        self.assertEqual(
            tuple(
                (role["source_domain"], role["destination_domain"])
                for role in second
            ),
            BALANCED_FLOW_ROLES["even"],
        )

    def test_lambda_rollout_seed_slot_is_subset_invariant(self):
        self.assertEqual(
            [lambda_rate_seed_slot(rate) for rate in (50, 100, 150, 200)],
            [0, 1, 2, 3],
        )
        self.assertEqual(lambda_rate_seed_slot(100), 1)


class ChannelTests(unittest.TestCase):
    def test_default_channel_options_preserve_legacy_behavior(self):
        lon = np.asarray([91.0, 91.001, 91.0], dtype=np.float64)
        lat = np.asarray([37.0, 37.001, 37.0], dtype=np.float64)
        alt = np.asarray([0.0, 5.0, 780.0], dtype=np.float64)
        node_types = [0, 1, 2]

        np.random.seed(7)
        legacy = compute_environment_matrices(
            lon,
            lat,
            alt,
            node_types,
            packet_size=2,
            g2g_fading=True,
        )
        np.random.seed(7)
        explicit = compute_environment_matrices(
            lon,
            lat,
            alt,
            node_types,
            packet_size=2,
            g2g_fading=True,
            min_elevation_deg=None,
            allow_isl=True,
        )
        for legacy_matrix, explicit_matrix in zip(legacy, explicit):
            np.testing.assert_allclose(legacy_matrix, explicit_matrix)

    def test_wide_area_channel_masks_isl_and_below_horizon_link(self):
        lon = np.asarray([91.0, 91.0, -89.0], dtype=np.float64)
        lat = np.asarray([37.0, 37.0, -37.0], dtype=np.float64)
        alt = np.asarray([0.0, 780.0, 780.0], dtype=np.float64)
        node_types = [0, 2, 2]
        _, _, adjacent, link_delay = compute_environment_matrices(
            lon,
            lat,
            alt,
            node_types,
            packet_size=2,
            g2g_fading=False,
            min_elevation_deg=5.0,
            allow_isl=False,
        )
        self.assertEqual(int(adjacent[0, 1]), 1)
        self.assertEqual(int(adjacent[0, 2]), 0)
        self.assertEqual(int(adjacent[1, 2]), 0)
        self.assertTrue(np.isfinite(link_delay[0, 1]))
        self.assertTrue(np.isinf(link_delay[0, 2]))
        self.assertTrue(np.isinf(link_delay[1, 2]))


class CandidateTests(unittest.TestCase):
    @staticmethod
    def _environment(candidate_mode: str) -> SaginRoutingEnv:
        coordinates = np.asarray(
            [
                [91.000, 37.000, 0.0],
                [91.001, 37.000, 0.0],
                [91.002, 37.000, 0.0],
                [91.000, 37.000, 780.0],
            ],
            dtype=np.float32,
        )
        snapshot = _with_snapshot_columns(coordinates[None, :, :])[0]
        distance = np.asarray(
            [
                [0.0, 1.0, 2.0, 800.0],
                [1.0, 0.0, 1.0, 800.0],
                [2.0, 1.0, 0.0, 800.0],
                [800.0, 800.0, 800.0, 0.0],
            ],
            dtype=np.float32,
        )
        adjacent = np.ones((4, 4), dtype=np.int32)
        link_delay = np.where(adjacent, 1.0, np.inf).astype(np.float32)
        np.fill_diagonal(link_delay, 0.0)
        return SaginRoutingEnv(
            snapshot,
            action_dim=2,
            node_types=[0, 0, 0, 2],
            destination_nodes=np.asarray([2], dtype=np.int32),
            precomputed_topology={
                "distance": distance,
                "distance2": distance,
                "adjacent": adjacent,
                "link_delay": link_delay,
            },
            candidate_mode=candidate_mode,
        )

    def test_legacy_candidate_mode_keeps_nearest_neighbors(self):
        env = self._environment("nearest")
        self.assertEqual(env._select_candidates(0, 2).tolist(), [2, 1])

    def test_wide_area_candidate_mode_reserves_visible_satellite(self):
        env = self._environment("visible_satellites_first")
        self.assertEqual(set(env._select_candidates(0, 2).tolist()), {2, 3})


class RoutingUsageTests(unittest.TestCase):
    def test_successful_satellite_uplink_is_counted_without_changing_step(self):
        coordinates = np.asarray(
            [
                [91.0, 37.0, 0.0],
                [91.0, 37.0, 780.0],
            ],
            dtype=np.float32,
        )
        snapshot = _with_snapshot_columns(coordinates[None, :, :])[0]
        distance = np.asarray([[0.0, 780.0], [780.0, 0.0]], dtype=np.float32)
        adjacent = np.ones((2, 2), dtype=np.int32)
        link_delay = np.asarray([[0.0, 5.0], [5.0, 0.0]], dtype=np.float32)
        env = SaginRoutingEnv(
            snapshot,
            action_dim=1,
            node_types=[0, 2],
            destination_nodes=np.asarray([1], dtype=np.int32),
            precomputed_topology={
                "distance": distance,
                "distance2": distance,
                "adjacent": adjacent,
                "link_delay": link_delay,
            },
        )
        current_nodes = env.reset_nonempty_packet_sources(
            np.asarray([0], dtype=np.int32),
            np.asarray([1], dtype=np.int32),
        )
        result = env.step(
            current_nodes,
            np.asarray([1], dtype=np.int32),
            np.asarray([0], dtype=np.int32),
        )
        self.assertTrue(bool(result[5]))
        usage = env.routing_usage()
        self.assertEqual(usage["successful_transitions"], 1)
        self.assertEqual(usage["satellite_uplinks"], 1)
        self.assertEqual(usage["satellite_downlinks"], 0)
        self.assertEqual(usage["isl_transitions"], 0)
        self.assertEqual(usage["unique_packets_using_satellite"], 1)
        self.assertAlmostEqual(usage["satellite_transition_fraction"], 1.0)
        self.assertEqual(usage["satellite_0_transitions"], 1)
        self.assertAlmostEqual(usage["satellite_0_share"], 1.0)


if __name__ == "__main__":
    unittest.main()
