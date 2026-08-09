"""Regression tests for traffic-plan generation."""

from __future__ import annotations

import unittest

import numpy as np

from amg_routing.traffic import make_poisson_traffic


class PoissonTrafficTests(unittest.TestCase):
    def test_zero_initial_draw_is_repaired_for_generator(self):
        plan = make_poisson_traffic(
            lambda_rate=0.0,
            num_flows=6,
            add_rounds=5,
            interval_ms=30.0,
            rng=np.random.default_rng(2026),
            initial_mode="poisson",
        )
        self.assertEqual(int(plan.initial_packets.sum()), 1)
        self.assertEqual(plan.scheduled_packet_batches.shape, (5, 6))

    def test_zero_initial_draw_is_repaired_for_random_state(self):
        plan = make_poisson_traffic(
            lambda_rate=0.0,
            num_flows=6,
            add_rounds=5,
            interval_ms=30.0,
            rng=np.random.RandomState(2026),
            initial_mode="poisson",
        )
        self.assertEqual(int(plan.initial_packets.sum()), 1)
        self.assertEqual(plan.scheduled_packet_batches.shape, (5, 6))


if __name__ == "__main__":
    unittest.main()
