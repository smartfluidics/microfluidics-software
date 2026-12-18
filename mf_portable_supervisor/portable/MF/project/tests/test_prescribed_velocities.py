# -*- coding: utf-8 -*-
from __future__ import annotations

import unittest
from pathlib import Path

from closed_loop.velocities import (
    PUMP_ORDER,
    load_prescribed_points,
    parse_selected_velocities_line,
    velocities_to_flows,
)
from closed_loop.prescribed import PrescribedPointsOptimizer
from closed_loop.optimizer import StopCriteria


class VelocityTests(unittest.TestCase):
    def test_parse_and_rescale_to_40(self):
        line = "selected_velocities = [0, 191, 191, 143, 476, 0, 190, 0]  # bayes 205"
        vel = parse_selected_velocities_line(line)
        self.assertEqual(len(vel), 8)
        flows = velocities_to_flows(vel, total_flow=40.0)
        self.assertAlmostEqual(sum(flows[k] for k in PUMP_ORDER), 40.0, places=6)
        self.assertEqual(flows["TEOS"], 0.0)
        self.assertGreater(flows["Ag"], 0.0)
        self.assertAlmostEqual(flows["ASC"], flows["Ag"], places=6)

    def test_load_example_csv(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "prescribed_replay_example.csv"
        if not path.exists():
            self.skipTest("example csv missing")
        pts = load_prescribed_points(path, total_flow=40.0)
        self.assertGreaterEqual(len(pts), 1)
        for p in pts:
            self.assertAlmostEqual(sum(p[k] for k in PUMP_ORDER), 40.0, places=5)
            self.assertEqual(p["_phase"], "prescribed")

    def test_load_first_bayes_replay_csv(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "bayes_first_points_replay.csv"
        self.assertTrue(path.is_file(), "bayes_first_points_replay.csv missing")
        pts = load_prescribed_points(path, total_flow=40.0)
        self.assertEqual(len(pts), 20)
        for p in pts:
            self.assertAlmostEqual(sum(p[k] for k in PUMP_ORDER), 40.0, places=5)

    def test_prescribed_optimizer_queue(self):
        pts = [
            velocities_to_flows([0, 100, 100, 50, 50, 0, 50, 50], total_flow=40.0),
            velocities_to_flows([0, 200, 200, 0, 0, 0, 100, 0], total_flow=40.0),
        ]
        opt = PrescribedPointsOptimizer(
            pts,
            stop=StopCriteria(max_points=2, n_no_improve=999),
        )
        a = opt.suggest()
        b = opt.suggest()
        self.assertEqual(a["_phase"], "prescribed")
        self.assertAlmostEqual(sum(a[k] for k in PUMP_ORDER), 40.0, places=5)
        self.assertAlmostEqual(sum(b[k] for k in PUMP_ORDER), 40.0, places=5)
        with self.assertRaises(RuntimeError):
            opt.suggest()


if __name__ == "__main__":
    unittest.main()
