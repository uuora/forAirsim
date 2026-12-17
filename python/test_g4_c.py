import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from dual_target_control.settling_live import SettlingRuntime
from dual_target_control.small_field_live import SmallFieldRuntime
from trajectory_research.settling import settling_events
from trajectory_research.terminal_braking import BrakeWindow, eligible
from run_g4_c import GATE, QUALITY, schedule
from verify_g4_c import comparison, csv_events


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.rules = dict(target_distance_mode="center", terminal_position_m=.25,
                          terminal_speed_mps=.5, waypoint_radius_m=.30, max_sample_gap_s=.1)
        self.spec = dict(policy="pass", small_field=self.rules, waypoints=[[-1., 0., 0.], [0., 0., 0.]])
        self.stamps = 1_798_000_000_000_000_000 + np.arange(46, dtype=np.int64) * 100_000_000
        self.p = np.zeros((46, 3))
        self.v = np.zeros_like(self.p)
        self.p[:4, 0] = -2.
        self.p[4, 0] = -1.
        self.p[5:, 0] = .25
        self.v[5:, 0] = .50

    def observe(self):
        return settling_events(self.stamps, self.p, self.v, self.spec, 1.5)

    def test_inclusive_limits_and_dwell_before_reference_end(self):
        result = self.observe()
        self.assertTrue(result["observed"] and result["end_passed"])
        self.assertFalse(result["reexit"])
        self.assertEqual(result["hit_s"], .5)
        self.assertEqual(result["confirm_s"], 1.)
        self.assertEqual(csv_events(self.stamps, self.p, self.v, self.spec, 15), (5, 5, 10, None))

    def test_reset_and_exit(self):
        self.v[9, 0] = .501
        self.p[25, 0] = .251
        result = self.observe()
        self.assertEqual(result["hit_s"], .5)
        self.assertEqual(result["set_s"], 1.)
        self.assertEqual(result["confirm_s"], 1.5)
        self.assertEqual(result["first_exit_s"], 2.5)
        self.assertTrue(result["reexit"])
        self.assertEqual(csv_events(self.stamps, self.p, self.v, self.spec, 15), (5, 10, 15, 25))

    def test_dwell_uses_exact_simulator_nanoseconds(self):
        self.stamps[10:] -= 1
        self.assertEqual(self.observe()["confirm_index"], 11)
        self.assertFalse(self.observe()["observed"])
        self.assertIsNone(self.observe()["reexit"])

    def test_missing_tail_is_unobserved(self):
        result = settling_events(self.stamps[:16], self.p[:16], self.v[:16], self.spec, 1.5)
        self.assertFalse(result["observed"])
        self.assertIsNone(result["reexit"])

    def test_no_confirmation(self):
        self.v[6::4, 0] = .51
        result = self.observe()
        self.assertTrue(result["end_passed"])
        self.assertIsNone(result["confirm_s"])
        self.assertIsNone(result["reexit"])

    def test_cannot_repair_original_failure(self):
        self.v[15, 0] = .51
        self.assertFalse(self.observe()["end_passed"])
        with self.assertRaises(ValueError):
            csv_events(self.stamps, self.p, self.v, self.spec, 15)
        self.p[4, 0] = -2.
        self.p[19, 0] = -1.
        result = self.observe()
        self.assertFalse(result["ordered"])
        self.assertIsNone(result["confirm_s"])

    def test_count_from_next_frame_only(self):
        self.spec["waypoints"][0][0] = .25
        self.assertAlmostEqual(self.observe()["hit_s"], .6)

    def test_invalid_data(self):
        for broken in (self.stamps[1], self.stamps[2] + 1):
            with self.subTest(broken=broken):
                stamps = self.stamps.copy()
                stamps[2] = broken
                with self.assertRaises(ValueError):
                    settling_events(stamps, self.p, self.v, self.spec, 1.5)
        self.v[3, 0] = np.nan
        with self.assertRaises(ValueError):
            self.observe()


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.prediction = dict(observed=True, end_passed=True, confirm_s=10., reexit=False,
                               limited_ticks=0, p95_m=.12)

    def test_fallback_is_original_plan_and_requires_qualified_b(self):
        window = object.__new__(BrakeWindow)
        window.model = SimpleNamespace(dt=.02)
        baseline = dict(plan={"group_id": "original"}, predicted=self.prediction)
        with patch.object(window, "envelopes", return_value=[]):
            plan, report = window.optimize(baseline, QUALITY)
            self.assertIs(plan, baseline["plan"])
            self.assertTrue(report["fallback"])
            self.prediction["reexit"] = True
            with self.assertRaises(ValueError):
                window.optimize(baseline, QUALITY)

    def test_rejection_of_partial_or_low_quality_predictions(self):
        self.assertTrue(eligible(self.prediction, .12))
        for field, value in (("observed", False), ("end_passed", False), ("confirm_s", None),
                             ("limited_ticks", 1), ("p95_m", .121), ("reexit", None), ("reexit", True)):
            with self.subTest(field=field):
                self.assertFalse(eligible(dict(self.prediction, **{field: value}), .12))

    def test_pair_requires_matching_fingerprint(self):
        conditions = dict(b={"condition": "a"}, bc={"condition": "b"})
        with self.assertRaisesRegex(ValueError, "Mixed conditions"):
            comparison(1, "route", {}, conditions, dict(task="comparison"))

    def test_sub_tick_gain_does_not_validate_predictor(self):
        data = dict(condition="a", confirm_s=10., reexit=False, p95_m=.11,
                    duration_s=10., command_to_confirm_wall_s=14.)
        refs = dict(b=dict(predicted=dict(confirm_s=10.)), bc=dict(predicted=dict(confirm_s=9.95)))
        task = dict(references=refs, search={}, planning_wall_s=1.)
        measured = dict(b=data, bc=dict(data, confirm_s=9.981))
        design = dict(task="comparison", gate=GATE, quality=QUALITY)
        row = comparison(1, "r", task, measured, design)
        self.assertFalse(row["direction_match"])
        self.assertTrue(row["same_quality"])
        measured["bc"].update(confirm_s=9.98, p95_m=.12)
        row = comparison(1, "r", task, measured, design)
        self.assertTrue(row["direction_match"])
        self.assertFalse(row["same_quality"])

    def test_counterbalancing_and_failed_precheck(self):
        design = dict(rounds=3, routes={"r": {"order": ["b", "bc"]}, "rejected": {"order": []}})
        self.assertEqual([arm for *_, arm in schedule(design)], ["b", "bc", "bc", "b", "b", "bc"])


class RuntimeTests(unittest.TestCase):
    def test_original_completion_starts_full_observation(self):
        runtime = object.__new__(SettlingRuntime)
        runtime.config = {"settling_observation": {"extra_ns": 3_000_000_000}}
        runtime.live_states = [{"sim_timestamp_ns": 1_000_000_000}]
        runtime.end_stamp = None
        with patch.object(SmallFieldRuntime, "_finish_tracking") as gate:
            runtime._finish_tracking(1., 1., None, None)
            gate.assert_called_once()
            runtime._complete_tracking()
            self.assertEqual(runtime.end_stamp, 1_000_000_000)
            runtime.live_states.append({"sim_timestamp_ns": 3_999_999_999})
            runtime._finish_tracking(4., 1., None, None)
            self.assertEqual(gate.call_count, 1)
            runtime.live_states.append({"sim_timestamp_ns": 4_000_000_000})
            runtime._finish_tracking(4., 1., None, None)
            self.assertEqual(gate.call_count, 2)
        with patch.object(SmallFieldRuntime, "_complete_tracking") as finish:
            runtime._complete_tracking()
            finish.assert_called_once()
