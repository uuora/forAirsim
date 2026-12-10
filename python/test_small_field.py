import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from dual_target_control.small_field import (inside_field, ordered_waypoints, reference_checks,
                                            target_distance, terminal_hold, total_tilt_deg)
from dual_target_control.native_scene import NativeScene
from fast_panel import ROOT, configuration, read
from fast_reference import allowed_arms, decode, ordinary_plan


class SmallFieldChecks(unittest.TestCase):
    def setUp(self):
        config = configuration("pass", "hermite", "ordinary", small_field=True)
        self.spec = config["curve_experiment"]["plan"]["route"]
        self.rules = self.spec["small_field"]
        self.point_rules = dict(self.rules, terminal_hold_s=1., minimum_pass_speed_mps=.5)
        self.box_rules = {key: value for key, value in self.point_rules.items() if key != "target_distance_mode"}

    def test_order_and_speed_must_hold_on_same_sample(self):
        w1, w2, _ = self.spec["waypoints"]
        samples = np.array([w2, w1, w1, w2])
        times = np.arange(4)
        speeds = np.array([.6, .49, .5, .6])
        attitudes = np.tile([0., 0., 0., 1.], (len(times), 1))
        legacy_spec = dict(self.spec, small_field=self.point_rules)
        results = ordered_waypoints(times, samples, speeds, legacy_spec, attitudes)
        self.assertEqual([row["hit_time_s"] for row in results], [2., 3.])
        self.assertEqual(results[0]["hit_speed_mps"], .5)
        out_of_order = ordered_waypoints(times[:3], samples[:3], speeds[:3], legacy_spec, attitudes[:3])
        self.assertFalse(out_of_order[1]["passed"])
        self.assertEqual(out_of_order[1]["minimum_distance_m"], 0.)
        results = ordered_waypoints(times, samples, np.zeros(len(times)), self.spec, attitudes)
        self.assertEqual([row["hit_time_s"] for row in results], [1., 3.])

    def test_terminal_uses_one_measured_sample_at_or_after_reference_end(self):
        times = np.array([0., .20, .21, .22])
        positions = np.array([[.8, 0., 0.], [.1, 0., 0.], [.25, 0., 0.], [0., 0., 0.]])
        velocities = np.array([[.8, 0., 0.], [.8, 0., 0.], [.5, 0., 0.], [0., 0., 0.]])
        goal = np.zeros(3)
        result = terminal_hold(times[:3], positions[:3], velocities[:3], goal, .205, self.rules)
        self.assertTrue(result["passed"])
        self.assertEqual(result["sample_time_s"], .21)
        velocities[2, 0] = .51
        self.assertFalse(terminal_hold(times, positions, velocities, goal, .205, self.rules)["passed"])
        self.assertFalse(terminal_hold(times, positions, velocities, goal, .23, self.rules)["passed"])

    def test_terminal_hold_starts_at_reference_end_and_cannot_restart(self):
        times = np.linspace(0., 1.5, 31)
        p = np.zeros((len(times), 3))
        goal = np.zeros(3)
        reference_end = .21
        v = np.zeros_like(p)
        good = terminal_hold(times, p, v, goal, reference_end, self.point_rules)
        self.assertTrue(good["passed"])
        p[4, 0] = .5
        self.assertFalse(terminal_hold(times, p, v, goal, reference_end, self.point_rules)["reference_end_passed"])
        p[4, 0] = 0.
        v[8, 2] = .51
        broken = terminal_hold(times, p, v, goal, reference_end, self.point_rules)
        self.assertTrue(broken["reference_end_passed"])
        self.assertTrue(broken["end_passed"])
        self.assertFalse(broken["passed"])
        self.assertAlmostEqual(broken["continuous_s"], .14)

    def test_terminal_hold_restarts_after_speed_or_position_excursions(self):
        times = np.arange(0., 2.01, .05)
        positions = np.zeros((len(times), 3))
        velocities = np.zeros_like(positions)
        velocities[4:7, 2] = .55
        positions[13, 0] = .30
        rules = dict(self.point_rules, terminal_timeout_s=3.)
        result = terminal_hold(times, positions, velocities, np.zeros(3), .20, rules)
        self.assertFalse(result["reference_end_passed"])
        self.assertIs(result["passed"], True)
        self.assertAlmostEqual(result["first_failed_time_s"], .20)
        self.assertAlmostEqual(result["hold_start_time_s"], .70)
        self.assertAlmostEqual(result["settling_delay_s"], .50)

    def test_terminal_hold_must_complete_by_the_deadline(self):
        times = np.arange(0., 3.26, .05)
        positions = np.zeros((len(times), 3))
        velocities = np.zeros_like(positions)
        velocities[4:45, 2] = .55
        rules = dict(self.point_rules, terminal_timeout_s=3.)
        result = terminal_hold(times, positions, velocities, np.zeros(3), .20, rules)
        self.assertTrue(result["end_passed"])
        self.assertAlmostEqual(result["continuous_s"], 1.)
        self.assertFalse(result["passed"])
        velocities[44] = 0.
        self.assertTrue(terminal_hold(times, positions, velocities, np.zeros(3), .20, rules)["passed"])

    def test_terminal_gap_breaks_the_hold(self):
        times = np.r_[np.arange(0., .41, .05), np.arange(.55, 1.51, .05)]
        p = np.zeros((len(times), 3))
        attitudes = np.tile([0., 0., 0., 1.], (len(times), 1))
        result = terminal_hold(times, p, p, np.zeros(3), .21, self.point_rules, attitudes)
        self.assertFalse(result["passed"])
        self.assertAlmostEqual(result["first_failed_time_s"], .55)

    def test_vehicle_box_uses_configured_dimensions_and_attitude(self):
        bounds = np.asarray(self.rules["vehicle_bounds_frd_m"])
        np.testing.assert_allclose(bounds[1] - bounds[0], [.30, .30, .164])
        np.testing.assert_allclose(bounds.mean(axis=0), [0., 0., 0.])
        position = np.zeros(3)
        identity = [0., 0., 0., 1.]
        diagonal = Rotation.from_euler("z", 45, degrees=True).as_quat()
        self.assertGreater(target_distance(position, [.48, 0., 0.], self.box_rules, identity), .30)
        self.assertLess(target_distance(position, [.48, 0., 0.], self.box_rules, diagonal), .30)
        self.assertEqual(target_distance(position, [.48, 0., 0.], self.point_rules), .48)
        self.assertAlmostEqual(target_distance(position, [0., 0., .20], self.box_rules, identity), .20 + bounds[0, 2])
        waypoint = np.array(self.spec["waypoints"][0])
        samples = np.array([waypoint - [.40, 0., 0.]])
        box_spec = dict(self.spec, small_field=self.box_rules)
        result = ordered_waypoints([0.], samples, np.array([.50]), box_spec, [identity])
        self.assertTrue(result[0]["passed"])
        self.assertFalse(ordered_waypoints([0.], samples, np.array([.50]), self.spec)[0]["passed"])

    def test_vehicle_terminal_uses_interpolated_attitude_and_hold(self):
        legacy = self.box_rules
        times = np.linspace(0., 1.5, 31)
        goal = np.zeros(3)
        positions = np.tile([.36, 0., 0.], (len(times), 1))
        velocities = np.zeros_like(positions)
        attitudes = Rotation.from_euler("z", np.zeros(len(times))).as_quat()
        result = terminal_hold(times, positions, velocities, goal, .225, legacy, attitudes)
        self.assertTrue(result["passed"])
        self.assertFalse(terminal_hold(times, positions, velocities, goal, .225, self.point_rules)["passed"])
        positions[4:6, 0] = .43
        attitudes[5] = Rotation.from_euler("z", 90, degrees=True).as_quat()
        result = terminal_hold(times, positions, velocities, goal, .225, legacy, attitudes)
        self.assertTrue(result["reference_end_passed"])
        self.assertFalse(result["passed"])
        self.assertAlmostEqual(result["first_failed_time_s"], .25)

    def test_body_down_tilt_combines_roll_and_pitch_and_ignores_yaw(self):
        half = np.deg2rad(8)
        s, c = np.sin(half), np.cos(half)
        quaternion = [s*c, s*c, -s*s, c*c]
        self.assertGreater(total_tilt_deg(quaternion), 20.)
        self.assertAlmostEqual(total_tilt_deg([0., 0., s, c]), 0.)
        self.assertAlmostEqual(total_tilt_deg([s, 0., 0., c]), 16.)

    def test_ordinary_reference_covers_all_continuous_polynomial_segments(self):
        config = configuration("pass", "bezier", "ordinary", small_field=True)
        spec = config["curve_experiment"]["plan"]["route"]
        curve = decode(ordinary_plan(spec, "bezier"))
        self.assertTrue(reference_checks(curve)["passed"])
        self.assertEqual(self.rules["reference_speed_mps"], 1.6)
        self.assertEqual(self.rules["reference_acceleration_mps2"], 1.5)
        self.assertEqual(self.rules["max_tilt_deg"], 20.)
        self.assertNotIn("terminal_timeout_s", self.rules)
        self.assertNotIn("terminal_hold_s", self.rules)
        self.assertNotIn("pass_speed_mps", spec)
        self.assertNotIn("planning_pass_speed_mps", self.rules)
        lower, upper = np.asarray(self.rules['bounds_zup_m'])
        x, y = ((lower + upper) / 2.)[:2]
        np.testing.assert_allclose(curve.sample(0.), [x, y, .5])
        np.testing.assert_allclose(self.rules['launch'], [x, y, lower[2]])
        for event in curve.waypoint_times[:-1]:
            self.assertEqual(event["evaluation_time_s"], event["arrival_time_s"])

    def test_small_field_requires_continuous_pass(self):
        with self.assertRaisesRegex(ValueError, "仅支持连续过点"):
            configuration("stop", "hermite", "ordinary", small_field=True)

    def test_ph_spline_interpolates_frozen_routes_with_c2_joins_and_polynomial_speed(self):
        self.assertEqual(allowed_arms("ph-quintic"), ("ordinary", "toppquad", "toppquad-original"))
        self.assertEqual(allowed_arms("polynomial-min-time"), ())
        presets = read(ROOT / "configs/small_field_routes.json")
        presets["common"] = None
        for name, preset in presets.items():
            with self.subTest(route=name):
                points = [*preset["waypoints"], preset["goal"]] if preset else None
                config = configuration("pass", "ph-quintic", "ordinary", points)
                spec = config["curve_experiment"]["plan"]["route"]
                plan = ordinary_plan(spec, "ph-quintic")
                curve = decode(plan)
                receipt = plan["ph_interpolation"]
                self.assertTrue(reference_checks(curve)["passed"])
                for i, segment in enumerate(curve.segments):
                    self.assertEqual(segment.degree, 5)
                    np.testing.assert_allclose(segment.evaluate(0.), [spec["start"], *spec["waypoints"]][i], atol=1e-8)
                    np.testing.assert_allclose(segment.evaluate(1.), spec["waypoints"][i], atol=1e-8)
                    if i:
                        for order in (1, 2):
                            np.testing.assert_allclose(
                                curve.segments[i - 1].evaluate(1., order, wrt="time"),
                                segment.evaluate(0., order, wrt="time"), atol=1e-10)
                    u = np.linspace(0., 1., 41)
                    coefficient = np.asarray(receipt["quaternion_power_coefficients"][i])
                    quaternion = np.polynomial.polynomial.polyval(u, coefficient).T
                    speed = np.sum(quaternion**2, axis=1)
                    np.testing.assert_allclose(np.linalg.norm(segment.evaluate(u, 1, wrt="time"), axis=1),
                                               speed, atol=1e-10)
                    self.assertGreaterEqual(receipt["segment_arc_lengths_m"][i] + 1e-8,
                                            np.linalg.norm(segment.evaluate(1.) - segment.evaluate(0.)))
                for order in (1, 2):
                    np.testing.assert_allclose(curve.sample([0., curve.duration_s], order), 0., atol=1e-10)

    def test_origin_roundoff_is_distinct_from_out_of_bounds(self):
        self.assertTrue(inside_field([-4.7e-10, -6.3e-14, .5], self.rules))
        self.assertFalse(inside_field([-2e-9, 0., .5], self.rules))

    def test_custom_small_field_bspline_keeps_route_and_pass_rules(self):
        points = [[4.5, 3.3, .8], [5.1, 3.0, .9], [6., 3.65, 1.1], [6.4, 4.75, .95]]
        config = configuration("pass", "bspline", "ordinary", points=points, small_field=True)
        spec = config["curve_experiment"]["plan"]["route"]
        curve = decode(ordinary_plan(spec, "bspline"))
        np.testing.assert_allclose(curve.sample([event["arrival_time_s"] for event in curve.waypoint_times]), points)
        self.assertNotIn("minimum_pass_speed_mps", spec["small_field"])
        self.assertTrue(reference_checks(curve)["passed"])

    def test_positive_field_matches_native_observer(self):
        config = configuration("pass", "hermite", "ordinary", small_field=True)
        self.assertEqual(config["small_field"]["bounds_zup_m"], [[0., 0., 0.], [8., 8., 2.5]])
        command = NativeScene(config, None)._field_bounds_command()
        self.assertTrue(command.endswith("SetFieldBounds 0.0 8.0 0.0 8.0 0.0 2.5"))


if __name__ == "__main__":
    unittest.main()
