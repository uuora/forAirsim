"""Verify the emitted references, including the PH hodograph and shared clock."""

import unittest

import numpy as np
from numpy.polynomial import polynomial

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from fast_panel import ROUTE_PRESETS_PATH, configuration, read
from trajectory_research.baselines import METHODS, build_plans
from trajectory_research.toppquad import export_reference


class BaselineChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        catalog = read(ROUTE_PRESETS_PATH)
        field_config = read("configs/small_field.json")
        cls.routes = {name: dict(route, start=field_config["start"])
                      for name, route in catalog.items()}
        cls.plans = {
            name: build_plans(configuration([*route["waypoints"], route["goal"]], route["start"])["small_field"],
                              name, 20261225)
            for name, route in cls.routes.items()
        }

    def test_all_methods_interpolate_on_the_common_clock(self):
        self.assertEqual(len(self.routes), 30)
        for name, plans in self.plans.items():
            route = self.routes[name]
            self.assertEqual(tuple(plans), tuple(METHODS))
            common_times = None
            for (method, plan), degree in zip(plans.items(), (5, 7, 5, 5)):
                with self.subTest(route=name, method=method):
                    times = [0., *(row["arrival_time_s"] for row in plan["waypoint_times"])]
                    if common_times is None:
                        common_times = times
                    self.assertEqual(times, common_times)
                    curve = decode_route(plan)
                    self.assertTrue(reference_checks(curve)["passed"])
                    np.testing.assert_allclose(curve.sample(times),
                                               [route["start"], *route["waypoints"], route["goal"]],
                                               atol=1e-8, rtol=0.)
                    for order in (1, 2):
                        np.testing.assert_allclose(curve.sample([0., times[-1]], order), 0., atol=1e-8)
                    self.assertTrue(all(piece.degree == degree for piece in curve.segments))
                    for left, right in zip(curve.segments, curve.segments[1:]):
                        for order in range(3 if method == "spatial-quintic-ph" else 4):
                            np.testing.assert_allclose(left.sample(left.duration_s, order), right.sample(0., order),
                                                       atol=1e-8, rtol=0.)
                        if "knots_s" in plan["baseline"]:
                            left_snap = polynomial.polyder(left.coefficients, 4) / left.duration_s**4
                            right_snap = polynomial.polyder(right.coefficients, 4) / right.duration_s**4
                            np.testing.assert_allclose(left_snap.sum(axis=0), right_snap[0], atol=1e-8, rtol=0.)

    def test_ph_speed_is_polynomial(self):
        for name, plans in self.plans.items():
            with self.subTest(route=name):
                plan = plans["spatial-quintic-ph"]
                curve = decode_route(plan)
                for segment, spinor in zip(curve.segments, plan["baseline"]["quaternion_power_coefficients"]):
                    velocity = polynomial.polyder(segment.coefficients) / segment.duration_s
                    norm_squared = sum(polynomial.polymul(axis, axis) for axis in velocity.T)
                    ph_speed = sum(polynomial.polymul(axis, axis) for axis in np.asarray(spinor).T)
                    np.testing.assert_allclose(norm_squared, polynomial.polymul(ph_speed, ph_speed), atol=1e-8)

    def test_same_quintic_knots_and_lower_snap_after_optimization(self):
        for name, plans in self.plans.items():
            with self.subTest(route=name):
                plain = plans["quintic-bspline"]["baseline"]
                optimized = plans["quintic-bspline-minsnap"]["baseline"]
                self.assertEqual(plain["knots_s"], optimized["knots_s"])
                self.assertLess(optimized["snap_integral_m2_s7"], plain["snap_integral_m2_s7"])

    def test_toppquad_export_coalesces_equivalent_waypoint_boundaries(self):
        plan = self.plans[sorted(self.plans)[0]]["polynomial-minsnap"]
        curve = decode_route(plan)
        final_event = dict(curve.waypoint_times[-1], arrival_time_s=curve.duration_s + 1e-12)
        curve.waypoint_times[-1] = final_event
        anchors = np.linspace(0., curve.duration_s, 100)
        receipt = dict(anchors=anchors, h=np.ones_like(anchors), times_s=anchors)
        exported = decode_route(export_reference(plan, curve, receipt))
        self.assertAlmostEqual(exported.duration_s, curve.duration_s)
        self.assertAlmostEqual(exported.waypoint_times[-1]["arrival_time_s"], curve.duration_s)
        self.assertGreater(min(piece.duration_s for piece in exported.segments), 1e-9)
        np.testing.assert_allclose(exported.sample(anchors), curve.sample(anchors), atol=1e-9, rtol=0.)
