"""AirSim-free checks of the new timing variables, adjoints and reporting boundaries."""
import threading
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from dual_target_control.g4_polling import BatchStatus, wait_for_status
from dual_target_control.route_curve import decode_route
from run_g4_joint import BATCH, B_FOLDER, PILOT_METHOD, read_json
from run_g4_refined import ARMS, HOLDOUT_SEED, completed_trial, fresh_catalog, order_for
from trajectory_research.g4_dynamics import check_dynamics
from g4_test_fixtures import archived_response
from trajectory_research.g4_refined import fourth_derivative, launch_grid, subdivide
from trajectory_research.g4_solver import JointClock
from trajectory_research.refined_adjoint import clock_vjp, time_prices, timing_gradient, trajectory_vjp
from trajectory_research.refined_checks import (check_refined_dynamics, edge_metrics,
                                                norm_peak, roots01, smooth_rotors)
from trajectory_research.refined_plan import choose_rapid
from verify_g4_refined import summarize_pairs, weighted_percentile


class ClockTests(unittest.TestCase):
    def test_grid_is_exact(self):
        anchors = np.linspace(0., 11.421, 100)
        for a, b in ((1, 1), (8, 5), (3, 7)):
            grid = launch_grid(anchors, a, b)
            self.assertEqual(len(grid), 100+3*(a+b-2))
            np.testing.assert_array_equal(grid[np.searchsorted(grid, anchors)], anchors)
            self.assertTrue(np.all(np.diff(grid)>0.))

    def test_bad_grid(self):
        for anchors, count in ((np.arange(6), 1), (np.zeros(10), 2), (np.arange(10), 2.5),
                               (np.arange(10), 0), (np.arange(8)[::-1], 2)):
            with self.assertRaises(ValueError):
                launch_grid(anchors, count)

    def test_subdivision_preserves_clamped_cubic(self):
        t = np.linspace(0., 8., 100)
        clock = JointClock(t, np.diff(t)*(1.+.1*np.sin(t[1:])), (.98, .91))
        refined = subdivide(clock, launch_grid(t, 8, 5))
        grid = np.linspace(0., clock.intervals.sum()-1e-9, 1234)
        for order in (0, 1, 2):
            np.testing.assert_allclose(refined.spline()(grid, order), clock.spline()(grid, order), atol=1e-7)
        with self.assertRaises(ValueError):
            subdivide(clock, np.delete(t, 1))

    def test_adjoint_cubic_and_moving_knots(self):
        rng = np.random.default_rng(2012)
        phase = np.linspace(0., 3., 14)
        dt = np.diff(phase)*rng.uniform(.9, 1.1, len(phase)-1)
        rates = np.array([.97, 1.02])
        times = np.sort(rng.uniform(.04, dt.sum()-.04, 213))
        signals = rng.normal(size=(3, len(times)))
        clock = JointClock(phase, dt, tuple(rates))
        gradient, end = clock_vjp(clock, times, *signals)
        for _ in range(4):
            change, boundary = rng.normal(size=len(dt)), rng.normal(size=2)
            def loss(h):
                trial = JointClock(phase, dt+h*change, tuple(rates+h*boundary)).spline()
                return sum(trial(times, d)@vector for d, vector in enumerate(signals))
            numeric = (loss(1e-7)-loss(-1e-7))/2e-7
            np.testing.assert_allclose(gradient@change + end@boundary, numeric, rtol=1e-7, atol=3e-5)

    def test_polynomial_peaks_include_interior(self):
        # v(u) = 1-u+u², minimum .75. The integral of speed lost is .25.
        v = np.array([[1., 0., 0.], [-1., 0., 0.], [1., 0., 0.]])
        a = np.array([[-1., 0., 0.], [2., 0., 0.]])
        j, snap = np.array([[2., 0., 0.]]), np.zeros((1, 3))
        for direction in (1., -1.):
            stats = edge_metrics(v, a, j, snap, direction)
            self.assertAlmostEqual(stats["speed_variation_against_motion_mps"], .25)
            self.assertAlmostEqual(stats["max_opposing_accel_mps2"], 1.)
        self.assertAlmostEqual(norm_peak(np.array([[0., 0.], [4., 0.], [-4., 0.]])), 1.)

    def test_polynomial_roots_extreme_scale_and_tiny_leading_coefficient(self):
        for scale in (1e-260, 1., 1e260):
            np.testing.assert_allclose(roots01(np.array([-.25, 0., 1.])*scale), [.5])
        # Degree 75 as in the exported MinSnap launch. The two roots lie
        # inside a single interval of the historical 257-point grid.
        c = np.zeros(76)
        c[:3] = np.polynomial.polynomial.polyfromroots([.5001, .5002])
        c[-1] = 3.17803e-319
        with np.errstate(all="raise"):
            np.testing.assert_allclose(roots01(c), [.5001, .5002], atol=1e-10, rtol=0.)

    def test_extrema_include_tangency_and_reject_nonfinite_coefficients(self):
        with patch("numpy.polynomial.polynomial.polyroots", side_effect=np.linalg.LinAlgError):
            np.testing.assert_allclose(roots01([.25, -1., 1.]), [.5])
        for invalid in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                roots01([invalid, 1., -1.])
        for c in ([], [0., 0.], [2.], [0., 1., -1.]):
            self.assertEqual(len(roots01(c)), 0)


class FixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original = read_json(BATCH/"random-3via-10"/"plans.json")[PILOT_METHOD]
        cls.model = original["toppquad"]["plan"]["toppquad"]["dynamics_model"]
        cls.path = decode_route(original["baseline"]["plan"])
        cls.response = archived_response(B_FOLDER, cls.path)
        phase = np.linspace(0., cls.path.duration_s, 100)
        cls.clock = JointClock(phase, np.diff(phase), (1., 1.))

    def test_unchanged_pinned_witness(self):
        original = check_dynamics(self.path, self.clock, self.model, self.path)
        refined = subdivide(self.clock, launch_grid(self.clock.phase, 8, 5))
        recomputed = check_refined_dynamics(self.path, refined, self.model, self.path)
        self.assertEqual(original["passed"], recomputed["passed"])
        for key in ("g2", "cubic"):
            np.testing.assert_allclose(original[key]["rotor_n"], recomputed[key]["rotor_n"], atol=1e-7)
        self.assertEqual(recomputed["nodes"], 100)
        self.assertEqual(recomputed["clock_nodes"], 133)
        self.assertIsNone(recomputed["rotor_thrust_step_limit_n"])
        self.assertAlmostEqual(recomputed["signed_excess"]["continuous_dh"], -50., places=6)

    def test_missing_anchor_or_altered_export(self):
        bad = self.clock.phase.copy()
        bad[5] += .001
        with self.assertRaises(ValueError):
            check_refined_dynamics(self.path, JointClock(bad, self.clock.intervals, (1.,1.)),
                                   self.model, self.path)
        fake = SimpleNamespace(duration_s=self.path.duration_s, sample=lambda t, d: self.path.sample(t, d)+.001)
        with self.assertRaises(ValueError):
            check_refined_dynamics(self.path, self.clock, self.model, fake)

    def test_fourth_derivative_scaling(self):
        t = np.array([.5*self.path.ends[0], self.path.duration_s-.04])
        numeric = (self.path.sample(t+1e-5, 3)-self.path.sample(t-1e-5, 3))/2e-5
        np.testing.assert_allclose(fourth_derivative(self.path, t), numeric, atol=1e-7)

    def test_rotors_against_pitch_motion(self):
        g = self.model["nominal_gravity_mps2"]
        theta, rate, alpha = .123, .07, .21
        sn, cs = np.sin(theta), np.cos(theta)
        a = np.array([[0., g*sn, g*(cs-1.)]])
        j = g*rate*np.array([[0., cs, -sn]])
        snap = g*np.array([[0., alpha*cs-rate**2*sn, -alpha*sn-rate**2*cs]])
        rotor = smooth_rotors(a, j, snap, self.model)
        applied = np.asarray(self.model["thrust_allocation_flu"])@rotor[0]
        np.testing.assert_allclose(applied, [self.model["mass_kg"]*g, 0.,
                                             self.model["inertia_diag_kgm2"][1]*alpha, 0.], atol=1e-10)

    def test_delayed_dynamics_vjp(self):
        model = deepcopy(self.response)
        model.delay = np.array([.043, .02, .005])
        rng = np.random.default_rng(119)
        t = np.arange(31)*model.dt
        signals = rng.normal(size=(3, len(t), 3))*.01
        changes = rng.normal(size=signals.shape)
        changes[0, 0] = 0.
        cost = rng.normal(size=(len(t), 3))
        gradients = trajectory_vjp(model, cost)
        def value(h):
            p, _, clipped = model.trajectory(t, *(signals+h*changes), .1)
            self.assertEqual(clipped, 0)
            return (cost*p).sum()
        self.assertAlmostEqual((value(1e-6)-value(-1e-6))/2e-6,
                               np.sum(np.asarray(gradients)*changes), places=7)

    def test_total_timing_derivative(self):
        dt = self.clock.intervals*1.02
        rates = np.array([.98, .98])
        base = JointClock(self.clock.phase, dt, tuple(rates))
        gradient = timing_gradient(self.path, base, self.response)
        weights = time_prices(base, gradient)
        self.assertAlmostEqual(weights@dt, 0.)
        self.assertLessEqual(np.max(abs(weights)), 1.)
        rng = np.random.default_rng(335)
        for _ in range(3):
            delta = dt*rng.normal(size=len(dt))
            delta -= delta.mean()
            boundary = rng.normal(size=2)
            def loss(h):
                trial = JointClock(self.clock.phase, dt+h*delta, tuple(rates+h*boundary))
                result = timing_gradient(self.path, trial, self.response)
                self.assertEqual(result["samples"], gradient["samples"])
                return result["loss_m"]
            analytic = delta@gradient["interval_gradient"] + boundary@gradient["boundary_gradient"]
            self.assertAlmostEqual(analytic, (loss(1e-6)-loss(-1e-6))/2e-6, places=6)


class ProtocolTests(unittest.TestCase):
    def test_fresh_cases_and_balanced_order(self):
        with self.assertRaises(ValueError):
            fresh_catalog(HOLDOUT_SEED)
        catalog = fresh_catalog(1001)
        self.assertEqual(catalog, fresh_catalog(1001))
        self.assertEqual(len(catalog), 9)
        for spec in catalog.values():
            lengths = np.linalg.norm(np.diff([spec["start"], *spec["waypoints"]], axis=0), axis=1)
            self.assertTrue(np.all((1.5 <= lengths) & (lengths <= 4.25)))
        for i in range(9):
            self.assertCountEqual(order_for(i), ARMS)

    def test_no_false_completion(self):
        for row in (dict(status="running"), dict(status="passed", runtime_closed=False)):
            with self.assertRaises(RuntimeError):
                completed_trial(row)

    def test_snapshot_keeps_plan_outside_poll_lock(self):
        class Forbidden:
            def __deepcopy__(self, memo):
                raise AssertionError("Large or mutable flight payload copied")
        runtime = BatchStatus.__new__(BatchStatus)
        runtime._lock = threading.Lock()
        runtime._snap = dict(status="READY", connected=True, config=Forbidden(), trail=Forbidden(),
                             message="idle", dynamics=dict(test=[2.]), running=False, run_dir="")
        state = wait_for_status(runtime, lambda item: item["connected"], 1.)
        state["dynamics"]["test"][0] = 8.
        self.assertEqual(runtime._snap["dynamics"]["test"][0], 2.)
        runtime._snap.update(status="ERROR", message="failed")
        with self.assertRaisesRegex(RuntimeError, "failed"):
            wait_for_status(runtime, lambda item: False, 1.)
        self.assertEqual(runtime.poll_metrics["reads"], 2)

    def test_rapid_needs_quality_and_time(self):
        g2 = dict(duration_s=10., predicted=dict(p95_m=.15, confirm_s=10., end_passed=True,
                  limited_ticks=0, reexit=False, observed=True))
        good = dict(g2, predicted=dict(g2["predicted"], confirm_s=9.6))
        for item in (dict(good, duration_s=10.001), dict(good, predicted=dict(good["predicted"], reexit=True)),
                     dict(good, predicted=dict(good["predicted"], p95_m=.158)), g2, None):
            self.assertEqual(choose_rapid(g2, [("bad", item)])["fallback"], "g2")
        self.assertEqual(choose_rapid(g2, [("minimum", good)])["fallback"], "minimum")
        self.assertIsNone(choose_rapid(g2, [("brake", good)])["fallback"])

    def test_time_weighted_tail(self):
        self.assertEqual(weighted_percentile([5., 1.], [.01, .99]), 1.)
        with self.assertRaises(ValueError):
            weighted_percentile([1., 2.], [0., 0.])

    def test_no_partial_strict_routes(self):
        def row(route, n, quality=True):
            return dict(route=route, round=n, same_quality=quality, earlier_ms=10., earlier_pct=1.,
                        p95_reduction_pct=11., duration_delta_s=0., command_delta_s=-.01, fallback=None,
                        time_p95_reduction_pct=10., arc_p95_reduction_pct=12., earlier_10cm_ms=12.,
                        rmse_delta_m=0., peak_delta_m=0., max_waypoint_delta_m=0., tilt_delta_deg=0.,
                        predicted_earlier_ms=10., predicted_p95_reduction_pct=10., extra_planning_budget_s=0.)
        rows = [row("a", 1), row("a", 2), row("b", 1), row("b", 2, False), row("c", 1)]
        stats = summarize_pairs(rows, 2)
        self.assertEqual([stats[k]["pairs"] for k in ("all", "complete", "same_quality")], [5, 4, 2])
        with self.assertRaises(ValueError):
            summarize_pairs(rows+[rows[0]], 2)


if __name__ == "__main__":
    unittest.main()
