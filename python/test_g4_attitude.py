"""Offline tests of attitude forecast, timing gradients and flight-level validation."""
import unittest

import numpy as np

from dual_target_control.geometric_control import track_zup
from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import start_tangent_yaw
from g4_test_fixtures import archived_response
from run_g4_joint import BATCH, B_FOLDER, PILOT_METHOD, read_json
from trajectory_research.g4_attitude import AttitudeForecast, AttitudeSettings
from trajectory_research.g4_attitude_plan import choose_guarded, guard_ok
from trajectory_research.g4_terminal_gradient import crossing_seed, terminal_gradient
from trajectory_research.g4_solver import JointClock
from trajectory_research.toppquad import author_solver
from validate_g4_attitude import summary


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            author_solver()
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc))
        bundle = read_json(BATCH/"random-3via-10"/"plans.json")[PILOT_METHOD]
        cls.path = decode_route(bundle["baseline"]["plan"])
        cls.g2 = decode_route(bundle["toppquad"]["plan"])
        cls.model = bundle["toppquad"]["plan"]["toppquad"]["dynamics_model"]
        cls.response = archived_response(B_FOLDER, cls.path)
        cls.forecast = AttitudeForecast(cls.response, cls.model)

    def test_bad_integration(self):
        for changes in ({"substeps":0}, {"dt":.11}, {"motor_tau":0.}):
            with self.assertRaises(ValueError):
                AttitudeForecast(self.response, self.model, AttitudeSettings(**changes))

    def test_first_command_matches_controller(self):
        f = self.forecast
        theta = .92
        q = np.array([1., .2, 1.5])
        v, a = np.array([.05, .03, .04]), np.array([.2, -.7, .3])
        p = q+[.01, -.02, .03]
        measured = f.initial(p, theta)
        measured[2] = -p[2]
        quaternion = [0., 0., np.sin(theta*.5), np.cos(theta*.5)]
        actual = track_zup(p, measured[3:6]*[1., 1., -1.], quaternion,
                           dict(p=q, v=v, a=a), theta, self.response.gains)
        request = np.r_[q, v, a, q, .001, 0.]
        _, action, margin = f.tick(measured, request)
        self.assertGreater(float(margin), 0.)
        expected = [actual[k] for k in ("roll", "pitch", "yaw", "throttle")]
        np.testing.assert_allclose(np.asarray(action).ravel(), expected, atol=1e-10)

    def test_held_heading_and_long_clock(self):
        report, states, actions = self.forecast.predict(self.g2, True)
        end = report["end_index"]
        self.assertTrue(report["observed"])
        self.assertEqual(end, int(np.ceil(self.g2.duration_s/self.forecast.dt)))
        self.assertEqual(len(states), len(actions)+1)
        self.assertGreaterEqual((len(states)-1-end)*self.forecast.dt_ns, 3000000000)
        self.assertLess(np.ptp(states[end+1:, 26]), 1e-10)
        self.assertAlmostEqual(states[0, 26], start_tangent_yaw(self.g2))
        self.assertFalse(np.isnan(states).any())
        self.assertLess(np.max(np.abs(np.diff(np.unwrap(states[:, 26])))),
                        self.response.yaw_rate*self.forecast.dt+1e-8)

    def test_mechanical_rollout_is_independent_of_past_runs(self):
        a = self.forecast.predict(self.g2)
        self.forecast.predict(self.path)
        b = self.forecast.predict(self.g2)
        self.assertEqual(a, b)

    def test_timing_reverse_against_central_difference(self):
        s = np.linspace(0., self.path.duration_s, 100)
        dt = np.diff(s)
        rates = np.array([1., 1.])
        rng = np.random.default_rng(908)
        for tail in (None, .015):
            gradient = self.forecast.gradient(self.path, JointClock(s, dt, tuple(rates)), tail_width=tail)
            direction = rng.normal(size=len(dt))*dt
            direction -= direction.mean()
            endpoints = rng.normal(size=2)
            def loss(h):
                trial = JointClock(s, dt+h*direction, tuple(rates+h*endpoints))
                return self.forecast.gradient(self.path, trial, tail_width=tail)["loss_m"]
            estimate = (loss(1e-6)-loss(-1e-6))/2e-6
            analytic = direction@gradient["interval_gradient"] + endpoints@gradient["boundary_gradient"]
            self.assertAlmostEqual(analytic, estimate, places=6)

    def test_terminal_reverse_against_central_difference(self):
        s = np.linspace(0., self.path.duration_s, 100)
        dt = np.diff(s)
        rates = np.array([1., 1.])
        rng = np.random.default_rng(728)
        seed = JointClock(s, dt, tuple(rates))
        g = terminal_gradient(self.forecast, self.path, seed)
        delta = dt*rng.normal(size=len(dt))
        boundary = rng.normal(size=2)
        def crossing(h):
            clock = JointClock(s, dt+h*delta, tuple(rates+h*boundary))
            return terminal_gradient(self.forecast, self.path, clock)["crossing_s"]
        exact = delta@g["interval_gradient"] + boundary@g["boundary_gradient"]
        numeric = (crossing(1e-6)-crossing(-1e-6))/2e-6
        self.assertAlmostEqual(exact, numeric, places=6)


class EvaluationTests(unittest.TestCase):
    def test_last_terminal_threshold(self):
        t = np.asarray([1000000000, 1100000000])
        rules = dict(terminal_position_m=.25, terminal_speed_mps=.50)
        p = np.array([[.31, 0., 0.], [.21, 0., 0.]])
        v = np.array([[.55, 0., 0.], [.45, 0., 0.]])
        crossing, active, seed = crossing_seed(t, p, v, np.zeros(3), rules, 1)
        self.assertEqual(active, "position")
        self.assertAlmostEqual(crossing, 1.06)
        np.testing.assert_allclose(seed[:, 0], [.4, .6])
        with self.assertRaises(ValueError):
            crossing_seed(t, p*.5, v*.5, np.zeros(3), rules, 1)

    def test_guarded_behavior_with_absolute_and_relative_cutoffs(self):
        base = dict(duration_s=11., predicted=dict(p95_m=.22, confirm_s=11., ordered=True,
                    end_passed=True, limited_ticks=0, reexit=False, observed=True))
        def candidate(error, t):
            return dict(base, predicted=dict(base["predicted"], p95_m=error, confirm_s=t))
        fast = candidate(.198, 10.7)
        safe = candidate(.189, 10.8)
        self.assertFalse(guard_ok(fast, base))
        self.assertTrue(guard_ok(safe, base))
        self.assertFalse(guard_ok(safe, candidate(.175, 11.)))
        refs = dict(g2=base, rapid=fast, balanced=safe)
        self.assertEqual(choose_guarded(refs, [])["fallback"], "balanced")
        self.assertEqual(choose_guarded(refs, [("extra", candidate(.187, 10.76))])["selected"], "extra")
        self.assertEqual(choose_guarded(dict(refs, balanced=fast), [])["fallback"], "g2")

    def test_route_weighting(self):
        def sample(route, error):
            row = dict(route=route)
            for label in ("translation", "attitude"):
                for k in ("confirm_error_ms", "confirm_abs_error_ms", "p95_error_mm", "p95_abs_error_mm"):
                    row[label+"_"+k] = error
                row[label+"_decision"] = "false_pass"
            return row
        data = summary([sample("first", 1.), sample("first", 3.), sample("second", 20.)])
        self.assertEqual(data["translation"]["p95_error_mm"], 11.)
        self.assertEqual(data["attitude"]["threshold_counts"], {"false_pass":3})
        self.assertEqual(summary([]), {"runs":0, "routes":0})


if __name__ == "__main__":
    unittest.main()
