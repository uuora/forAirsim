import unittest

import numpy as np

from dual_target_control.route_curve import decode_route
from trajectory_research.closed_loop_model import ClosedLoop, metrics, _integrator
from trajectory_research.model_identification import acceleration_series, fit_response
from trajectory_research.time_sensitivity import Clock, export_clock, window_profiles


class ResponseTests(unittest.TestCase):
    def test_prediction_needs_only_reference_and_agrees_with_controller(self):
        params = dict(tau_s=.15, delay_s=.033, gain=.94, bias_mps2=0.)
        cfg = dict(kp=[2., 2., 3.], kv=[2.2, 2.2, 2.5], gravity=9.80665,
                   max_tilt_rad=.35, max_throttle=.8, hover_throttle=.4, max_acceleration=5.)
        model = ClosedLoop(dict(horizontal=params, vertical=params), cfg,
                           dict(control_hz=50, max_yaw_rate_deg_s=120))
        t = model.grid(2.013)
        q = np.zeros((len(t), 3))
        q[:, 0] = .5 * t**2
        v = np.zeros_like(q)
        v[:, 0] = t
        a = np.zeros_like(q)
        a[:, 0] = 1.
        fast = model.rollout(t, q, v, a, heading=0.)
        checked = model.rollout(t, q, v, a, heading=0., verify=True)
        self.assertAlmostEqual(t[-1], 2.013)
        self.assertAlmostEqual(fast["rmse_m"], checked["rmse_m"], places=10)
        self.assertGreater(checked["terminal_error_m"], 0.)

    def test_alignment_and_ned(self):
        states = [dict(sim_timestamp_ns=10**18 + i * 20_000_000, reference_elapsed_s=i * .02,
                       paused=False, acceleration_zup_mps2=[0., 0., .3]) for i in range(3)]
        commands = [dict(reference_elapsed_s=i * .02, geometric=dict(a_command=[0., 0., -.3]))
                    for i in range(3)]
        trace = dict(states=states, commands=commands)
        t, command, measured = acceleration_series(trace, .1)
        np.testing.assert_allclose(t, [0., .02, .04])
        np.testing.assert_allclose(command, measured)
        commands[1]["reference_elapsed_s"] = .04
        with self.assertRaises(ValueError):
            acceleration_series(trace, .1)

    def test_known_response(self):
        rng = np.random.default_rng(102)
        t = np.arange(0., 15., .02)
        command = rng.normal(size=(len(t), 3))
        a = np.zeros_like(command)
        decay = np.exp(-.02 / .13)
        for i in range(3, len(t)):
            a[i] = decay * a[i-1] + (1. - decay) * (command[i-3] * .95 + .04)
        for channel in fit_response([(t, command, a)]).values():
            self.assertAlmostEqual(channel["tau_s"], .13, delta=.003)
            self.assertAlmostEqual(channel["delay_s"], .04, delta=.003)
            self.assertAlmostEqual(channel["gain"], .95, delta=.005)
            self.assertAlmostEqual(channel["bias_mps2"], .04, delta=.001)

    def test_exact_first_order_integration(self):
        tau, dt = .1, .05
        state = np.zeros(3)
        for _ in range(20):
            p, v, a = state
            state = np.array([p + dt*v + .5*dt**2, v + dt, a])
            state += np.array(_integrator(tau, dt)) * [a-1., a-1., 1.-a]
        decay = np.exp(-1. / tau)
        np.testing.assert_allclose(state, [.5 - tau + tau**2*(1.-decay), 1.-tau*(1.-decay), 1.-decay])

    def test_projection_excludes_low_speed_but_keeps_terminal(self):
        v = np.array([[1., 0., 0.], [.2, 0., 0.], [0., 0., 0.]])
        report = metrics(np.array([[3., .1, 0.], [0., 8., 0.], [0., 0., .4]]), v, v)
        self.assertEqual(report["active_samples"], 1)
        self.assertAlmostEqual(report["p95_m"], .1)
        self.assertAlmostEqual(report["terminal_error_m"], .4)


class ClockTests(unittest.TestCase):
    def test_compensation(self):
        dt = np.linspace(.02, .18, 99)
        profiles = window_profiles(dt)
        for profile, window in zip(profiles, np.array_split(np.arange(99), 6)):
            self.assertAlmostEqual(profile.sum(), 0.)
            self.assertAlmostEqual(profile[window].sum(), 1.)

    def test_high_order_export_preserves_path(self):
        axes = np.zeros((8, 3))
        axes[1, 0], axes[7, 1] = 1., .3
        plan = dict(group_id="test", timed_segments=[dict(duration_s=1., coefficients=axes.tolist())],
                    route={}, waypoint_times=[dict(arrival_time_s=1.)])
        path = decode_route(plan)
        clock = Clock(np.array([0., .4, 1.]), np.array([.45, .55]))
        out = decode_route(export_clock(plan, path, clock, "trial"))
        self.assertEqual(out.segments[0].coefficients.shape, (22, 3))
        t = np.linspace(0., 1., 500)
        np.testing.assert_allclose(out.sample(t), path.sample(clock.spline()(t)), atol=1e-11)
        self.assertAlmostEqual(out.duration_s, 1.)
        for order in (0, 1, 2):
            np.testing.assert_allclose(out.segments[0].sample(.45, order),
                                       out.segments[1].sample(0., order), atol=1e-9)

    def test_backward_clock_rejected(self):
        with self.assertRaises(ValueError):
            Clock(np.array([0., .001, 1.]), np.array([.5, .5])).spline()
