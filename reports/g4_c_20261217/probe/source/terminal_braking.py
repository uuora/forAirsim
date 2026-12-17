"""Move the final deceleration along a frozen B path and check the exported reference."""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import start_tangent_yaw
from .settling import OBSERVATION, predict_samples
from .time_sensitivity import Clock, sampled_reference, sampled_scale, verify_export


def braking_point(curve):
    """Locate the final speed maximum before continuous deceleration."""
    t = np.linspace(0., curve.duration_s, 4001)
    velocity = curve.sample(t, 1)
    power = np.einsum("ij,ij->i", velocity, curve.sample(t, 2))
    rising = np.flatnonzero(power > 1e-7)
    if not rising.size or rising[-1] >= len(t) - 2:
        raise ValueError("Missing terminal deceleration")
    i = int(rising[-1])
    j = i + 1
    while j < len(t) - 1 and power[j] > 0.:
        j += 1
    if power[j] > 0.:
        raise ValueError("No terminal speed maximum")
    start = brentq(lambda x: np.dot(curve.sample(x, 1), curve.sample(x, 2)), t[i], t[j])
    arc = cumulative_trapezoid(np.linalg.norm(velocity, axis=1), t, initial=0.)
    return dict(time_s=float(start), speed_mps=float(np.linalg.norm(curve.sample(start, 1))),
                remaining_m=float(arc[-1] - np.interp(start, t, arc)))


class BrakeWindow:
    """Geometry and timing of the final approach. Only the rear clock knots can move."""

    def __init__(self, base, plan, model):
        self.base = base
        self.path = decode_route(base)
        self.original = decode_route(plan)
        self.model = model
        timing = plan["g4_b"]
        self.clock = Clock(np.asarray(timing["phase"]), np.asarray(timing["intervals_s"]))
        spline = self.clock.spline()
        t = np.linspace(0., spline.x[-1], 4001)
        q, v, a = sampled_reference(self.path, spline, t)
        if (abs(self.original.duration_s - t[-1]) > 1e-8
                or np.max(np.linalg.norm(q - self.original.sample(t), axis=1)) > 1e-7):
            raise ValueError("B clock does not describe this path")
        speed = np.linalg.norm(v, axis=1)
        arc = cumulative_trapezoid(speed, t, initial=0.)
        mid = spline.x[:-1] + .5 * self.clock.intervals
        self.remaining = arc[-1] - np.interp(mid, t, arc)
        self.onset = braking_point(self.original)
        self.heading = start_tangent_yaw(self.original)
        self.leg_m = float(arc[-1] - np.interp(self.original.waypoint_times[-2]["arrival_time_s"], t, arc))
        peak = self.onset["speed_mps"]
        rules = self.path.spec["small_field"]
        # Reserve the normal component of the 3D acceleration for path curvature.
        normal = np.linalg.norm(np.cross(v, a), axis=1) / np.maximum(speed, 1e-8)
        tail = t >= self.onset["time_s"]
        available = np.sqrt(max(0., rules["reference_acceleration_mps2"]**2 - normal[tail].max()**2))
        self.seed_m = float(peak * model.delay.max() + peak**2 / (2 * max(.1, available)))
        self.seed_m = min(self.seed_m, self.leg_m)

    def propose(self, reach, scale, front_load=0.):
        """A smooth ramp in remaining arc length plus a local braking pulse."""
        distance = min(self.leg_m, self.seed_m * reach)
        u = np.clip(1. - self.remaining / distance, 0., 1.)
        ramp = u**2 * (3. - 2. * u)
        # Both perturbations and their slopes vanish at the entry point.
        pulse = 16. * u**2 * (1. - u)**2
        intervals = self.clock.intervals * (1. + scale * ramp + front_load * pulse)
        return Clock(self.clock.phase, intervals)

    def predict(self, spline):
        duration = float(spline.x[-1])
        dt = self.model.dt
        count = int(np.ceil(duration / dt)) + int(np.ceil(OBSERVATION["extra_ns"] * 1e-9 / dt))
        times = np.arange(count + 1) * dt
        ref = sampled_reference(self.path, spline, np.minimum(times, duration))
        return predict_samples(self.model, times, ref, self.path.spec, duration, self.heading)

    def export(self, clock, label):
        plan = verify_export(self.base, self.path, clock, label)
        curve = decode_route(plan)
        plan["g4_c"] = dict(before=self.onset, after=braking_point(curve),
                            estimated_braking_distance_m=self.seed_m, rotor_thrust_recomputed=False)
        return plan

    def probe(self, wide):
        """Two preselected profiles for direction checks only."""
        params = (dict(reach=2.6, scale=.25, front_load=.30) if wide
                  else dict(reach=1.65, scale=.40, front_load=0.))
        return self.export(self.propose(**params), "brake_probe"), params
