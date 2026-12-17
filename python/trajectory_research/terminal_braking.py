"""Move the final deceleration along a frozen B path and check the exported reference."""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq, linprog

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import start_tangent_yaw
from .settling import OBSERVATION, predict_samples, predict_settling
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

    def envelopes(self, reach):
        """Linear speed envelopes in B time z, with h=(dz/dt)^2.

        The new acceleration is h*a_B + .5*h'*v_B. Its tangent and normal
        components give linear support planes for the 3D acceleration ball.
        The resulting clocks still require continuous polynomial checks.
        """
        knots = self.clock.spline().x
        start = int(np.flatnonzero(self.remaining <= min(self.leg_m, reach * self.seed_m))[0])
        t = knots[start:]
        if len(t) < 4:
            return
        dt = np.diff(t)
        sample = (t[:-1, None] + dt[:, None] * np.array([.04, .5, .96])).ravel()
        identity = np.eye(len(t))
        weights = np.column_stack([np.interp(sample, t, row) for row in identity])
        gradient = np.repeat(np.diff(identity, axis=0) / dt[:, None], 3, axis=0)
        v = self.original.sample(sample, 1)
        a = self.original.sample(sample, 2)
        speed = np.linalg.norm(v, axis=1)
        tangent = v / np.maximum(speed[:, None], 1e-9)
        along = np.sum(a * tangent, axis=1)
        across = np.linalg.norm(np.cross(tangent, a), axis=1)
        tangential = weights * along[:, None] + .5 * speed[:, None] * gradient
        normal = weights * across[:, None]
        arc = cumulative_trapezoid(speed, sample, initial=0.)
        remaining = arc[-1] - arc
        limits = self.path.spec["small_field"]
        speed_squared = weights * speed[:, None]**2
        rows = [speed_squared]
        bounds = [np.maximum((limits["reference_speed_mps"] - .005)**2, speed**2)]
        for angle in np.linspace(0., np.pi, 13):
            plane = tangential * np.cos(angle) + normal * np.sin(angle)
            rows.append(plane)
            bounds.append(np.maximum(limits["reference_acceleration_mps2"] - .035, plane.sum(axis=1)))
        second = np.diff(identity, 2, axis=0)
        rows.extend((second, -second))
        bounds.extend([np.full(len(t) - 2, .22)] * 2)
        # First-order time objective about h=1. Actual event time ranks candidates.
        objective = -np.diff(sample, prepend=t[0]) @ weights
        variable_bounds = [(1., 1.)] + [(.22, 2.2)] * (len(t) - 1)
        for distance in (0., .10, .13, .16, .19, .22, .25, .28):
            for target in ((.53,) if distance == 0. else (.42, .53, .62)):
                mask = remaining <= distance if distance > 0. else remaining < 0.
                solution = linprog(objective, A_ub=np.vstack([*rows, speed_squared[mask]]),
                                   b_ub=np.concatenate([*bounds, np.full(mask.sum(), target**2)]),
                                   bounds=variable_bounds, method="highs")
                params = dict(reach=reach, distance_m=distance, target_mps=target, first_interval=start)
                if not solution.success:
                    yield params, None, solution.message
                    continue
                rate = np.sqrt(solution.x)
                intervals = 2. * dt / (rate[:-1] + rate[1:])
                if intervals.sum() > dt.sum() + 1e-9:
                    yield params, None, "duration"
                    continue
                yield params, np.r_[self.clock.intervals[:start], intervals], None

    def optimize(self, baseline, quality, reaches=(1.35, 2., 3.8)):
        """Compare closed-loop confirmations and fall back to the exact frozen B plan."""
        before = baseline["predicted"]
        limit = min(quality["absolute_p95_m"], before["p95_m"] * quality["max_p95_ratio"])
        deadline = before["confirm_s"] - self.model.dt
        log = dict(fallback=True, predicted_p95_limit_m=limit, trials=[], rejected_exports=[])
        if not eligible(before, limit):
            raise ValueError("B fails the common predicted quality checks")
        choices = []
        visited = set()
        for reach in reaches:
            for params, intervals, reason in self.envelopes(reach):
                trial = dict(**params, rejected=reason)
                log["trials"].append(trial)
                if reason:
                    continue
                token = intervals.round(10).tobytes()
                if token in visited:
                    trial["rejected"] = "duplicate"
                    continue
                visited.add(token)
                for mix in (1., .9, .75, .5, .25, .125):
                    original = self.clock.intervals
                    candidate = Clock(self.clock.phase, original + mix * (intervals - original))
                    try:
                        spline = candidate.spline()
                    except ValueError:
                        continue
                    if sampled_scale(self.path, spline) > 1. + 1e-9:
                        continue
                    predicted = self.predict(spline)
                    trial.update(mix=mix, predicted=predicted)
                    if not eligible(predicted, limit):
                        trial["rejected"] = "quality"
                    elif predicted["confirm_s"] > deadline + 1e-9:
                        trial["rejected"] = "no_gain"
                    else:
                        score = (predicted["confirm_s"], predicted["p95_m"], float(spline.x[-1]))
                        choices.append((score, candidate, len(log["trials"]) - 1))
                    break
                else:
                    trial["rejected"] = "kinematics"
        for _, candidate, index in sorted(choices, key=lambda row: row[0]):
            try:
                plan = self.export(candidate, "g4_bc")
                after = predict_settling(self.model, decode_route(plan), verify=True)
                if not eligible(after, limit) or after["confirm_s"] > deadline + 1e-9:
                    raise ValueError("Exported candidate fails the predicted budget")
            except ValueError as exc:
                log["rejected_exports"].append(dict(index=index, reason=str(exc)))
                continue
            log.update(selected=index, fallback=False)
            return plan, log
        return baseline["plan"], log


def eligible(result, limit):
    return (result["observed"] and result["end_passed"] and result["confirm_s"] is not None
            and result["reexit"] is False and result["limited_ticks"] == 0 and result["p95_m"] <= limit)
