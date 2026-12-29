"""Equal-duration redistribution on a fixed SmallField path."""
from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks, start_tangent_yaw
from .closed_loop_model import metrics
from .g3_retiming import predict, time_grid, uniform_and_threshold


@dataclass
class Clock:
    phase: np.ndarray
    intervals: np.ndarray

    def spline(self):
        if not np.isfinite(self.intervals).all() or np.min(self.intervals) <= 0.:
            raise ValueError("Nonpositive or invalid interval")
        times = np.r_[0., np.cumsum(self.intervals)]
        clock = CubicSpline(times, self.phase, bc_type="natural", extrapolate=False)
        critical = clock.derivative(2).roots(extrapolate=False)
        knots = np.r_[times, critical[np.isfinite(critical)]]
        if not np.all(clock(knots, 1) > 0.):
            raise ValueError("Non-monotone phase")
        return clock


def _event_time(spline, phase):
    if np.isclose(phase, spline(spline.x[-1]), atol=1e-9, rtol=0.):
        return float(spline.x[-1])
    return brentq(lambda t: float(spline(t)) - phase, 0., spline.x[-1], xtol=1e-13)


def _compose_coefficients(coefficients, local_phase):
    """Horner composition on ascending coefficients without Polynomial temporaries."""
    axes = []
    for c in coefficients.T:
        values = c[-1:]
        for constant in c[-2::-1]:
            values = np.convolve(values, local_phase)
            values[0] += constant
        axes.append(np.polynomial.polynomial.polytrim(values))
    width = max(map(len, axes))
    return np.column_stack([np.pad(c, (0, width - len(c))) for c in axes])


def export_clock(base, path, clock, label):
    """Compose cubic phase with each path polynomial, splitting at both sets of knots."""
    spline = clock.spline()
    boundaries = np.array([_event_time(spline, phase) for phase in path.ends])
    separate = np.min(np.abs(spline.x[:, None] - boundaries), axis=1) > 1e-10
    edges = np.sort(np.r_[spline.x[separate], boundaries])
    starts = np.r_[0., path.ends[:-1]]
    pieces = []
    for left, right in zip(edges[:-1], edges[1:]):
        mid = .5 * (left + right)
        index = np.searchsorted(path.ends, spline(mid))
        segment = path.segments[index]
        k = np.searchsorted(spline.x, mid) - 1
        local = Polynomial([left - spline.x[k], right - left])
        phase = Polynomial(spline.c[::-1, k])(local)
        u = (phase - starts[index]) / segment.duration_s
        coefficients = _compose_coefficients(segment.coefficients, u.coef)
        pieces.append(dict(coefficients=coefficients.tolist(), duration_s=float(right - left)))
    events = []
    for event in path.waypoint_times:
        phase = min(event["arrival_time_s"], path.duration_s)
        time = _event_time(spline, phase)
        speed = np.linalg.norm(path.sample(phase, 1)) * spline(time, 1)
        events.append(dict(event, arrival_time_s=time, evaluation_time_s=time, reference_speed_mps=float(speed)))
    return dict(base, timed_segments=pieces, waypoint_times=events, group_id=base["group_id"] + "+" + label)


def verify_export(base, path, clock, label, *, return_checks=False):
    plan = export_clock(base, path, clock, label)
    curve = decode_route(plan)
    checks = reference_checks(curve)
    if not checks["passed"]:
        raise ValueError(f"Reference limits: {checks}")
    spline = clock.spline()
    grid = np.linspace(0., spline.x[-1], 4001)
    phase = np.clip(spline(grid), 0., path.duration_s)
    drift = np.linalg.norm(curve.sample(grid) - path.sample(phase), axis=1)
    jumps = [max(np.linalg.norm(a.sample(a.duration_s, d) - b.sample(0., d))
                 for a, b in zip(curve.segments[:-1], curve.segments[1:])) for d in (0, 1, 2)]
    if max(jumps) > 1e-6 or drift.max() > 1e-7 or abs(curve.duration_s - spline.x[-1]) > 1e-8:
        raise ValueError(f"Export changed geometry, continuity or duration: {jumps}, {drift.max()}")
    plan["g4_b"] = dict(phase=clock.phase.tolist(), intervals_s=clock.intervals.tolist(),
                        max_geometry_error_m=float(drift.max()), max_jumps_pva=list(map(float, jumps)),
                        rotor_thrust_recomputed=False)
    return (plan, checks) if return_checks else plan


def window_profiles(intervals, count=6):
    """Add one second to a window and compensate proportionally in the others."""
    if len(intervals) < count or count < 2:
        raise ValueError("Need at least two nonempty windows")
    weights = np.zeros((count, len(intervals)))
    for row, indices in enumerate(np.array_split(np.arange(len(intervals)), count)):
        # A raised cosine has zero slope at either boundary.
        u = (np.arange(len(indices)) + .5) / len(indices)
        weights[row, indices] = intervals[indices] * np.sin(np.pi * u)**2
    totals = weights.sum(axis=1, keepdims=True)
    others = weights.sum(axis=0) - weights
    return weights / totals - others / others.sum(axis=1, keepdims=True)


def sampled_reference(path, spline, times):
    phase = np.clip(spline(times), 0., path.duration_s)
    ds = spline(times, 1)[:, None]
    tangent = path.sample(phase, 1)
    velocity = tangent * ds
    acceleration = path.sample(phase, 2) * ds**2 + tangent * spline(times, 2)[:, None]
    return path.sample(phase), velocity, acceleration


def sampled_scale(path, spline):
    times = np.linspace(0., spline.x[-1], 4001)
    _, v, a = sampled_reference(path, spline, times)
    rules = path.spec["small_field"]
    return max(np.linalg.norm(v, axis=1).max() / rules["reference_speed_mps"],
               np.sqrt(np.linalg.norm(a, axis=1).max() / rules["reference_acceleration_mps2"]))


def smooth_start(base, original):
    # Match the existing uniform vs. local pilot's time budget. If the smoothed
    # baseline needs more time, apply and report that cost for both arms.
    path, uniform, _, _ = uniform_and_threshold(base, original)
    intervals = np.diff(uniform.times)
    choices = []
    for width in (0., .6, 1., 1.5, 2., 3.):
        dt = gaussian_filter1d(intervals, width) if width else intervals
        candidate = Clock(uniform.anchors, dt)
        try:
            scale = float(sampled_scale(path, candidate.spline()))
        except ValueError:
            continue
        choices.append((scale, width, candidate))
        if scale <= .98:
            break
    if not choices:
        raise ValueError("No monotone initial clock")
    scale, width, clock = min(choices, key=lambda item: item[0])
    clock = Clock(clock.phase, clock.intervals * max(1., scale * 1.0001))
    return path, clock, dict(smoothing_width_nodes=width, original_budget_s=float(uniform.times[-1]),
                             extra_budget_s=float(clock.intervals.sum() - uniform.times[-1]))


def fir_metrics(coefficients, v, a):
    ep, ev = predict(coefficients, v, a)
    return metrics(ep, ev + v, v)


def distributed_starts(base, original, initial, profiles):
    """Use the earlier load-based clock as a search direction, at the same duration."""
    _, uniform, local, _ = uniform_and_threshold(base, original)
    change = np.diff(local.times) - np.diff(uniform.times)
    for width in (1., 2., 4.):
        shift = gaussian_filter1d(change, width)
        for scale in (.25, .5, .75, 1.):
            intervals = initial.intervals + scale * shift
            yield Clock(initial.phase, intervals)
            for donor in profiles[:-1]:
                for step in (.03, .06, .09, .12, .15):
                    yield Clock(initial.phase, intervals + step * (profiles[-1] - donor))


def redistribute(base, original, model, coefficients=None):
    """Six local windows, a common compensation rule, and final polynomial checks."""
    path, initial, record = smooth_start(base, original)
    start_plan = verify_export(base, path, initial, "uniform")
    reference = decode_route(start_plan)
    heading = start_tangent_yaw(reference)
    before = model.forecast(reference)
    times = model.grid(reference.duration_s)
    duration = float(initial.intervals.sum())
    profiles = window_profiles(initial.intervals)
    history = []
    proposals = []
    options = []
    if coefficients is not None:
        fir_grid = time_grid(reference.duration_s)
        fir_before = fir_metrics(coefficients, reference.sample(fir_grid, 1), reference.sample(fir_grid, 2))
        record["fir_baseline"] = fir_before

    def rank(result, other):
        if any(result[key] > before[key] for key in ("terminal_error_m", "terminal_speed_mps")):
            return None
        ratio = result["p95_m"] / before["p95_m"]
        if other is not None:
            if any(other[key] > fir_before[key] for key in ("terminal_error_m", "terminal_speed_mps")):
                return None
            ratio = max(ratio, other["p95_m"] / fir_before["p95_m"])
        return ratio

    def evaluate(clock):
        trial = dict(feasible=False)
        proposals.append(trial)
        if np.min(clock.intervals) <= 0. or abs(clock.intervals.sum() - duration) > 1e-9:
            return None
        try:
            spline = clock.spline()
        except ValueError:
            return None
        if sampled_scale(path, spline) > 1. + 1e-9:
            return None
        # The last few ulps can move across the endpoint after redistribution.
        grid = np.minimum(times, spline.x[-1])
        samples = sampled_reference(path, spline, grid)
        result = model.rollout(grid, *samples, heading=heading)
        trial.update(predicted=result)
        rules = path.spec["small_field"]
        if (result["terminal_error_m"] > rules["terminal_position_m"]
                or result["terminal_speed_mps"] > rules["terminal_speed_mps"]):
            return None
        trial.update(feasible=True)
        other = None
        if coefficients is not None:
            _, v, a = sampled_reference(path, spline, np.minimum(fir_grid, spline.x[-1]))
            other = fir_metrics(coefficients, v, a)
            trial["fir_p95_m"] = other["p95_m"]
        score = rank(result, other)
        if score is not None:
            options.append((score, clock))
        return result["p95_m"]

    # Test symmetric movements before imposing a baseline-relative terminal
    # preference. Both sides must be feasible to estimate a derivative.
    center = initial
    if coefficients is not None:
        for seed in distributed_starts(base, original, initial, profiles):
            evaluate(seed)
        if options:
            center = min(options, key=lambda item: item[0])[1]
    for step in (.04, .07, .05, .035, .02):
        gradient = np.zeros(len(profiles))
        for j, profile in enumerate(profiles):
            values = []
            for change in (-step, step):
                candidate = Clock(center.phase, center.intervals + change * profile)
                values.append(evaluate(candidate))
            sensitivity = None
            if None not in values:
                sensitivity = (values[1] - values[0]) / (2 * step)
                gradient[j] = sensitivity
            history.append(dict(window=j, step_s=step, minus_m=values[0], plus_m=values[1],
                                sensitivity_m_per_s=sensitivity))
        if np.linalg.norm(gradient) > 1e-12:
            # Reallocate directly between the most and least sensitive
            # feasible windows as well as along the full gradient.
            directions = [-(gradient @ profiles) / np.max(np.abs(gradient))]
            valid = np.flatnonzero(gradient)
            if len(valid) >= 2:
                best = valid[np.argmin(gradient[valid])]
                worst = valid[np.argmax(gradient[valid])]
                directions.append(profiles[best] - profiles[worst])
            for direction in directions:
                for scale in (.5, 1., 1.5, 2.):
                    evaluate(Clock(center.phase, center.intervals + scale * step * direction))
        if options:
            center = min(options, key=lambda item: item[0])[1]
    record.update(sensitivity=history, eligible=len(options), proposals=proposals, rejected_exports=[])
    for score, candidate in sorted(options, key=lambda item: item[0]):
        if score >= 1. - 1e-9:
            break
        try:
            plan = verify_export(base, path, candidate, "g4_b")
        except ValueError as exc:
            record["rejected_exports"].append(str(exc))
            continue
        exported = decode_route(plan)
        final = model.forecast(exported)
        other = None
        if coefficients is not None:
            other = fir_metrics(coefficients, exported.sample(fir_grid, 1), exported.sample(fir_grid, 2))
        final_score = rank(final, other)
        if final_score is not None and final_score < 1.:
            record.update(fir_selected=other, worst_ratio=final_score)
            record.update(fallback=False, duration_s=duration)
            return dict(uniform=start_plan, g4_b=plan), record
    record.update(fallback=True, duration_s=duration)
    return dict(uniform=start_plan, g4_b=start_plan), record
