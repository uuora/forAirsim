"""Independent C ablation. Restrict the cubic retiming to the final approach."""
import numpy as np
from scipy.integrate import cumulative_trapezoid

from .g4_joint import from_plan
from .g4_refined import RefinedSolver
from .refined_plan import SOLVER


def remaining_arc(path, clock):
    z = np.linspace(0., path.duration_s, 4001)
    arc = cumulative_trapezoid(np.linalg.norm(path.sample(z, 1), axis=1), z, initial=0.)
    return arc[-1] - np.interp(clock.phase, z, arc)


def envelope(path, start, distance, ratio):
    if not 0. < ratio < 1. or not distance > 0.:
        raise ValueError('Expected a positive distance and fractional speed cap')
    left = remaining_arc(path, start)
    cubic = start.spline()
    speed = np.linalg.norm(path.sample(start.phase, 1), axis=1)*cubic(cubic.x, 1)
    i = int(np.argmin(abs(left-distance)))
    cap = np.full_like(speed, 2.)
    cap[i:] = max(.24, float(speed[i]*ratio))
    return left, cap


def split_index(path, clock, distance_m):
    """Use the first knot past the final waypoint and inside the requested distance."""
    remaining = remaining_arc(path, clock)
    if not np.isfinite(distance_m) or distance_m <= 0.:
        raise ValueError("Invalid braking distance")
    i = int(np.flatnonzero((clock.phase >= path.ends[-2]) & (remaining <= distance_m))[0])
    if not 1 <= i <= len(clock.intervals)-4:
        raise ValueError("Insufficient free knots in final segment")
    return i, float(remaining[i])


def prefix_audit(path, baseline, candidate, distance_m):
    """Compare all four coefficients in local unit coordinates, not just knot positions."""
    a, b = from_plan(baseline), from_plan(candidate)
    i, remaining = split_index(path, a, distance_m)
    if not np.array_equal(a.phase, b.phase):
        raise ValueError("Different phase grid")
    sa, sb = a.spline(), b.spline()
    time_error = float(np.max(abs(sa.x[:i+1]-sb.x[:i+1])))
    scaled = (sa.c[:, :i]-sb.c[:, :i])*a.intervals[:i]**np.arange(3, -1, -1)[:, None]
    error = float(np.max(np.sum(abs(scaled), axis=0)))
    rate = float(np.max(abs(sa(sa.x[:i+1], 1)-sb(sb.x[:i+1], 1))))
    accel = float(np.max(abs(sa(sa.x[:i+1], 2)-sb(sb.x[:i+1], 2))))
    if not np.isfinite([time_error, error, rate, accel]).all() or max(
            time_error/1e-8, error/1e-8, rate/1e-7, accel/1e-6) > 1.:
        raise ValueError("Pre-braking clock changed")
    return dict(knots=i+1, requested_m=distance_m, remaining_m=remaining, locked_s=float(sa.x[i]),
                knot_error_s=time_error, phase_error=error, rate_error=rate, accel_error=accel)


class ApproachSolver(RefinedSolver):
    def __init__(self, path, model, clock, distance_m):
        super().__init__(path, model, **SOLVER)
        if not np.array_equal(self.phase, clock.phase):
            raise ValueError("Incompatible grid")
        i, _ = split_index(path, clock, distance_m)
        # A clamped left rate and the right second derivative uniquely fix the
        # interpolating cubic on the prefix when its knot times are fixed.
        spline = clock.spline()
        self.opti.subject_to(self.dt[:i] == self.ca.DM(clock.intervals[:i]).T)
        self.opti.subject_to(self.rate[0] == clock.boundary_rates[0])
        self.opti.subject_to(self.acceleration[i] == float(spline(spline.x[i], 2)))
        self.first_free = i
