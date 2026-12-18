"""PH junctions under retiming. Velocities are in m/s and positions use z up."""
from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import brentq


def unit_rate(a, j, gravity):
    force = np.asarray(a) + [0., 0., gravity]
    size = np.linalg.norm(force)
    if not np.isfinite(size) or size < 1e-10:
        raise ValueError("Undefined thrust direction")
    n = force / size
    return (j - n * np.dot(n, j)) / size


@dataclass(frozen=True)
class Junction:
    phase: float
    tangent: np.ndarray
    second: np.ndarray
    jump: np.ndarray
    gravity: float
    vmax: float
    amax: float

    def __post_init__(self):
        if not np.isfinite([self.tangent, self.second, self.jump]).all() or self.norm < 1e-9:
            raise ValueError("Expected a regular PH junction")
        if not (self.gravity > self.amax > 0. and self.vmax > 0.):
            raise ValueError("Invalid physical limits")

    @property
    def norm(self):
        return float(np.linalg.norm(self.tangent))

    def components(self):
        e = self.tangent / self.norm
        g = np.array([0., 0., self.gravity])
        k = (self.second - e * (e @ self.second)) / self.norm**2
        d = self.jump / self.norm**3
        return e, g, k, d

    def limit(self):
        curvature = np.linalg.norm(self.components()[2])
        return min(self.vmax, np.sqrt(self.amax / max(1e-30, curvature)))

    def lower(self, speed):
        """Relax the clock jerk and tangent acceleration at this one point only."""
        if not np.isfinite(speed) or speed < 0 or speed > self.limit() + 1e-9:
            raise ValueError("Outside translational bounds")
        e, g, k, d = self.components()
        normal = k * speed**2
        allowance = np.sqrt(max(0., self.amax**2 - normal @ normal))
        # Tangential acceleration can maximize |F| without rotating the plane (e,F).
        f = g + normal + np.copysign(allowance, e @ g) * e
        axis = np.cross(e, f)
        if np.linalg.norm(axis) <= 1e-11:
            residual = np.linalg.norm(np.cross(e, d))
        else:
            residual = abs(axis @ d) / np.linalg.norm(axis)
        return float(speed**3 * residual / np.linalg.norm(f))

    def allowed(self, epsilon):
        """All positive-speed branches. An interval [0,b] excludes zero by convention."""
        if not np.isfinite(epsilon) or epsilon < 0.:
            raise ValueError("Invalid angular-rate budget")
        e, g, k, d = self.components()
        cap = float(self.limit())
        # x = (v / cap)^2. Squaring to remove the square root introduces extra
        # roots. Partition on every candidate root, then test the original bound.
        u = np.cross(e, g)
        w = np.cross(e, k) * cap**2
        cross2 = Polynomial([u @ u, 2. * (u @ w), w @ w])
        numerator = Polynomial([u @ d, w @ d])
        x = Polynomial([0., 1.])
        k2 = float(k @ k) * cap**4
        gg = self.gravity**2 + self.amax**2 + 2. * (g @ k) * cap**2 * x
        if max(np.linalg.norm(u), np.linalg.norm(w)) < 1e-11:
            # Parallel throughout. Projection cannot cancel either normal component.
            coeff = np.linalg.norm(np.cross(e, d)) / (self.gravity + self.amax)
            stop = cap if coeff < 1e-14 else min(cap, (epsilon / coeff)**(1/3))
            return [[0., float(stop)]] if stop > 0. else []
        if epsilon == 0.:
            polynomial = numerator
        else:
            lhs = cap**6 * x**3 * numerator**2 - epsilon**2 * cross2 * gg
            rhs2 = (2. * epsilon**2 * float(e @ g) * cross2)**2 * (self.amax**2 - k2 * x**2)
            polynomial = lhs**2 - rhs2 if abs(e @ g) > 1e-12 else lhs
        breaks = [0., cap]
        for poly in (polynomial, cross2, numerator):
            for z in poly.roots():
                if abs(z.imag) <= 1e-6 and 0 < z.real < 1.:
                    breaks.append(float(cap * np.sqrt(z.real)))
        breaks = sorted(set(breaks))
        tol = 1e-11
        ranges = []
        for i, v in enumerate(breaks):
            if v > 0 and self.lower(v) <= epsilon + tol:
                ranges.append([v, v])
            if i + 1 == len(breaks):
                break
            right = breaks[i+1]
            mid = (v + right) / 2.
            if self.lower(mid) > epsilon + tol:
                continue
            lo, hi = v, right
            # Guard a rank drop and polish a root displaced by rounding.
            if self.lower(v) > epsilon + tol:
                lo = brentq(lambda t: self.lower(t) - epsilon, v, mid)
            if self.lower(right) > epsilon + tol:
                hi = brentq(lambda t: self.lower(t) - epsilon, mid, right)
            ranges.append([lo, hi])
        merged = []
        for a, b in ranges:
            if merged and a <= merged[-1][1] + 1e-10 and self.lower(a) <= epsilon + tol:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        return merged


def junctions(path, gravity):
    field = path.spec["small_field"]
    result = []
    for at, a, b in zip(path.ends[:-1], path.segments[:-1], path.segments[1:], strict=True):
        left = [a.sample(a.duration_s, i) for i in range(4)]
        right = [b.sample(0., i) for i in range(4)]
        if np.max(np.abs(np.subtract(left[:3], right[:3]))) > 1e-7:
            raise ValueError("Expected C2 geometry")
        result.append(Junction(float(at), left[1], left[2], right[3] - left[3], gravity,
                               field["reference_speed_mps"], field["reference_acceleration_mps2"]))
    return result


def audit_jumps(path, final, gravity, epsilon):
    """Check every polynomial boundary, distinguishing geometric and clock knots."""
    joins = junctions(path, gravity)
    events = np.array([x["arrival_time_s"] for x in final.waypoint_times[:-1]])
    if len(joins) != len(events):
        raise ValueError("Expected PH geometry with one piece per leg")
    results = []
    for time, a, b in zip(final.ends[:-1], final.segments[:-1], final.segments[1:], strict=True):
        left = [a.sample(a.duration_s, i) for i in range(4)]
        right = [b.sample(0., i) for i in range(4)]
        diffs = np.linalg.norm(np.subtract(left, right), axis=1)
        rate = np.linalg.norm(unit_rate(*right[2:], gravity) - unit_rate(*left[2:], gravity))
        row = dict(t_s=float(time), pva_jump=diffs[:3].tolist(), jerk_jump=float(diffs[3]),
                   tilt_rate_jump_rad_s=float(rate), speed_mps=float(np.linalg.norm(left[1])))
        match = np.flatnonzero(abs(events - time) <= 1e-8)
        if len(match):
            i = int(match[0])
            join = joins[i]
            speed = row["speed_mps"]
            row.update(waypoint=i+1, strict_intervals=join.allowed(0.),
                       relaxed_intervals=join.allowed(epsilon), lower_rad_s=join.lower(speed))
            if max(diffs[:3]) < 1e-6 and row["lower_rad_s"] > rate + 1e-6:
                raise ValueError("Projection bound exceeds measured one-sided jump")
        results.append(row)
    points = [r for r in results if "waypoint" in r]
    if len(points) != len(events):
        raise ValueError("Missing waypoint boundary")
    return dict(waypoints=points, max_jump_rad_s=max(r["tilt_rate_jump_rad_s"] for r in results),
                max_waypoint_jump_rad_s=max(r["tilt_rate_jump_rad_s"] for r in points),
                max_jerk_jump=max(r["jerk_jump"] for r in results),
                max_pva_jump=np.max([r["pva_jump"] for r in results], axis=0).tolist(),
                strict_continuous=all(max(r["pva_jump"]) <= 1e-6 and
                                      r["tilt_rate_jump_rad_s"] <= 1e-7 for r in results),
                epsilon_rad_s=epsilon)
