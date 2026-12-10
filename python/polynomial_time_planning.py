"""Small-field quintics with joint time optimization or alternating peak updates."""

from functools import lru_cache

import numpy as np
from numpy.polynomial import polynomial as poly
from scipy.optimize import minimize

from dual_target_control.route_curve import initial_segment_durations
from dual_target_control.small_field import POSITION_ROUNDOFF_M, polynomial_extrema


# Maps [p0, p1, T*v0, T*v1, T²*a0, T²*a1] to normalized power coefficients.
QUINTIC = np.array([
    [1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 0, .5, 0],
    [-10, 10, -6, -4, -1.5, .5], [15, -15, 8, 7, 1.5, -1],
    [-6, 6, -3, -3, -.5, .5],
])
NODES, WEIGHTS = np.polynomial.legendre.leggauss(3)
JERK_ROWS = poly.polyvander((NODES + 1) / 2, 2) @ poly.polyder(QUINTIC, m=3, axis=0)


def coefficients(points, durations, derivatives):
    time = durations[:, None]
    velocity, acceleration = derivatives
    states = np.stack((points[:-1], points[1:], time * velocity[:-1], time * velocity[1:],
                       time**2 * acceleration[:-1], time**2 * acceleration[1:]), axis=1)
    return QUINTIC @ states


def minimum_jerk_states(points, durations):
    """Use exact Gauss integration for the fixed-time quadratic jerk cost."""
    n = len(durations)
    derivatives = np.zeros((2, n + 1, 3))
    if n == 1:
        return derivatives
    scale = np.sqrt(WEIGHTS / 2) / durations[:, None]**2.5
    position_rows = JERK_ROWS[:, :2] @ np.stack((points[:-1], points[1:]), axis=1)
    target = -(scale[:, :, None] * position_rows).reshape(-1, 3)
    matrix = np.zeros((3 * n, 2 * (n - 1)))
    for i in range(n - 1):
        for j, order in enumerate((1, 2)):
            first = scale[i] * durations[i]**order * JERK_ROWS[:, 2 * j + 3]
            second = scale[i + 1] * durations[i + 1]**order * JERK_ROWS[:, 2 * j + 2]
            matrix[3*i:3*i+6, j * (n - 1) + i] = np.r_[first, second]
    derivatives[:, 1:-1] = np.linalg.lstsq(matrix, target, rcond=None)[0].reshape(2, n - 1, 3)
    return derivatives


def extrema(pieces):
    """Evaluate extrema at segment endpoints and real interior stationary points."""
    ranges, peaks = [], []
    for piece in pieces:
        ranges.append([polynomial_extrema(np.polynomial.Polynomial(axis)) for axis in piece.T])
        segment_peaks = []
        for order in (1, 2):
            d = poly.polyder(piece, m=order, axis=0)
            squared = sum(np.convolve(axis, axis) for axis in d.T)
            roots = poly.polyroots(poly.polyder(squared))
            interior = roots.real[(abs(roots.imag) < 1e-8) & (roots.real > 0) & (roots.real < 1)]
            segment_peaks.append(np.linalg.norm(poly.polyval(np.r_[0., interior, 1.], d), axis=0).max())
        peaks.append(segment_peaks)
    return np.asarray(ranges), np.asarray(peaks)


def physical_peaks(peaks, durations):
    return peaks / (durations[:, None] ** [1, 2])


def joint_times(points, durations, states, limits, lower, upper):
    n = len(durations)

    def unpack(x):
        derivatives = np.zeros_like(states)
        derivatives[:, 1:-1] = np.asarray(x[n:]).reshape(2, n - 1, 3)
        return np.asarray(x[:n]), derivatives

    initial = np.r_[durations, states[:, 1:-1].ravel()]
    distance = np.linalg.norm(np.diff(points, axis=0), axis=1)
    bounds = [(length / limits[0], None) for length in distance]
    bounds += [(-limit, limit) for limit in limits for _ in range(3 * (n - 1))]
    gradient = np.r_[np.ones(n), np.zeros(len(initial) - n)]
    elapsed = []
    # Waypoint position is already enforced by construction. Only sample interior positions.
    grid = np.linspace(0., 1., 65)
    position = poly.polyvander(grid[1:-1], 5)
    velocity = poly.polyvander(grid, 4) * np.arange(1, 6)
    acceleration = poly.polyvander(grid, 3) * (np.arange(2, 6) * np.arange(1, 5))

    @lru_cache(maxsize=1)
    def evaluate(x):
        duration, derivatives = unpack(x)
        pieces = coefficients(points, duration, derivatives)
        locations = position @ pieces
        v_ratio = (velocity @ pieces[:, 1:]) / (duration[:, None, None] * limits[0])
        a_ratio = (acceleration @ pieces[:, 2:]) / (duration[:, None, None]**2 * limits[1])
        return np.r_[
            (1 - np.sum(v_ratio**2, axis=-1)).ravel(), (1 - np.sum(a_ratio**2, axis=-1)).ravel(),
            (locations - lower).ravel(), (upper - locations).ravel(),
        ]

    result = minimize(lambda x: x[:n].sum(), initial, jac=lambda x: gradient,
                      bounds=bounds, constraints={"type": "ineq", "fun": lambda x: evaluate(tuple(x))},
                      method="SLSQP", callback=lambda x: elapsed.append(float(x[:n].sum())),
                      options={"maxiter": 60, "ftol": 1e-7})
    candidate_t, candidate_states = unpack(result.x)
    ranges, peaks = extrema(coefficients(points, candidate_t, candidate_states))
    ratios = physical_peaks(peaks, candidate_t) / limits
    # Between grid samples, check the true extrema and correct the clock continuously.
    factor = max(1., float(ratios[:, 0].max()), float(np.sqrt(ratios[:, 1].max())))
    accepted = (np.all(ranges[:, :, 0] >= lower - POSITION_ROUNDOFF_M)
                and np.all(ranges[:, :, 1] <= upper + POSITION_ROUNDOFF_M)
                and candidate_t.sum() * factor < durations.sum())
    if accepted:
        durations = candidate_t * factor
        states = candidate_states / (factor ** np.arange(1, 3)[:, None, None])
    return durations, states, dict(solver="SLSQP", status=int(result.status), message=result.message,
                                  grid_samples_per_segment=len(grid), iterations=int(result.nit),
                                  constraint_evaluations=evaluate.cache_info().misses,
                                  selected="optimized" if accepted else "initial", continuous_time_scale=factor,
                                  iteration_total_s=elapsed)


def alternating_times(points, durations, limits, lower, upper):
    # Adapt De Vries et al. (ECC 2024) to the small-field velocity and acceleration limits.
    step = .35
    search_ceiling = 4 * float(durations.sum())
    trials = []
    best = None
    termination = "iteration_limit"
    for _ in range(50):
        states = minimum_jerk_states(points, durations)
        ranges, peaks = extrema(coefficients(points, durations, states))
        ratios = physical_peaks(peaks, durations) / limits
        in_field = bool(np.all(ranges[:, :, 0] >= lower - POSITION_ROUNDOFF_M)
                        and np.all(ranges[:, :, 1] <= upper + POSITION_ROUNDOFF_M))
        # A uniform expansion preserves the fixed-time minimum-jerk geometry.
        factor = max(1., float(ratios[:, 0].max()), float(np.sqrt(ratios[:, 1].max())))
        scale = factor * (1 + 1e-9) if factor > 1. else 1.
        total = float(durations.sum() * scale)
        trials.append(dict(durations_s=durations.tolist(), peak_ratios=ratios.tolist(),
                           in_field=in_field, feasible_time_s=total if in_field else None))
        if in_field and (best is None or total < best[0]):
            best = total, durations * scale, states / (scale ** np.arange(1, 3)[:, None, None])
        updated = durations * (1 + step * (ratios.max(axis=1) - 1))
        if np.max(np.abs(updated - durations)) < 1e-3:
            termination = "converged"
            break
        # The next fixed-time fit can become ill-conditioned after runaway updates.
        if not np.isfinite(updated).all() or updated.sum() > search_ceiling:
            termination = "search_time_ceiling"
            break
        durations = updated
    last = np.asarray(trials[-1]["durations_s"])
    _, durations, states = best if best is not None else (None, last, states)
    return durations, states, dict(solver="alternating_peak", step_size=step, iterations=len(trials),
                                  termination=termination, search_ceiling_s=search_ceiling,
                                  best_feasible_found=best is not None, trials=trials)


def polynomial_time_plan(spec, geometry):
    points = np.asarray([spec["start"], *spec["waypoints"]])
    field = spec["small_field"]
    lower, upper = np.asarray(field["bounds_zup_m"])
    # Reserve numerical slack below the continuous-time acceptance limits.
    limits = .999 * np.array([field["reference_speed_mps"], field["reference_acceleration_mps2"]])
    durations = initial_segment_durations(points, spec)
    if geometry == "polynomial-min-time":
        states = minimum_jerk_states(points, durations)
        ranges, peaks = extrema(coefficients(points, durations, states))
        if np.any(ranges[:, :, 0] < lower) or np.any(ranges[:, :, 1] > upper):
            states = np.zeros_like(states)
            _, peaks = extrema(coefficients(points, durations, states))
        ratios = physical_peaks(peaks, durations) / limits
        scale = max(1., float(ratios[:, 0].max()), float(np.sqrt(ratios[:, 1].max()))) * 1.0001
        durations, states, receipt = joint_times(points, durations * scale,
                                                  states / (scale ** np.arange(1, 3)[:, None, None]),
                                                  limits, lower, upper)
    else:
        durations, states, receipt = alternating_times(points, durations, limits, lower, upper)

    pieces = coefficients(points, durations, states)
    _, peaks = extrema(pieces)
    receipt.update(duration_s=float(durations.sum()), segment_durations_s=durations.tolist(),
                   segment_peaks=physical_peaks(peaks, durations).tolist(), derivative_limits=limits.tolist(),
                   waypoint_derivatives=states.tolist())
    events = [dict(index=i, point=point, arrival_time_s=float(t), evaluation_time_s=float(t),
                   reference_speed_mps=float(np.linalg.norm(states[0, i + 1])))
              for i, (point, t) in enumerate(zip(spec["waypoints"], np.cumsum(durations)))]
    return dict(group_id=geometry + "_ordinary", representation="quintic", family=geometry,
                seed=spec["seed"], route=spec, time_optimization=receipt, waypoint_times=events,
                timed_segments=[dict(coefficients=p.tolist(), duration_s=float(t)) for p, t in zip(pieces, durations)])
