"""Four waypoint-interpolating references on a common piecewise clock."""

from math import factorial

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BSpline
from scipy.linalg import null_space

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from trajectory_research.spatial_ph import spatial_ph


METHODS = {
    "quintic-bspline": "五次 B 样条",
    "polynomial-minsnap": "MinSnap（七次多项式）",
    "spatial-quintic-ph": "三维 C² 五次 PH 样条",
    "quintic-bspline-minsnap": "五次 B 样条 MinSnap",
}


def constrained_fit(equalities, targets, operator, desired):
    """Minimize ||operator @ controls - desired|| with exact linear constraints."""
    fitted, _, rank, _ = np.linalg.lstsq(equalities, targets, rcond=None)
    if rank != len(equalities):
        raise ValueError("轨迹插值约束秩不足")
    free = null_space(equalities)
    correction = np.linalg.lstsq(operator @ free, desired - operator @ fitted, rcond=None)[0]
    controls = fitted + free @ correction
    if not np.allclose(equalities @ controls, targets, atol=1e-8, rtol=0):
        raise ValueError("轨迹插值约束未满足")
    return controls


def quintic_splines(points, times):
    degree = 5
    breaks = np.sort(np.r_[times, (times[:-1] + times[1:]) / 2])
    starts, widths = breaks[:-1], np.diff(breaks)
    knots = np.r_[[times[0]] * degree, breaks, [times[-1]] * degree]
    basis = BSpline(knots, np.eye(len(knots) - degree - 1), degree)
    boundary = times[[0, -1]]
    equalities = np.vstack([basis(times), basis(boundary, nu=1), basis(boundary, nu=2)])
    targets = np.vstack([points, np.zeros((4, 3))])
    greville = np.lib.stride_tricks.sliding_window_view(knots[1:-1], degree).mean(axis=1)
    polyline = np.stack([np.interp(greville, times, axis) for axis in points.T], axis=1)
    # Snap is linear on each span. Two Gauss nodes integrate its square exactly.
    nodes, weights = leggauss(2)
    samples = starts[:, None] + widths[:, None] * (nodes + 1) / 2
    snap = (np.sqrt(widths[:, None, None] * weights[None, :, None] / 2)
            * basis(samples, nu=4)).reshape(-1, basis.c.shape[1])
    for operator, desired in [(basis.c, polyline), (snap, np.zeros((len(snap), 3)))]:
        controls = constrained_fit(equalities, targets, operator, desired)
        spline = BSpline(knots, controls, degree)
        pieces = np.stack([
            spline(starts if order < degree else starts + widths / 2, nu=order)
            * widths[:, None] ** order / factorial(order)
            for order in range(degree + 1)
        ], axis=1)
        yield breaks, pieces, dict(knots=knots.tolist(), control_points_m=controls.tolist())


def monomials(u, duration, order):
    powers = np.arange(order, 8)
    derivatives = np.array([factorial(k) // factorial(k - order) for k in powers])
    return np.r_[np.zeros(order), derivatives * u ** (powers - order) / duration ** order]


def minimum_snap(points, times):
    """Optimize degree-seven polynomial coefficients with C3 joins."""
    widths = np.diff(times)
    rows, targets, penalty = [], [], []
    nodes, weights = leggauss(4)
    for i, width in enumerate(widths):
        left, right = np.eye(len(widths))[i], np.eye(len(widths))[min(i + 1, len(widths) - 1)]
        for u, point in [(0., points[i]), (1., points[i + 1])]:
            rows.append(np.kron(left, monomials(u, width, 0)))
            targets.append(point)
        if i < len(widths) - 1:
            for order in (1, 2, 3):
                rows.append(np.kron(left, monomials(1., width, order))
                            - np.kron(right, monomials(0., widths[i + 1], order)))
                targets.append(np.zeros(3))
        for u, weight in zip((nodes + 1) / 2, weights / 2):
            penalty.append(np.sqrt(weight * width) * np.kron(left, monomials(u, width, 4)))

    for i, u in [(0, 0.), (len(widths) - 1, 1.)]:
        for order in (1, 2):
            rows.append(np.kron(np.eye(len(widths))[i], monomials(u, widths[i], order)))
            targets.append(np.zeros(3))
    coefficients = constrained_fit(np.asarray(rows), np.asarray(targets), np.asarray(penalty),
                                   np.zeros((len(penalty), 3)))
    return times, coefficients.reshape(-1, 8, 3), {}


def snap_integral(plan):
    """Exactly integrate squared snap in the emitted physical seconds."""
    nodes, weights = leggauss(4)
    total = 0.
    for segment in plan["timed_segments"]:
        width = segment["duration_s"]
        coefficients = np.asarray(segment["coefficients"])
        snap = np.polynomial.polynomial.polyval(
            (nodes + 1) / 2, np.polynomial.polynomial.polyder(coefficients, 4)
        ) / width**4
        total += width / 2 * np.dot(weights, np.sum(snap**2, axis=0))
    return float(total)


def build_plans(field, experiment_id, seed, *, require_feasible=True):
    """Build all four methods on a shared clock, optionally retaining rejected plans for audit."""
    points = np.asarray([field["start"], *field["waypoints"]], dtype=float)
    if points.ndim != 2 or points.shape[0] < 4 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("基线实验需要至少四个有效的三维航点")
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.any(distances <= 1e-6):
        raise ValueError("相邻航点必须不同")
    speed, acceleration = field["reference_speed_mps"], field["reference_acceleration_mps2"]
    times = np.r_[0., np.cumsum(np.maximum(distances / speed, np.sqrt(distances / acceleration)))]
    # Solve on a normalized route clock to keep powers and constraints well scaled.
    times /= times[-1]
    plain, optimized = quintic_splines(points, times)
    curves = dict(zip(METHODS, [plain, minimum_snap(points, times), spatial_ph(points, times), optimized]))
    spec = dict(start=field["start"], waypoints=field["waypoints"], small_field=field, seed=seed,
                policy="pass", policy_name="连续过点", waypoint_acceptance="position_only",
                waypoint_radius_m=field["waypoint_radius_m"], command_limits=field["command_limits"])

    def timed(method, scale):
        breaks, pieces, details = curves[method]
        metadata = details.copy()
        if "knots" in metadata:
            metadata["knots_s"] = (np.asarray(metadata.pop("knots")) * scale).tolist()
        if "quaternion_power_coefficients" in metadata:
            metadata["quaternion_power_coefficients"] = (
                np.asarray(metadata["quaternion_power_coefficients"]) / np.sqrt(scale)).tolist()
        indices = np.searchsorted(breaks, times[1:]) - 1
        widths = np.diff(scale * breaks)
        events = [
            dict(index=i, point=point, arrival_time_s=float(arrival), evaluation_time_s=float(arrival),
                 reference_speed_mps=float(np.linalg.norm(
                     np.arange(1, len(pieces[j])) @ pieces[j, 1:] / widths[j])))
            for i, (point, arrival, j) in enumerate(zip(field["waypoints"], scale * times[1:], indices))
        ]
        return dict(group_id=method, representation=method, route=spec, seed=seed,
                    baseline=dict(experiment_id=experiment_id, degree=pieces.shape[1] - 1,
                                  shared_duration_s=float(scale), **metadata),
                    timed_segments=[dict(coefficients=piece.tolist(), duration_s=float(width))
                                    for piece, width in zip(pieces, widths)], waypoint_times=events)

    extrema = [reference_checks(decode_route(timed(method, 1.))) for method in METHODS]
    if require_feasible and not all(check["inside_field"] for check in extrema):
        raise ValueError("至少一条基线参考轨迹超出实验场地")
    scale = 1.01 * max(
        max(check["peak_speed_mps"] / speed, np.sqrt(check["peak_acceleration_mps2"] / acceleration))
        for check in extrema
    )
    plans = {method: timed(method, scale) for method in METHODS}
    for plan in plans.values():
        checks = reference_checks(decode_route(plan))
        if require_feasible and not checks["passed"]:
            raise ValueError("基线轨迹未通过连续时间预检")
        plan["baseline"].update(reference_checks=checks, snap_integral_m2_s7=snap_integral(plan))
    return plans
