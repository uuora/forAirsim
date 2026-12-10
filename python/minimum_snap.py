"""Small-field minimum-snap reference with fixed knot times per QP."""

from math import comb, factorial

import numpy as np
from scipy.interpolate import BSpline
from scipy.sparse import csc_matrix, triu

from dual_target_control.route_curve import initial_segment_durations
from trajectory_research.minvo import derivative_control_rows


def solve_snap(points, times, limits):
    import osqp

    # Three nonzero spans per waypoint interval leave freedom after interpolation.
    breaks = np.r_[0., np.concatenate([
        np.linspace(left, right, 4)[1:] for left, right in zip(times[:-1], times[1:])
    ])]
    knots = np.r_[[breaks[0]] * 4, breaks, [breaks[-1]] * 4]
    count = len(knots) - 5
    basis = BSpline(knots, np.eye(count), 4)
    ends = times[[0, -1]]
    equalities = np.vstack([basis(times), basis(ends, nu=1), basis(ends, nu=2)])
    targets = np.vstack([points, np.zeros((4, 3))])
    widths = np.diff(breaks)
    snap = basis(breaks[:-1] + widths / 2, nu=4)
    weighted_snap = csc_matrix(np.sqrt(widths[:, None]) * snap)
    hessian = triu(2 * (weighted_snap.T @ weighted_snap), format="csc")
    hessian /= hessian.diagonal().max()

    bounds = []
    for order, limit in enumerate(limits, start=1):
        degree = 4 - order
        power_to_bernstein = np.array([
            [comb(i, j) / comb(degree, j) if j <= i else 0. for j in range(degree + 1)]
            for i in range(degree + 1)
        ])
        power = np.stack([
            basis(breaks[:-1], nu=order + j) * widths[:, None] ** j / factorial(j)
            for j in range(degree + 1)
        ], axis=1)
        rows = derivative_control_rows(power_to_bernstein @ power)
        bounds.append(rows.reshape(-1, count) / limit)
    matrix = csc_matrix(np.vstack([equalities, *bounds]))
    bound_count = matrix.shape[0] - len(equalities)
    solver = osqp.OSQP()
    solver.setup(P=hessian, q=np.zeros(count), A=matrix,
                 l=np.r_[targets[:, 0], np.full(bound_count, -.9999)],
                 u=np.r_[targets[:, 0], np.full(bound_count, .9999)],
                 eps_abs=1e-8, eps_rel=1e-8, max_iter=20000, polishing=True, verbose=False)
    controls = []
    statuses = []
    for target in targets.T:
        solver.update(l=np.r_[target, np.full(bound_count, -.9999)],
                      u=np.r_[target, np.full(bound_count, .9999)])
        result = solver.solve(raise_error=False)
        statuses.append(result.info.status)
        if result.info.status in ("primal infeasible", "primal infeasible inaccurate",
                                  "maximum iterations reached"):
            return None, statuses
        if result.info.status_val != 1:
            raise RuntimeError(f"最小 snap QP 求解失败：{result.info.status}")
        controls.append(result.x)
    controls = np.column_stack(controls)
    if (np.max(np.abs(equalities @ controls - targets)) > 1e-6
            or np.max(np.abs(matrix[len(equalities):] @ controls)) > .99995):
        raise RuntimeError("最小 snap QP 解未通过约束残差检查")

    spline = BSpline(knots, controls, 4)
    pieces = [
        dict(coefficients=[(spline(t, nu=d) * width**d / factorial(d)).tolist()
                           for d in range(5)], duration_s=float(width))
        for t, width in zip(breaks[:-1], widths)
    ]
    return (spline, pieces, float(np.sum(widths[:, None] * (snap @ controls)**2))), statuses


def minimum_snap_plan(spec, decode, reference_checks):
    points = np.asarray([spec["start"], *spec["waypoints"]])
    durations = initial_segment_durations(points, spec)
    initial_times = np.r_[0., np.cumsum(durations)]
    field = spec["small_field"]
    limits = np.array([field["reference_speed_mps"], field["reference_acceleration_mps2"]])
    attempts = []
    scale = 1.
    for _ in range(8):
        times = initial_times * scale
        solution, statuses = solve_snap(points, times, limits)
        attempts.append(dict(time_scale=scale, axis_statuses=statuses))
        if solution is None:
            scale *= 1.25
            continue
        spline, pieces, cost = solution
        events = [
            dict(index=i, point=point, arrival_time_s=float(t), evaluation_time_s=float(t),
                 reference_speed_mps=float(np.linalg.norm(spline(t, nu=1))))
            for i, (point, t) in enumerate(zip(spec["waypoints"], times[1:]))
        ]
        plan = dict(group_id="minimum-snap_ordinary", representation="bspline",
                    family="clamped_quartic_minimum_snap", seed=spec["seed"], route=spec,
                    timed_segments=pieces, waypoint_times=events,
                    minimum_snap=dict(degree=4, knots_s=spline.t.tolist(),
                                      control_points_m=spline.c.tolist(), snap_integral=cost,
                                      solver="OSQP", derivative_bound_basis="MINVO",
                                      component_limits=limits.tolist(), attempts=attempts))
        checks = reference_checks(decode(plan))
        peaks = [checks["peak_speed_mps"], checks["peak_acceleration_mps2"]]
        attempts[-1]["reference_checks"] = checks
        factor = max(peaks[0] / limits[0], np.sqrt(peaks[1] / limits[1]))
        if factor <= 1.:
            return plan
        scale *= 1.01 * factor
    raise ValueError(f"最小 snap 规划在八次节点时间尝试内未取得通过限幅的解：{attempts}")
