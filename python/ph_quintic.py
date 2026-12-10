"""Spatial C2 quintic PH interpolation for the small-field reference planner."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BSpline
from scipy.optimize import minimize

from dual_target_control.route_curve import initial_segment_durations
from dual_target_control.small_field import reference_clock_factor
from trajectory_research.curves import quintic_hermite


# Q i Q* in scalar-first quaternion coordinates, one symmetric form per axis.
HOPF = np.array([
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]],
    [[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]],
    [[0, 0, -1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, 1, 0, 0]],
])
NODES, WEIGHTS = leggauss(3)


def seed_spinors(velocity):
    spinors = []
    previous = None
    for vector in velocity.reshape(-1, 3):
        speed = np.linalg.norm(vector)
        if speed < 1e-12:
            spinors.append(np.zeros(4))
            continue
        x, y, z = vector / speed
        unit = np.array([1 + x, 0., -z, y])
        length = np.linalg.norm(unit)
        unit = unit / length if length > 1e-12 else np.array([0., 0., 1., 0.])
        if previous is not None:
            # Right multiplication by cos(theta) + i sin(theta) preserves Q i Q*.
            right_i = unit[[1, 0, 3, 2]] * [-1., 1., 1., -1.]
            phase = np.array([previous @ unit, previous @ right_i])
            length = np.linalg.norm(phase)
            if length > 1e-12:
                unit = (phase[0] * unit + phase[1] * right_i) / length
        previous = unit
        spinors.append(np.sqrt(speed) * unit)
    return np.asarray(spinors)


def interpolate(points, durations, via_velocities):
    """Integrate a clamped C1 quadratic quaternion spline squared by the Hopf map."""
    times = np.r_[0., np.cumsum(durations)]
    count = len(durations)
    knots = np.r_[[0.] * 3, times[1:-1], [times[-1]] * 3]
    # Fix the first and last quaternion controls at zero for stationary endpoints.
    controls_basis = BSpline(knots, np.eye(count + 2)[:, 1:-1], 2)
    local_nodes = (NODES + 1.) / 2
    sample_times = times[:-1, None] + durations[:, None] * local_nodes
    basis = controls_basis(sample_times)
    weighted_basis = (durations[:, None] * (WEIGHTS / 2))[:, :, None] * basis
    # Three Gauss nodes integrate the quartic hodograph exactly.
    gram = np.einsum("sqi,sqj->sij", basis, weighted_basis)
    displacement = np.diff(points, axis=0)
    chord_lengths = np.linalg.norm(displacement, axis=1)
    seed_velocity = np.empty((count, len(NODES), 3))
    for i, duration in enumerate(durations):
        seed = quintic_hermite(points[i], via_velocities[i], np.zeros(3),
                               points[i + 1], via_velocities[i + 1], np.zeros(3), duration)
        seed_velocity[i] = seed.sample(duration * local_nodes, derivative=1)
    initial = np.linalg.lstsq(basis.reshape(-1, count), seed_spinors(seed_velocity), rcond=None)[0].ravel()

    def constraint(values):
        quaternion = values.reshape(-1, 4)
        integral = np.einsum("sij,ia,kab,jb->sk", gram, quaternion, HOPF, quaternion, optimize=True)
        return ((integral - displacement) / chord_lengths[:, None]).ravel()

    def jacobian(values):
        quaternion = values.reshape(-1, 4)
        gradient = 2 * np.einsum("sij,kab,jb->skia", gram, HOPF, quaternion, optimize=True)
        return (gradient / chord_lengths[:, None, None, None]).reshape(3 * count, -1)

    def objective(values):
        difference = values - initial
        return .5 * (difference @ difference), difference

    result = minimize(objective, initial, jac=True, method="SLSQP",
                      constraints={"type": "eq", "fun": constraint, "jac": jacobian},
                      options={"maxiter": 150, "ftol": 1e-12})
    if not np.isfinite(result.x).all() or np.max(np.abs(constraint(result.x))) > 1e-10:
        raise ValueError(f"三维 C² 五次 PH 样条未能插值全部航点：{result.message}")

    quaternion = result.x.reshape(-1, 4)
    spinor_powers = np.stack([
        controls_basis(times[:-1]) @ quaternion,
        durations[:, None] * (controls_basis(times[:-1], nu=1) @ quaternion),
        durations[:, None]**2 / 2 * (controls_basis(sample_times[:, 1], nu=2) @ quaternion),
    ], axis=1)
    pieces = []
    arc_lengths = []
    for point, duration, powers in zip(points[:-1], durations, spinor_powers):
        products = np.einsum("ia,kab,jb->ijk", powers, HOPF, powers)
        squares = powers @ powers.T
        velocity = np.zeros((5, 3))
        speed = np.zeros(5)
        for i in range(3):
            velocity[i:i+3] += products[i]
            speed[i:i+3] += squares[i]
        pieces.append(np.vstack([point, duration * velocity / np.arange(1, 6)[:, None]]))
        arc_lengths.append(float(duration * np.polynomial.polynomial.polyint(speed).sum()))
    return np.asarray(pieces), spinor_powers, arc_lengths, result


def ph_plan(spec, decode, reference_checks):
    points = np.asarray([spec["start"], *spec["waypoints"]])
    durations = initial_segment_durations(points, spec)
    velocities = np.asarray([[0., 0., 0.], *spec["waypoint_velocities"]])
    pieces, spinors, arc_lengths, result = interpolate(points, durations, velocities)
    rules = spec["small_field"]
    plan = dict(group_id="ph-quintic_ordinary", representation="ph-quintic",
                family="spatial_c2_quintic_ph", seed=spec["seed"], route=spec)

    def timed(scale):
        scaled = scale * durations
        events = []
        for i, (point, arrival) in enumerate(zip(spec["waypoints"], np.cumsum(scaled))):
            velocity = np.arange(1, 6) @ pieces[i, 1:] / scaled[i]
            events.append(dict(index=i, point=point, arrival_time_s=float(arrival),
                               evaluation_time_s=float(arrival),
                               reference_speed_mps=float(np.linalg.norm(velocity))))
        return dict(plan, waypoint_times=events,
                    timed_segments=[dict(coefficients=p.tolist(), duration_s=float(t))
                                    for p, t in zip(pieces, scaled)])

    curve = decode(timed(1.))
    extrema = reference_checks(curve)
    if not extrema["inside_field"]:
        raise ValueError("三维 C² 五次 PH 样条超出实验区")
    scale = reference_clock_factor(spec, extrema, rules)
    reference = timed(scale)
    reference["ph_interpolation"] = dict(
        quaternion_power_coefficients=(spinors / np.sqrt(scale)).tolist(),
        segment_arc_lengths_m=arc_lengths, clock_scale=float(scale),
        solver_status=int(result.status), solver_iterations=int(result.nit),
    )
    return reference
