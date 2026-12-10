"""Apply the author's TOPPQuad solver to a fixed PH reference in the small field."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from route_timing import GRID, UPSTREAM, author_solver, path_sample
from trajectory_research.curves import quintic_hermite


METHOD = "ph-quintic_toppquad-original"
FLIGHT_VMAX_MPS = .80
DIAGNOSTIC_VMAX_MPS = 1.60


def frozen_diagnostic_reference(diagnostic, base_plan, dynamics):
    """Verify a previously solved 1.60 m/s plan before sending it to AirSim."""
    blob = Path(diagnostic["source"]).read_bytes()
    if hashlib.sha256(blob).hexdigest() != diagnostic["sha256"]:
        raise ValueError("冻结诊断方案的文件哈希不一致")
    frozen = json.loads(blob)
    reference = frozen["reference"]
    receipt = frozen["original_toppquad"]
    _, solver_hash = author_solver()
    if (frozen["route"] != diagnostic["route_preset"] or frozen["dynamics"] != dynamics
            or reference["route"] != base_plan["route"] or reference["group_id"] != METHOD
            or reference["base_timed_segments"] != base_plan["timed_segments"]
            or receipt != reference["original_toppquad"] or receipt["solved"] is not True
            or receipt["upstream"] != UPSTREAM or receipt["source_sha256"] != solver_hash
            or receipt["node_count"] != GRID or receipt["velocity_limit_mps"] != DIAGNOSTIC_VMAX_MPS):
        raise ValueError("冻结诊断方案的航线、PH 路径、动力模型或原版求解回执不一致")
    anchors, h, times = (np.asarray(receipt[key]) for key in ("anchors", "h", "times_s"))
    np.testing.assert_allclose(np.diff(times), 2 * np.diff(anchors) / (np.sqrt(h[1:]) + np.sqrt(h[:-1])),
                               atol=1e-10, rtol=0.)
    np.testing.assert_allclose(sum(piece["duration_s"] for piece in reference["timed_segments"]), times[-1],
                               atol=1e-8, rtol=0.)
    return dict(reference, dynamics_model=dynamics, reference_limit_diagnostic=diagnostic), receipt


def solve(curve, dynamics, *, vmax, initial_h=1.):
    author, digest = author_solver()
    anchors = np.linspace(0., curve.duration_s, GRID)
    path = [path_sample(curve.segments, curve.ends, anchors, order)[:, [1, 0, 2]] for order in range(5)]
    optimizer = author(path[0][[0, -1]], n=GRID, vmax=vmax)
    # Supply the measured simulator's nominal model in SI units. The author's
    # objective, constraints, node count and solver options stay in the author class.
    optimizer.m = dynamics["mass_kg"]
    optimizer.g = np.array([0., 0., dynamics["nominal_gravity_mps2"]])
    optimizer.J = np.diag(dynamics["inertia_diag_kgm2"])
    optimizer.F_thrust = np.asarray(dynamics["thrust_allocation_flu"])
    optimizer.Trest = optimizer.m * optimizer.g[2] / 4
    optimizer.Tmax = dynamics["max_thrust_per_rotor_n"]
    optimizer.umax = dynamics["max_rpm"] * (2 * np.pi / 60)
    optimizer.k_thrust = optimizer.Tmax / optimizer.umax**2
    names = ("x", "x_dot", "x_ddot", "x_dddot", "x_ddddot")
    thrust = optimizer.m * np.linalg.norm(initial_h * path[2] + optimizer.g, axis=1) / 4
    optimizer.set_min_snap_traj(dict(zip(names, path), d_s=np.full(GRID-1, anchors[1]),
        h=np.full(GRID, initial_h), T=np.repeat(thrust[:, None], 4, axis=1),
        vel=path[1], acc=path[2], ms=path[0], t=anchors))
    started = perf_counter()
    result, solved, seconds = optimizer.get_optimized_traj()
    receipt = dict(upstream=UPSTREAM, source_sha256=digest, node_count=GRID,
                   velocity_limit_mps=vmax, initial_h=initial_h, model_units="SI", solved=solved,
                   ipopt_wall_s=seconds, solve_wall_s=perf_counter() - started)
    if solved:
        receipt.update(anchors=anchors.tolist(), h=result["h"].ravel().tolist(), times_s=result["t"].tolist(),
                       quaternion_wxyz=result["q"].tolist(), w=result["w"].tolist(),
                       motor_thrust_n=result["T"].tolist())
    return receipt


def export_reference(plan, curve, receipt):
    """Reconstruct the native interval times and retain exact PH waypoint positions."""
    anchors = np.asarray(receipt["anchors"])
    h = np.asarray(receipt["h"])
    if not np.isfinite(h).all() or np.any(h < 0.):
        raise ValueError("Invalid original TOPPQuad h samples")
    events = curve.waypoint_times
    phases = np.array([event["arrival_time_s"] for event in events])
    extra_anchors = anchors[np.min(np.abs(anchors[:, None] - phases), axis=1) > 1e-8]
    edges = np.sort(np.r_[extra_anchors, phases])
    rates = np.sqrt(np.interp(edges, anchors, h))
    durations = 2 * np.diff(edges) / (rates[1:] + rates[:-1])
    times = np.cumsum(durations)
    np.testing.assert_allclose(times[-1], receipt["times_s"][-1], atol=1e-8, rtol=0.)
    positions, first, second = [path_sample(curve.segments, curve.ends, edges, order) for order in range(3)]
    velocities = first * rates[:, None]
    h_edges = rates**2
    slopes = np.diff(h_edges) / np.diff(edges)
    start_acc = second[:-1] * h_edges[:-1, None] + .5 * first[:-1] * slopes[:, None]
    end_acc = second[1:] * h_edges[1:, None] + .5 * first[1:] * slopes[:, None]
    pieces = []
    path_error = 0.
    samples = np.linspace(0., 1., 9)
    for index, duration in enumerate(durations):
        piece = quintic_hermite(positions[index], velocities[index], start_acc[index],
                               positions[index+1], velocities[index+1], end_acc[index], float(duration))
        time = duration * samples
        phase = edges[index] + rates[index] * time + .25 * slopes[index] * time**2
        original = path_sample(curve.segments, curve.ends, phase, 0)
        path_error = max(path_error, float(np.linalg.norm(piece.evaluate(samples) - original, axis=1).max()))
        pieces.append(dict(coefficients=piece.coefficients.tolist(), duration_s=piece.duration_s))
    updated = []
    for event, index in zip(events, np.searchsorted(edges, phases), strict=True):
        np.testing.assert_allclose(positions[index], event["point"], rtol=0., atol=1e-8)
        arrival = float(times[index-1])
        updated.append(dict(event, arrival_time_s=arrival, evaluation_time_s=arrival,
                            reference_speed_mps=float(np.linalg.norm(velocities[index]))))
    receipt["max_sampled_export_position_error_m"] = path_error
    return dict(plan, group_id=METHOD, base_reference_duration_s=curve.duration_s,
                base_timed_segments=plan["timed_segments"], timed_segments=pieces,
                waypoint_times=updated, original_toppquad=receipt)
