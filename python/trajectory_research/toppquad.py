"""Run the author's TOPPQuad optimizer on a frozen baseline and export its clock."""
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from numpy.polynomial import Polynomial

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks


ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = "3db181cb0c76baaa1669f859f16a83060c2ee7a0"
NODE_COUNT = 100
SUFFIX = "+toppquad"


@lru_cache(maxsize=1)
def author_solver():
    checkout = ROOT / ".runtime/toppquad_upstream"
    if not checkout.is_dir():
        raise RuntimeError("请按 README 配置 TOPPQuad 上游仓库")
    path = "TOPPQuad/TQ_trajectory.py"
    source = subprocess.check_output(["git", "-C", str(checkout), "show", f"{UPSTREAM}:{path}"],
                                     stderr=subprocess.PIPE)
    # Remove only the pinned upstream limit on the difference between rotor thrust samples.
    thrust_step_constraint = (
        b"                #thrust dynamics\n"
        b"                T_bound = 0.01\n"
        b"                opti.subject_to(opti.bounded(-T_bound, (T[:,i+1] - T[:,i]), T_bound))\n\n"
    )
    if source.count(thrust_step_constraint) != 1:
        raise RuntimeError("TOPPQuad 上游源码中的旋翼推力差约束与固定版本不匹配")
    solver_source = source.replace(thrust_step_constraint, b"", 1)
    deps = str(ROOT / ".runtime/toppquad_deps")
    if importlib.util.find_spec("casadi") is None:
        sys.path.insert(0, deps)
        try:
            import casadi  # Load the optional project-local installation.
        except ModuleNotFoundError as error:
            raise RuntimeError("TOPPQuad 需要 CasADi 3.7.2，请按 README 安装") from error
        finally:
            sys.path.remove(deps)
    namespace = {"__name__": "author_toppquad"}
    exec(compile(solver_source, str(checkout / path), "exec"), namespace)
    return (namespace["TQ_trajectory"], hashlib.sha256(source).hexdigest(),
            hashlib.sha256(solver_source).hexdigest())


def solve(curve, model):
    author, upstream_digest, solver_digest = author_solver()
    import casadi as ca

    rules = curve.spec["small_field"]
    speed_limit = rules["reference_speed_mps"]
    acceleration_limit = rules["reference_acceleration_mps2"]

    class SolverWithRestart(author):
        initial_h = 1.

        def set_initial_values(self, opti, variables):
            # Slower initial derivatives affect the starting guess only.
            data = self.ms_traj_struct
            powers = {"h": 1., "x_ddot": 1., "x_dddot": 1.5, "x_ddddot": 2.}
            original = {key: data[key] for key in powers}
            try:
                data.update({key: value * self.initial_h**powers[key] for key, value in original.items()})
                super().set_initial_values(opti, variables)
            finally:
                data.update(original)

        def set_cons(self, opti, variables):
            super().set_cons(opti, variables)
            h = variables[0]
            data = self.ms_traj_struct
            slope = (h[1:] - h[:-1]) / float(data["d_s"][0])
            # The piecewise linear h has a different slope on each side of a node.
            # Evaluate a = p''(s) h(s) + p'(s) h'(s)/2 at both ends of every interval.
            for endpoint in (slice(0, -1), slice(1, None)):
                tangent = ca.DM(data["x_dot"][endpoint].T)
                curvature = ca.DM(data["x_ddot"][endpoint].T)
                acceleration = (curvature * ca.repmat(h[endpoint].T, 3, 1)
                                + 0.5 * tangent * ca.repmat(slope.T, 3, 1))
                opti.subject_to(ca.sum1(acceleration**2) <= acceleration_limit**2)

    phases = np.linspace(0., curve.duration_s, NODE_COUNT)
    # The baseline uses north/east/up. The author uses east/north/up.
    path = [curve.sample(phases, derivative=order)[:, [1, 0, 2]] for order in range(4)]
    starts = np.r_[0., curve.ends[:-1]]
    indices = np.searchsorted(curve.ends[:-1], phases, side="right")
    snap = np.empty_like(path[0])
    for index, segment in enumerate(curve.segments):
        at = indices == index
        fraction = (phases[at] - starts[index]) / segment.duration_s
        derivative = np.polynomial.polynomial.polyder(segment.coefficients[:, [1, 0, 2]], m=4)
        snap[at] = np.polynomial.polynomial.polyval(fraction, derivative).T / segment.duration_s**4
    path.append(snap)
    optimizer = SolverWithRestart(path[0][[0, -1]], n=NODE_COUNT, vmax=speed_limit)
    optimizer.m = model["mass_kg"]
    optimizer.g = np.array([0., 0., model["nominal_gravity_mps2"]])
    optimizer.J = np.diag(model["inertia_diag_kgm2"])
    optimizer.F_thrust = np.asarray(model["thrust_allocation_flu"])
    optimizer.Trest = optimizer.m * optimizer.g[2] / 4.
    optimizer.Tmax = model["max_thrust_per_rotor_n"]
    optimizer.umax = model["max_rpm"] * (2. * np.pi / 60.)
    optimizer.k_thrust = optimizer.Tmax / optimizer.umax**2

    names = ("x", "x_dot", "x_ddot", "x_dddot", "x_ddddot")
    thrust = optimizer.m * np.linalg.norm(path[2] + optimizer.g, axis=1) / 4.
    optimizer.set_min_snap_traj(dict(zip(names, path), d_s=np.diff(phases), h=np.ones(NODE_COUNT),
                                    T=np.repeat(thrust[:, None], 4, axis=1),
                                    vel=path[1], acc=path[2], ms=path[0], t=phases))
    started = perf_counter()
    attempts = []
    for initial_h in (1., .5):
        optimizer.initial_h = initial_h
        attempt_start = perf_counter()
        result, solved, seconds = optimizer.get_optimized_traj()
        attempts.append(dict(initial_h=initial_h, solved=bool(solved), ipopt_wall_s=seconds,
                             solve_wall_s=perf_counter() - attempt_start))
        if solved:
            break
    receipt = dict(upstream=UPSTREAM, source_sha256=upstream_digest, solver_source_sha256=solver_digest,
                   rotor_thrust_step_limit_n=None, node_count=NODE_COUNT,
                   velocity_limit_mps=speed_limit, acceleration_limit_mps2=acceleration_limit,
                   dynamics_model=model, solved=bool(solved),
                   ipopt_wall_s=seconds, solve_wall_s=perf_counter() - started, attempts=attempts)
    if solved:
        receipt.update(anchors=phases.tolist(), h=result["h"].ravel().tolist(), times_s=result["t"].tolist(),
                       q_wxyz=result["q"].tolist(), w_phase=result["w"].tolist(),
                       motor_thrust_n=result["T"].tolist())
    return receipt


def export_reference(base_plan, curve, receipt):
    """Compose the original polynomials with the upstream piecewise quadratic clock."""
    anchors = np.asarray(receipt["anchors"])
    h = np.asarray(receipt["h"])
    if not np.isfinite(h).all() or np.any(h < -1e-8):
        raise ValueError("TOPPQuad 返回无效的相位速度平方")
    h = np.maximum(h, 0.)
    waypoint_phases = np.array([event["arrival_time_s"] for event in curve.waypoint_times])
    base_boundaries = np.r_[0., curve.ends]
    nearest = base_boundaries[np.argmin(np.abs(waypoint_phases[:, None] - base_boundaries), axis=1)]
    # Summed polynomial durations and event times can differ by a few ulps.
    waypoint_phases = np.where(np.abs(waypoint_phases - nearest) <= 1e-9, nearest, waypoint_phases)
    # Include every underlying polynomial boundary so each composed piece covers one polynomial.
    boundaries = np.unique(np.r_[base_boundaries, waypoint_phases])
    separate = np.min(np.abs(anchors[:, None] - boundaries), axis=1) > 1e-9
    edges = np.sort(np.r_[anchors[separate], boundaries])
    rates = np.sqrt(np.interp(edges, anchors, h))
    if np.any(rates[:-1] + rates[1:] <= 0.):
        raise ValueError("TOPPQuad 时钟无法穿过相邻零速节点")
    durations = 2. * np.diff(edges) / (rates[:-1] + rates[1:])
    times = np.r_[0., np.cumsum(durations)]
    if not np.isclose(times[-1], receipt["times_s"][-1], rtol=0., atol=1e-6):
        raise ValueError("导出时钟与 TOPPQuad 原始时钟不一致")
    base_starts = np.r_[0., curve.ends[:-1]]
    pieces = []
    for index, duration in enumerate(durations):
        phase = edges[index]
        segment_index = np.searchsorted(curve.ends, (phase + edges[index + 1]) / 2., side="right")
        segment = curve.segments[segment_index]
        local_clock = Polynomial([(phase - base_starts[segment_index]) / segment.duration_s,
                                  rates[index] * duration / segment.duration_s,
                                  (rates[index + 1] - rates[index]) * duration / (2. * segment.duration_s)])
        position = np.column_stack([Polynomial(axis)(local_clock).coef for axis in segment.coefficients.T])
        pieces.append(dict(coefficients=position.tolist(), duration_s=float(duration)))
    events = []
    for event, index in zip(curve.waypoint_times, np.searchsorted(edges, waypoint_phases), strict=True):
        elapsed = float(times[index])
        speed = float(np.linalg.norm(curve.sample(edges[index], derivative=1)) * rates[index])
        events.append(dict(event, arrival_time_s=elapsed, evaluation_time_s=elapsed, reference_speed_mps=speed))
    return dict(base_plan, group_id=base_plan["group_id"] + SUFFIX, timed_segments=pieces, waypoint_times=events)


def retime_plan(base_plan, model):
    started = perf_counter()
    curve = decode_route(base_plan)
    receipt = solve(curve, model)
    if not receipt["solved"]:
        raise RuntimeError("TOPPQuad 在当前参考速度和加速度约束下未收敛")
    plan = export_reference(base_plan, curve, receipt)
    raw = reference_checks(decode_route(plan))
    rules = curve.spec["small_field"]
    scale = max(raw["peak_speed_mps"] / rules["reference_speed_mps"],
                np.sqrt(raw["peak_acceleration_mps2"] / rules["reference_acceleration_mps2"]))
    scale = 1. if scale <= 1. else float(scale * (1. + 1e-6))
    for segment in plan["timed_segments"]:
        segment["duration_s"] *= scale
    for event in plan["waypoint_times"]:
        event["arrival_time_s"] *= scale
        event["evaluation_time_s"] *= scale
        event["reference_speed_mps"] /= scale
    checks = reference_checks(decode_route(plan))
    if not checks["passed"]:
        raise ValueError("TOPPQuad 导出参考未通过小场地预检")
    receipt.update(base_duration_s=curve.duration_s, export_time_scale=scale,
                   raw_reference_checks=raw, reference_checks=checks, planning_wall_s=perf_counter() - started)
    plan["toppquad"] = receipt
    return plan
