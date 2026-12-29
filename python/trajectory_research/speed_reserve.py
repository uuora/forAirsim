"""Common feed-forward speed reserve for the protocol 20 reference export.

All three arms follow the same rule. No trajectory or score from another
method is an input. Never modify a measured state or a feedback command.
"""
from copy import deepcopy
from time import perf_counter

import numpy as np

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import SPEED_LIMIT_MPS, reference_checks, valid_speed_policy
from .g4_attitude import AttitudeForecast, AttitudeSettings
from .g4_guarded_planning import forecast_speed
from .toppquad import author_solver

RESERVE_MPS = .03
INTERVALS_MS = (18, 21, 24)
TARGET_MPS = SPEED_LIMIT_MPS - RESERVE_MPS
MAX_STRETCHES = 4


class SpeedPreflightError(ValueError):
    def __init__(self, message, history):
        super().__init__(message)
        self.history = history


def verify_quadratic_clock(base, receipt):
    """Hold exported h fixed and check the original TOPPQuad feasibility set.

    The upstream dynamics leave yaw and final attitude free. Imposing G4's
    minimum-tilt quaternion and zero final phase rate can falsely reject it.
    """
    author, _, adapted = author_solver()
    import casadi as ca

    if adapted != receipt["solver_source_sha256"]:
        raise ValueError("TOPPQuad solver changed since the initial solve")
    path = decode_route(base)
    model = receipt["dynamics_model"]
    s = np.asarray(receipt["anchors"])
    fixed = np.maximum(0., receipt["h"]) / receipt["export_time_scale"]**2
    n = len(s)
    ds = np.diff(s)
    x, v, a = (path.sample(s, d)[:, [1, 0, 2]] for d in range(3))
    solver = author(x[[0, -1]], n=n, vmax=receipt["velocity_limit_mps"])
    solver.m = model["mass_kg"]
    solver.g = np.array([0., 0., model["nominal_gravity_mps2"]])
    solver.J = np.diag(model["inertia_diag_kgm2"])
    solver.F_thrust = np.asarray(model["thrust_allocation_flu"])
    solver.Trest = solver.m * solver.g[2] / 4.
    solver.Tmax = model["max_thrust_per_rotor_n"]
    solver.ms_traj_struct = dict(d_s=ds, x_dot=v, x_ddot=a)
    opt = ca.Opti()
    h, q, omega, thrust = opt.variable(n), opt.variable(4, n), opt.variable(3, n), opt.variable(4, n)
    opt.subject_to(h == ca.DM(fixed))
    solver.set_cons(opt, [h, q, omega, thrust])
    # Same two-sided acceleration check as the adapter. Time is already fixed.
    for end in (slice(0, -1), slice(1, None)):
        acceleration = a[end]*fixed[end, None] + .5*v[end]*(np.diff(fixed)/ds[0])[:, None]
        if np.max(np.linalg.norm(acceleration, axis=1)) > receipt["acceleration_limit_mps2"]+1e-8:
            raise ValueError("TOPPQuad acceleration rejected after common speed reserve")
    opt.set_initial(h, fixed)
    q0, w0 = np.array(receipt["q_wxyz"]).T, np.array(receipt["w_phase"]).T
    opt.set_initial(q, q0)
    opt.set_initial(omega, w0)
    opt.set_initial(thrust, np.asarray(receipt["motor_thrust_n"]).T)
    opt.minimize(ca.sumsqr(q - ca.DM(q0)) + ca.sumsqr(omega - ca.DM(w0)))
    opt.solver("ipopt", {"print_time": False}, {"print_level": 0, "sb": "yes", "max_iter": 500,
               "tol": 1e-8, "constr_viol_tol": 1e-8, "bound_relax_factor": 0., "mu_strategy": "adaptive"})
    sol = opt.solve()
    value, lower, upper = (np.asarray(sol.value(expr)) for expr in (opt.g, opt.lbg, opt.ubg))
    violation = float(max(0., np.max(lower-value), np.max(value-upper)))
    motors = sol.value(thrust).T
    if not np.isfinite(value).all() or violation > 1e-7 or np.max(abs(sol.value(h)-fixed)) > 1e-9:
        raise ValueError("Fixed exported TOPPQuad dynamics mismatch")
    return dict(passed=True, max_violation=violation, h=fixed.tolist(), q_wxyz=sol.value(q).T.tolist(),
                w_phase=sol.value(omega).T.tolist(), rotor_n=motors.tolist(),
                min_n=float(motors.min()), max_n=float(motors.max()))


def export_scaled(plan, base, scale):
    """Stretch the baseline or the quadratic clock without editing its path."""
    if not np.isfinite(scale) or scale <= 1. or "g4_joint" in plan:
        raise ValueError("Expected a positive stretch of a baseline or TOPPQuad clock")
    trial = deepcopy(plan)
    for piece in trial["timed_segments"]:
        piece["duration_s"] *= scale
    for event in trial["waypoint_times"]:
        event["arrival_time_s"] *= scale
        event["evaluation_time_s"] *= scale
        event["reference_speed_mps"] /= scale
    checks = reference_checks(decode_route(trial))
    if not checks["passed"]:
        raise ValueError("Reference rejected after common speed reserve")
    if "toppquad" in trial:
        receipt = trial["toppquad"]
        receipt["export_time_scale"] *= scale
        receipt["reference_checks"] = checks
        # Preserve upstream raw thrust and solve time. Verify the dynamics of
        # the exported, scaled clock at the same original phase nodes.
        receipt["speed_reserve_dynamics"] = verify_quadratic_clock(base, receipt)
    return trial


def apply_speed_reserve(plan, response, model, rescale, *, nominal=None):
    """Return the first safe export. Uniform scaling is followed by a fresh rollout."""
    start = perf_counter()
    rules = plan["route"]["small_field"]
    if not valid_speed_policy(rules):
        raise SpeedPreflightError("Missing or invalid speed policy", [])
    history = []
    scale = 1.
    try:
        forecasts = {ms: AttitudeForecast(response, model, AttitudeSettings(
            dt=.003*(ms//3), substeps=ms//3)) for ms in INTERVALS_MS}
        candidate = plan
        for step in range(MAX_STRETCHES+1):
            curve = decode_route(candidate)
            speeds = {}
            for ms, forecast in forecasts.items():
                if step == 0 and ms == 21 and nominal is not None:
                    peak = float(nominal)
                else:
                    _, state, _ = forecast.predict(curve, return_states=True)
                    peak = forecast_speed(state, rules)
                if not np.isfinite(peak) or peak < 0.:
                    raise ValueError("Invalid forecast speed")
                speeds[str(ms)] = peak
            worst = max(speeds.values())
            history.append(dict(scale=scale, duration_s=curve.duration_s, peaks_mps=speeds))
            if worst <= TARGET_MPS:
                guard = dict(scale=scale, reserve_mps=RESERVE_MPS, target_mps=TARGET_MPS,
                             worst_mps=worst, history=history, wall_s=perf_counter()-start)
                return dict(candidate, speed_reserve=guard)
            if step < MAX_STRETCHES:
                # Nonlinear closed-loop speed is not assumed to scale inversely.
                # The peak ratio is a proposal. Every export is checked anew.
                scale *= max(1.001, worst/TARGET_MPS)
                candidate = rescale(scale)
                if candidate["route"] != plan["route"] or candidate["baseline"] != plan["baseline"]:
                    raise ValueError("Speed reserve changed the path or task")
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        raise SpeedPreflightError(str(exc), history) from exc
    raise SpeedPreflightError("Forecast speed reserve unavailable after stretching", history)
