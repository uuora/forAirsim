"""Single-trajectory, offline ABC retiming for SmallField polynomial paths."""

import argparse
import json
from copy import copy
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks, valid_speed_policy
from trajectory_research.g4_ablation import safe
from trajectory_research.g4_braking import APPROACH_M, approach_peak
from trajectory_research.g4_guarded_planning import FieldConstrainedPlanning
from trajectory_research.g4_joint import Retiming, from_plan, stretch
from trajectory_research.g4_junctions import junctions
from trajectory_research.g4_locked import remaining_arc
from trajectory_research.g4_refined import subdivide
from trajectory_research.g4_terminal_gradient import terminal_gradient
from trajectory_research.refined_plan import RotorScreenError, refined_witness
from trajectory_research.settling import OBSERVATION, predict_settling
from trajectory_research.speed_reserve import apply_speed_reserve
from trajectory_research.time_sensitivity import _event_time, export_clock, verify_export
from trajectory_research.toppquad import retime_plan as original_retime_plan


DEFAULT_RESPONSE = Path(__file__).resolve().parents[1] / "configs/g4_response_speed20"
# The duration term is deliberately explicit.  The live runtime must follow the
# frozen reference until its end, so an earlier predicted settling event cannot
# by itself reduce task completion time.
CLEAN_PARAMETERS = dict(objective="duration_and_task_epigraph", initial_margin=.98,
                        trust=.12, error_weight=.25, duration_weight=.65, task_weight=.35,
                        braking_distance_m=APPROACH_M, braking_weight=.5)


class NoJointSolution(ValueError):
    def __init__(self, search_log):
        super().__init__("G4 未找到通过执行预检的联合轨迹")
        self.search_log = search_log


def _has_comparison_metrics(reference):
    pred = reference.get("predicted") or {}
    return all(isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)
               for value in (reference.get("duration_s"), pred.get("confirm_s"), pred.get("p95_m")))


def _passes_preflight(reference):
    return (_has_comparison_metrics(reference) and reference["checks"]["passed"]
            and reference.get("forecast_speed_passed", True) and safe(reference))


def _direction(gradient):
    values = np.asarray(gradient["interval_gradient"], dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Invalid interval gradient")
    return values / max(float(np.max(np.abs(values))), 1e-9)


def _task_key(reference):
    """Rank feasible references by the time the live runtime actually waits for."""
    predicted = reference["predicted"]
    duration = float(reference["duration_s"])
    confirm = float(predicted["confirm_s"])
    return max(duration, confirm), duration, confirm, float(predicted["p95_m"])


def _joint_time_price(terminal_gradient, *, duration_weight, terminal_weight):
    """Combine direct duration pressure with terminal-settling sensitivity."""
    terminal = _direction(terminal_gradient)
    if not np.isfinite(terminal).all():
        terminal = np.zeros_like(terminal)
    weights = duration_weight * np.ones_like(terminal) + terminal_weight * terminal
    return weights, terminal


def _secondary_direction(error, *time_directions):
    """Project B off the two time gradients and the local brake exchange."""
    projected = np.array(error, dtype=float, copy=True)
    basis = []
    for direction in time_directions:
        u = np.array(direction, dtype=float, copy=True)
        for q in basis:
            u -= q * (u @ q)
        length = np.linalg.norm(u)
        if length > 1e-9:
            u /= length
            projected -= u * (projected @ u)
            basis.append(u)
    return projected / max(1., float(np.max(np.abs(projected))))


def _brake_exchange(seed, remaining, waypoint, peak):
    """Exchange equal amounts of time before and after the last approach peak."""
    if peak is None:
        return None
    tail = ((remaining[:-1] <= CLEAN_PARAMETERS["braking_distance_m"])
            & (seed.phase[:-1] >= waypoint))
    split = float(seed.spline()(peak["time_s"]))
    early = tail & (seed.phase[1:] <= split)
    late = tail & (seed.phase[1:] > split)
    if not early.any() or not late.any():
        return None
    return early / early.sum() - late / late.sum(), split


class _JointPlanning(FieldConstrainedPlanning):
    def __init__(self, parent, response):
        super().__init__(parent, response, 0., solver_options=dict(
            splits=8, end_splits=5, launch_jerk=None, decel=None, pulse_penalty=.00045))

    def reference(self, label, clock):
        duration = float(clock.intervals.sum())
        for scale in (1., 1.05, 1.12, 1.22, 1.36):
            trial = clock if scale == 1. else stretch(clock, duration * scale)
            try:
                ref = self._export_candidate(trial)
            except RotorScreenError:
                if scale == 1.36:
                    raise
                continue
            self.log[-1].update(rotor_time_scale=scale, duration_s=ref["duration_s"])
            return ref

    def _export_candidate(self, clock):
        plan, checks = verify_export(self.base, self.path, clock, "improved_toppquad", return_checks=True)
        curve = decode_route(plan)
        spline = clock.spline()
        # The historical witness expects an event at each geometric knot.
        # Give it knot events for the audit only. The flight plan keeps its mission waypoints.
        audit_curve = copy(curve)
        audit_curve.waypoint_times = [
            {"arrival_time_s": _event_time(spline, at)} for at in self.path.ends
        ]
        witness = refined_witness(self.path, clock, self.model, audit_curve, edge_limits={})
        joins = witness["junctions"]
        joins["geometric_knots"] = joins.pop("waypoints")
        joins["max_geometric_knot_jump_rad_s"] = joins.pop("max_waypoint_jump_rad_s")
        for row in joins["geometric_knots"]:
            row["knot"] = row.pop("waypoint")
        timing = plan.pop("g4_b")
        plan["g4_joint"] = dict(timing, **witness, boundary_rates=list(clock.boundary_rates),
                                rotor_thrust_recomputed=True)
        ref = self.reforecast(dict(plan=plan, duration_s=curve.duration_s, checks=checks,
                                   predicted=predict_settling(self.response, curve, verify=True)))
        self.log[-1]["field"] = ref["field"]
        if "forecast_peak_speed_mps" in ref:
            self.log[-1].update(forecast_peak_speed_mps=ref["forecast_peak_speed_mps"],
                                forecast_speed_passed=ref["forecast_speed_passed"])
        # For the clean entry the common reserve check can still stretch the
        # candidate. Its final speed must pass the full preflight below.
        if not getattr(self, "common_speed_reserve", False) and not _passes_preflight(ref):
            raise ValueError("Exported candidate did not pass reference, field or tracking checks")
        return ref

    def initial_reference(self, original):
        coarse = Retiming(self.base, original, self.response)
        for margin in (.995, .98, .96):
            clock = coarse.solve("a", "a", coarse.start, margin=margin)
            if clock is None:
                continue
            try:
                verify_export(self.base, self.path, clock, "initial_clock")
            except ValueError:
                continue
            seed = subdivide(clock, self.solver.phase)
            for refined_margin in (.998, .995, .988):
                ref = self.trial("initial_clock", seed, margin=refined_margin, trust=0.)
                if ref is not None:
                    return ref
        return None

    def search(self, initial):
        def rank(ref):
            return _task_key(ref)

        current = initial
        selected = "initial_clock"
        for step, trust in enumerate((.08, .16, .30, .12), 1):
            label = f"joint_{step}"
            clock = from_plan(current["plan"])
            try:
                settling = terminal_gradient(self.forecast, self.path, clock)
                primary, terminal = _joint_time_price(
                    settling, duration_weight=CLEAN_PARAMETERS["duration_weight"],
                    terminal_weight=CLEAN_PARAMETERS["task_weight"])
            except ValueError as exc:
                # The stable crossing is not always differentiable. Use
                # d(sum(dt))/d(dt) to propose a clock, then rank by actual forecast.
                self.log.append(dict(label=label, clock_gradient_reason=str(exc)))
                terminal = np.zeros_like(clock.intervals)
                primary = np.ones_like(clock.intervals)
            if not np.any(primary):
                primary = np.ones_like(clock.intervals)
            try:
                secondary = _direction(self.forecast.gradient(self.path, clock))
            except ValueError as exc:
                self.log.append(dict(label=label, error_gradient_reason=str(exc)))
                secondary = np.zeros_like(primary)
            # Project the error sensitivity off the local time gradient.
            # Its contribution to the linear model is then orthogonal to time.
            secondary -= primary * (np.dot(primary, secondary) / np.dot(primary, primary))
            weights = primary + CLEAN_PARAMETERS["error_weight"] * secondary / max(
                1., float(np.max(np.abs(secondary))))
            ref = self.trial(label, clock, weights=weights, trust=trust)
            if ref is None:
                continue
            if not _passes_preflight(ref):
                self.log[-1]["rejected"] = "Failed final reference or prediction checks"
                continue
            candidate_rank = rank(ref)
            if candidate_rank < rank(current):
                current, selected = ref, label
        return dict(current, selected_clock=selected)


def _validate_base_path(base_plan, model):
    path = decode_route(base_plan)
    if any(len(piece.coefficients) > 8 for piece in path.segments):
        raise ValueError("改进 TOPPQuad 的基础分段多项式最高为七次")
    if not np.allclose([path.sample([0., path.duration_s], d) for d in (1, 2)],
                       0., rtol=0., atol=1e-8):
        raise ValueError("基础路径的起终点速度和加速度应为零")
    junctions(path, model["nominal_gravity_mps2"])


def retime_plan(base_plan, model, *, response=None):
    """Return one executable-format reference, as the original retime_plan does.

    Supports C2, rest-to-rest SmallField polynomial paths through degree seven.
    A calibrated ClosedLoop response can override the frozen project response.
    The returned plan records model predictions. Raises if no joint solution is executable.
    """
    start = perf_counter()
    _validate_base_path(base_plan, model)
    if response is None:
        from run_g4_b import load_model

        response = load_model(DEFAULT_RESPONSE)
    original = original_retime_plan(base_plan, model)
    return _improve_reference(base_plan, original, model, response, start)


def clean_retime_plan(base_plan, model, *, response=None):
    """Produce one ready-to-run G4 reference with one optimization pass.

    This is the direct-use entry point. It keeps the mathematical ABC update,
    then performs one export and one execution preflight. Historical campaign
    search and fallback bookkeeping stay in the batch runners.
    """
    start = perf_counter()
    if not valid_speed_policy(base_plan["route"]["small_field"]):
        raise ValueError("Rebuild the base path with the current SmallField speed policy")
    _validate_base_path(base_plan, model)
    if response is None:
        from run_g4_b import load_model
        response = load_model(DEFAULT_RESPONSE)
    original = original_retime_plan(base_plan, model)
    planner = _JointPlanning(dict(base=base_plan, dynamics_model=model), response)
    coarse = Retiming(base_plan, original, response)
    clock = coarse.solve("a", "a", coarse.start, margin=CLEAN_PARAMETERS["initial_margin"])
    if clock is None:
        raise NoJointSolution(coarse.log)
    seed = subdivide(clock, planner.solver.phase)
    planner.log.extend(coarse.log)
    gradient = dict(label="abc_gradient", terminal_source="settling_event",
                    seed_duration_s=float(seed.intervals.sum()))
    planner.log.append(gradient)
    duration = np.ones_like(seed.intervals)
    # Duration + task_weight * max(0, local_confirm - duration).
    # The local crossing retains physical units, including both boundary rates.
    task_weight = CLEAN_PARAMETERS["task_weight"]
    primary = (CLEAN_PARAMETERS["duration_weight"] + task_weight)*duration
    brake = np.zeros_like(duration)
    try:
        settling = terminal_gradient(planner.forecast, planner.path, seed)
        terminal = _direction(settling)
        if np.linalg.norm(terminal) < 1e-8:
            raise ValueError("Zero terminal sensitivity")
    except ValueError as exc:
        gradient.update(terminal_source="reference_duration", terminal_reason=str(exc))
        terminal = np.zeros_like(seed.intervals)
    else:
        confirm = settling["crossing_s"] + OBSERVATION["hold_ns"]*1e-9
        planner.solver.price_confirmation_delay(
            seed, confirm, settling["interval_gradient"], settling["boundary_gradient"], task_weight)
        gradient.update(active=settling["active"], crossing_s=settling["crossing_s"],
                        local_confirm_s=confirm, seed_confirm_s=settling["predicted"]["confirm_s"],
                        interval_gradient=settling["interval_gradient"],
                        boundary_gradient=settling["boundary_gradient"])
    # An equal-time exchange across the last approach speed peak advances or
    # delays the local braking transition. Price it with the same C adjoint.
    before = approach_peak(decode_route(export_clock(base_plan, planner.path, seed, "braking_seed")))
    left = remaining_arc(planner.path, seed)
    events = base_plan["waypoint_times"]
    waypoint = events[-2]["arrival_time_s"] if len(events) > 1 else 0.
    move = _brake_exchange(seed, left, waypoint, before)
    if move is not None and gradient["terminal_source"] == "settling_event":
        exchange, split = move
        price = task_weight * float(terminal @ exchange)
        brake = CLEAN_PARAMETERS["braking_weight"] * price * exchange / (exchange @ exchange)
        gradient.update(braking_exchange_price=price, braking_split_phase=split)
    else:
        gradient["braking_skip"] = ("no interior approach peak" if move is None
                                     else "no terminal sensitivity")
    gradient["braking_before"] = before
    try:
        error = planner.forecast.gradient(planner.path, seed)
        secondary = _secondary_direction(_direction(error), duration, terminal, brake)
        gradient.update(error_loss_m=error["loss_m"], error_projection_norm=float(np.linalg.norm(secondary)),
                        error_projection_dot=[float(secondary @ u) for u in (duration, terminal, brake)])
    except ValueError as exc:
        gradient["error_gradient_reason"] = str(exc)
        secondary = np.zeros_like(primary)
    weights = primary + brake + CLEAN_PARAMETERS["error_weight"] * secondary
    planner.common_speed_reserve = True
    candidate = planner.trial("g4_clean", seed, weights=weights, trust=CLEAN_PARAMETERS["trust"])
    if candidate is None:
        raise NoJointSolution(planner.log)
    unscaled = from_plan(candidate["plan"])

    def rescale(scale):
        nonlocal candidate
        clock = stretch(unscaled, unscaled.intervals.sum()*scale)
        candidate = planner._export_candidate(clock)
        return candidate["plan"]

    guarded = apply_speed_reserve(candidate["plan"], response, model, rescale,
                                  nominal=candidate["forecast_peak_speed_mps"])
    candidate["plan"] = guarded
    planner.log[-1].update(speed_reserve_scale=guarded["speed_reserve"]["scale"],
                           duration_s=candidate["duration_s"], predicted=candidate["predicted"])
    if not _passes_preflight(candidate):
        planner.log[-1]["rejected"] = "Exported candidate failed reference, field or tracking checks"
        raise NoJointSolution(planner.log)
    gradient["braking_after"] = approach_peak(decode_route(candidate["plan"]))
    if "local_confirm_s" in gradient:
        final = from_plan(candidate["plan"])
        gradient["linearized_final_confirm_s"] = float(
            gradient["local_confirm_s"] + (final.intervals-seed.intervals) @ gradient["interval_gradient"]
            + np.subtract(final.boundary_rates, seed.boundary_rates) @ gradient["boundary_gradient"])
    baseline_curve = decode_route(original)
    return dict(candidate["plan"], improved_toppquad=dict(
        status="executable_joint_solution", selected_clock="g4_clean",
        baseline=planner.forecast.predict(baseline_curve),
        baseline_reference_s=baseline_curve.duration_s,
        initial_toppquad_wall_s=original["toppquad"]["planning_wall_s"],
        predicted=candidate["predicted"], reference_s=candidate["duration_s"],
        forecast_peak_speed_mps=candidate["forecast_peak_speed_mps"],
        field=candidate["field"], planning_wall_s=perf_counter()-start,
        parameters=CLEAN_PARAMETERS, task_key=list(_task_key(candidate)),
        terminal_price=terminal.tolist(), search=planner.log))


def _improve_reference(base_plan, original, model, response, start):
    planner = _JointPlanning(dict(base=base_plan, dynamics_model=model), response)
    curve = decode_route(original)
    baseline = planner.reforecast(dict(
        plan=original, duration_s=curve.duration_s, checks=reference_checks(curve),
        predicted=predict_settling(response, curve, verify=True)))
    selected = None
    initial = planner.initial_reference(original)
    if initial is not None and _passes_preflight(initial):
        selected = planner.search(initial)
    else:
        planner.log.append(dict(label="initial_clock", rejected="No usable initial reference"))
    if selected is None:
        raise NoJointSolution(planner.log)
    result = selected
    return dict(result["plan"], improved_toppquad=dict(
        status="executable_joint_solution",
        selected_clock=result["selected_clock"],
        baseline=baseline["predicted"], predicted=result["predicted"],
        baseline_reference_s=baseline["duration_s"], reference_s=result["duration_s"],
        field=result["field"], planning_wall_s=perf_counter() - start, search=planner.log))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_plan", type=Path, help="SmallField piecewise polynomial base plan JSON")
    parser.add_argument("model", type=Path, help="TOPPQuad dynamics model JSON")
    parser.add_argument("output", type=Path, help="Path for the one retimed plan JSON")
    args = parser.parse_args()
    base = json.loads(args.base_plan.read_text(encoding="utf-8-sig"))
    model = json.loads(args.model.read_text(encoding="utf-8-sig"))
    plan = clean_retime_plan(base, model)
    payload = json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(plan["improved_toppquad"]["status"])


if __name__ == "__main__":
    main()
