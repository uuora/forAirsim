"""Single-trajectory, offline ABC retiming for SmallField polynomial paths."""

import argparse
import json
from copy import copy
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from trajectory_research.g4_ablation import safe
from trajectory_research.g4_guarded_planning import FieldConstrainedPlanning
from trajectory_research.g4_joint import QUALITY, Retiming, from_plan
from trajectory_research.g4_junctions import junctions
from trajectory_research.g4_refined import subdivide
from trajectory_research.g4_terminal_gradient import terminal_gradient
from trajectory_research.refined_plan import refined_witness
from trajectory_research.settling import predict_settling
from trajectory_research.time_sensitivity import _event_time, verify_export
from trajectory_research.toppquad import retime_plan as original_retime_plan


DEFAULT_RESPONSE = Path(__file__).resolve().parents[1] / "reports/g4_b_20261217"
TIME_TOLERANCE_S = 1e-7


def _has_comparison_metrics(reference):
    pred = reference["predicted"]
    return all(value is not None and isfinite(value)
               for value in (reference["duration_s"], pred["confirm_s"], pred["p95_m"]))


def _passes_preflight(reference):
    return (_has_comparison_metrics(reference) and reference["checks"]["passed"]
            and safe(reference))


def _direction(gradient):
    values = np.asarray(gradient["interval_gradient"], dtype=float)
    return values / max(float(np.max(np.abs(values))), 1e-9)


class _JointPlanning(FieldConstrainedPlanning):
    def reference(self, label, clock):
        plan = verify_export(self.base, self.path, clock, "improved_toppquad")
        curve = decode_route(plan)
        spline = clock.spline()
        # The historical witness expects an event at each geometric knot.
        # Give it knot events for the audit only. The flight plan keeps its mission waypoints.
        audit_curve = copy(curve)
        audit_curve.waypoint_times = [
            {"arrival_time_s": _event_time(spline, at)} for at in self.path.ends
        ]
        witness = refined_witness(self.path, clock, self.model, audit_curve)
        joins = witness["junctions"]
        joins["geometric_knots"] = joins.pop("waypoints")
        joins["max_geometric_knot_jump_rad_s"] = joins.pop("max_waypoint_jump_rad_s")
        for row in joins["geometric_knots"]:
            row["knot"] = row.pop("waypoint")
        timing = plan.pop("g4_b")
        plan["g4_joint"] = dict(timing, **witness, boundary_rates=list(clock.boundary_rates),
                                rotor_thrust_recomputed=True)
        ref = self.reforecast(dict(plan=plan, duration_s=curve.duration_s,
                                   checks=reference_checks(curve),
                                   predicted=predict_settling(self.response, curve, verify=True)))
        self.log[-1]["field"] = ref["field"]
        if not _passes_preflight(ref):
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
            break
        return None

    def search(self, baseline, initial):
        cutoff = min(QUALITY["absolute_p95_m"], baseline["predicted"]["p95_m"])
        cap = baseline["duration_s"]

        def rank(ref):
            pred = ref["predicted"]
            return (max(0., pred["p95_m"] - cutoff), pred["confirm_s"], pred["p95_m"])

        best = None
        current = initial
        for step, (error_weight, trust) in enumerate(((.6, .08), (1.2, .16), (2.4, .30), (.4, .12)), 1):
            label = f"joint_{step}"
            clock = from_plan(current["plan"])
            try:
                error = self.forecast.gradient(self.path, clock)
                settling = terminal_gradient(self.forecast, self.path, clock)
            except ValueError as exc:
                self.log.append(dict(label=label, rejected=str(exc)))
                break
            # Both sensitivities act on the same full clock, including the approach.
            weights = _direction(settling) + error_weight * _direction(error)
            ref = self.trial(label, clock, weights=weights, total=cap, trust=trust)
            if ref is None:
                continue
            if not _passes_preflight(ref):
                self.log[-1]["rejected"] = "Failed final reference or prediction checks"
                continue
            if ref["duration_s"] > cap + TIME_TOLERANCE_S:
                self.log[-1]["rejected"] = "Reference duration exceeded TOPPQuad"
                continue
            candidate_rank = rank(ref)
            if candidate_rank < rank(current) or current["duration_s"] > cap + TIME_TOLERANCE_S:
                current = ref
            if candidate_rank[0] > 0.:
                self.log[-1]["rejected"] = "Predicted P95 exceeded the acceptance threshold"
            elif ref["predicted"]["confirm_s"] >= baseline["predicted"]["confirm_s"] - 1e-9:
                self.log[-1]["rejected"] = "No predicted settling time gain over TOPPQuad"
            elif best is None or candidate_rank < rank(best):
                best = ref
        return best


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
    The returned plan records model predictions and an explicit fallback status.
    """
    start = perf_counter()
    _validate_base_path(base_plan, model)
    if response is None:
        from run_g4_b import load_model

        response = load_model(DEFAULT_RESPONSE)
    original = original_retime_plan(base_plan, model)
    return _improve_reference(base_plan, original, model, response, start)


def _improve_reference(base_plan, original, model, response, start):
    planner = _JointPlanning(dict(base=base_plan, dynamics_model=model), response, 0.)
    curve = decode_route(original)
    baseline = planner.reforecast(dict(
        plan=original, duration_s=curve.duration_s, checks=reference_checks(curve),
        predicted=predict_settling(response, curve, verify=True)))
    selected = None
    if _has_comparison_metrics(baseline):
        initial = planner.initial_reference(original)
        if initial is not None and _passes_preflight(initial):
            selected = planner.search(baseline, initial)
        else:
            planner.log.append(dict(label="initial_clock", rejected="No usable initial reference"))
    if selected is None and not _passes_preflight(baseline):
        raise ValueError("改进 TOPPQuad 未找到达标轨迹，原版参考也未通过执行预检")
    result = baseline if selected is None else selected
    return dict(result["plan"], improved_toppquad=dict(
        status="baseline_fallback" if selected is None else "predicted_improvement",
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
    plan = retime_plan(base, model)
    payload = json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(plan["improved_toppquad"]["status"])


if __name__ == "__main__":
    main()
