"""Timing decomposition and route-balanced prediction checks for G4 development."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from dual_target_control.route_curve import decode_route
from run_g3_retiming import provenance, read_json, write_json
from trajectory_research.g4_joint import from_plan
from trajectory_research.toppquad import NODE_COUNT
from verify_g4_joint import write_csv


def coarse_times(path, reference):
    plan = reference["plan"]
    anchors = np.linspace(0., path.duration_s, NODE_COUNT)
    if "g4_joint" not in plan and "toppquad" not in plan:
        t = anchors
    elif "toppquad" in plan:
        receipt = plan["toppquad"]
        if not np.array_equal(receipt["anchors"], anchors):
            raise ValueError("Original phase anchors differ")
        speed = np.sqrt(np.maximum(0., receipt["h"]))/receipt["export_time_scale"]
        t = np.r_[0., np.cumsum(2.*np.diff(anchors)/(speed[1:]+speed[:-1]))]
    else:
        clock = from_plan(plan)
        i = np.searchsorted(clock.phase, anchors)
        if not np.array_equal(clock.phase[i], anchors):
            raise ValueError("Missing phase anchors")
        t = clock.spline().x[i]
    curve = decode_route(plan)
    positions = curve.sample(np.minimum(t, curve.duration_s))
    if (abs(t[-1]-reference["duration_s"])>1e-7 or not np.all(np.diff(t)>0.)
            or np.max(abs(positions-path.sample(anchors)))>1e-7):
        raise ValueError("Reference duration or anchor geometry changed")
    return t


def components(t):
    return dict(launch_s=float(t[3]), central_s=float(t[-4]-t[3]), approach_s=float(t[-1]-t[-4]),
                reference_s=float(t[-1]))


def planned_rows(study):
    rows = []
    for route, row in study["routes"].items():
        if row["status"] != "ready":
            continue
        path = decode_route(row["base"])
        refs = row["references"]
        initial = path.sample(0.)
        travel = np.linalg.norm(path.sample(3.*path.duration_s/(NODE_COUNT-1))-initial)
        durations = {k: components(coarse_times(path, ref)) for k, ref in refs.items()}
        for label, ref in refs.items():
            pred = ref["predicted"]
            durations_for_arm = durations[label]
            deltas = {name.replace("_s", "_saved_ms"): 1000.*(base-durations_for_arm[name])
                      for name, base in durations["g2"].items()}
            if abs(deltas["reference_saved_ms"] - sum(deltas[k+"_saved_ms"] for k in
                   ("launch", "central", "approach"))) > 1e-5:
                raise ValueError("Clock time decomposition does not close")
            rows.append(dict(route=route, arm=label, selected=ref.get("selected"), fallback=ref.get("fallback"),
                             launch_displacement_m=float(travel), **durations_for_arm, **deltas,
                             predicted_confirm_s=pred["confirm_s"], predicted_p95_m=pred["p95_m"],
                             predicted_end_speed_mps=pred["terminal_speed_mps"],
                             predicted_rmse_m=pred["rmse_m"], predicted_peak_m=pred["peak_m"]))
    return rows


def balanced(rows, fields):
    by_route = defaultdict(list)
    for row in rows:
        by_route[row["route"]].append(row)
    return {field: median(median(x[field] for x in data) for data in by_route.values()) for field in fields} if rows else {}


def forecasts(study, report):
    rows = []
    for key, item in report["runs"].items():
        number, route, arm = key.split("/")
        if item.get("confirm_s") is None:
            continue
        ref = study["routes"][route]["references"][arm]
        p = ref["predicted"]
        dt = (item["confirm_s"]-p["confirm_s"])*1000.
        dy = (item["p95_m"]-p["p95_m"])*1000.
        rows.append(dict(route=route, arm=arm, round=int(number), confirm_error_ms=dt,
                         abs_confirm_error_ms=abs(dt), p95_error_mm=dy, abs_p95_error_mm=abs(dy),
                         under_20cm=item["p95_m"]<=.20, predicted_under_20cm=p["p95_m"]<=.20,
                         reexit=item["reexit"], prediction_reexit=p["reexit"],
                         first_10cm_s=item["first_10cm_s"], measured_confirm_s=item["confirm_s"],
                         measured_p95_m=item["p95_m"], start_to_confirm_wall_s=item["command_to_confirm_wall_s"],
                         confirm_minus_reference_s=item["confirm_s"]-ref["duration_s"]))
    return rows


def direction_check(contrast):
    summary = {}
    for key, threshold in (("earlier_ms", 20.), ("p95_reduction_pct", 1.)):
        rows = list(contrast["all"]["per_route"].values())
        strong = [r for r in rows if min(abs(r[key]), abs(r["predicted_"+key])) >= threshold-1e-7]
        summary[key] = dict(routes=len(rows), threshold=threshold, above_threshold=len(strong),
                            agree=sum(x[key]*x["predicted_"+key] > 0. for x in strong),
                            disagree=sum(x[key]*x["predicted_"+key] < 0. for x in strong))
    return summary


def analyze(folder, planned_only=False):
    study = read_json(folder/"design.json")
    if (study["task"] != "g4_refined" or (folder/"design.sha256").read_text("ascii")
            != provenance(folder/"design.json")["sha256"]):
        raise ValueError("Changed design")
    plan = planned_rows(study)
    ready = [item for item in study["routes"].values() if item["status"] == "ready"]
    summary = dict(design=provenance(folder/"design.json"), routes=len(study["routes"]), ready=len(ready),
                   planner_wall_s={k:v["planning_wall_s"] for k,v in study["routes"].items()},
                   selected={label:dict(Counter(r.get("selected") or label for r in plan if r["arm"]==label))
                             for label in study["arms"]}, arms={})
    for label in study["arms"]:
        selected = [r for r in plan if r["arm"] == label]
        fields = ("launch_displacement_m", "launch_s", "central_s", "approach_s", "reference_s",
                  "launch_saved_ms", "central_saved_ms", "approach_saved_ms", "reference_saved_ms")
        summary["arms"][label] = dict(planned=balanced(selected, fields))
    write_csv(folder/"phase_times.csv", plan)
    if not planned_only:
        report = read_json(folder/"verified.json")
        if report["design_sha256"] != summary["design"]["sha256"]:
            raise ValueError("Wrong comparison report")
        rows = forecasts(study, report)
        write_csv(folder/"prediction_errors.csv", rows)
        summary["verified"] = provenance(folder/"verified.json")
        summary["directions"] = {k:direction_check(c) for k, c in report["contrasts"].items()}
        for label in study["arms"]:
            data = [r for r in rows if r["arm"] == label]
            fields = ("confirm_error_ms", "abs_confirm_error_ms", "p95_error_mm", "abs_p95_error_mm",
                      "first_10cm_s", "measured_confirm_s", "measured_p95_m", "start_to_confirm_wall_s",
                      "confirm_minus_reference_s")
            summary["arms"][label].update(measured=balanced(data, fields), measured_runs=len(data),
                    over_20cm=sum(not x["under_20cm"] for x in data),
                    missed_over_20cm=sum(not x["under_20cm"] and x["predicted_under_20cm"] for x in data))
    summary["analyzer"] = provenance(Path(__file__).resolve())
    write_json(folder/("phase_summary.json" if planned_only else "diagnosis.json"), summary)
    print(summary["ready"], "/", summary["routes"], summary["arms"]["rapid"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--plans-only", action="store_true")
    args = parser.parse_args()
    analyze(args.folder.resolve(), args.plans_only)
