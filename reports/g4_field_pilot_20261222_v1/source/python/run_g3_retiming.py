"""Evaluate a tracking-aware G3 clock offline using archived SmallField flights."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from dual_target_control.route_curve import decode_route
from trajectory_research.baselines import METHODS
from trajectory_research.g3_retiming import (
    PathClock,
    columns,
    optimize,
    path_measurements,
    predict,
    time_grid,
    tracking_metrics,
    train_response,
    uniform_and_threshold,
)


ROOT = Path(__file__).resolve().parents[1]
BATCH_ID = "small_field_30_routes_no_thrust_step_20261214"
BATCH = ROOT / "reports" / BATCH_ID
PILOT = ROOT / "reports/small_field_g3_pilot_20261216"
PILOT_ROUTES = ("random-3via-02", "random-3via-07", "random-3via-10")
PILOT_METHOD = "spatial-quintic-ph"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def provenance(path):
    return dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_flight(path, curve):
    fields = ("t_s", "px", "py", "pz", "vx", "vy", "vz")
    data = np.genfromtxt(path, delimiter=",", names=True, usecols=fields, encoding="utf-8-sig")
    raw_time = data["t_s"]
    if (raw_time[0] != 0. or raw_time[-1] < curve.duration_s or np.any(np.diff(raw_time) <= 0.)
            or not all(np.isfinite(data[field]).all() for field in fields)):
        raise ValueError(f"Incomplete telemetry: {path}")
    time = time_grid(curve.duration_s)
    ref_p = curve.sample(time)
    ref_v = curve.sample(time, 1)
    ref_a = curve.sample(time, 2)
    actual_p = columns(np.column_stack([data[key] for key in fields[1:4]]), time, raw_time)
    actual_v = columns(np.column_stack([data[key] for key in fields[4:7]]), time, raw_time)
    return time, ref_v, ref_a, actual_p - ref_p, actual_v - ref_v


def validation_row(coefficients, path, curve, turn_times, tangent, **labels):
    time, ref_v, ref_a, ep, ev = read_flight(path, curve)
    pred_p, pred_v = predict(coefficients, ref_v, ref_a)
    return dict(source=provenance(path), measured=tracking_metrics(ep, ev, time, turn_times, tangent),
                predicted=tracking_metrics(pred_p, pred_v, time, turn_times, tangent), **labels)


def ranking(rows, first, second):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["route"], row["method"]][row["timing"]] = row
    pairs = [(item[first], item[second]) for item in groups.values() if {first, second} <= item.keys()]
    return {
        key: dict(pairs=len(pairs),
                  same_direction=int(sum(
                      np.sign(a["measured"][key] - b["measured"][key])
                      == np.sign(a["predicted"][key] - b["predicted"][key])
                      for a, b in pairs)),
                  measurement_mae_m_or_mps=(float(np.mean([abs(r["measured"][key] - r["predicted"][key])
                                                           for pair in pairs for r in pair]))
                                            if pairs else None))
        for key in ("turn_rmse_m", "terminal_error_m", "terminal_speed_mps")
    }


def execute(folder):
    catalog_path = ROOT / "outputs" / BATCH_ID / "逐次实验.csv"
    plans = {}
    training = []
    validation = []
    sources = []

    def route_plans(route):
        if route not in plans:
            source = BATCH / route / "plans.json"
            plans[route] = read_json(source)
            sources.append(provenance(source))
        return plans[route]

    with catalog_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["结果"] != "通过":
                continue
            route = row["航线"]
            method = next(key for key in METHODS if METHODS[key] == row["基线"])
            timing = {"普通计时": "ordinary", "TOPPQuad": "g2"}[row["计时"]]
            records = route_plans(route)[method]
            plan = records["baseline" if timing == "ordinary" else "toppquad"]["plan"]
            log = Path(row["逐帧 CSV 路径"])
            if route.endswith(("-02", "-07", "-10")):
                validation.append((route, method, timing, log, plan))
            else:
                training.append((log, plan))
    coefficients = train_response(read_flight(log, decode_route(plan)) for log, plan in training)
    archive_rows = []
    turn_definitions = {}
    for route, method, timing, log, plan in validation:
        # A paired clock comparison uses the same physical path samples.
        entry = route_plans(route)[method]
        if not entry["toppquad"].get("plan"):
            continue
        if (route, method) not in turn_definitions:
            curve, uniform, _, load = uniform_and_threshold(entry["baseline"]["plan"], entry["toppquad"]["plan"])
            _, _, turn_phase, tangent, _, _ = path_measurements(curve, uniform.anchors, load)
            turn_definitions[route, method] = turn_phase, tangent
        turn_phase, tangent = turn_definitions[route, method]
        if timing == "ordinary":
            turn_times = turn_phase
        else:
            receipt = plan["toppquad"]
            clock = PathClock(np.asarray(receipt["anchors"]),
                              np.asarray(receipt["h"]) / receipt["export_time_scale"]**2)
            turn_times = clock.time_at(turn_phase)
        archive_rows.append(validation_row(coefficients, log, decode_route(plan), turn_times, tangent,
                                           route=route, method=method, timing=timing))

    pilot_rows = []
    cases = []
    for route in PILOT_ROUTES:
        original = route_plans(route)[PILOT_METHOD]
        base = original["baseline"]["plan"]
        curve = decode_route(base)
        pilot_folder = PILOT if route == PILOT_ROUTES[-1] else PILOT / route
        references_path = pilot_folder / "references.json"
        campaign_path = pilot_folder / "campaign.json"
        sources.extend(map(provenance, (references_path, campaign_path)))
        reference = read_json(references_path)
        results = read_json(campaign_path)["results"]
        _, _, turn_phase, tangent, _, _ = path_measurements(
            curve, reference["groups"]["g2"]["clock"]["anchors"], reference["g2_normal_mps2"])
        for timing in ("uniform", "local"):
            group = reference["groups"][timing]
            clock = PathClock(np.asarray(group["clock"]["anchors"]), np.asarray(group["clock"]["rates"])**2)
            result = results[timing][-1]
            if not result["audit"]["passed"]:
                raise ValueError(f"Invalid pilot input {route}/{timing}")
            pilot_rows.append(validation_row(coefficients, Path(result["run"]) / "states.csv",
                                             decode_route(group["plan"]), clock.time_at(turn_phase), tangent,
                                             route=route, method=PILOT_METHOD, timing=timing))
        for method in METHODS:
            original = route_plans(route)[method]
            payload = optimize(original["baseline"]["plan"], original["toppquad"]["plan"], coefficients)
            target = folder / route / f"{method}.json"
            target.parent.mkdir(exist_ok=True)
            write_json(target, payload)
            for timing, candidate in payload["references"].items():
                cases.append(dict(route=route, method=method, timing=timing,
                                  duration_s=candidate["clock"]["duration_s"],
                                  **candidate["metrics"], turn_metric=payload["turn_metric"],
                                  sampled_feasible=payload["sampled_feasible"],
                                  continuous_precheck=candidate["checks"]["passed"]))
            print(f"{route} {method} {payload['sampled_feasible']}/{payload['candidates']}", flush=True)
    with (folder / "predicted.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    archive = ranking(archive_rows, "ordinary", "g2")
    pilot = ranking(pilot_rows, "uniform", "local")
    report = dict(training_flights=len(training), training_sources=[provenance(path) for path, _ in training],
                  validation_route_suffixes=["-02", "-07", "-10"], training_batch="before_start_heading_alignment",
                  pilot_batch="with_start_heading_alignment", archive_ranking=archive, pilot_ranking=pilot,
                  archive_validation=archive_rows, pilot_validation=pilot_rows,
                  coefficients=coefficients.tolist(), sources=[provenance(catalog_path), *sources],
                  optimizer_sources=[provenance(Path(__file__).resolve()),
                                     provenance(ROOT / "python/trajectory_research/g3_retiming.py")],
                  airsim_new_calls=0, rotor_thrust_recomputed=False)
    write_json(folder / "validation.json", report)
    print(json.dumps(dict(archive=archive, pilot=pilot), indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new directory for reproducible results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    execute(args.output)

