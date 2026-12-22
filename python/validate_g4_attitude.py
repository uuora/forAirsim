"""Audit off-policy attitude-model forecasts. Existing flight controls and scores are read only."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import median

import numpy as np

from dual_target_control.route_curve import decode_route
from run_g3_retiming import ROOT, provenance, read_json, write_json
from run_g4_b import load_model
from run_g4_c import B_FOLDER
from run_g4_refined import PILOT
from trajectory_research.g4_attitude import AttitudeForecast, AttitudeSettings
from verify_g4_joint import write_csv

SOURCES = [Path(__file__).resolve(), ROOT/"python/trajectory_research/g4_attitude.py",
           ROOT/"python/trajectory_research/refined_adjoint.py", B_FOLDER/"response.json"]


def freeze(folder, output):
    plan = read_json(folder/"design.json")
    source = provenance(folder/"design.json")
    if source["sha256"] != (folder/"design.sha256").read_text("ascii"):
        raise ValueError("Changed frozen plan")
    model = load_model(B_FOLDER)
    config = AttitudeSettings()
    saved = dict(design=source, settings=asdict(config), sources=[provenance(p) for p in SOURCES],
                 pilot_routes=list(PILOT), predictions={}, label="post-pilot diagnostic only")
    output.mkdir(parents=True, exist_ok=False)
    for item in SOURCES:
        (output/item.name).write_bytes(item.read_bytes())
    for route, task in plan["routes"].items():
        if task["status"] != "ready":
            continue
        plant = AttitudeForecast(model, task["dynamics_model"], config)
        refs = task["references"]
        saved["predictions"][route] = {k: plant.predict(decode_route(v["plan"])) for k, v in refs.items()}
        print(route, "forecasted", len(refs), "references", flush=True)
    write_json(output/"forecasts.json", saved)
    (output/"forecasts.sha256").write_text(provenance(output/"forecasts.json")["sha256"], encoding="ascii")


def summary(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["route"]].append(r)
    answer = dict(runs=len(rows), routes=len(grouped))
    if not rows:
        return answer
    for k in ("translation", "attitude"):
        errors = {}
        for field in ("p95_abs_error_mm", "p95_error_mm", "confirm_abs_error_ms", "confirm_error_ms"):
            values = [[r[k+"_"+field] for r in block if r[k+"_"+field] is not None] for block in grouped.values()]
            observed = [median(v) for v in values if v]
            errors[field] = median(observed) if observed else None
        comparison = Counter(x[k+"_decision"] for x in rows)
        answer[k] = dict(**errors, threshold_counts=dict(comparison),
                         unconfirmed=sum(r[k+"_confirm_abs_error_ms"] is None for r in rows))
    return answer


def audit(folder, output):
    report = read_json(folder/"verified.json")
    design = read_json(folder/"design.json")
    forecasts = read_json(output/"forecasts.json")
    if (forecasts["design"] != provenance(folder/"design.json")
            or forecasts["design"]["sha256"] != report["design_sha256"]
            or provenance(output/"forecasts.json")["sha256"] != (output/"forecasts.sha256").read_text("ascii")):
        raise ValueError("Inconsistent forecast and batch hashes")
    for item in forecasts["sources"]:
        if provenance(output/Path(item["path"]).name)["sha256"] != item["sha256"]:
            raise ValueError("Changed forecast source snapshot")
    threshold = design["quality"]["absolute_p95_m"]
    rows = []
    for key, truth in report["runs"].items():
        number, route, arm = key.split("/")
        if not truth["observed"] or truth["confirm_s"] is None:
            continue
        row = dict(route=route, arm=arm, round=int(number), pilot=route in forecasts["pilot_routes"],
                   p95_m=truth["p95_m"], confirm_s=truth["confirm_s"])
        before = design["routes"][route]["references"][arm]["predicted"]
        after = forecasts["predictions"][route][arm]
        for label, pred in (("translation", before), ("attitude", after)):
            delta = 1e3*(pred["p95_m"]-truth["p95_m"])
            dt = 1e3*(pred["confirm_s"]-truth["confirm_s"]) if pred["confirm_s"] is not None else None
            predicted = pred["p95_m"] <= threshold
            ok = truth["p95_m"] <= threshold
            status = ("correct_pass" if ok else "false_pass") if predicted else (
                      "false_rejection" if ok else "correct_rejection")
            row.update({label+"_"+k:v for k,v in dict(p95_error_mm=delta, p95_abs_error_mm=abs(delta),
                        confirm_error_ms=dt, confirm_abs_error_ms=abs(dt) if dt is not None else None,
                        decision=status, predicted_p95_m=pred["p95_m"]).items()})
        rows.append(row)
    result = dict(all=summary(rows), pilot=summary([r for r in rows if r["pilot"]]),
                  other=summary([r for r in rows if not r["pilot"]]),
                  report=provenance(folder/"verified.json"), forecast=provenance(output/"forecasts.json"),
                  registered_properties="both time and P95, medians within route then across routes",
                  note="The cutoff here applies only to the individual absolute P95, not paired quality.",
                  verifier=provenance(Path(__file__).resolve()))
    write_json(output/"comparison.json", result)
    write_csv(output/"errors.csv", rows)
    print(result["other"] if result["other"]["routes"] else result["all"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "audit"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (freeze if args.action == "freeze" else audit)(args.folder.resolve(), args.output.resolve())
