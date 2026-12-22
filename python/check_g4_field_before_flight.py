"""Check a frozen attitude design without launching UE, reading flight results or changing its schedule.

Exit code 0 means no requested trajectory was flagged at the forecast ticks, 2
means at least one was flagged. A flag is an advisory to review or reject before
a future experiment. This command does not start, stop or reschedule any flight.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from trajectory_research.g4_field_guard import clearances, field_guard, forecast_clearances


def screen_reference(model, ref, curve, reserve):
    from dual_target_control.small_field import reference_checks
    checks = reference_checks(curve)
    if not checks["passed"] or checks != ref["checks"]:
        raise ValueError("Changed reference or failed original preflight")
    extent = clearances(checks["min_position_zup_m"],checks["max_position_zup_m"])
    predicted = forecast_clearances(model,curve,ref["predicted"])
    geometry = field_guard(extent)
    result = field_guard(predicted,reserve)
    return dict(reference=geometry,forecast=result,flag=not (geometry["accepted"] and result["accepted"]))


def screen(folder, reserve, route=None, arm=None):
    from run_g4_attitude import B_FOLDER, ROOT, decode_route, load_model, preflight, provenance
    from trajectory_research.g4_attitude import AttitudeForecast
    # Validate the same plan identity, witnesses and controller settings as the
    # original launch, then run a separate additional check on predicted position.
    study = preflight(folder)
    if route is not None and route not in study["routes"]:
        raise ValueError("No such route in this frozen design")
    if arm is not None and arm not in study["arms"]:
        raise ValueError("No such arm in this frozen design")
    response = load_model(B_FOLDER)
    model = None
    results = []
    for name,task in study["routes"].items():
        if route is not None and route!=name:
            continue
        if task["status"]!="ready":
            results.append(dict(route=name,flag=True,original_rejection=task.get("error")))
            continue
        if model is None or model.model!=task["dynamics_model"]:
            model = AttitudeForecast(response,task["dynamics_model"])
        if asdict(model.settings)!=study["method"]["settings"]:
            raise ValueError("Changed attitude settings")
        for label,ref in task["references"].items():
            if arm is not None and arm!=label:
                continue
            checks = screen_reference(model,ref,decode_route(ref["plan"]),reserve)
            results.append(dict(route=name,arm=label,**checks))
    if not results:
        raise ValueError("Empty selection")
    return dict(scope="offline forecast at discrete ticks only",design=provenance(folder/"design.json"),
                script=provenance(Path(__file__).resolve()),
                guard=provenance(ROOT/"python/trajectory_research/g4_field_guard.py"),
                reserve_m=reserve,flagged=sum(r["flag"] for r in results),results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--route")
    parser.add_argument("--arm")
    parser.add_argument("--reserve-m",type=float,default=0.,help="Nonnegative extra clearance, metres")
    parser.add_argument("--out",type=Path,help="Optional new JSON file. Never overwrites an existing file")
    args = parser.parse_args()
    field_guard([0.]*6,args.reserve_m)
    result = screen(args.folder.resolve(),args.reserve_m,args.route,args.arm)
    if args.out:
        with args.out.open("x",encoding="utf-8") as output:
            json.dump(result,output,ensure_ascii=False,indent=2,allow_nan=False)
            output.write("\n")
    for row in result["results"]:
        status = "REVIEW" if row["flag"] else "NO_FLAG"
        if "forecast" in row:
            f = row["forecast"]
            print(status,row["route"],row["arm"],f["face"],f'{f["minimum_m"]*1000.:+.2f} mm')
        else:
            print(status,row["route"],row["original_rejection"])
    print(result["flagged"],"flagged out of",len(result["results"]),"checks. No flights launched.")
    return 2 if result["flagged"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
