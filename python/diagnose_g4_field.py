"""Retrospective containment checks. Neither this tool nor its library starts a flight."""
import argparse
from collections import Counter
import csv
import io
import json
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

from check_g4_tables import check_table, key_of, read, read_rows, require, sha256
from trajectory_research.g4_field_guard import (BOUNDS, FACES, clearances, field_guard, forecast_clearances,
                                                 reserve_from_development)


DEVELOPMENT = "attitude_development_combined_v1"
HOLDOUT = "attitude_holdout_v1"
LOCKED = {DEVELOPMENT:"8aa008ca122f159a3a7bed90d8b559c8c958e267e26a11eff38228c3be538a6f",
          HOLDOUT:"0391ef0b40c9f616b91366e44c5d6a320f659dd194572230ba1e89f9fa6279b7"}


def write_csv(file, rows):
    with file.open("w",encoding="utf-8-sig",newline="") as output:
        writer = csv.DictWriter(output,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(file, obj):
    file.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def source_hashes():
    folder = Path(__file__).resolve().parent
    return {name:sha256(folder/name) for name in ("diagnose_g4_field.py","trajectory_research/g4_field_guard.py")}


def predict(folder, destination):
    """Replay the 90 existing plans without reading any tracking log or optimizing coefficients."""
    from dataclasses import asdict
    from run_g4_refined import B_FOLDER, ROOT, decode_route, load_model
    from trajectory_research.g4_attitude import AttitudeForecast
    design = folder/"design.json"
    require(sha256(design)==LOCKED[folder.name],"Unknown design")
    study = read(design)
    for item in study["sources"]+study["inputs"]:
        require(sha256(ROOT/item["path"])==item["sha256"],"Model, source or input changed")
    model, forecasts = None, {}
    for route,t in study["routes"].items():
        if model is None:
            model = AttitudeForecast(load_model(B_FOLDER),t["dynamics_model"])
        require(model.model==t["dynamics_model"] and asdict(model.settings)==study["method"]["settings"],
                "Changed predictor or dynamics")
        forecasts[route] = {}
        for arm,ref in t["references"].items():
            curve = decode_route(ref["plan"])
            values = forecast_clearances(model,curve,ref["predicted"])
            forecasts[route][arm] = dict(clearance_m=values,forecast=ref["predicted"])
    destination.mkdir(parents=True,exist_ok=True)
    result = dict(design_sha256=LOCKED[folder.name],source_hashes=source_hashes(),faces=FACES,bounds=BOUNDS,
                  scope="post_hoc_diagnostic_only",forecasts=forecasts)
    write_json(destination/"field_forecasts.json",result)
    print(folder.name,"plans",sum(len(t) for t in forecasts.values()),"outside",
          [(r,a) for r,t in forecasts.items() for a,v in t.items() if not field_guard(v["clearance_m"])["accepted"]])


def from_samples(archive, key):
    low,high = [float("inf")]*3,[-float("inf")]*3
    with archive.open("states/"+key+".csv") as stream:
        for row in csv.DictReader(io.TextIOWrapper(stream,encoding="ascii",newline="")):
            for i,k in enumerate(("px","py","pz")):
                x = float(row[k])
                require(isfinite(x),"Nonfinite position")
                low[i],high[i] = min(low[i],x),max(high[i],x)
    values = clearances(low,high)
    require(field_guard(values)["accepted"],"A passed run left the field")
    # Preserve exact equality after writing and reading field_observed.json.
    return list(values)


def sample_extrema(folder, archive):
    receipt = read(folder/"sample_audit.json")
    require(sha256(archive)==receipt["archive_sha256"],"Changed state archive")
    with ZipFile(archive) as stream:
        return {key_of(row):from_samples(stream,key_of(row)) for row in read_rows(folder/"runs.csv")
                if row["status"]=="passed"}


def inputs(folder, observations):
    check_table(folder)
    summary = read(folder/"summary.json")
    f = read(folder/"field_forecasts.json")
    require(f["source_hashes"]==source_hashes() and f["scope"]=="post_hoc_diagnostic_only"
            and f["design_sha256"]==LOCKED[folder.name]==summary["design_sha256"]
            and tuple(f["faces"])==FACES and tuple(map(tuple,f["bounds"]))==BOUNDS,
            "Changed field diagnostic or model")
    predictions = f["forecasts"]
    require(list(predictions)==list(summary["routes"]) and all(list(v)==summary["protocol"]["arms"]
            for v in predictions.values()),"Missing frozen references")
    runs = read_rows(folder/"runs.csv")
    expected = [key_of(r) for r in runs if r["status"]=="passed"]
    require(list(observations)==expected,"Missing completed rollout")
    keys = {}
    for r in runs:
        key,route,arm = key_of(r),r["route"],r["arm"]
        pred = predictions[route][arm]
        ref = summary["routes"][route]["references"][arm]
        require(pred["forecast"]==ref["predicted"],"Different forecast")
        if ref["fallback"] in predictions[route]:
            require(pred==predictions[route][ref["fallback"]],"Fallback changed forecast")
        checks = ref["checks"]
        geometry = clearances(checks["min_position_zup_m"],checks["max_position_zup_m"])
        require(field_guard(geometry)["accepted"],"Reference outside field")
        received = observations.get(key)
        event = summary["boundary_events"].get(key)
        outcome = "completed" if received else "boundary" if event else "unknown"
        if received:
            require(field_guard(received)["accepted"],"Complete run outside field")
        if event:
            require(r["status"]!="passed" and not event["guard"]["accepted"],"Invalid boundary event")
        keys[key] = dict(route=route,arm=arm,geometry=geometry,predicted=pred["clearance_m"],
                         received=received,event=event,outcome=outcome)
    return keys


def summarize(records, reserve):
    risks,rows = {},[]
    totals = Counter(x["outcome"] for x in records.values())
    for key,x in records.items():
        nominal = field_guard(x["geometry"])
        pred = field_guard(x["predicted"])
        buffered = field_guard(x["predicted"],reserve)
        measured = field_guard(x["received"]) if x["received"] else None
        event = x["event"]
        rows.append(dict(key=key,outcome=x["outcome"],nearest_reference_face=nominal["face"],
                         reference_m=nominal["minimum_m"],nearest_forecast_face=pred["face"],
                         forecast_m=pred["minimum_m"],measured_m=measured["minimum_m"] if measured else None,
                         face_on_tripped_frame=event["guard"]["face"] if event else None,
                         tripped_frame_m=event["guard"]["minimum_m"] if event else None,
                         forecast_flag=not pred["accepted"],with_reserve_flag=not buffered["accepted"]))
    for rule in ("forecast_flag","with_reserve_flag"):
        flagged = [r for r in rows if r[rule]]
        tally = Counter(row["outcome"] for row in flagged)
        risks[rule] = dict(flagged_records=len(flagged),flagged_route_methods=len({r["key"].split("/",1)[1]
                              for r in flagged}),flagged_routes=len({r["key"].split("/")[1] for r in flagged}),
                           caught=tally["boundary"],missed=totals["boundary"]-tally["boundary"],
                           flagged_completed=tally["completed"],unresolved_flags=tally["unknown"])
    return rows,dict(outcomes=dict(totals),screens=risks)


def evidence(root, archives=None, write=False):
    if write:
        require(archives is not None,"Original state archives required")
    report = dict(source_hashes=source_hashes(),calibration_batch=DEVELOPMENT,
                  rule="maximum one-sided face error over completed development runs",
                  scope="post_hoc_diagnostic_only",batches={})
    for name in (DEVELOPMENT,HOLDOUT):
        folder = root/name
        observed = folder/"field_observed.json"
        if archives:
            samples = sample_extrema(folder,archives/name/"samples.zip")
            if write:
                write_json(observed,samples)
            else:
                require(samples==read(observed),"Field measurements differ from samples")
        records = inputs(folder,read(observed))
        if name==DEVELOPMENT:
            pairs = [(r["predicted"],r["received"]) for r in records.values() if r["received"]]
            reserve = reserve_from_development(pairs)
            report.update(reserve_m=reserve,calibration_runs=len(pairs))
        rows,counts = summarize(records,reserve)
        table = folder/"field_diagnostics.csv"
        if write:
            write_csv(table,rows)
        require(read_rows(table)==[{k:"" if v is None else str(v) for k,v in r.items()} for r in rows],
                "Changed field screening result")
        report["batches"][name] = dict(**counts,design_sha256=LOCKED[name],sha256={file:sha256(folder/file)
                    for file in ("field_forecasts.json","field_observed.json","field_diagnostics.csv",
                                 "sample_audit.json","summary.json")})
    output = root/"field_audit.json"
    if write:
        write_json(output,report)
    require(read(output)==report,"Mismatched field report")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("predict","summarize","check"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--archives",type=Path)
    args = parser.parse_args()
    if args.action=="predict":
        if not args.archives:
            parser.error("Specify the frozen plans directory using --archives")
        for folder in (DEVELOPMENT,HOLDOUT):
            predict(args.archives/folder,args.root/folder)
    else:
        print(json.dumps(evidence(args.root,args.archives,args.action=="summarize"),indent=2))
