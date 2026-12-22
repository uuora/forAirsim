"""Cross-check the portable G4 tables, report and offline charts. No flight or UE dependency."""
import argparse
import csv
import io
import json
from math import dist, hypot
from pathlib import Path
from zipfile import ZipFile

from check_g4_forecasts import check_forecasts
from check_g4_samples import Polynomial, audit
from check_g4_tables import check_table, checked_number, key_of, read, read_rows, require, sha256
from check_g4_timeouts import check_timeouts
from diagnose_g4_field import evidence as field_evidence
from report_g4_comparisons import generate


BATCHES = ("attitude_holdout_v1","attitude_development_combined_v1","development_v1","pilot_v1")


def check_phases(folder, summary, runs):
    rows = read_rows(folder/"phase_times.csv")
    phase = {(x["route"],x["arm"]):x for x in rows}
    refs = {(k,arm):ref for k,route in summary["routes"].items() if route["status"]=="ready"
            for arm,ref in route["references"].items()}
    require(len(rows)==len(phase) and set(phase)==set(refs),"Incomplete planning table")
    for (name,arm),row in phase.items():
        ref = refs[name,arm]
        require(row["selected"]==(ref["selected"] or "") and row["fallback"]==(ref["fallback"] or ""),
                "Changed planning decision")
        checked_number(row["reference_s"],ref["duration_s"],"Reference duration")
        checked_number(sum(float(row[x+"_s"]) for x in ("launch","central","approach")),
                       ref["duration_s"],"Clock decomposition")
        for part in ("launch","central","approach","reference"):
            dt = float(phase[name,"g2"][part+"_s"])-float(row[part+"_s"])
            checked_number(row[part+"_saved_ms"],1000.*dt,part)
        for k in ("p95_m","confirm_s"):
            if ref["predicted"][k] is not None:
                checked_number(row["predicted_"+k],ref["predicted"][k],k)
    forecast = read_rows(folder/"prediction_errors.csv")
    valid = {key_of(x):x for x in runs if x["status"]=="passed"}
    require([key_of(r) for r in forecast]==list(valid),"Forecast paired to the wrong run")
    for row in forecast:
        x = valid[key_of(row)]
        for field,error in (("confirm_s","confirm_error_ms"),("p95_m","p95_error_mm")):
            value = float(x[field])
            delta = 1000.*(value-float(x["predicted_"+field]))
            checked_number(row["measured_"+field],value,field)
            checked_number(row[error],delta,error)
            checked_number(row["abs_"+error],abs(delta),error)
        require(row["under_20cm"]==str(float(x["p95_m"])<=.2)
                and row["predicted_under_20cm"]==str(float(x["predicted_p95_m"])<=.2)
                and row["reexit"]==x["reexit"],"Prediction classification changed")


def chart_frames(chart, key, n, archive=None):
    """The HTML rounds time, distance and speed to integer display units only."""
    require(all(len(chart[k])==n for k in ("ms","transverse","distance","speed"))
            and chart["ms"][0]==0 and all(0<b-a<=101 for a,b in zip(chart["ms"],chart["ms"][1:])),
            "Missing or disordered plot frames "+key)
    if archive is None:
        return
    _,route,arm = key.split("/")
    curve = Polynomial(json.loads(archive.read(f"references/{route}/{arm}.json")))
    with archive.open("states/"+key+".csv") as stream:
        rows = list(csv.DictReader(io.TextIOWrapper(stream,encoding="ascii",newline="")))
    require(len(rows)==n,"Wrong number of raw states")
    first = int(rows[0]["sim_timestamp_ns"])
    for i,row in enumerate(rows):
        t = (int(row["sim_timestamp_ns"])-first)*1e-9
        p = tuple(float(row[k]) for k in ("px","py","pz"))
        speed = hypot(*(float(row[k]) for k in ("vx","vy","vz")))
        q,v = curve.sample(t)
        transverse = None
        if t<=curve.end and hypot(*v)>.20:
            err = [x-y for x,y in zip(p,q)]
            fraction = sum(x*y for x,y in zip(err,v))/sum(x*x for x in v)
            transverse = hypot(*(x-fraction*y for x,y in zip(err,v)))
        for k,value in (("ms",t),("speed",speed),("distance",dist(p,curve.points[-1])),("transverse",transverse)):
            y = chart[k][i]
            require((y is None and value is None) or
                    (isinstance(y,int) and value is not None and abs(y-value*1000.)<=.500001),
                    f"Plot mismatch {key} {k} at {i}")


def check_batch(folder, batch, logs, archives=None):
    s = read(folder/"summary.json")
    runs = read_rows(folder/"runs.csv")
    check_phases(folder,s,runs)
    for row in runs:
        require(row["run"] not in logs,"Reused log across batches")
        logs.add(row["run"])
    for k in ("stage","requested","flights","outcomes","reexits","contrasts","reference_started","timing"):
        require(batch[k]==s[k],"Page disagrees with "+k)
    require(batch["id"]==folder.name and batch["arms"]==s["by_arm"] and batch["cases"]==list(s["routes"])
            and batch["pairs"]==read_rows(folder/"pairs.csv") and batch["diagnostics"]==read(folder/"sensitivity.json")
            and batch["primary"]==["_vs_".join(x) for x in s["protocol"]["method"]["primary"]]
            and batch["interruption"]==s["host_interruption"] and batch["recovery"]==s.get("recovery")
            and batch["dispatch"]==s.get("dispatch_interruption")
            and batch["retries"]==sum(int(r["attempts"])-1 for r in runs),"Page contents disagree")
    failures = [{k:r[k] for k in ("route","arm","round","status","error")} for r in runs if r["status"]!="passed"]
    require(batch["failures"]==failures,"Missing or changed failure on the page")
    charts = batch["runs"]
    confirmed = {key_of(x):x for x in runs if x["status"] in ("passed","unconfirmed")}
    require(set(charts)==set(confirmed),"Censored or invalid plot")
    sizes = {row["key"]:int(row["samples"]) for row in read_rows(folder/"timing.csv")}
    receipt = read(folder/"sample_audit.json")
    frames = sum(sizes[k] for k in charts)
    require(frames==receipt["confirmed_samples"],"Wrong plot frame count")
    def compare_charts(archive=None):
        for key,chart in charts.items():
            run = confirmed[key]
            for k in ("duration_s","confirm_s","set_s","p95_m","rmse_m","terminal_error_m","terminal_speed_mps","coverage"):
                checked_number(chart[k],run[k],k)
            require(str(chart["reexit"])==run["reexit"] and (chart["fallback"] or "")==run["fallback"],
                    "Changed exit or fallback on the page")
            chart_frames(chart,key,sizes[key],archive)
    if archives:
        file = archives/folder.name/"samples.zip"
        require(sha256(file)==receipt["archive_sha256"],"Changed sample archive")
        require(all(receipt[k]==value for k,value in audit(folder,file).items()),"Changed raw sample receipt")
        with ZipFile(file) as archive:
            compare_charts(archive)
    else:
        compare_charts()
    rejected = check_timeouts(folder)
    require(batch["timeouts"]==rejected,"Changed timeout diagnostics on the page")
    return dict(batch=folder.name,requests=s["requested"],records=len(runs),tracked=s["reference_started"],
                checked_timeouts=len(rejected),
                confirmed=s["outcomes"]["passed"],paired_rows=len(batch["pairs"]),plotted_samples=frames)


def check(root, archives=None):
    folders = [root/name for name in BATCHES]
    replay = check_table(root/"replay")
    forecasts = check_forecasts(root)
    require(generate(folders,supplements=True)==(root/"对照明细.md").read_text("utf-8"),"Stale comparison report")
    page = root/"index.html"
    embedded = page.read_text("utf-8").split('<script id="data" type="application/json">')
    require(len(embedded)==2,"Expected one data block")
    data = json.loads(embedded[1].split("</script>",1)[0])
    require([b["id"] for b in data]==list(BATCHES),"Missing or reordered batch")
    logs = {x["run"] for x in read_rows(root/"replay"/"runs.csv")}
    results = [check_batch(folder,batch,logs,archives) for folder,batch in zip(folders,data)]
    field = field_evidence(root,archives)
    for folder,batch in zip(folders,data):
        if folder.name in field["batches"]:
            require(batch.get("field")==dict(reserve_m=field["reserve_m"],calibration_runs=field["calibration_runs"],
                    rows=read_rows(folder/"field_diagnostics.csv")),"Changed field data on the page")
        else:
            require("field" not in batch,"Unexpected field screen")
    return dict(replay=replay,forecasts=forecasts,campaigns=results,distinct_records=len(logs),
                field_calibration_runs=field["calibration_runs"],field_audit_sha256=sha256(root/"field_audit.json"),
                checked_archives=bool(archives),page_sha256=sha256(page),report_sha256=sha256(root/"对照明细.md"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--archives",type=Path,help="Optional parent of the four local samples.zip directories")
    args = parser.parse_args()
    print(json.dumps(check(args.root,args.archives),ensure_ascii=False,indent=2))
