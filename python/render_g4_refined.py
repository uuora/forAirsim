"""Produce an offline, self-contained flight comparison and small reproducibility tables."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from audit_g4_recovery import summarize, timing_details
from dual_target_control.route_curve import decode_route
from g4_continuation_evidence import FAILED_KEY, STOP_FILES, check_stop
from g4_route_evidence import breakdown, host_timestamp, route_effects
from run_g3_retiming import ROOT, provenance, read_json, write_json
from trajectory_research.g4_field_guard import clearances, field_guard
from verify_g4_joint import write_csv


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def telemetry(record, reference):
    file = ROOT/record["csv"]["path"]
    if provenance(file) != record["csv"]:
        raise ValueError("Changed time series")
    curve = decode_route(reference["plan"])
    samples = read_rows(file)
    stamps = np.array([int(x["sim_timestamp_ns"]) for x in samples])
    t = (stamps-stamps[0])*1e-9
    p = np.asarray([[float(x[k]) for k in ("px", "py", "pz")] for x in samples])
    v = np.asarray([[float(x[k]) for k in ("vx", "vy", "vz")] for x in samples])
    grid = np.minimum(t, curve.duration_s)
    tangent = curve.sample(grid, 1)
    speed = np.linalg.norm(tangent, axis=1)
    active = (speed > .2) & (t <= curve.duration_s)
    residual = p - curve.sample(grid)
    transverse = np.linalg.norm(np.cross(residual[active], tangent[active]), axis=1)/speed[active]
    if abs(np.percentile(transverse, 95)-record["p95_m"]) > 1e-8:
        raise ValueError("Series does not reproduce reported P95")
    distance = np.linalg.norm(p-curve.spec["waypoints"][-1], axis=1)
    values = np.zeros(len(t))
    values[active] = transverse
    # Plot every measured sample. Integer display units only, never used for aggregation.
    return dict(ms=np.rint(t*1000.).astype(int).tolist(),
                transverse=[round(x*1000.) if ok else None for x, ok in zip(values, active)],
                speed=np.rint(np.linalg.norm(v, axis=1)*1e3).astype(int).tolist(),
                distance=np.rint(distance*1000.).astype(int).tolist())


def identity(payload):
    data = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def plan_summary(row):
    result = dict(status=row["status"], error=row.get("error"), planning_wall_s=row["planning_wall_s"],
                  order=row["order"], g2_reused=row["g2_reused"], stages_wall_s=row.get("stages_wall_s"),
                  g2_wall_s=row.get("g2_wall_s"), shared_cost=row.get("shared_cost"),
                  parent_planning_wall_s=row.get("parent_planning_wall_s"),
                  initialize_wall_s=row.get("initialize_wall_s"), check_wall_s=row.get("check_wall_s"),
                  trials=[dict(label=x["label"], duration_s=x.get("duration_s"), wall_s=x.get("wall_s"),
                               status=x.get("status"), rejection=x.get("rejected"), predicted=x.get("predicted"))
                          for x in row.get("search", [])])
    if "base" in row:
        field = row["base"]["route"]["small_field"]
        result.update(start=field["start"], waypoints=field["waypoints"],
                      base_sha256=identity(row["base"]), field_sha256=identity(field))
    refs = {}
    for arm, ref in row.get("references", {}).items():
        plan = ref["plan"]
        clock = plan.get("g4_joint", {})
        dyn = clock.get("dynamics", {})
        refs[arm] = dict(duration_s=ref["duration_s"], predicted=ref["predicted"], fallback=ref["fallback"],
                         plan_sha256=identity(plan), translational_prediction=ref.get("translational_prediction"),
                         trajectory_sha256=identity({k:plan[k] for k in ("timed_segments", "waypoint_times")}),
                         selected=ref.get("selected"), brakes=ref["braking"], checks=ref["checks"],
                         clock_nodes=len(clock.get("phase", [])) if clock else None, witness=dyn.get("passed"),
                         jumps=clock.get("junctions", {}).get("max_jump_rad_s"),
                         geometry_drift_m=clock.get("max_geometry_error_m"),
                         near_rest=clock.get("refinement"))
        if "toppquad" in plan:
            refs[arm]["toppquad"] = {k:plan["toppquad"][k] for k in
                                    ("upstream", "solver_source_sha256", "node_count", "solved",
                                     "rotor_thrust_step_limit_n", "export_time_scale", "planning_wall_s")}
    return dict(result, references=refs)


def host_interruption(folder, ledger):
    path = folder/"host_sleep.json"
    if not path.exists():
        return None
    event = read_json(path)
    entry = ledger["results"][event["key"]][-1]
    directory = Path(entry["run"])
    summary = read_json(directory/"summary.json")
    trace = read_json(directory/"trace.json")
    states = trace["states"]
    times = [host_timestamp(x) for x in
             (entry["started"],event["SleepTime"],event["WakeTime"],entry["finished"])]
    if (times!=sorted(times) or entry["status"]=="passed" or summary["outcome"]!="CLOSED"
            or event["event"]!=1 or event["entry_event"]!=42):
        raise ValueError("Power events do not cover the expected interrupted trial")
    gap = max(range(1,len(states)),key=lambda i:states[i]["host_elapsed_s"]-states[i-1]["host_elapsed_s"])
    return dict(event=event, source=provenance(path), trace=provenance(directory/"trace.json"),
                started=entry["started"], finished=entry["finished"], outcome=summary["outcome"],
                frame=gap, elapsed_sleep_s=(times[2]-times[1]).total_seconds(),
                host_gap_s=states[gap]["host_elapsed_s"]-states[gap-1]["host_elapsed_s"],
                sim_gap_s=1e-9*(states[gap]["sim_timestamp_ns"]-states[gap-1]["sim_timestamp_ns"]),
                observed_s=1e-9*(states[-1]["sim_timestamp_ns"]-summary["metrics"]["accepted_frame_ns"]),
                samples=len(states))


def describe_fault(directory, line, ref):
    """Include the rejected state in failure diagnostics without appending it to the trace."""
    if not (directory/"tracking_fault.json").is_file():
        return None
    point = read_json(directory/"tracking_fault.json")
    bounds = ref["plan"]["route"]["small_field"]["bounds_zup_m"]
    p = point["position_zup_m"]
    guard = field_guard(clearances(p,p,bounds))
    if guard["accepted"] or line["stage"]!="other":
        return None
    trace = read_json(directory/"trace.json")["states"]
    previous = trace[-1]
    gap = (point["sim_timestamp_ns"]-previous["sim_timestamp_ns"])*1e-9
    if (not 0.<gap<=.1 or abs(gap-point["sample_gap_s"])>1e-9
            or line["status"]!="tracking_failed" or "超出实验区" not in point["reason"]):
        raise ValueError("Cannot attribute this failure to the field boundary")
    for row in trace:
        xyz = row["position_zup_m"]
        if not field_guard(clearances(xyz,xyz,bounds))["accepted"]:
            raise ValueError("Earlier state already outside the experimental field")
    t = (point["sim_timestamp_ns"]-trace[0]["sim_timestamp_ns"])*1e-9
    if abs(t-line["fault_time_s"])>1e-8:
        raise ValueError("Inconsistent boundary timing")
    curve = decode_route(ref["plan"])
    q = curve.sample(min(t,curve.duration_s)).tolist()
    line["stage"] = "boundary"
    return dict(guard=guard,previous_stamp_ns=previous["sim_timestamp_ns"],
                previous_position=previous["position_zup_m"],first_stamp_ns=trace[0]["sim_timestamp_ns"],
                reference_at_fault=q,fault=point)


def public_name(folder):
    return "attitude_holdout_v1" if folder.name=="attitude_holdout_resumed_v1" else folder.name


def collect(folder, destination, include_traces=True):
    design = read_json(folder/"design.json")
    report = read_json(folder/"verified.json")
    ledger = read_json(folder/"campaign.json")
    if (report["design_sha256"] != provenance(folder/"design.json")["sha256"]
            or report["campaign"] != provenance(folder/"campaign.json") or design["task"] != "g4_refined"):
        raise ValueError("Frozen design or campaign has changed")
    dest = destination/public_name(folder)
    dest.mkdir(exist_ok=True, parents=True)
    summary = {k: v for k, v in report.items() if k not in ("runs","recovery_timing")}
    summary.update(protocol={k: design[k] for k in ("stage", "rounds", "seed", "method", "observation",
                   "heading_rule", "sources", "inputs", "arms", "catalog", "quality", "contrasts")}, routes={
                       name: plan_summary(item) for name, item in design["routes"].items()})
    summary["batch"] = {k:ledger[k] for k in ("started", "finished")}
    summary["batch"]["elapsed_wall_s"] = (datetime.fromisoformat(ledger["finished"])-
                                           datetime.fromisoformat(ledger["started"])).total_seconds()
    summary["host_interruption"] = host_interruption(folder, ledger)
    if folder.name=="attitude_holdout_resumed_v1":
        from resume_g4_holdout import check
        receipt = check(folder.parent/"attitude_holdout_v1",folder)
        key = receipt["interrupted_key"]
        observed = receipt["interrupted_attempt"][0]
        resumed = ledger["results"][key][0]["started"]
        (dest/"interruption.json").write_bytes((folder/"interruption.json").read_bytes())
        summary["dispatch_interruption"] = dict(key=key,started=observed["started"],resumed_at=resumed,
                interval_s=(datetime.fromisoformat(resumed)-datetime.fromisoformat(observed["started"])).total_seconds(),
                preserved=len(receipt["preserved_keys"]),rest=len(receipt["remaining_keys"]),
                receipt=provenance(folder/"interruption.json"),original_campaign=receipt["original_campaign"],
                dispatches_including_interruption=sum(report["attempts"].values())+1)
    if ledger.get("derived"):
        recovery = report["recovery"]
        if (ledger["recovery"] != recovery or recovery["stop"] != check_stop(folder/"recovery",list(ledger["results"]))
                or report["verifier"] != provenance(ROOT/"python/verify_g4_continuation.py")
                or report["metric_source"] != provenance(ROOT/"python/verify_g4_refined.py")
                or report["evidence_source"] != provenance(ROOT/"python/g4_continuation_evidence.py")):
            raise ValueError("Changed recovery verification")
        (dest/"recovery").mkdir(exist_ok=True)
        for name in ("continuation.json","host_sleep.json",*STOP_FILES):
            (dest/"recovery"/name).write_bytes((folder/"recovery"/name).read_bytes())
        timing = report["recovery_timing"]
        starts = [dict(key=k,error=x.get("runtime_error"),status=x["status"])
                  for k,history in ledger["results"].items() for x in history[:-1]]
        if ([line["key"] for line in timing] != list(ledger["results"])
                or [line["key"] for line in timing if line["stage"]=="takeoff"] != [FAILED_KEY]):
            raise ValueError("Changed continuation timing")
    else:
        timing, starts = timing_details(folder, ledger, design)
    started = 0
    summary["boundary_events"] = {}
    for line in timing:
        item = ledger["results"][line["key"]][-1]
        directory = ROOT/line["run"]
        execution = read_json(directory/"summary.json")["airsim_reference_execution_calls"]
        if (directory.resolve() != Path(item["run"]).resolve() or item["status"] != line["status"]
                or execution != int(line["stage"] != "takeoff")):
            raise ValueError("Tracking and launch evidence disagree")
        started += execution
        _,name,label = line["key"].split("/")
        event = describe_fault(directory,line,design["routes"][name]["references"][label])
        if event:
            summary["boundary_events"][line["key"]] = event
            (dest/"boundary").mkdir(exist_ok=True)
            (dest/"boundary"/(line["key"].replace("/","_")+".json")).write_bytes(
                (directory/"tracking_fault.json").read_bytes())
        line["run"] = directory.relative_to(ROOT).as_posix()
        line["command_to_landed_s"] = item.get("command_to_landed_s")
        line["samples"] = item.get("samples")
        line["poll_lock_ms"] = item["polling"]["max_hold_s"]*1000.
        line["poll_wait_ms"] = item["polling"]["max_wait_s"]*1000.
        for filename in ("states.csv", "cleanup.json", "tracking_fault.json"):
            source = directory/filename
            line[filename.split(".")[0]+"_sha256"] = provenance(source)["sha256"] if source.exists() else None
    if started != report.get("reference_started",started):
        raise ValueError("Changed number of tracked runs")
    summary["reference_started"] = started
    gaps = [line for line in timing if line["handoff_ms"] is not None]
    summary["timing"] = summarize(gaps, starts) if gaps else None
    if gaps:
        summary["timing"].update(records=len(timing), by_stage=dict(Counter(t["stage"] for t in timing)),
                                 outcomes=dict(Counter(t["status"] for t in timing)))
    write_csv(dest/"timing.csv", timing)
    if not timing:
        (dest/"timing.csv").write_text("", encoding="utf-8")
    summary["protocol"]["load_wall_s"] = design.get("load_wall_s")
    summary["protocol"]["parent"] = design.get("parent")
    summary["receipts"] = {p: provenance(folder/p) for p in
                           ("verified.json", "runs.csv", "pairs.csv", "attempts.csv") if (folder/p).exists()}
    tables = {}
    for name in ("attempts", "runs", "pairs"):
        rows = read_rows(folder/(name+".csv")) if (folder/(name+".csv")).exists() else []
        for row in rows:
            if row.get("run"):
                row["run"] = Path(row["run"]).relative_to(ROOT).as_posix()
            if name == "runs":
                key = "/".join(row[k] for k in ("round", "route", "arm"))
                row["csv_sha256"] = report["runs"][key]["csv"]["sha256"] if key in report["runs"] else ""
        tables[name] = rows
        if rows:
            write_csv(dest/(name+".csv"), rows)
        else:
            (dest/(name+".csv")).write_text("", encoding="utf-8")
    effects = route_effects(summary, tables["runs"], tables["pairs"])
    diagnostics = breakdown(summary, effects)
    write_csv(dest/"route_effects.csv", effects)
    write_json(dest/"sensitivity.json", diagnostics)
    extras = ("diagnosis.json", "phase_times.csv", "prediction_errors.csv")
    diagnosis = read_json(folder/"diagnosis.json")
    if (diagnosis["verified"] != summary["receipts"]["verified.json"]
            or diagnosis["design"] != provenance(folder/"design.json")):
        raise ValueError("Analysis and verification disagree")
    for file in extras:
        (dest/file).write_bytes((folder/file).read_bytes())
    summary["export_sha256"] = {file: hashlib.sha256((dest/file).read_bytes()).hexdigest() for file in
                                ("runs.csv", "pairs.csv", "attempts.csv", "timing.csv", "route_effects.csv",
                                 "sensitivity.json", *extras)}
    write_json(dest/"summary.json", summary)
    traces = {}
    for key, record in report["runs"].items():
        _, route, arm = key.split("/")
        traces[key] = {k: record[k] for k in ("duration_s", "confirm_s", "set_s", "p95_m", "reexit", "rmse_m",
                       "terminal_error_m", "terminal_speed_mps", "fallback", "coverage")}
        if include_traces:
            traces[key].update(telemetry(record, design["routes"][route]["references"][arm]))
    return dict(id=public_name(folder), stage=summary["stage"], requested=summary["requested"], flights=summary["flights"],
                outcomes=summary["outcomes"], reexits=summary["reexits"], rounds=design["rounds"],
                cases=list(design["routes"]), arms=summary["by_arm"], contrasts=summary["contrasts"],
                primary=["_vs_".join(k) for k in design["method"]["primary"]],
                retries=len(tables["attempts"])-len(tables["runs"]), diagnostics=diagnostics,
                reference_started=started, recovery=summary.get("recovery"),
                dispatch=summary.get("dispatch_interruption"),
                timing=summary["timing"], interruption=summary["host_interruption"],
                pairs=tables["pairs"], runs=traces,
                failures=[{k: row[k] for k in ("route", "arm", "round", "status", "error")}
                          for row in tables["runs"]
                          if row["status"] != "passed"],
                rejected={r: task.get("error") for r, task in design["routes"].items()
                          if task["status"] != "ready"})


def render(folders, destination, include_traces=True):
    if len({public_name(folder) for folder in folders}) != len(folders):
        raise ValueError("Choose distinct campaign names")
    reports = [collect(folder, destination, include_traces) for folder in folders]
    from check_g4_timeouts import check_timeouts
    for report in reports:
        report["timeouts"] = check_timeouts(destination/report["id"],export=True)
    # Only attach the separate retrospective screen when its inputs match this export.
    field_path = destination/"field_audit.json"
    if field_path.is_file():
        field = read_json(field_path)
        for report in reports:
            name = report["id"]
            if name not in field["batches"]:
                continue
            hashes = field["batches"][name]["sha256"]
            if any(hashlib.sha256((destination/name/path).read_bytes()).hexdigest()!=digest
                   for path,digest in hashes.items()):
                raise ValueError("Field diagnostic inputs have changed for "+name)
            report["field"] = dict(reserve_m=field["reserve_m"],calibration_runs=field["calibration_runs"],
                                   rows=read_rows(destination/name/"field_diagnostics.csv"))
    template = Path(__file__).with_name("g4_comparison.html")
    payload = json.dumps(reports, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    content = template.read_text("utf-8").replace("__FLIGHT_DATA__", payload.replace("<", "\\u003c"))
    output = destination/"index.html"
    output.write_text(content, encoding="utf-8")
    print(output, output.stat().st_size, "bytes")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    render([p.resolve() for p in args.folders], args.out.resolve(), not args.tables_only)
