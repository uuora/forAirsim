"""Exploratory timing checks on confirmed G4 flights. Never changes original acceptance."""
import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
import io
import json
from math import dist, hypot
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from check_g4_tables import check_table, checked_number, key_of, read, read_rows, require, sha256


CASES = (("nominal", .25, .50, 500_000_000), ("within80", .20, .40, 500_000_000),
         ("within60", .15, .30, 500_000_000), ("longer", .25, .50, 1_000_000_000))


def window(ticks, distances, speeds, first, radius, velocity, hold):
    """Scan disjoint runs inside both limits. No extrapolation after the last state."""
    begin = None
    for i in range(first,len(ticks)+1):
        if i < len(ticks) and distances[i]<=radius and speeds[i]<=velocity:
            if begin is None:
                begin = i
            continue
        if begin is not None and ticks[i-1]-ticks[begin] >= hold:
            j = bisect_left(ticks, ticks[begin]+hold, lo=begin, hi=i)
            return ticks[j]*1e-9, i < len(ticks)
        begin = None
    return None, None


def events(samples, points, record):
    ticks, speeds, ranges = [], [], []
    cursor, next_index, launch, last = 0, 0, None, None
    for i,row in enumerate(samples):
        stamp = int(row["sim_timestamp_ns"])
        point = tuple(float(row[k]) for k in ("px","py","pz"))
        if not i:
            start, zero = point, stamp
        elapsed = stamp-zero
        require(not ticks or 0<elapsed-ticks[-1]<=100_000_000, "Broken sample clock")
        ticks.append(elapsed)
        speeds.append(hypot(*(float(row[k]) for k in ("vx","vy","vz"))))
        ranges.append(dist(point,points[-1]))
        if launch is None and dist(point,start)>=.10:
            launch = elapsed*1e-9
        if cursor < len(points)-1 and dist(point,points[cursor])<=.30:
            cursor += 1
            next_index = i+1
            last = elapsed*1e-9
    require(cursor==len(points)-1 and last<=float(record["original_check_s"]), "Missing ordered waypoint")
    checked_number(record["first_10cm_s"], launch, "Initial 10 cm")
    result = {name:window(ticks, ranges, speeds, next_index, d, v, hold) for name,d,v,hold in CASES}
    confirm,reexit = result["nominal"]
    checked_number(record["confirm_s"], confirm, "Original confirmation")
    require(str(reexit)==record["reexit"], "Original re-exit")
    return dict(launch=launch, last=last, events=result)


def estimate(items):
    by_route = defaultdict(list)
    for route, metrics in items:
        by_route[route].append(metrics)
    return [median(median(row[i] for row in block) for block in by_route.values())
            for i in range(5)] if items else [None]*5


def comparisons(summary, pairs, observed):
    records = []
    for a,b in summary["protocol"]["method"]["primary"]:
        label = a+"_vs_"+b
        matched = [p for p in pairs if p["base"]==a and p["arm"]==b]
        for group in ("all","same_quality"):
            targets = summary["contrasts"][label][group]
            subset = [p for p in matched if p["route"] in targets["per_route"]]
            require(len(subset)==targets["pairs"], "Changed original population")
            for name,d,v,hold in CASES:
                usable = []
                missing_a = missing_b = exit_a = exit_b = 0
                for pair in subset:
                    left = observed[key_of(dict(pair, arm=a))]
                    right = observed[key_of(pair)]
                    x,u = left["events"][name]
                    y,w = right["events"][name]
                    missing_a += x is None
                    missing_b += y is None
                    exit_a += u is True
                    exit_b += w is True
                    if x is None or y is None:
                        continue
                    ms = 1e3*(x-y)
                    head = 1e3*(left["launch"]-right["launch"])
                    last = 1e3*(left["last"]-right["last"])
                    # Distinct origins diagnose when the time difference emerged.
                    usable.append((pair["route"], (ms,100.*(1.-y/x),head,ms-head,ms-last)))
                ms,pct,head,after,tail = estimate(usable)
                if name=="nominal" and subset:
                    checked_number(targets["medians"]["earlier_ms"],ms,"Nominal time difference")
                    checked_number(targets["medians"]["earlier_pct"],pct,"Nominal percentage")
                records.append(dict(base=a,arm=b,subset=group,case=name,radius_m=d,speed_mps=v,hold_s=hold*1e-9,
                                    original_pairs=len(subset),paired_confirmations=len(usable),
                                    routes=len({x[0] for x in usable}),missing_base=missing_a,missing_candidate=missing_b,
                                    reexit_base=exit_a,reexit_candidate=exit_b,
                                    earlier_ms=ms,earlier_pct=pct,earlier_10cm_ms=head,
                                    remaining_after_10cm_saved_ms=after,remaining_after_last_waypoint_saved_ms=tail))
    return records


def analyze(folder, output, archive=None):
    check_table(folder)
    summary = read(folder/"summary.json")
    pairs = read_rows(folder/"pairs.csv")
    needed = {k for group in summary["protocol"]["method"]["primary"] for k in group}
    observed = {}
    for record in read_rows(folder/"runs.csv"):
        if record["arm"] not in needed or record["status"]!="passed":
            continue
        key = key_of(record)
        points = summary["routes"][record["route"]]["waypoints"]
        if archive:
            with archive.open("states/"+key+".csv") as file:
                rows = csv.DictReader(io.TextIOWrapper(file, encoding="ascii", newline=""))
                observed[key] = events(rows, points, record)
        else:
            root = Path(__file__).resolve().parents[1]
            file = (root/record["run"]/"states.csv").resolve()
            require(file.is_relative_to(root/"logs") and sha256(file)==record["csv_sha256"], "Changed raw states")
            observed[key] = events(read_rows(file), points, record)
    results = comparisons(summary, pairs, observed)
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    if output.resolve() == (folder/"settling_sensitivity.csv").resolve():
        with (folder/"settling_events.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["key","launch_s","last_waypoint_s","case","confirm_s","reexit"])
            for key,data in observed.items():
                for name,(at,exited) in data["events"].items():
                    writer.writerow([key,data["launch"],data["last"],name,at,exited])
        audit = dict(input_sha256=sha256(folder/"summary.json"),
                     archive_sha256=sha256(Path(archive.filename)) if archive else None,
                     script_sha256=sha256(Path(__file__)),
                     events_sha256=sha256(folder/"settling_events.csv"),output_sha256=sha256(output))
        (folder/"settling_audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    return len(observed),len(results)


def verify_export(folder, summary, runs, pairs):
    """Reconstruct the original pairing and all four checks from per-run events."""
    audit = read(folder/"settling_audit.json")
    output = folder/"settling_sensitivity.csv"
    require(audit["input_sha256"]==sha256(folder/"summary.json")
            and audit["events_sha256"]==sha256(folder/"settling_events.csv")
            and audit["output_sha256"]==sha256(output)
            and audit["script_sha256"]==sha256(Path(__file__)), "Different settling diagnostic")
    if audit["archive_sha256"]:
        require(audit["archive_sha256"]==read(folder/"sample_audit.json")["archive_sha256"],
                "Different sample archive")
    names = {k for group in summary["protocol"]["method"]["primary"] for k in group}
    included = {key_of(r):r for r in runs if r["arm"] in names and r["status"]=="passed"}
    data = read_rows(folder/"settling_events.csv")
    require([(r["key"],r["case"]) for r in data]==[(k,v[0]) for k in included for v in CASES],
            "Missing or repeated event")
    observed = {}
    for row in data:
        key,case = row["key"],row["case"]
        run = included[key]
        checked_number(row["launch_s"],run["first_10cm_s"],"Start of movement")
        last = float(row["last_waypoint_s"])
        require(0.<=last<=float(run["hit_s"]), "Last waypoint occurs too late")
        item = observed.setdefault(key,dict(last=last,launch=float(row["launch_s"]),events={}))
        require(last==item["last"] and bool(row["confirm_s"])==bool(row["reexit"])
                and row["reexit"] in ("","False","True"), "Invalid event flag")
        t = float(row["confirm_s"]) if row["confirm_s"] else None
        exited = row["reexit"]=="True" if t is not None else None
        if case=="nominal":
            checked_number(t,run["confirm_s"],"Nominal confirmation")
            require(row["reexit"]==run["reexit"], "Nominal re-exit changed")
        elif t is not None:
            require(float(run["confirm_s"])<=t<=float(run["original_check_s"])+float(run["post_end_s"])+1e-8,
                    "Incompatible diagnostic confirmation")
        item["events"][case] = t,exited
    expected = comparisons(summary,pairs,observed)
    require(read_rows(output)==[{k:"" if v is None else str(v) for k,v in row.items()} for row in expected],
            "Changed exploratory results")
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.archive:
        with ZipFile(args.archive) as archive:
            require(archive.read("design.sha256").decode("ascii")==read(args.folder/"summary.json")["design_sha256"],
                    "Different batch")
            print(analyze(args.folder,args.out,archive))
    else:
        print(analyze(args.folder,args.out))
