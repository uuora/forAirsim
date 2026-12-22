"""Recompute PH tracking and settling from exported coefficients and timestamped states.

Only Python's standard library is required. Optional portable archives contain the
reference polynomials and measured state columns for confirmed runs, never a simulator.
"""
import argparse
from bisect import bisect_right
import csv
import io
import json
from math import dist, hypot, isfinite, sqrt
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from check_g4_tables import checked_number, check_table, key_of, read, read_rows, require, sha256

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("sim_timestamp_ns", "px", "py", "pz", "vx", "vy", "vz", "tilt_deg", "paused")


def reference(plan):
    return {k:plan[k] for k in ("timed_segments", "waypoint_times")}


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True).encode("ascii")


def percentile95(data):
    ordered = sorted(data)
    i, r = divmod(95*(len(data)-1),100)
    return ordered[i] if r == 0 else ordered[i]+r/100.*(ordered[i+1]-ordered[i])


def weighted95(data, weights):
    """Weighted empirical quantile, without interpolation across samples."""
    require(len(data)==len(weights) and all(isfinite(x) and x>=0. for x in weights)
            and sum(weights)>0., "Invalid empirical weights")
    target, cumulative = .95*sum(weights), 0.
    for value, weight in sorted(zip(data,weights)):
        cumulative += weight
        if cumulative>=target:
            return value
    raise ValueError("Empty weighted quantile")


class Polynomial:
    """Evaluate the positions and time derivatives in a single Horner pass."""

    def __init__(self, data):
        self.segments = data["timed_segments"]
        self.starts = [0.]
        for piece in self.segments:
            require(piece["duration_s"]>0., "Invalid polynomial duration")
            self.starts.append(self.starts[-1]+piece["duration_s"])
        self.end = self.starts[-1]
        self.points = [x["point"] for x in data["waypoint_times"]]
        for x in data["waypoint_times"]:
            p,_ = self.sample(x["arrival_time_s"])
            require(dist(p,x["point"]) < 1e-6, "Reference misses a waypoint")

    def sample(self, t):
        i = min(bisect_right(self.starts,t)-1, len(self.segments)-1)
        segment = self.segments[i]
        duration = segment["duration_s"]
        u = min(1.,max(0.,(t-self.starts[i])/duration))
        x=y=z=vx=vy=vz=0.
        for a,b,c in reversed(segment["coefficients"]):
            vx,vy,vz = vx*u+x, vy*u+y, vz*u+z
            x,y,z = x*u+a, y*u+b, z*u+c
        return (x,y,z), (vx/duration,vy/duration,vz/duration)


def settling(ticks, valid, first):
    hit = start = confirmed = exit_index = None
    for i in range(first,len(ticks)):
        if not valid[i]:
            if confirmed is not None:
                exit_index = i
                break
            start = None
            continue
        if hit is None:
            hit = i
        if start is None:
            start = i
        if confirmed is None and ticks[i]-ticks[start] >= 500_000_000:
            confirmed = i
    require(confirmed is not None, "No 500 ms hold")
    return hit, start, confirmed, exit_index


def check_flight(curve, rows, record, diagnostics=None):
    ticks, valid, squared, lateral = [], [], [], []
    active, along, fast, slow, velocity_error = [], [], [], [], []
    low_errors, low_speeds = [], []
    nearest = [float("inf")]*(len(curve.points)-1)
    end = None
    max_tilt, cursor, first = 0., 0, 0
    for i,row in enumerate(rows):
        stamp = int(row["sim_timestamp_ns"])
        if not i:
            zero = stamp
        tick = stamp-zero
        require(not ticks or 0 < tick-ticks[-1] <= 100_000_000, "Sampling interval failed")
        ticks.append(tick)
        t = tick*1e-9
        p = tuple(float(row[k]) for k in ("px","py","pz"))
        measured = tuple(float(row[k]) for k in ("vx","vy","vz"))
        speed = hypot(*measured)
        tilt = float(row["tilt_deg"])
        require(row["paused"]=="False" and 0.<=tilt<=20.+1e-7 and all(map(isfinite, (*p,speed))),
                "Invalid state sample")
        max_tilt = max(max_tilt, tilt)
        valid.append(dist(p,curve.points[-1]) <= .25 and speed <= .50)
        if end is not None:
            continue
        for j,point in enumerate(curve.points[:-1]):
            nearest[j] = min(nearest[j],dist(p,point))
        if cursor < len(curve.points)-1 and dist(p,curve.points[cursor]) <= .30:
            cursor += 1
            first = i+1
        q,v = curve.sample(t)
        if t > curve.end:
            v = (0.,0.,0.)
        reference_speed = hypot(*v)
        velocity_error.append(dist(measured,v))
        error = [a-b for a,b in zip(p,q)]
        squared.append(sum(a*a for a in error))
        if reference_speed <= .2:
            low_errors.append(sqrt(squared[-1]))
            low_speeds.append(speed)
        if reference_speed > .1:
            # Subtract the vector projection instead of forming a cross product.
            fraction = sum(a*b for a,b in zip(error,v))/sum(a*a for a in v)
            perpendicular = hypot(*(a-fraction*b for a,b in zip(error,v)))
            slow.append(perpendicular)
            if reference_speed > .2:
                lateral.append(perpendicular)
                along.append(abs(fraction)*reference_speed)
                active.append((i,reference_speed))
                require(abs(perpendicular**2+along[-1]**2-squared[-1])<1e-9, "Projection decomposition")
            if reference_speed > .3:
                fast.append(perpendicular)
        if t >= curve.end:
            end = i
            checked_number(speed, record["final_frame_speed_mps"], "Terminal speed")
            checked_number(dist(p,curve.points[-1]),record["final_frame_m"], "Terminal position")
    require(end is not None and valid[end] and cursor == len(curve.points)-1, "Terminal frame or waypoint")
    require(ticks[-1]-ticks[end] >= 3_000_000_000, "Incomplete observation")
    hit,start,confirm,exit_at = settling(ticks,valid,first)
    require((exit_at is not None) == (record["reexit"]=="True"), "Inconsistent re-exit")
    if exit_at is not None:
        checked_number(ticks[exit_at]*1e-9, record["first_exit_s"], "First re-exit")
    grid = [min(tick*1e-9,curve.end) for tick in ticks[:end+1]]
    edges = [0.] + [(a+b)*.5 for a,b in zip(grid,grid[1:])] + [curve.end]
    weights = [edges[i+1]-edges[i] for i,_ in active]
    lengths = [dt*v for dt,(_,v) in zip(weights,active)]
    values = dict(samples=end+1, active_samples=len(lateral), confirm_index=confirm, end_index=end,
                  hit_s=ticks[hit]*1e-9, set_s=ticks[start]*1e-9, confirm_s=ticks[confirm]*1e-9,
                  max_gap_s=max(b-a for a,b in zip(ticks,ticks[1:]))*1e-9,
                  reference_s=curve.end, original_check_s=ticks[end]*1e-9,
                  peak_m=sqrt(max(squared)), rmse_m=sqrt(sum(squared)/len(squared)),
                  p95_m=percentile95(lateral), peak_tilt_deg=max_tilt,
                  max_nearest_waypoint_m=max(nearest),coverage=len(lateral)/len(squared),
                  p95_time_m=weighted95(lateral,weights),p95_arclength_m=weighted95(lateral,lengths))
    for key,expected in values.items():
        checked_number(record[key],expected,key)
    if diagnostics is not None:
        require(len(low_errors)+len(active)==len(squared) and low_errors and fast, "Empty speed category")
        diagnostics.append(dict(key=key_of(record),coverage=values["coverage"],tracking_frames=len(squared),
                                low_frames=len(low_errors),lateral_p95_m=values["p95_m"],
                                lateral_above_010_m=percentile95(slow),lateral_above_030_m=percentile95(fast),
                                absolute_tangent_p95_m=percentile95(along),
                                position_p95_m=percentile95([sqrt(x) for x in squared]),
                                velocity_error_p95_mps=percentile95(velocity_error),
                                low_position_p95_m=percentile95(low_errors),
                                low_measured_speed_p95_mps=percentile95(low_speeds)))
    return len(ticks), abs(float(record["p95_m"])-values["p95_m"])


def add_entry(archive, name, data):
    item = ZipInfo(name)
    item.create_system = 0
    archive.writestr(item, data, compress_type=ZIP_DEFLATED, compresslevel=6)


def pack(folder, campaign, output):
    check_table(folder)
    summary = read(folder/"summary.json")
    require(sha256(campaign/"design.json")==summary["design_sha256"], "Design does not match")
    design = read(campaign/"design.json")
    with ZipFile(output, "x") as archive:
        add_entry(archive, "design.sha256", summary["design_sha256"].encode("ascii"))
        saved = set()
        for row in read_rows(folder/"runs.csv"):
            if row["status"] != "passed":
                continue
            route,arm = row["route"],row["arm"]
            plan = design["routes"][route]["references"][arm]["plan"]
            name = f"references/{route}/{arm}.json"
            if name not in saved:
                add_entry(archive, name, encode(reference(plan)))
                saved.add(name)
            source = (ROOT/row["run"]/"states.csv").resolve()
            require(source.is_relative_to(ROOT/"logs") and sha256(source)==row["csv_sha256"],
                    "Unexpected or changed CSV")
            data = io.StringIO(newline="")
            writer = csv.DictWriter(data, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(read_rows(source))
            add_entry(archive, "states/"+key_of(row)+".csv", data.getvalue().encode("ascii"))


def audit(folder, path, diagnostics=None):
    import hashlib
    receipt = check_table(folder)
    summary = read(folder/"summary.json")
    curves, samples, largest = {}, 0, 0.
    expected = {"design.sha256"}
    with ZipFile(path) as archive:
        require(archive.read("design.sha256").decode("ascii")==summary["design_sha256"], "Different batch")
        for row in read_rows(folder/"runs.csv"):
            if row["status"]!="passed":
                continue
            key = key_of(row)
            route,arm = row["route"],row["arm"]
            ref,values = f"references/{route}/{arm}.json","states/"+key+".csv"
            expected.update((ref,values))
            if ref not in curves:
                raw = archive.read(ref)
                task = summary["routes"][route]
                require(hashlib.sha256(raw).hexdigest()==task["references"][arm]["trajectory_sha256"],
                        "Trajectory identity mismatch")
                curves[ref] = Polynomial(json.loads(raw))
                require(curves[ref].points == task["waypoints"]
                        and dist(curves[ref].sample(0.)[0],task["start"]) < 1e-6, "Changed flight path")
            with archive.open(values) as stream:
                rows = csv.DictReader(io.TextIOWrapper(stream, encoding="ascii", newline=""))
                require(tuple(rows.fieldnames)==FIELDS, "Wrong state fields")
                try:
                    n,error = check_flight(curves[ref], rows, row, diagnostics)
                except ValueError as exc:
                    raise ValueError(f"{key}: {exc}") from exc
            samples += n
            largest = max(largest,error)
        require(sorted(archive.namelist())==sorted(expected), "Missing, duplicate or additional archive members")
    return dict(**receipt, references=len(curves), confirmed_samples=samples, max_p95_difference_m=largest,
                archive_sha256=sha256(path))


def write_diagnostics(folder, path):
    rows = []
    receipt = audit(folder,path,rows)
    require(len(rows)==receipt["passed"] and rows, "No usable diagnostic set")
    output = folder/"tracking_diagnostics.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    receipt["diagnostics_sha256"] = sha256(output)
    receipt["checker_sha256"] = sha256(Path(__file__))
    (folder/"sample_audit.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    return receipt


def verify_export(folder, receipt, runs, timing):
    audit = read(folder/"sample_audit.json")
    file = folder/"tracking_diagnostics.csv"
    require(all(audit[k]==v for k,v in receipt.items()) and audit["checker_sha256"]==sha256(Path(__file__))
            and audit["diagnostics_sha256"]==sha256(file) and audit["max_p95_difference_m"]<1e-6,
            "The sample receipt and summary differ")
    successful = {key_of(r):r for r in runs if r["status"]=="passed"}
    require(sum(int(r["samples"]) for r in timing if r["key"] in successful)==audit["confirmed_samples"]
            and len({(r["route"],r["arm"]) for r in successful.values()})==audit["references"],
            "Different number of samples or references")
    rows = read_rows(file)
    require([r["key"] for r in rows]==list(successful), "Incomplete projection evidence")
    stats = {}
    for row in rows:
        key = row["key"]
        original = successful[key]
        info = {k:float(value) for k,value in row.items() if k!="key"}
        require(all(isfinite(x) and x>=0. for x in info.values())
                and info["low_frames"]==int(original["samples"])-int(original["active_samples"])
                and info["tracking_frames"]==int(original["samples"])
                and max(info["position_p95_m"],info["absolute_tangent_p95_m"],info["low_position_p95_m"],
                        info["lateral_above_010_m"],info["lateral_above_030_m"])<=float(original["peak_m"])+1e-7,
                "Inconsistent low-speed count or position error")
        checked_number(info["lateral_p95_m"],original["p95_m"],"Transverse P95")
        checked_number(info["coverage"],original["coverage"],"Moving fraction")
        checked_number(info["coverage"],1-info["low_frames"]/info["tracking_frames"],"Coverage")
        stats[key] = info
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--pack-from", type=Path)
    parser.add_argument("--diagnostics", action="store_true",
                        help="Also write per-flight projection and low-speed checks plus an audit receipt")
    args = parser.parse_args()
    if args.pack_from:
        pack(args.folder, args.pack_from, args.archive)
    action = write_diagnostics if args.diagnostics else audit
    print(json.dumps(action(args.folder,args.archive), ensure_ascii=False, indent=2))
