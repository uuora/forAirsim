"""Reconstruct G4 refined outcomes and compare only matched flights within each route."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from audit_small_field import audit_trial
from dual_target_control.route_curve import decode_route
from run_g3_retiming import ROOT, provenance, read_json, write_json
from run_g4_c import schedule
from run_g4_refined import completed_trial
from verify_g4_c import measure
from verify_g4_joint import group, pair, write_csv


def weighted_percentile(values, weights, q=.95):
    values, weights = np.asarray(values), np.asarray(weights)
    if (values.shape != weights.shape or values.ndim != 1 or not len(values)
            or not np.isfinite([values, weights]).all() or np.min(weights) < 0.
            or weights.sum() <= 0. or not 0. < q <= 1.):
        raise ValueError("Invalid weights or values")
    order = np.argsort(values)
    sums = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(sums, sums[-1]*q)]])


def details(path, row, ref, data):
    trace = read_json(path/"trace.json")
    states = trace["states"]
    index = data["end_index"]
    yaw = np.unwrap(np.deg2rad([c["yaw_command_deg"] for c in trace["commands"]]))
    change = float(np.ptp(yaw[index:]))
    if len(yaw) != len(states) or change > 1e-8:
        raise ValueError("Post-acceptance heading changed")
    prep = read_json(path/"preparation.json")["samples"][-1]
    meta = row["transition"]
    if (prep["sim_timestamp_ns"] != meta["last_stamp_ns"]
            or states[0]["sim_timestamp_ns"] != meta["first_stamp_ns"]
            or not (meta["cached"] and meta["cache_hits"] and meta["snapshot_reads"])
            or not row["polling"]["reads"]):
        raise ValueError("Missing or inconsistent handoff and polling evidence")
    gap = (meta["first_stamp_ns"]-meta["last_stamp_ns"])*1e-6
    if not 0. <= gap <= 100.:
        raise ValueError("Invalid first sample gap")
    curve = decode_route(ref["plan"])
    times = np.array([s["sim_timestamp_ns"] for s in states[:index+1]], dtype=np.int64)
    t = (times-times[0])*1e-9
    q = np.asarray([s["position_zup_m"] for s in states[:index+1]])
    grid = np.minimum(t, curve.duration_s)
    reference = curve.sample(grid)
    v = curve.sample(grid, 1)
    v[t>curve.duration_s] = 0.
    speed = np.linalg.norm(v, axis=1)
    moving = speed > .2
    e = np.linalg.norm(np.cross(q[moving]-reference[moving], v[moving]), axis=1)/speed[moving]
    if abs(float(np.percentile(e, 95))-data["p95_m"]) > 1e-9:
        raise ValueError("Inconsistent projected error")
    weight = np.diff(np.r_[0., .5*(grid[:-1]+grid[1:]), curve.duration_s])[moving]
    hit = [float(np.linalg.norm(q-point, axis=1).min()) for point in curve.spec["waypoints"][:-1]]
    launch = np.linalg.norm(q-q[0], axis=1)
    first = np.flatnonzero(launch >= .10)
    return dict(heading_change_rad=change, handoff_ms=gap, p95_time_m=weighted_percentile(e, weight),
                p95_arclength_m=weighted_percentile(e, weight*speed[moving]),
                first_10cm_s=float(t[first[0]]) if first.size else None,
                max_nearest_waypoint_m=max(hit), nearest_waypoints_m=hit,
                final_frame_speed_mps=float(np.linalg.norm(states[index]["velocity_zup_mps"])),
                final_frame_m=float(np.linalg.norm(q[-1]-curve.spec["waypoints"][-1])),
                max_poll_lock_ms=1000.*row["polling"]["max_hold_s"],
                max_poll_wait_ms=1000.*row["polling"]["max_wait_s"],
                peak_measured_accel_mps2=row["measured_peak_acceleration_mps2"])


def paired_stats(rows):
    answer = group(rows)
    additional = ("time_p95_reduction_pct", "arc_p95_reduction_pct", "earlier_10cm_ms",
                  "rmse_delta_m", "peak_delta_m", "max_waypoint_delta_m", "predicted_earlier_ms",
                  "predicted_p95_reduction_pct", "extra_planning_budget_s", "tilt_delta_deg")
    for route, metrics in answer["per_route"].items():
        selected = [row for row in rows if row["route"] == route]
        metrics.update({k: median(row[k] for row in selected) for k in additional})
    if rows:
        answer["medians"].update({k: median(row[k] for row in answer["per_route"].values())
                                  for k in additional})
    answer.update(same_quality_pairs=sum(r["same_quality"] for r in rows),
                  earlier_and_same_quality=sum(r["earlier_ms"]>0. and r["same_quality"] for r in rows),
                  at_least_3pct_and_same_quality=sum(r["earlier_pct"]>=3. and r["same_quality"] for r in rows),
                  p95_at_least_15pct=sum(r["p95_reduction_pct"]>=15. for r in rows))
    return answer


def summarize_pairs(rows, rounds):
    """Each route has exactly one vote. A strict route needs every scheduled pair."""
    seen = {(row["route"], row["round"]) for row in rows}
    if len(seen) != len(rows) or any(not 1 <= r["round"] <= rounds for r in rows):
        raise ValueError("Duplicate or out-of-range repetition")
    accepted = Counter(r["route"] for r in rows if r["same_quality"])
    counts = Counter(r["route"] for r in rows)
    return dict(all=paired_stats(rows),
                complete=paired_stats([r for r in rows if counts[r["route"]] == rounds]),
                same_quality=paired_stats([r for r in rows if accepted[r["route"]] == rounds]))


def compare(design, matched):
    pairs, contrasts = [], {}
    for base, arm in design["contrasts"]:
        matched_rows = []
        for (route, number), items in matched.items():
            if base not in items or arm not in items:
                continue
            a, b = items[base], items[arm]
            row = pair(route, number, base, arm, a, b, design["quality"])
            row.update(time_p95_reduction_pct=100.*(1.-b["p95_time_m"]/a["p95_time_m"]),
                       arc_p95_reduction_pct=100.*(1.-b["p95_arclength_m"]/a["p95_arclength_m"]),
                       earlier_10cm_ms=1000.*(a["first_10cm_s"]-b["first_10cm_s"]),
                       rmse_delta_m=b["rmse_m"]-a["rmse_m"], peak_delta_m=b["peak_m"]-a["peak_m"],
                       max_waypoint_delta_m=b["max_nearest_waypoint_m"]-a["max_nearest_waypoint_m"],
                       tilt_delta_deg=b["peak_tilt_deg"]-a["peak_tilt_deg"],
                       predicted_earlier_ms=1000.*(a["predicted_confirm_s"]-b["predicted_confirm_s"]),
                       predicted_p95_reduction_pct=100.*(1.-b["predicted_p95_m"]/a["predicted_p95_m"]),
                       extra_planning_budget_s=b["increment_s"]-a["increment_s"])
            matched_rows.append(row)
        contrasts[base+"_vs_"+arm] = summarize_pairs(matched_rows, design["rounds"])
        pairs.extend(matched_rows)
    return pairs, contrasts


def increment(task, arm):
    # Measured stage costs for an offline planning batch. Not a first-request latency.
    values = task["stages_wall_s"]
    if "shared_cost" in task:
        shared = task["shared_cost"]
        if arm in ("g0", "g2"):
            return 0.
        cost = shared["initialize"] + shared["coarse"] + shared["minimum"]
        if arm in ("rapid", "guarded"):
            cost += shared["rapid"]
        if arm in ("uniform", "curvature", "precision", "attitude3", "attitude6"):
            cost += shared["equal_controls"]
        if arm in ("curvature", "precision"):
            cost += shared[arm]
        if arm in ("attitude3", "attitude6", "guarded", "balanced"):
            cost += task["initialize_wall_s"] + values["comparators"]
            if arm in ("guarded", "balanced"):
                cost += values["balanced"]
            if arm == "guarded":
                cost += values["guarded"]
            if arm in ("attitude3", "attitude6"):
                cost += values["attitude_first3" if arm == "attitude3" else "attitude"]
        return cost
    if arm == "g2":
        return 0.
    cost = task["initialize_wall_s"] + values["coarse"]
    if arm != "anchor":
        cost += values["minimum"]
    if arm in ("rapid", "precision", "curvature"):
        cost += values[arm]
    if arm in ("anchor", "uniform", "precision", "curvature"):
        cost += values["equal_controls"]
    return cost


def verify(folder):
    design, ledger = (read_json(folder/p) for p in ("design.json", "campaign.json"))
    digest = provenance(folder/"design.json")["sha256"]
    if (not ledger.get("finished") or design["task"] != "g4_refined" or ledger["design_sha256"] != digest
            or digest != (folder/"design.sha256").read_text("ascii")):
        raise ValueError("Incomplete ledger or changed design")
    for item in design["sources"]:
        if provenance(folder/"source"/item["path"])["sha256"] != item["sha256"]:
            raise ValueError("Source snapshot differs")
        if (Path(item["path"]).name == Path(__file__).name
                and item != provenance(Path(__file__).resolve())):
            raise ValueError("Use the frozen verifier for the attitude campaign")
    for item in design["inputs"]:
        if provenance(ROOT/item["path"]) != item:
            raise ValueError("Input changed")
    frozen = read_json(folder/"frozen.json")
    if any(design[k] != v for k, v in frozen.items() if k not in ("inputs", "routes")):
        raise ValueError("Changed protocol after planning")
    if list(ledger["results"]) != [key for key, *_ in schedule(design)]:
        raise ValueError("Unexpected flight schedule")
    if list(design["catalog"]) != list(design["routes"]):
        raise ValueError("Dropped route")
    counts, attempts, errors = Counter(), Counter(), Counter()
    by_arm, fingerprints = defaultdict(Counter), defaultdict(set)
    runs, matched, seen = {}, defaultdict(dict), set()
    records, receipts = [], []
    for route, task in design["routes"].items():
        if task["status"] == "rejected":
            if task["order"]:
                raise ValueError("Rejected route was flown")
            counts["planning_rejected"] += len(design["arms"])*design["rounds"]
            for arm in design["arms"]:
                by_arm[arm]["planning_rejected"] += design["rounds"]
        elif task["status"] != "ready" or sorted(task["order"]) != sorted(design["arms"]):
            raise ValueError("Incomplete ablation or invalid task")
    for key, route, task, arm in schedule(design):
        ref = task["references"][arm]
        number = int(key.split("/")[0])
        history = ledger["results"][key]
        if not history or len(history)>2 or any(r.get("run") for r in history[:-1]):
            raise ValueError("Unexpected restart after a flight")
        for i, entry in enumerate(history):
            completed_trial(entry)
            attempts[entry["status"]] += 1
            if entry.get("run"):
                path = Path(entry["run"]).resolve()
                if path in seen or read_json(path/"live_manifest.json")["plan"] != ref["plan"]:
                    raise ValueError("Duplicate run or changed flight reference")
                seen.add(path)
                if (path/"trace.json").is_file():
                    audit = audit_trial(path)
                    if audit["passed"] != (entry["status"] == "passed"):
                        raise ValueError("Changed acceptance outcome")
            receipts.append(dict(key=key, attempt=i+1, status=entry["status"], run=entry.get("run"),
                                 safe_landing=entry.get("safe_landing"), runtime_closed=entry["runtime_closed"],
                                 error=entry.get("runtime_error") or entry.get("audit", {}).get("error")))
        entry = history[-1]
        if not entry.get("run"):
            raise ValueError("Missing final flight")
        status = entry["status"]
        forecast = ref["predicted"]
        result = dict(route=route, round=number, arm=arm, status=status, attempts=len(history), run=entry["run"],
                      reference_s=ref["duration_s"], selected=ref.get("selected"), fallback=ref.get("fallback"),
                      predicted_confirm_s=forecast["confirm_s"], predicted_p95_m=forecast["p95_m"],
                      error=receipts[-1]["error"], increment_s=increment(task, arm))
        if status == "passed":
            data = measure(path, ref, entry)
            data.update(details(path, entry, ref, data))
            data.update({k: result[k] for k in ("fallback", "predicted_confirm_s", "predicted_p95_m", "increment_s")})
            runs[key] = data
            fingerprints[route].add(data["condition"])
            result.update({k: v for k, v in data.items() if not isinstance(v, (dict, list))})
            if data["observed"] and data["confirm_s"] is not None:
                matched[route, number][arm] = data
            else:
                status = "unconfirmed"
        else:
            errors[result["error"] or entry.get("audit_error", "unclassified")] += 1
        counts[status] += 1
        by_arm[arm][status] += 1
        result["status"] = status
        records.append(result)
    requested = len(design["routes"])*len(design["arms"])*design["rounds"]
    if any(len(values)>1 for values in fingerprints.values()) or sum(counts.values()) != requested:
        raise ValueError("Mixed conditions or incomplete denominator")
    pairs, contrasts = compare(design, matched)
    summary = dict(requested=requested, stage=design["stage"], outcomes=dict(counts),
                   attempts=dict(attempts), by_arm=dict(by_arm), failures=dict(errors),
                   flights=len(seen), audited=len(runs), reexits=sum(v["reexit"] is True for v in runs.values()))
    report = dict(**summary, runs=runs, contrasts=contrasts, design_sha256=digest,
                  planning_wall_s={route: task["planning_wall_s"] for route, task in design["routes"].items()},
                  campaign=provenance(folder/"campaign.json"), verifier=provenance(Path(__file__).resolve()))
    keys = list(dict.fromkeys(k for row in records for k in row))
    write_csv(folder/"runs.csv", [{key: row.get(key) for key in keys} for row in records])
    write_csv(folder/"attempts.csv", receipts)
    write_csv(folder/"pairs.csv", pairs)
    write_json(folder/"verified.json", report)
    print(summary)
    for key, item in contrasts.items():
        all_pairs, strict = item["all"], item["same_quality"]
        print(key, all_pairs["pairs"], strict["pairs"],
              {k: round(v, 3) for k, v in all_pairs["medians"].items() if k in
               ("earlier_ms", "earlier_pct", "p95_reduction_pct", "duration_delta_s")})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder.resolve())
