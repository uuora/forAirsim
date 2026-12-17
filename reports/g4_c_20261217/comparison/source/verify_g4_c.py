"""Reconstruct the G4-C terminal events independently from the recorded SmallField CSV."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from dual_target_control.route_curve import decode_route
from run_g3_retiming import provenance, read_json, write_json
from trajectory_research.closed_loop_model import metrics
from trajectory_research.settling import OBSERVATION, settling_events


def csv_events(ticks, p, v, spec, end):
    """Independent runs-of-true computation on integer CSV timestamps."""
    rules = spec["small_field"]
    speed = np.linalg.norm(v, axis=1)
    cursor = 0
    for point in spec["waypoints"][:-1]:
        eligible = np.linalg.norm(p[cursor:end+1] - point, axis=1) <= rules["waypoint_radius_m"]
        if spec["policy"] == "pass" and rules.get("minimum_pass_speed_mps") is not None:
            eligible &= speed[cursor:end+1] >= rules["minimum_pass_speed_mps"]
        hits = np.flatnonzero(eligible)
        if not len(hits):
            raise ValueError("Missing ordered waypoint before the original terminal check")
        cursor += int(hits[0]) + 1
    distance = np.linalg.norm(p - spec["waypoints"][-1], axis=1)
    valid = (distance <= rules["terminal_position_m"]) & (speed <= rules["terminal_speed_mps"])
    if not valid[end] or ticks[-1] - ticks[end] < 3_000_000_000:
        raise ValueError("Failed original endpoint or incomplete extra observation")
    valid[:cursor] = False
    starts = np.flatnonzero(valid & ~np.r_[False, valid[:-1]])
    stops = np.flatnonzero(valid & ~np.r_[valid[1:], False])
    for a, b in zip(starts, stops):
        if ticks[b] - ticks[a] >= 500_000_000:
            confirm = int(np.searchsorted(ticks, ticks[a] + 500_000_000))
            exit_at = int(b + 1) if b + 1 < len(ticks) else None
            return int(starts[0]), int(a), confirm, exit_at
    return (int(starts[0]) if len(starts) else None), None, None, None


def measure(run, ref, row):
    manifest = read_json(run / "live_manifest.json")
    config = read_json(run / "config.json")
    summary = read_json(run / "summary.json")
    cleanup = read_json(run / "cleanup.json")
    conditions = manifest["conditions"]
    materials = dict(conditions=conditions, sources=manifest["source_sha256"])
    fingerprint = hashlib.sha256(json.dumps(materials, sort_keys=True).encode()).hexdigest()
    if (conditions.get("settling_observation") != OBSERVATION
            or fingerprint != row["fingerprint"] or fingerprint != manifest["condition_fingerprint"]
            or config["curve_experiment"]["plan"] != ref["plan"] or manifest["plan"] != ref["plan"]
            or not all(cleanup.get(k) for k in ("landed", "disarmed", "api_control_released"))
            or summary["outcome"] != "COMPLETED" or not summary["sources_unchanged"]
            or not row["audit"]["passed"] or not row["runtime_closed"] or not row["safe_landing"]):
        raise ValueError(f"Evidence mismatch in {run}")
    curve = decode_route(ref["plan"])
    if abs(curve.duration_s - ref["duration_s"]) > 1e-8:
        raise ValueError("Executed reference duration differs")
    states = read_json(run / "trace.json")["states"]
    path = run / "states.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    stamp = np.array([int(r["sim_timestamp_ns"]) for r in rows], dtype=np.int64)
    ticks = stamp - stamp[0]
    t = ticks * 1e-9
    p = np.array([[float(r[k]) for k in ("px", "py", "pz")] for r in rows])
    v = np.array([[float(r[k]) for k in ("vx", "vy", "vz")] for r in rows])
    if (not np.array_equal(stamp, [s["sim_timestamp_ns"] for s in states])
            or any(s["paused"] for s in states)
            or not np.allclose(t, [float(r["t_s"]) for r in rows], atol=1e-8, rtol=0.)
            or not np.array_equal(p, [s["position_zup_m"] for s in states])
            or not np.array_equal(v, [s["velocity_zup_mps"] for s in states])):
        raise ValueError("Paused or unmatched CSV and trace")
    end = int(np.searchsorted(t, curve.duration_s))
    if end >= len(t) or summary["metrics"]["accepted_frame_ns"] != stamp[end]:
        raise ValueError("Original endpoint missing or shifted")
    events = settling_events(stamp, p, v, curve.spec, curve.duration_s)
    indices = csv_events(ticks, p, v, curve.spec, end)
    for key, index in zip(("hit_s", "set_s", "confirm_s", "first_exit_s"), indices):
        if events[key] != (None if index is None else t[index]):
            raise ValueError(f"Event discrepancy: {key}")
    moving = t[:end+1]
    grid = np.minimum(moving, curve.duration_s)
    speed = curve.sample(grid, 1)
    speed[moving > curve.duration_s] = 0.
    quality = metrics(p[:end+1] - curve.sample(grid), v[:end+1], speed)
    command_to_confirm = None
    if indices[2] is not None:
        command_to_confirm = float(summary["metrics"]["start_to_tracking_wall_s"] + states[indices[2]]["host_elapsed_s"])
    return dict(**events, **quality, csv=provenance(path), condition=fingerprint,
                duration_s=curve.duration_s, original_check_s=float(t[end]),
                command_to_confirm_wall_s=command_to_confirm,
                post_end_s=float(t[-1]-t[end]), peak_tilt_deg=summary["metrics"]["peak_tilt_deg"],
                max_gap_s=float(np.max(np.diff(t))), last_speed_mps=float(np.linalg.norm(v[-1])))


def comparison(number, route, task, measured, design):
    arm = "probe" if design["task"] == "probe" else "bc"
    b, other = measured["b"], measured[arm]
    if b["condition"] != other["condition"]:
        raise ValueError(f"Mixed conditions for {route}")
    refs = task["references"]
    predicted = refs[arm]["predicted"]["confirm_s"] - refs["b"]["predicted"]["confirm_s"]
    delta = other["confirm_s"] - b["confirm_s"]
    cutoff = design["gate"]["minimum_change_s"]
    quality = design["quality"]
    limit = min(quality["absolute_p95_m"], b["p95_m"] * quality["max_p95_ratio"])
    same_quality = max(b["p95_m"], other["p95_m"]) <= limit and not (b["reexit"] or other["reexit"])
    return dict(round=number, route=route, fallback=task["search"].get("fallback", False),
                predicted_delta_s=predicted, measured_delta_s=delta, reduction_pct=-100. * delta / b["confirm_s"],
                direction_match=min(abs(predicted), abs(delta)) >= cutoff - 1e-9 and predicted * delta > 0.,
                same_quality=same_quality, p95_limit_m=limit, b_p95_m=b["p95_m"], other_p95_m=other["p95_m"],
                b_confirm_s=b["confirm_s"], other_confirm_s=other["confirm_s"],
                b_reexit=b["reexit"], other_reexit=other["reexit"],
                b_duration_s=b["duration_s"], other_duration_s=other["duration_s"],
                b_command_confirm_s=b["command_to_confirm_wall_s"],
                other_command_confirm_s=other["command_to_confirm_wall_s"],
                planning_wall_s=task["planning_wall_s"], condition=b["condition"])


def verify(folder):
    from run_g4_c import GATE, QUALITY, VALIDATION_ROUTES, schedule
    study = read_json(folder / "design.json")
    record = read_json(folder / "campaign.json")
    if (record["design_sha256"] != provenance(folder / "design.json")["sha256"]
            or study["observation"] != OBSERVATION or study["gate"] != GATE or study["quality"] != QUALITY):
        raise ValueError("Frozen experiment conditions differ")
    if "finished" not in record or set(record["results"]) != {key for key, *_ in schedule(study)}:
        raise ValueError("Campaign incomplete")
    runs, pairs = {}, []
    statuses = Counter()
    groups = defaultdict(dict)
    seen = set()
    unconfirmed = []
    for key, route, task, arm in schedule(study):
        attempts = record["results"][key]
        statuses.update(row["status"] for row in attempts)
        row = attempts[-1]
        if row["status"] != "passed":
            continue
        run = Path(row["run"])
        if run in seen:
            raise ValueError("Repeated run folder")
        seen.add(run)
        number = int(key.split("/")[0])
        data = measure(run, task["references"][arm], row)
        runs[key] = data
        if data["confirm_s"] is None:
            unconfirmed.append(key)
            continue
        groups[number, route][arm] = data
    for (number, route), measured in groups.items():
        task = study["routes"][route]
        if len(measured) == 2:
            pairs.append(comparison(number, route, task, measured, study))
    by_route = {}
    for route, task in study["routes"].items():
        rows = [p for p in pairs if p["route"] == route]
        if not rows:
            continue
        if len({r["condition"] for r in rows}) != 1:
            raise ValueError("Condition mismatch across repeats")
        by_route[route] = dict(pairs=len(rows), same_quality=sum(r["same_quality"] for r in rows),
                               wins=sum(r["measured_delta_s"] < 0 for r in rows),
                               fallback=rows[0]["fallback"], stage=task["stage"],
                               **{k: median(r[k] for r in rows) for k in (
                                   "measured_delta_s", "reduction_pct", "b_p95_m", "other_p95_m",
                                   "b_confirm_s", "other_confirm_s", "b_duration_s", "other_duration_s")})
    matched = [p for p in pairs if p["direction_match"]]
    signs = {p["measured_delta_s"] > 0 for p in matched}
    ranking = None
    if study["task"] == "probe":
        ranking = (set(by_route) == set(VALIDATION_ROUTES) and len(pairs) == GATE["pairs"]
                   and len(matched) >= GATE["correct"] and (not GATE["both_signs"] or len(signs) == 2))
    rejected = [route for route, task in study["routes"].items() if task["status"] == "rejected"]
    summary = dict(task=study["task"], requested=2 * len(study["routes"]) * study["rounds"],
                   rejected_routes=rejected, attempts=dict(statuses), paired=len(pairs),
                   direction_matches=len(matched), ranking_passed=ranking,
                   same_quality_pairs=sum(p["same_quality"] for p in pairs),
                   unconfirmed=unconfirmed, reexits=sum(row["reexit"] is True for row in runs.values()),
                   median_pct=median(row["reduction_pct"] for row in by_route.values()) if by_route else None)
    report = dict(**summary, routes=by_route, pairs=pairs, runs=runs, campaign=provenance(folder / "campaign.json"),
                  verifier=provenance(Path(__file__)))
    write_json(folder / "verified.json", report)
    if pairs:
        with (folder / "pairs.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
    print(summary)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder.resolve())
