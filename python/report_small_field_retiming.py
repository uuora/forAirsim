"""Export the small-field paired campaign and replay it from local files."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
from urllib.parse import quote

import numpy as np

from scipy.interpolate import BPoly


ROOT = Path(__file__).resolve().parents[1]
ROUTE_NAMES = {"s": "S 型", "u-turn": "U 型回转", "arch": "三维拱形"}
GEOMETRY_NAMES = {"hermite": "Hermite", "bezier": "Bézier", "bspline": "七次 B 样条"}
ARMS = ("ordinary", "toppquad")


def read(path):
    return json.loads(path.read_bytes())


def link(target, directory):
    return quote(Path(os.path.relpath(target, directory)).as_posix())


def load_flight(directory, trial):
    if trial is None:
        return dict(status="未运行", samples=[], passed=False, landed=False), None, None

    run = Path(trial["run"])
    summary = read(run / "summary.json")
    manifest = read(run / "live_manifest.json")
    states = read(run / "trace.json")["states"]
    assert len(states) == summary["samples"]
    events = {event["stage"]: event for event in summary["preparation_events"]}
    validation = Path(events["PLANNING_STARTED"]["output"]) / "validation.json" if "PLANNING_STARTED" in events else None
    plan = read(validation) if validation and validation.is_file() else None
    metrics = trial.get("metrics", {})
    timing = summary.get("planning_pipeline_timings") or {}
    planning_s = timing.get("parent_request_to_collect_s")
    if planning_s is None and "PLANNING_STARTED" in events:
        stopped = events.get("PLANNING_REJECTED") or events.get("PLANNING_CANCELLED")
        if stopped:
            planning_s = stopped["host_monotonic_s"] - events["PLANNING_STARTED"]["host_monotonic_s"]
    first_timestamp = states[0]["sim_timestamp_ns"] if states else 0
    samples = [
        [(state["sim_timestamp_ns"] - first_timestamp) * 1e-9,
         *state["position_zup_m"], *state["reference_position_zup_m"],
         math.hypot(*state["velocity_zup_mps"]), math.dist(state["position_zup_m"], state["reference_position_zup_m"]),
         state["tilt_deg"]]
        for state in states
    ]
    if trial["passed"]:
        assert plan and plan["validation"]["model_feasible"]
        assert metrics["tracking_time_s"] == samples[-1][0]
    planner_error = (trial["error"] or "").startswith("规划失败，详见planner.log")
    status = ("通过" if trial["passed"] else
              "参考预检拒绝" if "PLANNING_REJECTED" in events else
              "规划求解失败" if planner_error else
              "跟踪未通过" if samples else "跟踪前结束")
    candidates = plan["retiming_candidates"] if plan else []
    reference = plan["validation"].get("reference_checks", {}) if plan else {}
    command_slew_bounds = [row["validation"]["nominal_command_bounds"][1] for row in candidates
                           if "nominal_command_bounds" in row["validation"]]
    links = {name: link(path, directory) for name, path in {
        "状态 CSV": run / "states.csv", "原始遥测": run / "trace.json",
        "飞行回执": run / "summary.json", "规划回执": validation,
        "规划日志": run / "planner.log",
    }.items() if path and path.is_file()}
    return dict(status=status, error=trial["error"], passed=trial["passed"], landed=trial["safe_landing"],
                fingerprint=manifest["condition_fingerprint"], samples=samples, links=links,
                tracking_s=metrics.get("tracking_time_s"), planning_s=planning_s,
                reference_s=manifest.get("effective_duration_s"),
                reference_peak_speed_mps=reference.get("peak_speed_mps"),
                reference_peak_acceleration_mps2=reference.get("peak_acceleration_mps2"),
                retiming_fraction=plan.get("retiming_fraction") if plan else None,
                rmse_m=metrics.get("rmse_position_m"),
                speed_mps=metrics.get("measured_peak_speed_mps"), peak_error_m=metrics.get("max_position_error_m"),
                tilt_deg=metrics.get("peak_tilt_deg"), gap_s=metrics.get("max_sample_gap_s"),
                waypoints=metrics.get("waypoint_results", []), terminal=metrics.get("terminal_hold"),
                failures=[name for name, passed in trial.get("checks", {}).items() if not passed],
                planning_feasible=plan["validation"]["model_feasible"] if plan else None,
                candidate_count=len(candidates) if plan else None,
                feasible_candidates=sum(candidate["validation"]["model_feasible"] for candidate in candidates)
                if plan else None,
                minimum_nominal_slew_bound_mps2=min(command_slew_bounds, default=None),
                nominal_slew_limit_mps2=plan["validation"].get("nominal_command_limits", [None, None])[1]
                if plan and plan["validation"].get("nominal_reserve_enforced", True) else None), manifest, plan


def segments(ordinary, adjusted):
    """Read executed-reference clocks from receipts and sample the selected blend."""
    if not (ordinary and adjusted):
        return [], []
    profile = adjusted.get("retiming_profile")
    fraction = adjusted.get("retiming_fraction")
    if fraction is None and (not profile or profile["mode"] != "segmented"):
        return [], []
    ordinary_times = np.array([0., *[row["arrival_time_s"] for row in ordinary["waypoint_times"]]])
    adjusted_times = np.array([0., *[row["arrival_time_s"] for row in adjusted["waypoint_times"]]])
    assert len(ordinary_times) == len(adjusted_times)
    phase_map = None
    if profile:
        assert profile["mode"] == "segmented"
        assert np.allclose(profile["phase_knots_s"], ordinary_times, rtol=0, atol=1e-9)
        phase_map = BPoly.from_derivatives(profile["phase_knots_s"],
                                           [[weight, 0., 0.] for weight in profile["fractions"]],
                                           extrapolate=False)
    legs, curve = [], []
    for i, (old, new) in enumerate(zip(np.diff(ordinary_times), np.diff(adjusted_times))):
        phase = np.linspace(ordinary_times[i], ordinary_times[i+1], 41)
        alpha = phase_map(phase) if phase_map is not None else np.full(41, fraction)
        curve.extend([[i + k / 40, float(a)] for k, a in enumerate(alpha) if not i or k])
        legs.append(dict(segment=i+1, baseline_s=float(old), adjusted_s=float(new),
                         delta_s=float(new-old), delta_pct=float((new/old-1)*100),
                         alpha_start=float(alpha[0]), alpha_end=float(alpha[-1])))
    assert math.isclose(sum(row["delta_s"] for row in legs), adjusted_times[-1] - ordinary_times[-1], abs_tol=1e-9)
    return legs, curve


def build(directory, *, link_directory=None):
    link_directory = directory if link_directory is None else link_directory
    design = read(directory / "design.json")
    assert hashlib.sha256(Path(design["source_design"]).read_bytes()).hexdigest() == design["source_design_sha256"]
    campaign_path = directory / "campaign.json"
    campaign = read(campaign_path) if campaign_path.is_file() else {}
    campaign = campaign.get("batches", campaign)
    retries_path = directory / "retries.json"
    retries = read(retries_path) if retries_path.is_file() else []
    retry_reports = {(entry["route"], entry["geometry"]): entry["report"] for entry in retries}
    geometries = design.get("geometry_names", GEOMETRY_NAMES)
    route_names = design.get("route_names", ROUTE_NAMES)
    pairs = []
    for route, coords in design["routes"].items():
        receipt = campaign.get(route, {}).get("report")
        flights = read(Path(receipt) / "audit.json")["flights"] if receipt else []
        by_method = {flight["method"]: flight for flight in flights}
        assert len(by_method) == len(flights)
        for geometry, geometry_name in geometries.items():
            trial_data = [load_flight(link_directory, by_method.get(f"{geometry}_{arm}")) for arm in ARMS]
            (ordinary, ordinary_manifest, ordinary_plan), (auto, auto_manifest, auto_plan) = trial_data
            for arm, manifest, plan in zip(ARMS, (ordinary_manifest, auto_manifest), (ordinary_plan, auto_plan)):
                if not manifest:
                    continue
                actual = manifest["plan"]["route"]
                assert actual["waypoints"] == coords["waypoints"] and actual["start"] == coords["start"]
                if plan:
                    assert plan["group_id"] == f"{geometry}_{arm}"
                    assert plan["route"]["small_field"] == actual["small_field"]
            geometry_match = None
            if ordinary_plan and auto_plan:
                auto_base = (auto_plan["timed_segments"] if auto_plan.get("retiming_fraction") == 0.
                             else auto_plan["base_timed_segments"])
                geometry_match = ordinary_plan["timed_segments"] == auto_base
            if geometry_match is False:
                raise ValueError(f"不同的基础路径 {route}/{geometry}")
            both_tracked = bool(ordinary["samples"] and auto["samples"])
            conditions_match = ordinary["fingerprint"] == auto["fingerprint"] if both_tracked else None
            legs, profile = segments(ordinary_plan, auto_plan)
            delta = (auto["tracking_s"] - ordinary["tracking_s"]
                     if conditions_match and geometry_match and ordinary["passed"] and auto["passed"] else None)
            pairs.append(dict(route=route, route_name=route_names[route], geometry=geometry, geometry_name=geometry_name,
                              points=[coords["start"], *coords["waypoints"]], ordinary=ordinary, toppquad=auto,
                              same_geometry=geometry_match, same_tracking_conditions=conditions_match,
                              tracking_delta_s=delta, tracking_delta_pct=100*delta/ordinary["tracking_s"]
                              if delta is not None else None, segments=legs, alpha=profile))
            if report := retry_reports.get((route, geometry)):
                retest_trial, = read(Path(report) / "audit.json")["flights"]
                assert retest_trial["method"] == f"{geometry}_toppquad"
                retest, retest_manifest, retest_plan = load_flight(link_directory, retest_trial)
                retest_conditions = (retest["fingerprint"] == ordinary["fingerprint"]
                                     and retest_manifest["source_sha256"] == ordinary_manifest["source_sha256"])
                retest_geometry = bool(retest_plan and ordinary_plan["timed_segments"] == retest_plan["base_timed_segments"])
                retry_legs, retry_alpha = segments(ordinary_plan, retest_plan)
                retry_delta = (retest["tracking_s"] - ordinary["tracking_s"]
                               if retest_conditions and retest_geometry and ordinary["passed"] and retest["passed"] else None)
                pairs[-1]["retry"] = dict(toppquad=retest, same_tracking_conditions=retest_conditions,
                                          same_geometry=retest_geometry, segments=retry_legs, alpha=retry_alpha,
                                          tracking_delta_s=retry_delta,
                                          tracking_delta_pct=100*retry_delta/ordinary["tracking_s"]
                                          if retry_delta is not None else None)
    trials = [pair[arm] for pair in pairs for arm in ARMS]
    stats = dict(requested=len(design["routes"]) * len(design["jobs"]),
                 recorded=sum(trial["status"] != "未运行" for trial in trials),
                 tracked=sum(bool(trial["samples"]) for trial in trials),
                 passed=sum(trial["passed"] for trial in trials), landed=sum(trial["landed"] for trial in trials),
                 matched=sum(pair["tracking_delta_s"] is not None for pair in pairs),
                 retries=len(retries),
                 retries_passed=sum(pair["retry"]["toppquad"]["passed"] for pair in pairs if "retry" in pair))
    return dict(pairs=pairs, stats=stats, batch=directory.name,
                aggregate=aggregate(pairs) if design.get("aggregate_results") or len(design["routes"]) == 30 else [])


def combine(directory, sources):
    """Share the route selector while retaining the source of every pair."""
    designs = [read(source / "design.json") for source in sources]
    common = ("source_design_sha256", "routes", "route_names", "small_field")
    if any(design[key] != designs[0][key] for design in designs[1:] for key in common):
        raise ValueError("批次航线或冻结场地条件不同")
    names = {}
    pairs = []
    totals = {}
    batches = []
    for source, design in zip(sources, designs):
        current_names = design["geometry_names"]
        if names.keys() & current_names.keys():
            raise ValueError("合并批次中存在重复的基线方法")
        names.update(current_names)
        data = build(source, link_directory=directory)
        for pair in data["pairs"]:
            pair["source_batch"] = data["batch"]
        pairs.extend(data["pairs"])
        for key, count in data["stats"].items():
            totals[key] = totals.get(key, 0) + count
        batches.append(dict(name=data["batch"], geometry_names=current_names, stats=data["stats"],
                            design=link(source / "design.json", directory),
                            audit_directory=link(source, directory)))
    directory.mkdir(parents=True, exist_ok=True)
    design = dict(designs[0], geometry_names=names, source_batches=batches,
                  jobs=[job for schedule in designs for job in schedule["jobs"]])
    (directory / "design.json").write_text(json.dumps(design, ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(pairs=pairs, stats=totals, batch=directory.name, source_batches=batches, aggregate=aggregate(pairs))


def aggregate(pairs):
    """Use shared successful pairs for measured time changes and all trials for pass rates."""

    groups = defaultdict(list)
    for pair in pairs:
        count = len(pair["points"]) - 2
        groups[pair["geometry"], "all"].append(pair)
        groups[pair["geometry"], str(count)].append(pair)

    def middle(values):
        values = [x for x in values if x is not None]
        return median(values) if values else None

    output = []
    for (method, waypoint_count), group in groups.items():
        matched = [pair for pair in group if pair["tracking_delta_s"] is not None]
        arms = {}
        for arm in ARMS:
            trials = [pair[arm] for pair in group]
            arms[arm] = dict(
                recorded=sum(trial["status"] != "未运行" for trial in trials),
                tracked=sum(bool(trial["samples"]) for trial in trials),
                passed=sum(trial["passed"] for trial in trials),
                planning_rejected=sum(trial["status"] == "参考预检拒绝" for trial in trials),
                failure_counts=dict(Counter(trial["error"] or trial["status"] for trial in trials
                                           if not trial["passed"] and trial["status"] != "未运行")),
                planning_median_s=middle(trial.get("planning_s") for trial in trials),
                matched_tracking_median_s=middle(pair[arm]["tracking_s"] for pair in matched),
                matched_peak_speed_median_mps=middle(pair[arm]["speed_mps"] for pair in matched),
                matched_peak_tilt_median_deg=middle(pair[arm]["tilt_deg"] for pair in matched),
            )
        planning_added = [pair["toppquad"]["planning_s"] - pair["ordinary"]["planning_s"]
                          if pair["toppquad"]["planning_s"] is not None and pair["ordinary"]["planning_s"] is not None
                          else None for pair in matched]
        total_added = [extra + pair["tracking_delta_s"] for pair, extra in zip(matched, planning_added)
                       if extra is not None]
        output.append(dict(
            geometry=method, geometry_name=group[0]["geometry_name"], waypoint_count=waypoint_count,
            **({"source_batch": group[0]["source_batch"]} if "source_batch" in group[0] else {}),
            route_count=len(group), ordinary=arms["ordinary"], toppquad=arms["toppquad"],
            matched=len(matched), faster=sum(pair["tracking_delta_s"] < 0 for pair in matched),
            reference_saved_median_s=middle(pair["ordinary"]["reference_s"] - pair["toppquad"]["reference_s"]
                                            for pair in matched),
            tracking_saved_median_s=middle(-pair["tracking_delta_s"] for pair in matched),
            saving_rate_median_pct=middle(-pair["tracking_delta_pct"] for pair in matched),
            planning_added_median_s=middle(planning_added),
            total_added_median_s=middle(total_added),
            total_faster=sum(delta < 0 for delta in total_added),
            efficiency_median=middle(-pair["tracking_delta_s"] / extra
                                    for pair, extra in zip(matched, planning_added) if extra is not None and extra > 0),
        ))
    return output


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def render(directory, sources=()):
    data = combine(directory, sources) if sources else build(directory)
    pairs = data["pairs"]
    flight_fields = ["route", "geometry", "arm", "attempt", "status", "passed", "landed", "reference_s",
                     "reference_peak_speed_mps", "reference_peak_acceleration_mps2", "retiming_fraction", "tracking_s",
                     "planning_s", "speed_mps", "rmse_m", "peak_error_m", "tilt_deg", "gap_s", "error", "fingerprint"]
    segment_fields = ["route", "geometry", "attempt", "status", "segment", "baseline_s", "adjusted_s", "delta_s",
                      "delta_pct", "alpha_start", "alpha_end"]
    pair_keys = ["route", "geometry", "same_geometry", "same_tracking_conditions", "tracking_delta_s", "tracking_delta_pct"]
    if sources:
        for fields in (flight_fields, segment_fields, pair_keys):
            fields.insert(2, "source_batch")
    write_csv(directory / "flights.csv", flight_fields,
              [dict(route=p["route"], geometry=p["geometry"], source_batch=p.get("source_batch"),
                    arm=arm, attempt="initial", **p[arm])
               for p in pairs for arm in ARMS] +
              [dict(route=p["route"], geometry=p["geometry"], source_batch=p.get("source_batch"),
                    arm="toppquad", attempt="retry", **p["retry"]["toppquad"])
               for p in pairs if "retry" in p])
    write_csv(directory / "segments.csv", segment_fields,
              [dict(route=p["route"], geometry=p["geometry"], source_batch=p.get("source_batch"),
                    attempt=attempt, status=variant["toppquad"]["status"], **leg)
               for p in pairs for attempt, variant in (("initial", p), ("retry", p.get("retry")))
               if variant for leg in variant["segments"]])
    audit = dict(data["stats"], pairs=[{key: pair[key] for key in pair_keys} for pair in pairs])
    if sources:
        audit["source_batches"] = data["source_batches"]
    audit["retry_pairs"] = [
        dict(route=p["route"], geometry=p["geometry"], passed=p["retry"]["toppquad"]["passed"],
             landed=p["retry"]["toppquad"]["landed"], **{key: p["retry"][key] for key in (
                 "same_geometry", "same_tracking_conditions", "tracking_delta_s", "tracking_delta_pct")})
        for p in pairs if "retry" in p
    ]
    (directory / "pair_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    if data["aggregate"]:
        (directory / "aggregate.json").write_text(
            json.dumps(dict(stats=data["stats"], rows=data["aggregate"]), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    web = Path(__file__).with_name("small_field_retiming_web")
    bundle = ROOT / ".runtime/route-replay-3d.js"
    template = (web / "index.html").read_text(encoding="utf-8")
    script = (web / "replay.js").read_text(encoding="utf-8")
    html = template.replace("/*REPLAY*/", script).replace("/*SCENE3D*/",
        bundle.read_text(encoding="utf-8") if bundle.is_file() else "")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (directory / "index.html").write_text(html.replace("/*DATA*/", payload), encoding="utf-8")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--source", type=Path, action="append", default=[],
                        help="Include this campaign in the combined report")
    args = parser.parse_args()
    directory = args.directory.resolve()
    sources = [path.resolve() for path in args.source]
    if directory in sources:
        parser.error("Report output must differ from its source campaigns")
    print(json.dumps(render(directory, sources), ensure_ascii=False))
