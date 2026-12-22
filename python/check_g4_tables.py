"""Recompute G4 paired medians and audit the published tables without running AirSim."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from g4_continuation_evidence import check_recovery
from g4_route_evidence import breakdown, host_timestamp, route_effects
from trajectory_research.g4_field_guard import clearances, field_guard


LOCKED_HOLDOUT = "1e788e3f43d320b609fbcd942e4e0270e5436d6cb8e599c9ad995b891d77be87"
EXPORTS = ("runs.csv", "pairs.csv", "attempts.csv", "timing.csv", "route_effects.csv", "sensitivity.json",
           "diagnosis.json", "phase_times.csv", "prediction_errors.csv")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(file):
    with file.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(x in "abcdef0123456789" for x in value)


def checked_number(measured, expected, name):
    require(isfinite(float(measured)) and isclose(float(measured), float(expected), abs_tol=1e-6, rel_tol=1e-8),
            f"{name} does not match the table")


def check_group(label, group, pairs):
    routes = defaultdict(list)
    for row in pairs:
        routes[row["route"]].append(row)
    require(group["pairs"] == len(pairs) and set(routes) == set(group["per_route"])
            and group["routes"] == len(routes), f"{label} count mismatch")
    require(group["earlier"] == sum(float(x["earlier_ms"])>0. for x in pairs)
            and group["p95_wins"] == sum(float(x["p95_reduction_pct"])>0. for x in pairs)
            and group["fallbacks"] == sum(bool(x["fallback"]) for x in pairs), "Incorrect win/fallback totals")
    if "same_quality_pairs" in group:
        qualified = [r for r in pairs if r["same_quality"] == "True"]
        require(group["same_quality_pairs"] == len(qualified)
                and group["earlier_and_same_quality"] == sum(float(r["earlier_ms"])>0 for r in qualified)
                and group["at_least_3pct_and_same_quality"] == sum(float(r["earlier_pct"])>=3 for r in qualified)
                and group["p95_at_least_15pct"] == sum(float(r["p95_reduction_pct"])>=15 for r in pairs),
                "Changed quality or target counts")
    require(bool(group["medians"]) == bool(routes), "Expected medians for non-empty sets only")
    for field, value in group["medians"].items():
        route_values = []
        for route, rows in routes.items():
            result = median(float(x[field]) for x in rows)
            route_values.append(result)
            checked_number(group["per_route"][route][field], result, field)
        checked_number(value, median(route_values), field)


def key_of(row):
    return f'{row["round"]}/{row["route"]}/{row["arm"]}'


def check_registration(folder, protocol, plan):
    lock = folder.parent/"preregistered.json"
    require(sha256(lock) == LOCKED_HOLDOUT, "Registration changed")
    record = read(lock)
    note = folder.parent/record["notes"]["path"].replace("\\", "/").split("/")[-1]
    require(sha256(note) == record["notes"]["sha256"], "Registered design notes changed")
    require(record["seed"] == protocol["seed"] and record["method"] == protocol["method"]
            and record["sources"] == protocol["sources"] and record["arms"] == protocol["arms"]
            and record["rounds"] == protocol["rounds"] and record["routes"] == len(plan["routes"])
            and record["response"] in protocol["inputs"], "Holdout differs from locked protocol")
    contrasts = [a+"_vs_"+b for a,b in record["contrasts"]]
    require(list(plan["contrasts"]) == contrasts, "Changed comparisons")


def check_interrupted_dispatch(folder, summary, index):
    info = summary.get("dispatch_interruption")
    digest = "0391ef0b40c9f616b91366e44c5d6a320f659dd194572230ba1e89f9fa6279b7"
    if not info:
        require(summary["design_sha256"]!=digest,"Missing interrupted holdout dispatch")
        return
    path = folder/"interruption.json"
    require(summary["design_sha256"]==digest and summary["stage"]=="holdout"
            and sha256(path)==info["receipt"]["sha256"]=="4bed6ac827a9af9fc453c49c81fd391b9c6e02d629d87909dae85968f9342587",
            "Changed holdout interruption receipt")
    receipt = read(path)
    keys = list(index)
    key = receipt["interrupted_key"]
    require(info["key"]==key==keys[204] and len(keys)==270 and info["preserved"]==204 and info["rest"]==66
            and receipt["preserved_keys"]==keys[:204] and receipt["remaining_keys"]==keys[204:]
            and receipt["original_campaign"]==info["original_campaign"]
            and receipt["design_sha256"]==digest and receipt["matching_log"] is None
            and receipt["landing_verified"] is receipt["runtime_closed_verified"] is None
            and info["dispatches_including_interruption"]==sum(summary["attempts"].values())+1,
            "Lost or repeated holdout dispatch")
    record, = receipt["interrupted_attempt"]
    require(record["status"]=="running" and not record.get("run") and record["started"]==info["started"]
            and record["reference_duration_s"]==float(index[key]["reference_s"]), "Altered partial dispatch")
    a,b = map(host_timestamp,(info["started"],info["resumed_at"]))
    require(host_timestamp(summary["batch"]["started"])<a<host_timestamp(receipt["observed_at"])<b
            <host_timestamp(summary["batch"]["finished"]),"Invalid interruption chronology")
    checked_number(info["interval_s"],(b-a).total_seconds(),"Dispatch interval")


def verify_selection(task):
    """Reconstruct the four attitude decisions using only the frozen forecasts."""
    refs = task["references"]
    trials = {x["label"]: x for x in task["trials"]}
    require(len(trials) == len(task["trials"]), "Duplicate search label")
    for arm, start, prefix, steps in (("attitude3", "uniform", "attitude", 3),
                                     ("attitude6", "uniform", "attitude", 6),
                                     ("balanced", "g2", "balanced", 6)):
        pool = [(start, refs[start])]
        for j in range(1, steps+1):
            label = f"{prefix}_step{j}"
            if prefix == "balanced" and "balanced" in trials:
                require(trials["balanced"]["rejection"] and label not in trials, "Unexpected skipped search")
                continue
            require(label in trials, "Missing gradient step")
            step = trials[label]
            if step["predicted"] is None:
                require(step["rejection"], "Missing forecast without rejection")
                continue
            require(abs(step["duration_s"]-refs[start]["duration_s"])<=1e-7, "Changed equal-time proposal")
            pool.append((label, step))
        selected, ref = min(pool, key=lambda pair: pair[1]["predicted"]["p95_m"])
        require(refs[arm]["selected"] == selected and refs[arm]["predicted"] == ref["predicted"]
                and refs[arm]["fallback"] == (start if selected == start else None),
                "Changed equal-time selection")
    g2 = refs["g2"]
    target = g2["predicted"]

    def feasible(p):
        return (p["ordered"] and p["end_passed"] and p["observed"] and not p["limited_ticks"]
                and p["confirm_s"] is not None and p["reexit"] is False)

    candidates = [(k, refs[k]) for k in ("rapid", "balanced")]
    candidates.extend((name, row) for name, row in trials.items()
                      if name.startswith(("terminal_step", "guard_step")) and row["predicted"])
    valid = []
    for label, item in candidates:
        p = item["predicted"]
        if (feasible(target) and feasible(p) and p["p95_m"] <= min(.194, 1.025*target["p95_m"])
                and p["confirm_s"] <= target["confirm_s"]-.020+1e-8
                and item["duration_s"] <= g2["duration_s"]+1e-7):
            valid.append((label, item))
    selection, best = min(valid, default=("g2", g2), key=lambda entry: (
        entry[1]["predicted"]["confirm_s"], entry[1]["predicted"]["p95_m"], entry[1]["duration_s"]))
    guarded = refs["guarded"]
    require(guarded["selected"] == selection and guarded["predicted"] == best["predicted"]
            and guarded["fallback"] == (selection if selection in refs else None)
            and abs(guarded["duration_s"]-best["duration_s"]) <= 1e-7, "Changed guarded selection")


def check_reference(task, arms):
    refs = task["references"]
    require(set(refs) == set(arms), "Incomplete method set")
    for label, ref in refs.items():
        checks = ref["checks"]
        require(checks["passed"] and checks["terminal_reference_at_rest"] and checks["inside_field"]
                and checks["peak_speed_mps"] <= 1.60+1e-7 and checks["peak_acceleration_mps2"] <= 1.50+1e-7,
                "Reference limits changed")
        require(validate_hash(ref["trajectory_sha256"]) and validate_hash(ref["plan_sha256"]),
                "Missing plan identity")
        fallback = ref["fallback"]
        if fallback:
            require(fallback != label and (fallback in refs or (label == "rapid" and fallback == "minimum")),
                    "Unknown fallback")
            if fallback in refs:
                require(ref["plan_sha256"] == refs[fallback]["plan_sha256"]
                        and ref["trajectory_sha256"] == refs[fallback]["trajectory_sha256"]
                        and ref["predicted"] == refs[fallback]["predicted"], "Fallback identity mismatch")
        if label == "g0":
            require(ref["plan_sha256"] == task["base_sha256"], "Changed ordinary PH reference")
        elif label == "g2" or ref["plan_sha256"] == refs["g2"]["plan_sha256"]:
            solver = ref["toppquad"]
            require(solver["upstream"] == "3db181cb0c76baaa1669f859f16a83060c2ee7a0" and solver["solved"]
                    and solver["rotor_thrust_step_limit_n"] is None and solver["node_count"] == 100,
                    "Original G2 solver or constraints changed")
        else:
            expected_nodes = 100 if label == "anchor" else 133
            require(ref["clock_nodes"] == expected_nodes and ref["witness"] and ref["jumps"] <= .450001,
                    "Wrong node count or failed dynamic checks")
            if expected_nodes == 133:
                edge = ref["near_rest"]
                require(edge["time_domain_rotors"]["passed"], "Failed physical-time rotor sample check")
                for key in ("launch", "approach"):
                    limits = edge[key]
                    require(limits["max_jerk_mps3"] <= 12.000001 and limits["max_snap_mps4"] <= 300.000001
                            and limits["max_opposing_accel_mps2"] <= .200001
                            and limits["speed_variation_against_motion_mps"] <= .080001,
                            "Changed endpoint smoothness requirements")
    require(refs["rapid"]["duration_s"] <= refs["g2"]["duration_s"]+1e-7, "Rapid duration")
    if "guarded" in refs:
        guarded = refs["guarded"]
        require(abs(refs["balanced"]["duration_s"]-refs["g2"]["duration_s"]) <= 1e-7, "G2 budget")
        require(guarded["duration_s"] <= refs["g2"]["duration_s"]+1e-7, "Guarded duration")
        verify_selection(task)


def check_attempts(attempts, index, summary, stop=None):
    require(Counter(row["status"] for row in attempts) == summary["attempts"], "Incomplete attempts table")
    by_key = defaultdict(list)
    for row in attempts:
        if stop and row["key"] == stop["key"]:
            require(row["run"] == stop["run"] and row["runtime_closed"] == row["safe_landing"] == "False"
                    and row["attempt"] == "1" and row["status"] == "runtime_failed"
                    and row["error"] == stop["error"], "Changed failed takeoff receipt")
        else:
            require(row["runtime_closed"]=="True" and (not row["run"] or row["safe_landing"]=="True"),
                    "Missing safe release")
        by_key[row["key"]].append(row)
    require(list(by_key) == list(index), "Wrong attempt keys or order")
    for k, row in index.items():
        records = by_key[k]
        require(len(records) == int(row["attempts"]) and 1 <= len(records) <= 2
                and [int(r["attempt"]) for r in records] == list(range(1,len(records)+1))
                and not any(r["run"] for r in records[:-1]) and row["run"]
                and records[-1]["run"] == row["run"], "Unaccounted launch or incorrect retry")
        expected = "passed" if row["status"] == "unconfirmed" else row["status"]
        require(records[-1]["status"] == expected, "Changed final status")


def check_boundary(folder, events, row, sample):
    key = sample["key"]
    event = events[key]
    file = folder/"boundary"/(key.replace("/","_")+".json")
    require(sha256(file)==sample["tracking_fault_sha256"] and read(file)==event["fault"],
            "Changed rejected sample")
    fault = event["fault"]
    point,prev,reference = fault["position_zup_m"],event["previous_position"],event["reference_at_fault"]
    guard = field_guard(clearances(point,point))
    require(guard == event["guard"] and not guard["accepted"]
            and field_guard(clearances(prev,prev))["accepted"]
            and field_guard(clearances(reference,reference))["accepted"]
            and fault["reason"]==row["error"] and row["status"]=="tracking_failed"
            and "超出实验区" in fault["reason"] and 0. < fault["sample_gap_s"] <= .1,
            "Boundary evidence or classification changed")
    stamp = fault["sim_timestamp_ns"]
    checked_number(sample["fault_ms"],1000.*fault["sample_gap_s"],"Fault sample interval")
    checked_number(sample["fault_ms"],(stamp-event["previous_stamp_ns"])*1e-6,"Fault clock")
    checked_number(sample["fault_time_s"],(stamp-event["first_stamp_ns"])*1e-9,"Fault time")


def check_outputs(folder, summary, runs, pairs, stop=None):
    require(set(summary["export_sha256"]) == set(EXPORTS), "Missing exported table identity")
    for name in EXPORTS:
        require(sha256(folder/name) == summary["export_sha256"][name], f"Changed export: {name}")
    effects = route_effects(summary, runs, pairs)
    written = read_rows(folder/"route_effects.csv")
    expected = [{k: "" if v is None else str(v) for k,v in row.items()} for row in effects]
    require(written == expected, "Changed route effects")
    require(breakdown(summary, effects) == read(folder/"sensitivity.json"), "Changed sensitivity estimates")
    diagnosis = read(folder/"diagnosis.json")
    require(diagnosis["verified"] == summary["receipts"]["verified.json"]
            and diagnosis["design"]["sha256"] == summary["design_sha256"], "Mismatched diagnostic")
    timing = read_rows(folder/"timing.csv")
    require(len(timing) == len(runs), "Missing timing rows")
    if not timing:
        require(not summary["timing"], "Unexpected timing summary")
        return
    stages = Counter(r["stage"] for r in timing)
    require(stages == summary["timing"]["by_stage"], "Changed fault classification")
    boundaries = summary.get("boundary_events",{})
    require(set(boundaries)=={r["key"] for r in timing if r["stage"]=="boundary"}
            == {key_of(r) for r in runs if "超出实验区" in r["error"]}, "Missing boundary failures")
    started = len(timing)-int(stop is not None)
    require(stages["takeoff"] == int(stop is not None)
            and summary.get("reference_started",len(timing)) == started == summary["timing"]["executed"]
            and summary["timing"].get("records",len(timing)) == len(timing)
            and Counter(t["status"] for t in timing) == summary["timing"]["outcomes"],
            "Tracking denominator mismatch")
    interruption = summary.get("host_interruption")
    if interruption:
        event = interruption["event"]
        times = [host_timestamp(x) for x in
                 (interruption["started"], event["SleepTime"], event["WakeTime"], interruption["finished"])]
        require(times == sorted(times) and interruption["outcome"] == "CLOSED"
                and interruption["observed_s"] < 3. and interruption["host_gap_s"]>90.
                and interruption["sim_gap_s"] <= .10 and validate_hash(interruption["trace"]["sha256"]),
                "Invalid host interruption")
        require(any(t["key"] == event["key"] and t["stage"]=="other" and t["status"]!="passed"
                    for t in timing), "Interrupted trial counted as successful")
        checked_number(interruption["elapsed_sleep_s"], (times[2]-times[1]).total_seconds(), "OS sleep interval")
    gaps = sorted(float(t["handoff_ms"]) for t in timing if t["handoff_ms"])
    require(len(gaps)==started and gaps[0]>=0., "Missing or spurious handoff")
    pos = .95*(len(gaps)-1)
    quantile = gaps[int(pos)]+(pos-int(pos))*(gaps[min(int(pos)+1,len(gaps)-1)]-gaps[int(pos)])
    for k,v in dict(median=median(gaps), p95=quantile, maximum=gaps[-1], above_100=sum(g>100 for g in gaps)).items():
        checked_number(summary["timing"]["gap_ms"][k], v, "Handoff "+k)
    for sample,row in zip(timing,runs):
        require(sample["key"] == key_of(row) and sample["run"] == row["run"]
                and sample["status"] == ("passed" if row["status"]=="unconfirmed" else row["status"]),
                "Missing flight identity")
        checked_number(sample["reference_s"], row["reference_s"], "Timing reference")
        if stop and sample["key"] == stop["key"]:
            require(sample["stage"] == "takeoff" and sample["samples"] == "0"
                    and sample["states_sha256"] == stop["states_sha256"] and not any(sample[k] for k in
                        ("handoff_ms","fault_ms","fault_time_s","command_to_landed_s","cleanup_sha256",
                         "tracking_fault_sha256")), "Changed failed takeoff timing or cleanup")
            continue
        require(validate_hash(sample["cleanup_sha256"]) and sample["stage"] != "takeoff",
                "Missing cleanup identity")
        if row["status"] in ("passed", "unconfirmed"):
            require(sample["stage"] == "passed" and sample["states_sha256"] == row["csv_sha256"],
                    "Unmatched time series")
            checked_number(sample["handoff_ms"], row["handoff_ms"], "First sample gap")
            checked_number(sample["poll_lock_ms"], row["max_poll_lock_ms"], "Batch lock time")
        elif sample["stage"] == "boundary":
            check_boundary(folder,boundaries,row,sample)
        elif sample["stage"] in ("handoff", "tracking", "observation"):
            require(validate_hash(sample["tracking_fault_sha256"]) and float(sample["fault_ms"])>100,
                    "No saved evidence of the timing fault")
            stage = ("handoff" if float(sample["handoff_ms"])>100. else
                     "tracking" if float(sample["fault_time_s"]) <= float(row["reference_s"]) else "observation")
            require(stage == sample["stage"], "Wrong fault stage")


def check_table(folder):
    summary = read(folder/"summary.json")
    runs = read_rows(folder/"runs.csv")
    pairs = read_rows(folder/"pairs.csv")
    index = {key_of(row): row for row in runs}
    require(len(runs) == len(index) == summary["flights"], "Duplicate or missing run")
    require(len({x["run"] for x in runs}) == len(runs), "Reused flight log")
    outcomes = Counter(x["status"] for x in runs)
    rejected = summary["outcomes"].get("planning_rejected", 0)
    if rejected:
        outcomes["planning_rejected"] = rejected
    require(dict(outcomes) == summary["outcomes"] and sum(outcomes.values()) == summary["requested"],
            "Request denominator mismatch")
    retry_count = sum(int(row["attempts"])-1 for row in runs)
    require(sum(summary["attempts"].values()) == len(runs)+retry_count, "Retry denominator mismatch")
    require(sum(row["reexit"] == "True" for row in runs) == summary["reexits"], "Re-exit count mismatch")
    for row in runs:
        if row["status"] == "passed":
            require(validate_hash(row["csv_sha256"]), "Missing trace identity")
            require(row["reexit"] in ("True", "False"), "Unobserved re-exit")
            require(float(row["max_gap_s"]) <= .100000001 and float(row["peak_tilt_deg"]) <= 20.+1e-7,
                    "Exceeded sample or tilt limit")
            if "handoff_ms" in row:
                require(0. <= float(row["handoff_ms"]) <= 100., "First frame outside the safety gate")
                require(float(row["final_frame_m"]) <= .25 and float(row["final_frame_speed_mps"]) <= .50,
                        "Original end frame did not qualify")
                require(row["ordered"] == row["observed"] == row["end_passed"] == "True"
                        and float(row["post_end_s"]) >= 3.-1e-9 and float(row["heading_change_rad"]) <= 1e-8,
                        "Missing observation or changed terminal rules")
                require(float(row["hit_s"]) <= float(row["set_s"]) <= float(row["confirm_s"])-.5+1e-9
                        and float(row["confirm_s"])-float(row["set_s"]) <= .5+float(row["max_gap_s"])+1e-9,
                        "Inconsistent confirmation timing")
                require(float(row["max_nearest_waypoint_m"]) <= .30
                        and validate_hash(row["condition"]), "Unqualified route")
                checked_number(row["duration_s"], row["reference_s"], "Reference end time")
                gap = float(row["original_check_s"])-float(row["reference_s"])
                require(-1e-9 <= gap <= float(row["max_gap_s"])+1e-9, "Shifted end frame")
                require(bool(row["first_exit_s"]) == (row["reexit"]=="True"), "Missing or unexpected exit")
                if row["first_exit_s"]:
                    require(float(row["first_exit_s"])>float(row["confirm_s"]), "Exit preceded confirmation")
        elif row["status"] != "unconfirmed":
            require(not row["p95_m"] and not row["confirm_s"], "Scores assigned to a failed run")
    protocol = summary.get("protocol")
    rounds = protocol["rounds"] if protocol else 3
    if protocol:
        stop = check_recovery(folder, summary, index)
        check_interrupted_dispatch(folder, summary, index)
        arms = protocol["arms"]
        require(summary["requested"] == len(arms)*rounds*len(summary["routes"])
                and list(summary["routes"]) == list(protocol["catalog"]) and rounds > 0,
                "Incorrect route set or number of planned flights")
        require(protocol["observation"] == {"hold_ns":500000000, "extra_ns":3000000000}
                and protocol["heading_rule"] == "hold_command_after_accepted_frame"
                and protocol["quality"] == {"absolute_p95_m":.20,"max_p95_ratio":1.05,"max_reference_increase_s":0.},
                "Rule change")
        require(list(summary["contrasts"]) == [a+"_vs_"+b for a,b in protocol["contrasts"]],
                "Missing comparison")
        require(summary["audited"] == outcomes["passed"]+outcomes["unconfirmed"], "Changed audit total")
        expected = [f"{number}/{name}/{arm}" for number in range(1,rounds+1)
                    for name,task in summary["routes"].items()
                    for arm in (task["order"] if number%2 else task["order"][::-1])]
        require(list(index) == expected, "Execution order or schedule changed")
        n_rejected = sum(t["status"]=="rejected" for t in summary["routes"].values())
        require(rejected == n_rejected*len(arms)*rounds, "Incorrect rejection count")
        require(set(summary["by_arm"]) == set(arms), "Missing arm totals")
        for arm in arms:
            arm_status = Counter(r["status"] for r in runs if r["arm"]==arm)
            if n_rejected:
                arm_status["planning_rejected"] = n_rejected*rounds
            require(dict(arm_status) == summary["by_arm"][arm], "Changed arm outcomes")
        attempts = read_rows(folder/"attempts.csv")
        check_attempts(attempts, index, summary, stop)
        if protocol["stage"] == "holdout":
            check_registration(folder, protocol, summary)
        for i, (name, task) in enumerate(summary["routes"].items()):
            spec = protocol["catalog"][name]
            if spec and "start" in task:
                require(spec["start"] == task["start"] and spec["waypoints"] == task["waypoints"],
                        "Registered and executed waypoints differ")
            if task["status"] != "ready":
                require(task["status"] == "rejected" and not task["order"] and task["error"]
                        and not any(row["route"]==name for row in runs), "Invalid or flown rejection")
                continue
            first = i%len(arms)
            order = arms[first:]+arms[:first]
            require(task["order"] == (order[::-1] if i%2 else order), "Changed rotation")
            check_reference(task, arms)
            require(len({r["condition"] for r in runs if r["route"]==name and r["status"]=="passed"})<=1,
                    "Route has mixed conditions")
            clocks = [task["references"][arm]["duration_s"] for arm in protocol["method"]["equal_time"]]
            require(max(clocks)-min(clocks)<=1e-7, "Unmatched equal-time controls")
            for n in range(1,rounds+1):
                for arm in protocol["arms"]:
                    key = f"{n}/{name}/{arm}"
                    require(key in index, "Missing arm or repetition")
                    ref = task["references"][arm]
                    checked_number(index[key]["reference_s"], ref["duration_s"], "Reference duration")
                    require(index[key]["fallback"] == (ref["fallback"] or ""), "Unreported fallback")
                    require(index[key]["selected"] == (ref["selected"] or ""), "Selection mismatch")
                    checked_number(index[key]["predicted_p95_m"], ref["predicted"]["p95_m"], "Predicted P95")
                    if ref["predicted"]["confirm_s"] is not None:
                        checked_number(index[key]["predicted_confirm_s"], ref["predicted"]["confirm_s"],
                                       "Predicted confirmation")
    else:
        timing = read_rows(folder/"timing.csv")
        recovery = summary["recovery_audit"]
        for cohort, info in recovery["cohorts"].items():
            subset = [r for r in timing if r["cohort"]==cohort]
            require(Counter(r["stage"] for r in subset)==info["by_stage"], "Stage mismatch")
            checked_number(info["gap_ms"]["median"], median(float(r["handoff_ms"]) for r in subset), "First gap")
        require(recovery["replay_attempts_including_interruptions"] ==
                len(runs)+retry_count+len(recovery["interrupted"]), "Missing interrupted attempts")
    all_rows = defaultdict(list)
    for row in pairs:
        label = row["base"]+"_vs_"+row["arm"]
        require(label in summary["contrasts"], "Undeclared comparison")
        left = index[key_of(dict(row, arm=row["base"]))]
        right = index[key_of(row)]
        require(left["status"] == right["status"] == "passed", "Pair includes a failed run")
        if protocol:
            require(left["condition"] == right["condition"] == row["condition"], "Mixed fingerprints")
        a, b = float(left["confirm_s"]), float(right["confirm_s"])
        x, y = float(left["p95_m"]), float(right["p95_m"])
        valid = max(x,y)<=.20 and y/x<=1.05 and left["reexit"]==right["reexit"]=="False"
        require(row["same_quality"] == str(valid), "Quality decision changed")
        require(right["fallback"] == row["fallback"], "Changed fallback status")
        checks = dict(earlier_ms=(a-b)*1000., earlier_pct=100.*(1.-b/a),
                      p95_reduction_pct=100.*(1.-y/x), before_s=a, after_s=b,
                      p95_before_m=x, p95_after_m=y,
                      duration_delta_s=float(right["reference_s"])-float(left["reference_s"]))
        if protocol:
            delta = lambda k: float(right[k])-float(left[k])
            ratio = lambda k: 100.*(1.-float(right[k])/float(left[k]))
            checks.update(command_delta_s=delta("command_to_confirm_wall_s"),
                          time_p95_reduction_pct=ratio("p95_time_m"),
                          arc_p95_reduction_pct=ratio("p95_arclength_m"),
                          earlier_10cm_ms=-1000.*delta("first_10cm_s"),
                          rmse_delta_m=delta("rmse_m"), peak_delta_m=delta("peak_m"),
                          max_waypoint_delta_m=delta("max_nearest_waypoint_m"),
                          tilt_delta_deg=delta("peak_tilt_deg"),
                          predicted_earlier_ms=-1000.*delta("predicted_confirm_s"),
                          predicted_p95_reduction_pct=ratio("predicted_p95_m"),
                          extra_planning_budget_s=delta("increment_s"))
        for field, expected in checks.items():
            checked_number(row[field], expected, field)
        all_rows[label].append(row)
    for label, groups in summary["contrasts"].items():
        a, b = label.split("_vs_")
        selected = all_rows[label]
        passed = {(r["round"],r["route"],r["arm"]) for r in runs if r["status"]=="passed"}
        valid = {(n,r) for n,r,arm in passed if arm==a and (n,r,b) in passed}
        require(len(selected) == len(valid) and {(r["round"],r["route"]) for r in selected} == valid,
                "Missing or repeated common-success pair")
        counts = Counter(r["route"] for r in selected)
        quality = Counter(r["route"] for r in selected if r["same_quality"]=="True")
        check_group(label, groups["all"], selected)
        check_group(label, groups["same_quality"], [r for r in selected if quality[r["route"]]==rounds])
        if "complete" in groups:
            check_group(label, groups["complete"], [r for r in selected if counts[r["route"]]==rounds])
    if protocol:
        check_outputs(folder, summary, runs, pairs, stop)
    return dict(batch=folder.name, runs=len(runs), pairs=len(pairs), requested=summary["requested"],
                passed=outcomes["passed"], sha256=hashlib.sha256((folder/"summary.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.folders:
        print(check_table(path))
