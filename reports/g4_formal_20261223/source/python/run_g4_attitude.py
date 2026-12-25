"""Separate attitude-model G4 campaign, planned only from the parent design and fixed response."""
import argparse
from copy import deepcopy
import importlib.util
from pathlib import Path
from time import perf_counter

import numpy as np

from dual_target_control.g4_polling import BatchStatus, wait_for_status
from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from run_g4_refined import (BATCH, B_FOLDER, HEADING, OBSERVATION, QUALITY, ROOT, SOURCES, completed_trial,
                            confirm_sources, load_model, preflight as parent_preflight, provenance, read_json,
                            schedule, write_json)
from trajectory_research.g4_attitude_plan import ARMS, CONTRASTS, EQUAL, PROFILE, AttitudePlanning, guard_ok
from trajectory_research.g4_joint import from_plan
from trajectory_research.g4_refined import launch_grid
from trajectory_research.refined_plan import SOLVER, refined_witness
from trajectory_research.time_sensitivity import export_clock
from trajectory_research.toppquad import NODE_COUNT


FILES = [*SOURCES, Path(__file__).resolve(), ROOT/"python/verify_g4_refined.py",
         *[ROOT/"python/trajectory_research"/name for name in
           ("g4_attitude.py", "g4_terminal_gradient.py", "g4_attitude_plan.py")]]


def order_for(index):
    offset = index % len(ARMS)
    order = list(ARMS[offset:]+ARMS[:offset])
    return order[::-1] if index % 2 else order


def shared_cost(parent):
    timings = parent["stages_wall_s"]
    return dict(g2=parent["g2_wall_s"], initialize=parent["initialize_wall_s"],
                **{k: timings[k] for k in ("g2_checks", "coarse", "minimum", "rapid", "equal_controls",
                                             "curvature", "precision")})


def check_task(row, previous):
    refs = row["references"]
    if (set(refs) != set(ARMS) or sorted(row["order"]) != sorted(ARMS)
            or row["dynamics_model"] != previous["dynamics_model"] or row["base"] != previous["base"]):
        raise ValueError("Missing reference or changed trajectory and dynamics")
    if refs["g0"]["plan"] != previous["base"]:
        raise ValueError("Ordinary reference changed")
    for label in ("g2", "rapid", "uniform", "curvature", "precision"):
        if refs[label]["plan"] != previous["references"][label]["plan"]:
            raise ValueError("An inherited comparator was modified")
    if (np.ptp([refs[k]["duration_s"] for k in EQUAL])>1e-7
            or abs(refs["balanced"]["duration_s"]-refs["g2"]["duration_s"])>1e-7):
        raise ValueError("Equal-time comparison requires matching durations")
    guarded = refs["guarded"]
    if guarded.get("fallback") != "g2" and not guard_ok(guarded, refs["g2"]):
        raise ValueError("Guarded selection violates the predicted quality or time budget")
    base = row["base"]
    path = decode_route(base)
    grid = launch_grid(np.linspace(0., path.duration_s, NODE_COUNT), SOLVER["splits"], SOLVER["end_splits"])
    for label in ("attitude3", "attitude6", "balanced", "guarded"):
        ref = refs[label]
        plan = ref["plan"]
        fallback = ref["fallback"]
        if fallback:
            allowed = {"attitude3": ("uniform",), "attitude6": ("uniform",),
                       "balanced": ("g2",), "guarded": ("g2", "balanced", "rapid")}
            if (fallback not in allowed[label] or plan != refs[fallback]["plan"]
                    or ref["predicted"] != refs[fallback]["predicted"]):
                raise ValueError("Invalid fallback")
            continue
        clock = from_plan(plan)
        if not np.array_equal(clock.phase, grid):
            raise ValueError("Unexpected refined grid")
        curve = decode_route(plan)
        if (plan["route"] != base["route"] or not reference_checks(curve)["passed"]
                or abs(curve.duration_s-ref["duration_s"])>1e-7):
            raise ValueError("Reference or duration mismatch")
        exported = export_clock(base, path, clock, "audit")
        if any(exported[k] != plan[k] for k in ("timed_segments", "waypoint_times")):
            raise ValueError("Changed reference after export")
        evidence = refined_witness(path, clock, row["dynamics_model"], curve)
        if any(plan["g4_joint"][k] != value for k, value in evidence.items()):
            raise ValueError("Modified dynamics or discontinuity receipt")


def freeze(folder, parent, rounds):
    if rounds < 1:
        raise ValueError("Positive repetition count required")
    prior = parent_preflight(parent)
    study = dict(task="g4_refined", stage=prior["stage"], seed=prior["seed"], catalog=prior["catalog"],
                 parent=provenance(parent/"design.json"), rounds=rounds, observation=OBSERVATION,
                 heading_rule=HEADING, quality=QUALITY, method=PROFILE, arms=list(ARMS),
                 contrasts=[list(c) for c in CONTRASTS], routes={}, sources=[provenance(f) for f in FILES],
                 inputs=[provenance(parent/"design.json"), provenance(B_FOLDER/"response.json")])
    folder.mkdir(parents=True, exist_ok=False)
    for file in FILES:
        snapshot = folder/"source"/file.relative_to(ROOT)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(file.read_bytes())
    write_json(folder/"frozen.json", study)
    study["inputs"].append(provenance(folder/"frozen.json"))
    start = perf_counter()
    model = load_model(B_FOLDER)
    study["load_wall_s"] = perf_counter()-start
    for index, (name, previous) in enumerate(prior["routes"].items()):
        print("Planning", name, flush=True)
        start = perf_counter()
        row = dict(status="planning", order=[], g2_reused=previous["g2_reused"],
                   dynamics_model=previous["dynamics_model"], parent_planning_wall_s=previous["planning_wall_s"])
        study["routes"][name] = row
        planner = None
        try:
            if previous["status"] != "ready":
                raise ValueError("Parent preflight rejected: "+previous.get("error", "unknown"))
            row.update(base=previous["base"], shared_cost=shared_cost(previous))
            planner = AttitudePlanning(previous, model)
            row["initialize_wall_s"] = perf_counter()-start
            row.update(order=order_for(index), references=planner.plan())
            verify_start = perf_counter()
            check_task(row, previous)
            row.update(status="ready", check_wall_s=perf_counter()-verify_start)
        except (ValueError, RuntimeError) as exc:
            row.update(status="rejected", error=str(exc), order=[])
        if planner is not None:
            row.update(stages_wall_s=planner.wall, search=planner.log)
        row["planning_wall_s"] = perf_counter()-start
        print(name, row["status"], round(row["planning_wall_s"], 2), row.get("error", ""), flush=True)
        write_json(folder/(name+".json"), row)
    confirm_sources(study)
    write_json(folder/"design.json", study)
    (folder/"design.sha256").write_text(provenance(folder/"design.json")["sha256"], encoding="ascii")


def preflight(folder):
    study = read_json(folder/"design.json")
    digest = provenance(folder/"design.json")["sha256"]
    if (digest != (folder/"design.sha256").read_text("ascii") or study["task"] != "g4_refined"
            or study["method"] != PROFILE or study["observation"] != OBSERVATION
            or study["heading_rule"] != HEADING or study["quality"] != QUALITY
            or study["sources"] != [provenance(f) for f in FILES] or study["arms"] != list(ARMS)
            or study["contrasts"] != [list(c) for c in CONTRASTS] or study["inputs"][0] != study["parent"]):
        raise ValueError("Changed attitude protocol or inputs")
    confirm_sources(study)
    for item in study["sources"]:
        if provenance(folder/"source"/item["path"])["sha256"] != item["sha256"]:
            raise ValueError("Stored snapshot changed")
    prior = parent_preflight((ROOT/study["parent"]["path"]).parent)
    if (list(study["routes"]) != list(prior["routes"]) or study["catalog"] != prior["catalog"]
            or study["seed"] != prior["seed"]):
        raise ValueError("Changed evaluation routes")
    for index, (name, row) in enumerate(study["routes"].items()):
        if row["status"] == "ready" and row["order"] == order_for(index):
            check_task(row, prior["routes"][name])
        elif row["status"] != "rejected" or row["order"]:
            raise ValueError("Invalid route status")
    return study


def fly(folder):
    study = preflight(folder)
    spec = importlib.util.spec_from_file_location("attitude_batch", BATCH/"run.py")
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)
    batch.wait_for = wait_for_status
    file = folder/"campaign.json"
    digest = batch.digest(folder/"design.json")
    record = read_json(file) if file.exists() else dict(started=batch.now(), design_sha256=digest, results={})
    if record["design_sha256"] != digest:
        raise ValueError("Design changed since starting")
    for history in record["results"].values():
        for row in history:
            completed_trial(row)
    gains = read_json(B_FOLDER/"response.json")["training"]["gains"]
    for key, route, task, arm in schedule(study):
        history = record["results"].setdefault(key, [])
        if history and history[-1].get("run"):
            continue
        ref = task["references"][arm]
        field = ref["plan"]["route"]["small_field"]
        config = batch.configuration(field["waypoints"], field["start"])
        if config["small_field"] != field or config["geometric_tracking"] != gains:
            raise ValueError("Changed controller or field")
        config["airsim"]["require_fresh"] = True
        config["settling_observation"] = study["observation"]
        for _ in range(2-len(history)):
            row = dict(status="running", started=batch.now(), reference_duration_s=ref["duration_s"])
            history.append(row)
            batch.write(file, record)

            class RecordingRuntime(BatchStatus):
                additional_source_paths = BatchStatus.additional_source_paths + [Path(__file__).resolve()]

                def wait_closed(self, timeout=None):
                    result = super().wait_closed(timeout)
                    row.update(transition=getattr(self, "transition", {}), polling=getattr(self, "poll_metrics", {}))
                    return result

            batch.TimedRuntime = RecordingRuntime
            try:
                batch.fly(config, task["dynamics_model"], route, deepcopy(ref["plan"]), row)
            finally:
                row["finished"] = batch.now()
                batch.write(file, record)
            print(key, row["status"], row.get("runtime_error") or row.get("audit", {}).get("error"), flush=True)
            completed_trial(row)
            if row.get("run"):
                break
        if not history[-1].get("run"):
            raise RuntimeError("No completed launch after two attempts")
    record.setdefault("finished", batch.now())
    batch.write(file, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "check", "fly"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--airsim", action="store_true")
    args = parser.parse_args()
    destination = args.folder.resolve()
    if args.action == "freeze":
        if not args.parent:
            parser.error("Select a frozen parent design")
        freeze(destination, args.parent.resolve(), args.rounds)
    elif args.action == "check":
        preflight(destination)
        print("Verified parent, frozen references and added controls")
    elif args.airsim:
        fly(destination)
    else:
        parser.error("Flight requires explicit --airsim")
