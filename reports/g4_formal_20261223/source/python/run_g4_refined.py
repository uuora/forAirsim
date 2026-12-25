"""Freeze G4 endpoint refinement and timing-gradient ablations. Flight requires --airsim."""
import argparse
from copy import deepcopy
import importlib.util
from pathlib import Path
from time import perf_counter

import numpy as np

from dual_target_control.g4_polling import BatchStatus, wait_for_status
from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from run_g4_c import schedule
from run_g4_joint import (BATCH, B_FOLDER, DEV, HOLDOUT_SEED, PILOT_METHOD, ROOT, SOURCES_JOINT,
                          build_plans, confirm_sources, load_model, provenance, read_json, write_json)
from trajectory_research.g4_dynamics import check_dynamics
from trajectory_research.g4_joint import EPS, QUALITY, from_plan
from trajectory_research.g4_junctions import audit_jumps
from trajectory_research.g4_refined import launch_grid
from trajectory_research.refined_plan import (ARMS, CONTRASTS, EQUAL, METHOD, SOLVER, RefinedPlanning,
                                               rapid_eligible, refined_witness)
from trajectory_research.settling import OBSERVATION
from trajectory_research.time_sensitivity import export_clock
from trajectory_research.toppquad import NODE_COUNT, UPSTREAM, author_solver, retime_plan

PILOT = ("random-3via-10", "random-4via-07", "random-5via-10")
HEADING = "hold_command_after_accepted_frame"
SOURCES = list(dict.fromkeys([*SOURCES_JOINT, Path(__file__).resolve(), ROOT/"python/run_g3_retiming.py",
    *[ROOT/"python/dual_target_control"/name for name in (
        "runtime.py", "simulator.py", "g4_observation.py", "g4_startup.py", "g4_polling.py")],
    *[ROOT/"python/trajectory_research"/name for name in (
        "g4_refined.py", "refined_checks.py", "refined_adjoint.py", "refined_plan.py")]]))


def fresh_catalog(seed):
    """Fixed PCG64 rejection sampler using the same geometry distribution as the earlier holdout."""
    if not isinstance(seed, int) or seed <= 0 or seed == HOLDOUT_SEED:
        raise ValueError("Supply a new positive holdout seed")
    rng = np.random.Generator(np.random.PCG64(seed))
    catalog = {}
    for n in (3, 4, 5):
        for idx in range(1, 4):
            points = [np.array([4., 4., .5])]
            for draw in range(1, 10001):
                point = rng.uniform([1., 1., .65], [7., 7., 1.9]).round(3)
                leg = point-points[-1]
                distance = np.linalg.norm(leg)
                if not 1.5 <= distance <= 4.25 or np.min(np.linalg.norm(points-point, axis=1)) < .9:
                    continue
                if len(points) >= 2:
                    before = points[-1]-points[-2]
                    if not -.6 <= (before@leg)/(np.linalg.norm(before)*distance) <= .9:
                        continue
                points.append(point)
                if len(points) == n+2:
                    break
            else:
                raise ValueError("Route sampling failed")
            catalog[f"fresh-{n}via-{idx:02}"] = dict(start=points[0].tolist(), draws=draw,
                                                    waypoints=np.asarray(points[1:]).tolist())
    return catalog


def order_for(index):
    i = index % len(ARMS)
    order = list(ARMS[i:]+ARMS[:i])
    return order[::-1] if index % 2 else order


def check_route(row):
    refs, model = row["references"], row["dynamics_model"]
    base = row["base"]
    path = decode_route(base)
    if set(refs) != set(ARMS) or sorted(row["order"]) != sorted(ARMS):
        raise ValueError("Incomplete ablation")
    if np.ptp([refs[x]["duration_s"] for x in EQUAL]) > 1e-7:
        raise ValueError("Unequal reference budgets")
    if refs["rapid"]["duration_s"] > refs["g2"]["duration_s"]+1e-7:
        raise ValueError("Rapid arm exceeded G2 time")
    if refs["rapid"]["fallback"] != "g2" and not rapid_eligible(refs["rapid"], refs["g2"]):
        raise ValueError("Ineligible rapid candidate")
    grid = np.linspace(0., path.duration_s, NODE_COUNT)
    refined = launch_grid(grid, SOLVER["splits"], SOLVER["end_splits"])
    for label, ref in refs.items():
        plan = ref["plan"]
        curve = decode_route(plan)
        if (plan["route"] != base["route"] or abs(curve.duration_s-ref["duration_s"]) > 1e-7
                or not reference_checks(curve)["passed"]):
            raise ValueError("Changed route or invalid reference")
        if ref["fallback"] is not None:
            allowed = {"precision": ("uniform",), "curvature": ("uniform",), "rapid": ("minimum", "g2")}
            if ref["fallback"] not in allowed.get(label, ()) or plan != refs[ref["fallback"]]["plan"]:
                raise ValueError("Fallback does not match its declared plan")
        if label == "g2" or ref["fallback"] == "g2":
            t = plan["toppquad"]
            if (t["upstream"] != UPSTREAM or t["solver_source_sha256"] != author_solver()[2]
                    or t["dynamics_model"] != model or t["node_count"] != NODE_COUNT
                    or t["rotor_thrust_step_limit_n"] is not None):
                raise ValueError("Changed G2 solver, constraints or model")
            continue
        clock = from_plan(plan)
        if not np.array_equal(clock.phase, grid if label == "anchor" else refined):
            raise ValueError("Wrong phase anchors")
        regenerated = export_clock(base, path, clock, "audit")
        if any(regenerated[k] != plan[k] for k in ("timed_segments", "waypoint_times")):
            raise ValueError("Plan diverges from its path or clock")
        if label == "anchor":
            dynamics = check_dynamics(path, clock, model, curve)
            jumps = audit_jumps(path, curve, model["nominal_gravity_mps2"], EPS)
            if (not dynamics["passed"] or jumps["max_jump_rad_s"] > EPS+1e-6
                    or max(jumps["max_pva_jump"]) > 1e-6):
                raise ValueError("Invalid 100-node reference")
            checks = dict(dynamics=dynamics, junctions=jumps)
        else:
            checks = refined_witness(path, clock, model, curve)
        if any(value != plan["g4_joint"][key] for key, value in checks.items()):
            raise ValueError("Stored dynamic witness disagrees with recomputation")


def freeze(folder, stage, rounds, seed=None):
    if rounds < 1 or (stage == "holdout") != (seed is not None):
        raise ValueError("Use positive repetitions and a seed only for a new holdout")
    if stage == "holdout":
        catalog = fresh_catalog(seed)
    else:
        catalog = {name: None for name in (PILOT if stage == "pilot" else DEV)}
    inputs = [B_FOLDER/"response.json", *[BATCH/name/"plans.json" for name in
                                        (PILOT[:1] if seed is not None else catalog)]]
    study = dict(task="g4_refined", stage=stage, rounds=rounds, seed=seed, catalog=catalog,
                 observation=OBSERVATION, heading_rule=HEADING, quality=QUALITY, method=METHOD,
                 arms=list(ARMS), contrasts=[list(x) for x in CONTRASTS], routes={},
                 sources=[provenance(p) for p in SOURCES], inputs=[provenance(p) for p in inputs])
    folder.mkdir(parents=True, exist_ok=False)
    for source in SOURCES:
        dest = folder/"source"/source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(source.read_bytes())
    write_json(folder/"frozen.json", study)
    study["inputs"].append(provenance(folder/"frozen.json"))
    setup = perf_counter()
    model = read_json(inputs[1])[PILOT_METHOD]["toppquad"]["plan"]["toppquad"]["dynamics_model"]
    response = load_model(B_FOLDER)
    study["load_wall_s"] = perf_counter()-setup
    for idx, (name, points) in enumerate(catalog.items()):
        row = dict(status="planning", dynamics_model=model, order=[], g2_reused=points is None)
        study["routes"][name] = row
        planner = None
        print("Planning", name, flush=True)
        start = perf_counter()
        try:
            if points is None:
                old = read_json(BATCH/name/"plans.json")[PILOT_METHOD]
                base, original = old["baseline"]["plan"], old["toppquad"]["plan"]
            else:
                from fast_panel import configuration
                cfg = configuration(points["waypoints"], points["start"])
                base = build_plans(cfg["small_field"], name, seed, require_feasible=False)[PILOT_METHOD]
                row["base"] = base
                if not base["baseline"]["reference_checks"]["passed"]:
                    raise ValueError("PH geometry rejected by SmallField")
                original = retime_plan(base, model)
            if original["toppquad"]["dynamics_model"] != model:
                raise ValueError("Inconsistent dynamics")
            row.update(base=base, g2_wall_s=perf_counter()-start)
            planner = RefinedPlanning(base, original, response)
            row["initialize_wall_s"] = perf_counter()-start-row["g2_wall_s"]
            row.update(references=planner.plan(), order=order_for(idx))
            ready = perf_counter()
            check_route(row)
            row.update(status="ready", check_wall_s=perf_counter()-ready)
        except (ValueError, RuntimeError) as exc:
            row.update(status="rejected", error=str(exc), order=[])
        row["planning_wall_s"] = perf_counter()-start
        if planner:
            row.update(seed_log=planner.old.log, smoothing=planner.old.smoothing, search=planner.log,
                       stages_wall_s=planner.wall)
        write_json(folder/(name+".json"), row)
        print(name, row["status"], round(row["planning_wall_s"], 2), row.get("error", ""), flush=True)
        for arm, ref in row.get("references", {}).items():
            print(arm, ref.get("selected", ""), round(ref["duration_s"], 4),
                  round(ref["predicted"]["p95_m"], 5), ref["predicted"]["confirm_s"], flush=True)
    confirm_sources(study)
    write_json(folder/"design.json", study)
    (folder/"design.sha256").write_text(provenance(folder/"design.json")["sha256"], encoding="ascii")


def preflight(folder):
    study = read_json(folder/"design.json")
    digest = provenance(folder/"design.json")["sha256"]
    if (digest != (folder/"design.sha256").read_text("ascii") or study["task"] != "g4_refined"
            or study["heading_rule"] != HEADING or study["method"] != METHOD
            or study["quality"] != QUALITY or study["observation"] != OBSERVATION
            or study["arms"] != list(ARMS) or list(study["routes"]) != list(study["catalog"])
            or study["sources"] != [provenance(p) for p in SOURCES]):
        raise ValueError("Unrecognized or changed design")
    confirm_sources(study)
    for item in study["sources"]:
        if provenance(folder/"source"/item["path"])["sha256"] != item["sha256"]:
            raise ValueError("Frozen source snapshot changed")
    for idx, (name, task) in enumerate(study["routes"].items()):
        if task["status"] == "ready" and task["order"] == order_for(idx):
            check_route(task)
        elif task["status"] != "rejected" or task["order"]:
            raise ValueError("Inconsistent route status: "+name)
    return study


def completed_trial(row):
    if not row.get("runtime_closed") or row.get("status") == "running":
        raise RuntimeError("Unresolved simulator session")
    if row.get("run"):
        cleanup = read_json(Path(row["run"])/"cleanup.json")
        if not row.get("safe_landing") or not all(cleanup.get(key) is True for key in
                                                ("landed", "disarmed", "api_control_released")):
            raise RuntimeError("Simulator release not verified")


def fly(folder):
    study = preflight(folder)
    spec = importlib.util.spec_from_file_location("frozen_small_field_batch", BATCH/"run.py")
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)
    batch.wait_for = wait_for_status
    file = folder/"campaign.json"
    digest = batch.digest(folder/"design.json")
    record = read_json(file) if file.exists() else dict(started=batch.now(), design_sha256=digest, results={})
    if record["design_sha256"] != digest:
        raise ValueError("Campaign design mismatch")
    for history in record["results"].values():
        for old in history:
            completed_trial(old)
    gains = read_json(B_FOLDER/"response.json")["training"]["gains"]
    for key, route, task, arm in schedule(study):
        history = record["results"].setdefault(key, [])
        if history and history[-1].get("run"):
            continue
        ref = task["references"][arm]
        field = ref["plan"]["route"]["small_field"]
        cfg = batch.configuration(field["waypoints"], field["start"])
        if cfg["small_field"] != field or cfg["geometric_tracking"] != gains:
            raise ValueError("Live launch field or controller mismatch")
        cfg["airsim"]["require_fresh"] = True
        cfg["settling_observation"] = study["observation"]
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
                batch.fly(cfg, task["dynamics_model"], route, deepcopy(ref["plan"]), row)
            finally:
                row["finished"] = batch.now()
                batch.write(file, record)
            print(key, row["status"], row.get("runtime_error") or row.get("audit", {}).get("error"), flush=True)
            completed_trial(row)
            if row.get("run"):
                break
        if not history[-1].get("run"):
            raise RuntimeError("Two failed starts before flight")
    record.setdefault("finished", batch.now())
    batch.write(file, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "check", "fly"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--stage", choices=("pilot", "development", "holdout"), default="pilot")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--airsim", action="store_true")
    args = parser.parse_args()
    destination = args.folder.resolve()
    if args.action == "freeze":
        freeze(destination, args.stage, args.rounds, args.seed)
    elif args.action == "check":
        preflight(destination)
        print("Verified frozen sources and references")
    elif args.airsim:
        fly(destination)
    else:
        parser.error("Flight requires explicit --airsim")
