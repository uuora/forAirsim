"""Freeze SmallField G4 development and holdout experiments. Fly only on explicit request."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from run_g3_retiming import BATCH, PILOT_METHOD, PILOT_ROUTES, ROOT, provenance, read_json, write_json
from run_g4_b import VALIDATION_ROUTES, load_model
from run_g4_c import B_FOLDER, SOURCES, fly
from trajectory_research.baselines import build_plans
from trajectory_research.g4_joint import ARMS, EPS, QUALITY, Retiming, from_plan
from trajectory_research.g4_dynamics import check_dynamics
from trajectory_research.g4_junctions import audit_jumps
from trajectory_research.settling import OBSERVATION
from trajectory_research.toppquad import author_solver, retime_plan


SOURCES_JOINT = list(dict.fromkeys([*SOURCES, Path(__file__).resolve(),
    ROOT / "python/verify_g4_joint.py", ROOT / "python/analyze_g4_junctions.py",
    *[ROOT / "python/trajectory_research" / name for name in (
        "g4_joint.py", "g4_dynamics.py", "g4_solver.py", "g4_junctions.py", "toppquad.py",
        "baselines.py", "spatial_ph.py", "g3_retiming.py")],
    ROOT / "python/fast_panel.py", ROOT / "python/dual_target_control/dynamics.py"]))
FIELD = ROOT / "configs/small_field.json"
MODEL = ROOT / "reports/toppquad_reference_limits_20261214/airsim_ph_pair.json"
DEV = PILOT_ROUTES + VALIDATION_ROUTES
HOLDOUT_SEED = 2026121801


def holdout_routes(per_size=3):
    rng = np.random.Generator(np.random.PCG64(HOLDOUT_SEED))
    catalog = {}
    for n in (3, 4, 5):
        for index in range(per_size):
            points = [np.array([4., 4., .5])]
            attempts = 0
            while len(points) < n+2:
                attempts += 1
                if attempts > 10000:
                    raise RuntimeError("Sampling failed")
                point = rng.uniform([1., 1., .65], [7., 7., 1.9]).round(3)
                diff = point-points[-1]
                distance = np.linalg.norm(diff)
                if not 1.5 <= distance <= 4.25 or np.min(np.linalg.norm(points-point, axis=1)) < .9:
                    continue
                if len(points) >= 2:
                    before = points[-1]-points[-2]
                    cos = before @ diff / (np.linalg.norm(before)*distance)
                    if cos < -.6 or cos > .9:
                        continue
                points.append(point)
            catalog[f"holdout-{n}via-{index+1:02}"] = dict(
                start=points[0].tolist(), waypoints=np.asarray(points[1:]).tolist(), draws=attempts)
    return catalog


def confirm_sources(study):
    for item in study["sources"] + study["inputs"]:
        if provenance(ROOT / item["path"]) != item:
            raise ValueError("Changed source: " + item["path"])


def check_route(task):
    base = task["base"]
    path = decode_route(base)
    model = task["dynamics_model"]
    refs = task["references"]
    if set(refs) != set(ARMS) or sorted(task["order"]) != sorted(ARMS):
        raise ValueError("Incomplete ablation")
    same_time = [refs[arm]["duration_s"] for arm in ("smooth", "jerk", "a", "b", "ab")]
    if np.ptp(same_time) > 1e-7:
        raise ValueError("Unmatched equal-time arms")
    for arm, ref in refs.items():
        plan = ref["plan"]
        curve = decode_route(plan)
        if (plan["route"] != base["route"] or abs(curve.duration_s-ref["duration_s"]) > 1e-7
                or not reference_checks(curve)["passed"]):
            raise ValueError("Invalid path or continuous limits")
        if arm == "g2":
            timing = plan["toppquad"]
            if (timing["dynamics_model"] != model or timing["rotor_thrust_step_limit_n"] is not None
                    or timing["node_count"] != 100 or timing["solver_source_sha256"] != author_solver()[2]):
                raise ValueError("G2 pinned model mismatch")
            continue
        clock = from_plan(plan)
        spline = clock.spline()
        t = np.linspace(0., spline.x[-1], 4001)
        drift = np.linalg.norm(curve.sample(np.minimum(t, curve.duration_s)) -
                               path.sample(np.clip(spline(t), 0., path.duration_s)), axis=1)
        dynamics = check_dynamics(path, clock, model, curve)
        if max(drift) > 1e-7 or not dynamics["passed"] or dynamics != plan["g4_joint"]["dynamics"]:
            raise ValueError("Post-export dynamics or path mismatch")
        jumps = audit_jumps(path, curve, model["nominal_gravity_mps2"], EPS)
        if (max(jumps["max_pva_jump"]) > 1e-6 or jumps != plan["g4_joint"]["junctions"]
                or arm in ("a", "ab", "abc") and jumps["max_jump_rad_s"] > EPS+1e-6):
            raise ValueError("Post-export junction mismatch")


def prepare(folder, stage, rounds):
    if rounds < 1:
        raise ValueError("A positive number of rounds is required")
    folder.mkdir(parents=True, exist_ok=False)
    inputs = [B_FOLDER / "response.json", MODEL]
    if stage == "holdout":
        catalog = holdout_routes()
    else:
        names = DEV if stage == "development" else ("random-3via-10",)
        catalog = {name: None for name in names}
        inputs.extend(BATCH / name / "plans.json" for name in names)
    study = dict(task="g4_joint", stage=stage, seed=HOLDOUT_SEED if stage=="holdout" else None,
                 catalog=catalog, observation=OBSERVATION, quality=QUALITY, epsilon=EPS,
                 arms=list(ARMS), rounds=rounds, routes={}, sources=[provenance(p) for p in SOURCES_JOINT],
                 inputs=[provenance(p) for p in inputs])
    if stage == "holdout":
        study["observer_sources"] = [provenance(ROOT / "python/run_g4_observation.py"),
                                     provenance(ROOT / "python/dual_target_control/g4_observation.py")]
        study["primary_observation"] = "hold_command_after_accepted_frame"
        study["primary_contrasts"] = [["jerk", "a"], ["smooth", "b"], ["ab", "abc"], ["g2", "abc"]]
    source = folder / "source"
    for p in SOURCES_JOINT:
        dest = source / p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p.read_bytes())
    write_json(folder / "frozen.json", study)
    study["inputs"].append(provenance(folder / "frozen.json"))
    model = read_json(MODEL)["dynamics_model"]
    response = load_model(B_FOLDER)
    for index, (name, points) in enumerate(catalog.items()):
        start = perf_counter()
        row = dict(status="planning", dynamics_model=model, order=[], stage=stage)
        study["routes"][name] = row
        planner = None
        try:
            if points:
                from fast_panel import configuration
                field = configuration(points["waypoints"], points["start"])["small_field"]
                base = build_plans(field, name, HOLDOUT_SEED, require_feasible=False)[PILOT_METHOD]
                row["base"] = base
                if not base["baseline"]["reference_checks"]["passed"]:
                    raise ValueError("PH path rejected by SmallField preflight")
                original = retime_plan(base, model)
            else:
                old = read_json(BATCH / name / "plans.json")[PILOT_METHOD]
                base, original = old["baseline"]["plan"], old["toppquad"]["plan"]
                row["base"] = base
            row["g2_wall_s"] = perf_counter()-start
            row["g2_reused"] = not bool(points)
            planner = Retiming(base, original, response)
            row["references"] = planner.plan()
            row["smoothing"] = planner.smoothing
            order = list(ARMS[index % len(ARMS):]+ARMS[:index % len(ARMS)])
            row["order"] = order[::-1] if index % 2 else order
            check_route(row)
            row["status"] = "ready"
        except (ValueError, RuntimeError) as exc:
            row.update(status="rejected", error=str(exc), order=[])
        if planner is not None:
            row["search"] = planner.log
        row["planning_wall_s"] = perf_counter()-start
        write_json(folder / (name+".json"), row)
        print(name, row["status"], row.get("error", ""), round(row["planning_wall_s"], 2),
              {arm: r["fallback"] for arm, r in row.get("references", {}).items() if r["fallback"]}, flush=True)
    confirm_sources(study)
    write_json(folder / "design.json", study)
    (folder / "design.sha256").write_text(provenance(folder / "design.json")["sha256"], encoding="ascii")


def bind_holdout(parent, folder):
    """Bind an unflown raw-field freeze to the exact field used by the panel."""
    from fast_panel import configuration
    from copy import deepcopy
    original = read_json(parent / "design.json")
    if ((parent / "campaign.json").exists() or original["stage"] != "holdout"
            or "heading_rule" in original or original["catalog"] != holdout_routes()
            or provenance(parent / "design.json")["sha256"] != (parent/"design.sha256").read_text("ascii")):
        raise ValueError("Expected an unchanged, unflown holdout plan")
    study = deepcopy(original)
    for row in study["sources"]:
        if row["path"] == provenance(Path(__file__).resolve())["path"]:
            row.update(provenance(Path(__file__).resolve()))
    confirm_sources(study)
    study["inputs"].append(provenance(parent / "design.json"))
    checked = 0
    for name, task in study["routes"].items():
        points = study["catalog"][name]
        config = configuration(points["waypoints"], points["start"])
        for plan in [task["base"], *(x["plan"] for x in task.get("references", {}).values())]:
            spec = plan["route"]
            old = spec["small_field"]
            if old == config["small_field"]:
                continue
            if old.pop("ue_visualization") != config["ue_visualization"]:
                raise ValueError("Unexpected visualization")
            half = np.asarray(old["vehicle_dimensions_m"])*.5
            old["vehicle_bounds_frd_m"] = np.stack((-half, half)).tolist()
            if old != config["small_field"]:
                raise ValueError("Unexpected change to frozen limits or waypoints")
        for key, ref in task.get("references", {}).items():
            prior = original["routes"][name]["references"][key]
            if any(ref["plan"][f] != prior["plan"][f] for f in ("timed_segments", "waypoint_times")):
                raise ValueError("Changed coefficients or clock")
            checked += 1
        if task["status"] == "ready":
            check_route(task)
    folder.mkdir(parents=True, exist_ok=False)
    for p in SOURCES_JOINT:
        dest = folder / "source" / p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p.read_bytes())
    study["field_binding"] = dict(unchanged_references=checked, changed_fields=[
        "ue_visualization", "vehicle_bounds_frd_m"], replanned=False)
    write_json(folder / "design.json", study)
    (folder / "design.sha256").write_text(provenance(folder / "design.json")["sha256"], encoding="ascii")
    print(study["field_binding"])


def preflight(folder):
    study = read_json(folder / "design.json")
    if (study["task"] != "g4_joint" or study["quality"] != QUALITY or study["observation"] != OBSERVATION
            or study["arms"] != list(ARMS) or study["epsilon"] != EPS
            or provenance(folder / "design.json")["sha256"] != (folder / "design.sha256").read_text("ascii")):
        raise ValueError("Design mismatch")
    confirm_sources(study)
    for row in study["routes"].values():
        if row["status"] == "ready":
            check_route(row)
        elif row["order"]:
            raise ValueError("Cannot launch rejected references")
    if (folder / "campaign.json").exists():
        record = read_json(folder / "campaign.json")
        for attempts in record["results"].values():
            if any(r["status"] == "running" or not r.get("runtime_closed")
                   or r.get("run") and not r.get("safe_landing") for r in attempts):
                raise ValueError("Resolve incomplete prior flight before continuing")
    print("Checked", sum(len(r["order"]) for r in study["routes"].values()), "references", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pilot", "development", "holdout", "bind", "check", "fly"])
    parser.add_argument("--parent", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--rounds", default=1, type=int)
    parser.add_argument("--airsim", action="store_true")
    args = parser.parse_args()
    destination = args.folder.resolve()
    if args.action == "bind":
        if not args.parent:
            parser.error("Select the original holdout plans")
        bind_holdout(args.parent.resolve(), destination)
    elif args.action in ("check", "fly"):
        if args.action == "fly" and not args.airsim:
            parser.error("Explicit --airsim is required")
        preflight(destination)
        if args.action == "fly":
            study = read_json(destination / "design.json")
            if "heading_rule" in study or "primary_observation" in study:
                parser.error("Use the frozen run_g4_observation.py batch for this design")
            fly(destination)
    else:
        prepare(destination, args.action, args.rounds)
