"""SmallField G4-C. Freeze B vs terminal braking pairs, then run an explicit AirSim batch."""
import argparse
from copy import deepcopy
import importlib.util
from pathlib import Path
from time import perf_counter

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from run_g3_retiming import BATCH, PILOT_METHOD, PILOT_ROUTES, ROOT, provenance, read_json, write_json
from run_g4_b import VALIDATION_ROUTES, load_model
from trajectory_research.settling import OBSERVATION, predict_settling
from trajectory_research.terminal_braking import BrakeWindow


B_FOLDER = ROOT / "reports/g4_b_20261217"
SOURCES = [
    Path(__file__), ROOT / "python/verify_g4_c.py", BATCH / "run.py", ROOT / "configs/small_field.json",
    ROOT / "configs/small_field_routes.json", ROOT / "python/run_g4_b.py",
    ROOT / "python/run_g3_retiming.py", ROOT / "python/audit_small_field.py",
    *[ROOT / "python/trajectory_research" / name for name in (
        "closed_loop_model.py", "model_identification.py", "settling.py", "terminal_braking.py",
        "time_sensitivity.py", "curves.py")],
    *[ROOT / "python/dual_target_control" / name for name in (
        "settling_live.py", "small_field_live.py", "small_field.py", "curve_live.py",
        "geometric_control.py", "route_curve.py")],
]
GATE = dict(pairs=6, correct=5, minimum_change_s=.020, both_signs=True)
QUALITY = dict(absolute_p95_m=.20, max_p95_ratio=1.05, max_reference_increase_s=0.)


def reference(model, plan):
    curve = decode_route(plan)
    checks = reference_checks(curve)
    if not checks["passed"]:
        raise ValueError(f"Rejected reference: {checks}")
    predicted = predict_settling(model, curve, verify=True)
    if not (predicted["end_passed"] and predicted["observed"] and predicted["confirm_s"] is not None):
        raise ValueError("Incomplete or failed predicted endpoint")
    return dict(plan=plan, duration_s=curve.duration_s, predicted=predicted, checks=checks)


def design_batch(folder, probe, validation=None, rounds=1, recheck=None):
    if rounds < 1 or (probe and rounds != 1):
        raise ValueError("Expected one probe round or a positive number of comparison rounds")
    if folder.exists():
        raise FileExistsError(folder)
    model = load_model(B_FOLDER)
    inputs = [B_FOLDER / "response.json"]
    reaches = (1.35, 2., 3.8)
    if probe:
        if recheck:
            raise ValueError("Rechecks require the comparison action")
        route_ids = VALIDATION_ROUTES
    else:
        from verify_g4_c import verify
        if not validation or not verify(validation)["ranking_passed"]:
            raise ValueError("Requires the predeclared settling-direction test")
        inputs += [validation / "design.json", validation / "campaign.json", validation / "verified.json"]
        route_ids = PILOT_ROUTES + VALIDATION_ROUTES
        if recheck:
            parent = verify(recheck)
            if parent["task"] != "comparison":
                raise ValueError("Expected a completed B versus BC comparison")
            route_ids = [route for route, result in parent["routes"].items()
                         if result["same_quality"] < result["pairs"]]
            if not route_ids:
                raise ValueError("No quality exceptions to recheck")
            inputs += [recheck / "design.json", recheck / "campaign.json", recheck / "verified.json"]
            reaches = (1.35, 2.)
    task_name = "recheck" if recheck else ("probe" if probe else "comparison")
    study = dict(task=task_name, gate=GATE, quality=QUALITY, rounds=rounds, reaches=list(reaches),
                 observation=OBSERVATION, routes={}, rotor_thrust_recomputed=False)
    for index, route in enumerate(route_ids):
        started = perf_counter()
        stage = "consensus" if route in PILOT_ROUTES else "transfer"
        design = B_FOLDER / stage / "design.json"
        old = read_json(design)["routes"][route]
        source = BATCH / route / "plans.json"
        if old["source"] != provenance(source):
            raise ValueError(f"B inputs changed for {route}")
        inputs.extend([design, source])
        task = dict(stage=stage, order=[], status="preparing", dynamics_model=old["dynamics_model"])
        study["routes"][route] = task
        baseline = old["references"]["g4_b"]["plan"]
        base = read_json(source)[PILOT_METHOD]["baseline"]["plan"]
        try:
            first = reference(model, baseline)
            window = BrakeWindow(base, baseline, model)
            if probe:
                alternate, search = window.probe(wide=index % 2 == 0)
            else:
                alternate, search = window.optimize(first, QUALITY, reaches)
            second = reference(model, alternate)
            if not probe and second["duration_s"] - first["duration_s"] > QUALITY["max_reference_increase_s"] + 1e-8:
                raise ValueError("Reference duration increased")
            arms = dict(b=first, probe=second) if probe else dict(b=first, bc=second)
            task.update(status="ready", references=arms, search=search, onset=window.onset)
            order = list(arms)
            task["order"] = order[::-1] if index % 2 else order
            print(route, [round(a["predicted"]["confirm_s"], 3) for a in arms.values()], flush=True)
        except ValueError as error:
            task.update(status="rejected", error=str(error))
            print(route, task["status"], error, flush=True)
        task["planning_wall_s"] = perf_counter() - started
    study["inputs"] = [provenance(path) for path in dict.fromkeys(inputs)]
    study["sources"] = [provenance(path) for path in SOURCES]
    folder.mkdir(parents=True)
    snapshots = folder / "source"
    snapshots.mkdir()
    for path in SOURCES:
        (snapshots / path.name).write_bytes(path.read_bytes())
    write_json(folder / "design.json", study)


def schedule(study):
    for number in range(study["rounds"]):
        for route, task in study["routes"].items():
            order = task["order"][::-1] if number % 2 else task["order"]
            for arm in order:
                yield f"{number+1}/{route}/{arm}", route, task, arm


def fly(folder):
    from dual_target_control.settling_live import SettlingRuntime
    path = folder / "design.json"
    study = read_json(path)
    for source in study["sources"] + study["inputs"]:
        if source != provenance(ROOT / source["path"]):
            raise ValueError(f"Frozen input changed: {source['path']}")
    if study["observation"] != OBSERVATION:
        raise ValueError("Observation configuration changed")
    # The historical runner is loaded into a private module for this campaign.
    spec = importlib.util.spec_from_file_location("small_field_c_batch", BATCH / "run.py")
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)
    batch.TimedRuntime = SettlingRuntime
    receipt = folder / "campaign.json"
    record = dict(started=batch.now(), design_sha256=batch.digest(path), results={})
    if receipt.exists():
        saved = read_json(receipt)
        if saved["design_sha256"] != record["design_sha256"]:
            raise ValueError("Design changed since launch")
        record = saved
    results = record["results"]
    for attempts in results.values():
        last = attempts[-1]
        if not last.get("runtime_closed") or (last.get("run") and not last.get("safe_landing")):
            raise RuntimeError("Unresolved previous flight")
    gains = read_json(B_FOLDER / "response.json")["training"]["gains"]
    for key, route, task, arm in schedule(study):
        attempts = results.setdefault(key, [])
        if attempts and attempts[-1].get("run"):
            continue
        ref = task["references"][arm]
        field = ref["plan"]["route"]["small_field"]
        cfg = batch.configuration(field["waypoints"], field["start"])
        if cfg["small_field"] != field or cfg["geometric_tracking"] != gains:
            raise ValueError("Flight and planning configuration differ")
        cfg["airsim"]["require_fresh"] = True
        cfg["settling_observation"] = study["observation"]
        while len(attempts) < 2:
            row = dict(started=batch.now(), status="running", reference_duration_s=ref["duration_s"])
            attempts.append(row)
            batch.write(receipt, record)
            print("Starting", key, row["started"], flush=True)
            try:
                batch.fly(cfg, task["dynamics_model"], route, deepcopy(ref["plan"]), row)
            finally:
                row["finished"] = batch.now()
                batch.write(receipt, record)
            print(key, row["status"], row.get("runtime_error") or row.get("audit", {}).get("error"), flush=True)
            if not row.get("runtime_closed") or (row.get("run") and not row.get("safe_landing")):
                raise RuntimeError("Simulator release not verified")
            if row.get("run"):
                break
        if not attempts[-1].get("run"):
            raise RuntimeError("Simulator failed to start")
    if "finished" not in record:
        record["finished"] = batch.now()
        batch.write(receipt, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("probe", "compare", "fly"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--recheck", type=Path, help="Retest quality exceptions with a shorter braking window")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--airsim", action="store_true")
    args = parser.parse_args()
    if args.action == "fly":
        if not args.airsim:
            parser.error("Flying a frozen campaign requires --airsim")
        fly(args.folder.resolve())
    else:
        design_batch(args.folder.resolve(), args.action == "probe",
                     args.validation.resolve() if args.validation else None, args.rounds,
                     args.recheck.resolve() if args.recheck else None)
