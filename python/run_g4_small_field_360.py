"""Run the 30 current SmallField routes with three independent flight arms."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime, timedelta
import json
import msvcrt
from pathlib import Path
import shutil
from statistics import median
import subprocess
from time import perf_counter

import numpy as np

from dual_target_control.machine_config import apply_machine_config
from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from fast_panel import configuration
from audit_small_field import audit_trial
from improved_toppquad import CLEAN_PARAMETERS, DEFAULT_RESPONSE, clean_retime_plan
from run_g4_ablation import ROOT, batch_module, own_launch, port_available
from run_g4_b import load_model
from run_g4_refined import completed_trial
from trajectory_research.baselines import METHODS, build_plans
from trajectory_research.g4_attitude import AttitudeForecast
from trajectory_research.g4_field_guard import clearances
from trajectory_research.g4_guarded_planning import forecast_speed
from trajectory_research.settling import OBSERVATION
from trajectory_research.speed_reserve import (INTERVALS_MS, RESERVE_MPS, TARGET_MPS,
                                               SpeedPreflightError, apply_speed_reserve, export_scaled)
from trajectory_research.toppquad import NODE_COUNT, UPSTREAM, author_solver, retime_plan
from verify_g4_c import measure

ARMS = ("baseline", "toppquad", "g4")
ROUTES = ROOT / "configs/small_field_routes.json"
EXPERIMENTS = ROOT / "configs/baseline_experiments.json"
MODEL = ROOT / "reports/small_field_30_routes_no_thrust_step_20261214/random-3via-10/plans.json"
LOCK_ROOT = ROOT / ".runtime/dual_target_control"


@contextmanager
def campaign_lock():
    LOCK_ROOT.mkdir(exist_ok=True, parents=True)
    with (LOCK_ROOT / "g4_small_field_360.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("A G4 SmallField campaign already owns the simulator") from error
        yield


def inputs(batch):
    routes = batch.read(ROUTES)
    registration = batch.read(EXPERIMENTS)
    if Counter(len(r["waypoints"]) for r in routes.values()) != {2: 10, 3: 10, 4: 10}:
        raise ValueError("Expected 30 current routes")
    for name, route in routes.items():
        registered = registration["routes"][name]
        if (route["seed"] != registration["seed"]
                or [*route["waypoints"], route["goal"]] != registered["waypoints"]
                or registered["start"] != configuration()["small_field"]["start"]):
            raise ValueError(f"Catalog mismatch: {name}")
    model = batch.read(MODEL)["spatial-quintic-ph"]["toppquad"]["plan"]["toppquad"]["dynamics_model"]
    return routes, model


def register(folder, batch, routes, model):
    config = apply_machine_config(configuration())
    editor = Path(config["airsim"]["editor"])
    if not editor.is_file():
        raise FileNotFoundError(editor)
    sources = [Path(__file__), ROOT / "python/improved_toppquad.py", ROOT / "python/fast_panel.py",
               ROOT / "python/run_g4_ablation.py",
               ROOT / "python/plan_g4_ablation.py", ROOT / "python/run_g4_field_pilot.py",
               ROOT / "python/velocity_command.py",
               ROOT / "python/run_g4_refined.py", ROOT / "python/run_g4_b.py",
               ROOT / "python/audit_small_field.py", ROOT / "python/verify_g4_c.py",
               ROOT / "scripts/start_g4_small_field_360.ps1",
               *(ROOT / "python/trajectory_research").glob("*.py"),
               *(ROOT / "python/dual_target_control").glob("*.py"),
               *(ROOT / "configs").glob("small_field*.json"),
               ROOT / "configs/dual_target_control.json", EXPERIMENTS, MODEL,
               DEFAULT_RESPONSE / "response.json", batch.OUTPUT / "run.py",
               ROOT / "scripts/unreal/build_drone_control_overview.py"]
    _, author_hash, solver_hash = author_solver()
    spec = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                sources={str(p.relative_to(ROOT)): batch.digest(p) for p in sorted(set(sources))},
                routes=routes, methods=list(METHODS), arms=list(ARMS), requested=360,
                protocol=20, motion_file="phase_motion.json", speed_reserve_mps=RESERVE_MPS,
                forecast_intervals_ms=list(INTERVALS_MS),
                parameters=CLEAN_PARAMETERS, dynamics=model, observation=OBSERVATION,
                settings=config["airsim"]["settings"], editor=str(editor),
                solver=dict(upstream=UPSTREAM, author_sha256=author_hash,
                            adapted_sha256=solver_hash, nodes=NODE_COUNT))
    path = folder / "design.json"
    if path.exists():
        if batch.read(path) != spec:
            raise ValueError("Frozen design or sources changed")
        for name, digest in spec["sources"].items():
            if batch.digest(folder / "source" / name) != digest:
                raise ValueError(f"Changed source snapshot: {name}")
    else:
        for name in spec["sources"]:
            target = folder / "source" / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / name, target)
        batch.write(path, spec)
    return batch.digest(path)


def plan_reference(base, arm, model, response):
    if arm not in ARMS:
        raise ValueError(f"Unknown timing method: {arm}")
    start = perf_counter()
    try:
        if arm == "baseline":
            plan = base
        elif arm == "toppquad":
            plan = retime_plan(base, model)
        else:
            plan = clean_retime_plan(base, model, response=response)
        if arm != "g4":
            unscaled = plan
            plan = apply_speed_reserve(plan, response, model, lambda scale: export_scaled(unscaled, base, scale))
    except SpeedPreflightError as error:
        return dict(status="preflight_failed", error=str(error), speed_history=error.history,
                    retiming_s=perf_counter()-start)
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
        search = getattr(error, "search_log", [])
        failed_screen = any(s.get("forecast_speed_passed") is False for s in search)
        return dict(status="preflight_failed" if failed_screen else "planning_failed",
                    error=str(error), search=search,
                    retiming_s=perf_counter() - start)
    guard = plan["speed_reserve"]
    retiming = max(0., perf_counter() - start - guard["wall_s"]) if arm != "baseline" else 0.
    start = perf_counter()
    if plan["route"] != base["route"] or plan["baseline"] != base["baseline"]:
        raise RuntimeError("The retimer changed its registered path or flight conditions")
    try:
        curve = decode_route(plan)
        checks = reference_checks(curve)
        forecast = AttitudeForecast(response, model)
        predicted, state, _ = forecast.predict(curve, return_states=True)
        rules = curve.spec["small_field"]
        forecast_peak = forecast_speed(state, rules)
        position = state[:, :3] * [1., 1., -1.]
        faces = clearances(position.min(axis=0), position.max(axis=0), rules["bounds_zup_m"])
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
        return dict(status="preflight_failed", error=str(error), plan=plan, speed_reserve=guard,
                    retiming_s=retiming, preflight_s=perf_counter() - start)
    reasons = []
    if not checks["passed"]:
        reasons.append("continuous reference checks")
    if min(faces) < 0.:
        reasons.append("predicted field boundary")
    if (forecast_peak > TARGET_MPS or guard["worst_mps"] > TARGET_MPS
            or abs(forecast_peak - guard["history"][-1]["peaks_mps"]["21"]) > 1e-9):
        reasons.append("predicted three-dimensional speed")
    return dict(status="preflight_failed" if reasons else "ready", error=", ".join(reasons) or None,
                duration_s=curve.duration_s, plan=plan, retiming_s=retiming, speed_reserve=guard,
                preflight_s=perf_counter() - start, checks=checks, predicted=predicted,
                forecast_clearance_m=min(faces), forecast_peak_speed_mps=forecast_peak)


def fly(batch, config, model, route, ref, row):
    with own_launch(batch, row):
        batch.fly(config, model, route, ref["plan"], row)
    completed_trial(row)
    if row["remaining_owned"] or (row["issued"] and not row["run"]):
        raise RuntimeError("Unresolved simulator process or post-command evidence")
    if not port_available(config, 10.):
        raise RuntimeError("AirSim port is still occupied")
    if row["status"] == "passed":
        if not (Path(row["run"]) / "phase_motion.json").is_file():
            raise RuntimeError("Missing phase telemetry after landing")
        row["measured"] = measure(Path(row["run"]), ref, row)
        if row["measured"]["confirm_s"] is None or row["measured"]["reexit"] is not False:
            row["status"] = "settling_failed"
    if row["status"] == "runtime_failed" and not row["issued"]:
        row["status"] = "startup_failed"
    if row.get("run"):
        run = Path(row["run"])
        if row.get("audit", {}).get("speed_audit", {}).get("peaks_mps"):
            speed = row["audit"]["speed_audit"]
            if any(v is not None and v > speed["limit_mps"] for v in speed["peaks_mps"].values()):
                row["status"] = "measured_speed_failed"
        row["summary"] = batch.read(run / "summary.json")["metrics"] if (run / "summary.json").is_file() else {}
        checks = row["summary"].get("acceptance_checks", {})
        if row["status"] in ("tracking_failed", "runtime_failed"):
            if checks.get("spatial_bounds") is False:
                row["status"] = "boundary_failed"
            elif checks.get("sample_clock") is False:
                row["status"] = "sample_timing_failed"
            elif not row.get("samples"):
                row["status"] = "takeoff_or_preparation_failed"


def execute(folder, batch, routes, model, book, pilot_only):
    ledger = folder / "campaign.json"
    response = load_model(DEFAULT_RESPONSE)
    for route_index, (name, route) in enumerate(routes.items()):
        if pilot_only and route_index:
            return
        if (folder / "stop.request").exists():
            return
        directory = folder / name
        directory.mkdir(exist_ok=True)
        config = apply_machine_config(configuration([*route["waypoints"], route["goal"]]))
        if config["geometric_tracking"] != response.gains:
            raise ValueError("Changed controller gains")
        config["airsim"]["require_fresh"] = True
        config["settling_observation"] = OBSERVATION
        base_file = directory / "geometry.json"
        if not base_file.is_file():
            start = perf_counter()
            try:
                bases = build_plans(config["small_field"], name, route["seed"], require_feasible=False)
                geometry = dict(plans=bases)
            except (ValueError, RuntimeError) as error:
                geometry = dict(error=str(error))
            geometry["geometry_s"] = perf_counter() - start
            batch.write(base_file, geometry)
        geometry = batch.read(base_file)
        geometry_digest = batch.digest(base_file)
        frozen_geometry = book.setdefault("geometry_sha256", {})
        if frozen_geometry.setdefault(name, geometry_digest) != geometry_digest:
            raise ValueError(f"Changed shared geometry: {name}")
        batch.write(ledger, book)
        for method_index, method in enumerate(METHODS):
            offset = (route_index + method_index) % len(ARMS)
            for arm in ARMS[offset:] + ARMS[:offset]:
                key = f"{name}/{method}/{arm}"
                if key in book["results"]:
                    continue
                if (folder / "stop.request").exists():
                    return
                start = perf_counter()
                plan_path = directory / f"{method}-{arm}.json"
                if plan_path.exists():
                    ref = batch.read(plan_path)
                else:
                    ref = (plan_reference(geometry["plans"][method], arm, model, response)
                           if "plans" in geometry else dict(status="geometry_failed", error=geometry["error"]))
                    batch.write(plan_path, ref)
                    ref = batch.read(plan_path)
                row = dict(status=ref["status"], route=name, method=method, arm=arm, experiment_id=key,
                           geometry_sha256=geometry_digest,
                           started=batch.now(), plan_file=str(plan_path), plan_sha256=batch.digest(plan_path),
                           geometry_s=geometry["geometry_s"], retiming_s=ref.get("retiming_s"),
                           speed_reserve_s=ref.get("speed_reserve", {}).get("wall_s"),
                           speed_reserve_scale=ref.get("speed_reserve", {}).get("scale"),
                           preflight_s=ref.get("preflight_s"), reference_duration_s=ref.get("duration_s"),
                           error=ref.get("error"))
                if row["retiming_s"] is not None:
                    row["planning_s"] = row["geometry_s"] + row["retiming_s"] + (row["speed_reserve_s"] or 0.)
                if ref["status"] == "ready":
                    if (folder / "stop.request").exists():
                        return
                    if not port_available(config, 12.):
                        raise RuntimeError("AirSim port occupied before dispatch")
                    row["status"] = "running"
                    book["results"][key] = row
                    batch.write(ledger, book)
                    print(key, "flight started", flush=True)
                    try:
                        fly(batch, config, model, name, ref, row)
                    except Exception as error:
                        row.update(status="needs_reconciliation", error=repr(error))
                        raise
                    finally:
                        row.update(finished=batch.now(), host_wall_s=perf_counter() - start)
                        batch.write(ledger, book)
                row.update(finished=batch.now(), host_wall_s=perf_counter() - start)
                book["results"][key] = row
                batch.write(ledger, book)
                print(len(book["results"]), "/ 360", key, row["status"], round(row["host_wall_s"], 2), flush=True)
                if row["status"] == "startup_failed":
                    raise RuntimeError("Simulator startup failed. Inspect receipt before continuing.")
        if route_index == 0 and "pilot" not in book:
            pilot = list(book["results"].values())
            if len(pilot) != 12 or not any(row["status"] == "passed" for row in pilot):
                raise RuntimeError("Pilot has no audited pass")
            book["pilot"] = dict(completed=batch.now(), statuses=dict(Counter(r["status"] for r in pilot)))
            batch.write(ledger, book)
            seconds = sum(row["host_wall_s"] for row in pilot) / len(pilot) * (360 - len(pilot))
            batch.write(folder / "estimate.json", dict(pilot_items=len(pilot), remaining_s=seconds,
                        estimated_finished=(datetime.fromisoformat(batch.now()) + timedelta(seconds=seconds)).isoformat()))
    book["finished"] = batch.now()
    batch.write(ledger, book)


def report(folder, batch, routes, book):
    rows, pairs = [], []
    for route_name, route in routes.items():
        for method in METHODS:
            group = {}
            for arm in ARMS:
                row = book["results"].get(f"{route_name}/{method}/{arm}", {})
                measured = row.get("measured", {})
                group[arm] = item = dict(route=route_name, method=method, arm=arm,
                                         via_count=len(route["waypoints"]),
                                         points=[*route["waypoints"], route["goal"]],
                                         status=row.get("status", "pending"))
                for key in ("geometry_s", "retiming_s", "speed_reserve_s", "speed_reserve_scale",
                            "planning_s", "preflight_s", "reference_duration_s",
                            "command_to_landed_s", "fingerprint", "run", "error", "runtime_error"):
                    item[key] = row.get(key)
                for key in ("original_check_s", "confirm_s", "rmse_m", "p95_m", "peak_m",
                            "terminal_error_m", "terminal_speed_mps", "peak_tilt_deg"):
                    item[key] = measured.get(key)
                if measured:
                    item["task_s"] = max(measured["original_check_s"], measured["confirm_s"]) if measured["confirm_s"] is not None else None
                rows.append(item)
            g4 = group["g4"]
            for arm in ARMS[:2]:
                control = group[arm]
                valid = (g4["status"] == control["status"] == "passed" and bool(g4["fingerprint"])
                         and g4["fingerprint"] == control["fingerprint"])
                pair = dict(route=route_name, method=method, control=arm, valid=valid)
                for metric in ("original_check_s", "confirm_s", "task_s", "rmse_m", "p95_m"):
                    old, new = control.get(metric), g4.get(metric)
                    gain = (old - new) / old * 100. if valid and old and new is not None else None
                    pair[metric + "_gain_pct"] = gain
                    g4[f"{arm}_{metric}_gain_pct"] = gain
                pairs.append(pair)
    groups = []
    for method in (*METHODS, "all"):
        group_rows = [r for r in rows if method in ("all", r["method"])]
        group_pairs = [p for p in pairs if method in ("all", p["method"])]
        summary = dict(method=method)
        for arm in ARMS:
            statuses = Counter(r["status"] for r in group_rows if r["arm"] == arm)
            for key in ("passed", "planning_failed", "geometry_failed", "preflight_failed", "boundary_failed",
                        "startup_failed", "tracking_failed", "runtime_failed", "settling_failed", "pending",
                        "takeoff_or_preparation_failed", "sample_timing_failed", "needs_reconciliation",
                        "landing_confirmation_failed", "measured_speed_failed"):
                summary[f"{arm}_{key}"] = statuses[key]
        for arm in ARMS[:2]:
            valid = [p for p in group_pairs if p["control"] == arm and p["valid"]]
            summary[f"{arm}_pairs"] = len(valid)
            summary[f"{arm}_planned"] = len(group_rows) // len(ARMS)
            summary[f"{arm}_faster_and_more_accurate"] = sum(
                (p["original_check_s_gain_pct"] or 0.) > 0 and (p["rmse_m_gain_pct"] or 0.) > 0 for p in valid)
            for metric in ("original_check_s", "confirm_s", "task_s", "rmse_m", "p95_m"):
                values = [p[metric + "_gain_pct"] for p in valid if p[metric + "_gain_pct"] is not None]
                summary[f"{arm}_{metric}_median_gain_pct"] = median(values) if values else None
        groups.append(summary)
    for filename, data in (("trials.csv", rows), ("pairs.csv", pairs), ("summary.csv", groups)):
        fields = list(dict.fromkeys(k for row in data for k in row))
        with (folder / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(data)
    batch.write(folder / "completion.json", dict(finished=book.get("finished"), planned=len(rows),
                statuses=dict(Counter(row["status"] for row in rows)), actual_runs=sum(bool(r["run"]) for r in rows),
                audit_passes=sum(bool(r.get("audit", {}).get("passed")) for r in book["results"].values()),
                comparison=groups))


def verify_completed(folder, batch, book):
    if not book.get("finished") or len(book["results"]) != 360:
        raise ValueError("Campaign is incomplete")
    audits = {}
    logs = set()
    if batch.digest(folder / "design.json") != book["design_sha256"]:
        raise ValueError("Changed campaign design")
    design = batch.read(folder / "design.json")
    for name, digest in design["sources"].items():
        if batch.digest(folder / "source" / name) != digest:
            raise ValueError(f"Changed source snapshot: {name}")
    for name, digest in book.get("geometry_sha256", {}).items():
        if batch.digest(folder / name / "geometry.json") != digest:
            raise ValueError(f"Changed shared geometry: {name}")
    for key, row in book["results"].items():
        if "geometry_sha256" in book and row["geometry_sha256"] != book["geometry_sha256"][row["route"]]:
            raise ValueError(f"Geometry provenance differs: {key}")
        path = Path(row["plan_file"])
        if batch.digest(path) != row["plan_sha256"]:
            raise ValueError(f"Changed plan: {key}")
        if not row.get("run"):
            continue
        run = Path(row["run"])
        if run in logs:
            raise ValueError(f"Reused raw log: {key}")
        logs.add(run)
        if row["status"] == "landing_confirmation_failed":
            recovery = row["recovery"]
            receipt = Path(recovery["receipt"])
            if (batch.digest(receipt) != recovery["sha256"]
                    or batch.read(receipt)["run"] != str(run) or row["safe_landing"]
                    or not batch.read(receipt)["port_free"] or not batch.read(receipt)["processes_gone"]
                    or row["audit"]["outcome"] != "FAILED" or row["audit"]["passed"]):
                raise ValueError(f"Invalid failed-landing recovery receipt: {key}")
        else:
            completed_trial(row)
        ref = batch.read(path)
        if design.get("protocol") == 20 and row["status"] == "passed":
            if not (run / design["motion_file"]).is_file():
                raise ValueError(f"Missing phase telemetry: {key}")
        try:
            audit = audit_trial(run)
        except (ValueError, KeyError, FileNotFoundError) as error:
            if repr(error) != row.get("audit_error"):
                raise
            audit = {}
        if audit and json.loads(json.dumps(audit)) != json.loads(json.dumps(row.get("audit"))):
            raise ValueError(f"Flight audit differs: {key}")
        if row.get("measured") and measure(run, ref, row) != row["measured"]:
            raise ValueError(f"Settling audit differs: {key}")
        audits[key] = dict(run=str(run), audit_passed=audit.get("passed", False), status=row["status"])
    batch.write(folder / "final_audit.json", dict(verified=batch.now(), planned=360,
                actual_runs=len(logs), statuses=dict(Counter(r["status"] for r in book["results"].values())),
                flights=audits))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "pilot", "report", "offline", "check"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    batch = batch_module()
    routes, model = inputs(batch)
    if args.action == "offline":
        name, route = next(iter(routes.items()))
        config = configuration([*route["waypoints"], route["goal"]])
        response = load_model(DEFAULT_RESPONSE)
        bases = build_plans(config["small_field"], name, route["seed"])
        for method, base in bases.items():
            result = plan_reference(base, "g4", model, response)
            batch.write(folder / f"{method}.json", result)
            print(method, result["status"], result["retiming_s"], flush=True)
        return
    ledger = folder / "campaign.json"
    if args.action == "report":
        report(folder, batch, routes, batch.read(ledger))
        return
    if args.action == "check":
        verify_completed(folder, batch, batch.read(ledger))
        return
    with campaign_lock():
        digest = register(folder, batch, routes, model)
        book = batch.read(ledger) if ledger.exists() else dict(
            design_sha256=digest, started=batch.now(), results={})
        if book["design_sha256"] != digest:
            raise ValueError("Ledger and frozen design differ")
        if any(row["status"] in ("running", "needs_reconciliation") for row in book["results"].values()):
            raise RuntimeError("Unresolved flight. Preserve and reconcile the existing evidence before resuming.")
        if book.get("finished"):
            verify_completed(folder, batch, book)
            return
        for row in book["results"].values():
            if batch.digest(Path(row["plan_file"])) != row["plan_sha256"]:
                raise ValueError("Saved reference changed")
        batch.write(ledger, book)
        try:
            execute(folder, batch, routes, model, book, args.action == "pilot")
        finally:
            report(folder, batch, routes, book)
        if book.get("finished"):
            verify_completed(folder, batch, book)


if __name__ == "__main__":
    main()
