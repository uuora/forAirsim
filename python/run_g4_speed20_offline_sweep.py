"""Audit all current SmallField clocks offline. Never start a simulator."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import traceback
from time import perf_counter

import numpy as np

from dual_target_control.route_curve import decode_route
from run_g4_small_field_360 import (ARMS, CLEAN_PARAMETERS, DEFAULT_RESPONSE, EXPERIMENTS,
                                    METHODS, MODEL, ROOT, ROUTES, batch_module, configuration,
                                    inputs, load_model, plan_reference)
from trajectory_research.baselines import build_plans
from trajectory_research.g4_attitude import AttitudeForecast, AttitudeSettings


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def sources():
    paths = [Path(__file__), ROUTES, EXPERIMENTS, MODEL, DEFAULT_RESPONSE / "response.json",
             ROOT / "configs/small_field.json", ROOT / "configs/dual_target_control.json",
             ROOT / "python/improved_toppquad.py", ROOT / "python/run_g4_small_field_360.py",
             ROOT / "python/run_g4_b.py", ROOT / "python/fast_panel.py",
             ROOT / "python/dual_target_control/small_field.py",
             ROOT / "python/dual_target_control/route_curve.py",
             *sorted((ROOT / "python/trajectory_research").glob("*.py"))]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def inspect_clock(result, forecasts, base):
    """Unchanged plan, distinct synthetic observation grids. No flight claims."""
    meta = {k: v for k, v in result.items() if k not in ("plan", "search")}
    if "plan" not in result:
        meta["search"] = result.get("search", [])
        return meta
    plan = result["plan"]
    curve = decode_route(plan)
    meta["geometry_sha256"] = hashlib.sha256(json.dumps(
        [base[k] for k in ("route", "baseline", "timed_segments", "waypoint_times")],
        sort_keys=True).encode()).hexdigest()
    meta["trajectory_sha256"] = hashlib.sha256(json.dumps(
        [plan["timed_segments"],plan["waypoint_times"]], sort_keys=True).encode()).hexdigest()
    meta["stress"] = {}
    for substeps, forecast in forecasts.items():
        pred, state, _ = forecast.predict(curve, return_states=True)
        speed = np.linalg.norm(state[:, 3:6], axis=1)
        idx = int(np.argmax(speed))
        t = idx * forecast.dt
        meta["stress"][str(substeps*3)] = dict(peak_mps=float(speed[idx]), at_s=t,
            reference_at_peak_mps=float(np.linalg.norm(curve.sample(min(t,curve.duration_s), 1))),
            reexit=pred["reexit"], end_passed=pred["end_passed"], confirm_s=pred["confirm_s"],
            limited_ticks=pred["limited_ticks"])
    if "improved_toppquad" in plan:
        g = plan["improved_toppquad"]
        timing = plan["g4_joint"]
        info = next(r for r in g["search"] if r.get("label") == "abc_gradient")
        meta["g4"] = dict(initial_s=g.get("initial_toppquad_wall_s"),
            initial_reference_s=g.get("baseline_reference_s"), gradient=info,
            max_geometry_error_m=timing["max_geometry_error_m"],
            max_jump_rad_s=timing["junctions"]["max_jump_rad_s"],
            dynamics=timing["dynamics"]["passed"],
            rotor_screen=timing["refinement"]["time_domain_rotors"]["passed"],
            rotor_scale=g["search"][-1].get("rotor_time_scale"))
    return meta


def run_route(output, name, route, model, pending):
    cfg = configuration([*route["waypoints"], route["goal"]])
    response = load_model(DEFAULT_RESPONSE)
    if cfg["geometric_tracking"] != response.gains:
        raise ValueError("Changed gains")
    # Keep physics substep at 3 ms. Only the forecast control interval varies.
    forecasts = {n: AttitudeForecast(response, model, AttitudeSettings(dt=.003*n, substeps=n))
                 for n in (6, 8)}
    try:
        bases = build_plans(cfg["small_field"], name, route["seed"], require_feasible=False)
        failure = None
    except (RuntimeError, ValueError) as error:
        failure = dict(status="geometry_failed", error=repr(error))
    rows = {}
    for method, arm in pending:
        key = f"{name}/{method}/{arm}"
        path = output / name / f"{method}-{arm}.json"
        if path.is_file():
            rows[key] = read(path)
            continue
        start = perf_counter()
        try:
            result = failure or plan_reference(bases[method], arm, model, response)
            info = inspect_clock(result, forecasts, None if failure else bases[method])
            json.dumps(info, allow_nan=False)
        except Exception as exc:
            info = dict(status="exception", error=repr(exc), traceback=traceback.format_exc())
        rec = dict(route=name, method=method, arm=arm, elapsed_s=perf_counter()-start, **info)
        write(path, rec)
        rows[key] = rec
        print(key, rec["status"], round(rec["elapsed_s"], 2), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    routes, model = inputs(batch_module())
    design = dict(sources=sources(), parameters=CLEAN_PARAMETERS, workers=args.workers,
                  arms=list(ARMS), simulated_intervals_ms=[18,21,24], airsim=False)
    frozen = out / "offline_design.json"
    summary_path = out / "summary.json"
    if frozen.exists():
        if read(frozen) != design:
            raise ValueError("Offline design changed. Use a new output directory.")
    elif any(out.iterdir()):
        raise ValueError("Missing design in nonempty output directory")
    else:
        write(frozen, design)
    summary = read(summary_path) if summary_path.is_file() else dict(
        protocol="20-offline-abc", planned=len(routes)*len(METHODS)*len(ARMS),
        completed=0, records={}, finished=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = []
        for name, route in routes.items():
            pending = [(method, arm) for method in METHODS for arm in ARMS
                       if f"{name}/{method}/{arm}" not in summary["records"]]
            if pending:
                jobs.append(pool.submit(run_route, out, name, route, model, pending))
        for future in as_completed(jobs):
            summary["records"].update(future.result())
            summary["completed"] = len(summary["records"])
            write(summary_path, summary)
    if sources() != design["sources"] or len(summary["records"]) != summary["planned"]:
        raise RuntimeError("Incomplete sweep or changed sources")
    summary["finished"] = True
    write(summary_path, summary)


if __name__ == "__main__":
    main()
