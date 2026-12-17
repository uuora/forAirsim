"""Run new SmallField baseline and TOPPQuad pairs with the rotor thrust step limit disabled."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from audit_small_field import audit_trial
from dual_target_control.dynamics import generic_quadx_model
from dual_target_control.route_curve import decode_route
from dual_target_control.small_field_live import SmallFieldRuntime
from fast_panel import configuration, read
from trajectory_research.baselines import METHODS, build_plans
from trajectory_research.toppquad import retime_plan

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[1]
ROUTES = ROOT / "configs/small_field_routes.json"
FIELD = ROOT / "configs/small_field.json"
PH_PAIR = ROOT / "reports/toppquad_reference_limits_20261214/airsim_ph_pair.json"


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    # A Windows reader can briefly hold the old receipt open during atomic replacement.
    for attempt in range(30):
        try:
            temporary.replace(path)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in {5, 32} or attempt == 29:
                raise
            sleep(.1)


class TimedRuntime(SmallFieldRuntime):
    landed_at = None
    additional_source_paths = SmallFieldRuntime.additional_source_paths + [ROUTES]

    def _land(self):
        owned = self._flight_owned
        super()._land()
        if owned and not self._flight_owned:
            self.landed_at = perf_counter()


def wait_for(runtime, predicate, timeout):
    deadline = perf_counter() + timeout
    while perf_counter() < deadline:
        state = runtime.snapshot()
        if predicate(state):
            return state
        if state["status"] == "ERROR" and not state["running"]:
            raise RuntimeError(state["message"])
        sleep(.05)
    raise TimeoutError(runtime.snapshot()["message"])


def fly(config, model, route_id, plan, row):
    settings = deepcopy(config)
    settings["curve_experiment"] = dict(auto_show_scene=False, baseline_experiment_id=route_id, plan=plan)
    runtime = TimedRuntime(settings)
    try:
        runtime.start_simulator()
        ready = wait_for(runtime, lambda state: state["connected"] and state["status"] == "READY", 120.)
        if generic_quadx_model(ready["dynamics"]) != model:
            raise RuntimeError("Live dynamics differ from the planning model")
        issued = perf_counter()
        runtime.start()
        wait_for(runtime, lambda state: state.get("result_ready") and state["run_dir"] and not state["running"],
                 max(90., 50. + row["reference_duration_s"]))
    except (RuntimeError, TimeoutError) as error:
        row.update(runtime_error=str(error))
    finally:
        runtime.shutdown()
        row["runtime_closed"] = runtime.wait_closed(75.)
        row["run"] = runtime.snapshot()["run_dir"] or None
    if row["run"]:
        run = Path(row["run"])
        cleanup_path = run / "cleanup.json"
        cleanup = read(cleanup_path) if cleanup_path.is_file() else {}
        row["safe_landing"] = all(cleanup.get(key) is True for key in ("landed", "disarmed", "api_control_released"))
        if runtime.landed_at is not None:
            row["command_to_landed_s"] = runtime.landed_at - issued
        try:
            audit = audit_trial(run)
        except (ValueError, KeyError, FileNotFoundError) as error:
            row["audit_error"] = repr(error)
        else:
            row["audit"] = audit
            row["fingerprint"] = audit.get("condition_fingerprint")
        if (run / "trace.json").is_file():
            states = read(run / "trace.json")["states"]
            row["samples"] = len(states)
            row["measured_peak_acceleration_mps2"] = max((state["acceleration_mps2"] for state in states), default=None)
    if row.get("audit", {}).get("passed"):
        row["status"] = "passed"
    elif row.get("audit", {}).get("metrics"):
        row["status"] = "tracking_failed"
    else:
        row["status"] = "runtime_failed"


def prepare(config, route_id, seed, model, methods, path):
    if path.is_file():
        return read(path)
    started = perf_counter()
    bases = build_plans(config["small_field"], route_id, seed, require_feasible=False)
    shared = perf_counter() - started
    result = {}
    for method in methods:
        base = bases[method]
        normal = dict(plan=base, planning_wall_s=shared, retiming_wall_s=0.)
        alternate = dict(planning_wall_s=shared, retiming_wall_s=0.)
        if not base["baseline"]["reference_checks"]["passed"]:
            for trial in (normal, alternate):
                trial.update(status="reference_rejected", error="基线参考连续时间预检未通过")
        else:
            started = perf_counter()
            try:
                alternate["plan"] = retime_plan(base, model)
            except (ValueError, RuntimeError) as error:
                alternate.update(status="planning_failed", error=str(error))
            elapsed = perf_counter() - started
            alternate.update(planning_wall_s=shared + elapsed, retiming_wall_s=elapsed)
        result[method] = dict(baseline=normal, toppquad=alternate)
    write(path, result)
    return result


def main():
    routes = read(ROUTES)
    assert len(routes) == 30
    model = read(PH_PAIR)["dynamics_model"]
    field = read(FIELD)
    assert (field["reference_speed_mps"], field["reference_acceleration_mps2"], field["max_tilt_deg"]) == (1.6, 1.5, 20.)
    design_path = OUTPUT / "design.json"
    design = dict(route_sha256=digest(ROUTES), field_sha256=digest(FIELD), routes=routes, methods=METHODS,
                  rotor_thrust_step_limit_n=None,
                  field=field, dynamics_model=model, total=len(routes) * len(METHODS) * 2,
                  sources={name: digest(ROOT / name) for name in (
                      "python/trajectory_research/baselines.py", "python/trajectory_research/spatial_ph.py",
                      "python/trajectory_research/toppquad.py", "python/dual_target_control/small_field_live.py",
                      "python/dual_target_control/geometric_control.py", "python/audit_small_field.py",
                  )})
    if design_path.is_file():
        assert design == read(design_path)
    else:
        write(design_path, design)
    campaign_path = OUTPUT / "campaign.json"
    campaign = read(campaign_path) if campaign_path.is_file() else dict(started=now(), results={})
    results = campaign["results"]
    if any(row["status"] == "running" or not row.get("runtime_closed", True)
           or (row.get("run") and not row.get("safe_landing")) for row in results.values()):
        raise RuntimeError("Last run requires reconciliation before resuming")
    for scene_index, (route_id, route) in enumerate(routes.items()):
        config = configuration([*route["waypoints"], route["goal"]])
        route_dir = OUTPUT / route_id
        route_dir.mkdir(exist_ok=True)
        plan_path = route_dir / "plans.json"
        plan_table = prepare(config, route_id, None, model, METHODS, plan_path)
        for method_index, (method, label) in enumerate(METHODS.items()):
            order = ("baseline", "toppquad") if (scene_index + method_index) % 2 == 0 else ("toppquad", "baseline")
            for timing in order:
                key = f"{route_id}/{method}/{timing}"
                if key in results:
                    continue
                prepared = plan_table[method][timing]
                plan = prepared.get("plan")
                row = {name: value for name, value in prepared.items() if name != "plan"}
                row.update(route=route_id, intermediate_points=len(route["waypoints"]),
                           method=method, label=label, timing=timing, started=now(),
                           plans_file=str(plan_path))
                results[key] = row
                if plan is not None:
                    row["reference_duration_s"] = decode_route(plan).duration_s
                    row["reference"] = (plan["toppquad"] if timing == "toppquad" else plan["baseline"])["reference_checks"]
                    if timing == "toppquad":
                        receipt = plan["toppquad"]
                        assert receipt["rotor_thrust_step_limit_n"] is None
                        assert receipt["solver_source_sha256"] != receipt["source_sha256"]
                if "status" not in row:
                    row["status"] = "running"
                    write(campaign_path, campaign)
                    fly(config, model, route_id, plan, row)
                    if (row["status"] == "runtime_failed" and not row["run"] and row["runtime_closed"]
                            and any(reason in row.get("runtime_error", "")
                                    for reason in ("动力回执", "AirSim ping failed"))):
                        row["startup_attempts"] = [deepcopy(row)]
                        row.pop("runtime_error", None)
                        row.update(status="running", started=now())
                        write(campaign_path, campaign)
                        fly(config, model, route_id, plan, row)
                row["finished"] = now()
                write(campaign_path, campaign)
                print(len(results), "/", design["total"], key, row["status"],
                      row.get("runtime_error") or row.get("audit", {}).get("error") or "", flush=True)
                if not row.get("runtime_closed", True) or (row.get("run") and not row.get("safe_landing")):
                    raise RuntimeError("Failed to confirm release of the simulator")
    campaign["finished"] = now()
    assert len(results) == design["total"]
    assert digest(ROUTES) == design["route_sha256"] and digest(FIELD) == design["field_sha256"]
    write(campaign_path, campaign)


if __name__ == "__main__":
    main()

