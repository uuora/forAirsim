"""Prepare and fly the three frozen references for the first G3 pilot."""
import argparse
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter1d

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from fast_panel import configuration, read
from trajectory_research.toppquad import UPSTREAM, export_reference

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "small_field_30_routes_no_thrust_step_20261214"
ROUTE = "random-3via-10"
METHOD = "spatial-quintic-ph"
GROUPS = ("g2", "uniform", "local")
NORMAL_TRIGGER = 1.0
LOOKAHEAD_S = 0.20
SMOOTHING_S = 0.18

spec = spec_from_file_location("small_field_batch", ORIGINAL / "run.py")
batch = module_from_spec(spec)
spec.loader.exec_module(batch)


def phase_times(anchors, h):
    rates = np.sqrt(h)
    return np.r_[0., np.cumsum(2 * np.diff(anchors) / (rates[:-1] + rates[1:]))]


def phase_sample(anchors, times, h, phase):
    """Return the exact clock at arbitrary phases within the linear h interpolation."""
    indices = np.searchsorted(anchors, phase, side="right").clip(1, len(anchors) - 1) - 1
    delta = phase - anchors[indices]
    rates = np.sqrt(np.interp(phase, anchors, h))
    denominator = rates + np.sqrt(h[indices])
    return times[indices] + np.divide(2 * delta, denominator,
                                     out=np.zeros_like(delta), where=denominator > 0)


def flight_phase(clock, time):
    anchors, times, rates = (np.asarray(clock[key]) for key in ("anchors", "times", "rates"))
    time = np.minimum(time, times[-1])
    indices = np.searchsorted(times, time, side="right").clip(1, len(times) - 1) - 1
    elapsed = time - times[indices]
    slope = np.diff(rates)[indices] / np.diff(times)[indices]
    return anchors[indices] + rates[indices] * elapsed + 0.5 * slope * elapsed**2


def prepare(route, folder):
    source = ORIGINAL / route / "plans.json"
    frozen = read(source)[METHOD]
    base = frozen["baseline"]["plan"]
    baseline = deepcopy(frozen["toppquad"]["plan"])
    original = baseline["toppquad"]
    if original["upstream"] != UPSTREAM or original["rotor_thrust_step_limit_n"] is not None:
        raise ValueError("Unexpected G2 source or thrust constraints")
    curve = decode_route(base)
    limits = curve.spec["small_field"]
    cfg = configuration()
    for key in ("reference_speed_mps", "reference_acceleration_mps2", "waypoint_radius_m",
                "terminal_position_m", "terminal_speed_mps", "max_tilt_deg"):
        if limits[key] != cfg["small_field"][key]:
            raise ValueError(f"Current and frozen conditions differ for {key}")

    anchors = np.asarray(original["anchors"])
    g2_h = np.asarray(original["h"]) / original["export_time_scale"]**2
    g2_times = phase_times(anchors, g2_h)
    tangent = curve.sample(anchors, derivative=1)
    normal = curve.sample(anchors, derivative=2)
    speed = np.linalg.norm(tangent, axis=1)
    unit = np.divide(tangent, speed[:, None], out=np.zeros_like(tangent), where=speed[:, None] > 1e-9)
    normal -= np.sum(normal * unit, axis=1)[:, None] * unit
    normal_load = np.linalg.norm(normal, axis=1) * g2_h
    grid = np.linspace(0, g2_times[-1], 1001)
    step = grid[1] - grid[0]
    started = perf_counter()
    excess = np.maximum(0., np.interp(grid + LOOKAHEAD_S, g2_times, normal_load) / NORMAL_TRIGGER - 1.)
    dilation = 1. + gaussian_filter1d(excess, SMOOTHING_S / step, mode="constant")
    local_h = g2_h / np.interp(g2_times, grid, dilation)
    local_unscaled = export_reference(base, curve, dict(anchors=anchors, h=local_h, times_s=phase_times(anchors, local_h)))
    pre_scale = reference_checks(decode_route(local_unscaled))
    correction = max(1., pre_scale["peak_speed_mps"] / limits["reference_speed_mps"],
                     np.sqrt(pre_scale["peak_acceleration_mps2"] / limits["reference_acceleration_mps2"]))
    if correction > 1.:
        local_h /= (correction * 1.000001)**2
    local_duration = phase_times(anchors, local_h)[-1]
    uniform_h = g2_h / (local_duration / g2_times[-1])**2
    overhead = perf_counter() - started

    output = {}
    phase = np.linspace(anchors[0], anchors[-1], 1001)
    positions = curve.sample(phase)
    for name, h in zip(GROUPS, (g2_h, uniform_h, local_h), strict=True):
        times = phase_times(anchors, h)
        plan = baseline if name == "g2" else export_reference(base, curve, dict(anchors=anchors, h=h, times_s=times))
        if name != "g2":
            plan["group_id"] = base["group_id"] + "+" + name
            plan["g3_experiment"] = dict(g2_upstream=UPSTREAM, timing=name, original_plan_sha256=batch.digest(source))
        retimed = decode_route(plan)
        checks = reference_checks(retimed)
        position_error = np.linalg.norm(retimed.sample(phase_sample(anchors, times, h, phase)) - positions, axis=1)
        if not checks["passed"] or position_error.max() > 1e-7:
            raise ValueError(f"{name}: invalid reference or geometry mismatch")
        output[name] = dict(plan=plan, clock=dict(anchors=anchors.tolist(), times=times.tolist(),
                                                 rates=np.sqrt(h).tolist()),
                            checks=checks, geometry_error_m=float(position_error.max()),
                            duration_s=retimed.duration_s)
    if abs(output["uniform"]["duration_s"] - output["local"]["duration_s"]) > 1e-8:
        raise ValueError("The pilot timing comparison requires equal reference durations")
    batch.write(folder / "references.json", dict(route=route, method=METHOD, upstream=UPSTREAM,
                source=str(source.relative_to(HERE.parents[1])), source_sha256=batch.digest(source),
                dynamics_model=original["dynamics_model"], parameters=dict(normal_trigger_mps2=NORMAL_TRIGGER,
                lookahead_s=LOOKAHEAD_S, smoothing_s=SMOOTHING_S, rollup_correction=correction),
                g2_archived_retiming_wall_s=frozen["toppquad"]["retiming_wall_s"],
                local_construction_wall_s=overhead, g2_normal_mps2=normal_load.tolist(),
                groups=output))


def fly(folder, retry_clock_gap=False):
    references = read(folder / "references.json")
    receipt_path = folder / "campaign.json"
    receipt = read(receipt_path) if receipt_path.exists() else dict(started=batch.now(), results={})
    frozen_field = references["groups"]["g2"]["plan"]["route"]["small_field"]
    cfg = configuration(frozen_field["waypoints"], frozen_field["start"])
    if cfg["small_field"] != frozen_field:
        raise ValueError("Runtime configuration differs from the frozen field")
    cfg["airsim"]["require_fresh"] = True
    for group in GROUPS:
        attempts = receipt["results"].setdefault(group, [])
        previous = attempts[-1] if attempts else {}
        if previous and not previous.get("runtime_closed"):
            raise SystemExit(f"{group}: simulator cleanup is unverified")
        if previous.get("run") and not previous.get("safe_landing"):
            raise SystemExit(f"{group}: safe landing is unverified")
        previous_error = previous.get("audit", {}).get("error") or ""
        clock_retry = retry_clock_gap and "实测状态采样间隔异常" in previous_error
        if previous.get("safe_landing") and not clock_retry:
            continue
        ref = references["groups"][group]
        row = dict(group=group, started=batch.now(), reference_duration_s=ref["duration_s"])
        if clock_retry:
            row["retry_of"] = previous["run"]
            row["retry_reason"] = previous_error
        attempts.append(row)
        batch.write(receipt_path, receipt)
        print(f"Starting {group}, {row['reference_duration_s']:.3f} s", flush=True)
        batch.fly(cfg, references["dynamics_model"], references["route"], ref["plan"], row)
        row["finished"] = batch.now()
        batch.write(receipt_path, receipt)
        print(group, row["status"], row.get("runtime_error") or row.get("audit", {}).get("error"), flush=True)
        if not row.get("safe_landing") or not row.get("runtime_closed"):
            raise SystemExit(f"{group}: launch or cleanup failed, see campaign.json")
    receipt["finished"] = batch.now()
    batch.write(receipt_path, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "fly"))
    parser.add_argument("--route", default=ROUTE, choices=(ROUTE, "random-3via-07", "random-3via-02"))
    parser.add_argument("--retry-clock-gap", action="store_true")
    args = parser.parse_args()
    folder = HERE if args.route == ROUTE else HERE / args.route
    if args.action == "prepare":
        folder.mkdir(exist_ok=True)
        prepare(args.route, folder)
    else:
        fly(folder, args.retry_clock_gap)
