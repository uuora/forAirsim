"""Terminal observations on the original SmallField clock, including post-confirmation exits."""
import numpy as np

from dual_target_control.small_field import ordered_waypoints, start_tangent_yaw
from .closed_loop_model import metrics


OBSERVATION = dict(hold_ns=500_000_000, extra_ns=3_000_000_000)


def settling_events(stamps, positions, velocities, spec, duration_s):
    """Use integer simulator ticks to test the dwell, even on irregular sample grids."""
    stamps = np.asarray(stamps, dtype=np.int64)
    p, v = np.asarray(positions), np.asarray(velocities)
    if (stamps.ndim != 1 or len(stamps) < 2 or p.shape != (len(stamps), 3)
            or p.shape != v.shape or not np.isfinite([p, v]).all()):
        raise ValueError("Expected finite, aligned position and velocity observations")
    rules = spec["small_field"]
    if rules.get("target_distance_mode") != "center" or "terminal_hold_s" in rules:
        raise ValueError("G4-C requires the center-distance, first-frame SmallField rules")
    ticks = stamps - stamps[0]
    delta = np.diff(ticks)
    if delta.min() <= 0 or delta.max() > round(rules["max_sample_gap_s"] * 1e9):
        raise ValueError("Invalid observation clock")
    times = ticks * 1e-9
    end = int(np.searchsorted(times, duration_s))
    speed = np.linalg.norm(v, axis=1)
    distance = np.linalg.norm(p - spec["waypoints"][-1], axis=1)
    inside = (distance <= rules["terminal_position_m"]) & (speed <= rules["terminal_speed_mps"])
    # A waypoint reached during the extra observation cannot repair the original trial.
    hits = ordered_waypoints(times[:end+1], p[:end+1], speed[:end+1], spec)
    ordered = all(row["passed"] for row in hits)
    has_end = end < len(times)
    complete = has_end and ticks[-1] - ticks[end] >= OBSERVATION["extra_ns"]
    result = dict(ordered=ordered, end_index=end if has_end else None,
                  end_passed=bool(has_end and inside[end] and ordered),
                  observed=bool(complete), hit_s=None, set_s=None, confirm_s=None,
                  confirm_index=None, first_exit_s=None, reexit=None)
    if not ordered:
        return result
    first = int(np.searchsorted(times, hits[-1]["hit_time_s"], side="right")) if hits else 0
    start = None
    for i in range(first, len(times)):
        if not inside[i]:
            if result["confirm_s"] is not None:
                result.update(first_exit_s=float(times[i]), reexit=True)
                break
            start = None
            continue
        if result["hit_s"] is None:
            result["hit_s"] = float(times[i])
        if start is None:
            start = i
        if result["confirm_s"] is None and ticks[i] - ticks[start] >= OBSERVATION["hold_ns"]:
            result.update(set_s=float(times[start]), confirm_s=float(times[i]), confirm_index=i,
                          reexit=False if complete else None)
    return result


def predict_settling(model, curve, verify=False):
    """Continue the same feedback loop at the goal with zero feedforward after T."""
    tick_ns = round(model.dt * 1e9)
    n = int(np.ceil(curve.duration_s / model.dt)) + int(np.ceil(OBSERVATION["extra_ns"] / tick_ns))
    ticks = np.arange(n + 1, dtype=np.int64) * tick_ns
    times = ticks * 1e-9
    ref = [curve.sample(np.minimum(times, curve.duration_s), order) for order in (0, 1, 2)]
    return predict_samples(model, times, ref, curve.spec, curve.duration_s, start_tangent_yaw(curve), verify)


def predict_samples(model, times, ref, spec, duration, heading, verify=False):
    q, qv, qa = ref
    qv[times > duration] = 0.
    qa[times > duration] = 0.
    p, v, clipped = model.trajectory(times, q, qv, qa, heading, verify=verify)
    events = settling_events(np.rint(times * 1e9).astype(np.int64), p, v, spec, duration)
    last = slice(None, events["end_index"] + 1)
    return dict(**events, **metrics(p[last] - q[last], v[last], qv[last]), limited_ticks=clipped)
