"""Local direction for changing the last stable terminal crossing, at fixed sample indices."""
import numpy as np

from dual_target_control.small_field import start_tangent_yaw
from .refined_adjoint import clock_vjp
from .settling import OBSERVATION
from .time_sensitivity import sampled_reference


def crossing_seed(ticks, positions, velocity, goal, rules, index):
    """Differentiate linear interpolation of the last threshold crossed.

    This fractional crossing is used only to produce proposals. Confirmation
    is still evaluated on integer timestamps with the full dwell and exit rule.
    """
    if not 0 < index < len(ticks) or ticks[index] <= ticks[index-1]:
        raise ValueError("Missing terminal bracket")
    step = (int(ticks[index])-int(ticks[index-1]))*1e-9
    active = []
    for offset, label, array, limit in (
            (0, "position", positions-goal, rules["terminal_position_m"]),
            (3, "speed", velocity, rules["terminal_speed_mps"])):
        vectors = array[index-1:index+1]
        norms = np.linalg.norm(vectors, axis=1)
        gap = norms[0]-norms[1]
        if norms[0]>limit>=norms[1] and gap>1e-8 and norms.min()>1e-8:
            fraction = (norms[0]-limit)/gap
            weights = np.array([1.-fraction, fraction])*(step/gap)
            active.append((fraction, offset, label, vectors*(weights/norms)[:, None]))
    if not active:
        raise ValueError("No descending threshold at the start of the final dwell")
    fraction, offset, label, derivative = max(active, key=lambda item: item[0])
    seed = np.zeros((len(ticks), 6))
    seed[index-1:index+1, offset:offset+3] = derivative
    return float(ticks[index-1]*1e-9+fraction*step), label, seed


def terminal_gradient(plant, path, clock):
    spline = clock.spline()
    duration = spline.x[-1]
    last = int(np.ceil(duration/plant.dt)) + int(np.ceil(OBSERVATION["extra_ns"]/plant.dt_ns))
    ticks = np.arange(last+1, dtype=np.int64)*plant.dt_ns
    t = np.minimum(ticks*1e-9, duration)
    values = sampled_reference(path, spline, t)
    pred, state, _ = plant.rollout(values, path.spec, start_tangent_yaw(path), duration, True)
    if (not pred["end_passed"] or pred["limited_ticks"] or pred["confirm_s"] is None
            or pred["reexit"] is not False or pred["set_s"]>=duration):
        raise ValueError("No stable pre-end crossing for local differentiation")
    k = int(round(pred["set_s"]/plant.dt))
    axis = np.array([1., 1., -1.])
    time, label, dstate = crossing_seed(ticks, state[:, :3]*axis, state[:, 3:6]*axis,
                                        path.spec["waypoints"][-1], path.spec["small_field"], k)
    request = plant.inputs(values, path.spec["waypoints"][-1], duration)
    seed = np.zeros_like(state)
    seed[:, :6] = dstate*np.tile(axis, 2)
    _, du = plant.backward(k)(seed[k], state[k-1::-1].T, request[:, k-1::-1], seed[k-1::-1].T)
    adjoint = np.asarray(du).T[::-1]
    dq, dv, da = (adjoint[:, i:i+3] for i in (0, 3, 6))
    phase = np.clip(spline(t[:k]), 0., path.duration_s)
    r, b = spline(t[:k], 1)[:, None], spline(t[:k], 2)[:, None]
    first, second, third = (path.sample(phase, i) for i in (1, 2, 3))
    gs = np.sum(dq*first + dv*second*r + da*(third*r**2+second*b), axis=1)
    gr = np.sum(dv*first + 2.*da*second*r, axis=1)
    gb = np.sum(da*first, axis=1)
    gradient, boundary = clock_vjp(clock, t[:k], gs, gr, gb)
    if not np.isfinite(np.r_[gradient, boundary]).all():
        raise ValueError("Non-finite terminal sensitivity")
    return dict(crossing_s=time, active=label, interval_gradient=gradient.tolist(),
                boundary_gradient=boundary.tolist(), predicted=pred)
