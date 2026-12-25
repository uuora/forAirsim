"""Offline tracking-aware clock search for frozen SmallField paths."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve
from scipy.stats import qmc

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from trajectory_research.toppquad import UPSTREAM, export_reference


DT = 0.025
LAG_CENTERS = np.linspace(0., 1.0, 11)
LAGS = np.arange(0., 1.251, DT)
KERNELS = np.exp(-0.5 * ((LAGS[:, None] - LAG_CENTERS) / 0.065)**2)
KERNELS /= KERNELS.sum(axis=0)
CLOCK_KNOTS = np.linspace(0., 1., 9)


def columns(values, x, xp):
    return np.column_stack([np.interp(x, xp, column) for column in values.T])


def magnitude(values):
    return np.linalg.norm(values, axis=1)


def response_features(velocity, acceleration):
    inputs = np.stack([velocity, acceleration], axis=2)
    response = fftconvolve(inputs[..., None], KERNELS[:, None, None, :], axes=0)
    return response[:len(inputs)].reshape(len(inputs), 3, -1)


def time_grid(duration):
    return np.r_[np.arange(0., duration - 1e-10, DT), duration]


def train_response(examples):
    """Fit horizontal and vertical FIR responses from complete training flights."""
    normal = np.zeros((2, 2 * len(LAG_CENTERS), 2 * len(LAG_CENTERS)))
    rhs = np.zeros((2, 2 * len(LAG_CENTERS), 2))
    for time, ref_v, ref_a, error_p, error_v in examples:
        features = response_features(ref_v, ref_a)
        targets = np.stack([error_p, error_v], axis=2)
        keep = time >= 1.
        for index, axes in enumerate((slice(0, 2), slice(2, 3))):
            x = features[keep, axes].reshape(-1, features.shape[-1])
            y = targets[keep, axes].reshape(-1, 2)
            normal[index] += x.T @ x
            rhs[index] += x.T @ y
    penalty = 0.0001 * np.trace(normal, axis1=1, axis2=2) / normal.shape[-1]
    if np.any(penalty <= 0):
        raise ValueError("The training flights lack informative motion")
    return np.linalg.solve(normal + penalty[:, None, None] * np.eye(normal.shape[-1]), rhs)


def predict(coefficients, velocity, acceleration):
    features = response_features(velocity, acceleration)
    responses = np.einsum("tak,ako->tao", features, coefficients[[0, 0, 1]])
    return responses[:, :, 0], responses[:, :, 1]


@dataclass
class PathClock:
    anchors: np.ndarray
    h: np.ndarray

    @property
    def times(self):
        rates = np.sqrt(self.h)
        return np.r_[0., np.cumsum(2. * np.diff(self.anchors) / (rates[1:] + rates[:-1]))]

    def scaled(self, duration):
        return PathClock(self.anchors, self.h * (self.times[-1] / duration)**2)

    def pullback(self, time):
        times = self.times
        index = np.searchsorted(times, time, side="right").clip(1, len(times) - 1) - 1
        dt = time - times[index]
        rates = np.sqrt(self.h)
        phase_accel = np.diff(rates)[index] / np.diff(times)[index]
        phase = self.anchors[index] + dt * (rates[index] + 0.5 * dt * phase_accel)
        return np.clip(phase, self.anchors[0], self.anchors[-1]), rates[index] + dt * phase_accel, phase_accel

    def time_at(self, phase):
        index = np.searchsorted(self.anchors, phase, side="right").clip(1, len(self.h) - 1) - 1
        delta = phase - self.anchors[index]
        rate_sum = np.sqrt(np.interp(phase, self.anchors, self.h)) + np.sqrt(self.h[index])
        elapsed = np.divide(2. * delta, rate_sum, out=np.zeros_like(delta), where=rate_sum > 0)
        return self.times[index] + elapsed

    def export(self, base_plan, curve, suffix):
        plan = export_reference(base_plan, curve, dict(anchors=self.anchors, h=self.h, times_s=self.times))
        plan["group_id"] = base_plan["group_id"] + "+" + suffix
        return plan


def uniform_and_threshold(base_plan, g2):
    curve = decode_route(base_plan)
    receipt = g2["toppquad"]
    if receipt["upstream"] != UPSTREAM or receipt["rotor_thrust_step_limit_n"] is not None:
        raise ValueError("The input does not use the pinned G2 conditions")
    clock = PathClock(np.asarray(receipt["anchors"]),
                      np.asarray(receipt["h"]) / receipt["export_time_scale"]**2)
    r1 = curve.sample(clock.anchors, 1)
    r2 = curve.sample(clock.anchors, 2)
    speed = magnitude(r1)
    tangent = np.divide(r1, speed[:, None], out=np.zeros_like(r1), where=speed[:, None] > 1e-9)
    normal = r2 - (r2 * tangent).sum(axis=1)[:, None] * tangent
    load = magnitude(normal) * clock.h
    times = clock.times
    grid = np.linspace(0., times[-1], 1001)
    excess = np.maximum(0., np.interp(grid + 0.20, times, load) - 1.)
    dilation = 1. + gaussian_filter1d(excess, 0.18 / (grid[1] - grid[0]), mode="constant")
    local = PathClock(clock.anchors, clock.h / np.interp(times, grid, dilation))
    checks = reference_checks(decode_route(local.export(base_plan, curve, "threshold")))
    limits = curve.spec["small_field"]
    correction = max(1., checks["peak_speed_mps"] / limits["reference_speed_mps"],
                     np.sqrt(checks["peak_acceleration_mps2"] / limits["reference_acceleration_mps2"]))
    duration = local.times[-1] * (correction * 1.000001 if correction > 1. else 1.)
    return curve, clock.scaled(duration), local.scaled(duration), load


def path_measurements(curve, anchors, load):
    phase = np.linspace(0., curve.duration_s, 8001)
    xyz = curve.sample(phase)
    arc = np.r_[0., np.cumsum(magnitude(np.diff(xyz, axis=0)))]
    arc_phase = np.interp(np.linspace(0., arc[-1], 401), arc, phase)
    arc_phase = arc_phase[1:-1]
    weight = np.interp(arc_phase, anchors, load)
    turns = weight > 1.
    metric = "g2_normal_acceleration_above_1"
    if turns.sum() < 5:
        turns = weight >= np.quantile(weight, 0.75)
        metric = "top_quartile_g2_normal_acceleration"
    turn_phase = arc_phase[turns]
    tangent = curve.sample(turn_phase, 1)
    tangent /= magnitude(tangent)[:, None]
    tail = np.interp(max(0., arc[-1] - 0.5), arc, phase)
    return phase, arc, turn_phase, tangent, tail, metric


def tracking_metrics(error_p, error_v, times, turn_times, tangent):
    turn_error = columns(error_p, turn_times, times)
    along = (turn_error * tangent).sum(axis=1)
    cross = turn_error - along[:, None] * tangent
    return dict(turn_rmse_m=float(np.sqrt(np.mean((cross**2).sum(axis=1)))),
                terminal_error_m=float(np.linalg.norm(error_p[-1])),
                terminal_speed_mps=float(np.linalg.norm(error_v[-1])))


def optimize(base_plan, g2, coefficients):
    """Search fixed-duration clocks and export the best continuously prechecked candidate."""
    curve, uniform, threshold, normal = uniform_and_threshold(base_plan, g2)
    anchors = uniform.anchors
    duration = uniform.times[-1]
    times = time_grid(duration)
    phase, arc, turn_phase, tangent, tail, metric = path_measurements(curve, anchors, normal)
    arc_fraction = np.interp(anchors, phase, arc) / arc[-1]
    basis = CubicSpline(CLOCK_KNOTS, np.eye(len(CLOCK_KNOTS)), bc_type="natural")(arc_fraction)
    limits = curve.spec["small_field"]
    # Include both sides of each speed-squared interpolation knot in the screen.
    screen_phase = (anchors[:-1, None] + np.diff(anchors)[:, None] * np.linspace(0., 1., 5)).ravel()
    r1_screen = curve.sample(screen_phase, 1)
    r2_screen = curve.sample(screen_phase, 2)

    def metrics(clock):
        current_phase, rate, phase_accel = clock.pullback(times)
        derivative = curve.sample(current_phase, 1)
        velocity = derivative * rate[:, None]
        acceleration = curve.sample(current_phase, 2) * rate[:, None]**2 + derivative * phase_accel[:, None]
        ep, ev = predict(coefficients, velocity, acceleration)
        result = tracking_metrics(ep, ev, times, clock.time_at(turn_phase), tangent)
        return dict(result, final_half_meter_s=float(duration - clock.time_at(np.array([tail]))[0]))

    def sampled_feasible(clock):
        h = np.interp(screen_phase, anchors, clock.h)
        slope = np.repeat(np.diff(clock.h) / np.diff(anchors), 5)
        speed = magnitude(r1_screen) * np.sqrt(h)
        accel = magnitude(r2_screen * h[:, None] + 0.5 * r1_screen * slope[:, None])
        return (speed.max() <= limits["reference_speed_mps"] + 1e-8
                and accel.max() <= limits["reference_acceleration_mps2"] + 1e-8)

    base_metrics = metrics(uniform)
    ranked = [(uniform, base_metrics), (threshold, metrics(threshold))]
    offsets = qmc.Sobol(d=len(CLOCK_KNOTS) - 1, scramble=True, seed=1303).random_base2(8)

    def perturb(center, offsets, width):
        for offset in offsets:
            # A global multiplier cancels when the clock is normalized to the target duration.
            log_multiplier = basis @ (width * (np.r_[offset, .5] - .5))
            proposed = PathClock(anchors, center.h * np.exp(log_multiplier)).scaled(duration)
            if sampled_feasible(proposed):
                yield proposed, metrics(proposed)

    for center in (uniform, threshold):
        ranked.extend(perturb(center, offsets, 0.44))

    def satisfies_terminal(result):
        return all(result[key] <= base_metrics[key] + 1e-10
                   for key in ("terminal_error_m", "terminal_speed_mps"))

    def satisfies_tail_time(result):
        return result["final_half_meter_s"] >= base_metrics["final_half_meter_s"] - 1e-10

    local_factors = (0.22, 0.12, 0.06)
    local_batches = np.split(qmc.Sobol(d=offsets.shape[1], scramble=True, seed=2707).random_base2(8), 4)

    def refine(accept):
        feasible = [candidate for candidate in ranked if accept(candidate[1])]
        loss = lambda candidate: candidate[1]["turn_rmse_m"]
        for width, batch in zip(local_factors, local_batches):
            center = min(feasible, key=loss)[0]
            feasible.extend(candidate for candidate in perturb(center, batch, width) if accept(candidate[1]))
        return sorted(feasible, key=loss)

    def select(name, eligible):
        for index, (clock, result) in enumerate(eligible):
            plan = clock.export(base_plan, curve, name)
            exported = decode_route(plan)
            checks = reference_checks(exported)
            if checks["passed"]:
                audit_phase = phase[::8]
                geometry_error = magnitude(exported.sample(clock.time_at(audit_phase)) - curve.sample(audit_phase)).max()
                if geometry_error > 1e-7 or abs(exported.duration_s - duration) > 1e-8:
                    raise ValueError(f"Clock export changed geometry or total duration for {name}")
                return dict(plan=plan, metrics=result, checks=checks, rank_checks=index + 1,
                            max_sampled_geometry_error_m=float(geometry_error),
                            clock=dict(anchors=clock.anchors.tolist(), h=clock.h.tolist(),
                                       duration_s=float(duration)))
        raise ValueError(f"No continuously feasible candidate for {name}")

    references = {
        "uniform": select("uniform", [(uniform, base_metrics)]),
        "threshold": select("threshold", [(threshold, metrics(threshold))]),
        "turn_only": select("turn_only", refine(lambda _: True)),
        "fixed_tail": select("fixed_tail", refine(satisfies_tail_time)),
        "terminal": select("terminal", refine(satisfies_terminal)),
    }
    return dict(references=references, candidates=2 * (len(offsets) + 1), sampled_feasible=len(ranked),
                refinement_candidates_per_arm=len(local_factors) * len(local_batches[0]), turn_metric=metric,
                geometry_preserved_by_composition=True, rotor_thrust_recomputed=False)

