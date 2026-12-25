"""Coupled retiming candidates, timing controls and post-export checks for SmallField."""
from time import perf_counter

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import gaussian_filter1d

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks, start_tangent_yaw
from .g4_dynamics import check_dynamics
from .g4_junctions import audit_jumps
from .g4_solver import JointClock, JointSolver
from .settling import predict_settling
from .terminal_braking import braking_point, eligible
from .time_sensitivity import export_clock, sampled_reference, smooth_start, verify_export, window_profiles


EPS = .45  # Development budget in rad/s, not a calibrated flight limit.
ARMS = ("g2", "smooth", "jerk", "a", "b", "ab", "bc", "abc")
QUALITY = dict(absolute_p95_m=.20, max_p95_ratio=1.05, max_reference_increase_s=0.)
SETTINGS = dict(smooth={}, jerk=dict(jerk=.04, jerk_budget=EPS),
                a=dict(angular=.04, budget=EPS))


def stretch(clock, duration):
    ratio = duration / clock.intervals.sum()
    if ratio < 1. - 1e-7:
        raise ValueError("Cannot compress an equal-time control")
    return JointClock(clock.phase, clock.intervals*ratio, tuple(x/ratio for x in clock.boundary_rates))


def from_plan(plan):
    data = plan["g4_joint"]
    return JointClock(np.asarray(data["phase"]), np.asarray(data["intervals_s"]), tuple(data["boundary_rates"]))


def sensitivity(path, clock, model):
    """Predict central differences of the moving-frame transverse P95 for six exchanges."""
    profiles = window_profiles(clock.intervals)
    t = model.grid(clock.intervals.sum())
    heading = start_tangent_yaw(path)
    changes = []
    for profile in profiles:
        values = []
        for sign in (-1., 1.):
            trial = JointClock(clock.phase, clock.intervals + sign*.012*profile, clock.boundary_rates)
            spline = trial.spline()
            ref = sampled_reference(path, spline, np.minimum(t, spline.x[-1]))
            values.append(model.rollout(t, *ref, heading=heading)["p95_m"])
        changes.append((values[1]-values[0])/.024)
    grad = np.repeat(changes, [len(i) for i in np.array_split(clock.intervals, len(changes))])
    grad = gaussian_filter1d(grad, 2.)
    grad -= grad.mean()
    # Also price time where the forecast has sustained high lateral error.
    spline = clock.spline()
    q, v, a = sampled_reference(path, spline, np.minimum(t, spline.x[-1]))
    p, _, _ = model.trajectory(t, q, v, a, heading)
    speed = np.linalg.norm(v, axis=1)
    error = np.linalg.norm(np.cross(p-q, v), axis=1)/np.maximum(.2, speed)
    risk = np.interp((spline.x[1:]+spline.x[:-1])*.5, t, gaussian_filter1d(error, 6.))
    risk = (risk/max(1e-8, risk.max()))**4
    return grad / max(1e-9, np.max(abs(grad))), risk, changes


class Retiming:
    def __init__(self, base, original, response):
        self.base = base
        self.path, self.start, self.smoothing = smooth_start(base, original)
        self.response = response
        self.model = original["toppquad"]["dynamics_model"]
        self.solver = JointSolver(self.path, self.model)
        self.log = []
        self.original = original
        self.arc_grid = np.linspace(0., self.path.duration_s, 4001)
        arc = cumulative_trapezoid(np.linalg.norm(self.path.sample(self.arc_grid, 1), axis=1),
                                   self.arc_grid, initial=0.)
        self.left = arc[-1] - np.interp(self.solver.phase, self.arc_grid, arc)

    def solve(self, arm, mode, initial, **kwargs):
        row = dict(arm=arm, mode=mode, options={key: v.tolist() if isinstance(v, np.ndarray) else v
                                             for key, v in kwargs.items()})
        self.log.append(row)
        start = perf_counter()
        try:
            out, stats = self.solver.optimize(initial, **SETTINGS[mode], **kwargs)
            raw = reference_checks(decode_route(export_clock(self.base, self.path, out, "raw")))
            rules = self.path.spec["small_field"]
            scale = max(1., raw["peak_speed_mps"]/rules["reference_speed_mps"],
                        np.sqrt(raw["peak_acceleration_mps2"]/rules["reference_acceleration_mps2"]))
            if scale > 1.:
                scale *= 1.000001
                out = stretch(out, out.intervals.sum()*scale)
            row.update(stats, raw_checks=raw, export_scale=float(scale), duration_s=float(out.intervals.sum()))
            return out
        except ValueError as error:
            row["rejected"] = str(error)
            return None
        finally:
            row["wall_s"] = perf_counter() - start

    def reference(self, arm, clock=None):
        if clock is None:
            plan = self.original
            if arm != "g2":
                raise ValueError("Missing clock")
        else:
            plan = verify_export(self.base, self.path, clock, "joint_" + arm)
            data = plan.pop("g4_b")
            data.update(boundary_rates=list(clock.boundary_rates), rotor_thrust_recomputed=True)
            curve = decode_route(plan)
            dynamics = check_dynamics(self.path, clock, self.model, curve)
            if not dynamics["passed"]:
                raise ValueError("Failed independent discrete dynamics")
            gravity = self.model["nominal_gravity_mps2"]
            audit = audit_jumps(self.path, curve, gravity, EPS)
            if arm in ("a", "ab", "abc") and audit["max_jump_rad_s"] > EPS+1e-6:
                raise ValueError("Final projected rate jump exceeds development budget")
            if arm == "jerk" and audit["max_jerk_jump"] > EPS*gravity+1e-6:
                raise ValueError("Final jerk jump exceeds comparison budget")
            data.update(junctions=audit, dynamics=dynamics)
            plan["g4_joint"] = data
        curve = decode_route(plan)
        checks = reference_checks(curve)
        pred = predict_settling(self.response, curve, verify=True)
        if not checks["passed"]:
            raise ValueError("Rejected continuous reference")
        return dict(plan=plan, duration_s=curve.duration_s, checks=checks, predicted=pred,
                    braking=braking_point(curve), fallback=None)

    def exchange(self, arm, mode, baseline):
        initial = from_plan(baseline["plan"])
        grad, risk, changes = sensitivity(self.path, initial, self.response)
        duration = baseline["duration_s"]
        best = dict(baseline, fallback=mode)
        for strength, weights in ((0., 1.+1.4*grad), (.8, 1.+.3*grad), (3., 1.+.1*grad),
                                  (10., 1.+.2*grad), (3., 1.-.7*risk)):
            clock = self.solve(arm, mode, initial, weights=weights, total=duration,
                               exposure=strength*(.35+risk))
            row = self.log[-1]
            row["sensitivity"] = changes
            if clock is None:
                continue
            try:
                ref = self.reference(arm, stretch(clock, duration))
            except ValueError as exc:
                row["rejected"] = str(exc)
                continue
            pred = ref["predicted"]
            row["predicted"] = pred
            if not eligible(pred, QUALITY["absolute_p95_m"]):
                row["rejected"] = "quality"
            elif pred["p95_m"] < best["predicted"]["p95_m"]:
                best = ref
            else:
                row["rejected"] = "no improvement"
        return best

    def brake(self, arm, mode, baseline):
        initial = from_plan(baseline["plan"])
        grad, risk, _ = sensitivity(self.path, initial, self.response)
        before = baseline["predicted"]
        limit = min(QUALITY["absolute_p95_m"], before["p95_m"]*QUALITY["max_p95_ratio"])
        best = dict(baseline, fallback="ab" if arm == "abc" else "b")
        mid = .5*(self.left[1:]+self.left[:-1])
        onset = baseline["braking"]["remaining_m"]
        for strength, distance, cap, trust in ((0., 0., .5, .02), (.12, .10, .42, .02),
                                               (.25, .16, .53, .04), (.5, .19, .53, .1),
                                               (1., .22, .62, .15), (1.5, .10, .5, .45),
                                               (2., .16, .53, 1.5), (.3, .1, .5, 3.)):
            # Price time up to the terminal region. Keep precision pressure on the
            # route and move the speed envelope before solving the entire trajectory.
            window = np.clip(1.-mid/max(.1, onset), 0., 1.)**2
            price = (1.+strength*(.1*grad-.2*risk))*(1.-.8*window)
            envelope = np.where(self.left <= distance, cap, 2.)
            clock = self.solve(arm, mode, initial, weights=price, total=baseline["duration_s"],
                               envelope=envelope, trust=trust, exposure=strength*(.35+risk))
            row = self.log[-1]
            row.update(distance_m=distance, target_mps=cap, strength=strength)
            if clock is None:
                continue
            try:
                ref = self.reference(arm, clock)
            except ValueError as exc:
                row["rejected"] = str(exc)
                continue
            pred = ref["predicted"]
            row["predicted"] = pred
            if (not eligible(pred, limit) or not eligible(before, QUALITY["absolute_p95_m"])
                    or ref["duration_s"] > baseline["duration_s"] + 1e-7):
                row["rejected"] = "quality or duration"
            elif (pred["confirm_s"], pred["p95_m"]) < (
                    best["predicted"]["confirm_s"], best["predicted"]["p95_m"]) and (
                        pred["confirm_s"] < before["confirm_s"] - .0199999):
                best = ref
            else:
                row["rejected"] = "no earlier confirmation"
        return best

    def plan(self):
        arms = {"g2": self.reference("g2")}
        minimum = {}
        for mode in SETTINGS:
            for margin in (.995, .98, .96):
                clock = self.solve(mode, mode, self.start, margin=margin)
                if clock is not None:
                    try:
                        self.reference(mode, clock)
                    except ValueError as exc:
                        self.log[-1].update(rejected=str(exc))
                        continue
                    minimum[mode] = clock
                    break
            if mode not in minimum:
                raise ValueError("Failed constrained reference for " + mode)
        duration = max([self.start.intervals.sum(), *(x.intervals.sum() for x in minimum.values())])
        for mode, clock in minimum.items():
            arms[mode] = self.reference(mode, stretch(clock, duration))
        for mode, b, c in (("smooth", "b", "bc"), ("a", "ab", "abc")):
            arms[b] = self.exchange(b, mode, arms[mode])
            arms[c] = self.brake(c, mode, arms[b])
        return {arm: arms[arm] for arm in ARMS}
