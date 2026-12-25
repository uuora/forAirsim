"""G4 near-rest refinement, equal-time controls and budgeted terminal braking."""
from time import perf_counter

import numpy as np
from scipy.integrate import cumulative_trapezoid

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from .g4_joint import EPS, QUALITY, Retiming, from_plan, stretch
from .g4_junctions import audit_jumps
from .g4_refined import RefinedSolver, subdivide
from .refined_adjoint import time_prices, timing_gradient
from .refined_checks import check_pieces, check_refined_dynamics
from .settling import predict_settling
from .terminal_braking import braking_point, eligible
from .time_sensitivity import export_clock, verify_export


ARMS = ("g2", "anchor", "minimum", "uniform", "curvature", "precision", "rapid")
EQUAL = ("anchor", "uniform", "curvature", "precision")
CONTRASTS = (("g2", "rapid"), ("uniform", "precision"), ("curvature", "precision"),
             ("anchor", "precision"), ("anchor", "uniform"), ("uniform", "curvature"),
             ("g2", "minimum"), ("minimum", "rapid"), ("g2", "precision"))
SOLVER = dict(splits=8, end_splits=5, launch_jerk=11.7, decel=.185, snap_limit=265., pulse_penalty=.00045)
EDGE_LIMITS = dict(max_jerk_mps3=12., max_snap_mps4=300., max_opposing_accel_mps2=.20,
                   speed_variation_against_motion_mps=.08)
METHOD = dict(edge_limits=EDGE_LIMITS, solver=SOLVER, equal_time=list(EQUAL), equal_searches=3,
              angles_rad_s=EPS, min_improvement_s=.02, quality=QUALITY, max_growth_vs_g2_s=0.,
              primary=[["g2", "rapid"], ["uniform", "precision"]],
              order="within-route rotation, reverse odd routes and even repetitions")


class RotorScreenError(ValueError):
    """The exported clock failed the smooth-piece rotor allocation check."""


def refined_witness(path, clock, model, curve, *, edge_limits=EDGE_LIMITS):
    dynamics = check_refined_dynamics(path, clock, model, curve)
    if not dynamics["passed"]:
        raise ValueError("Failed 100-node dynamics or continuous phase-acceleration check")
    audit = audit_jumps(path, curve, model["nominal_gravity_mps2"], EPS)
    if max(audit["max_pva_jump"]) > 1e-6 or audit["max_jump_rad_s"] > EPS+1e-6:
        raise ValueError("Final continuity or projected jump exceeded the budget")
    details = check_pieces(curve, dynamics["times_s"], model)
    for region in ("launch", "approach"):
        for key, limit in edge_limits.items():
            if details[region][key] > limit+1e-6:
                raise ValueError(f"{region} {key} exceeded {limit}: {details[region][key]}")
    if not details["time_domain_rotors"]["passed"]:
        raise RotorScreenError("Time-domain smooth-piece rotor screen failed")
    return dict(dynamics=dynamics, junctions=audit, refinement=details)


def rapid_eligible(item, g2):
    limit = min(QUALITY["absolute_p95_m"], g2["predicted"]["p95_m"]*QUALITY["max_p95_ratio"])
    return (item["duration_s"] <= g2["duration_s"]+1e-7 and eligible(item["predicted"], limit)
            and eligible(g2["predicted"], QUALITY["absolute_p95_m"])
            and item["predicted"]["confirm_s"] <= g2["predicted"]["confirm_s"]-.02+1e-8)


def choose_rapid(g2, candidates):
    valid = [(name, item) for name, item in candidates if item is not None and rapid_eligible(item, g2)]
    if not valid:
        # A literal G2 replay is reported separately. It has no additional G4 witness.
        return dict(g2, fallback="g2", selected="g2")
    name, fastest = min(valid, key=lambda pair: (pair[1]["predicted"]["confirm_s"],
                                                pair[1]["predicted"]["p95_m"], pair[1]["duration_s"]))
    return dict(fastest, selected=name, fallback="minimum" if name == "minimum" else None)


class RefinedPlanning:
    def __init__(self, base, original, response):
        self.base = base
        self.old = Retiming(base, original, response)
        self.path = self.old.path
        self.model = self.old.model
        self.response = response
        self.solver = RefinedSolver(self.path, self.model, **SOLVER)
        self.log = []
        self.wall = {}
        s = np.linspace(0., self.path.duration_s, 4001)
        arc = cumulative_trapezoid(np.linalg.norm(self.path.sample(s, 1), axis=1), s, initial=0.)
        self.left = arc[-1]-np.interp(self.solver.phase, s, arc)

    def reference(self, label, clock):
        plan = verify_export(self.base, self.path, clock, "refined_"+label)
        timing = plan.pop("g4_b")
        curve = decode_route(plan)
        timing.update(boundary_rates=list(clock.boundary_rates), rotor_thrust_recomputed=True,
                      **refined_witness(self.path, clock, self.model, curve))
        plan["g4_joint"] = timing
        pred = predict_settling(self.response, curve, verify=True)
        if not pred["end_passed"] or pred["limited_ticks"] or not pred["observed"]:
            raise ValueError("Predicted tracking, end-frame or saturation failure")
        return dict(plan=plan, duration_s=curve.duration_s, checks=reference_checks(curve),
                    predicted=pred, braking=braking_point(curve), fallback=None)

    def trial(self, label, start_clock, *, equal=None, margin=.998, **options):
        before = perf_counter()
        row = dict(label=label, equal_s=equal, margin=margin, options={
            key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in options.items()})
        self.log.append(row)
        try:
            if equal is not None:
                options["total"] = equal*.99985
            raw, stats = self.solver.optimize(start_clock, margin=margin, angular=.0003, budget=EPS, **options)
            row.update(stats)
            checks = reference_checks(decode_route(export_clock(self.base, self.path, raw, "screen")))
            rules = self.path.spec["small_field"]
            ratio = max(1., checks["peak_speed_mps"]/rules["reference_speed_mps"],
                        np.sqrt(checks["peak_acceleration_mps2"]/rules["reference_acceleration_mps2"]))
            target = raw.intervals.sum()*(ratio*1.000001 if ratio > 1. else 1.)
            if equal is not None and target > equal+1e-8:
                raise ValueError("Analytic peak correction would exceed the equal-time budget")
            clock = stretch(raw, target if equal is None else equal)
            row.update(peak_scale=float(ratio), duration_s=float(clock.intervals.sum()))
            ref = self.reference(label, clock)
            row["predicted"] = ref["predicted"]
            return ref
        except ValueError as exc:
            row["rejected"] = str(exc)
            return None
        finally:
            row["wall_s"] = perf_counter()-before

    def equal_arm(self, label, uniform):
        duration = uniform["duration_s"]
        best = dict(uniform, fallback="uniform", selected="uniform")
        seed = from_plan(uniform["plan"])
        for step in range(METHOD["equal_searches"]):
            name = f"{label}_{step+1}"
            gradient = None
            if label == "precision":
                initial = from_plan(best["plan"])
                try:
                    gradient = timing_gradient(self.path, initial, self.response)
                except ValueError as exc:
                    self.log.append(dict(label=name, rejected=str(exc)))
                    continue
                price = time_prices(initial, gradient, (.16, .13, .11)[step])
                pressure, trust = .08, (.12, .20, .45)[step]
            else:
                initial = seed
                price = np.zeros_like(initial.intervals)
                pressure, trust = (1., .25, .05)[step], (.001, .012, .05)[step]
            result = self.trial(name, initial, equal=duration, weights=price, trust=trust,
                                exposure=np.full_like(price, pressure))
            row = self.log[-1]
            row["linearization"] = gradient
            if result is None:
                continue
            forecast = result["predicted"]
            if not eligible(forecast, QUALITY["absolute_p95_m"]):
                row["rejected"] = "predicted quality or re-exit"
            elif forecast["p95_m"] >= best["predicted"]["p95_m"]:
                row["rejected"] = "no predicted P95 improvement"
            else:
                best = dict(result, selected=name)
        return best

    def brake(self, minimum, g2):
        duration = g2["duration_s"]
        slack = duration-minimum["duration_s"]
        candidates = [("minimum", minimum)]
        if slack >= .02:
            initial = from_plan(minimum["plan"])
            spline = initial.spline()
            speed = np.linalg.norm(self.path.sample(initial.phase, 1), axis=1)*spline(spline.x, 1)
            mid = .5*(self.left[1:]+self.left[:-1])
            for i, (distance, strength) in enumerate(((.22, .95), (.17, .5))):
                name = f"brake_{i+1}"
                region = self.left <= distance
                cap = max(.42, float(speed[region].max())-min(.30, strength*slack))
                if cap >= speed[region].max()-1e-6:
                    self.log.append(dict(label=name, rejected="terminal envelope inactive"))
                    continue
                ref = self.trial(name, initial, weights=np.where(mid<=distance, .03, 1.),
                                 envelope=np.where(region, cap, 2.), trust=0., total=duration)
                self.log[-1].update(distance_m=distance, cap_mps=cap, slack_s=slack)
                if ref is not None and not rapid_eligible(ref, g2):
                    self.log[-1]["rejected"] = "reference budget, quality or predicted confirmation"
                candidates.append((name, ref))
        else:
            self.log.append(dict(label="brake", rejected="no time margin", slack_s=slack))
        return choose_rapid(g2, candidates)

    def plan(self):
        start = perf_counter()
        g2 = self.old.reference("g2")
        self.wall["g2_checks"] = perf_counter()-start
        start = perf_counter()
        for margin in (.995, .98, .96):
            clock = self.old.solve("a", "a", self.old.start, margin=margin)
            if clock is None:
                continue
            try:
                coarse = self.old.reference("a", clock)
                break
            except ValueError as exc:
                self.old.log[-1]["rejected"] = str(exc)
        else:
            raise ValueError("No valid 100-node seed")
        self.wall["coarse"] = perf_counter()-start
        start = perf_counter()
        budget = max(self.old.start.intervals.sum(), coarse["duration_s"])
        seed = subdivide(stretch(clock, budget), self.solver.phase)
        for margin in (.998, .995, .988):
            minimum = self.trial("minimum", seed, margin=margin, trust=0.)
            if minimum is not None:
                break
        else:
            raise ValueError("No admissible refined reference")
        self.wall["minimum"] = perf_counter()-start
        start = perf_counter()
        rapid = self.brake(minimum, g2)
        self.wall["rapid"] = perf_counter()-start
        start = perf_counter()
        budget = max(budget, minimum["duration_s"])
        anchor = self.old.reference("a", stretch(clock, budget))
        uniform = self.reference("uniform", stretch(from_plan(minimum["plan"]), budget))
        self.wall["equal_controls"] = perf_counter()-start
        arms = dict(g2=g2, anchor=anchor, minimum=minimum, uniform=uniform, rapid=rapid)
        for label in ("curvature", "precision"):
            start = perf_counter()
            arms[label] = self.equal_arm(label, uniform)
            self.wall[label] = perf_counter()-start
        return {key: arms[key] for key in ARMS}
