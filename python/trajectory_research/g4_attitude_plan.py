"""Attitude-aware ablation for exported PH clocks, independent of measured outcomes."""
from dataclasses import asdict
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter1d

from dual_target_control.route_curve import decode_route
from .g4_attitude import AttitudeForecast, AttitudeSettings
from .g4_joint import QUALITY, from_plan
from .g4_refined import RefinedSolver
from .g4_terminal_gradient import terminal_gradient
from .refined_adjoint import time_prices
from .refined_plan import METHOD as REFINEMENT, SOLVER, RefinedPlanning
from .terminal_braking import braking_point, eligible
from .settling import predict_settling
from dual_target_control.small_field import reference_checks


ARMS = ("g0", "g2", "rapid", "guarded", "balanced", "uniform", "curvature", "precision", "attitude3", "attitude6")
EQUAL = ("uniform", "curvature", "precision", "attitude3", "attitude6")
CONTRASTS = (("g2", "balanced"), ("g2", "guarded"), ("uniform", "attitude6"),
             ("curvature", "attitude3"), ("precision", "attitude3"), ("attitude3", "attitude6"),
             ("curvature", "attitude6"), ("g2", "rapid"), ("rapid", "guarded"),
             ("g0", "g2"), ("g0", "balanced"), ("g2", "attitude6"), ("uniform", "curvature"),
             ("uniform", "precision"), ("uniform", "attitude3"), ("precision", "attitude6"))
# The equal-time controls all start at the same uniform reference.
STEPS = ((.16, .12, .08, None), (.11, .26, .025, None), (.095, .63, 0., None),
         (.070, 1.25, 0., .010), (.068, 1.75, 0., None), (.06, 3.5, 0., None))
GUARD = dict(absolute_m=.194, ratio=1.025, minimum_s=.020, duration_fractions=[.14, .29, .52, .76, 1.])
PROFILE = dict(revision="attitude_v1", settings=asdict(AttitudeSettings()), inherited=REFINEMENT,
               profile_steps=[list(x) for x in STEPS], guard=GUARD, equal_time=list(EQUAL),
               primary=[["g2","balanced"], ["g2","guarded"], ["uniform","attitude6"]],
               checks="Same PH, pinned dynamics, continuous limits and unchanged measured qualification")


def feasible(pred):
    return (pred["ordered"] and pred["end_passed"] and pred["observed"] and not pred["limited_ticks"]
            and pred["confirm_s"] is not None and pred["reexit"] is False)


def guard_ok(ref, baseline):
    """Operational guard on the candidate. The paired absolute cutoff also applies to G2 in analysis."""
    pred, g2 = ref["predicted"], baseline["predicted"]
    cutoff = min(GUARD["absolute_m"], GUARD["ratio"]*g2["p95_m"])
    return (feasible(g2) and eligible(pred, cutoff) and ref["duration_s"] <= baseline["duration_s"]+1e-7
            and pred["confirm_s"] <= g2["confirm_s"]-GUARD["minimum_s"]+1e-8)


def choose_guarded(refs, extra):
    baseline = refs["g2"]
    pool = [(k, refs[k]) for k in ("rapid", "balanced")]
    pool.extend(extra)
    valid = [(k, ref) for k, ref in pool if ref is not None and guard_ok(ref, baseline)]
    if not valid:
        return dict(baseline, selected="g2", fallback="g2")
    name, ref = min(valid, key=lambda item: (item[1]["predicted"]["confirm_s"],
                                             item[1]["predicted"]["p95_m"], item[1]["duration_s"]))
    return dict(ref, selected=name, fallback=name if name in refs else None)


class AttitudePlanning(RefinedPlanning):
    """Use previously frozen comparators, never the paired flight ledger."""

    def __init__(self, parent, response, *, solver_options=None):
        self.parent = parent
        self.base = parent["base"]
        self.path = decode_route(self.base)
        self.model = parent["dynamics_model"]
        self.response = response
        self.forecast = AttitudeForecast(response, self.model)
        self.solver = RefinedSolver(self.path, self.model, **(SOLVER if solver_options is None else solver_options))
        self.log = []
        self.wall = {}

    def reforecast(self, ref):
        prediction = self.forecast.predict(decode_route(ref["plan"]))
        return dict(ref, translational_prediction=ref["predicted"], predicted=prediction)

    def reference(self, label, clock):
        ref = self.reforecast(super().reference(label, clock))
        if not feasible(ref["predicted"]):
            raise ValueError("Failed attitude forecast, predicted clipping or re-exit")
        return ref

    def equal_search(self, baseline, balanced):
        """Three or six steps at the common budget, or six at G2's original duration."""
        seed = self.parent["references"]["minimum"] if balanced else baseline
        current = seed
        best = dict(baseline, selected="g2" if balanced else "uniform", fallback="g2" if balanced else "uniform")
        label = "balanced" if balanced else "attitude"
        duration = baseline["duration_s"]
        halfway = best
        if balanced and seed["duration_s"] > duration*(1.-.00015):
            self.log.append(dict(label=label, rejected="No verified seed below duration cap"))
            return best, best
        begin = perf_counter()
        for j, (width, trust, exposure, tail) in enumerate(STEPS):
            if j == 3:
                halfway = best
                self.wall[label+"_first3"] = perf_counter()-begin
            clock = from_plan(current["plan"])
            name = label+"_step"+str(j+1)
            try:
                gradient = self.forecast.gradient(self.path, clock, tail_width=tail)
            except ValueError as exc:
                self.log.append(dict(label=name, rejected=str(exc)))
                continue
            weights = time_prices(clock, gradient, width)
            ref = self.trial(name, clock, equal=duration, weights=weights,
                             trust=trust*(.35 if balanced else 1.),
                             exposure=np.full_like(weights, exposure*(.12 if balanced else 1.)))
            self.log[-1]["direction"] = gradient
            if ref is None:
                continue
            pred = ref["predicted"]
            if pred["p95_m"] < best["predicted"]["p95_m"]:
                best = dict(ref, selected=name)
                current = best
            else:
                self.log[-1]["rejected"] = "no attitude-model improvement"
        return halfway, best

    def guarded(self, refs):
        base = refs["g2"]
        seed = from_plan(self.parent["references"]["minimum"]["plan"])
        slack = base["duration_s"]-seed.intervals.sum()
        trials = []
        if slack > .002:
            initial = seed
            for i in range(2):
                name = "terminal_step"+str(i+1)
                try:
                    info = terminal_gradient(self.forecast, self.path, initial)
                except ValueError as exc:
                    self.log.append(dict(label=name, rejected=str(exc)))
                    break
                price = gaussian_filter1d(info["interval_gradient"], .53)
                ref = self.trial(name, initial, weights=price, total=base["duration_s"]*.99998,
                                 trust=(.012, .19)[i])
                self.log[-1]["direction"] = info
                if ref is not None:
                    initial = from_plan(ref["plan"])
                    trials.append((name, ref))
            try:
                g = self.forecast.gradient(self.path, seed)
            except ValueError as exc:
                self.log.append(dict(label="guard", rejected=str(exc)))
            else:
                price = .65+time_prices(seed, g, .125)
                for i, fraction in enumerate(GUARD["duration_fractions"]):
                    name = "guard_step"+str(i+1)
                    cap = seed.intervals.sum()+slack*fraction
                    ref = self.trial(name, seed, weights=price, total=cap*.99998, trust=.002,
                                     exposure=np.full_like(price, .005))
                    self.log[-1].update(slack_fraction=fraction, direction=g)
                    trials.append((name, ref))
        else:
            self.log.append(dict(label="guard", rejected="No duration slack"))
        for name, ref in trials:
            if ref is not None and not guard_ok(ref, base):
                next(x for x in self.log if x["label"] == name)["rejected"] = "guard or time cutoff"
        return choose_guarded(refs, trials)

    def plan(self):
        t = perf_counter()
        refs = {k: self.reforecast(self.parent["references"][k])
                for k in ("g2", "rapid", "uniform", "curvature", "precision")}
        path = self.path
        g0 = dict(plan=self.base, duration_s=path.duration_s, checks=reference_checks(path),
                  predicted=predict_settling(self.response, path, verify=True), fallback=None,
                  braking=braking_point(path))
        if not g0["checks"]["passed"]:
            raise ValueError("Invalid ordinary PH reference")
        refs["g0"] = self.reforecast(g0)
        self.wall["comparators"] = perf_counter()-t
        t = perf_counter()
        refs["attitude3"], refs["attitude6"] = self.equal_search(refs["uniform"], False)
        self.wall["attitude"] = perf_counter()-t
        t = perf_counter()
        _, refs["balanced"] = self.equal_search(refs["g2"], True)
        self.wall["balanced"] = perf_counter()-t
        t = perf_counter()
        refs["guarded"] = self.guarded(refs)
        self.wall["guarded"] = perf_counter()-t
        return {k:refs[k] for k in ARMS}
