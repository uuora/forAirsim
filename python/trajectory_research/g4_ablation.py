"""A/B/C comparisons on an unchanged PH path with exported-clock checks."""
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter1d

from dual_target_control.small_field import reference_checks

from .g4_attitude_plan import STEPS, feasible
from .g4_guarded_planning import FieldConstrainedPlanning
from .g4_joint import EPS, QUALITY, from_plan, stretch
from .g4_locked import ApproachSolver, envelope, prefix_audit
from .g4_terminal_gradient import terminal_gradient
from .refined_adjoint import time_prices
from .settling import predict_settling

DISTANCES = (2.1,)
TAIL_CAPS = ((.1, .97), (.2, .97), (.1, .985), (.2, .985), (.35, .99), (.2, .995))
A_COST = .04
A_ARMS = ('smooth', 'jerk', 'cap', 'a')
ARMS = ('g0', 'g2', *A_ARMS, 'curvature', 'random', 'b', 'ab', 'bc', 'abc')


def qualifies(pred, before):
    return (feasible(pred) and feasible(before)
            and pred['p95_m'] <= min(QUALITY['absolute_p95_m'], QUALITY['max_p95_ratio']*before['p95_m'])
            and pred['confirm_s'] <= before['confirm_s']-.020+1e-9)


def safe(ref):
    return ref['field']['accepted'] and feasible(ref['predicted'])


def choose_tail(label, baseline, candidates):
    valid = [(k, r) for k, r in candidates if r is not None and safe(r)
             and r['duration_s'] <= baseline['duration_s']+1e-7
             and qualifies(r['predicted'], baseline['predicted'])]
    if not valid:
        return dict(baseline, selected=label, fallback=label)
    name, best = min(valid, key=lambda pair: (pair[1]['predicted']['confirm_s'],
                                             pair[1]['predicted']['p95_m'], pair[1]['duration_s']))
    return dict(best, selected=name, fallback=None)


class AblationPlanning(FieldConstrainedPlanning):
    def attempt(self, name, solver, clock, *, target, locked=None, **kw):
        before = perf_counter()
        options = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in kw.items()}
        row = dict(label=name, target_s=target, options=options)
        self.log.append(row)
        try:
            margin = .998
            if locked:
                checks = locked[0]['checks']
                field = self.path.spec['small_field']
                margin = min(1., max(margin, checks['peak_speed_mps']/field['reference_speed_mps'],
                                      checks['peak_acceleration_mps2']/field['reference_acceleration_mps2'])+1.e-7)
            row['margin'] = margin
            raw, stats = solver.optimize(clock, total=target*(1. if locked else .99985),
                                         margin=margin, budget=EPS, **kw)
            row.update(stats)
            start = perf_counter()
            if locked is None:
                raw = stretch(raw, target)
            elif raw.intervals.sum() > target+1e-7:
                raise ValueError('Terminal proposal exceeds matched reference budget')
            ref = self.reference(name, raw)
            row['export_and_forecast_s'] = perf_counter()-start
            row.update(predicted=ref['predicted'], duration_s=ref['duration_s'])
            if locked:
                prior, distance = locked
                ref['prefix'] = prefix_audit(self.path, prior['plan'], ref['plan'], distance)
                row['prefix'] = ref['prefix']
            return ref
        except ValueError as exc:
            row['rejected'] = str(exc)
            return None
        finally:
            row['wall_s'] = perf_counter()-before

    def equal_controls(self, start, budget, fallback):
        controls = {}
        spline = start.spline()
        speed = spline(spline.x, 1)*np.linalg.norm(self.path.sample(start.phase, 1), axis=1)
        for arm in A_ARMS:
            options = dict(angular=A_COST if arm == 'a' else 0., jerk=A_COST if arm == 'jerk' else 0.,
                           trust=.01, weights=np.zeros_like(start.intervals))
            if arm == 'cap':
                options['envelope'] = np.full_like(speed, .985*speed.max())
            ref = self.attempt(arm, self.solver, start, target=budget, **options)
            controls[arm] = (dict(ref, selected=arm) if ref else
                             dict(fallback, fallback='seed', selected='seed'))
        return controls

    def precision_arm(self, arm, initial, budget, seed, fallback):
        # Same proposals, selection rule and duration. Only the price or projection cost varies.
        best = dict(fallback, selected='seed', fallback='seed')
        current = initial
        rng = np.random.default_rng(seed)
        for j, (width, trust, exposure, tail) in enumerate(STEPS):
            name = f'{arm}_{j+1}'
            try:
                if arm == 'random':
                    weights = np.repeat(rng.uniform(-1., 1., 6),
                                        [len(g) for g in np.array_split(current.intervals, 6)])
                    weights -= np.mean(weights)
                elif arm == 'curvature':
                    weights = np.zeros_like(current.intervals)
                else:
                    gradient = self.forecast.gradient(self.path, current, tail_width=tail)
                    weights = time_prices(current, gradient, width)
            except ValueError as error:
                self.log.append(dict(label=name, rejected=str(error)))
                continue
            risk = (.10, .05, .02, .01, .005, .002)[j] if arm == 'curvature' else exposure*.12
            ref = self.attempt(name, self.solver, current, target=budget, weights=weights,
                               angular=A_COST if arm == 'ab' else 0., trust=trust*.35,
                               exposure=np.full_like(weights, risk))
            if ref and (not safe(best) or ref['predicted']['p95_m'] < best['predicted']['p95_m']):
                current = from_plan(ref['plan'])
                best = dict(ref, selected=name)
            elif ref:
                self.log[-1]['rejected'] = 'No predicted improvement'
        return best

    def terminal(self, label, prior):
        if not safe(prior) or 'g4_joint' not in prior['plan']:
            self.log.append(dict(label=label+'c', rejected='No eligible refined precursor'))
            return choose_tail(label, prior, [])
        start = from_plan(prior['plan'])
        try:
            info = terminal_gradient(self.forecast, self.path, start)
            price = gaussian_filter1d(info['interval_gradient'], .53)
        except ValueError as exc:
            self.log.append(dict(label=label+'_sensitivity', rejected=str(exc)))
            price = None
        pool = []
        for idx, distance in enumerate(DISTANCES):
            try:
                solver = ApproachSolver(self.path, self.model, start, distance)
            except ValueError as exc:
                self.log.append(dict(label=label+'_split', rejected=str(exc), distance_m=distance))
                continue
            for j, (start_m, ratio) in enumerate(TAIL_CAPS):
                name = f'{label}c_{idx+1}_{j+1}'
                left, cap = envelope(self.path, start, start_m, ratio)
                weights = np.where(left[1:]<start_m, -.2, 1.)
                if j >= 4 and price is not None:
                    weights = price.copy()
                weights[:solver.first_free] = 0.
                ref = self.attempt(name, solver, start, target=prior['duration_s'],
                                   locked=(prior, distance), weights=weights, trust=.003,
                                   envelope=cap, angular=.0003 if label == 'ab' else 0.)
                self.log[-1].update(cap_start_m=start_m, cap_ratio=ratio)
                pool.append((name, ref))
                if ref and not qualifies(ref['predicted'], prior['predicted']):
                    self.log[-1]['rejected'] = 'Quality cutoff or less than 20 ms earlier'
        return choose_tail(label, prior, pool)

    def plan(self, seed):
        self.log.clear()
        before = perf_counter()
        refs = {'g2': self.reforecast(self.parent['references']['g2'])}
        refs['g0'] = self.reforecast(dict(plan=self.base, duration_s=self.path.duration_s,
                                    checks=reference_checks(self.path), fallback=None,
                                    predicted=predict_settling(self.response, self.path, verify=True)))
        minimum = self.parent['references']['minimum']
        initial = from_plan(minimum['plan'])
        budget = max(refs['g2']['duration_s'], minimum['duration_s'])
        try:
            self.log.append(dict(label='seed'))
            fallback = self.reference('seed', stretch(initial, budget))
        except ValueError as exc:
            self.log[-1]['rejected'] = str(exc)
            fallback = self.reforecast(minimum) if minimum['duration_s'] == budget else refs['g2']
        refs['seed'] = fallback
        self.wall['common'] = perf_counter()-before
        begin = perf_counter()
        refs.update(self.equal_controls(initial, budget, fallback))
        self.wall['a_controls'] = perf_counter()-begin
        for arm in ('curvature', 'random', 'b', 'ab'):
            begin = perf_counter()
            refs[arm] = self.precision_arm(arm, initial, budget, seed, fallback)
            self.wall[arm] = perf_counter()-begin
        for label in ('b', 'ab'):
            begin = perf_counter()
            refs[label+'c'] = self.terminal(label, refs[label])
            self.wall[label+'c'] = perf_counter()-begin
        for name, ref in refs.items():
            ref['preflight_status'] = ('field_rejected' if not ref['field']['accepted'] else
                                       'ready' if feasible(ref['predicted']) else 'forecast_rejected')
        return refs
