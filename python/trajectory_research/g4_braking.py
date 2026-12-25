"""G4 module C on the same PH clock as A and B. No simulator dependency."""
from time import perf_counter

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq

from dual_target_control.route_curve import decode_route
from .g4_ablation import qualifies, safe
from .g4_budget import BudgetPlanning, PENALTY, pace_ok
from .g4_joint import EPS, QUALITY, from_plan
from .g4_locked import ApproachSolver, prefix_audit
from .g4_terminal_gradient import terminal_gradient


APPROACH_M = 2.1
TRUST = .05
RESERVE_S = (.12, .06)


def approach_peak(curve):
    """Last speed peak above the settling limit, ignoring sub-threshold ripples."""
    limit = curve.spec['small_field']['terminal_speed_mps']
    t = np.linspace(0., curve.duration_s, 4001)
    v = curve.sample(t, 1)
    speed = np.linalg.norm(v, axis=1)
    power = np.sum(v * curve.sample(t, 2), axis=1)
    idx = np.flatnonzero((power[:-1] > 0.) & (power[1:] <= 0.)
                         & (np.maximum(speed[:-1], speed[1:]) > limit))
    if not len(idx):
        return None
    i = idx[-1]
    when = brentq(lambda x: np.dot(curve.sample(x, 1), curve.sample(x, 2)), t[i], t[i+1])
    arc = cumulative_trapezoid(speed, t, initial=0.)
    return dict(time_s=float(when), speed_mps=float(np.linalg.norm(curve.sample(when, 1))),
                remaining_m=float(arc[-1]-np.interp(when, t, arc)))


def budgets(prior_s, cap_s, equal):
    """A matched ABC has no extra time. A speed candidate may spend G2 slack."""
    if not np.isfinite([prior_s, cap_s]).all() or prior_s <= 0. or prior_s > cap_s + 1.e-7:
        raise ValueError('Invalid terminal time budget')
    if equal:
        return [prior_s]
    result = []
    for reserve in RESERVE_S:
        value = min(prior_s + reserve, cap_s)
        if not result or abs(result[-1]-value) > 1.e-7:
            result.append(value)
    return result


def reject_reason(prior, candidate, g2=None):
    if not safe(prior) or not safe(candidate):
        return 'Field or tracking forecast failed'
    if g2 is None:
        if abs(candidate['duration_s']-prior['duration_s']) > 1.e-7:
            return 'Unequal ABC duration'
    elif not safe(g2) or not pace_ok(candidate, g2):
        return 'G2 time, clearance or pace quality guard'
    before, after = prior['predicted'], candidate['predicted']
    if max(before['p95_m'], after['p95_m']) > QUALITY['absolute_p95_m'] or (
            after['p95_m'] > QUALITY['max_p95_ratio']*before['p95_m']):
        return 'Precursor quality guard'
    if not qualifies(after, before):
        return 'Less than 20 ms earlier than precursor'
    return None


class G4Planning(BudgetPlanning):
    """Optimize the active entry event. Choose only after a fresh exported rollout."""

    def brake_event(self, label, prior, g2=None):
        fallback = dict(prior, selected=label, fallback=label)
        row = dict(label=label+'_event', candidates=[])
        self.log.append(row)
        if not safe(prior) or 'g4_joint' not in prior['plan']:
            row['rejected'] = 'No eligible refined precursor'
            return fallback
        if prior['predicted']['p95_m'] > QUALITY['absolute_p95_m']:
            row['rejected'] = 'Precursor exceeds paired P95 cutoff'
            return fallback
        start = from_plan(prior['plan'])
        equal = g2 is None
        try:
            caps = budgets(prior['duration_s'], (prior if equal else g2)['duration_s'], equal)
            info = terminal_gradient(self.forecast, self.path, start)
            solver = ApproachSolver(self.path, self.model, start, APPROACH_M)
        except ValueError as exc:
            row['rejected'] = str(exc)
            return fallback
        # Let the onset and rates move freely inside the locked approach. The
        # event derivative prices both advancing and delaying each interval.
        price = np.asarray(info['interval_gradient']).copy()
        price[:solver.first_free] = 0.
        ca = solver.ca
        if equal:
            solver.opti.subject_to(ca.sum2(solver.dt) == prior['duration_s'])
        field, checks = self.path.spec['small_field'], prior['checks']
        margin = min(1., max(.998, checks['peak_speed_mps']/field['reference_speed_mps'],
                             checks['peak_acceleration_mps2']/field['reference_acceleration_mps2'])+1e-7)
        row.update(active=info['active'], crossing_s=info['crossing_s'], first_free=solver.first_free,
                   before_peak=approach_peak(decode_route(prior['plan'])), margin=margin,
                   free_prices=price[solver.first_free:].tolist(), budgets_s=caps)
        pool = []
        for j, cap in enumerate(caps):
            name = f'{label}_brake_{j+1}'
            item = dict(label=name, cap_s=cap)
            row['candidates'].append(item)
            begin = perf_counter()
            try:
                clock, stats = solver.optimize(start, total=cap+1.e-8, margin=margin, budget=EPS,
                                               weights=price, trust=TRUST, angular=PENALTY)
                item.update(stats)
                if clock.intervals.sum() > cap+1.e-7:
                    raise ValueError('Reference exceeds terminal budget')
                item['linear_gain_ms'] = float(1000.*price.dot(start.intervals-clock.intervals))
                # FieldConstrainedPlanning.reference writes field evidence into
                # the current log entry. Keep each attempt under its own name.
                self.log.append(item)
                try:
                    ref = self.reference(name, clock)
                finally:
                    self.log.pop()
                audit = prefix_audit(self.path, prior['plan'], ref['plan'], APPROACH_M)
                gain = prior['predicted']['confirm_s']-ref['predicted']['confirm_s']
                peak = approach_peak(decode_route(ref['plan']))
                item.update(duration_s=ref['duration_s'], predicted=ref['predicted'],
                            gain_ms=1000.*gain, prefix=audit, after_peak=peak)
                reason = reject_reason(prior, ref, g2)
                if reason:
                    raise ValueError(reason)
                ref.update(prefix=audit, selected=name, fallback=None, preflight_status='ready',
                           approach_peak=peak, precursor=label)
                pool.append(ref)
                if gain >= 2.*self.forecast.dt-1.e-9:
                    break
            except ValueError as exc:
                item['rejected'] = str(exc)
            finally:
                item['wall_s'] = perf_counter()-begin
        best = min(pool, default=fallback, key=lambda r: (r['predicted']['confirm_s'],
                   r['predicted']['p95_m'], r['duration_s']))
        row['selected'] = best['selected']
        return best

    def terminal(self, label, prior):
        return self.brake_event(label, prior)

    def pace(self, refs):
        prior = super().pace(refs)
        refs['pace_before_c'] = prior
        return self.brake_event('pace_before_c', prior, refs['g2'])
