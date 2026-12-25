"""Two operating points of G4. Keep the matched terminal experiment separate from the time objective."""
from time import perf_counter

import numpy as np

from .g4_ablation import AblationPlanning, safe
from .g4_attitude_plan import STEPS
from .g4_joint import from_plan
from .refined_adjoint import time_prices

FRACTIONS = (.045, .095, .17, .28, .44, .68)
PENALTY = .0003
PACE_GATE = dict(absolute_m=.196, ratio=1.025, minimum_gain_s=.02)


def pace_ok(ref, base):
    if ref is None or not safe(ref):
        return False
    x, y = ref['predicted'], base['predicted']
    return (y['confirm_s'] is not None and ref['duration_s'] <= base['duration_s']+1.e-7
            and x['p95_m'] <= min(PACE_GATE['absolute_m'], y['p95_m']*PACE_GATE['ratio'])
            and x['confirm_s'] <= y['confirm_s']-PACE_GATE['minimum_gain_s']+1.e-9)


def select_pace(base, options):
    eligible = [(key, item) for key, item in options if pace_ok(item, base)]
    if not eligible:
        return dict(base, fallback='g2', selected='g2')
    key, ref = min(eligible, key=lambda kv: (kv[1]['predicted']['confirm_s'],
                                             kv[1]['predicted']['p95_m'],kv[1]['duration_s']))
    return dict(ref, selected=key, fallback=key if key in ('ab','abc','minimum') else None)


class BudgetPlanning(AblationPlanning):
    def attempt(self, name, solver, clock, **kw):
        if name.startswith('ab_'):
            kw['angular'] = PENALTY
        return super().attempt(name, solver, clock, **kw)

    def pace(self, refs):
        base = refs['g2']
        minimum = self.reforecast(self.parent['references']['minimum'])
        options = [('minimum',minimum),('ab',refs['ab']),('abc',refs['abc'])]
        cap = base['duration_s']
        slack = cap-minimum['duration_s']
        start = from_plan(minimum['plan'])
        for j, fraction in enumerate(FRACTIONS):
            target = minimum['duration_s']+fraction*slack
            name = f'pace_{j+1}'
            if target*.99985 < start.intervals.sum():
                self.log.append(dict(label=name,rejected='No verified time for this budget'))
                continue
            try:
                width, trust, exposure, tail = STEPS[j]
                g = self.forecast.gradient(self.path,start,tail_width=tail)
                weights = time_prices(start,g,width)
            except ValueError as exc:
                self.log.append(dict(label=name,rejected=str(exc)))
                continue
            item = self.attempt(name,self.solver,start,target=target,weights=weights,angular=PENALTY,
                                trust=trust*.35,exposure=np.full_like(weights,exposure*.12))
            options.append((name,item))
            if item is not None:
                start = from_plan(item['plan'])
                if not pace_ok(item,base):
                    self.log[-1]['rejected'] = 'Quality, time or field cutoff'
        return select_pace(base,options)

    def plan(self,seed):
        refs = super().plan(seed)
        begin = perf_counter()
        ref = self.pace(refs)
        self.wall['pace'] = perf_counter()-begin
        ref['preflight_status'] = ('field_rejected' if not ref['field']['accepted'] else
                                   'ready' if safe(ref) else 'forecast_rejected')
        refs['pace'] = ref
        return refs

    def changed_only(self, old):
        """Use the original comparators verbatim. No new flight or baseline solve."""
        refs = dict(old)
        seed = self.parent['references']['minimum']
        budget = max(seed['duration_s'], refs['g2']['duration_s'])
        refs['ab'] = self.precision_arm('ab', from_plan(seed['plan']), budget, 0, refs['seed'])
        if refs['ab']['plan']['timed_segments'] != old['ab']['plan']['timed_segments']:
            refs['abc'] = self.terminal('ab',refs['ab'])
        refs['pace'] = self.pace(refs)
        for key in ('ab','abc','pace'):
            ref = refs[key]
            refs[key] = dict(ref,preflight_status='field_rejected' if not ref['field']['accepted'] else
                             'ready' if safe(ref) else 'forecast_rejected')
        return refs
