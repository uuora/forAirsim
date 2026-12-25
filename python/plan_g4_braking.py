"""Incremental G4-C development checks against frozen AB and pace. Offline only."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from accept_g4_delta import BASE, ROOT, verify_reference
from analyze_g4_segments import (DELTA, export, inputs, provenance, read_json, require,
                                 trajectory_id, write_json)
from plan_g4_ablation import B_FOLDER, load_model
from trajectory_research.g4_braking import APPROACH_M, G4Planning, reject_reason
from trajectory_research.g4_locked import prefix_audit
from trajectory_research.g4_joint import from_plan


DEST = BASE/'braking'
FILES = [Path(__file__).resolve(), ROOT/'python/trajectory_research/g4_braking.py',
         ROOT/'python/trajectory_research/g4_terminal_gradient.py', B_FOLDER/'response.json']
ARMS = {'abc':'ab', 'pace_c':'pace'}


def verify(parent, planner, g2, prior, label, ref):
    cap = None if label == 'ab' else g2
    require(trajectory_id(ref) != trajectory_id(prior) and ref['fallback'] is None, 'Duplicate C')
    require(not reject_reason(prior, ref, cap), 'Invalid C selection')
    verify_reference(parent, ref, g2, label)
    require(ref['prefix'] == prefix_audit(planner.path, prior['plan'], ref['plan'], APPROACH_M),
            'Unverified pre-braking prefix')
    require(len(from_plan(ref['plan']).phase) == 133, 'Clock grid changed')
    copy = planner.reforecast(ref)
    field = dict(copy['field'], clearances_m=list(copy['field']['clearances_m']))
    stored = dict(ref['field'], clearances_m=list(ref['field']['clearances_m']))
    require(copy['predicted'] == ref['predicted'] and field == stored,
            'Cannot reproduce final forecast')


def process(name, parent, g2, refs, response, mark):
    before = perf_counter()
    planner = G4Planning(parent, response, 0.)
    result = dict(mark=mark, route=name, rows=[], references={}, search=planner.log)
    for ref in (g2, refs['ab'], refs['pace']):
        require(planner.reforecast(ref)['predicted'] == ref['predicted'], 'Frozen forecast mismatch')
    for arm, label in ARMS.items():
        prior = refs[label]
        start = perf_counter()
        selected = planner.brake_event(label, prior, g2 if label == 'pace' else None)
        elapsed = perf_counter()-start
        entry = planner.log[-1]
        changed = selected['fallback'] is None
        if changed:
            verify(parent, planner, g2, prior, label, selected)
            result['references'][arm] = selected
        else:
            require(selected['fallback'] == label and selected['plan'] == prior['plan'], 'Invalid fallback')
        gain = 1000.*(prior['predicted']['confirm_s']-selected['predicted']['confirm_s'])
        row = dict(route=name, arm=arm, precursor=label, changed=changed, selected=selected['selected'],
                   candidate_count=len(entry['candidates']), active=entry.get('active'),
                   gain_ms=round(gain, 6), reference_change_ms=1000.*(selected['duration_s']-prior['duration_s']),
                   predicted_p95_m=selected['predicted']['p95_m'], prior_p95_m=prior['predicted']['p95_m'],
                   confirm_s=selected['predicted']['confirm_s'], planning_s=elapsed,
                   forecast_vs_g2_pct=100.*(1.-selected['predicted']['confirm_s']/g2['predicted']['confirm_s']),
                   trajectory_sha256=trajectory_id(selected), prior_sha256=trajectory_id(prior))
        if changed and entry['before_peak'] and selected['approach_peak']:
            row.update(before_peak_m=entry['before_peak']['remaining_m'],
                       after_peak_m=selected['approach_peak']['remaining_m'])
        result['rows'].append(row)
    result['total_with_audit_s'] = perf_counter()-before
    return result


def run(folder, route=None, audit=False):
    study, parent, old, src = inputs()
    require(route is None or route in study['routes'], 'Unknown development route')
    marks = [provenance(f) for f in FILES+[src[0], BASE/'dev_parent/design.json', BASE/'dev_v2/design.json']]
    folder.mkdir(parents=True, exist_ok=True)
    response = load_model(B_FOLDER)
    rows, previous, outputs = [], Counter(), []
    for name in study['routes']:
        if route and route != name:
            continue
        path = DELTA/(name+'.json')
        delta = read_json(path)
        previous.update(r['rejected'].split("'")[-2] for r in delta['search'] if r['label'].startswith('abc_'))
        base = parent['routes'][name]
        g2 = old['routes'][name]['references']['g2']
        refs = delta['references']
        cache = folder/path.name
        mark = [*marks, provenance(path)]
        if cache.exists():
            data = read_json(cache)
            original = folder/'planner_at_solve.py'
            if original.is_file() and data['mark'][0] != mark[0]:
                # Preserve the producer hash when applying the JSON tuple/list
                # audit fix to already frozen solves. Solver modules must match.
                mark[0] = dict(mark[0], sha256=provenance(original)['sha256'])
            require(data['mark'] == mark and data['route'] == name, 'Mismatched cached solve')
        else:
            require(not audit, 'Missing cached result')
            data = process(name, base, g2, refs, response, mark)
            write_json(cache, data)
        if audit:
            planner = G4Planning(base, response, 0.)
            for arm, ref in data['references'].items():
                verify(base, planner, g2, refs[ARMS[arm]], ARMS[arm], ref)
        outputs.append(provenance(cache))
        rows.extend(data['rows'])
        print(name, [(r['arm'], r['gain_ms'], r['active']) for r in data['rows']],
              [c.get('rejected', 'OK')[:54] for log in data['search'] for c in log['candidates']], flush=True)
    if route:
        return
    summary = dict(scope='Offline G4-C, seed 2026122301, no flight', rejected=study['rejected'],
                   matched_routes=len(study['routes']), prior_solver_outcomes=dict(previous), outputs=outputs,
                   changed={k:sum(r['changed'] for r in rows if r['arm']==k) for k in ARMS})
    if audit:
        require(summary == read_json(folder/'summary.json'), 'Different results on audit')
    else:
        export(folder/'predictions.csv', rows)
        write_json(folder/'summary.json', summary)
    print(summary['changed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--route')
    parser.add_argument('--folder', type=Path, default=DEST)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    run(args.folder.resolve(), args.route, args.audit)
