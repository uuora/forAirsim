"""Freeze G4 matched ablations, fail closed on changed inputs and verify each exported reference."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from run_g4_field_pilot import B_FOLDER, OBSERVATION, ROOT, SOURCES, load_model, preflight, provenance, read_json, write_json
from run_g4_refined import QUALITY, confirm_sources
from trajectory_research.g4_ablation import ARMS, AblationPlanning, DISTANCES, TAIL_CAPS
from trajectory_research.g4_attitude_plan import feasible
from trajectory_research.g4_field_guard import field_guard
from trajectory_research.g4_joint import EPS, from_plan
from trajectory_research.g4_locked import prefix_audit
from trajectory_research.refined_plan import refined_witness
from trajectory_research.time_sensitivity import export_clock

FILES = list(dict.fromkeys([*SOURCES, ROOT/'python/run_g4_field_pilot.py', Path(__file__).resolve(),
         ROOT/'python/trajectory_research/g4_ablation.py', ROOT/'python/trajectory_research/g4_locked.py']))
RULES = dict(arms=list(ARMS), quality=QUALITY, observation=OBSERVATION, jump_limit=EPS,
             caps=[list(pair) for pair in TAIL_CAPS],
             approach_m=list(DISTANCES), p95_target_pct=15., confirmed_target_pct=[3., 5.],
             comparisons=[['g2','ab'],['g2','abc'],['b','bc'],['ab','abc'],['jerk','a'],
                          ['smooth','a'],['cap','a'],['a','ab'],['curvature','b'],['random','b'],
                          ['b','ab'],['bc','abc'],['g0','g2'],['g0','abc']],
             time_gate='both confirmed, no reexit, both P95 <= .2 m, candidate P95 <= baseline x 1.05',
             statistics='pairs within route, then median over routes, include fallbacks, separate equal times')


def order(index):
    i = index % len(ARMS)
    names = ARMS[i:]+ARMS[:i]
    return list(names[::-1] if index % 2 else names)


def verify_route(row, parent, reserve):
    base = parent['base']
    path = decode_route(base)
    refs = row['references']
    if set(refs) != {*ARMS, 'seed'} or row['model'] != parent['dynamics_model']:
        raise ValueError('Incomplete ablation or changed model')
    if refs['g2']['plan'] != parent['references']['g2']['plan'] or refs['g0']['plan'] != base:
        raise ValueError('Comparator changed')
    budget = max(refs['g2']['duration_s'], parent['references']['minimum']['duration_s'])
    for arm, ref in refs.items():
        plan = ref['plan']
        curve = decode_route(plan)
        checks = reference_checks(curve)
        if (abs(curve.duration_s-ref['duration_s']) > 1e-7 or plan['route'] != base['route']
                or not checks['passed'] or ref['checks'] != checks):
            raise ValueError('Invalid export: '+arm)
        field = ref['field']
        if field != dict(field_guard(field['clearances_m'], reserve), clearances_m=field['clearances_m']):
            raise ValueError('Changed field clearance or threshold')
        status = ('field_rejected' if not field['accepted'] else
                  'ready' if feasible(ref['predicted']) else 'forecast_rejected')
        if status != ref['preflight_status']:
            raise ValueError('Incorrect preflight')
        back = ref['fallback']
        if back and (back not in ({'b'} if arm == 'bc' else {'ab'} if arm == 'abc' else {'seed'})
                     or plan != refs[back]['plan']):
            raise ValueError('Undeclared fallback')
        if arm in ('g0','g2') or plan == refs['g2']['plan']:
            continue
        if arm in ('bc','abc'):
            before = refs[arm[:-1]]
            if ref['duration_s'] > before['duration_s']+1e-7:
                raise ValueError('Increased terminal budget')
            if not back:
                measured = prefix_audit(path, before['plan'], plan, ref['prefix']['requested_m'])
                if measured != ref['prefix'] or measured['requested_m'] not in DISTANCES:
                    raise ValueError('Changed prefix')
        elif abs(ref['duration_s']-budget)>1e-7:
            raise ValueError('Incorrect matched reference duration')
        clock = from_plan(plan)
        regenerated = export_clock(base, path, clock, 'verify')
        if any(regenerated[k] != plan[k] for k in ('timed_segments', 'waypoint_times')):
            raise ValueError('Different path or clock')
        witness = refined_witness(path, clock, row['model'], curve)
        if any(plan['g4_joint'][k] != value for k, value in witness.items()):
            raise ValueError('Dynamic witness mismatch')


def freeze(folder, parent, reserve, seed):
    prior = preflight(parent)
    field_guard([0.]*6, reserve)
    response = load_model(B_FOLDER)
    study = dict(rules=RULES, seed=seed, reserve_m=reserve, routes={},
                 sources=[provenance(f) for f in FILES],
                 inputs=[provenance(parent/'design.json'), provenance(B_FOLDER/'response.json')])
    frozen = folder/'frozen.json'
    if frozen.exists():
        if read_json(frozen) != study or (folder/'design.json').exists():
            raise ValueError('Existing design or incompatible resume')
    else:
        folder.mkdir(parents=True, exist_ok=False)
        for f in FILES:
            dest = folder/'source'/f.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(f.read_bytes())
        write_json(frozen, study)
    study['inputs'].append(provenance(frozen))
    for idx, (name, parent_row) in enumerate(prior['routes'].items()):
        task_file = folder/(name+'.json')
        if task_file.exists():
            row = read_json(task_file)
            if row['status']=='ready':
                verify_route(row, parent_row, reserve)
        else:
            row = dict(status='parent_rejected', order=order(idx), error=parent_row.get('error'),
                       parent_wall_s=parent_row['planning_wall_s'])
            if parent_row['status']=='ready':
                start = perf_counter()
                planner = AblationPlanning(parent_row, response, reserve)
                refs = planner.plan(seed+idx)
                row.update(status='ready', references=refs, model=planner.model, search=planner.log,
                           wall=planner.wall, planning_wall_s=perf_counter()-start)
                check = perf_counter()
                verify_route(row, parent_row, reserve)
                row['verification_wall_s'] = perf_counter()-check
            temporary = task_file.with_suffix('.tmp')
            write_json(temporary, row)
            temporary.replace(task_file)
        study['routes'][name] = row
        print(name, row['status'], round(row.get('planning_wall_s', 0), 1), flush=True)
    confirm_sources(study)
    write_json(folder/'design.json', study)
    (folder/'design.sha256').write_text(provenance(folder/'design.json')['sha256'], encoding='ascii')


def check(folder, full=True):
    digest = provenance(folder/'design.json')['sha256']
    study = read_json(folder/'design.json')
    if (digest != (folder/'design.sha256').read_text('ascii') or study['rules'] != RULES or
            study['sources'] != [provenance(f) for f in FILES]):
        raise ValueError('Unrecognized ablation design')
    confirm_sources(study)
    for src in study['sources']:
        if provenance(folder/'source'/src['path'])['sha256'] != src['sha256']:
            raise ValueError('Changed source snapshot')
    prior = read_json(ROOT/study['inputs'][0]['path'])
    if list(prior['routes']) != list(study['routes']):
        raise ValueError('Route list mismatch')
    for i, (name, row) in enumerate(study['routes'].items()):
        before = prior['routes'][name]
        if (row['order'] != order(i) or row['status'] != ('ready' if before['status']=='ready' else 'parent_rejected')
                or read_json(folder/(name+'.json')) != row):
            raise ValueError('Changed task')
        if full and row['status']=='ready':
            verify_route(row, before, study['reserve_m'])
    return study, digest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--reserve-m', type=float, default=0.)
    parser.add_argument('--seed', type=int, default=2026122302)
    args = parser.parse_args()
    if args.parent:
        freeze(args.folder.resolve(), args.parent.resolve(), args.reserve_m, args.seed)
    else:
        check(args.folder.resolve())
        print('Verified')
