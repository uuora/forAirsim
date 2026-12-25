"""Prospective G4 primary comparisons, one new PH route per waypoint count."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from accept_g4_delta import BASE, require, verify_reference
from plan_g4_braking import G4Planning, verify
from run_g4_final import (BATCH, B_FOLDER, FINAL_RULES, NODE_COUNT, PILOT, PILOT_METHOD, ROOT,
                          SOURCES, UPSTREAM, author_solver, execute, fresh_catalog, load_model,
                          parent_from_ph, provenance, read_json, store, trajectory_id, write_json)
from trajectory_research.g4_ablation import safe
from trajectory_research.g4_joint import from_plan, stretch


FOLDER = BASE/'primary'
SEED = 2026122302
ARMS = ('g2', 'ab', 'abc', 'pace')
SCRIPTS = list(dict.fromkeys([*SOURCES, Path(__file__).resolve(), ROOT/'python/accept_g4_delta.py',
    ROOT/'python/plan_g4_braking.py', ROOT/'python/trajectory_research/g4_braking.py',
    ROOT/'python/trajectory_research/g4_terminal_gradient.py',
    ROOT/'python/dual_target_control/g4_sample_timing.py']))


def protocol():
    routes = {k.replace('fresh-', 'primary-'):dict(v, source_key=k, source_seed=SEED)
              for k,v in fresh_catalog(SEED).items() if k.endswith('-01')}
    require(len(routes) == 3, 'Wrong number of routes')
    _, upstream, adapted = author_solver()
    return dict(seed=SEED, catalog=routes, rules=dict(FINAL_RULES, arms=list(ARMS),
                comparisons=[['g2','ab'], ['g2','abc'], ['ab','abc'], ['g2','pace']]),
                scope='Three prospective routes. No redraw or repeat. No pooling with development.',
                g2=dict(upstream=UPSTREAM, nodes=NODE_COUNT, source=upstream, solver=adapted, step_limit=None),
                inputs=[provenance(f) for f in (B_FOLDER/'response.json', BATCH/PILOT[0]/'plans.json')],
                sources=[provenance(f) for f in SCRIPTS],
                order=[['g2','ab','abc','pace'], ['ab','abc','pace','g2'], ['pace','g2','ab','abc']])


def dispatch(refs, sequence):
    seen, reuse, order = {}, {}, []
    for label in sequence:
        ref = refs[label]
        key = trajectory_id(ref)
        if key in seen:
            source = seen[key]
            require(ref['preflight_status'] == refs[source]['preflight_status'], 'Conflicting preflight')
            reuse[label] = source
        else:
            order.append(label)
            seen[key] = label
    return order, reuse


def primary(parent, response):
    planner = G4Planning(parent, response, 0.)
    g2 = planner.reforecast(parent['references']['g2'])
    minimum = parent['references']['minimum']
    initial = from_plan(minimum['plan'])
    budget = max(g2['duration_s'], minimum['duration_s'])
    planner.log.append(dict(label='seed'))
    try:
        seed = planner.reference('seed', stretch(initial, budget))
    except ValueError as exc:
        planner.log[-1]['rejected'] = str(exc)
        seed = planner.reforecast(minimum) if minimum['duration_s'] == budget else g2
    refs = dict(g2=g2, ab=planner.precision_arm('ab', initial, budget, 0, seed))
    refs['abc'] = planner.terminal('ab', refs['ab'])
    refs['pace'] = planner.pace(refs)
    for ref in refs.values():
        ref['preflight_status'] = ('field_rejected' if not ref['field']['accepted'] else
                                   'ready' if safe(ref) else 'forecast_rejected')
    return refs, planner.log


def validate_route(row, parent, spec, order, response):
    if parent['status'] != 'ready':
        require(row['status']=='parent_rejected' and row['order']==[] and row['error']==parent['error'],
                'Unrecorded rejection')
        return
    field = parent['base']['route']['small_field']
    require(field['waypoints']==spec['waypoints'] and field['start']==spec['start'] and
            parent['dynamics_model']==row['model'], 'Geometry or dynamics mismatch')
    refs = row['references']
    require(dispatch(refs, order) == (row['order'], row['reuse']), 'Schedule mismatch')
    planner = G4Planning(parent, response, 0.)
    g2 = refs['g2']
    require(g2['plan']==parent['references']['g2']['plan'], 'Changed G2')
    for arm, ref in refs.items():
        repeated = planner.reforecast(ref)
        require(repeated['predicted']==ref['predicted'] and
                json.dumps(repeated['field'], sort_keys=True)==json.dumps(ref['field'], sort_keys=True),
                'Forecast mismatch')
        state = ('field_rejected' if not ref['field']['accepted'] else
                 'ready' if safe(ref) else 'forecast_rejected')
        require(state==ref['preflight_status'], 'Invalid preflight')
        if state!='ready' or arm=='g2' or trajectory_id(ref)==trajectory_id(g2):
            continue
        if arm=='abc' or arm=='pace':
            prior = refs['ab' if arm=='abc' else 'pace_before_c']
            if ref['fallback']:
                require(ref['plan']==prior['plan'], 'Wrong C fallback')
            else:
                verify(parent, planner, g2, prior, 'ab' if arm=='abc' else 'pace', ref)
        elif arm=='ab':
            verify_reference(parent, ref, g2, 'ab')
        else:
            verify_reference(parent, ref, g2, 'pace')


def registration():
    path = FOLDER/'preregistered.json'
    spec = protocol()
    if not path.exists():
        FOLDER.mkdir(parents=True, exist_ok=False)
        (FOLDER/'parent').mkdir()
        for file in SCRIPTS:
            dest = FOLDER/'source'/file.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(file.read_bytes())
        write_json(path, spec)
        (FOLDER/'preregistered.sha256').write_text(provenance(path)['sha256'], encoding='ascii')
    require(spec==read_json(path) and provenance(path)['sha256']==(FOLDER/'preregistered.sha256').read_text('ascii'),
            'Prior registration changed')
    for item in spec['sources']:
        require(provenance(FOLDER/'source'/item['path'])['sha256']==item['sha256'], 'Changed frozen code')
    return dict(spec, registration=provenance(path))


def freeze():
    require(not (FOLDER/'design.json').exists(), 'Already frozen')
    study = registration()
    study['routes'] = {}
    response = load_model(B_FOLDER)
    model = read_json(BATCH/PILOT[0]/'plans.json')[PILOT_METHOD]['toppquad']['plan']['toppquad']['dynamics_model']
    for i, (key, spec) in enumerate(study['catalog'].items()):
        parent_path = FOLDER/'parent'/(key+'.json')
        file = FOLDER/(key+'.json')
        if not parent_path.exists():
            store(parent_path, parent_from_ph(key, spec, response, model, i))
        parent = read_json(parent_path)
        if not file.exists():
            row = dict(parent=provenance(parent_path), status='parent_rejected', order=[], reuse={},
                       parent_wall_s=parent['planning_wall_s'], error=parent.get('error'))
            if parent['status']=='ready':
                begin = perf_counter()
                refs, search = primary(parent, response)
                order, reuse = dispatch(refs, study['order'][i])
                row.update(status='ready', order=order, reuse=reuse, references=refs, search=search,
                           model=model, planning_wall_s=perf_counter()-begin)
            store(file, row)
        study['routes'][key] = row = read_json(file)
        require(row['parent']==provenance(parent_path), 'Changed parent')
        validate_route(row, parent, spec, study['order'][i], response)
        print(key, row['status'], row.get('error') or row['order'], row['reuse'], flush=True)
    store(FOLDER/'design.json', study)
    (FOLDER/'design.sha256').write_text(provenance(FOLDER/'design.json')['sha256'], encoding='ascii')


def checked():
    path = FOLDER/'design.json'
    digest = provenance(path)['sha256']
    require(digest==(FOLDER/'design.sha256').read_text('ascii'), 'Changed design')
    study = read_json(path)
    require({k:v for k,v in study.items() if k!='routes'} == registration() and
            list(study['routes'])==list(study['catalog']), 'Different protocol')
    response = load_model(B_FOLDER)
    for i,(name,row) in enumerate(study['routes'].items()):
        parent = FOLDER/'parent'/(name+'.json')
        require(row['parent']==provenance(parent) and row==read_json(FOLDER/(name+'.json')), 'Changed route')
        validate_route(row, read_json(parent), study['catalog'][name], study['order'][i], response)
    return study, digest


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze','check','fly'))
    parser.add_argument('--airsim', action='store_true')
    args = parser.parse_args()
    if (args.action=='fly') != args.airsim:
        parser.error('Only fly requires --airsim')
    if args.action=='freeze':
        freeze()
    else:
        study, digest = checked()
        if args.airsim:
            execute(FOLDER, study, digest)
        else:
            print('Checked', digest)
