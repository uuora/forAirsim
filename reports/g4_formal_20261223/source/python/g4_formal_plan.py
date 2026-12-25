"""Freeze the 30-route G4 study with the accepted terminal solver."""
from pathlib import Path
import json
from time import perf_counter

from accept_g4_delta import require
from check_g4_primary import SCRIPTS, dispatch
from plan_g4_braking import G4Planning, verify
from run_g4_final import (BATCH, B_FOLDER, FINAL_RULES, NODE_COUNT, PILOT, PILOT_METHOD,
                          ROOT, UPSTREAM, author_solver, catalog, confirm_sources, load_model,
                          parent_from_ph, provenance, read_json, schedule, store, verify_task)
from trajectory_research.g4_ablation import safe
from trajectory_research.g4_braking import APPROACH_M, RESERVE_S, TRUST


SEED = 2026122311
FOLDER = ROOT/'reports/g4_formal_20261223'
ARMS = FINAL_RULES['arms']
SOURCES = list(dict.fromkeys([*SCRIPTS, Path(__file__).resolve(), ROOT/'python/run_g4_formal.py',
                             ROOT/'python/verify_g4_formal.py', ROOT/'python/verify_g4_braking.py']))


def registration():
    routes = catalog(SEED)
    require(len(routes)==30 and len(set(ARMS))==len(ARMS)==12, 'Unexpected G4 population')
    _, upstream, adapted = author_solver()
    rules = dict(FINAL_RULES, terminal=dict(approach_m=APPROACH_M, reserve_s=list(RESERVE_S),
                 trust=TRUST, equal_ab=True, time_cap='g2', selection='G4Planning.brake_event'),
                 reuse='First scheduled occurrence of identical trajectory within each route. Include failures.')
    # Fixed speed caps describe the superseded C proposal, not this study.
    rules.pop('caps', None)
    spec = dict(seed=SEED, catalog=routes, rules=rules, requested=360,
                g2=dict(upstream=UPSTREAM, nodes=NODE_COUNT, source=upstream, solver=adapted, step_limit=None),
                schedule={key:schedule(i) for i,key in enumerate(routes)},
                sources=[provenance(f) for f in SOURCES],
                inputs=[provenance(f) for f in (B_FOLDER/'response.json', BATCH/PILOT[0]/'plans.json')])
    path = FOLDER/'preregistered.json'
    if not path.exists():
        require(not (FOLDER/'design.json').exists() and not (FOLDER/'campaign.json').exists(),
                'Missing prior registration')
        for f in SOURCES:
            dest = FOLDER/'source'/f.relative_to(ROOT)
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(f.read_bytes())
        store(path, spec)
        (FOLDER/'preregistered.sha256').write_text(provenance(path)['sha256'], encoding='ascii')
    require(read_json(path)==spec and (FOLDER/'preregistered.sha256').read_text('ascii')==
            provenance(path)['sha256'], 'Changed sources, inputs or registration')
    for mark in spec['sources']:
        require(provenance(FOLDER/'source'/mark['path'])['sha256']==mark['sha256'], 'Changed snapshot')
    return dict(spec, registration=provenance(path))


def validate_row(row, parent, spec, sequence, response):
    if parent['status']!='ready':
        require(row['status']=='parent_rejected' and row['order']==sequence and not row['reuse']
                and row['error']==parent['error'], 'Altered preflight rejection')
        return
    refs = row['references']
    require(dispatch(refs, sequence)==(row['order'],row['reuse']), 'Invalid duplicate mapping')
    field = parent['base']['route']['small_field']
    require(field['waypoints']==spec['waypoints'] and field['start']==spec['start'], 'Different PH route')
    # Validate all ordinary controls and the exact clock entering terminal optimization.
    before = refs['pace_before_c']
    original = {a:r for a,r in refs.items() if a not in ('pace','pace_before_c')}
    verify_task(dict(row,references=dict(original, pace=before)), parent)
    planner = G4Planning(parent,response,0.)
    final = refs['pace']
    if final['fallback']:
        require(final['fallback']=='pace_before_c' and final['plan']==before['plan'], 'Bad pace fallback')
    else:
        verify(parent,planner,refs['g2'],before,'pace',final)
    for key,ref in refs.items():
        copy = planner.reforecast(ref)
        state = 'field_rejected' if not copy['field']['accepted'] else (
                'ready' if safe(copy) else 'forecast_rejected')
        require(ref['preflight_status']==state and copy['predicted']==ref['predicted'] and
                json.dumps(copy['field'],sort_keys=True)==json.dumps(ref['field'],sort_keys=True),
                'Different final forecast '+key)


def make_row(parent, sequence, response, n):
    if parent['status']!='ready':
        return dict(status='parent_rejected', order=sequence, reuse={}, error=parent['error'])
    start = perf_counter()
    planner = G4Planning(parent, response, 0.)
    refs = planner.plan(SEED+n)
    before = refs['pace_before_c']
    before['preflight_status'] = 'field_rejected' if not before['field']['accepted'] else (
                                 'ready' if safe(before) else 'forecast_rejected')
    order, reuse = dispatch(refs, sequence)
    return dict(status='ready', order=order, reuse=reuse, references=refs, model=parent['dynamics_model'],
                planning_wall_s=perf_counter()-start, wall=planner.wall, search=planner.log)


def freeze(report):
    spec = registration()
    file = FOLDER/'design.json'
    stamp = FOLDER/'design.sha256'
    response = load_model(B_FOLDER)
    model = read_json(BATCH/PILOT[0]/'plans.json')[PILOT_METHOD]['toppquad']['plan']['toppquad']['dynamics_model']
    (FOLDER/'parent').mkdir(exist_ok=True)
    require(not (FOLDER/'campaign.json').exists() or (file.exists() and stamp.exists()),
            'Cannot regenerate an executed design')
    study = dict(spec, routes={})
    for i,(name,route) in enumerate(spec['catalog'].items()):
        sequence = spec['schedule'][name]
        path = FOLDER/'parent'/(name+'.json')
        dest = FOLDER/(name+'.json')
        require(not file.exists() or (path.exists() and dest.exists()), 'Missing route checkpoint')
        report('planning', route=name, routes_complete=i, step='PH and G2')
        if not path.exists():
            store(path,parent_from_ph(name, route, response, model, i))
        parent = read_json(path)
        if not dest.exists():
            report('planning', route=name, routes_complete=i, step='G4')
            data = make_row(parent, sequence, response, i)
            data.update(parent=provenance(path), parent_wall_s=parent['planning_wall_s'])
            store(dest,data)
        row = read_json(dest)
        require(row['parent']==provenance(path), 'Parent checkpoint changed')
        validate_row(row,parent,route,sequence,response)
        study['routes'][name] = row
        print(name,row['status'],len(row['reuse']),'reused',row.get('error',''),flush=True)
    confirm_sources(study)
    if file.exists():
        require(study==read_json(file),'Frozen design differs from checkpoints')
    else:
        store(file,study)
    digest = provenance(file)['sha256']
    if not stamp.exists():
        stamp.write_text(digest, encoding='ascii')
    require(stamp.read_text('ascii')==digest,'Frozen design digest changed')
    return study,digest
