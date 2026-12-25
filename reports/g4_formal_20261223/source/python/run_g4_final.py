"""G4 development replay and independent 30-route experiment, one pass per scheduled arm."""
import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from plan_g4_ablation import (B_FOLDER, FILES, ROOT, RULES, check, confirm_sources, load_model, preflight,
                             provenance, read_json, verify_route, write_json)
from run_g4_ablation import execute
from run_g4_refined import (BATCH, PILOT, PILOT_METHOD, RefinedPlanning, build_plans,
                            check_route, fresh_catalog, order_for, retime_plan)
from trajectory_research.g4_ablation import safe
from trajectory_research.g4_budget import BudgetPlanning, FRACTIONS, PACE_GATE, PENALTY, pace_ok
from trajectory_research.g4_joint import from_plan
from trajectory_research.refined_plan import refined_witness
from trajectory_research.time_sensitivity import export_clock
from trajectory_research.toppquad import NODE_COUNT, UPSTREAM, author_solver
from verify_g4_ablation import verify, export

SOURCES = list(dict.fromkeys([*FILES, Path(__file__).resolve(), ROOT/'python/trajectory_research/g4_budget.py',
             ROOT/'python/run_g4_ablation.py', ROOT/'python/verify_g4_ablation.py',
             ROOT/'python/verify_g4_c.py', ROOT/'python/audit_small_field.py']))
FINAL_RULES = deepcopy(RULES)
FINAL_RULES.update(arms=['pace' if k=='cap' else k for k in RULES['arms']],
                   comparisons=[x for x in RULES['comparisons'] if 'cap' not in x]+[['g2','pace'],['abc','pace']],
                   primary=[['g2','ab','equal'],['g2','pace','quality'],['ab','abc','all']],
                   pace_gate=PACE_GATE, fractions=list(FRACTIONS), projection_penalty=PENALTY,
                   field_reserve_m=0., repetitions=1, denominator='All requests, no redraws',
                   no_regression='candidate confirmed count >= G2 confirmed count',
                   alternative_controls='cap retained offline and in the preceding development series')


def schedule(index):
    # Williams design. Each complete block balances position and immediate predecessor.
    names = FINAL_RULES['arms']
    return [names[(k+index)%len(names)] for k in (0,1,-1,2,-2,3,-3,4,-4,5,-5,6)]


def catalog(seed):
    # Three full independent groups of nine, plus the first of each size from the fourth.
    routes = {}
    for group in range(4):
        for code, spec in fresh_catalog(seed+group).items():
            _, size, number = code.split('-')
            if group==3 and number!='01':
                continue
            key = f'final-{size}-{3*group+int(number):02}'
            routes[key] = dict(spec, source_seed=seed+group, source_key=code)
    if len(routes)!=30 or len({str(r['waypoints']) for r in routes.values()})!=30:
        raise ValueError('Expected 30 distinct routes')
    return routes


def parent_from_ph(name, spec, response, model, idx):
    from fast_panel import configuration
    start = perf_counter()
    result = dict(status='rejected', order=[], dynamics_model=model)
    try:
        field = configuration(spec['waypoints'],spec['start'])['small_field']
        base = build_plans(field,name,spec['source_seed'],require_feasible=False)[PILOT_METHOD]
        result['base'] = base
        if not base['baseline']['reference_checks']['passed']:
            raise ValueError('PH geometry rejected by SmallField')
        original = retime_plan(base,model)
        result.update(g2_wall_s=perf_counter()-start, original=original)
        planner = RefinedPlanning(base,original,response)
        result.update(references=planner.plan(),order=order_for(idx), stages=planner.wall,
                      search=planner.log, coarse=planner.old.log)
        check_route(result)
        result['status']='ready'
    except (ValueError,RuntimeError) as exc:
        result.update(order=[],error=str(exc))
    result['planning_wall_s']=perf_counter()-start
    return result


def confirm(study, folder):
    if (study['rules']!=FINAL_RULES or study['sources'] != [provenance(src) for src in SOURCES]
            or study['registration'] != provenance(folder/'preregistered.json')):
        raise ValueError('Changed registered design or code')
    start = read_json(folder/'preregistered.json')
    if start!={k:v for k,v in study.items() if k not in ('routes','registration')}:
        raise ValueError('Registration mismatch')
    confirm_sources(study)
    for item in study['sources']:
        if provenance(folder/'source'/item['path'])['sha256']!=item['sha256']:
            raise ValueError('Changed source copy')


def verify_task(row, parent):
    if row['status']!='ready':
        if parent['status']!='rejected' or row['status']!='parent_rejected' or not row.get('error'):
            raise ValueError('Unexplained route rejection')
        return
    if parent['status']!='ready':
        raise ValueError('Reused unavailable reference')
    check_route(parent)
    refs = row['references']
    verify_route(dict(row,references={k:v for k,v in refs.items() if k!='pace'}),parent,0.)
    pace = refs['pace']
    base = refs['g2']
    curve = decode_route(pace['plan'])
    if (reference_checks(curve)!=pace['checks'] or not pace['checks']['passed'] or
            abs(curve.duration_s-pace['duration_s'])>1e-7 or pace['plan']['route']!=base['plan']['route']):
        raise ValueError('Invalid time comparison')
    back = pace['fallback']
    if back:
        source = parent['references']['minimum'] if back=='minimum' else refs[back]
        if back not in ('g2','ab','abc','minimum') or pace['plan']!=source['plan']:
            raise ValueError('Pace fallback identity mismatch')
    else:
        path = decode_route(parent['base'])
        clock = from_plan(pace['plan'])
        regenerated = export_clock(parent['base'],path,clock,'recheck')
        if any(regenerated[k]!=pace['plan'][k] for k in ('timed_segments','waypoint_times')):
            raise ValueError('Pace geometry mismatch')
        witness = refined_witness(path,clock,row['model'],curve)
        if any(v!=pace['plan']['g4_joint'][k] for k,v in witness.items()):
            raise ValueError('Pace dynamic witness differs')
    if back!='g2' and (not pace_ok(pace,base) or pace['preflight_status']!='ready'):
        raise ValueError('Unqualified pace selection')
    if back=='g2' and pace['preflight_status']!=base['preflight_status']:
        raise ValueError('Rejected fallback incorrectly scheduled')


def register(folder, dev, seed):
    dev_mode = dev is not None
    inputs = [B_FOLDER/'response.json', BATCH/PILOT[0]/'plans.json']
    if dev_mode:
        prior = preflight(dev)
        routes = prior['catalog']
        inputs.append(dev/'design.json')
    else:
        routes = catalog(seed)
    _, upstream, adapted = author_solver()
    config = dict(stage='development' if dev_mode else 'independent',seed=seed,catalog=routes,
                  g2=dict(upstream=UPSTREAM,nodes=NODE_COUNT,source=upstream,solver=adapted,step_limit=None),
                  rules=FINAL_RULES,sources=[provenance(f) for f in SOURCES],inputs=[provenance(f) for f in inputs],
                  schedule={name:schedule(i) for i,name in enumerate(routes)})
    file = folder/'preregistered.json'
    if file.exists():
        if read_json(file)!=config or (folder/'design.json').exists():
            raise ValueError('Changed or already completed design')
    else:
        folder.mkdir(parents=True,exist_ok=False)
        (folder/'parent').mkdir()
        for f in SOURCES:
            copy=folder/'source'/f.relative_to(ROOT)
            copy.parent.mkdir(parents=True,exist_ok=True)
            copy.write_bytes(f.read_bytes())
        write_json(file,config)
        (folder/'preregistered.sha256').write_text(provenance(file)['sha256'],encoding='ascii')
    return dict(config, registration=provenance(file), routes={})


def store(path, row):
    temp = path.with_suffix('.tmp')
    write_json(temp,row)
    temp.replace(path)


def freeze(folder,dev,seed):
    study = register(folder,dev,seed)
    confirm(study,folder)
    response = load_model(B_FOLDER)
    model = read_json(BATCH/PILOT[0]/'plans.json')[PILOT_METHOD]['toppquad']['plan']['toppquad']['dynamics_model']
    for i,(name,spec) in enumerate(study['catalog'].items()):
        parent_path = folder/'parent'/(name+'.json')
        dest = folder/(name+'.json')
        if not parent_path.exists():
            parent = (read_json(dev/(name+'.json')) if dev else parent_from_ph(name,spec,response,model,i))
            if dev and parent!=read_json(dev/'design.json')['routes'][name]:
                raise ValueError('Different development input')
            store(parent_path,parent)
        else:
            parent=read_json(parent_path)
        if dest.exists():
            row=read_json(dest)
        else:
            row=dict(parent=provenance(parent_path),order=study['schedule'][name],status='parent_rejected',
                     parent_wall_s=parent['planning_wall_s'],error=parent.get('error'))
            if parent['status']=='ready':
                begin=perf_counter()
                planner=BudgetPlanning(parent,response,0.)
                refs=planner.plan(seed+i)
                row.update(status='ready',references=refs,model=model,wall=planner.wall,search=planner.log,
                           planning_wall_s=perf_counter()-begin)
            store(dest,row)
        if row['parent']!=provenance(parent_path):
            raise ValueError('Changed checkpoint parent')
        verify_task(row,parent)
        study['routes'][name]=row
        print(name,row['status'],row.get('error') or round(row['planning_wall_s'],1),flush=True)
    confirm(study,folder)
    store(folder/'design.json',study)
    (folder/'design.sha256').write_text(provenance(folder/'design.json')['sha256'],encoding='ascii')


def validate(folder,full=True):
    file = folder/'design.json'
    study=read_json(file)
    digest=provenance(file)['sha256']
    if (digest!=(folder/'design.sha256').read_text('ascii') or
            study['registration']['sha256']!=(folder/'preregistered.sha256').read_text('ascii') or
            list(study['routes'])!=list(study['catalog'])):
        raise ValueError('Changed design, registration or route set')
    confirm(study,folder)
    response=load_model(B_FOLDER)
    for i,(name,row) in enumerate(study['routes'].items()):
        parent_file = folder/'parent'/(name+'.json')
        if (row['order']!=schedule(i) or provenance(parent_file)!=row['parent']
                or row!=read_json(folder/(name+'.json'))):
            raise ValueError('Changed task '+name)
        if not full:
            continue
        parent=read_json(parent_file)
        verify_task(row,parent)
        if row['status']=='ready':
            spec=study['catalog'][name]
            field=parent['base']['route']['small_field']
            if field['start']!=spec['start'] or field['waypoints']!=spec['waypoints']:
                raise ValueError('Route identity mismatch')
            planner=BudgetPlanning(parent,response,0.)
            for k,ref in row['references'].items():
                recomputed=planner.reforecast(ref)
                if ref['field']!=recomputed['field'] or ref['predicted']!=recomputed['predicted']:
                    raise ValueError('Forecast mismatch: '+name+'/'+k)
    return study,digest


def trajectory_id(ref):
    plan=ref['plan']
    payload={k:plan[k] for k in ('route','timed_segments','waypoint_times')}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()


def delta(folder, previous):
    old, digest=check(previous,full=False)
    parent=read_json(ROOT/old['inputs'][0]['path'])
    inputs=dict(design=digest, sources=[provenance(f) for f in SOURCES], rules=FINAL_RULES,
                scope='offline only', updated=['ab','abc','pace'])
    manifest=folder/'inputs.json'
    if manifest.exists():
        if read_json(manifest)!=inputs:
            raise ValueError('Different input or code. Keep this result and use a separate destination.')
    else:
        folder.mkdir(parents=True)
        write_json(manifest,inputs)
    response=load_model(B_FOLDER)
    table=[]
    for name, prior in old['routes'].items():
        if prior['status']!='ready':
            table.append(dict(route=name,arm=None,status='parent_rejected',reason=prior['error']))
            continue
        base=parent['routes'][name]
        path=folder/(name+'.json')
        if not path.exists():
            planner=BudgetPlanning(base,response,old['reserve_m'])
            start=perf_counter()
            refs=planner.changed_only(prior['references'])
            store(path,dict(references={k:refs[k] for k in inputs['updated']},search=planner.log,
                            planning_wall_s=perf_counter()-start))
        output=read_json(path)
        refs=dict(prior['references'],**output['references'])
        verify_task(dict(prior,references=refs),base)
        seen={trajectory_id(r):k for k,r in prior['references'].items()}
        baseline=refs['g2']
        for k in inputs['updated']:
            ref=refs[k]
            identity=trajectory_id(ref)
            x,y=ref['predicted'],baseline['predicted']
            row=dict(route=name,arm=k,status=ref['preflight_status'],prior_identical=seen.get(identity),
                     source=ref.get('selected'),fallback=ref.get('fallback'),trajectory_sha256=identity,
                     predicted_clearance_m=ref['field']['minimum_m'],predicted_p95_m=x['p95_m'],
                     predicted_confirm_s=x['confirm_s'],equal=abs(ref['duration_s']-baseline['duration_s'])<1.e-7,
                     predicted_quality=False)
            if safe(ref) and safe(baseline):
                row.update(predicted_quality=max(x['p95_m'],y['p95_m'])<=.2 and x['p95_m']<=1.05*y['p95_m'],
                           p95_gain_pct=100*(1.-x['p95_m']/y['p95_m']),
                           time_gain_pct=100*(1.-x['confirm_s']/y['confirm_s']))
            table.append(row)
            seen.setdefault(identity,k)
    export(folder/'predictions.csv',table)
    print('Offline rows',len(table),'No simulator requested')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--action',choices=['delta','freeze','check','fly','audit'],default='delta')
    p.add_argument('--previous',type=Path,default=ROOT/'reports/g4_completion_20261223/dev_v2')
    p.add_argument('--dev-parent',type=Path)
    p.add_argument('--seed',type=int,default=2026122311)
    p.add_argument('--airsim',action='store_true')
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    dest=args.folder.resolve()
    if args.action=='delta':
        if args.airsim:
            p.error('Incremental checks are offline')
        delta(dest,args.previous.resolve())
    elif args.action=='freeze':
        freeze(dest,args.dev_parent.resolve() if args.dev_parent else None,args.seed)
    elif args.action=='audit':
        verify(dest,validate)
    elif args.action=='fly':
        if not args.airsim:
            p.error('Choose --airsim explicitly')
        study,digest=validate(dest,full=True)
        execute(dest,study,digest,args.limit)
    else:
        validate(dest)
        print('Verified registered sources, exported curves and forecasts')
