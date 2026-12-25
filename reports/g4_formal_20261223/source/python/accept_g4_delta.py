"""Accept only the changed references from the December 23 G4 development set."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys

from audit_small_field import audit_trial
from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from plan_g4_ablation import ROOT, check, from_plan, provenance, read_json, refined_witness, write_json
from run_g4_final import FINAL_RULES, trajectory_id
from run_g4_refined import completed_trial
from trajectory_research.g4_budget import pace_ok
from trajectory_research.time_sensitivity import export_clock
from verify_g4_ablation import export, paired, stats
from verify_g4_c import measure

BASE = ROOT/'reports/g4_completion_20261223'
PRIOR = BASE/'dev_v2'
DELTA = BASE/'delta'
OUT = BASE/'acceptance_v1'
ACTIVE = ROOT/'python/run_g4_ablation.py'
FROZEN = PRIOR/'runner/python/run_g4_ablation.py'
CODE = Path(__file__).resolve()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def artifact(study, path):
    study['artifacts'].append(provenance(path))


def baseline_run(name, ledger, ref):
    slot = ledger['results'][name+'/g2']
    row = slot['attempts'][-1]
    require(slot['status']==row['status']=='passed', 'Missing accepted G2')
    completed_trial(row)
    run = Path(row['run'])
    require(audit_trial(run)==row['audit'] and not row['remaining_owned'] and row['port_free_after'],
            'Unverified G2 control or cleanup')
    measured = measure(run,ref,row)
    manifest = read_json(run/'live_manifest.json')
    for path,digest in manifest['source_sha256'].items():
        file = Path(path)
        require(provenance(FROZEN if file==ACTIVE else file)['sha256']==digest,
                'Unavailable execution source '+path)
    require(measured['confirm_s'] is not None and measured['reexit'] is False and
            measured['max_gap_s']<=.100000001,'Invalid G2 timing or hold')
    return run,measured


def verify_reference(parent, ref, baseline, which):
    plan = ref['plan']
    curve = decode_route(plan)
    checks = reference_checks(curve)
    require(checks==ref['checks'] and checks['passed'] and plan['route']==parent['base']['route']
            and abs(curve.duration_s-ref['duration_s'])<1.e-7 and ref['preflight_status']=='ready'
            and ref['field']['accepted'] and ref['field']['minimum_m']>=0., 'Ineligible export')
    if which=='ab':
        require(abs(ref['duration_s']-baseline['duration_s'])<1.e-7,'Not equal time')
    else:
        require(pace_ok(ref,baseline),'Time candidate outside guard')
    path = decode_route(parent['base'])
    clock = from_plan(plan)
    reconstructed = export_clock(parent['base'],path,clock,'accept')
    require(all(plan[key]==reconstructed[key] for key in ('timed_segments','waypoint_times')),
            'Different PH path or time law')
    witness = refined_witness(path,clock,parent['dynamics_model'],curve)
    require(all(v==plan['g4_joint'][k] for k,v in witness.items()), 'Dynamics witness mismatch')


def freeze():
    prior,digest = check(PRIOR,full=False)
    ledger = read_json(PRIOR/'campaign.json')
    meta = read_json(DELTA/'inputs.json')
    require(meta['design']==ledger['design_sha256']==digest and meta['rules']==FINAL_RULES,
            'Unmatched frozen inputs')
    for mark in meta['sources']:
        require(provenance(ROOT/mark['path'])==mark,'Changed delta code: '+mark['path'])
    for mark in ledger['sources']:
        require(provenance(PRIOR/'runner'/mark['path'])['sha256']==mark['sha256'],
                'Changed historical runtime')
        if ROOT/mark['path']!=ACTIVE:
            require(provenance(ROOT/mark['path'])==mark,'Changed supporting runtime')
    parent = read_json(ROOT/prior['inputs'][0]['path'])
    data = dict(rules=FINAL_RULES, scope='Matched development acceptance. One run per new trajectory.',
                artifacts=list(meta['sources']), routes={}, rejected={}, baseline={}, reuse={})
    for path in [ACTIVE,FROZEN,CODE,PRIOR/'design.json',PRIOR/'campaign.json',
                 DELTA/'inputs.json',DELTA/'predictions.csv',ROOT/prior['inputs'][0]['path']]:
        artifact(data,path)
    with (DELTA/'predictions.csv').open(encoding='utf-8-sig',newline='') as stream:
        ids={(r['route'],r['arm']):r['trajectory_sha256'] for r in csv.DictReader(stream) if r['arm']}
    for name,task in prior['routes'].items():
        if task['status']!='ready':
            data['rejected'][name]=task['error']
            continue
        g2=task['references']['g2']
        run,m=baseline_run(name,ledger,g2)
        for f in ('config.json','summary.json','states.csv','trace.json','live_manifest.json','cleanup.json',
                  'curve_initial_state.json','preparation.json'):
            artifact(data,run/f)
        data['baseline'][name]=dict(run=run.name,condition=m['condition'],id=trajectory_id(g2))
        path=DELTA/(name+'.json')
        artifact(data,path)
        delta=read_json(path)
        refs=delta['references']
        for key,r in refs.items():
            require(trajectory_id(r)==ids[name,key],'Changed trajectory identity')
        require(refs['abc']['plan']==refs['ab']['plan'] and refs['abc']['fallback']=='ab',
                'ABC is no longer a copy of AB')
        data['reuse'][name]={'abc':'ab'}
        seen={trajectory_id(r) for r in task['references'].values()}
        new={}
        require(task['model']==parent['routes'][name]['dynamics_model'],'Changed physical model')
        for arm in ('ab','pace'):
            ref=refs[arm]
            key=trajectory_id(ref)
            if arm=='pace' and key==trajectory_id(g2):
                require(ref['fallback']=='g2' and ref['plan']==g2['plan'],'Undeclared G2 replay')
                data['reuse'][name][arm]='g2'
                continue
            require(key not in seen,'Duplicate trajectory in new flights')
            if ref['fallback']=='minimum':
                require(ref['plan']==parent['routes'][name]['references']['minimum']['plan'],
                        'Incorrect minimum fallback')
            verify_reference(parent['routes'][name],ref,g2,arm)
            new[arm]=ref
            seen.add(key)
        order=list(new)
        if len(data['routes'])%2:
            order.reverse()
        data['routes'][name]=dict(model=task['model'],order=order,references=new,
                                 incremental_planning_wall_s=delta['planning_wall_s'])
    count=sum(len(r['order']) for r in data['routes'].values())
    require((len(data['rejected']),len(data['routes']),count)==(1,8,15),'Unexpected request count')
    OUT.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(CODE,OUT/CODE.name)
    write_json(OUT/'design.json',data)
    (OUT/'design.sha256').write_text(provenance(OUT/'design.json')['sha256'],encoding='ascii')
    print(count,'new plans, 8 G2 controls and 9 duplicate references reused')


def load_design():
    path=OUT/'design.json'
    digest=provenance(path)['sha256']
    require(digest==(OUT/'design.sha256').read_text('ascii'),'Changed acceptance design')
    study=read_json(path)
    require(provenance(OUT/CODE.name)['sha256']==provenance(CODE)['sha256'],'Changed acceptance source')
    for mark in study['artifacts']:
        require(provenance(ROOT/mark['path'])==mark,'Changed artifact '+mark['path'])
    return study,digest


def fly():
    study,digest=load_design()
    backup=OUT/'active_runner.backup'
    expected=provenance(ACTIVE)['sha256']
    original=provenance(FROZEN)['sha256']
    require(not ACTIVE.is_symlink() and not backup.exists() and expected!=original,
            'Unresolved or unexpected active runner')
    require(not (OUT/'campaign.json').exists(),'Campaign already started, check receipts before any retry')
    # Use the source bytes from the baseline at their original path. No edited manifests
    # or remapped hashes. Child imports the actual frozen file in a fresh interpreter.
    child = ("import sys;sys.path.insert(0,'python');from pathlib import Path;"
             "from run_g4_ablation import execute,read_json,provenance;"
             "folder=Path(sys.argv[1]);file=folder/'design.json';"
             "assert provenance(file)['sha256']==sys.argv[2];"
             "execute(folder,read_json(file),sys.argv[2])")
    receipt=dict(active_before=expected,frozen=original,design_sha256=digest)
    staging=OUT/'runner.staging'
    shutil.copyfile(FROZEN,staging)
    require(provenance(staging)['sha256']==original and provenance(ACTIVE)['sha256']==expected,
            'Source changed during staging')
    ACTIVE.rename(backup)
    try:
        staging.rename(ACTIVE)
        require(provenance(ACTIVE)['sha256']==original,'Runner restore check failed')
        subprocess.run([sys.executable,'-B','-X','pycache_prefix='+str(OUT/'isolated_cache'),
                        '-c',child,str(OUT),digest],cwd=ROOT,check=True)
    finally:
        if ACTIVE.exists():
            require(provenance(ACTIVE)['sha256']==original,'Unexpected edit, original saved as '+str(backup))
            ACTIVE.rename(OUT/'executed_runner.py')
        backup.rename(ACTIVE)
        receipt['active_after']=provenance(ACTIVE)['sha256']
        write_json(OUT/'runner_restore.json',receipt)
        require(receipt['active_after']==expected,'Failed to restore source')


def read_attempts(name, arm, entry, ref, condition, attempts, runs):
    require(entry['attempts'] and entry['attempts'][-1]['status']==entry['status'],
            'Unresolved attempt '+name+'/'+arm)
    for i,row in enumerate(entry['attempts'],1):
        completed_trial(row)
        require(row['port_free_before'] and row['port_free_after'] and not row['remaining_owned'],
                'Unverified process cleanup')
        require(not row['issued'] or row.get('run'),'Missing post-command receipt')
        attempt=dict(route=name,arm=arm,number=i,**{k:row.get(k) for k in (
                     'run','issued','status','runtime_error','safe_landing','host_wall_s','game_pids')})
        attempts.append(attempt)
        if row.get('run'):
            run=Path(row['run'])
            require(run.name not in runs,'Duplicate flight log')
            runs.add(run.name)
            for file in ('cleanup.json','live_manifest.json','trace.json','states.csv','config.json',
                         'summary.json','preparation.json','tracking_fault.json','sample_timing_fault.json'):
                if (run/file).is_file():
                    attempt[file]=provenance(run/file)['sha256']
            if (run/'live_manifest.json').exists():
                manifest=read_json(run/'live_manifest.json')
                require(manifest['condition_fingerprint']==condition and manifest['plan']==ref['plan'],
                        'Incompatible execution conditions or plan '+str(run))
        if i<len(entry['attempts']):
            require(not row['issued'] and not row.get('run') and row['status']=='runtime_failed',
                    'Repeated flight prohibited')
    result=dict(route=name,arm=arm,status=entry['status'],attempts=len(entry['attempts']),
                origin='dev_v2' if arm=='g2' else 'new',run=Path(row['run']).name if row.get('run') else None,
                plan_id=trajectory_id(ref),duration_s=ref['duration_s'],fallback=ref.get('fallback'),
                selected=ref.get('selected'),predicted_p95_m=ref['predicted']['p95_m'],
                predicted_confirm_s=ref['predicted']['confirm_s'],
                jump_rad_s=ref['plan'].get('g4_joint',{}).get('junctions',{}).get('max_jump_rad_s'))
    if entry['status'] not in ('passed','not_confirmed'):
        return result
    require(audit_trial(run)==row['audit'],'Recomputed control audit differs')
    m=measure(run,ref,row)
    require(m['condition']==condition and m['max_gap_s']<=.100000001 and
            (m['confirm_s'] is not None and m['reexit'] is False)==(entry['status']=='passed'),
            'Timing, hold or condition mismatch')
    states=read_json(run/'trace.json')['states']
    p0=states[0]['position_zup_m']
    start=next(s for s in states if sum((v-u)**2 for u,v in zip(p0,s['position_zup_m']))>=.1**2)
    waypoints=row['audit']['metrics']['waypoint_results']
    result.update(fingerprint=m['condition'],csv_sha256=m['csv']['sha256'],
                  departure_s=(start['sim_timestamp_ns']-states[0]['sim_timestamp_ns'])*1e-9,
                  worst_waypoint_min_m=max(w['minimum_distance_m'] for w in waypoints),
                  **{k:m[k] for k in ('p95_m','rmse_m','peak_m','confirm_s','reexit','post_end_s',
                                      'command_to_confirm_wall_s','max_gap_s','coverage','active_samples')})
    return result


def compare(rows):
    lookup={(r['route'],r['arm']):r for r in rows if r['status']=='passed'}
    comparisons={}
    pairs=[]
    for left,right in (('g2','ab'),('g2','pace'),('ab','abc')):
        subset=[]
        for (name,arm),a in lookup.items():
            if arm!=left or (name,right) not in lookup:
                continue
            b=lookup[name,right]
            p=dict(route=name,baseline=left,candidate=right,origin=b['origin'],**paired(a,b))
            for k in ('p95_m','confirm_s','peak_m','rmse_m','worst_waypoint_min_m','command_to_confirm_wall_s'):
                p['baseline_'+k]=a[k]
                p['candidate_'+k]=b[k]
            p['quality_exclusions']=','.join(key for key,exclude in (
                ('g2_or_baseline_absolute',a['p95_m']>.2),('candidate_absolute',b['p95_m']>.2),
                ('relative',b['p95_m']>1.05*a['p95_m'])) if exclude)
            subset.append(p)
        pairs.extend(subset)
        comparisons[left+'-'+right]=dict(all=stats(subset),equal=stats([p for p in subset if p['equal']]),
            quality=stats([p for p in subset if p['quality']]),changed=stats([p for p in subset if p['changed']]),
            quality_changed=stats([p for p in subset if p['quality'] and p['changed']]),
            fallback_count=sum(bool(p['fallback']) for p in subset),reused=sum(p['origin']!='new' for p in subset))
    return comparisons,pairs


def verdict(counts, comparisons, rules):
    precise=comparisons['g2-ab']['equal']
    fast=comparisons['g2-pace']['quality']
    baseline=counts['g2'].get('passed',0)
    return dict(accuracy=bool(precise['n'] and precise['p95_gain_pct']>=rules['p95_target_pct']),
                time=bool(fast['n'] and fast['confirm_gain_pct']>=rules['confirmed_target_pct'][0]),
                success=all(counts[k].get('passed',0)>=baseline for k in ('ab','abc','pace')))


def audit():
    study,digest=load_design()
    campaign=read_json(OUT/'campaign.json')
    prior=read_json(PRIOR/'design.json')
    old=read_json(PRIOR/'campaign.json')
    receipt=read_json(OUT/'runner_restore.json')
    require(receipt['active_before']==receipt['active_after']==provenance(ACTIVE)['sha256']
            and receipt['frozen']==provenance(FROZEN)['sha256']==provenance(OUT/'executed_runner.py')['sha256']
            and receipt['design_sha256']==digest,'Runner restoration mismatch')
    keys=[name+'/'+arm for name,task in study['routes'].items() for arm in task['order']]
    require(campaign.get('finished') and campaign['design_sha256']==digest and
            list(campaign['results'])==keys and campaign['sources']==old['sources'],'Incomplete or changed batch')
    for mark in campaign['sources']:
        require(provenance(OUT/'runner'/mark['path'])['sha256']==mark['sha256'],'Runner snapshot changed')
    rows,attempts,runs,planning=[],[],set(),[]
    arms=('g2','ab','abc','pace')
    for name,task in prior['routes'].items():
        if name in study['rejected']:
            rows.extend(dict(route=name,arm=k,status='parent_rejected',origin='preflight',attempts=0,
                             reason=study['rejected'][name]) for k in arms)
            continue
        route=study['routes'][name]
        refs=read_json(DELTA/(name+'.json'))['references']
        comparison={}
        planning.append(dict(route=name,incremental_planning_wall_s=route['incremental_planning_wall_s']))
        for arm in arms:
            source=study['reuse'][name].get(arm)
            if source:
                ref=refs[arm]
                require(trajectory_id(ref)==comparison[source]['plan_id'],'Fallback no longer identical')
                result=dict(comparison[source],arm=arm,origin='reused_'+source,attempts=0,
                            fallback=source,selected=ref.get('selected'))
            else:
                ref=task['references']['g2'] if arm=='g2' else route['references'][arm]
                entry=(old if arm=='g2' else campaign)['results'][name+'/'+arm]
                result=read_attempts(name,arm,entry,ref,study['baseline'][name]['condition'],attempts,runs)
            comparison[arm]=result
            rows.append(result)
    counts={k:dict(Counter(r['status'] for r in rows if r['arm']==k)) for k in arms}
    comparisons,pairs=compare(rows)
    gates=verdict(counts,comparisons,study['rules'])
    new=[r for r in attempts if r['arm']!='g2']
    summary=dict(scope=study['scope'],design_sha256=digest,campaign_sha256=provenance(OUT/'campaign.json')['sha256'],
                 requested_routes=len(prior['routes']),rejected=study['rejected'],counts=counts,
                 new_requests=len(keys),new_attempts=len(new),new_logs=sum(bool(r['run']) for r in new),
                 new_statuses=dict(Counter(r['status'] for r in new)),unique_logs=len(runs),
                 median_incremental_planning_wall_s=median(r['incremental_planning_wall_s'] for r in planning),
                 comparisons=comparisons,gates=gates,passed=all(gates.values()))
    for key,table in (('metrics',rows),('attempts',attempts),('pairs',pairs),('planning',planning)):
        export(OUT/(key+'.csv'),table)
    write_json(OUT/'summary.json',summary)
    print(counts,gates,comparisons['g2-ab']['equal'],comparisons['g2-pace']['quality'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','fly','audit'))
    parser.add_argument('--airsim',action='store_true')
    args=parser.parse_args()
    if (args.action=='fly')!=args.airsim:
        parser.error('Use --airsim only with fly and explicitly for fly')
    {'freeze':freeze,'fly':fly,'audit':audit}[args.action]()
