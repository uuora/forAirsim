"""Recompute exported G4 campaign tables from frozen designs, state CSVs and flight receipts."""
import argparse
from collections import Counter
import csv
from pathlib import Path
from statistics import median

import numpy as np
from scipy.spatial.transform import Rotation

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import start_tangent_yaw
from plan_g4_ablation import B_FOLDER, ROOT, RULES, check, load_model, provenance, read_json, write_json
from run_g4_refined import completed_trial
from trajectory_research.g4_attitude import AttitudeForecast
from trajectory_research.g4_field_guard import clearances
from verify_g4_c import measure


def export(file, rows):
    with file.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def rms(err):
    return float(np.sqrt(np.mean(np.sum(err**2, axis=1))))


def residuals(forecast, response, ref, trace):
    curve = decode_route(ref['plan'])
    predicted, states, _ = forecast.predict(curve, return_states=True)
    if not np.isclose(predicted['p95_m'], ref['predicted']['p95_m'], atol=1e-9, rtol=0.):
        raise ValueError('Changed model')
    stamps = np.array([item['sim_timestamp_ns'] for item in trace], dtype=np.int64)
    t = (stamps-stamps[0])*1.e-9
    p = np.array([item['position_zup_m'] for item in trace])
    v = np.array([item['velocity_zup_mps'] for item in trace])
    faces = clearances(p.min(axis=0), p.max(axis=0), curve.spec['small_field']['bounds_zup_m'])
    y = states[:,:3]*[1.,1.,-1.]
    pred_faces = clearances(y.min(axis=0), y.max(axis=0), curve.spec['small_field']['bounds_zup_m'])
    if not np.allclose(pred_faces, ref['field']['clearances_m'], rtol=0., atol=1e-9):
        raise ValueError('Changed prediction of field clearance')
    hit = np.flatnonzero(np.linalg.norm(p-curve.spec['waypoints'][0],axis=1)<=.25)
    departed = np.flatnonzero(np.linalg.norm(p-p[0],axis=1)>=.1)
    # Compare both plants at the same simulator stamps up to the original end frame.
    end = int(np.searchsorted(t,curve.duration_s))
    goal = np.array(curve.spec['waypoints'][-1])
    info = dict(minimum_m=float(min(faces)), worst_face_residual_m=float(min(np.subtract(faces,pred_faces))),
                residual_m=float(min(faces)-min(pred_faces)), first_25cm_s=float(t[hit[0]]) if len(hit) else None,
                departure_s=float(t[departed[0]]) if len(departed) else None,
                end_error_m=float(np.linalg.norm(p[end]-goal)), end_speed_mps=float(np.linalg.norm(v[end])))
    ticks = np.arange(len(states))*forecast.dt
    t, p, v = t[:end], p[:end], v[:end]
    linear_t = np.arange(int(np.ceil(curve.duration_s/response.dt))+1)*response.dt
    values = [curve.sample(np.minimum(linear_t,curve.duration_s), j) for j in range(3)]
    for x in values[1:]:
        x[linear_t>curve.duration_s] = 0.
    q, w, _ = response.trajectory(linear_t,*values,start_tangent_yaw(curve),verify=True)
    interp = lambda u, z: np.column_stack([np.interp(t,u,col) for col in z.T])
    info.update(linear_p_rmse_m=rms(interp(linear_t,q)-p), linear_v_rmse_mps=rms(interp(linear_t,w)-v),
                attitude_p_rmse_m=rms(interp(ticks,y)-p),
                attitude_v_rmse_mps=rms(interp(ticks,states[:,3:6]*[1.,1.,-1.])-v))
    actual = Rotation.from_quat([sample['orientation_ned_xyzw'] for sample in trace[:end]])
    model = Rotation.from_euler('xyz',interp(ticks,np.unwrap(states[:,9:12],axis=0)))
    angle = (actual.inv()*model).magnitude()
    info['angle_rmse_deg'] = float(np.degrees(np.sqrt(np.mean(angle**2))))
    return info


def paired(a, b):
    if a['fingerprint']!=b['fingerprint']:
        raise ValueError('Incompatible conditions')
    equal = abs(a['duration_s']-b['duration_s'])<1.e-7
    quality = (max(a['p95_m'],b['p95_m'])<=.2 and b['p95_m']<=1.05*a['p95_m']
               and not a['reexit'] and not b['reexit'])
    return dict(equal=equal, quality=quality, changed=a['plan_id']!=b['plan_id'],
                fallback=b['fallback'], p95_gain_pct=100.*(1.-b['p95_m']/a['p95_m']),
                confirm_gain_pct=100.*(1.-b['confirm_s']/a['confirm_s']),
                saved_ms=1000.*(a['confirm_s']-b['confirm_s']),
                post_launch_saved_ms=1000.*(a['confirm_s']-a['departure_s']-b['confirm_s']+b['departure_s']),
                peak_jump_delta_rad_s=(b['jump_rad_s']-a['jump_rad_s']
                                       if None not in (a['jump_rad_s'],b['jump_rad_s']) else None))


def stats(rows):
    keys = ('p95_gain_pct','confirm_gain_pct','saved_ms','post_launch_saved_ms','peak_jump_delta_rad_s')
    return dict(n=len(rows), **{k:median([r[k] for r in rows if r[k] is not None]) for k in keys
                                if any(r[k] is not None for r in rows)})


def summarize(rows, rules=RULES):
    lookup = {(r['route'],r['arm']):r for r in rows if r['status']=='passed'}
    pairs, result = [], {}
    for left,right in rules['comparisons']:
        subset = []
        for name,arm in lookup:
            if arm==left and (name,right) in lookup:
                subset.append(dict(route=name, baseline=left, candidate=right,
                                   **paired(lookup[name,left],lookup[name,right])))
        result[left+'-'+right] = dict(all=stats(subset), equal=stats([r for r in subset if r['equal']]),
                                     quality=stats([r for r in subset if r['quality']]),
                                     changed=stats([r for r in subset if r['changed']]),
                                     fallback_count=sum(bool(r['fallback']) for r in subset))
        pairs.extend(subset)
    return result, pairs


def verify(folder, validator=check):
    import hashlib
    import json
    study, digest = validator(folder,full=True)
    campaign = read_json(folder/'campaign.json')
    expected = [f'{name}/{arm}' for name, task in study['routes'].items() for arm in task['order']]
    if (digest!=campaign['design_sha256'] or not campaign.get('finished')
            or list(campaign['results'])!=expected):
        raise ValueError('Missing or changed campaign')
    for source in campaign['sources']:
        if provenance(folder/'runner'/source['path'])['sha256']!=source['sha256']:
            raise ValueError('Changed runner snapshot')
    response = load_model(B_FOLDER)
    rows, runs, search, attempts = [], set(), [], []
    for name,task in study['routes'].items():
        forecast = AttitudeForecast(response,task['model']) if task['status']=='ready' else None
        for item in task.get('search',[]):
            search.append(dict(route=name, **{k:item.get(k) for k in (
                'label','wall_s','solve_wall_s','export_and_forecast_s','duration_s','objective','iterations','rejected')}))
        for arm in task['order']:
            key = name+'/'+arm
            entry = campaign['results'][key]
            ref = task.get('references',{}).get(arm)
            status = ref['preflight_status'] if ref else task['status']
            if ((status=='ready') != bool(entry['attempts']) or (status!='ready' and status!=entry['status'])):
                raise ValueError('Unaccounted rejection or missing attempt: '+key)
            result = dict(route=name,arm=arm,status=entry['status'],attempts=len(entry['attempts']),
                          parent_wall_s=task['parent_wall_s'], ablation_wall_s=task.get('planning_wall_s'))
            rows.append(result)
            if not ref:
                continue
            plan_id = hashlib.sha256(json.dumps(ref['plan']['timed_segments'],sort_keys=True).encode()).hexdigest()
            result.update(fallback=ref['fallback'], selected=ref.get('selected'), duration_s=ref['duration_s'],
                          predicted_minimum_m=ref['field']['minimum_m'],plan_id=plan_id,
                          predicted_p95_m=ref['predicted']['p95_m'], predicted_confirm_s=ref['predicted']['confirm_s'],
                          jump_rad_s=ref['plan'].get('g4_joint',{}).get('junctions',{}).get('max_jump_rad_s'),
                          locked_s=ref.get('prefix',{}).get('locked_s'))
            for idx, row in enumerate(entry['attempts']):
                completed_trial(row)
                if row.get('remaining_owned') or not row['port_free_after']:
                    raise ValueError('Simulator ownership unresolved')
                attempt = dict(route=name,arm=arm,number=idx+1,**{k:row.get(k) for k in
                               ('status','issued','run','runtime_error','safe_landing','host_wall_s','game_pids')})
                attempts.append(attempt)
                if row.get('run'):
                    run = Path(row['run'])
                    if run.name in runs:
                        raise ValueError('Duplicate run')
                    runs.add(run.name)
                    for filename in ('tracking_fault.json','sample_timing_fault.json'):
                        if (run/filename).exists():
                            attempt[filename] = provenance(run/filename)['sha256']
            if entry['attempts'] and row['status']!=entry['status']:
                raise ValueError('Changed terminal attempt')
            if entry['status']!='passed':
                continue
            m = measure(run,ref,row)
            if not m['confirm_s'] or m['reexit'] is not False or m['max_gap_s']>.100000001:
                raise ValueError('Confirmation mismatch')
            result.update(run=run.name, fingerprint=m['condition'], csv_sha256=m['csv']['sha256'],
                          trace_sha256=provenance(run/'trace.json')['sha256'], p95_m=m['p95_m'],
                          command_to_confirm_wall_s=m['command_to_confirm_wall_s'],max_gap_s=m['max_gap_s'],
                          confirm_s=m['confirm_s'],reexit=m['reexit'],
                          **residuals(forecast,response,ref,read_json(run/'trace.json')['states']))
    comparisons, pairs = summarize(rows, study['rules'])
    summary = dict(design_sha256=digest, campaign_sha256=provenance(folder/'campaign.json')['sha256'],
                   requests=len(rows), attempts=len(attempts), logs=len(runs),
                   counts=dict(Counter(r['status'] for r in rows)), comparisons=comparisons)
    for file, data in [('metrics',rows),('pairs',pairs),('attempts',attempts),('search',search)]:
        export(folder/(file+'.csv'), data)
    write_json(folder/'summary.json',summary)
    print(summary['counts'], len(runs),'logs',len(pairs),'matched comparisons')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    verify(parser.parse_args().folder.resolve())
