"""Re-evaluate the three archived G3 terminal comparisons with G4 observation enabled."""
import argparse
import csv
from pathlib import Path

import numpy as np

from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import reference_checks
from run_g3_retiming import (BATCH, PILOT_ROUTES, PILOT_METHOD, ROOT, PathClock, path_measurements,
                             provenance, read_json, read_flight, tracking_metrics, uniform_and_threshold, write_json)
from run_g4_ablation import execute
from run_g4_field_pilot import B_FOLDER, SOURCES, load_model
from trajectory_research.g4_attitude import AttitudeForecast
from trajectory_research.g4_field_guard import clearances, field_guard
from verify_g4_c import measure

ARCHIVE = ROOT/'reports/small_field_g3_terminal_refined_20261216'
NAMES = ['uniform','threshold','fixed_tail','terminal']


def materials():
    files = [*SOURCES, Path(__file__).resolve(), B_FOLDER/'response.json']
    for name in PILOT_ROUTES:
        files += [BATCH/name/'plans.json', ARCHIVE/name/(PILOT_METHOD+'.json')]
    return [provenance(f) for f in files]


def freeze(folder):
    folder.mkdir(parents=True)
    study = dict(task='g3_terminal_control', routes={}, inputs=materials())
    for idx, name in enumerate(PILOT_ROUTES):
        group = read_json(BATCH/name/'plans.json')[PILOT_METHOD]
        model = group['toppquad']['plan']['toppquad']['dynamics_model']
        forecast = AttitudeForecast(load_model(B_FOLDER), model)
        prior = read_json(ARCHIVE/name/(PILOT_METHOD+'.json'))['references']
        refs = {}
        for arm in NAMES:
            plan = prior[arm]['plan']
            curve = decode_route(plan)
            checks = reference_checks(curve)
            if not checks['passed'] or plan['route'] != group['baseline']['plan']['route']:
                raise ValueError('Invalid reference')
            pred, state, _ = forecast.predict(curve, return_states=True)
            pos = state[:, :3]*[1.,1.,-1.]
            bounds = curve.spec['small_field']['bounds_zup_m']
            field = field_guard(clearances(pos.min(axis=0), pos.max(axis=0), bounds))
            refs[arm] = dict(plan=plan, checks=checks, duration_s=curve.duration_s, field=field,
                             clock=prior[arm]['clock'], fallback=None, predicted=pred,
                             preflight_status='ready' if field['accepted'] else 'field_rejected')
        if np.ptp([item['duration_s'] for item in refs.values()])>1.e-7:
            raise ValueError('Unmatched reference durations')
        study['routes'][name] = dict(model=model,references=refs,order=NAMES[idx:]+NAMES[:idx])
    write_json(folder/'design.json',study)
    (folder/'design.sha256').write_text(provenance(folder/'design.json')['sha256'], encoding='ascii')


def verify(folder, study, digest):
    ledger = read_json(folder/'campaign.json')
    if digest != ledger['design_sha256'] or not ledger.get('finished'):
        raise ValueError('Incomplete or mismatched campaign')
    rows = []
    for name, task in study['routes'].items():
        old = read_json(BATCH/name/'plans.json')[PILOT_METHOD]
        curve, uniform, _, load = uniform_and_threshold(old['baseline']['plan'], old['toppquad']['plan'])
        _, _, turn, tangent, _, _ = path_measurements(curve, uniform.anchors, load)
        conditions = set()
        for arm, ref in task['references'].items():
            entry = ledger['results'][name+'/'+arm]
            result = dict(route=name, arm=arm, status=entry['status'], duration_s=ref['duration_s'],
                          attempts=len(entry['attempts']))
            if entry['status']=='passed':
                row = entry['attempts'][-1]
                run = Path(row['run'])
                measured = measure(run, ref, row)
                conditions.add(measured['condition'])
                t, _, _, ep, ev = read_flight(run/'states.csv', decode_route(ref['plan']))
                clock = PathClock(np.array(ref['clock']['anchors']),np.array(ref['clock']['h']))
                result.update(tracking_metrics(ep,ev,t,clock.time_at(turn),tangent),
                              confirm_s=measured['confirm_s'],p95_m=measured['p95_m'], run=run.name)
            rows.append(result)
        if len(conditions)>1:
            raise ValueError('Mixed conditions')
    with (folder/'metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    print('Passed',sum(r['status']=='passed' for r in rows),'/',len(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--airsim', action='store_true')
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    folder = args.folder.resolve()
    if not folder.exists():
        freeze(folder)
    study = read_json(folder/'design.json')
    digest = provenance(folder/'design.json')['sha256']
    if study['inputs'] != materials() or digest != (folder/'design.sha256').read_text('ascii'):
        raise ValueError('Changed G3 control design or input')
    if args.airsim:
        execute(folder,study,digest,args.limit)
    if args.verify:
        verify(folder,study,digest)
