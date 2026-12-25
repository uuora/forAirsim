"""Recover the full 360-row intent table from distinct AirSim runs."""
from collections import Counter
from pathlib import Path

from accept_g4_delta import require, verdict
from g4_formal_plan import ARMS, FOLDER
from run_g4_final import provenance, read_json, store, trajectory_id
from verify_g4_ablation import export, summarize
from verify_g4_braking import measured, reuse


def audit(study, digest, report):
    book = read_json(FOLDER/'campaign.json')
    expected = [key+'/'+arm for key,task in study['routes'].items() for arm in task['order']]
    require(book.get('finished') and book['design_sha256']==digest and list(book['results'])==expected,
            'Unresolved or changed campaign')
    for mark in book['sources']:
        require(provenance(FOLDER/'runner'/mark['path'])['sha256']==mark['sha256'], 'Changed execution source')
    rows, attempts, seen, searches = [], [], set(), []
    for i,(name,task) in enumerate(study['routes'].items()):
        report('audit', route=name, audited_routes=i)
        refs, results = task.get('references',{}), {}
        for item in task.get('search',[]):
            for part in item.get('candidates', [item]):
                searches.append(dict(route=name, **{k:part.get(k) for k in
                    ('label','duration_s','wall_s','solve_wall_s','iterations','gain_ms','rejected')}))
        for arm in task['order']:
            rec = book['results'][name+'/'+arm]
            ref = refs.get(arm)
            status = ref['preflight_status'] if ref else task['status']
            if status=='ready':
                require(bool(rec['attempts']), 'Missing flight')
                last = rec['attempts'][-1]
                condition = last.get('fingerprint')
                if last.get('run') and (Path(last['run'])/'live_manifest.json').exists():
                    condition = read_json(Path(last['run'])/'live_manifest.json')['condition_fingerprint']
                row = measured(name,arm,rec,ref,attempts,seen,condition)
                row['origin'] = 'formal'
            else:
                require(rec['status']==status and not rec['attempts'], 'Rejected flight dispatched')
                row = dict(route=name,arm=arm,status=status,origin='preflight',attempts=0,
                           reason=task.get('error'),plan_id=trajectory_id(ref) if ref else None)
            results[arm] = row
        for arm,source in task['reuse'].items():
            results[arm] = reuse(results[source],arm,refs[arm])
        require(set(results)==set(ARMS), 'Incomplete route')
        for arm in study['schedule'][name]:
            rows.append(dict(results[arm],parent_wall_s=task['parent_wall_s'],
                             planning_wall_s=task.get('planning_wall_s'),source_arm=task['reuse'].get(arm,arm)))
    require(len(rows)==study['requested'], 'Wrong denominator')
    comparisons,pairs = summarize(rows,study['rules'])
    counts = {arm:dict(Counter(r['status'] for r in rows if r['arm']==arm)) for arm in ARMS}
    gates = verdict(counts,comparisons,study['rules'])
    summary = dict(seed=study['seed'],design_sha256=digest,campaign=provenance(FOLDER/'campaign.json'),
                   requested=len(rows), distinct_logs=len(seen), attempts=len(attempts),
                   reused=sum(len(t['reuse']) for t in study['routes'].values()),
                   counts=counts,comparisons=comparisons,gates=gates,passed=all(gates.values()))
    for key,table in [('metrics',rows),('attempts',attempts),('pairs',pairs),('search',searches)]:
        export(FOLDER/(key+'.csv'),table)
    store(FOLDER/'summary.json',summary)
    return summary
