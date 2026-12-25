"""Recompute G4 development, stability and prospective checks without a simulator."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from accept_g4_delta import (ACTIVE, FROZEN, OUT, PRIOR, compare, load_design, read_attempts,
                             verdict)
from check_g4_primary import ARMS, FOLDER, checked as primary_checked
from run_g4_braking import (DELTA, FAULT, MATCHED, STABILITY, checked, provenance,
                            read_json, require, trajectory_id, write_json)
from verify_g4_ablation import export, paired, stats


def ledger(folder, study, digest):
    book = read_json(folder/'campaign.json')
    keys = [n+'/'+a for n,t in study['routes'].items() for a in t['order']
            if t['references'][a]['preflight_status']=='ready']
    require(book['design_sha256']==digest and book.get('finished') and
            [k for k,v in book['results'].items() if v['attempts']]==keys, 'Incomplete dispatch')
    for mark in book['sources']:
        require(provenance(folder/'runner'/mark['path'])['sha256']==mark['sha256'], 'Runner changed')
    return book['results']


def measured(name, arm, entry, ref, attempts, seen, fingerprint=None):
    last = entry['attempts'][-1]
    condition = fingerprint or last.get('fingerprint')
    row = read_attempts(name, arm, entry, ref, condition, attempts, seen)
    if row['status']=='passed':
        require(row['post_end_s']>=3.-1.e-9 and row['reexit'] is False, 'Incomplete observation')
        hits = last['audit']['metrics']['waypoint_results']
        row['final_s'] = row['confirm_s']-hits[-1]['hit_time_s']
    return row


def reuse(source, arm, ref):
    require(source['plan_id']==trajectory_id(ref), 'Invalid reference alias')
    return dict(source, arm=arm, origin='reused_'+source['arm'], attempts=0,
                fallback=ref.get('fallback'), selected=ref.get('selected'))


def generate(folder, study, digest, rows, attempts, seen):
    counts = {arm:dict(Counter(r['status'] for r in rows if r['arm']==arm)) for arm in ARMS}
    comparisons, pairs = compare(rows)
    lookup = {(r['route'],r['arm']):r for r in rows if r['status']=='passed'}
    for left, right in [('g2','abc'), ('pace_before_c','pace')]:
        subset = [dict(route=n, baseline=left, candidate=right, **paired(a, lookup[n,right]))
                  for (n,arm),a in lookup.items() if arm==left and (n,right) in lookup]
        if not subset:
            continue
        pairs.extend(subset)
        comparisons[left+'-'+right] = dict(all=stats(subset), changed=stats([p for p in subset if p['changed']]),
            quality=stats([p for p in subset if p['quality']]), equal=stats([p for p in subset if p['equal']]))
    for pair in pairs:
        name = pair['route']
        a, b = (lookup[name,pair[k]] for k in ('baseline','candidate'))
        pair.update(final_saved_ms=1000.*(a['final_s']-b['final_s']),
                    predicted_saved_ms=1000.*(a['predicted_confirm_s']-b['predicted_confirm_s']),
                    prior_log=a['run'], candidate_log=b['run'])
    for pair in pairs:
        if not pair['quality']:
            continue
        key = pair['baseline']+'-'+pair['candidate']
        group = comparisons[key]['quality']
        if 'final_saved_ms' not in group:
            group['final_saved_ms'] = median(p['final_saved_ms'] for p in pairs if p['quality'] and
                                             p['baseline']+'-'+p['candidate']==key)
    gates = verdict(counts, comparisons, study['rules'])
    unique = [r for r in rows if r.get('attempts',0) and r.get('run')]
    require(len({r['run'] for r in unique})==len(unique), 'Duplicate independent runs')
    executed = [r for r in unique if r['origin']=='new']
    summary = dict(scope=study['scope'], design_sha256=digest, campaign=provenance(folder/'campaign.json'),
                   requested=len(study['routes'])+len(study.get('rejected',{})), counts=counts,
                   distinct_logs=len(seen), comparisons=comparisons, gates=gates, passed=all(gates.values()),
                   new_logs=len(executed), new_passed=sum(r['status']=='passed' for r in executed),
                   max_successful_gap_s=max((r['max_gap_s'] for r in executed if r['status']=='passed'),default=None),
                   audit_source=provenance(Path(__file__).resolve()))
    for key, data in [('metrics',rows), ('pairs',pairs), ('attempts',attempts)]:
        export(folder/(key+'.csv'), data)
    summary['tables'] = [provenance(folder/(k+'.csv')) for k in ('metrics','pairs','attempts')]
    write_json(folder/'summary.json', summary)
    print(folder.name, counts, gates)
    for key, data in comparisons.items():
        match = 'quality' if key=='g2-pace' else 'changed' if key.startswith(('ab-','pace_')) else 'equal'
        print(key, match, data[match])


def development():
    study, digest = checked(MATCHED)
    proof = read_json(MATCHED/'runner_restore.json')
    require(proof['design_sha256']==digest and proof['active_before']==proof['active_after']==
            provenance(ACTIVE)['sha256'] and proof['frozen']==provenance(FROZEN)['sha256']==
            provenance(MATCHED/'executed_runner.py')['sha256'], 'Active runner not restored')
    new = ledger(MATCHED, study, digest)
    baseline = read_json(PRIOR/'campaign.json')['results']
    old = read_json(OUT/'campaign.json')['results']
    previous, _ = load_design()
    prior = read_json(PRIOR/'design.json')['routes']
    rows, attempts, seen = [], [], set()
    for name, original in prior.items():
        if name in study['rejected']:
            rows.extend(dict(route=name, arm=a, status='parent_rejected', reason=study['rejected'][name],
                        origin='preflight', attempts=0) for a in (*ARMS,'pace_before_c'))
            continue
        refs = read_json(DELTA/(name+'.json'))['references']
        condition = previous['baseline'][name]['condition']
        def get(label, source, ref):
            return measured(name, label, source[name+'/'+label], ref, attempts, seen, condition)
        g2 = get('g2',baseline,original['references']['g2'])
        ab = get('ab',old,refs['ab'])
        ab['origin'] = 'acceptance_v1'
        if previous['reuse'][name].get('pace')=='g2':
            pace = reuse(g2, 'pace_before_c', refs['pace'])
        else:
            pace = dict(get('pace',old,refs['pace']), arm='pace_before_c', origin='acceptance_v1')
            for item in attempts:
                if item['route']==name and item['arm']=='pace':
                    item['arm']='pace_before_c'
        rows.extend([g2, ab, pace])
        for arm, source, precursor in [('abc',ab,'ab'),('pace_c',pace,'pace')]:
            label = 'pace' if arm=='pace_c' else arm
            if arm in study['reuse'][name]:
                require(study['reuse'][name][arm]==precursor, 'Unknown fallback')
                row = reuse(source,label,dict(refs[precursor], fallback=precursor, selected=precursor))
            else:
                row = dict(get(arm,new,study['routes'][name]['references'][arm]), arm=label)
            rows.append(row)
    generate(MATCHED, study, digest, rows, attempts, seen)


def stability():
    study, digest = checked(STABILITY)
    result = ledger(STABILITY, study, digest)[FAULT+'/ab']
    attempts = []
    row = measured(FAULT, 'ab', result, study['routes'][FAULT]['references']['ab'], attempts, set())
    prior, _ = load_design()
    require(row.get('fingerprint')!=prior['baseline'][FAULT]['condition'] and
            row['plan_id']==trajectory_id(prior['routes'][FAULT]['references']['ab']), 'Wrong timing case')
    write_json(STABILITY/'summary.json', dict(scope=study['scope'], design_sha256=digest,
               campaign=provenance(STABILITY/'campaign.json'), attempts=attempts, metrics=row))
    print('stability', row['status'], row.get('max_gap_s'))


def prospective():
    study, digest = primary_checked()
    entries = ledger(FOLDER, study, digest)
    rows, attempts, seen = [], [], set()
    for name, task in study['routes'].items():
        if task['status']!='ready':
            rows.extend(dict(route=name, arm=a, status=task['status'], attempts=0, reason=task['error'])
                        for a in ARMS)
            continue
        refs, results = task['references'], {}
        for arm in task['order']:
            entry = entries[name+'/'+arm]
            if entry['attempts']:
                row = measured(name,arm,entry,refs[arm],attempts,seen)
                row['origin'] = 'new'
            else:
                require(entry['status']==refs[arm]['preflight_status']!='ready', 'Missing execution')
                row = dict(route=name,arm=arm,status=entry['status'],attempts=0,plan_id=trajectory_id(refs[arm]))
            results[arm] = row
        for arm, source in task['reuse'].items():
            results[arm] = reuse(results[source], arm, refs[arm])
        rows.extend(results[arm] for arm in ARMS)
    generate(FOLDER, study, digest, rows, attempts, seen)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scope', choices=('development','primary','all'), default='all', nargs='?')
    scope = parser.parse_args().scope
    if scope!='primary':
        development()
        stability()
    if scope!='development':
        prospective()
