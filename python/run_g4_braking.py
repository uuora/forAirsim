"""Freeze the changed G4-C paths and a separate one-flight timing diagnostic."""
import argparse
from pathlib import Path
import shutil

import accept_g4_delta as delta
from accept_g4_delta import (ACTIVE, BASE, DELTA, FROZEN, OUT, PRIOR, ROOT, load_design,
                             provenance, read_json, require, trajectory_id, write_json)
from plan_g4_braking import ARMS, DEST, FILES, run
from run_g4_ablation import execute


MATCHED = BASE/'braking_matched'
STABILITY = BASE/'braking_stability'
FAULT = 'fresh-5via-03'
SCRIPT = Path(__file__).resolve()


def save(folder, study):
    folder.mkdir(parents=True, exist_ok=False)
    for path in [SCRIPT, delta.CODE, *FILES[:-1]]:
        shutil.copyfile(path, folder/path.name)
    write_json(folder/'design.json', study)
    digest = provenance(folder/'design.json')['sha256']
    (folder/'design.sha256').write_text(digest, encoding='ascii')
    print(folder.name, sum(len(t['order']) for t in study['routes'].values()), digest)


def freeze():
    require(not MATCHED.exists() and not STABILITY.exists(), 'Design already exists')
    run(DEST, audit=True)
    previous, _ = load_design()
    ledger = read_json(OUT/'campaign.json')
    old = read_json(PRIOR/'design.json')
    summary = read_json(DEST/'summary.json')
    paths = [SCRIPT, delta.CODE, *FILES, ACTIVE, FROZEN, OUT/'design.json', OUT/'campaign.json',
             OUT/'summary.json', PRIOR/'design.json', PRIOR/'campaign.json', DEST/'summary.json',
             DEST/'predictions.csv', DEST/'planner_at_solve.py',
             ROOT/'python/dual_target_control/g4_sample_timing.py']
    common = dict(artifacts=[provenance(p) for p in paths]+summary['outputs'],
                  rules=previous['rules'], development_seed=2026122301)
    study = dict(**common, scope='One execution per changed C reference, original conditions',
                 rejected=previous['rejected'], baseline=previous['baseline'], routes={}, reuse={})
    for name, task in previous['routes'].items():
        data = read_json(DEST/(name+'.json'))
        originals = read_json(DELTA/(name+'.json'))['references']
        seen = {trajectory_id(r) for r in [*old['routes'][name]['references'].values(), *originals.values()]}
        refs = data['references']
        study['reuse'][name] = {}
        for arm, label in ARMS.items():
            if arm not in refs:
                study['reuse'][name][arm] = label
                continue
            key = trajectory_id(refs[arm])
            require(key not in seen and refs[arm]['preflight_status']=='ready', 'Duplicate or unsafe C')
            seen.add(key)
        require(set(refs) <= set(ARMS), 'Unknown arm')
        study['routes'][name] = dict(model=task['model'], references=refs, order=list(refs))
    require(sum(len(task['order']) for task in study['routes'].values()) == 8, 'Unexpected flight count')
    prior = ledger['results'][FAULT+'/ab']['attempts'][-1]
    fault = Path(prior['run'])/'tracking_fault.json'
    require(prior['status']!='passed' and read_json(fault)['sample_gap_s']>.1, 'Wrong failed case')
    source = previous['routes'][FAULT]
    stable = dict(**common, scope='Current runner check only. Never replace the failed AB.',
                  original_fault=provenance(fault), routes={FAULT:dict(model=source['model'],
                  references={'ab':source['references']['ab']}, order=['ab'])})
    save(STABILITY, stable)
    save(MATCHED, study)


def checked(folder):
    load_design()
    design = folder/'design.json'
    digest = provenance(design)['sha256']
    require(digest == (folder/'design.sha256').read_text(encoding='ascii'), 'Changed flight design')
    study = read_json(design)
    for mark in study['artifacts']:
        require(provenance(ROOT/mark['path']) == mark, 'Changed artifact '+mark['path'])
    return study, digest


def fly(folder):
    study, digest = checked(folder)
    require(not (folder/'campaign.json').exists(), 'Do not repeat an existing campaign')
    if folder == STABILITY:
        execute(folder, study, digest)
        return
    # Reuse the exact, reversible historical-runner procedure and its checks.
    # The old directory and every original log remain read-only.
    previous = delta.OUT
    try:
        delta.OUT = folder
        delta.fly()
    finally:
        delta.OUT = previous


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'stability', 'matched'))
    parser.add_argument('--airsim', action='store_true')
    args = parser.parse_args()
    if (args.action != 'freeze') != args.airsim:
        parser.error('Execution requires --airsim and freezing is offline only')
    if args.action == 'freeze':
        freeze()
    else:
        fly(STABILITY if args.action == 'stability' else MATCHED)
