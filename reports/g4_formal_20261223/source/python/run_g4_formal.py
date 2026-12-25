"""One local G4 campaign. Re-launch with --airsim to resume after a clean stop."""
import argparse
import ctypes
from datetime import datetime
import msvcrt
import os
from pathlib import Path
import traceback

import run_g4_ablation as flight
from g4_formal_plan import FOLDER, freeze
from run_g4_final import confirm_sources, read_json, store
from verify_g4_formal import audit


def report(stage, **extra):
    info = dict(stage=stage, pid=os.getpid(), updated=datetime.now().astimezone().isoformat(timespec='seconds'),
                routes=30, requested=360, **extra)
    store(FOLDER/'progress.json',info)
    print(info['updated'], stage, extra, flush=True)


def execute(study, digest):
    # Only the batch ledger writer changes. It is called before launch and after cleanup.
    factory = flight.batch_module
    total = sum(refs['references'][arm]['preflight_status']=='ready'
                for refs in study['routes'].values() if refs['status']=='ready' for arm in refs['order'])

    def batch_with_progress():
        batch = factory()
        old_write = batch.write

        def save(path, data):
            if Path(path) != FOLDER/'campaign.json':
                return old_write(path,data)
            store(Path(path),data)
            entries = data['results']
            active = next((k for k,e in entries.items() if e['status']=='running'),None)
            done = [r for r in entries.values() if r['attempts'] and r['status']!='running']
            report('flying', active=active, distinct_planned=total, completed=len(done),
                   passed=sum(e['status']=='passed' for e in done))

        batch.write = save
        return batch

    try:
        flight.batch_module = batch_with_progress
        flight.execute(FOLDER,study,digest)
    finally:
        flight.batch_module = factory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument('--airsim',action='store_true')
    options.add_argument('--audit',action='store_true')
    args = parser.parse_args()
    FOLDER.mkdir(exist_ok=True, parents=True)
    with (FOLDER/'worker.lock').open('a+b') as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            print('G4 already running. No second worker launched.')
            return
        awake = ctypes.windll.kernel32.SetThreadExecutionState
        try:
            if args.airsim and (FOLDER/'summary.json').exists():
                print('This campaign is already complete.')
                return
            if not awake(0x80000001):
                raise ctypes.WinError()
            report('starting', prevent_idle_sleep=True)
            study,digest = freeze(report)
            confirm_sources(study)
            if args.airsim:
                execute(study,digest)
            confirm_sources(study)
            result = audit(study,digest,report)
            report('finished',distinct_logs=result['distinct_logs'],reused=result['reused'],
                   gates=result['gates'],summary='summary.json')
        except BaseException as exc:
            traceback.print_exc()
            last = read_json(FOLDER/'progress.json') if (FOLDER/'progress.json').exists() else {}
            report('stopped',reason=str(exc),last_stage=last.get('stage'),route=last.get('route') or last.get('active'))
            raise
        finally:
            awake(0x80000000)
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':
    main()
