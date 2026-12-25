"""Run one frozen, local AirSim campaign. No GUI or default launch path is modified."""
import argparse
from contextlib import contextmanager
import gc
import importlib.util
from pathlib import Path
import subprocess
from time import perf_counter, sleep

from dual_target_control import simulator
from dual_target_control.g4_polling import wait_for_status
from dual_target_control.g4_sample_timing import SampleTiming
from plan_g4_ablation import B_FOLDER, OBSERVATION, ROOT, check, provenance, read_json
from run_g4_field_pilot import BATCH, completed_trial
from verify_g4_c import measure


class Attempt(SampleTiming):
    additional_source_paths = SampleTiming.additional_source_paths + [Path(__file__).resolve()]
    issued = False

    def start(self):
        self.issued = True
        return super().start()

    def _stamp(self, label):
        tick = getattr(self, '_timed_tick', None)
        if tick is not None:
            tick[label] = perf_counter()

    def _tracking_command(self, *args, **kw):
        self._stamp('command_start_s')
        try:
            return super()._tracking_command(*args, **kw)
        finally:
            self._stamp('command_end_s')

    def _advance_targets(self, *args, **kw):
        self._stamp('advance_start_s')
        try:
            return super()._advance_targets(*args, **kw)
        finally:
            self._stamp('advance_end_s')

    def _publish(self, *args, **kw):
        self._stamp('publish_start_s')
        try:
            return super()._publish(*args, **kw)
        finally:
            self._stamp('publish_end_s')


class LaunchHandles:
    """Delegate to subprocess, retaining only the actual handles opened for this game."""
    def __init__(self):
        self.games = []

    def __getattr__(self, name):
        return getattr(subprocess, name)

    def Popen(self, args, **kwargs):
        process = subprocess.Popen(args, **kwargs)
        if '-game' in args and any(str(x).startswith('-settings=') for x in args):
            self.games.append(process)
        return process


@contextmanager
def own_launch(batch, row):
    # This standalone, single-flight process has one simulator launcher.
    handles = LaunchHandles()
    original = simulator.subprocess
    runtimes = []

    def create(config):
        runtime = Attempt(config)
        runtimes.append(runtime)
        return runtime

    batch.TimedRuntime = create
    simulator.subprocess = handles
    try:
        yield
    finally:
        simulator.subprocess = original
        row['game_pids'] = [p.pid for p in handles.games]
        row['issued'] = len(runtimes) != 1 or runtimes[0].issued
        row['released_before_start'] = []
        if can_recover(row):
            for game in handles.games:
                if game.poll() is None:
                    game.terminate()
                    game.wait(timeout=15.)
                    row['released_before_start'].append(game.pid)
        row['remaining_owned'] = [p.pid for p in handles.games if p.poll() is None]


def can_recover(row):
    return (row.get('runtime_closed') is True and row.get('issued') is False and not row.get('run')
            and row.get('status')=='runtime_failed')


def batch_module():
    spec = importlib.util.spec_from_file_location('g4_local_batch', BATCH/'run.py')
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)
    batch.wait_for = wait_for_status
    return batch


def ready_config(batch, ref):
    field = ref['plan']['route']['small_field']
    config = batch.configuration(field['waypoints'], field['start'])
    gains = read_json(B_FOLDER/'response.json')['training']['gains']
    if config['small_field'] != field or config['geometric_tracking'] != gains:
        raise ValueError('Changed field or tracking gains')
    config['airsim']['require_fresh'] = True
    if config['airsim']['host'] not in ('localhost','127.0.0.1'):
        raise ValueError('Expected local AirSim')
    config['settling_observation'] = OBSERVATION
    return config


def port_available(config, wait_s):
    end = perf_counter()+wait_s
    while simulator.port_open(config['airsim']['host'], config['airsim']['port']):
        if perf_counter()>=end:
            return False
        sleep(.5)
    return True


def execute(folder, study, digest, limit=None):
    batch = batch_module()
    path = folder/'campaign.json'
    sources = [provenance(f) for f in (Path(__file__).resolve(), BATCH/'run.py',
                                       ROOT/'python/verify_g4_c.py', ROOT/'python/audit_small_field.py')]
    if not path.exists():
        for item in sources:
            dest = folder/'runner'/item['path']
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes((ROOT/item['path']).read_bytes())
        batch.write(path, dict(design_sha256=digest, sources=sources, started=batch.now(), results={}))
    record = read_json(path)
    if record['design_sha256'] != digest or record['sources'] != sources:
        raise ValueError('Different design or runner on resume')
    dispatched = 0
    for name, route in study['routes'].items():
        for arm in route['order']:
            key = f'{name}/{arm}'
            if key in record['results']:
                prior = record['results'][key]
                if prior['status']=='running':
                    raise RuntimeError('Unresolved attempt: '+key)
                for attempt in prior['attempts']:
                    completed_trial(attempt)
                    if attempt.get('remaining_owned') or attempt.get('issued') and not attempt.get('run'):
                        raise RuntimeError('Unresolved prior process or flight: '+key)
                continue
            if limit is not None and dispatched>=limit:
                return
            ref = route.get('references', {}).get(arm)
            status = ref['preflight_status'] if ref else route['status']
            task = record['results'][key] = dict(status=status, attempts=[])
            if status != 'ready':
                batch.write(path, record)
                continue
            config = ready_config(batch, ref)
            for retry in range(2):
                if not port_available(config, 12.):
                    raise RuntimeError('Port in use. Existing processes left untouched.')
                row = dict(started=batch.now(), status='running', reference_duration_s=ref['duration_s'],
                           port=config['airsim']['port'], port_free_before=True)
                task.update(status='running')
                task['attempts'].append(row)
                batch.write(path, record)
                start = perf_counter()
                collect_enabled = gc.isenabled()
                try:
                    # This batch process owns a large inert design. Collect between
                    # trials so the cyclic collector need not traverse it in a tick.
                    row['gc_before'] = gc.collect()
                    gc.disable()
                    with own_launch(batch, row):
                        batch.fly(config, route['model'], name, ref['plan'], row)
                    completed_trial(row)
                    if row['remaining_owned'] or (row['issued'] and not row['run']):
                        raise RuntimeError('Unverified simulator closure or missing post-command receipt')
                    row['port_free_after'] = port_available(config, 10.)
                    if not row['port_free_after']:
                        raise RuntimeError('Unknown listener. Automatic retry prohibited.')
                    if row['status']=='passed':
                        measured = measure(Path(row['run']), ref, row)
                        if measured['confirm_s'] is None or measured['reexit'] is not False:
                            row['status']='not_confirmed'
                    task['status'] = row['status']
                finally:
                    if collect_enabled:
                        gc.enable()
                    row.update(finished=batch.now(), host_wall_s=perf_counter()-start)
                    batch.write(path, record)
                if not can_recover(row) or 'dynamics differ' in row.get('runtime_error',''):
                    break
            dispatched += 1
            print(key, task['status'], round(row['host_wall_s'], 2), flush=True)
            if can_recover(row):
                raise RuntimeError('Two unsuccessful startup attempts or model mismatch: '+key)
    record.setdefault('finished', batch.now())
    batch.write(path, record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--airsim', action='store_true')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    folder = args.folder.resolve()
    study, digest = check(folder, full=not args.airsim)
    if args.airsim:
        execute(folder, study, digest, args.limit)
    else:
        print('Checked', len(study['routes']), 'routes. No simulator launch.')
