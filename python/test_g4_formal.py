"""Local G4 campaign bookkeeping without connecting to a simulator."""
import tempfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from g4_formal_plan import ARMS, SEED, dispatch
from run_g4_final import FINAL_RULES, ROOT, catalog, read_json, schedule, write_json
import run_g4_formal as worker
import verify_g4_formal as reviewer


class FormalTests(unittest.TestCase):
    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        self.folder = Path(ctx.enter_context(tempfile.TemporaryDirectory(dir=ROOT/'reports')))
        for module in (worker, reviewer):
            ctx.enter_context(patch.object(module, 'FOLDER', self.folder))
        ctx.enter_context(patch.object(worker.flight, 'batch_module',
                                      side_effect=lambda: SimpleNamespace(write=write_json,now=lambda:'test')))
        self.no_launch = ctx.enter_context(patch.object(worker.flight,'own_launch',
                                          side_effect=AssertionError('Unexpected simulator')))
        self.study = dict(seed=SEED, requested=360, rules=FINAL_RULES, schedule={}, routes={})
        for i, name in enumerate(catalog(SEED)):
            order = schedule(i)
            self.study['schedule'][name] = order
            self.study['routes'][name] = dict(order=order, reuse={}, status='parent_rejected',
                                               parent_wall_s=1., error='fixture')

    def test_resume_and_full_denominator(self):
        log = self.folder/'campaign.json'
        for order in self.study['schedule'].values():
            self.assertCountEqual(ARMS, order)
        with patch.object(worker,'report'):
            worker.execute(self.study,'fixed')
            before = read_json(log)
            partial = dict(before, results=dict(list(before['results'].items())[:7]))
            partial.pop('finished')
            write_json(log, partial)
            worker.execute(self.study,'fixed')
        self.assertEqual(read_json(log)['results'], before['results'])
        summary = reviewer.audit(self.study, 'fixed', lambda *a,**k:None)
        self.assertEqual(summary['requested'],360)
        self.assertFalse(summary['passed'])
        self.assertEqual(summary['distinct_logs'],0)
        with self.assertRaises(ValueError):
            worker.execute(self.study,'changed')

    def test_do_not_replay_unresolved_attempt(self):
        with patch.object(worker,'report'):
            worker.execute(self.study,'fixed')
        log = self.folder/'campaign.json'
        prior = read_json(log)
        prior['results'][next(iter(prior['results']))]['status'] = 'running'
        write_json(log,prior)
        with self.assertRaisesRegex(RuntimeError,'Unresolved attempt'):
            worker.execute(self.study,'fixed')
        self.no_launch.assert_not_called()

    def test_preflight_reuse(self):
        name, row = next(iter(self.study['routes'].items()))
        refs = {arm:dict(plan=dict(route={},timed_segments=[1],waypoint_times=[2]),
                         preflight_status='field_rejected') for arm in ARMS}
        order, reuse = dispatch(refs,row['order'])
        row.update(references=refs, status='ready', order=order, reuse=reuse)
        with patch.object(worker,'report'):
            worker.execute(self.study,'fixed')
        summary = reviewer.audit(self.study, 'fixed', lambda *a,**k:None)
        self.assertEqual(summary['reused'],11)
        for arm in ARMS:
            self.assertEqual(summary['counts'][arm],dict(parent_rejected=29,field_rejected=1))
        self.no_launch.assert_not_called()


if __name__=='__main__':
    unittest.main()
