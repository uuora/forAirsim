"""Regression cases for the locked terminal search and pre-flight lifecycle."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from dual_target_control import simulator
from plan_g4_ablation import ARMS, order
from run_g4_ablation import can_recover, own_launch
from run_g4_final import schedule, FINAL_RULES, trajectory_id
from trajectory_research.g4_budget import select_pace
from trajectory_research.g4_ablation import choose_tail, qualifies
from trajectory_research.g4_locked import prefix_audit, split_index
from trajectory_research.g4_joint import from_plan


def prediction(p95=.14, time=8., **kw):
    p = dict(p95_m=p95, confirm_s=time, ordered=True, end_passed=True, observed=True,
             reexit=False, limited_ticks=0)
    return dict(p, **kw)


def plan(rate=1.):
    return dict(g4_joint=dict(intervals_s=[.1]*100, phase=np.linspace(0., 10., 101).tolist(),
                              boundary_rates=[rate,1.]))


class PrefixTests(TestCase):
    def setUp(self):
        self.path = SimpleNamespace(ends=[2., 8., 10.], duration_s=10.,
                                    sample=lambda z, _: np.tile([1.,0.,0.], (len(z),1)))

    def test_identical_prefix_includes_last_waypoint(self):
        info = prefix_audit(self.path, plan(), plan(), 3.)
        self.assertAlmostEqual(info['locked_s'], 8.)
        self.assertLess(info['phase_error'], 1.e-10)

    def test_wrong_rate_even_when_knot_times_match(self):
        with self.assertRaises(ValueError):
            prefix_audit(self.path, plan(), plan(.97), 1.)

    def test_total_duration_cannot_mask_moved_start(self):
        other = plan()
        other['g4_joint']['intervals_s'][:2] = [.101,.099]
        with self.assertRaises(ValueError):
            prefix_audit(self.path, plan(), other, 1.)

    def test_no_free_suffix(self):
        for distance in (0., .01, float('nan')):
            with self.assertRaises(ValueError):
                split_index(self.path, from_plan(plan()), distance)


class GateTests(TestCase):
    def test_reference_identity_excludes_method_but_preserves_time(self):
        def reference(label, duration):
            return dict(plan=dict(group_id=label, route={'start':[1,2,3]},
                                 timed_segments=[dict(duration_s=duration)], waypoint_times=[]))
        self.assertEqual(trajectory_id(reference('ab', 5.)),trajectory_id(reference('abc', 5.)))
        self.assertNotEqual(trajectory_id(reference('ab', 5.)),trajectory_id(reference('abc', 5.01)))

    def test_predicted_guard(self):
        self.assertTrue(qualifies(prediction(.141, 7.98), prediction()))
        for candidate in (prediction(.16, 7.6), prediction(.14, 7.99), prediction(.11, 7., reexit=True),
                          prediction(.10, 7., ordered=False), prediction(.10, 7., confirm_s=None)):
            self.assertFalse(qualifies(candidate, prediction()))

    def test_rejected_candidate_never_chosen(self):
        base = dict(duration_s=8., predicted=prediction(), field=dict(accepted=True))
        bad = dict(base, field=dict(accepted=False), predicted=prediction(.1,7.))
        changed = dict(base, duration_s=8.1, predicted=prediction(.1,7.))
        self.assertEqual(choose_tail('ab', base, [('bad',bad),('late',changed)])['fallback'], 'ab')

    def test_counterbalance(self):
        self.assertEqual(len(set(ARMS)), 12)
        for i in range(30):
            self.assertCountEqual(ARMS,order(i))

    def test_williams_order(self):
        orders = [schedule(i) for i in range(12)]
        for column in zip(*orders):
            self.assertCountEqual(column, FINAL_RULES['arms'])
        pairs = [pair for row in orders for pair in zip(row, row[1:])]
        self.assertEqual(len(set(pairs)), 12*11)

    def test_pace_gate(self):
        base = dict(duration_s=8., predicted=prediction(), field=dict(accepted=True))
        good = dict(base, predicted=prediction(.139,7.7))
        risks = [dict(base, predicted=prediction(.150,7.6)),dict(good,duration_s=8.1),
                 dict(good,field=dict(accepted=False)),dict(base,predicted=prediction(.14,7.99))]
        pool = [(str(i), r) for i,r in enumerate(risks)]
        self.assertEqual(select_pace(base,pool)['fallback'],'g2')
        self.assertEqual(select_pace(base,pool+[('pace_3',good)])['selected'],'pace_3')


class RecoveryTests(TestCase):
    def test_unknown_or_started_must_stop(self):
        row = dict(runtime_closed=True, issued=False, status='runtime_failed', run=None)
        self.assertTrue(can_recover(row))
        for change in (dict(runtime_closed=False),dict(run='x'),dict(issued=True),dict(issued=None)):
            self.assertFalse(can_recover(dict(row,**change)))

    def test_launcher_retains_only_own_game_handle(self):
        old = simulator.subprocess
        batch = SimpleNamespace()
        row = dict(runtime_closed=True,status='runtime_failed',run=None)
        game, tool = Mock(pid=42), Mock(pid=99)
        game.poll.side_effect = [None,0]
        with patch('run_g4_ablation.Attempt',return_value=SimpleNamespace(issued=False)), \
             patch('run_g4_ablation.subprocess.Popen',side_effect=[game,tool]):
            with own_launch(batch, row):
                batch.TimedRuntime({})
                simulator.subprocess.Popen(['test', '-game','-settings=owned'])
                simulator.subprocess.Popen(['tool'])
        game.terminate.assert_called_once()
        tool.terminate.assert_not_called()
        self.assertEqual(row['released_before_start'], [42])
        self.assertIs(simulator.subprocess,old)

    def test_never_release_game_after_command(self):
        batch = SimpleNamespace()
        row = dict(runtime_closed=True,status='runtime_failed',run=None)
        game = Mock(pid=42)
        game.poll.return_value = None
        with patch('run_g4_ablation.Attempt',return_value=SimpleNamespace(issued=True)), \
             patch('run_g4_ablation.subprocess.Popen',return_value=game):
            with own_launch(batch, row):
                batch.TimedRuntime({})
                simulator.subprocess.Popen(['test','-game','-settings=owned'])
        game.terminate.assert_not_called()
        self.assertEqual(row['remaining_owned'], [42])
