"""G4 terminal decisions and independent-flight accounting. No simulator."""
import unittest

import numpy as np

from accept_g4_delta import verdict
from check_g4_primary import ARMS, FINAL_RULES, dispatch
from trajectory_research.g4_braking import approach_peak, budgets, reject_reason
from verify_g4_ablation import paired
from verify_g4_braking import reuse


def sample(t=8., p95=.17, duration=8.3, **edits):
    pred = dict(ordered=True, end_passed=True, observed=True, limited_ticks=0,
                confirm_s=t, reexit=False, p95_m=p95)
    return dict(field=dict(accepted=True), predicted=dict(pred, **edits), duration_s=duration)


def fake_plan(index):
    return dict(plan=dict(route={}, timed_segments=[index], waypoint_times=[index]),
                preflight_status='ready')


class TestBraking(unittest.TestCase):
    def test_equal_budget(self):
        self.assertEqual(budgets(9.,10.,True), [9.])
        self.assertEqual(budgets(9.,9.03,False), [9.03])
        self.assertEqual(budgets(9.,9.10,False), [9.10,9.06])
        for value in (8., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                budgets(9.,value,False)

    def test_equal_time_not_more_reference(self):
        self.assertIsNone(reject_reason(sample(), sample(7.98)))
        self.assertTrue(reject_reason(sample(), sample(7.981)))
        self.assertTrue(reject_reason(sample(), sample(7.9, duration=8.31)))
        self.assertTrue(reject_reason(sample(), sample(7.9, duration=8.29)))

    def test_two_quality_guards(self):
        base = sample(8.5, .19, 8.7)
        prior = sample(8., .18)
        self.assertIsNone(reject_reason(prior, sample(7.96,.18,8.42), base))
        self.assertTrue(reject_reason(prior, sample(7.96,.19,8.42), base))
        self.assertTrue(reject_reason(prior, sample(7.96,.18,8.71), base))
        self.assertTrue(reject_reason(prior, sample(7.96,.18,8.42), sample(8.5,.17,8.7)))
        self.assertTrue(reject_reason(sample(8.,.20), sample(7.96,.197), sample(8.5,.20)))

    def test_reexit_and_sampling(self):
        for changes in (dict(reexit=True), dict(observed=False), dict(ordered=False),
                        dict(limited_ticks=1), dict(end_passed=False), dict(confirm_s=None)):
            self.assertTrue(reject_reason(sample(),sample(7.94,**changes)))
        bad = sample(7.94)
        bad['field']['accepted'] = False
        self.assertTrue(reject_reason(sample(),bad))

    def test_ignore_low_speed_ripple(self):
        class Curve:
            duration_s = 2.
            spec = {'small_field':dict(terminal_speed_mps=.50)}

            def sample(self, t, order):
                t = np.asarray(t)
                amp = np.where(t <= 1., 1., .02)
                x = amp*(np.sin(np.pi*t)**2 if order==1 else np.pi*np.sin(2.*np.pi*t))
                return np.stack((x,0.*x,0.*x), axis=-1)
        self.assertAlmostEqual(approach_peak(Curve())['time_s'], .5, places=6)

    def test_dedup_by_trajectory_not_arm(self):
        refs = dict(g2=fake_plan(0), ab=fake_plan(1), abc=fake_plan(1), pace=fake_plan(0))
        self.assertEqual(dispatch(refs, ARMS), (['g2','ab'],dict(abc='ab',pace='g2')))
        refs['abc']['preflight_status']='field_rejected'
        with self.assertRaises(ValueError):
            dispatch(refs, ARMS)

    def test_reuse_checks_identity(self):
        with self.assertRaises(ValueError):
            reuse(dict(plan_id='wrong',arm='ab'), 'abc', fake_plan(1))

    def test_cross_runner_comparison_prohibited(self):
        with self.assertRaises(ValueError):
            paired(dict(fingerprint='old'), dict(fingerprint='new'))

    def test_failure_not_removed(self):
        counts = {label:dict(passed=8) for label in ARMS}
        counts['ab'] = dict(passed=7,tracking_failed=1)
        comparisons = {'g2-ab':dict(equal=dict(n=7,p95_gain_pct=17.)),
                       'g2-pace':dict(quality=dict(n=5,confirm_gain_pct=3.28))}
        self.assertEqual(verdict(counts,comparisons,FINAL_RULES),
                         dict(accuracy=True,time=True,success=False))


if __name__=='__main__':
    unittest.main()
