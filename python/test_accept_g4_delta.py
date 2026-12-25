"""Fast, offline regression tests for the matched G4 acceptance decision."""
from unittest import TestCase

from accept_g4_delta import FINAL_RULES, compare, verdict


def sample(arm, **values):
    base = dict(route='route', arm=arm, origin='new', status='passed', fingerprint='common',
                plan_id=arm, fallback=None, duration_s=10., p95_m=.18, confirm_s=10.,
                departure_s=.5, reexit=False, jump_rad_s=None, peak_m=.2, rmse_m=.14,
                worst_waypoint_min_m=.1, command_to_confirm_wall_s=12.)
    return dict(base, **values)


class AcceptanceTests(TestCase):
    def test_ineligible_baseline_excluded_even_when_pace_is_better(self):
        groups, rows = compare([sample('g2', p95_m=.200713), sample('pace', confirm_s=9.5)])
        self.assertEqual(groups['g2-pace']['all']['n'], 1)
        self.assertEqual(groups['g2-pace']['quality']['n'], 0)
        self.assertFalse(rows[0]['quality'])

    def test_relative_and_absolute_limits_inclusive(self):
        for a, b, ok in ((.18, .18*1.05, True), (.18, .19, False), (.2, .2, True)):
            with self.subTest(a=a,b=b):
                _, rows = compare([sample('g2', p95_m=a), sample('pace', p95_m=b)])
                self.assertEqual(rows[0]['quality'], ok)

    def test_fallback_contributes_zero_without_an_independent_plan(self):
        rows = [sample('g2'), sample('pace', origin='reused_g2', plan_id='g2', fallback='g2')]
        groups, _ = compare(rows)
        group = groups['g2-pace']
        self.assertEqual(group['reused'], 1)
        self.assertEqual(group['changed']['n'], 0)
        self.assertEqual(group['quality']['confirm_gain_pct'], 0.)

    def test_do_not_round_up_or_ignore_failed_routes(self):
        rows = [sample('g2'), sample('ab', p95_m=.14), sample('pace', confirm_s=9.70555),
                sample('ab', route='other', status='tracking_failed'), sample('g2', route='other')]
        groups, _ = compare(rows)
        counts = {k:dict(passed=n) for k,n in (('g2',2),('ab',1),('abc',1),('pace',2))}
        self.assertEqual(groups['g2-ab']['equal']['n'], 1)
        self.assertEqual(verdict(counts,groups,FINAL_RULES),dict(accuracy=True,time=False,success=False))

    def test_incompatible_flight_conditions_rejected(self):
        with self.assertRaisesRegex(ValueError,'Incompatible'):
            compare([sample('g2'),sample('ab',fingerprint='different')])

    def test_nonequal_duration_cannot_count_as_accuracy(self):
        groups, _ = compare([sample('g2'),sample('ab',duration_s=11.,p95_m=.1)])
        self.assertEqual(groups['g2-ab']['equal']['n'], 0)
