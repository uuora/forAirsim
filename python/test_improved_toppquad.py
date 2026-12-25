"""Check unified G4 output selection without running the nonlinear solver."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import improved_toppquad as g4


def reference(confirm=10., p95=.16, duration=10., *, field=True):
    return dict(plan={}, duration_s=duration, checks=dict(passed=True),
                field=dict(accepted=field),
                predicted=dict(confirm_s=confirm, p95_m=p95, ordered=True,
                               end_passed=True, observed=True, limited_ticks=0,
                               reexit=False))


class ImprovedToppquadTests(TestCase):
    @patch.object(g4, "from_plan")
    @patch.object(g4, "terminal_gradient", return_value={"interval_gradient": [0., 2.]})
    def test_joint_search_applies_both_gradients_and_accepts_one_trajectory(self, terminal, _):
        candidates = [reference(8., .17), reference(8., .12, 10.1),
                      reference(8., .12, field=False), reference(9., .15)]
        log = []

        def trial(label, clock, *, weights, **options):
            self.assertGreater(weights[0], 0.)
            self.assertEqual(weights[1], 1.)
            self.assertEqual(options["total"], 10.)
            log.append(dict(label=label))
            return candidates[len(log) - 1]

        gradient = Mock(return_value={"interval_gradient": np.array([3., 0.])})
        planner = SimpleNamespace(path=object(), forecast=SimpleNamespace(gradient=gradient),
                                  trial=trial, log=log)
        result = g4._JointPlanning.search(planner, reference(), reference())
        self.assertIs(result, candidates[-1])
        self.assertEqual(terminal.call_count, 4)
        self.assertEqual(gradient.call_count, 4)
        self.assertTrue(all("rejected" in row for row in log[:3]))

    @patch.object(g4, "predict_settling")
    @patch.object(g4, "reference_checks")
    @patch.object(g4, "junctions")
    @patch.object(g4, "decode_route", return_value=SimpleNamespace(
        duration_s=10., segments=[], sample=lambda *_: np.zeros((2, 3))))
    @patch.object(g4, "original_retime_plan")
    @patch.object(g4, "_JointPlanning")
    def test_public_entry_falls_back_only_to_a_qualified_baseline(self, factory, *_):
        base = {}
        planner = factory.return_value
        planner.initial_reference.return_value = None
        planner.log = []
        planner.reforecast.return_value = reference()
        model = {"nominal_gravity_mps2": 9.81}
        result = g4.retime_plan(base, model, response=object())
        self.assertEqual(result["improved_toppquad"]["status"], "baseline_fallback")
        planner.reforecast.return_value = reference(field=False)
        with self.assertRaises(ValueError):
            g4.retime_plan(base, model, response=object())
