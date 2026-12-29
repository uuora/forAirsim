"""Check unified G4 output selection without running the nonlinear solver."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import improved_toppquad as g4
from trajectory_research import refined_plan


def reference(confirm=10., p95=.16, duration=10., *, field=True):
    return dict(plan={}, duration_s=duration, checks=dict(passed=True),
                field=dict(accepted=field),
                predicted=dict(confirm_s=confirm, p95_m=p95, ordered=True,
                               end_passed=True, observed=True, limited_ticks=0,
                               reexit=False))


class ImprovedToppquadTests(TestCase):
    @patch.object(refined_plan, "check_refined_dynamics", return_value=dict(passed=True, times_s=[]))
    @patch.object(refined_plan, "audit_jumps", return_value=dict(max_pva_jump=[0.], max_jump_rad_s=0.))
    @patch.object(refined_plan, "check_pieces")
    def test_speed_shape_is_diagnostic_but_rotor_screen_is_required(self, pieces, *_):
        edge = dict.fromkeys(refined_plan.EDGE_LIMITS, 0.)
        edge["speed_variation_against_motion_mps"] = .09
        pieces.return_value = dict(launch=edge, approach=edge, time_domain_rotors=dict(passed=True))
        args = (object(), object(), {"nominal_gravity_mps2": 9.81}, object())
        with self.assertRaisesRegex(ValueError, "speed_variation_against_motion"):
            refined_plan.refined_witness(*args)
        witness = refined_plan.refined_witness(*args, edge_limits={})
        self.assertEqual(witness["refinement"]["launch"]["speed_variation_against_motion_mps"], .09)
        pieces.return_value["time_domain_rotors"]["passed"] = False
        with self.assertRaises(g4.RotorScreenError):
            refined_plan.refined_witness(*args, edge_limits={})

    @patch.object(g4, "stretch", return_value="longer")
    def test_rotor_violation_repairs_the_g4_clock(self, stretch):
        clock = SimpleNamespace(intervals=np.array([4., 6.]))
        candidate = reference(duration=10.5)
        export = Mock(side_effect=[g4.RotorScreenError("rotor limit"), candidate])
        planner = SimpleNamespace(_export_candidate=export, log=[{}])
        result = g4._JointPlanning.reference(planner, "joint", clock)
        self.assertIs(result, candidate)
        stretch.assert_called_once_with(clock, 10.5)
        self.assertEqual(planner.log[0]["rotor_time_scale"], 1.05)

    @patch.object(g4, "from_plan")
    @patch.object(g4, "terminal_gradient", return_value={"interval_gradient": [0., 2.]})
    def test_joint_search_applies_both_gradients_and_accepts_one_trajectory(self, terminal, _):
        candidates = [reference(11., .23), reference(11., .22, 12.),
                      reference(8., .12, field=False), reference(12., .15)]
        log = []

        def trial(label, clock, *, weights, **options):
            self.assertGreater(weights[0], 0.)
            self.assertGreater(weights[1], 0.)
            self.assertNotIn("total", options)
            log.append(dict(label=label))
            return candidates[len(log) - 1]

        gradient = Mock(return_value={"interval_gradient": np.array([3., 0.])})
        planner = SimpleNamespace(path=object(), forecast=SimpleNamespace(gradient=gradient),
                                  trial=trial, log=log)
        result = g4._JointPlanning.search(planner, reference(confirm=11., p95=.25))
        self.assertEqual(result["predicted"], candidates[0]["predicted"])
        self.assertEqual(result["selected_clock"], "joint_1")
        self.assertEqual(terminal.call_count, 4)
        self.assertEqual(gradient.call_count, 4)
        self.assertIn("rejected", log[2])

    @patch.object(g4, "from_plan")
    @patch.object(g4, "terminal_gradient", return_value={"interval_gradient": [1., 2.]})
    def test_error_direction_is_secondary_and_slower_candidates_do_not_replace_seed(self, *_):
        initial = reference(confirm=10.)
        trial = Mock(return_value=reference(confirm=12., p95=.01))
        planner = SimpleNamespace(
            path=object(), forecast=SimpleNamespace(gradient=Mock(
                return_value=dict(interval_gradient=[1., 1.]))), trial=trial, log=[])
        result = g4._JointPlanning.search(planner, initial)
        self.assertEqual(result["selected_clock"], "initial_clock")
        self.assertEqual(result["predicted"], initial["predicted"])
        weights = trial.call_args.kwargs["weights"]
        primary = .65 * np.ones(2) + .35 * np.array([.5, 1.])
        self.assertAlmostEqual(np.dot(weights-primary, primary), 0.)
        self.assertGreater(np.linalg.norm(weights-primary), 0.)

    @patch.object(g4, "from_plan", return_value=SimpleNamespace(intervals=np.array([4., 6.])))
    @patch.object(g4, "terminal_gradient", side_effect=ValueError("No stable crossing"))
    def test_search_continues_when_settling_event_has_no_local_derivative(self, *_):
        initial = reference()
        faster = reference(confirm=9., p95=.25)
        trial = Mock(return_value=faster)
        planner = SimpleNamespace(
            path=object(), forecast=SimpleNamespace(gradient=Mock(
                return_value=dict(interval_gradient=[0., 1.]))), trial=trial, log=[])
        result = g4._JointPlanning.search(planner, initial)
        self.assertEqual(result["selected_clock"], "joint_1")
        self.assertEqual(result["predicted"], faster["predicted"])
        self.assertAlmostEqual(np.mean(trial.call_args.kwargs["weights"]), 1.)
        self.assertTrue(all("clock_gradient_reason" in row for row in planner.log))

    @patch.object(g4, "predict_settling")
    @patch.object(g4, "reference_checks")
    @patch.object(g4, "junctions")
    @patch.object(g4, "decode_route", return_value=SimpleNamespace(
        duration_s=10., segments=[], sample=lambda *_: np.zeros((2, 3))))
    @patch.object(g4, "original_retime_plan")
    @patch.object(g4, "_JointPlanning")
    def test_public_entry_reports_no_solution_even_if_baseline_qualifies(self, factory, *_):
        base = {}
        planner = factory.return_value
        planner.initial_reference.return_value = None
        planner.log = []
        planner.reforecast.return_value = reference()
        model = {"nominal_gravity_mps2": 9.81}
        with self.assertRaises(g4.NoJointSolution):
            g4.retime_plan(base, model, response=object())
