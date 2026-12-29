"""Offline checks of the three-arm dispatch and prediction statistics."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import run_g4_small_field_360 as campaign
import summarize_g4_speed20_offline as summary
from trajectory_research import speed_reserve as guard


class CommonChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.routes, cls.model = campaign.inputs(campaign.batch_module())
        name, route = next(iter(cls.routes.items()))
        rules = campaign.configuration([*route["waypoints"], route["goal"]])["small_field"]
        cls.base = next(iter(campaign.build_plans(rules, name, route["seed"]).values()))

    def test_three_arms_share_the_same_screen_including_the_last_forecast_state(self):
        target = guard.TARGET_MPS
        frozen = dict(self.base, speed_reserve=dict(wall_s=0., scale=1., worst_mps=target,
                      history=[dict(peaks_mps={"21":target})]))
        with (patch.object(campaign, "retime_plan", return_value=self.base),
              patch.object(campaign, "clean_retime_plan", return_value=frozen) as clean,
              patch.object(campaign, "apply_speed_reserve", return_value=frozen),
              patch.object(campaign, "AttitudeForecast") as forecast):
            for peak, expected in ((target, "ready"), (target+.000001, "preflight_failed"),
                                   (np.nan, "preflight_failed")):
                state = np.zeros((4, 28))
                state[:, :3] = [6., 6., -1.5]
                state[-1, 5] = peak
                forecast.return_value.predict.return_value = ({}, state, None)
                for arm in campaign.ARMS:
                    ref = campaign.plan_reference(self.base, arm, self.model, None)
                    self.assertEqual(ref["status"], expected)
            self.assertEqual(clean.call_count, 3)
            with self.assertRaises(ValueError):
                campaign.plan_reference(self.base, "unknown", self.model, None)

    def test_reserve_rechecks_worst_interval_with_unchanged_path(self):
        original = campaign.decode_route(self.base)

        def scaled(factor):
            return guard.export_scaled(self.base, self.base, factor)

        def forecast(curve, **options):
            state = np.zeros((10, 28))
            state[-1, 4] = 1.595 if curve.duration_s <= original.duration_s else 1.55
            return {}, state, None

        with patch.object(guard, "AttitudeForecast") as predictor:
            predictor.return_value.predict.side_effect = forecast
            plan = guard.apply_speed_reserve(self.base, None, None, scaled, nominal=1.56)
        self.assertEqual(predictor.return_value.predict.call_count, 5)
        self.assertNotIn("speed_reserve", self.base)
        ratio = plan["speed_reserve"]["scale"]
        self.assertAlmostEqual(ratio, 1.595/guard.TARGET_MPS)
        self.assertEqual(plan["speed_reserve"]["worst_mps"], 1.55)
        t = np.linspace(0., original.duration_s, 1001)
        curve = campaign.decode_route(plan)
        for order in range(3):
            np.testing.assert_allclose(original.sample(t, order)/ratio**order,
                                       curve.sample(t*ratio, order), atol=1e-9, rtol=0.)
        for a, b in zip(self.base["waypoint_times"], plan["waypoint_times"]):
            self.assertEqual(a["point"], b["point"])
            self.assertAlmostEqual(a["arrival_time_s"]*ratio, b["arrival_time_s"])
            self.assertAlmostEqual(a["reference_speed_mps"]/ratio, b["reference_speed_mps"])

    def test_unresponsive_model_refuses_export_after_bounded_repairs(self):
        with patch.object(guard, "AttitudeForecast") as predictor:
            predictor.return_value.predict.return_value = ({}, np.ones((2, 28)), None)
            with self.assertRaises(guard.SpeedPreflightError) as ctx:
                guard.apply_speed_reserve(self.base, None, None,
                    lambda scale: guard.export_scaled(self.base, self.base, scale))
        self.assertEqual(len(ctx.exception.history), guard.MAX_STRETCHES+1)

    def test_preserve_full_denominator_and_do_not_pair_empty_fingerprints(self):
        with tempfile.TemporaryDirectory() as folder:
            name = next(iter(self.routes))
            method = next(iter(campaign.METHODS))
            book = {"results": {f"{name}/{method}/{arm}": dict(status="passed")
                                for arm in campaign.ARMS}}
            campaign.report(Path(folder), campaign.batch_module(), self.routes, book)
            result = json.loads((Path(folder) / "completion.json").read_bytes())
            self.assertEqual(result["statuses"], {"passed": 3, "pending": 357})
            self.assertEqual(result["comparison"][-1]["toppquad_pairs"], 0)
            self.assertEqual(result["comparison"][-1]["baseline_planned"], 120)


class PredictionChecks(unittest.TestCase):
    @staticmethod
    def item(arm="g4", duration=10., confirm=9.6, **kwargs):
        return summary.flatten(dict(
            route="test", method="test", arm=arm, status="ready", checks={"passed": True},
            forecast_peak_speed_mps=1.5, predicted=dict(
                confirm_s=confirm, end_index=477, observed=True, ordered=True,
                reexit=False, end_passed=True, limited_ticks=0, p95_m=.18, rmse_m=.13),
            **({"reference_duration_s": duration} if arm == "g4" else {"duration_s": duration}),
            **kwargs))

    def test_no_pair_with_invalid_forecast(self):
        other = self.item("toppquad")
        for confirm in (None, -1., np.inf, np.nan):
            item = self.item(confirm=confirm)
            pair = summary.compare(item, other, "toppquad")
            self.assertFalse(pair["valid"])
            self.assertIsNone(pair["task_delta_s"])
            self.assertEqual(summary.summarize_pairs([pair])["ready_pairs"], 0)
        self.assertFalse(summary.compare(self.item(geometry_sha256="abc"), other, "toppquad")["valid"])

    def test_timing_and_error_are_independent(self):
        a, b = self.item(), self.item("toppquad", confirm=10.5)
        a["p95_m"] = None
        pair = summary.compare(a, b, "toppquad")
        self.assertTrue(pair["valid"])
        self.assertAlmostEqual(pair["task_delta_s"], -.5)
        self.assertAlmostEqual(pair["sampled_task_delta_s"], 477*.021-10.5)
        self.assertEqual(summary.summarize_pairs([pair])["p95"]["n"], 0)
        self.assertGreater(pair["task_gain_pct"], 0)
