"""Offline consistency and tamper checks on portable G4 evidence, without starting AirSim."""
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from check_g4_tables import LOCKED_HOLDOUT, check_table, read, read_rows, sha256
from check_g4_samples import Polynomial, percentile95, settling, weighted95
from check_g4_timeouts import check_timeouts
from g4_continuation_evidence import FAILED_KEY
from g4_route_evidence import host_timestamp, sensitivity, violations
from g4_settling_sensitivity import window
from report_g4_comparisons import section


DOCS = Path(__file__).resolve().parents[1]/"docs"/"TOPPQuad_20261221"


class ExportFixture(unittest.TestCase):
    stage = "pilot_v1"

    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)/self.stage
        shutil.copytree(DOCS/self.stage, self.folder)

    def modify(self, name, change):
        # Also update the file digest to exercise the semantic checks.
        path = self.folder/(name+".csv")
        rows = read_rows(path)
        change(rows)
        with path.open("w", newline="", encoding="utf-8-sig") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        info = self.folder/"summary.json"
        summary = read(info)
        if path.name in summary["export_sha256"]:
            summary["export_sha256"][path.name] = sha256(path)
            info.write_text(json.dumps(summary), encoding="utf-8")


class PortableEvidenceTests(ExportFixture):
    def test_pilot_and_recovered_campaign(self):
        self.assertEqual(check_table(self.folder)["passed"], 21)
        replay = check_table(DOCS/"replay")
        self.assertEqual((replay["runs"], replay["passed"], replay["pairs"]), (192, 182, 239))

    def test_locked_protocol(self):
        registration = DOCS/"preregistered.json"
        self.assertEqual(sha256(registration), LOCKED_HOLDOUT)
        note = read(registration)["notes"]
        self.assertEqual(sha256(DOCS/note["path"].replace("\\", "/").split("/")[-1]), note["sha256"])

    def test_confirmation_dwell(self):
        self.modify("runs", lambda rows: rows[0].update(set_s=rows[0]["confirm_s"]))
        with self.assertRaisesRegex(ValueError, "confirmation timing"):
            check_table(self.folder)

    def test_forged_attempt(self):
        self.modify("attempts", lambda rows: rows[0].update(run=rows[1]["run"]))
        with self.assertRaisesRegex(ValueError, "incorrect retry"):
            check_table(self.folder)

    def test_missing_landing(self):
        self.modify("attempts", lambda rows: rows[0].update(safe_landing="False"))
        with self.assertRaisesRegex(ValueError, "safe release"):
            check_table(self.folder)

    def test_missing_pair(self):
        self.modify("pairs", lambda rows: rows.pop())
        with self.assertRaisesRegex(ValueError, "Missing or repeated"):
            check_table(self.folder)

    def test_mixed_fingerprint(self):
        self.modify("runs", lambda rows: rows[0].update(condition="0"*64))
        with self.assertRaisesRegex(ValueError, "mixed conditions"):
            check_table(self.folder)

    def test_equal_time_broken(self):
        path = self.folder/"summary.json"
        data = read(path)
        refs = next(iter(data["routes"].values()))["references"]
        refs["precision"]["duration_s"] += .02
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "equal-time"):
            check_table(self.folder)

    def test_weighted_metric_change(self):
        self.modify("pairs", lambda rows: rows[0].update(arc_p95_reduction_pct=99.))
        with self.assertRaisesRegex(ValueError, "arc_p95_reduction_pct"):
            check_table(self.folder)

    def test_changed_acceptance(self):
        self.modify("pairs", lambda rows: rows[0].update(same_quality="True"))
        with self.assertRaisesRegex(ValueError, "Quality decision"):
            check_table(self.folder)

    def test_omission_range(self):
        self.assertIsNone(sensitivity([]))
        self.assertIsNone(sensitivity([1.])["omit_one_min"])
        stats = sensitivity([9., 1., 3.])
        self.assertEqual((stats["median"], stats["omit_one_min"], stats["omit_one_max"]), (3.,2.,6.))

    def test_reason_overlap_and_equality(self):
        r = lambda x: dict(p95_m=x, reexit="False")
        self.assertFalse(any(violations(r(.20), r(.20)).values()))
        self.assertEqual(sum(violations(r(.21), r(.19)).values()), 1)
        self.assertEqual(sum(violations(r(.21), r(.24)).values()), 3)

    def test_diagnostic_pairing(self):
        self.assertTrue(section(self.folder,supplements=True))
        self.modify("settling_events",lambda rows:rows.pop(0))
        path = self.folder/"settling_audit.json"
        data = read(path)
        data["events_sha256"] = sha256(self.folder/"settling_events.csv")
        path.write_text(json.dumps(data),encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"Missing or repeated event"):
            section(self.folder,supplements=True)

    def test_projection_file_cannot_change(self):
        path = self.folder/"tracking_diagnostics.csv"
        path.write_bytes(path.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError,"sample receipt"):
            section(self.folder,supplements=True)


class ContinuationTests(ExportFixture):
    stage = "attitude_development_combined_v1"

    @staticmethod
    def failed(rows):
        return next(row for row in rows if row["key"]==FAILED_KEY)

    def test_recorded_takeoff_failure(self):
        report = check_table(self.folder)
        self.assertEqual((report["runs"],report["requested"]),(270,270))
        self.assertEqual(read(self.folder/"summary.json")["reference_started"],269)
        row = self.failed(read_rows(self.folder/"timing.csv"))
        self.assertEqual((row["samples"],row["handoff_ms"],row["cleanup_sha256"]),("0","",""))

    def test_ground_check_cannot_replace_cleanup(self):
        self.modify("attempts",lambda rows:self.failed(rows).update(safe_landing="True"))
        with self.assertRaisesRegex(ValueError,"failed takeoff receipt"):
            check_table(self.folder)

    def test_another_missing_release_is_rejected(self):
        self.modify("attempts",lambda rows:rows[-1].update(runtime_closed="False"))
        with self.assertRaisesRegex(ValueError,"safe release"):
            check_table(self.folder)

    def test_invented_first_sample(self):
        self.modify("timing",lambda rows:self.failed(rows).update(handoff_ms="0"))
        with self.assertRaisesRegex(ValueError,"spurious handoff"):
            check_table(self.folder)

    def test_independent_ground_file_changed(self):
        path = self.folder/"recovery"/"independent_release.json"
        data = read(path)
        data["disarm_ack"] = True
        path.write_text(json.dumps(data),encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"changed independent_release"):
            check_table(self.folder)

    def test_changed_prefix_or_key(self):
        path = self.folder/"summary.json"
        data = read(path)
        data["recovery"]["stop"]["key"] = "3/random-4via-02/curvature"
        path.write_text(json.dumps(data),encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"changed failure"):
            check_table(self.folder)

    def test_fake_takeoff_cleanup(self):
        self.modify("timing",lambda rows:self.failed(rows).update(cleanup_sha256="a"*64))
        with self.assertRaisesRegex(ValueError,"failed takeoff timing"):
            check_table(self.folder)


class HoldoutEvidenceTests(ExportFixture):
    stage = "attitude_holdout_v1"

    def setUp(self):
        super().setUp()
        for name in ("preregistered.json","姿态模型与新航线验证设计.md"):
            shutil.copyfile(DOCS/name,self.folder.parent/name)

    def test_interrupted_dispatch_is_separate(self):
        report = check_table(self.folder)
        summary = read(self.folder/"summary.json")
        saved = read(self.folder/"interruption.json")
        self.assertEqual(report["runs"],270)
        self.assertEqual(len(saved["preserved_keys"]),204)
        self.assertEqual(len(saved["remaining_keys"]),66)
        self.assertEqual(summary["dispatch_interruption"]["dispatches_including_interruption"],
                         len(read_rows(self.folder/"attempts.csv"))+1)

    def test_rejected_timeout_separate_from_timely_samples(self):
        faults = check_timeouts(self.folder)
        self.assertEqual(len(faults),5)
        self.assertEqual(sum(f["stage"]=="observation" for f in faults),1)
        for f in faults:
            self.assertLessEqual(f["max_accepted_gap_ms"],100.)
            self.assertGreater(f["fault_gap_ms"],100.)

    def test_changed_last_accepted_timestamp(self):
        file = next((self.folder/"timeouts").glob("*_timestamps.json"))
        stamps = read(file)
        stamps[-1] -= 1000
        file.write_text(json.dumps(stamps),encoding="ascii")
        with self.assertRaisesRegex(ValueError,"Timeout gap"):
            check_timeouts(self.folder)

    def test_changed_timeout_receipt(self):
        file = next(f for f in (self.folder/"timeouts").glob("*.json") if not f.stem.endswith("_timestamps"))
        file.write_bytes(file.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError,"Changed timeout receipt"):
            check_timeouts(self.folder)

    def test_missing_interrupted_dispatch_rejected(self):
        path = self.folder/"summary.json"
        data = read(path)
        del data["dispatch_interruption"]
        path.write_text(json.dumps(data),encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"Missing interrupted"):
            check_table(self.folder)

    def test_no_invented_landing(self):
        path = self.folder/"interruption.json"
        data = read(path)
        data["landing_verified"] = True
        path.write_text(json.dumps(data),encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"holdout interruption receipt"):
            check_table(self.folder)

    def test_rejected_boundary_sample_is_preserved(self):
        path = next((self.folder/"boundary").glob("*.json"))
        data = read(path)
        data["position_zup_m"][0]=8.
        path.write_text(json.dumps(data),encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"rejected sample"):
            check_table(self.folder)

    def test_boundary_cannot_be_other(self):
        self.modify("timing", lambda rows:next(r for r in rows if r["stage"]=="boundary").update(stage="other"))
        with self.assertRaisesRegex(ValueError,"fault classification"):
            check_table(self.folder)


class IndependentSampleTests(unittest.TestCase):
    def test_windows_timestamp(self):
        self.assertEqual(host_timestamp("2026-12-21T06:40:28.2819188Z"),
                         host_timestamp("2026-12-21T14:40:28.281918+08:00"))

    def test_diagnostic_keeps_incomplete_hold_missing(self):
        stamps = [i*100_000_000 for i in range(16)]
        distances = [.18]*16
        speed = [.28]*16
        speed[6] = .46
        self.assertEqual(window(stamps, distances, speed, 0, .2, .4, 500_000_000), (.5,True))
        self.assertEqual(window(stamps, distances, speed, 0, .2, .4, 1_000_000_000), (None,None))
        self.assertEqual(window(stamps, distances, speed, 0, .15, .3, 500_000_000), (None,None))
        self.assertEqual(window(stamps, distances, speed, 0, .25, .5, 1_000_000_000), (1.,False))

    def test_dwell_restarts_and_observation_counts_reexit(self):
        ticks = [i*100000000 for i in range(16)]
        valid = [True]*16
        valid[5] = valid[13] = False
        self.assertEqual(settling(ticks, valid, 1), (1,6,11,13))

    def test_just_before_hold_is_insufficient(self):
        ticks = [0,100000000,200000000,300000000,400000000,499999999]
        with self.assertRaisesRegex(ValueError, "500 ms"):
            settling(ticks, [True]*6, 0)

    def test_percentile_interpolates(self):
        self.assertAlmostEqual(percentile95([10., 0.]), 9.5)
        self.assertEqual(percentile95([2.]), 2.)

    def test_weights_include_exact_threshold_and_ignore_zero(self):
        self.assertEqual(weighted95([10.,1.,31.],[5.,95.,0.]),1.)
        self.assertEqual(weighted95([10.,1.,31.],[6.,94.,0.]),10.)
        for values in ([0.,0.],[-1.,2.],[1.],[float("nan"),0.]):
            with self.assertRaisesRegex(ValueError,"weights"):
                weighted95([0.,1.],values)

    def test_piecewise_polynomial_uses_normalized_time(self):
        curve = Polynomial(dict(timed_segments=[
            dict(duration_s=2.,coefficients=[[0.,0.,0.],[2.,0.,0.],[0.,4.,0.]]),
            dict(duration_s=3.,coefficients=[[2.,4.,0.],[0.,3.,3.]])],
            waypoint_times=[dict(point=[2.,4.,0.],arrival_time_s=2.)]))
        self.assertEqual(curve.sample(1.), ((1.,1.,0.),(1.,2.,0.)))
        self.assertEqual(curve.sample(2.), ((2.,4.,0.),(0.,1.,1.)))
        self.assertEqual(curve.sample(5.), ((2.,7.,3.),(0.,1.,1.)))


if __name__ == "__main__":
    unittest.main()
