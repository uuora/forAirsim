"""Offline tests of face distances, conservative screening and censoring."""
from io import BytesIO
import json
import unittest
from zipfile import ZipFile

from diagnose_g4_field import from_samples, summarize
from trajectory_research.g4_field_guard import clearances, field_guard, reserve_from_development


class FieldEvidenceTests(unittest.TestCase):
    def test_archive_extrema_round_trip_through_json(self):
        key = "1/sample/g2"
        with ZipFile(BytesIO(),"w") as archive:
            archive.writestr("states/"+key+".csv","px,py,pz\n1,5,0.5\n4,2,1.5\n")
            samples = {key:from_samples(archive,key)}
        self.assertEqual(samples[key],[1.,2.,.5,4.,3.,1.])
        self.assertEqual(samples,json.loads(json.dumps(samples)))

    def test_bounds(self):
        self.assertEqual(clearances((1.,2.,.5),(4.,5.,1.5)),(1.,2.,.5,4.,3.,1.))
        self.assertTrue(field_guard(clearances((0.,0.,0.),(8.,8.,2.5)))["accepted"])
        edge = clearances((1.,2.,.5),(8.+.5e-9,5.,1.5))
        self.assertTrue(field_guard(edge)["accepted"])
        self.assertFalse(field_guard(edge,.001)["accepted"])

    def test_all_six_faces(self):
        for i,face in enumerate(("x_min","y_min","z_min","x_max","y_max","z_max")):
            low,high = [1.,1.,1.],[7.,7.,2.]
            if i<3:
                low[i] = -.001
            else:
                high[i-3] += (.501 if i==5 else 1.001)
            result = field_guard(clearances(low,high))
            self.assertFalse(result["accepted"])
            self.assertEqual(result["face"],face)
            self.assertAlmostEqual(result["minimum_m"],-.001)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            clearances([1.]*3,[0.]*3)
        with self.assertRaises(ValueError):
            field_guard([float("nan")]*6)
        with self.assertRaises(ValueError):
            field_guard([1.]*6,-.1)
        with self.assertRaises(ValueError):
            reserve_from_development([])

    def test_worst_overestimate_is_not_absolute(self):
        self.assertAlmostEqual(reserve_from_development([([.1]*6,[.2]*6)]),0.)
        self.assertAlmostEqual(reserve_from_development([
            ([.1]*6,[.2]*6),([.2,.3,.4,.5,.6,.7],[.3,.4,.5,.6,.57,.7])]),.03)

    def test_unresolved_does_not_become_false_alarm_or_true_negative(self):
        def record(outcome, margin):
            return dict(geometry=[.1]*6,predicted=[margin]*6,outcome=outcome,
                        received=[.02]*6 if outcome=="completed" else None,
                        event=dict(guard=dict(face="x_max",minimum_m=-.0005)) if outcome=="boundary" else None)
        records = {"1/sample/g2":record("boundary",-.01),"2/sample/g2":record("unknown",-.01),
                   "1/sample/g0":record("completed",.01),"2/sample/g0":record("boundary",.01)}
        rows,summary = summarize(records,.02)
        self.assertIsNone(rows[0]["measured_m"])
        self.assertEqual(rows[0]["tripped_frame_m"],-.0005)
        self.assertIsNone(rows[1]["tripped_frame_m"])
        strict = summary["screens"]["with_reserve_flag"]
        plain = summary["screens"]["forecast_flag"]
        self.assertEqual((strict["caught"],strict["flagged_completed"],strict["unresolved_flags"]),(2,1,1))
        self.assertEqual((plain["caught"],plain["missed"],plain["unresolved_flags"]),(1,1,1))
        self.assertEqual((strict["flagged_routes"],strict["flagged_route_methods"]),(1,2))


if __name__ == "__main__":
    unittest.main()
