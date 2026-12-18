"""Analytic fixtures and optional SmallField integration checks for joint retiming."""
import os
from pathlib import Path
import unittest

import numpy as np

from run_g4_joint import BATCH, PILOT_METHOD, QUALITY, check_route, holdout_routes, read_json
from trajectory_research.g4_dynamics import multiply, witness
from trajectory_research.g4_junctions import Junction, junctions, unit_rate
from trajectory_research.g4_solver import JointClock
from dual_target_control.route_curve import decode_route
from verify_g4_joint import pair


def fixture(e=(1., 0., 0.), k=(0., 1., 0.), jump=(0., 0., 1.)):
    return Junction(1., np.array(e), np.array(k), np.array(jump), 9.81, 1.6, 1.5)


class JunctionTests(unittest.TestCase):
    def test_degenerate_curve(self):
        with self.assertRaises(ValueError):
            fixture(e=(0., 0., 0.))

    def test_tangent_jump_can_cancel(self):
        join = fixture(jump=(2., 0., 0.))
        self.assertAlmostEqual(join.lower(1.), 0.)
        self.assertEqual(join.allowed(0.), [[0., join.limit()]])

    def test_vertical_projection(self):
        join = fixture(e=(0., 0., 1.), k=(0., 0., 0.), jump=(0., 1., 0.))
        self.assertAlmostEqual(join.lower(1.), 1./(9.81+1.5))
        self.assertEqual(join.allowed(0.), [])
        self.assertAlmostEqual(join.allowed(1./11.31)[0][1], 1.)

    def test_unreachable_speed(self):
        with self.assertRaises(ValueError):
            fixture().lower(1.5)
        with self.assertRaises(ValueError):
            fixture().allowed(-.1)

    def test_strict_root(self):
        join = fixture(jump=(0., 1., 9.81))
        intervals = join.allowed(0.)
        self.assertEqual(len(intervals), 1)
        np.testing.assert_allclose(intervals[0], [1., 1.], atol=1e-9, rtol=0.)

    def test_rank_drop(self):
        join = fixture(e=(0., 0., 2.), k=(0., 0., 0.), jump=(0., 0., .1))
        self.assertEqual(join.allowed(0.), [[0., 1.6]])

    def test_projection_finite_difference(self):
        a, jerk = np.array([.1, .3, -.7]), np.array([1., .2, .3])
        def normal(t):
            f = a + jerk*t + [0., 0., 9.81]
            return f/np.linalg.norm(f)
        numeric = (normal(1e-5)-normal(-1e-5))/2e-5
        np.testing.assert_allclose(unit_rate(a, jerk, 9.81), numeric, atol=1e-9, rtol=0.)

    def test_branch_membership(self):
        rng = np.random.default_rng(38)
        for _ in range(16):
            j = fixture(*rng.normal(size=(3, 3)))
            eps = .006
            intervals = j.allowed(eps)
            for v in np.linspace(.001, j.limit(), 81):
                if abs(j.lower(v)-eps) > 1e-8:
                    self.assertEqual(any(lo-1e-9 <= v <= hi+1e-9 for lo,hi in intervals),
                                     j.lower(v) < eps)

    @unittest.skipUnless((BATCH/"random-5via-06/plans.json").exists(), "Needs historical PH geometry")
    def test_disconnected_example(self):
        base = read_json(BATCH/"random-5via-06/plans.json")[PILOT_METHOD]["baseline"]["plan"]
        j = junctions(decode_route(base), 9.806650161743164)[3]
        np.testing.assert_allclose(j.allowed(.001), [[0., .8613], [1.4227, 1.5873]], atol=.0001, rtol=0.)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.model = dict(mass_kg=1., nominal_gravity_mps2=9.81, inertia_diag_kgm2=[.01,.01,.02],
                          max_thrust_per_rotor_n=6., thrust_allocation_flu=[
                              [1.,1.,1.,1.], [-.16,.16,.16,-.16], [-.16,.16,-.16,.16],
                              [-.013,-.013,.013,.013]])

    def test_zero_demand_hover(self):
        data = witness(np.zeros((100,3)), .11, self.model)
        self.assertTrue(data["passed"])
        np.testing.assert_allclose(data["rotor_n"], 9.81/4.)

    def test_no_thrust_clipping(self):
        self.model["max_thrust_per_rotor_n"] = 2.4
        self.assertFalse(witness(np.zeros((100,3)), .15, self.model)["passed"])

    def test_endpoint_failure(self):
        values = np.zeros((100,3))
        values[-2, 0] = .1
        data = witness(values, .1, self.model)
        self.assertFalse(data["passed"])
        self.assertGreater(data["signed_excess"]["dw_final"], 0.)

    def test_rotation_noncommuting(self):
        a = np.array([[0., 1., 0., 0.]])
        b = np.array([[0., 0., 1., 0.]])
        np.testing.assert_allclose(multiply(a,b), [[0.,0.,0.,1.]])
        np.testing.assert_allclose(multiply(a,b), -multiply(b,a))

    def test_nonmonotone_clock(self):
        with self.assertRaises(ValueError):
            JointClock(np.array([0.,1.,2.]), np.array([1.,1.]), (8.,8.)).spline()

    def test_holdout_freeze(self):
        catalog = holdout_routes()
        self.assertEqual(catalog, holdout_routes())
        self.assertEqual(len(catalog), 9)
        self.assertEqual(sorted(len(x["waypoints"]) for x in catalog.values()), [4]*3+[5]*3+[6]*3)

    def test_quality_separate_from_time(self):
        data = dict(condition="one", p95_m=.1, confirm_s=10., reexit=False, duration_s=10.,
                    command_to_confirm_wall_s=15., fallback=None)
        result = pair("route", 1, "b", "bc", data, dict(data, p95_m=.106, confirm_s=9.), QUALITY)
        self.assertFalse(result["same_quality"])
        self.assertAlmostEqual(result["earlier_pct"], 10.)
        with self.assertRaises(ValueError):
            pair("route", 1, "b", "bc", data, dict(data, condition="other"), QUALITY)

    @unittest.skipUnless(os.environ.get("G4_DESIGN"), "Provide a frozen G4 design to verify")
    def test_frozen_design(self):
        study = read_json(Path(os.environ["G4_DESIGN"]))
        ready = [row for row in study["routes"].values() if row["status"] == "ready"]
        self.assertTrue(ready)
        for row in ready:
            check_route(row)


if __name__ == "__main__":
    unittest.main()
