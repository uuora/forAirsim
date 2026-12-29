"""Protocol 20 speed checks without opening an AirSim connection."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from audit_small_field import speed_audit
from dual_target_control.small_field import flight_metrics, phase_speed_peaks, valid_speed_policy
from dual_target_control.small_field_live import SmallFieldRuntime
from fast_panel import configuration
from trajectory_research.baselines import build_plans
from trajectory_research.g4_guarded_planning import forecast_speed


class SpeedTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        rt = self.rt = SmallFieldRuntime.__new__(SmallFieldRuntime)
        rt.config = configuration([[9.372,9.2,3.785],[9.13,6.773,3.127],[5.024,6.952,2.907]])
        rt.cfg = SimpleNamespace(max_speed=1.2, max_acceleration=6.)
        rt._run_dir = self.folder
        rt._failure = rt._speed_fault = None
        rt.live_previous_stamp = 1
        q = SimpleNamespace(x_val=0., y_val=0., z_val=0., w_val=1.)
        rt._last_state = SimpleNamespace(timestamp=2, kinematics_estimated=SimpleNamespace(orientation=q))

    def test_exact_limit_allowed_but_vector_magnitude_is_checked(self):
        p = np.asarray([6.,6.,1.5])
        self.rt._tracking_sample(p,np.array([1.6,0,0]),0.,2,.02)
        with self.assertRaisesRegex(RuntimeError,'实测速度'):
            self.rt._tracking_sample(p,np.array([1.,1.,1.]),0.,3,.02)
        self.assertEqual(json.loads((self.folder/'tracking_fault.json').read_bytes())['sim_timestamp_ns'],3)

    def test_no_silent_default_for_malformed_limits_or_forecast(self):
        for value in (None, {}, {"reference_speed_mps": 1.25}, dict(self.rt.rules, command_limits={}),
                      dict(self.rt.rules, reference_speed_mps=True)):
            self.assertFalse(valid_speed_policy(value))
        rules = self.rt.rules
        for state in (None, np.empty((0, 6)), np.ones((2, 5)), np.full((2, 6), np.nan)):
            with self.assertRaises(ValueError):
                forecast_speed(state, rules)
        state = np.zeros((2, 28))
        state[1, 3:6] = [1., 1., 1.]
        self.assertAlmostEqual(forecast_speed(state, rules), 3**.5)
        self.assertIsNone(phase_speed_peaks({"f": [[0., 1.], [1., 2., 3.]]})["f"])

    def test_duplicate_read_cannot_hide_overspeed(self):
        with self.assertRaisesRegex(RuntimeError,'实测速度'):
            self.rt._tracking_sample(np.array([6.,6.,1.5]),np.array([0.,0.,-1.600001]),0.,1,0.)

    def test_overspeed_before_tracking(self):
        for self.rt._speed_phase in ('takeoff','preparation'):
            self.rt._speed_fault = None
            with self.assertRaisesRegex(RuntimeError,'实测速度'):
                self.rt._check_phase_speed([0.,0.,1.61])
            self.assertTrue((self.folder/'speed_fault.json').exists())

    def test_descent_records_failure_without_interrupting_landing(self):
        self.rt._speed_phase = 'landing'
        self.rt._check_phase_speed([0.,0.,-1.61])
        self.assertIn('landing', self.rt._failure)
        self.assertEqual(self.rt._speed_fault['speed_mps'],1.61)

    def test_legacy_and_relaxed_configs_rejected(self):
        p = {'route': {'small_field':dict(self.rt.rules)}}
        self.rt._validate_speed_policy(p)
        del p['route']['small_field']['measured_speed_limit_mps']
        with self.assertRaises(ValueError):
            self.rt._validate_speed_policy(p)
        self.rt.rules['measured_speed_limit_mps'] = 1.7
        with self.assertRaises(ValueError):
            self.rt._validate_speed_policy({'route':{'small_field':self.rt.rules}})

    def test_all_phases_required(self):
        states = [dict(velocity_zup_mps=[0.,1.6,0.])]
        for stage in ['takeoff','preparation','landing']:
            self.assertFalse(speed_audit(self.folder,states)['passed'])
            rows = [dict(velocity=[0,0,.6])]
            (self.folder/(stage+'.json')).write_text(json.dumps(
                dict(samples=rows) if stage=='preparation' else rows))
        self.assertTrue(speed_audit(self.folder,states)['passed'])
        self.assertFalse(speed_audit(self.folder,states,dict(velocity_zup_mps=[1.2,1.2,0]))['passed'])
        (self.folder/'landing.json').write_text('[{"velocity":[0,0,-1.7]}]')
        self.assertFalse(speed_audit(self.folder,states)['passed'])

    def test_phase_telemetry_uses_existing_sample_and_audits_uncommanded_read(self):
        states = [dict(velocity_zup_mps=[0., 1.6, 0.])]
        kin = self.rt._last_state.kinematics_estimated
        kin.linear_acceleration = SimpleNamespace(x_val=1., y_val=2., z_val=3.)
        kin.angular_velocity = SimpleNamespace(x_val=4., y_val=5., z_val=6.)
        motion = self.rt._phase_motion = {k: [] for k in ("takeoff", "preparation", "landing")}
        for stage in motion:
            self.rt._speed_phase = stage
            self.rt._record_phase_motion(np.zeros(3), np.array([0., 0., .6]), 0.)
            rows = [dict(velocity=[0., 0., .6])]
            (self.folder / (stage+'.json')).write_text(json.dumps(
                dict(samples=rows) if stage == "preparation" else rows))
        row = motion["preparation"][0]
        self.assertEqual(row["sim_timestamp_ns"], 2)
        self.assertEqual(row["acceleration_zup_mps2"], [1., 2., -3.])
        self.assertEqual(row["angular_velocity_body"], [4., 5., 6.])
        self.assertEqual(row["tilt_deg"], 0.)
        path = self.folder / "phase_motion.json"
        path.write_text(json.dumps(motion))
        self.assertTrue(speed_audit(self.folder, states)["passed"])
        motion["preparation"].append(dict(row, velocity_zup_mps=[0., 0., 1.61]))
        path.write_text(json.dumps(motion))
        audit = speed_audit(self.folder, states)
        self.assertFalse(audit["passed"])
        self.assertEqual(audit["peaks_mps"]["preparation"], 1.61)
        motion["preparation"] = []
        path.write_text(json.dumps(motion))
        self.assertFalse(speed_audit(self.folder, states)["passed"])

    def test_rejected_frame_and_post_endpoint_are_included(self):
        plan = next(iter(build_plans(self.rt.rules,'speed-test',20261225).values()))
        curve = self.rt._decode_reference(plan,1.)
        states = [dict(sim_timestamp_ns=int(t*1e9), position_zup_m=curve.sample(t).tolist(),
                       velocity_zup_mps=[0.,0.,0.], tilt_deg=0.,orientation_ned_xyzw=[0.,0.,0.,1.])
                  for t in np.arange(0.,curve.duration_s,.02)]
        self.assertTrue(flight_metrics(states,curve)['acceptance_checks']['measured_speed'])
        fault = dict(position_zup_m=[6.,6.,1.5],velocity_zup_mps=[1.61,0.,0.],
                     orientation_ned_xyzw=[0.,0.,0.,1.],sample_gap_s=.02,tilt_deg=0.)
        self.assertFalse(flight_metrics(states,curve,fault)['acceptance_checks']['measured_speed'])
        states.append(dict(states[-1], sim_timestamp_ns=int((curve.duration_s+.02)*1e9),
                           velocity_zup_mps=[0.,0.,-1.61]))
        self.assertFalse(flight_metrics(states,curve)['acceptance_checks']['measured_speed'])
