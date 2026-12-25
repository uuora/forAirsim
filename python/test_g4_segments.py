"""Geometry, admissible time bounds and read-only checks of the local G4 evidence."""
from pathlib import Path
from unittest import TestCase, skipUnless

import numpy as np
from scipy.spatial import cKDTree
from types import SimpleNamespace

from analyze_g4_segments import (DELTA, DEST, decode_route, from_plan, inputs, local_projection,
                                 lower_times, phase_times, provenance, read_json, table)
from bound_g4_clock import next_rate_cap, phase_envelope
from check_g4_locked_headroom import compare_prefix
from dual_target_control.small_field import reference_checks
from plan_g4_ablation import B_FOLDER, ROOT, load_model, refined_witness
from trajectory_research.g4_budget import pace_ok
from trajectory_research.g4_attitude import AttitudeForecast
from trajectory_research.g4_solver import JointClock


class BoundsTests(TestCase):
    def test_straight_line_with_and_without_cruise(self):
        v,a=1.6,1.5
        for length in (.5,8.):
            cells=4096
            ds=np.full(cells,length/cells)
            cap=np.full(cells+1,v*v)
            cap[[0,-1]]=0.
            actual=lower_times(ds,ds,np.zeros(cells),cap,v,a).sum()
            exact=2*np.sqrt(length/a) if length<=v*v/a else length/v+v/a
            self.assertLessEqual(actual,exact+1.e-10)
            self.assertLess(exact-actual,1.e-5)

    def test_circular_cruise_bound(self):
        speed=np.sqrt(1.5/2.)
        ds=np.ones(100)/100
        time=lower_times(ds,ds,np.full(100,2.),np.full(101,speed**2),1.6,1.5).sum()
        self.assertLessEqual(time,1/speed)
        self.assertGreater(time,.98/speed)

    def test_anchor_upper_envelope_covers_feasible_differences(self):
        rng=np.random.default_rng(723)
        covered=0
        for _ in range(200):
            v,a=rng.normal(size=(2,3))
            h=rng.uniform(.001,2.)
            dt=.1
            for dh in (-6.,-2.,0.,3.,7.):
                other=h+dh*dt
                if other>0 and np.linalg.norm(a*h+.5*v*dh)<=1.5:
                    self.assertGreaterEqual(next_rate_cap(v,a,dt,h,1.5),other-1.e-10)
                    self.assertGreaterEqual(next_rate_cap(v,a,dt,2.,1.5),other-1.e-10)
                    covered+=1
        self.assertGreater(covered,20)

    def test_phase_envelope_respects_all_nodes(self):
        k=np.array([0.,.1,.2,.3])
        cap=np.array([0.,100.,.1,2.])
        x=np.linspace(0.,.3,51)
        expected=np.min(cap+50.000001*abs(x[:,None]-k),axis=1)
        np.testing.assert_allclose(phase_envelope(x,k,cap),expected,atol=1e-10)

    def test_g2_scale_and_boundary_rates(self):
        data=dict(toppquad=dict(anchors=[0.,1.,2.],h=[0.,4.,0.],export_time_scale=1.25))
        t=phase_times(data,np.array([0.,.25,1.,2.]))
        np.testing.assert_allclose(t,[0.,.625,1.25,2.5])

    def test_projection_does_not_branch_swap(self):
        pts=np.array([[0.,0.,0.],[.1,0.,0.],[.2,0.,0.],[.1,.015,0.]])
        profile=SimpleNamespace(xyz=pts,arc=np.array([0.,.1,.2,2.]),nearest=cKDTree(pts))
        raw,_,count=local_projection(profile,np.array([[.1,.012,0.]]),np.array([.1]))
        self.assertEqual(count,1)
        self.assertAlmostEqual(raw[0],.1)

    def test_boundary_velocity_must_be_frozen(self):
        a=JointClock(np.arange(5.),np.ones(4),(1.,1.))
        b=JointClock(np.arange(5.),np.ones(4),(1.01,1.))
        with self.assertRaisesRegex(ValueError,'Clock changed'):
            compare_prefix(a,b,2)


@skipUnless((DEST/'report_sources.json').is_file(),'Full development evidence is local')
class EvidenceTests(TestCase):
    def test_source_hashes_and_accounting(self):
        for f in read_json(DEST/'report_sources.json'):
            self.assertEqual(provenance(ROOT/f['path']),f)
        for r in table(DEST/'zones.csv'):
            values=sum(float(v) for k,v in r.items() if k.endswith('_ms') and k!='total_ms')
            self.assertAlmostEqual(values,float(r['total_ms']),places=6)
        events=table(DEST/'events.csv')
        self.assertEqual(sum(r['quality']=='True' and r['arm']=='pace' for r in events),5)
        self.assertEqual(sum(r['reused']=='True' for r in events),1)
        self.assertEqual(len(events),15)

    def test_reconstruct_candidates_without_new_optimizations(self):
        _,parent,old,_=inputs()
        response=load_model(B_FOLDER)
        rows=table(DEST/'locked/results.csv')
        self.assertEqual(len(rows),5)
        for row in rows:
            name=row['route']
            with self.subTest(name=name):
                prior=parent['routes'][name]
                original=read_json(DELTA/(name+'.json'))['references']['pace']
                g2=old['routes'][name]['references']['g2']
                item=read_json(DEST/'locked'/(name+'.json'))
                self.assertEqual(provenance(ROOT/item['mark']['script']['path']),item['mark']['script'])
                ref=item['candidate']
                plan=ref['plan']
                path=decode_route(prior['base'])
                model=prior['dynamics_model']
                curve=decode_route(plan)
                clock=from_plan(plan)
                compare_prefix(from_plan(original['plan']),clock,int(row['lock_index']))
                self.assertEqual(reference_checks(curve),ref['checks'])
                self.assertTrue(ref['checks']['passed'])
                for k,v in refined_witness(path,clock,model,curve).items():
                    self.assertEqual(v,plan['g4_joint'][k])
                pred=AttitudeForecast(response,model).predict(curve)
                self.assertEqual(pred,ref['predicted'])
                self.assertEqual(pace_ok(ref,g2),row['candidate_eligible']=='True')
                self.assertLessEqual(curve.duration_s,original['duration_s']+1e-8)
