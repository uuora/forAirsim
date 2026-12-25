"""One offline, fixed-launch duration minimization per eligible G4 development route."""
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze_g4_segments import DEST, DELTA, Profile, export, from_plan, inputs, provenance, read_json, require, table, write_json
from plan_g4_ablation import B_FOLDER, load_model
from trajectory_research.g4_attitude_plan import feasible
from trajectory_research.g4_budget import pace_ok
from trajectory_research.g4_guarded_planning import FieldConstrainedPlanning
from trajectory_research.g4_joint import EPS


LOCKED = DEST/'locked'


def freeze_start(solver, prior, i):
    require(np.array_equal(solver.phase,prior.phase),'Different grid')
    p=prior.spline()
    opt=solver.opti
    opt.subject_to(solver.dt[:i]==solver.ca.DM(prior.intervals[:i]).T)
    opt.subject_to(solver.rate[0]==prior.boundary_rates[0])
    opt.subject_to(solver.acceleration[i]==float(p(p.x[i],2)))


def compare_prefix(prior, test, i):
    a,b=prior.spline(),test.spline()
    change=(a.c[:,:i]-b.c[:,:i])*prior.intervals[:i]**np.arange(3,-1,-1)[:,None]
    checks=dict(time_error_s=float(max(abs(a.x[:i+1]-b.x[:i+1]))),
                polynomial_error=float(np.abs(change).sum(axis=0).max()),
                rate_error=float(np.max(abs(a(a.x[:i+1],1)-b(b.x[:i+1],1)))),
                acceleration_error=float(np.max(abs(a(a.x[:i+1],2)-b(b.x[:i+1],2)))))
    require(all(val<=threshold for val,threshold in zip(checks.values(),(1.e-8,1.e-8,1.e-7,1.e-6))),
            'Clock changed inside the locked launch')
    return checks


def diagnostic(name,parent,g2,pace,response):
    start=perf_counter()
    planner=FieldConstrainedPlanning(parent,response,0.)
    prior=from_plan(pace['plan'])
    profile=Profile(planner.path,g2,2048)
    lock=profile.locked(pace,profile.duration_grid(pace))
    i=lock['lock_index']
    freeze_start(planner.solver,prior,i)
    require(planner.reforecast(pace)['predicted']==pace['predicted'] and
            planner.reforecast(g2)['predicted']==g2['predicted'],'Frozen forecast mismatch')
    checks=pace['checks']
    margin=min(1.,max(.998,checks['peak_speed_mps']/profile.v,
                      np.sqrt(checks['peak_acceleration_mps2']/profile.a))+1.e-7)
    row=dict(route=name,**lock,margin=margin,pace_reference_s=pace['duration_s'],
             g2_model_confirm_s=g2['predicted']['confirm_s'],pace_model_confirm_s=pace['predicted']['confirm_s'],
             pace_p95_m=pace['predicted']['p95_m'],candidate_eligible=False)
    result=dict(row=row)
    planner.log.append(dict(label='fixed_launch'))
    try:
        new,stats=planner.solver.optimize(prior,total=pace['duration_s']+1.e-8,
                                         margin=margin,budget=EPS,trust=0.,angular=0.)
        row.update(stats,**compare_prefix(prior,new,i),
                   raw_reference_gain_ms=1000*(pace['duration_s']-float(new.intervals.sum())))
        candidate=planner.reference('fixed_launch',new)
        result['candidate']=candidate
        prediction=candidate['predicted']
        gain=1000*(pace['predicted']['confirm_s']-prediction['confirm_s'])
        good=bool(pace_ok(candidate,g2) and feasible(g2['predicted']) and g2['predicted']['p95_m']<=.2)
        row.update(reference_s=candidate['duration_s'],p95_m=prediction['p95_m'],
                   candidate_eligible=good,confirm_s=prediction['confirm_s'],
                   model_gain_ms=gain,improved=bool(good and gain>1e-6),
                   model_vs_g2_pct=100*(1-prediction['confirm_s']/g2['predicted']['confirm_s']),
                   clearance_m=candidate['field']['minimum_m'],checks_passed=True)
    except ValueError as exc:
        row.update(rejected=str(exc),checks_passed=False)
    row['wall_s']=perf_counter()-start
    return result


def main():
    _,parent,old,sources=inputs()
    manifest=read_json(DEST/'summary.json')
    require(manifest['inputs']==[provenance(f) for f in sources],'Upstream acceptance changed')
    require(provenance(DEST/'events.csv') in manifest['exports'],'Changed route list')
    rows=[r for r in table(DEST/'events.csv') if r['quality']=='True' and r['arm']=='pace']
    require(len(rows)==5 and all(r['reused']=='False' for r in rows),'Different population')
    LOCKED.mkdir(parents=True,exist_ok=True)
    response=load_model(B_FOLDER)
    results=[]
    for r in rows:
        name=r['route']
        file=LOCKED/(name+'.json')
        mark=dict(route=name,script=provenance(Path(__file__).resolve()),
                  acceptance=provenance(sources[0]),delta=provenance(DELTA/file.name))
        if file.is_file():
            result=read_json(file)
            require(result['mark']==mark,'Cached solve belongs to a different input set')
        else:
            pace=read_json(DELTA/file.name)['references']['pace']
            g2=old['routes'][name]['references']['g2']
            result=diagnostic(name,parent['routes'][name],g2,pace,response)
            result['mark']=mark
            write_json(file,result)
        data=result['row']
        results.append(data)
        print(name, data.get('raw_reference_gain_ms'), data.get('model_gain_ms'),data.get('candidate_eligible'),
              data.get('rejected','')[:150],flush=True)
    export(LOCKED/'results.csv',results)


if __name__=='__main__':
    main()
