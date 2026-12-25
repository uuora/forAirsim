"""Development-only probes for terminal speed envelopes on fixed prefixes."""
import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid

from plan_g4_ablation import ROOT, B_FOLDER, load_model, read_json, write_json, from_plan, AblationPlanning
from trajectory_research.g4_locked import ApproachSolver

def envelope(path, start, distance, ratio):
    z = np.linspace(0., path.duration_s, 4001)
    s = cumulative_trapezoid(np.linalg.norm(path.sample(z, 1), axis=1), z, initial=0.)
    left = s[-1]-np.interp(start.phase,z,s)
    cubic = start.spline()
    speed = np.linalg.norm(path.sample(start.phase,1),axis=1)*cubic(cubic.x,1)
    i = int(np.argmin(abs(left-distance)))
    cap = np.full_like(speed, 2.)
    cap[i:] = max(.24, float(speed[i]*ratio))
    return left,cap

def probe(parent, route, arm):
    planner = AblationPlanning(parent,load_model(B_FOLDER),0.)
    base = route['references'][arm]
    start = from_plan(base['plan'])
    solver = ApproachSolver(planner.path,planner.model,start,2.1)
    for distance in (.1,.2,.35,.55):
        for ratio in (.97,.9):
            left,cap = envelope(planner.path,start,distance,ratio)
            w = np.where(left[1:]<distance, -.2, 1.)
            w[:solver.first_free]=0
            ref = planner.attempt(f'{distance}_{ratio}',solver,start,target=base['duration_s'],
                                  locked=(base,2.1),weights=w,envelope=cap,trust=.003,angular=.0003)
            item = planner.log[-1]
            if ref is not None:
                item.update(delta_ms=1000.*(ref['predicted']['confirm_s']-base['predicted']['confirm_s']),
                            max_dt_change=float(max(abs(from_plan(ref['plan']).intervals-start.intervals))))
    return planner.log

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('names',nargs='+')
    args=p.parse_args()
    for name in args.names:
        log=probe(read_json(args.folder/'dev_parent'/(name+'.json')),read_json(args.folder/'dev'/(name+'.json')),'ab')
        print(name,[round(x['delta_ms'],1) if 'delta_ms' in x else x['rejected'][:32] for x in log],flush=True)
        write_json(args.folder/('probe_'+name+'.json'),log)
