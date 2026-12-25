"""Necessary conditions for the G4 clock. These relaxations do not certify a flight."""
from pathlib import Path

import numpy as np

from analyze_g4_segments import (DEST, DELTA, Profile, decode_route, export, from_plan, inputs,
                                 norm, provenance, read_json, require, table, write_json)
from trajectory_research.toppquad import NODE_COUNT


def next_rate_cap(v,a,step,cap,limit):
    """Maximise h_next under the vector acceleration inequality at the near node."""
    speed=float(norm(v))
    if speed<1.e-8:
        return np.inf
    along=v@a/speed
    lateral=float(norm(a-v*(along/speed)))
    scale=2*step/speed
    mult=1-scale*along
    # Upper endpoint of mult*h + scale*sqrt(A^2-(lateral*h)^2) over 0<=h<=cap.
    x=0.
    if mult>0.:
        x=cap
        if lateral>1.e-12:
            x=min(x,limit*mult/(lateral*np.hypot(mult,scale*lateral)))
    return mult*x+scale*np.sqrt(max(0.,limit**2-(lateral*x)**2))+1.e-9


def anchor_limits(profile,model,clock,lock_index):
    path=profile.path
    z=np.linspace(0.,path.duration_s,NODE_COUNT)
    ds=z[1]
    v=path.sample(z,1)
    a=path.sample(z,2)
    speed=norm(v)
    h=np.where(speed>=.001,np.minimum(100.,(profile.v/np.maximum(speed,.001))**2),1.)+1.e-6
    limit=profile.a+1.e-6
    g=model['nominal_gravity_mps2']
    # With final angular rate zero, the penultimate rate per phase is <= sqrt(3)*.01*ds.
    # Unit thrust axis separation <= relative rotation angle <= ds*norm(rate).
    end_force=norm(a[-1])*h[-1]+25.000001*speed[-1]
    tilt=end_force/(g-limit)+np.sqrt(3)*.010001*ds**2
    c=v[-2,:2]/(2*ds)
    b=a[-2,:2]-c
    if norm(b)>1e-10:
        h[-2]=min(h[-2],((g+limit)*tilt+norm(c)*h[-1])/norm(b)+1.e-8)
    known=clock.spline()
    if lock_index:
        fixed=np.searchsorted(clock.phase,z)
        locked=fixed<=lock_index
        h[locked]=np.minimum(h[locked],known(known.x[fixed[locked]],1)**2+1e-7)
    for _ in range(2):
        for sign in (1,-1):
            for i in (range(len(h)-1) if sign>0 else range(len(h)-1,0,-1)):
                j=i+sign
                h[j]=min(h[j],h[i]+ds*50.000001,
                         next_rate_cap(sign*v[i],a[i],ds,h[i],limit))
    return z,h


def phase_envelope(x,knots,cap):
    # Piecewise cubic phases satisfy |dh/ds|=2*|d^2s/dt^2| <= 50 everywhere.
    slope=50.000001
    left=np.minimum.accumulate(cap-slope*knots)
    right=np.minimum.accumulate((cap+slope*knots)[::-1])[::-1]
    j=np.searchsorted(knots,x).clip(1,len(knots)-1)
    return np.minimum(left[j-1]+slope*x,right[j]-slope*x)


def calculate(profile,pace,model,i,others):
    prior=from_plan(pace['plan'])
    p=prior.spline()
    grid,h=anchor_limits(profile,model,prior,i)
    extra=prior.phase
    speed=norm(profile.path.sample(extra,1))
    caps=np.where(speed>=.001,np.minimum(100.,(profile.v/np.maximum(speed,.001))**2),1.)+1e-6
    caps=np.minimum(caps,phase_envelope(extra,grid,h))
    if i:
        caps[:i+1]=np.minimum(caps[:i+1],p(p.x[:i+1],1)**2+1e-7)
    for ref in [pace,*others]:
        other=from_plan(ref['plan'])
        other_spline=other.spline()
        require(np.array_equal(other.phase,extra) and
                np.all(other_spline(other_spline.x,1)**2<=caps+1.e-7),'Reference violates derived rate bound')
    speed_sq=norm(profile.path.sample(profile.z,1))**2
    cap=np.minimum(profile.cap,phase_envelope(profile.z,extra,caps)*speed_sq)
    lower=profile.bound(cap)
    cut=extra[i]
    first=int(np.searchsorted(profile.z,cut))
    # Cover whole cells only. A fractional cell spanning the cut is omitted.
    bounds=lower.copy()
    bounds[:first]=0.
    anchor_lb=0.
    for j in range(i,len(extra)-1):
        left,right=extra[j:j+2]
        begin=np.searchsorted(profile.z,left)
        stop=np.searchsorted(profile.z,right,side='right')-1
        # Cubic phase increment <= mean(endpoint rates)*dt + (50/12)*dt^2.
        rate_bound=.5*(np.sqrt(caps[j])+np.sqrt(caps[j+1]))
        dt_lb=2*(right-left)/(rate_bound+np.sqrt(rate_bound**2+(50.000001/3)*(right-left)))
        anchor_lb+=max(dt_lb,bounds[begin:stop].sum())
    total=float(p.x[i]+max(anchor_lb,bounds.sum()))
    for ref in [pace,*others]:
        require(total<=ref['duration_s']+1e-8,'Lower bound is larger than checked duration')
    return total


def estimate(path,g2,pace,model,candidate,n):
    profile=Profile(path,g2,n)
    clock=from_plan(pace['plan'])
    lock_index=int(np.searchsorted(np.interp(clock.phase,profile.z,profile.arc),.1))
    full=calculate(profile,pace,model,0,[candidate] if candidate else [])
    locked=calculate(profile,pace,model,lock_index,[candidate] if candidate else [])
    require(locked>=full-1e-5,'Fixed prefix weakened the bound')
    return dict(lock_index=lock_index,relaxed_lower_s=float(profile.bound().sum()),
                clock_lower_s=full,locked_lower_s=locked)


def main():
    study,parent,old,sources=inputs()
    pairs={r['route']:r for r in table(DEST/'events.csv') if r['arm']=='pace'}
    rows=[]
    for name in study['routes']:
        base=parent['routes'][name]
        path=decode_route(base['base'])
        g2=old['routes'][name]['references']['g2']
        pace=read_json(DELTA/(name+'.json'))['references']['pace']
        ok=pairs[name]['quality']=='True'
        candidate=None
        if ok:
            record=read_json(DEST/'locked'/(name+'.json'))
            candidate=record['candidate']
        # The G2 fallback has no G4 clock. Use the validated G4 minimum for the full bound only.
        ref=pace if 'g4_joint' in pace['plan'] else base['references']['minimum']
        args=(path,g2,ref,base['dynamics_model'],candidate)
        coarse=estimate(*args,8192)
        fine=estimate(*args,16384)
        require(fine['lock_index']==coarse['lock_index'],'Different frozen launch')
        if ok:
            require(fine['lock_index']==record['row']['lock_index'],'Unmatched frozen launch')
        full=fine['clock_lower_s']
        baseline=g2['duration_s']
        row=dict(route=name,quality=ok,g2_s=baseline,pace_s=pace['duration_s'],
                 relaxed_lower_s=fine['relaxed_lower_s'],clock_lower_s=full,
                 g2_ceiling_ms=1000*(baseline-full),g2_ceiling_pct=100*(1-full/baseline),
                 pace_ceiling_ms=1000*(pace['duration_s']-full),
                 grid_delta_ms=1000*(full-coarse['clock_lower_s']))
        if ref is pace:
            row.update(lock_index=fine['lock_index'],locked_lower_s=fine['locked_lower_s'],
                       locked_ceiling_ms=1000*(pace['duration_s']-fine['locked_lower_s']),
                       locked_grid_delta_ms=1000*(fine['locked_lower_s']-coarse['locked_lower_s']))
        rows.append(row)
        print(name,*[round(row.get(k,0.),2) for k in ('g2_ceiling_pct','pace_ceiling_ms',
              'locked_ceiling_ms','locked_grid_delta_ms')],flush=True)
    export(DEST/'bounds.csv',rows)
    write_json(DEST/'bounds_meta.json',dict(grid=[8192,16384],script=provenance(Path(__file__).resolve()),
               sources=[provenance(f) for f in sources],result=provenance(DEST/'bounds.csv')))


if __name__=='__main__':
    main()
