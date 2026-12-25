"""Read-only G4 development diagnostics. No simulator entry point or controller changes."""
import csv
from pathlib import Path
from statistics import median

import numpy as np
from scipy.spatial import cKDTree

from accept_g4_delta import (BASE, DELTA, OUT, PRIOR, load_design, measure, provenance,
                             read_json, require, trajectory_id, write_json)
from dual_target_control.route_curve import decode_route
from dual_target_control.small_field import ordered_waypoints
from trajectory_research.g4_joint import from_plan
from verify_g4_ablation import export


DEST = BASE/'segments_v1'
EVENTS = ('launch','to_first','between','final','hold')
ZONES = ('launch','low_curvature','turn','exit','brake','hold')
POLICIES = (('main',.50,.50),('narrow',.60,.40),('wide',.40,.60))


def norm(x):
    return np.linalg.norm(x, axis=-1)


def table(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def phase_times(plan, z):
    """Invert the two actual exported clocks in the original PH path coordinate."""
    if 'g4_joint' in plan:
        clock=from_plan(plan).spline()
        index=np.searchsorted(clock(clock.x),z).clip(1,len(clock.x)-1)
        lo,hi=clock.x[index-1],clock.x[index]
        for _ in range(40):
            mid=(lo+hi)/2
            right=clock(mid)<z
            lo,hi=np.where(right,mid,lo),np.where(right,hi,mid)
        return (lo+hi)/2
    raw=plan['toppquad']
    grid=np.asarray(raw['anchors'])
    h=np.maximum(raw['h'],0.)
    rates=np.sqrt(h)
    times=np.r_[0.,np.cumsum(2*np.diff(grid)/(rates[:-1]+rates[1:]))]
    left=np.searchsorted(grid,z,side='right').clip(1,len(grid)-1)-1
    denom=rates[left]+np.sqrt(np.interp(z,grid,h))
    dt=np.divide(2*(z-grid[left]),denom,out=np.zeros_like(z),where=denom>0.)
    return (times[left]+dt)*raw['export_time_scale']


def propagate(cap, lengths, curvature_floor, accel):
    """Upper bounds on v^2. Any speed increase past cap[i] needs a normal budget."""
    for i,(ds,k) in enumerate(zip(lengths,curvature_floor)):
        # If q_end>cap[i], q anywhere on this cell exceeds cap[i]-2*A*ds.
        normal=k*max(0.,cap[i]-2*accel*ds)
        cap[i+1]=min(cap[i+1],cap[i]+2*ds*max(0.,accel**2-normal**2)**.5)


def lower_times(chord, upper, k_floor, cap, speed, accel):
    q=cap.copy()
    propagate(q,upper,k_floor,accel)
    propagate(q[::-1],upper[::-1],k_floor[::-1],accel)
    # Integrate the inverse speed bound from the tighter end over the chord.
    slow=np.minimum(q[:-1],q[1:])
    return np.maximum(chord/speed,2*chord/(np.sqrt(slow)+np.sqrt(slow+2*accel*chord)))


class Profile:
    """One geometric grid shared by the exported clocks and actual state tracks."""

    def __init__(self, path, g2, n):
        self.path=path
        limits=path.spec['small_field']
        self.v=limits['reference_speed_mps']
        self.a=limits['reference_acceleration_mps2']
        require((self.v,self.a)==(1.60,1.50),'Unexpected limits')
        parts=[np.linspace(start,stop,n,endpoint=False) for start,stop in
               zip(np.r_[0.,path.ends[:-1]],path.ends)]
        z=self.z=np.r_[np.concatenate(parts),path.duration_s]
        self.xyz=path.sample(z)
        self.nearest=cKDTree(self.xyz)
        d=self.chord=norm(np.diff(self.xyz,axis=0))
        self.arc=np.r_[0.,np.cumsum(d)]
        velocity=path.sample(z,1)
        acc=path.sample(z,2)
        speed=norm(velocity)
        cross=norm(np.cross(velocity,acc))
        self.k=np.divide(cross,speed**3,out=np.zeros_like(speed),where=speed>1e-9)
        self.mid_arc=(self.arc[:-1]+self.arc[1:])/2
        self.mid_k=(self.k[1:]+self.k[:-1])/2
        # Bound derivatives in each original polynomial, including one-sided limits.
        jerk=[]
        for piece in path.segments:
            c=np.polynomial.polynomial.polyder(piece.coefficients,3,scl=1./piece.duration_s)
            jerk.append(norm(c).sum())
        step=np.diff(z)
        j=np.repeat(jerk,n)
        m2=norm(acc[:-1])+step*j
        m1=speed[:-1]+step*m2
        # The arc excess over the chord is <= sup|p''|*step^2/2.
        self.upper=d+step**2*m2/2
        # (p' x p'')' = p' x p'''.
        self.floor=np.maximum(0.,cross[:-1]-step*m1*j)/np.maximum(m1,1e-12)**3
        self.cap=np.minimum(self.v**2,self.a/np.maximum(self.k,1e-12))
        self.cap[[0,-1]]=0.
        self.base_dt=self.duration_grid(g2)
        tail=z[:-1]>=path.ends[-2]-1e-9
        self.brake_at=float(self.mid_arc[np.argmax(np.where(tail,d/self.base_dt,0.))])

    def duration_grid(self, ref):
        z=self.z
        t=phase_times(ref['plan'],z)
        curve=decode_route(ref['plan'])
        require(abs(t[0])<1e-8 and abs(t[-1]-ref['duration_s'])<1e-7 and np.all(np.diff(t)>0),
                'Clock mismatch')
        p=curve.sample(t.clip(0,curve.duration_s))
        require(norm(p-self.xyz).max()<1e-6,'Different geometry')
        return np.diff(t)

    def zones(self, threshold, recovery_m):
        turn=self.mid_k*self.v**2>=self.a*threshold
        last=np.maximum.accumulate(np.where(turn,self.arc[1:],-np.inf))
        labels=np.where(turn,2,np.where(self.mid_arc-last<=recovery_m,3,1))
        labels[self.mid_arc>=self.brake_at]=4
        labels[self.mid_arc<.10]=0
        return labels

    def bound(self, cap=None):
        return lower_times(self.chord,self.upper,self.floor,self.cap if cap is None else cap,self.v,self.a)

    def locked(self, ref, dt):
        # First G4 clock knot at or beyond 10 cm. Keep the entire prefix unchanged.
        clock=from_plan(ref['plan'])
        arc=np.interp(clock.phase,self.z,self.arc)
        i=int(np.searchsorted(arc,.1))
        point=clock.phase[i]
        spline=clock.spline()
        v=norm(self.path.sample(np.atleast_1d(point),1))[0]*spline(spline.x[i],1)
        cap=self.cap.copy()
        after=np.searchsorted(self.z,point)
        cap[after]=min(cap[after],v**2+2*self.a*self.upper[after-1])
        time=self.bound(cap)
        # Including the cut cell only in the baseline is deliberately optimistic.
        return dict(lock_index=i,lock_arc_m=float(arc[i]),lock_time_s=float(spline.x[i]),
                    locked_ceiling_ms=1000*float(dt.sum()-spline.x[i]-time[after:].sum()))


def read_run(row, ref, campaign, hashes):
    name,arm=row['route'],row['arm']
    entry=campaign['results'][name+'/'+arm]
    last=entry['attempts'][-1]
    run=Path(last['run'])
    require(entry['status']==last['status']==row['status']=='passed' and run.name==row['run']
            and row['plan_id']==trajectory_id(ref),'Unmatched flight')
    for file in ('cleanup.json','summary.json','live_manifest.json','trace.json','states.csv','config.json'):
        require(provenance(run/file)['sha256']==hashes[run.name][file],'Changed '+str(run/file))
    m=measure(run,ref,last)
    require(m['confirm_s']==float(row['confirm_s']) and m['reexit'] is False and
            m['condition']==row['fingerprint'] and abs(m['p95_m']-float(row['p95_m']))<1e-10,
            'Acceptance event or quality changed')
    rows=table(run/'states.csv')
    ticks=np.array([int(r['sim_timestamp_ns']) for r in rows])
    t=(ticks-ticks[0])*1e-9
    p=np.array([[float(r[x]) for x in ('px','py','pz')] for r in rows])
    v=np.array([[float(r[x]) for x in ('vx','vy','vz')] for r in rows])
    return t,p,v,m


def local_projection(profile, mid, expected, window=.6):
    # Self-approaching routes can have a closer point on an unrelated segment.
    residual,index=profile.nearest.query(mid)
    off=np.flatnonzero(abs(profile.arc[index]-expected)>window)
    for i in off:
        lo,hi=np.searchsorted(profile.arc,expected[i]+np.array([-window,window]))
        distances=norm(profile.xyz[lo:hi]-mid[i])
        best=int(np.argmin(distances))
        index[i],residual[i]=lo+best,distances[best]
    raw=profile.arc[index]
    require(np.max(abs(expected-raw))<window-.01 and np.max(residual)<.5,
            'Local projection at window boundary')
    return raw,residual,len(off)


def durations(profile, ref, flight):
    t,p,v,m=flight
    end=m['end_index']+1
    speed=norm(v)
    hits=ordered_waypoints(t[:end],p[:end],speed[:end],profile.path.spec)
    marks=[r['hit_time_s'] for r in hits]
    dist=norm(p-p[0])
    depart=int(np.flatnonzero(dist>=.10)[0])
    set_index=int(np.searchsorted(t,m['set_s']))
    times=[0.,t[depart],marks[0],marks[-1],m['set_s'],m['confirm_s']]
    require(len(hits)>=2 and np.min(np.diff(times))>0,'Ill-ordered flight')
    events=dict(zip(EVENTS,np.diff(times)))
    mid=(p[depart:set_index]+p[depart+1:set_index+1])/2
    # Check nearest-point associations for shortcuts to a different path branch.
    dt=profile.duration_grid(ref)
    midpoint=(t[depart:set_index]+t[depart+1:set_index+1])/2
    expected=np.interp(midpoint,np.r_[0.,np.cumsum(dt)],profile.arc)
    raw,residual,corrected=local_projection(profile,mid,expected)
    drift=np.max(abs(expected-raw))
    s=np.maximum.accumulate(raw)
    # Interpolate crossing times at region boundaries between sample midpoints.
    geom={}
    for key,threshold,recovery in POLICIES:
        labels=profile.zones(threshold,recovery)
        change=np.flatnonzero(np.diff(labels))+1
        cuts=np.interp(profile.arc[change],s,midpoint,left=t[depart],right=t[set_index])
        bins=labels[np.r_[0,change]]
        bins[bins==0]=labels[np.flatnonzero(labels>0)[0]]
        spent=np.bincount(bins,weights=np.diff(np.r_[t[depart],cuts,t[set_index]]),minlength=6)
        spent[0],spent[-1]=events['launch'],events['hold']
        require(abs(spent.sum()-times[-1])<1e-8,'Stage time mismatch')
        geom[key]=dict(zip(ZONES,spent))
    diag=dict(confirm_s=times[-1],set_s=times[-2],first_hit_s=marks[0],last_hit_s=marks[-1],
              departure_s=t[depart],terminal_check_s=m['original_check_s'],
              after_start_s=times[-1]-t[depart],max_gap_ms=1000*m['max_gap_s'],
              median_gap_ms=1000*np.median(np.diff(t)),projection_error_m=np.max(residual),
              projection_drift_m=drift,corrected_samples=corrected,backtrack_m=np.max(s-raw),
              ref_end_s=ref['duration_s'],
              early_confirm_s=ref['duration_s']-times[-1],p95_m=m['p95_m'],
              **{'departure_%d_s'%cm:t[np.flatnonzero(dist>=cm/100)[0]] for cm in (5,20,30,50)})
    return events,geom,diag,hits


def deltas(left, right, keys):
    return {k+'_ms':1000*(left[k]-right[k]) for k in keys}


def compare_times(route, arm, a, b, match, reports):
    ae,az,am,aw=a
    be,bz,bm,bw=b
    quality=max(am['p95_m'],bm['p95_m'])<=.2 and bm['p95_m']<=am['p95_m']*1.05
    tag=dict(route=route,arm=arm,quality=quality,reused=match['changed']=='False')
    total=1000*(am['confirm_s']-bm['confirm_s'])
    after=1000*(am['after_start_s']-bm['after_start_s'])
    require(quality==(match['quality']=='True') and abs(total-float(match['saved_ms']))<1e-6 and
            abs(after-float(match['post_launch_saved_ms']))<1e-6,'Paired acceptance changed')
    pct=total/(10*am['confirm_s'])
    rec=dict(**tag,total_ms=total,gain_pct=pct,post10_ms=after,**deltas(ae,be,EVENTS))
    rec.update(reference_ms=1000*(am['ref_end_s']-bm['ref_end_s']),
               end_offset_ms=1000*(bm['early_confirm_s']-am['early_confirm_s']),
               to_last_after10_ms=rec['to_first_ms']+rec['between_ms'],
               after_last_ms=rec['final_ms']+rec['hold_ms'],
               **{'post%d_ms'%cm:total-1000*(am['departure_%d_s'%cm]-bm['departure_%d_s'%cm])
                  for cm in (5,20,30,50)},
               **{'gap_to_%dpct_ms'%goal:max(0.,10*goal*am['confirm_s']-total) for goal in (3,5)})
    reports['events'].append(rec)
    for key in az:
        changes=deltas(az[key],bz[key],ZONES)
        require(abs(sum(changes.values())-total)<1.e-6,'Zone accounting failed')
        reports['zones'].append(dict(**tag,policy=key,**changes,total_ms=total))
    for i,(x,y) in enumerate(zip(aw,bw,strict=True),1):
        before_a=am['departure_s'] if i==1 else aw[i-2]['hit_time_s']
        before_b=bm['departure_s'] if i==1 else bw[i-2]['hit_time_s']
        reports['waypoints'].append(dict(**tag,index=i,g2_hit_s=x['hit_time_s'],candidate_hit_s=y['hit_time_s'],
            g2_speed_mps=x['hit_speed_mps'],candidate_speed_mps=y['hit_speed_mps'],
            segment_ms=1000*((x['hit_time_s']-before_a)-(y['hit_time_s']-before_b)),
            cumulative_ms=1000*(x['hit_time_s']-y['hit_time_s'])))


def reference_table(profile, coarse, name, refs, quality, reports):
    lower=profile.bound()
    check=coarse.bound()
    labels=profile.zones(.50,.50)
    inputs={arm:profile.duration_grid(ref) for arm,ref in refs.items()}
    for arm,dt in inputs.items():
        ref=refs[arm]
        c=ref['checks']
        require(c['passed'] and dt.sum()>=lower.sum()-1e-6,'Invalid reference or lower bound')
        tag=dict(route=name,arm=arm,pace_quality=quality)
        lock=profile.locked(ref,dt) if 'g4_joint' in ref['plan'] else {}
        uniform=max(c['peak_speed_mps']/profile.v,(c['peak_acceleration_mps2']/profile.a)**.5)
        reports['headroom'].append(dict(**tag,length_m=profile.arc[-1],duration_s=dt.sum(),
             lower_s=lower.sum(),max_saving_ms=(dt.sum()-lower.sum())*1000,
             ceiling_pct=100*(1-lower.sum()/dt.sum()),grid_delta_ms=1000*(lower.sum()-check.sum()),
             uniform_ceiling_ms=1000*dt.sum()*(1-uniform),brake_from_end_m=profile.arc[-1]-profile.brake_at,
             minimum_difference_ms=1000*(dt.sum()-inputs['minimum'].sum()),**lock))
        for i,zone in enumerate(ZONES[:-1]):
            sel=labels==i
            reports['reference_zones'].append(dict(**tag,zone=zone,length_m=profile.chord[sel].sum(),
                time_s=dt[sel].sum(),lower_s=lower[sel].sum(),
                max_saving_ms=1000*(dt[sel]-lower[sel]).sum(),
                vs_g2_ms=1000*(inputs['g2'][sel]-dt[sel]).sum(),
                vs_minimum_ms=1000*(dt[sel]-inputs['minimum'][sel]).sum()))


def inputs():
    study,digest=load_design()
    summary=read_json(OUT/'summary.json')
    require(digest==summary['design_sha256'] and provenance(OUT/'campaign.json')['sha256']
            ==summary['campaign_sha256'],'Changed acceptance')
    parent=read_json(BASE/'dev_parent/design.json')
    old=read_json(PRIOR/'design.json')
    sources=[OUT/f for f in ('design.json','campaign.json','summary.json','attempts.csv','metrics.csv','pairs.csv')]
    return study,parent,old,sources


def analyze():
    study,parent,old,sources=inputs()
    metrics={(r['route'],r['arm']):r for r in table(OUT/'metrics.csv')}
    matches={(r['route'],r['candidate']):r for r in table(OUT/'pairs.csv') if r['baseline']=='g2'}
    hashes={Path(r['run']).name:r for r in table(OUT/'attempts.csv') if r['run']}
    ledgers=[read_json(d/'campaign.json') for d in (PRIOR,OUT)]
    reports={k:[] for k in ('events','zones','waypoints','flights','headroom','reference_zones')}
    seen=set()
    for name,task in study['routes'].items():
        base=parent['routes'][name]
        path=decode_route(base['base'])
        refs=dict(g2=old['routes'][name]['references']['g2'],minimum=base['references']['minimum'],
                  **read_json(DELTA/(name+'.json'))['references'])
        del refs['abc']
        profile=Profile(path,refs['g2'],2048)
        coarse=Profile(path,refs['g2'],1024)
        reference_table(profile,coarse,name,refs,matches[name,'pace']['quality']=='True',reports)
        for arm in ('g2','pace','ab'):
            row=metrics[name,arm]
            if row['status']!='passed':
                require((name,arm,row['status'])==('fresh-5via-03','ab','tracking_failed'),'New failure')
                continue
            require(row['fingerprint']==study['baseline'][name]['condition'],'Different test conditions')
            if row['origin']=='reused_g2':
                require(row['run']==metrics[name,'g2']['run'] and refs[arm]['plan']==refs['g2']['plan'],
                        'Fallback mismatch')
                parts=baseline
            else:
                require(row['run'] not in seen,'Duplicate log')
                seen.add(row['run'])
                flight=read_run(row,refs[arm],ledgers[int(arm!='g2')],hashes)
                parts=durations(profile,refs[arm],flight)
            events,geom,diag,_=parts
            reports['flights'].append(dict(route=name,arm=arm,run=row['run'],origin=row['origin'],**diag,
                **{'event_'+k+'_s':v for k,v in events.items()},**{'zone_'+k+'_s':v for k,v in geom['main'].items()}))
            if arm=='g2':
                baseline=parts
            else:
                compare_times(name,arm,baseline,parts,matches[name,arm],reports)
    require(len(seen)==22 and len(reports['events'])==15,'Unexpected coverage')
    DEST.mkdir(parents=True,exist_ok=True)
    for key,rows in reports.items():
        export(DEST/(key+'.csv'),rows)
    info=dict(inputs=[provenance(file) for file in sources],script=provenance(Path(__file__).resolve()),
              exports=[provenance(DEST/(k+'.csv')) for k in reports],unique_success_logs=len(seen),
              rejected=study['rejected'],failure='fresh-5via-03/ab',policies=POLICIES)
    for key in ('events','zones','headroom'):
        rows=[r for r in reports[key] if r['arm']=='pace' and r.get('quality',r.get('pace_quality'))
              and r.get('policy','main')=='main']
        require(len(rows)==5,'Quality denominator')
        info[key]={k:float(median(r[k] for r in rows)) for k,v in rows[0].items() if type(v) not in (bool,str)}
        print(key,{k:round(v,4) for k,v in info[key].items()})
    write_json(DEST/'summary.json',info)


if __name__=='__main__':
    analyze()
