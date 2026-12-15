"""Evaluate frozen piecewise-polynomial references and replay metrics."""
import numpy as np

from trajectory_research.curve_task import jerk_energy
from trajectory_research.curves import PolynomialSegment


class RouteCurve:
    def __init__(self,segments,waypoint_times,spec):
        self.segments=tuple(segments);self.ends=np.cumsum([s.duration_s for s in segments]);self.duration_s=float(self.ends[-1])
        self.waypoint_times=list(waypoint_times);self.spec=spec
        self.jerk_energy = sum(jerk_energy(segment) for segment in self.segments)

    def sample(self,t,derivative=0):
        values=np.asarray(t,dtype=float);flat=values.reshape(-1)
        if not np.isfinite(flat).all() or np.any(flat<0) or np.any(flat>self.duration_s+1e-9):raise ValueError('路线时间超出定义域')
        indices=np.searchsorted(self.ends,np.minimum(flat,self.duration_s),side='right').clip(0,len(self.segments)-1)
        result=np.empty((len(flat),3));starts=np.r_[0.,self.ends[:-1]]
        for index in np.unique(indices):
            mask=indices==index;s=self.segments[index]
            result[mask]=s.sample(np.clip(flat[mask]-starts[index],0,s.duration_s),derivative=derivative)
        return result.reshape(values.shape+(3,))


def decode_route(plan):
    """Read saved polynomial coefficients without rebuilding the reference."""
    pieces = [PolynomialSegment(segment["coefficients"], segment["duration_s"])
              for segment in plan["timed_segments"]]
    return RouteCurve(pieces, plan["waypoint_times"], plan["route"])


def waypoint_results(curve,times,positions,velocities):
    times=np.asarray(times);positions=np.asarray(positions);velocities=np.asarray(velocities);rows=[]
    for event in curve.waypoint_times:
        t=event['evaluation_time_s'];i=int(np.searchsorted(times,t))
        if i>=len(times):rows.append(dict(index=event['index'],status='NOT_REACHED',passed=False));continue
        j=max(0,i-1);fraction=0. if times[i]==times[j] else (t-times[j])/(times[i]-times[j])
        p=positions[j]*(1-fraction)+positions[i]*fraction;v=velocities[j]*(1-fraction)+velocities[i]*fraction
        error=float(np.linalg.norm(p-event['point']));speed=float(np.linalg.norm(v));last=event['index']==len(curve.waypoint_times)-1
        position_only=curve.spec['policy']=='pass' and curve.spec.get('waypoint_acceptance')=='position_only'
        speed_ok=(speed<=.5 if last else speed<=curve.spec['stop_speed_limit_mps'] if curve.spec['policy']=='stop'
                  else position_only or speed>=curve.spec['minimum_pass_speed_mps'])
        rows.append(dict(index=event['index'],status='MEASURED',reference_time_s=t,position_error_m=error,actual_speed_mps=speed,
            passed=bool(error<=curve.spec['waypoint_radius_m'] and speed_ok),
            rule='terminal_stop' if last else 'position_only' if position_only else curve.spec['policy']))
    return rows


def route_metrics(curve,states,commands):
    t=np.array([s['reference_elapsed_s'] for s in states]);p=np.array([s['position_zup_m'] for s in states]);v=np.array([s['velocity_zup_mps'] for s in states]);T=curve.duration_s
    if len(t)<2 or t[0]!=0 or np.any(np.diff(t)<=0) or t[-1]<T:raise ValueError('路线记录尚未完整覆盖参考时间')
    end=int(np.searchsorted(t,T));left=max(0,end-1)
    if t[end]-t[left]>.1:raise ValueError('终端插值间隔过大')
    f=0 if t[end]==t[left] else (T-t[left])/(t[end]-t[left]);pe=p[left]*(1-f)+p[end]*f;ve=v[left]*(1-f)+v[end]*f
    keep=t<T;mt=np.r_[t[keep],T];mp=np.vstack([p[keep],pe]);err=np.linalg.norm(curve.sample(mt)-mp,axis=1)
    rmse=float(np.sqrt(np.sum(.5*(err[:-1]**2+err[1:]**2)*np.diff(mt))/T));peak=float(err.max())
    terminal=float(np.linalg.norm(curve.sample(T)-pe));terminal_v=float(np.linalg.norm(curve.sample(T,derivative=1)-ve))
    waypoints=waypoint_results(curve,t,p,v);checks=dict(sampled_peak_position=peak<=curve.spec.get("peak_position_limit_m",.5),terminal_position=terminal<=.25,terminal_velocity=terminal_v<=.5,waypoints=all(r['passed'] for r in waypoints))
    weights=np.maximum(0,np.minimum(T,t[1:])-t[:-1]);n=len(curve.spec['waypoints']);energy=curve.jerk_energy
    return dict(reference_duration_s=T,position_rmse_m=rmse,max_position_error_m=peak,terminal_position_error_m=terminal,
        terminal_velocity_error_mps=terminal_v,control_error_checks=checks,control_error_gates_passed=all(checks.values()),task_success=all(checks.values()),
        speed_clipped_time_fraction=float(np.dot(weights,[c['speed_clipped'] for c in commands])/T),
        command_slew_clipped_time_fraction=float(np.dot(weights,[c['slew_clipped'] for c in commands])/T),
        max_observed_state_gap_s=float(np.diff(t).max()),jerk_energy_m2_s5=energy,waypoint_results=waypoints,
        quality_term=.7*T/(T+5*n)+.1*energy/(energy+30*n)+.2*rmse/(rmse+.25))
