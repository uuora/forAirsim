"""Differentiable SmallField forecast with attitude, inner rate response and propeller lag.

This is an independent reduced model. It runs offline, never sends commands and
does not replace the pinned retiming witness or AirSim telemetry.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from dual_target_control.small_field import start_tangent_yaw
from .closed_loop_model import metrics
from .refined_adjoint import clock_vjp
from .settling import OBSERVATION, settling_events
from .time_sensitivity import sampled_reference
from .toppquad import author_solver


@dataclass(frozen=True)
class AttitudeSettings:
    substeps: int = 7
    dt: float = .021
    motor_tau: float = .005
    drag_scale: float = 1.
    inner_gain: float = 6.25
    rate_gain: float = .25
    lagged: bool = True
    start_z: float = -.018
    start_vz: float = .012


def rotation(ca, angles):
    """FRD to NED, ZYX convention."""
    r, p, y = (angles[i] for i in range(3))
    cr, cp, cy = ca.cos(r), ca.cos(p), ca.cos(y)
    sr, sp, sy = ca.sin(r), ca.sin(p), ca.sin(y)
    return ca.horzcat(ca.vertcat(cy*cp, sy*cp, -sp),
                      ca.vertcat(cy*sp*sr-sy*cr, sy*sp*sr+cy*cr, cp*sr),
                      ca.vertcat(cy*sp*cr+sy*sr, sy*sp*cr-cy*sr, cp*cr))


def rotational_step(ca, angles, omega, step):
    """Midpoint quadrature of ZYX kinematics below the SmallField tilt limit."""
    def rhs(x):
        sr, cr = ca.sin(x[0]), ca.cos(x[0])
        transverse = sr*omega[1] + cr*omega[2]
        return ca.vertcat(omega[0]+ca.tan(x[1])*transverse,
                          cr*omega[1]-sr*omega[2], transverse/ca.cos(x[1]))
    return angles+step*rhs(angles+.5*step*rhs(angles))


class AttitudeForecast:
    """Geometric feedback and bounded yaw commands, with simplified body and motor dynamics."""
    def __init__(self, response, model, settings=AttitudeSettings()):
        author_solver()
        import casadi as ca
        if not (0. < settings.dt <= .1 and type(settings.substeps) is int
                and settings.substeps>=1 and settings.motor_tau>0.
                and settings.inner_gain>0. and settings.rate_gain>0.):
            raise ValueError("Invalid attitude integration settings")
        self.ca = ca
        self.model, self.response, self.settings = model, response, settings
        self.dt = settings.dt
        self.dt_ns = round(self.dt*1e9)
        self.air = 1.+float(response.bias[2])/response.gravity
        if not 0.9 <= self.air <= 1.1:
            raise ValueError("Unsupported collective calibration")
        self.tick = self.controller()
        self.forward = lru_cache(maxsize=4)(lambda n: self.tick.mapaccum(n))
        self.backward = lru_cache(maxsize=3)(lambda n: self.reverse.mapaccum(n))

    def controller(self):
        ca, settings, response, model = self.ca, self.settings, self.response, self.model
        g = response.gravity
        h = self.dt/settings.substeps
        lag = np.exp(-h/settings.motor_tau)
        inertia = ca.DM(model["inertia_diag_kgm2"])
        mass = model["mass_kg"]
        drag = ca.DM(np.array([.11*.04, .18*.04, .18*.11])+4.*np.pi*.2286*np.array([.01, .01, .2286]))
        drag *= .5*.325*1.225*self.air*settings.drag_scale
        axis = ca.DM([1., 1., -1.])
        gravity = ca.DM([0., 0., g])
        max_thrust = model["max_thrust_per_rotor_n"]*self.air
        allocation = np.asarray(model["thrust_allocation_flu"])*np.array([[1.], [1.], [-1.], [-1.]])
        mixing = ca.DM(np.sign(allocation.T))
        wrench = ca.DM(allocation*max_thrust)
        clip = lambda x, lo, hi: ca.fmax(lo, ca.fmin(x, hi))
        wrap = lambda x: ca.atan2(ca.sin(x), ca.cos(x))
        # Position, velocity, acceleration, Euler angles, body rates, rate derivative,
        # rotor signal, previous filtered signal, commanded heading, launch flag.
        state = ca.SX.sym("x", 28)
        p, v, a, angles, omega, alpha = (state[i:i+3] for i in range(0,18,3))
        rotor, previous, heading, hold = state[18:22], state[22:26], state[26], state[27]
        request = ca.SX.sym("ref", 14)
        q, qv, qa, goal = (axis*request[i:i+3] for i in range(0,12,3))
        moving = ca.sumsqr(qv[:2]) > .2**2
        direction = ca.if_else(moving, qv[:2], goal[:2]-p[:2])
        use = ca.logic_and(ca.sumsqr(direction) > .05**2, ca.logic_not(ca.logic_and(hold, ca.logic_not(moving))))
        direction = ca.if_else(use, direction, ca.vertcat(ca.cos(heading), ca.sin(heading)))
        target = ca.atan2(direction[1], direction[0])
        bound = response.yaw_rate*request[12]
        next_heading = wrap(heading+clip(wrap(target-heading), -bound, bound))
        heading = ca.if_else(request[13], heading, next_heading)
        hold = ca.logic_and(hold, ca.logic_not(moving))
        # All accepted rollouts must be inside these controller limits.
        wanted = qa + ca.DM(response.kp)*(q-p) + ca.DM(response.kv)*(qv-v)
        f = gravity-wanted
        z = f/ca.norm_2(f)
        lateral = ca.cross(z, ca.vertcat(ca.cos(heading), ca.sin(heading), 0.))
        lateral = lateral/ca.norm_2(lateral)
        forward = ca.cross(lateral, z)
        desired = ca.vertcat(ca.atan2(lateral[2], z[2]), ca.asin(-forward[2]),
                             ca.atan2(forward[1], forward[0]))
        collective = ca.dot(f, rotation(ca, angles)[:, 2])*response.gains["hover_throttle"]/g
        margin = ca.mmin(ca.vertcat(response.gains["max_acceleration"]-ca.norm_2(wanted),
                        f[2]-response.min_vertical, response.cone*f[2]-ca.norm_2(f[:2]),
                        response.max_force-ca.norm_2(f), collective-response.gains["min_throttle"],
                        response.gains["max_throttle"]-collective))
        desired_action = ca.vertcat(desired, collective)
        for _ in range(settings.substeps):
            transform = rotation(ca, angles)
            rate_goal = clip(settings.inner_gain*wrap(desired-angles), -2.5, 2.5)
            moment = clip(settings.rate_gain*(rate_goal-omega), -1., 1.)
            input_signal = mixing@ca.vertcat(collective, moment)
            input_signal = input_signal-ca.fmin(0., ca.mmin(input_signal))
            input_signal = input_signal/ca.fmax(1., ca.mmax(input_signal))
            applied = wrench@(previous if settings.lagged else rotor)
            previous, rotor = rotor, lag*rotor+(1.-lag)*input_signal
            mid_v = v+.5*h*a
            mid_omega = omega+.5*h*alpha
            vb = transform.T@mid_v
            resistance = -drag*ca.fabs(vb)*vb
            next_a = gravity+(transform@resistance-applied[0]*transform[:, 2])/mass
            next_alpha = (applied[1:]-ca.cross(mid_omega, inertia*mid_omega))/inertia
            angles = rotational_step(ca, angles, mid_omega, h)
            omega, alpha = omega+.5*h*(alpha+next_alpha), next_alpha
            p, v, a = p+h*mid_v, v+.5*h*(a+next_a), next_a
        updated = ca.vertcat(p, v, a, angles, omega, alpha, rotor, previous, heading, hold)
        adjoint = ca.SX.sym("adjoint", state.shape[0])
        seed = ca.SX.sym("seed", state.shape[0])
        xbar = ca.jtimes(updated, state, adjoint, True) + seed
        ubar = ca.jtimes(updated, request, adjoint, True)
        self.reverse = ca.Function("attitude_reverse", [adjoint, state, request, seed], [xbar, ubar])
        return ca.Function("attitude_tick", [state, request], [updated, desired_action, margin])

    def initial(self, position, heading):
        x = np.zeros(28)
        x[:3] = np.asarray(position)*[1., 1., -1.]
        x[2] -= self.settings.start_z
        x[5] = -self.settings.start_vz
        x[11] = x[26] = heading
        rotor = self.model["mass_kg"]*self.response.gravity/(4.*self.model["max_thrust_per_rotor_n"]*self.air)
        x[18:26] = rotor
        x[27] = 1.
        return x

    def inputs(self, values, goal, duration):
        q, qv, qa = values
        n = len(q)
        after = np.arange(n, dtype=np.int64)*self.dt_ns*1e-9 > duration
        elapsed = np.full(n, self.dt)
        elapsed[0] = .001
        # Hold on the command after the first accepted end frame.
        hold = np.r_[False, np.arange(n-1, dtype=np.int64)*self.dt_ns*1e-9 >= duration]
        return np.column_stack((q, np.where(after[:, None], 0., qv), np.where(after[:, None], 0., qa),
                                np.broadcast_to(goal, q.shape), elapsed, hold)).T

    def rollout(self, values, spec, heading, duration, return_states=False):
        q, qv, _ = values
        x = self.initial(q[0], heading)
        request = self.inputs(values, spec["waypoints"][-1], duration)
        out, control, margin = self.forward(len(q)-1)(x, request[:, :-1])
        state = np.column_stack((x, np.asarray(out))).T
        p, v = state[:, :3]*[1., 1., -1.], state[:, 3:6]*[1., 1., -1.]
        stamps = np.arange(len(q), dtype=np.int64)*self.dt_ns
        events = settling_events(stamps, p, v, spec, duration)
        end = events["end_index"]
        if end is None or not np.isfinite(state).all():
            raise ValueError("Invalid forecast")
        quality = metrics(p[:end+1]-q[:end+1], v[:end+1], request[3:6,:end+1].T)
        result = dict(**events, **quality, limited_ticks=int((np.asarray(margin)<0.).sum()))
        if return_states:
            return result, state, np.asarray(control).T
        return result

    def predict(self, curve, return_states=False):
        last = int(np.ceil(curve.duration_s/self.dt)) + int(np.ceil(OBSERVATION["extra_ns"]/self.dt_ns))
        t = np.minimum(np.arange(last+1, dtype=np.int64)*self.dt_ns*1e-9, curve.duration_s)
        values = [curve.sample(t, d) for d in range(3)]
        return self.rollout(values, curve.spec, start_tangent_yaw(curve), curve.duration_s, return_states)

    def gradient(self, path, clock, exponent=12., tail_width=None):
        """Reverse the attitude rollout and clock at fixed ticks, away from switching surfaces.

        A smooth log-sum-exp tail or a high-order mean can guide the search.
        Endpoint, saturation, and P95 checks always use the exported reference.
        """
        spline = clock.spline()
        t = np.arange(0., spline.x[-1]-1e-9, self.dt)
        q, v, a = sampled_reference(path, spline, t)
        x = self.initial(q[0], start_tangent_yaw(path))
        request = self.inputs((q, v, a), path.spec["waypoints"][-1], spline.x[-1])
        end, _, margin = self.forward(len(t)-1)(x, request[:, :-1])
        state = np.column_stack((x, np.asarray(end)))
        if (not np.isfinite(state).all() or np.asarray(margin).min()<0. or exponent<2.
                or (tail_width is not None and tail_width <= 0.)):
            raise ValueError("Invalid or saturated attitude rollout")
        zup = np.array([1., 1., -1.])
        speed = np.linalg.norm(v, axis=1)
        active = speed > .2
        if not active.any():
            raise ValueError("No moving frames")
        tangent = v[active]/speed[active, None]
        err = state[:3, active].T*zup-q[active]
        along = np.sum(tangent*err, axis=1)
        perp = err-along[:, None]*tangent
        mag = np.linalg.norm(perp, axis=1)
        if mag.max() < 1e-9:
            raise ValueError("No usable error signal")
        dp = np.zeros_like(q)
        if tail_width is None:
            loss = np.mean(mag**exponent)**(1./exponent)
            dp[active] = perp*((mag/loss)**(exponent-2)/(len(mag)*loss))[:, None]
        else:
            w = np.exp((mag-mag.max())/tail_width)
            loss = mag.max()+tail_width*np.log(w.mean())
            dp[active] = perp*(w/w.sum()/np.maximum(mag, 1e-12))[:, None]
        seed = np.zeros_like(state)
        seed[:3, :] = (dp*zup).T
        _, ur = self.backward(len(t)-1)(seed[:, -1], state[:, -2::-1],
                                         request[:, -2::-1], seed[:, -2::-1])
        dref = np.zeros_like(request)
        dref[:, :-1] = np.asarray(ur)[:, ::-1]
        dq, dv, da = (dref[i:i+3].T for i in (0, 3, 6))
        dq -= dp
        dv[active] -= dp[active]*(along/speed[active])[:, None]
        phase = np.clip(spline(t), 0., path.duration_s)
        r, b = spline(t, 1)[:, None], spline(t, 2)[:, None]
        first, second, third = (path.sample(phase, d) for d in (1, 2, 3))
        gs = np.sum(dq*first + dv*second*r + da*(third*r**2+second*b), axis=1)
        gr = np.sum(dv*first + 2.*da*second*r, axis=1)
        gb = np.sum(da*first, axis=1)
        gradient, boundary = clock_vjp(clock, t, gs, gr, gb)
        if not np.isfinite(np.r_[gradient, boundary]).all():
            raise ValueError("Invalid timing gradient")
        return dict(loss_m=float(loss), p95_m=float(np.percentile(mag, 95)), samples=len(mag),
                    interval_gradient=gradient.tolist(), boundary_gradient=boundary.tolist())
