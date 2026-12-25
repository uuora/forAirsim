"""Closed-loop timing gradient on a fixed moving set and an unclipped model rollout."""
import numpy as np
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d

from dual_target_control.small_field import start_tangent_yaw
from .closed_loop_model import _integrator
from .time_sensitivity import sampled_reference


def trajectory_vjp(model, d_position):
    """Transpose the exact delayed linear feedback steps on the uniform prediction grid."""
    dt = model.dt
    lag = np.floor(model.delay/dt).astype(int)
    tail = dt-(model.delay-lag*dt)
    fp, fv, fa = _integrator(model.tau, dt)
    tp, tv, ta = _integrator(model.tau, tail)
    # Negative indices account for the fixed hover prehistory in the forward simulation.
    padding = int(lag.max())+1
    du = np.zeros((padding+len(d_position), 3))
    vector = np.arange(3)
    p = d_position[-1].copy()
    v, a = np.zeros((2, 3))
    for i in range(len(d_position)-2, -1, -1):
        first = (.5*dt**2-fp)*p + (dt-fv)*v + fa*a
        switch = (.5*tail**2-tp)*p + (tail-tv)*v + ta*a
        k = i+padding-lag
        du[k-1, vector] += model.gain*(first-switch)
        du[k, vector] += model.gain*switch
        command = du[i+padding]
        a = fp*p + fv*v + (1.-fa)*a
        v = dt*p + v - model.kv*command
        p = p + d_position[i] - model.kp*command
    du = du[padding:]
    return model.kp*du, model.kv*du, du


def clock_vjp(clock, times, gs, gr, gb):
    """Transpose the clamped spline at fixed elapsed times, including shifted knot times.

    The spline's second derivatives solve a symmetric tridiagonal system. One
    adjoint solve accounts for their dependence on every interval and both rates.
    """
    spline = clock.spline()
    dt = clock.intervals
    n = len(dt)
    if times.min() < 0. or times.max() > spline.x[-1]:
        raise ValueError("Observation outside the clock")
    j = np.searchsorted(spline.x, times, side="right").clip(1, n)-1
    u = times-spline.x[j]
    d = dt[j]
    rate, acc, jerk = (spline(times, order) for order in (1, 2, 3))
    knot = spline(spline.x, 2)
    secant = np.diff(clock.phase)/dt

    def gather(array):
        return np.bincount(j, weights=array, minlength=n)

    next_b = gather((u**3/(6*d)-d*u/6)*gs + (u**2/(2*d)-d/6)*gr + u/d*gb)
    this_b = gather((.5*u**2-u**3/(6*d)-d*u/3)*gs + (u-u**2/(2*d)-d/3)*gr + (1.-u/d)*gb)
    gradient_b = np.r_[this_b, 0.] + np.r_[0., next_b]
    diagonal = 2.*(np.r_[dt, 0.] + np.r_[0., dt])
    matrix = np.vstack((np.r_[0., dt], diagonal, np.r_[dt, 0.]))
    dual = solve_banded((1, 1), matrix, gradient_b)
    slope = -secant/dt-(2.*knot[:-1]+knot[1:])/6.
    direct = gather(slope[j]*(u*gs+gr) - jerk/d*(u**3/6*gs+.5*u**2*gr+u*gb))
    # A longer interval moves the origin of all later pieces.
    shift = gather(rate*gs + acc*gr + jerk*gb)
    previous = np.cumsum(shift[::-1])[::-1]-shift
    implicit = 6.*slope*dual[:-1] + (6.*secant/dt-knot[:-1]-2.*knot[1:])*dual[1:]
    return direct-previous+implicit, np.array([-6.*dual[0], 6.*dual[-1]])


def timing_gradient(path, clock, model, exponent=12.):
    """Differentiate a high-order mean of transverse error. Selection still uses P95."""
    spline = clock.spline()
    t = np.arange(0., spline.x[-1]-1e-9, model.dt)
    q, v, a = sampled_reference(path, spline, t)
    p, _, clipped = model.trajectory(t, q, v, a, start_tangent_yaw(path))
    if clipped or exponent < 2.:
        raise ValueError("Timing derivative requires an unsaturated rollout and exponent >= 2")
    speed = np.linalg.norm(v, axis=1)
    active = speed > .2
    if not active.any():
        raise ValueError("No moving samples")
    unit = v[active]/speed[active, None]
    error = p[active]-q[active]
    along = np.sum(error*unit, axis=1)
    transverse = error-along[:, None]*unit
    mag = np.linalg.norm(transverse, axis=1)
    loss = np.mean(mag**exponent)**(1./exponent)
    if not np.isfinite(loss) or loss < 1e-10:
        raise ValueError("No usable transverse signal")
    dp = np.zeros_like(p)
    dp[active] = transverse*((mag/loss)**(exponent-2)/(len(mag)*loss))[:, None]
    dq, dv, da = trajectory_vjp(model, dp)
    dq -= dp
    dv[active] -= dp[active]*(along/speed[active])[:, None]
    phase = np.clip(spline(t), 0., path.duration_s)
    r, b = spline(t, 1)[:, None], spline(t, 2)[:, None]
    first, second, third = (path.sample(phase, d) for d in (1, 2, 3))
    gs = np.sum(dq*first + dv*second*r + da*(third*r**2+second*b), axis=1)
    gr = np.sum(dv*first + 2.*da*second*r, axis=1)
    gb = np.sum(da*first, axis=1)
    gradient, boundary = clock_vjp(clock, t, gs, gr, gb)
    return dict(loss_m=float(loss), p95_m=float(np.percentile(mag, 95)), samples=int(active.sum()),
                interval_gradient=gradient.tolist(), boundary_gradient=boundary.tolist())


def time_prices(clock, gradient, sigma_s=.16):
    """Suppress high-frequency search directions using a physical-time Gaussian."""
    t = np.cumsum(clock.intervals)-.5*clock.intervals
    grid = np.linspace(0., clock.intervals.sum(), 1001)
    signal = np.interp(grid, t, gradient["interval_gradient"])
    filtered = gaussian_filter1d(signal, sigma_s/grid[1])
    values = np.interp(t, grid, filtered)
    values -= np.average(values, weights=clock.intervals)
    return values/max(1e-9, np.max(np.abs(values)))
