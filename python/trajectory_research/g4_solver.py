"""Joint constrained retiming of PH paths with the pinned G2 discrete model."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.interpolate import CubicSpline

from .g4_junctions import junctions
from .time_sensitivity import Clock
from .toppquad import NODE_COUNT, author_solver


@dataclass
class JointClock(Clock):
    boundary_rates: tuple

    def spline(self):
        t = np.r_[0., np.cumsum(self.intervals)]
        spline = CubicSpline(t, self.phase, bc_type=tuple((1, x) for x in self.boundary_rates),
                             extrapolate=False)
        critical = spline.derivative(2).roots(extrapolate=False)
        if np.min(spline(np.r_[t, critical[np.isfinite(critical)]], 1)) <= 0.:
            raise ValueError("Nonmonotone clock")
        return spline


def impose_dynamics(ca, opt, a, ds, model):
    """Eliminate quaternion, Euler phase rate and motors through a free yaw gauge."""
    f = a[[1, 0, 2], :] + ca.DM([0., 0., model["nominal_gravity_mps2"]])
    size = ca.sqrt(ca.sum1(f**2))
    z = f / ca.repmat(size, 3, 1)
    scalar = ca.sqrt((1. + z[2, :]) / 2.)
    q = ca.vertcat(-z[1, :]/(2*scalar), z[0, :]/(2*scalar), 0.*scalar)
    l, r = q[:, :-1], q[:, 1:]
    num = (ca.repmat(scalar[:, :-1], 3, 1)*r - ca.repmat(scalar[:, 1:], 3, 1)*l
           - ca.cross(l, r, 1))
    den = scalar[:, :-1]*scalar[:, 1:] + ca.sum1(l*r)
    omega = ca.horzcat((2./ds)*num/ca.repmat(den, 3, 1), ca.DM.zeros(3, 1))
    dw = (omega[:, 1:] - omega[:, :-1]) / ds
    J = ca.diag(ca.DM(model["inertia_diag_kgm2"]))
    w = omega[:, :-1]
    torque = J @ (dw + ca.cross(w, J @ w, 1))
    control = ca.vertcat(model["mass_kg"]*size[:, :-1], torque)
    mapping = np.asarray(model["thrust_allocation_flu"])
    thrust = ca.DM(np.linalg.inv(mapping)) @ control
    hover = model["mass_kg"] * model["nominal_gravity_mps2"] / 4.
    opt.subject_to(opt.bounded(0., ca.vec(thrust), model["max_thrust_per_rotor_n"]))
    opt.subject_to(opt.bounded(-1., (thrust[:, 0]-hover)*1000., 1.))
    opt.subject_to(opt.bounded(-10., ca.vec(dw), 10.))
    opt.subject_to(opt.bounded(-1., omega[:, 0]*100., 1.))
    opt.subject_to(opt.bounded(-1., dw[:, 0]*10., 1.))
    opt.subject_to(opt.bounded(-1., dw[:, -1]*100., 1.))


class JointSolver:
    """Cubic phase with variable endpoint rates. PH endpoints have zero velocity and acceleration."""

    def __init__(self, path, model):
        author_solver()
        import casadi as ca
        self.ca = ca
        self.path = path
        self.model = model
        opt = self.opti = ca.Opti()
        s = self.phase = np.linspace(0., path.duration_s, NODE_COUNT)
        ds = float(s[1])
        r = self.rate = opt.variable(1, len(s))
        b = self.acceleration = opt.variable(1, len(s))
        dt = self.dt = opt.variable(1, len(s)-1)
        # Exact integration of linearly varying phase acceleration.
        opt.subject_to(r[1:] - r[:-1] == .5 * dt * (b[1:] + b[:-1]))
        opt.subject_to(1. == (dt*(r[1:]+r[:-1])*.5 + dt**2*(b[:-1]-b[1:])/12.)/ds)
        opt.subject_to(opt.bounded(ds/10., dt, ds*25.))
        # All three Bernstein coefficients of the quadratic derivative are positive.
        opt.subject_to(r[:-1] + .5*dt*b[:-1] >= .005)
        rules = path.spec["small_field"]
        vmax, amax = rules["reference_speed_mps"], rules["reference_acceleration_mps2"]
        v = path.sample(s, 1)
        speed = np.linalg.norm(v, axis=1)
        cap = np.where(speed >= .001, np.minimum(10., vmax/np.maximum(speed, .001)), 1.)
        opt.subject_to(opt.bounded(.005, r, ca.DM(cap).T))
        h = r**2
        dh = (h[1:] - h[:-1]) / ds
        opt.subject_to(opt.bounded(-50., dh, 50.))
        tile = lambda x: ca.repmat(x, 3, 1)
        u = ca.DM(v.T)
        curvature = ca.DM(path.sample(s, 2).T)
        raw = curvature * tile(h)
        acc = raw + u * tile(b)
        forward = raw[:, :-1] + .5 * u[:, :-1] * tile(dh)
        backward = raw[:, 1:] + .5 * u[:, 1:] * tile(dh)
        opt.subject_to(ca.sum1(ca.horzcat(forward, backward)**2) <= amax**2)
        impose_dynamics(ca, opt, ca.horzcat(forward, acc[:, -1]), ds, model)
        impose_dynamics(ca, opt, acc, ds, model)
        self.margin = opt.parameter()
        opt.subject_to(ca.sum1(acc**2) <= (amax*self.margin)**2)
        # Collocate at fixed path phases. The inverse cubic is unique by monotonicity.
        self.inner_nodes = []
        c = (b[1:] - b[:-1])/dt
        for fraction in (.20, .50, .80):
            z = opt.variable(1, len(s)-1)
            self.inner_nodes.append((z, fraction))
            opt.subject_to(opt.bounded(0., z, 1.))
            tm = dt*z
            opt.subject_to((tm*r[:-1]+.5*tm**2*b[:-1]+tm**3*c/6.)/ds == fraction)
            rm = r[:-1] + tm*b[:-1] + .5*tm**2*c
            bm = b[:-1] + tm*c
            vm = ca.DM(path.sample(s[:-1]+ds*fraction, 1).T)
            am = ca.DM(path.sample(s[:-1]+ds*fraction, 2).T)
            opt.subject_to(ca.sum1((am*tile(rm**2) + vm*tile(bm))**2) <= (amax*self.margin)**2)
            opt.subject_to(ca.sum1((vm*tile(rm))**2) <= (vmax*self.margin)**2)
        opt.subject_to(ca.sum1((u*tile(r))**2) <= (vmax*self.margin)**2)
        self.goal = opt.parameter(1, len(s)-1)
        self.price = opt.parameter(1, len(s)-1)
        self.exposure = opt.parameter(1, len(s)-1)
        self.alpha = opt.parameter()
        self.trust = opt.parameter()
        self.beta = opt.parameter()
        self.budget = opt.parameter()
        self.jerk_budget = opt.parameter()
        self.envelope = opt.parameter(1, len(s))
        opt.subject_to(ca.sum1((u*tile(r))**2) <= self.envelope**2)
        self.total = opt.parameter()
        self.joins = junctions(path, model["nominal_gravity_mps2"])
        self.fractions = []
        gravity = ca.DM([0., 0., model["nominal_gravity_mps2"]])
        # Clock knots and path knots can have distinct one-sided jerk jumps.
        jumps = tile(c[1:]-c[:-1]) * u[:, 1:-1]
        forces = acc[:, 1:-1] + gravity
        angular = ca.sum1(ca.cross(forces, jumps, 1)**2)/ca.sum1(forces**2)**2
        jerk = ca.sum1(jumps**2)/model["nominal_gravity_mps2"]**2
        for join in self.joins:
            i = int(np.searchsorted(s, join.phase) - 1)
            fraction = float((join.phase-s[i])/ds)
            if min(fraction, 1.-fraction) < 1e-10:
                raise ValueError("Coincident phase and geometry knots require a combined jump")
            ratio = opt.variable()
            self.fractions.append((ratio, fraction))
            opt.subject_to(opt.bounded(0., ratio, 1.))
            t = dt[i]*ratio
            opt.subject_to((r[i]*t+.5*b[i]*t**2+c[i]*t**3/6.)/ds == fraction)
            rate = r[i]+b[i]*t+.5*c[i]*t**2
            accel = ca.DM(join.second)*rate**2 + ca.DM(join.tangent)*(b[i]+c[i]*t)
            opt.subject_to(ca.sumsqr(accel) <= (amax*self.margin)**2)
            opt.subject_to(rate * join.norm <= vmax*self.margin)
            delta = ca.DM(join.jump)*rate**3
            f = gravity + accel
            angular = ca.horzcat(angular, ca.sumsqr(ca.cross(f, delta))/ca.sumsqr(f)**2)
            jerk = ca.horzcat(jerk, ca.sumsqr(delta)/model["nominal_gravity_mps2"]**2)
        objective = ca.dot(self.price, dt) + self.trust * ca.sumsqr((dt-self.goal)/ds)
        # For a fixed path the normal acceleration is p''_normal times the
        # squared phase rate. Weight extended high loads where the forecast
        # reports lateral errors. Use the interior of each phase interval.
        m = s[:-1] + .5*ds
        tangent = path.sample(m, 1)
        normal = np.linalg.norm(np.cross(tangent, path.sample(m, 2)), axis=1)
        normal /= np.maximum(np.linalg.norm(tangent, axis=1), 1e-10)
        half = self.inner_nodes[1][0]*dt
        middle_speed = r[:-1] + half*b[:-1] + .5*half**2*c
        load = middle_speed**2 * ca.DM(normal/amax).T
        objective += ca.dot(self.exposure, dt * load**6)
        opt.subject_to(ca.sum2(dt) <= self.total)
        opt.subject_to(angular <= self.budget**2)
        opt.subject_to(jerk <= self.jerk_budget**2)
        opt.minimize(objective + self.alpha * ca.sum2(angular) + self.beta * ca.sum2(jerk))
        opt.solver("ipopt", dict(expand=True, print_time=False), dict(
            print_level=0, sb="yes", max_iter=350, tol=1e-8, acceptable_tol=1e-6,
            bound_relax_factor=0., mu_strategy="adaptive"))

    def optimize(self, initial, weights=None, angular=0., jerk=0., budget=30., margin=.995, total=None,
                 jerk_budget=30., envelope=None, trust=.02, exposure=None):
        opt = self.opti
        spline = initial.spline()
        for key, value in ((self.alpha, angular), (self.beta, jerk), (self.budget, budget),
                           (self.jerk_budget, jerk_budget), (self.margin, margin), (self.trust, trust),
                           (self.total, total or self.path.duration_s*4)):
            opt.set_value(key, value)
        opt.set_value(self.envelope, np.full((1, len(self.phase)), 2.) if envelope is None
                      else np.asarray(envelope).reshape(1, -1))
        opt.set_value(self.exposure, np.zeros((1, len(self.phase)-1)) if exposure is None
                      else np.asarray(exposure).reshape(1, -1))
        opt.set_value(self.goal, initial.intervals.reshape(1, -1))
        opt.set_value(self.price, np.ones((1, len(initial.intervals))) if weights is None
                      else np.asarray(weights).reshape(1, -1))
        opt.set_initial(self.dt, initial.intervals.reshape(1, -1))
        opt.set_initial(self.rate, np.maximum(.05, spline(spline.x, 1)).reshape(1, -1))
        opt.set_initial(self.acceleration, spline(spline.x, 2).reshape(1, -1))
        for var, fraction in self.inner_nodes+self.fractions:
            opt.set_initial(var, fraction)
        start = perf_counter()
        try:
            sol = opt.solve()
        except RuntimeError as exc:
            raise ValueError(str(exc).splitlines()[-1]) from exc
        stats = sol.stats()
        clock = JointClock(self.phase, np.asarray(sol.value(self.dt)).ravel(),
                           tuple(map(float, sol.value(self.rate)[[0, -1]])))
        fitted = clock.spline()
        error = max(np.max(abs(fitted(fitted.x, d)-sol.value(v))) for d, v in
                    ((1, self.rate), (2, self.acceleration)))
        if error > 5e-6:
            raise ValueError(f"Cubic reconstruction error {error}")
        return clock, dict(status=stats["return_status"], iterations=stats["iter_count"],
                           solve_wall_s=perf_counter()-start, objective=float(sol.value(opt.f)),
                           cubic_error=float(error))
