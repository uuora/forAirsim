"""Refine the clock near rest, retaining both original 100-node witnesses."""
import numpy as np

from .g4_junctions import junctions
from .g4_solver import JointClock, JointSolver, impose_dynamics
from .time_sensitivity import _event_time
from .toppquad import NODE_COUNT, author_solver


def fourth_derivative(path, phase):
    """Right limits from the original PH polynomial, in path phase units."""
    z = np.asarray(phase)
    which = np.searchsorted(path.ends, z, side="right").clip(0, len(path.segments)-1)
    out = np.empty(z.shape+(3,))
    for i in np.unique(which):
        piece = path.segments[i]
        start = path.ends[i-1] if i else 0.
        u = (z[which == i]-start)/piece.duration_s
        coeffs = np.polynomial.polynomial.polyder(piece.coefficients, 4, scl=1./piece.duration_s)
        out[which == i] = np.polynomial.polynomial.polyval(u, coeffs).T
    return out


def launch_grid(anchors, splits, end_splits=1):
    if any(type(n) is not int or n < 1 for n in (splits, end_splits)):
        raise ValueError("Expected a positive subdivision count")
    anchors = np.asarray(anchors, dtype=float)
    if (anchors.ndim != 1 or len(anchors) < 7 or not np.isfinite(anchors).all()
            or not (np.diff(anchors) > 0.).all()):
        raise ValueError("Expected ordered phase anchors")
    first = np.linspace(anchors[:3], anchors[1:4], splits, endpoint=False, axis=1)
    last = np.linspace(anchors[-4:-1], anchors[-3:], end_splits, endpoint=False, axis=1)
    grid = np.r_[first.ravel(), anchors[3:-4], last.ravel(), anchors[-1]]
    if not np.all(np.diff(grid) > 0.) or not np.isin(anchors, grid).all():
        raise ValueError("Subdivision lost a phase anchor")
    return grid


def subdivide(clock, phase):
    spline = clock.spline()
    if (not np.isin(clock.phase, phase).all() or not (np.diff(phase)>0.).all()
            or phase[0] != clock.phase[0] or phase[-1] != clock.phase[-1]):
        raise ValueError("A subdivision must retain the original knots")
    t = np.array([_event_time(spline, z) for z in phase])
    return JointClock(phase, np.diff(t), tuple(spline(t[[0, -1]], 1)))


class RefinedSolver(JointSolver):
    """Cubic phase with variable endpoint rates. PH endpoints have zero velocity and acceleration."""

    def price_confirmation_delay(self, seed, confirm_s, interval_gradient, boundary_gradient, weight):
        """Charge max(0, linearized confirmation - reference end) in seconds.

        The epigraph variable is free to grow. Neither endpoint has a deadline
        inherited from the original TOPPQuad solution. Configure once, before
        the first solve, on the single-use G4 refinement problem only.
        """
        if hasattr(self, "confirmation_delay"):
            raise ValueError("Confirmation price already set")
        ca, opt = self.ca, self.opti
        dt0 = np.asarray(seed.intervals)
        g = np.asarray(interval_gradient, dtype=float)
        b = np.asarray(boundary_gradient, dtype=float)
        if (g.shape != dt0.shape or b.shape != (2,) or not 0. < weight <= 1.
                or not np.isfinite(np.r_[g, b, confirm_s]).all()):
            raise ValueError("Invalid confirmation time or sensitivity")
        confirm = (float(confirm_s) + ca.dot(ca.DM(g).T, self.dt - ca.DM(dt0).T)
                   + b[0]*(self.rate[0] - seed.boundary_rates[0])
                   + b[1]*(self.rate[-1] - seed.boundary_rates[1]))
        delay = self.confirmation_delay = opt.variable()
        opt.subject_to(delay >= 0.)
        opt.subject_to(delay >= confirm - ca.sum2(self.dt))
        opt.set_initial(delay, max(0., float(confirm_s) - dt0.sum()))
        opt.minimize(opt.f + weight*delay)

    def __init__(self, path, model, splits=6, launch_jerk=12., decel=.15, smooth_phase=False,
                 end_splits=1, snap_limit=None, pulse_penalty=0.):
        author_solver()
        import casadi as ca
        self.ca = ca
        self.path = path
        self.model = model
        opt = self.opti = ca.Opti()
        self.anchors = np.linspace(0., path.duration_s, NODE_COUNT)
        ds = float(self.anchors[1])
        s = self.phase = launch_grid(self.anchors, splits, end_splits)
        fixed = np.searchsorted(s, self.anchors)
        count = int(fixed[3])
        width = np.diff(s)
        step = ca.DM(width).T
        r = self.rate = opt.variable(1, len(s))
        b = self.acceleration = opt.variable(1, len(s))
        dt = self.dt = opt.variable(1, len(s)-1)
        # Exact integration of linearly varying phase acceleration.
        opt.subject_to(r[1:] - r[:-1] == .5 * dt * (b[1:] + b[:-1]))
        opt.subject_to(1. == (dt*(r[1:]+r[:-1])*.5 + dt**2*(b[:-1]-b[1:])/12.)/step)
        opt.subject_to(opt.bounded(step/10., dt, step*25.))
        # All three Bernstein coefficients of the quadratic derivative are positive.
        opt.subject_to(r[:-1] + .5*dt*b[:-1] >= .005)
        # h' = 2 s'' is linear in time on each cubic piece.
        opt.subject_to(opt.bounded(-25., b, 25.))
        rules = path.spec["small_field"]
        vmax, amax = rules["reference_speed_mps"], rules["reference_acceleration_mps2"]
        v = path.sample(s, 1)
        speed = np.linalg.norm(v, axis=1)
        cap = np.where(speed >= .001, np.minimum(10., vmax/np.maximum(speed, .001)), 1.)
        opt.subject_to(opt.bounded(.005, r, ca.DM(cap).T))
        h = r**2
        core = h[fixed.tolist()]
        dh = (core[1:] - core[:-1]) / ds
        opt.subject_to(opt.bounded(-50., dh, 50.))
        tile = lambda x: ca.repmat(x, 3, 1)
        u = ca.DM(v.T)
        curvature = ca.DM(path.sample(s, 2).T)
        raw = curvature * tile(h)
        acc = raw + u * tile(b)
        first, last = fixed[:-1].tolist(), fixed[1:].tolist()
        forward = raw[:, first] + .5 * u[:, first] * tile(dh)
        backward = raw[:, last] + .5 * u[:, last] * tile(dh)
        opt.subject_to(ca.sum1(ca.horzcat(forward, backward)**2) <= amax**2)
        impose_dynamics(ca, opt, ca.horzcat(forward, acc[:, -1]), ds, model)
        impose_dynamics(ca, opt, acc[:, fixed.tolist()], ds, model)
        self.margin = opt.parameter()
        opt.subject_to(ca.sum1(acc**2) <= (amax*self.margin)**2)
        # Collocate at fixed path phases. The inverse cubic is unique by monotonicity.
        self.inner_nodes = []
        c = (b[1:] - b[:-1])/dt

        def check_launch(phase, speed, accel, jerk, sign=1.):
            if launch_jerk is None and decel is None and snap_limit is None:
                return
            tangent = path.sample(phase, 1)
            unit = tangent / np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
            v = ca.DM(tangent.T)
            a = ca.DM(path.sample(phase, 2).T)
            j = ca.DM(path.sample(phase, 3).T)
            physical_acc = a*tile(speed**2) + v*tile(accel)
            physical_jerk = j*tile(speed**3) + 3*a*tile(speed*accel) + v*tile(jerk)
            if launch_jerk is not None:
                opt.subject_to(ca.sum1(physical_jerk**2) <= launch_jerk**2)
            if decel is not None:
                opt.subject_to(sign*ca.sum1(ca.DM(unit.T)*physical_acc) >= -decel)
            if snap_limit is not None:
                fourth = ca.DM(fourth_derivative(path, phase).T)
                snap = (fourth*tile(speed**4) + 6*j*tile(speed**2*accel)
                        + a*tile(3*accel**2 + 4*speed*jerk))
                opt.subject_to(ca.sum1(snap**2) <= snap_limit**2)

        check_launch(s[1:count+1], r[1:count+1], b[1:count+1], c[:count])
        check_launch(s[:count], r[:count], b[:count], c[:count])
        tail = int(fixed[-4])
        if end_splits > 1:
            check_launch(s[tail:-1], r[tail:-1], b[tail:-1], c[tail:], -1.)
            check_launch(s[tail+1:], r[tail+1:], b[tail+1:], c[tail:], -1.)
        if smooth_phase:
            # Bound changes in the thrust direction at the extra launch knots.
            f = acc[:, :count+2] + ca.DM([0., 0., model["nominal_gravity_mps2"]])
            n = f / tile(ca.sqrt(ca.sum1(f**2)))
            dn = (n[:, 1:] - n[:, :-1])/tile(step[:count+1])
            ddn = (dn[:, 1:] - dn[:, :-1])/tile(.5*(step[:count]+step[1:count+1]))
            opt.subject_to(ca.sum1(ddn**2) <= 9.5**2)
        for fraction in (.20, .50, .80):
            z = opt.variable(1, len(s)-1)
            self.inner_nodes.append((z, fraction))
            opt.subject_to(opt.bounded(0., z, 1.))
            tm = dt*z
            opt.subject_to((tm*r[:-1]+.5*tm**2*b[:-1]+tm**3*c/6.)/step == fraction)
            rm = r[:-1] + tm*b[:-1] + .5*tm**2*c
            bm = b[:-1] + tm*c
            check_launch(s[:count]+width[:count]*fraction, rm[:count], bm[:count], c[:count])
            if end_splits > 1:
                check_launch(s[tail:-1]+width[tail:]*fraction, rm[tail:], bm[tail:], c[tail:], -1.)
            vm = ca.DM(path.sample(s[:-1]+width*fraction, 1).T)
            am = ca.DM(path.sample(s[:-1]+width*fraction, 2).T)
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
            fraction = float((join.phase-s[i])/width[i])
            if min(fraction, 1.-fraction) < 1e-10:
                raise ValueError("Coincident phase and geometry knots require a combined jump")
            ratio = opt.variable()
            self.fractions.append((ratio, fraction))
            opt.subject_to(opt.bounded(0., ratio, 1.))
            t = dt[i]*ratio
            opt.subject_to((r[i]*t+.5*b[i]*t**2+c[i]*t**3/6.)/width[i] == fraction)
            rate = r[i]+b[i]*t+.5*c[i]*t**2
            accel = ca.DM(join.second)*rate**2 + ca.DM(join.tangent)*(b[i]+c[i]*t)
            opt.subject_to(ca.sumsqr(accel) <= (amax*self.margin)**2)
            opt.subject_to(rate * join.norm <= vmax*self.margin)
            delta = ca.DM(join.jump)*rate**3
            f = gravity + accel
            angular = ca.horzcat(angular, ca.sumsqr(ca.cross(f, delta))/ca.sumsqr(f)**2)
            jerk = ca.horzcat(jerk, ca.sumsqr(delta)/model["nominal_gravity_mps2"]**2)
        objective = ca.dot(self.price, dt) + self.trust * ca.sumsqr((dt-self.goal)/ds)
        if pulse_penalty:
            # Penalize variation of physical acceleration on very short launch pieces.
            delta = acc[:, 1:count+1] - acc[:, :count]
            objective += pulse_penalty*ca.sum2(ca.sum1(delta**2)/dt[:count])
        # For a fixed path the normal acceleration is p''_normal times the
        # squared phase rate. Weight extended high loads where the forecast
        # reports lateral errors. Use the interior of each phase interval.
        m = s[:-1] + .5*width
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
