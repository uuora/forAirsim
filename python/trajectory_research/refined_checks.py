"""Independent export checks for a cubic clock with extra near-rest knots."""
import numpy as np
from numpy.polynomial import polynomial as poly
from scipy.optimize import brentq

from .g4_dynamics import multiply, witness
from .toppquad import NODE_COUNT


def check_refined_dynamics(path, clock, model, final):
    """Reconstruct both pinned witnesses at their true times on the refined cubic."""
    anchors = np.linspace(0., path.duration_s, NODE_COUNT)
    s = np.asarray(clock.phase)
    if (s.ndim != 1 or not np.all(np.diff(s) > 0.) or not np.isin(anchors, s).all()
            or s[0] != 0. or s[-1] != path.duration_s):
        raise ValueError("Missing, unordered or moved phase anchor")
    spline = clock.spline()
    times = spline.x[np.searchsorted(s, anchors)]
    if (abs(final.duration_s-times[-1]) > 1e-8
            or not np.allclose(spline(times), anchors, rtol=0., atol=1e-10)):
        raise ValueError("Clock endpoints or anchor times changed")
    # Extra knots must not change the phase spacing used by the author's model.
    ds = anchors[1]
    h = spline(times, 1)**2
    dh = np.diff(h)/ds
    v, a = path.sample(anchors, 1), path.sample(anchors, 2)
    raw = a*h[:, None]
    forward = raw[:-1] + .5*v[:-1]*dh[:, None]
    backward = raw[1:] + .5*v[1:]*dh[:, None]
    acc = raw + v*spline(times, 2)[:, None]
    for order, value in enumerate((path.sample(anchors), v*np.sqrt(h[:, None]), acc)):
        actual = final.sample(np.minimum(times, final.duration_s), order)
        if not np.allclose(actual, value, rtol=0., atol=1e-6):
            raise ValueError("Exported motion differs at the original anchors")
    limits = path.spec["small_field"]
    speed = np.linalg.norm(v, axis=1)
    cap = np.where(speed >= .001, np.minimum(100., (limits["reference_speed_mps"]
                   / np.maximum(speed, .001))**2), 1.)
    g2 = witness(np.vstack((forward, acc[-1])), ds, model)
    cubic = witness(acc, ds, model)
    # h' = 2*d²s/dt² is affine on each piece, so knots suffice for this bound.
    excess = dict(h=float(np.max(h-cap)), dh=float(np.max(np.abs(dh))-50.),
                  continuous_dh=float(2.*np.max(abs(spline(spline.x, 2)))-50.),
                  acceleration=float(max(np.linalg.norm(x, axis=1).max() for x in
                                     (acc, forward, backward))-limits["reference_acceleration_mps2"]))
    if not np.isfinite(list(excess.values())).all():
        raise ValueError("Non-finite acceleration or clock")
    return dict(passed=bool(g2["passed"] and cubic["passed"] and max(excess.values()) <= 1e-6),
                g2=g2, cubic=cubic, signed_excess=excess, h=h.tolist(), times_s=times.tolist(),
                rotor_thrust_step_limit_n=None, torque_equation="pinned_G2_phase",
                attitude_gauge="minimum tilt, no z quaternion component", nodes=NODE_COUNT,
                clock_nodes=len(s))


def smooth_rotors(acceleration, jerk, snap, model):
    """Smooth-piece time-domain diagnostic in ENU, FLU. No impulse at a join is modelled."""
    v = np.asarray(acceleration)[:, [1, 0, 2]] + [0., 0., model["nominal_gravity_mps2"]]
    dv = np.asarray(jerk)[:, [1, 0, 2]]
    ddv = np.asarray(snap)[:, [1, 0, 2]]
    size = np.linalg.norm(v, axis=1, keepdims=True)
    n = v/size
    ds = np.sum(n*dv, axis=1, keepdims=True)
    dn = (dv - n*ds)/size
    dds = np.sum(dn*dv + n*ddv, axis=1, keepdims=True)
    ddn = (ddv - n*dds - 2*dn*ds)/size
    w = np.sqrt(.5*(1.+n[:, 2:]))
    dw = dn[:, 2:]/(4.*w)
    ddw = ddn[:, 2:]/(4.*w) - dw**2/w

    def axis(z):
        return z[:, [1, 0, 2]]*[-1., 1., 0.]

    xyz = axis(n)/(2.*w)
    dxyz = (axis(dn)*.5-xyz*dw)/w
    ddxyz = (axis(ddn)*.5-xyz*ddw-2.*dxyz*dw)/w
    inverse = np.column_stack((w, -xyz))
    omega = 2.*multiply(inverse, np.column_stack((dw, dxyz)))[:, 1:]
    alpha = 2.*multiply(inverse, np.column_stack((ddw, ddxyz)))[:, 1:]
    inertia = np.asarray(model["inertia_diag_kgm2"])
    torque = inertia*alpha + np.cross(omega, inertia*omega)
    wrench = np.column_stack((model["mass_kg"]*size, torque))
    return np.linalg.solve(model["thrust_allocation_flu"], wrench.T).T


def _bracket_roots01(c):
    """Isolate roots between stationary points, including tangencies."""
    if len(c) < 2:
        return np.empty(0)
    c = c / np.max(np.abs(c))
    # On [0,1] the tail cannot compensate a larger constant term.
    if abs(c[0]) > np.sum(abs(c[1:])) * (1. + len(c)*np.finfo(float).eps):
        return np.empty(0)
    grid = np.r_[0., _bracket_roots01(poly.polyder(c)), 1.]
    values = poly.polyval(grid, c)
    err = 4.*len(c)*np.finfo(float).eps*poly.polyval(grid, abs(c))
    points = list(grid[1:-1][abs(values[1:-1]) <= err[1:-1]])
    for i in np.flatnonzero(np.signbit(values[:-1]) != np.signbit(values[1:])):
        if values[i] != 0. and values[i+1] != 0.:
            points.append(brentq(poly.polyval, grid[i], grid[i+1], args=(c,), xtol=1e-14))
    return np.unique([x for x in points if 0. < x < 1.])


def roots01(coefficients):
    """Interior extrema use the original polynomial, never a substitute grid."""
    c = np.asarray(coefficients, dtype=float)
    if c.ndim != 1 or not np.isfinite(c).all():
        raise ValueError("Expected finite polynomial coefficients")
    # Removing a factor of x leaves every interior root unchanged.
    c = np.trim_zeros(c)
    if len(c) < 2:
        return np.empty(0)
    with np.errstate(under="ignore"):
        c = np.trim_zeros(c / np.max(abs(c)))
        if len(c) < 2:
            return np.empty(0)
        # A common scale does not change c[:-1]/c[-1]. A near-zero
        # highest coefficient can overflow the companion matrix even then.
        if abs(c[-1]) < np.sqrt(np.finfo(float).tiny):
            return _bracket_roots01(c)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                roots = poly.polyroots(c)
        except (FloatingPointError, np.linalg.LinAlgError, ValueError):
            return _bracket_roots01(c)
        if not np.isfinite(roots).all():
            return _bracket_roots01(c)
    return roots.real[(abs(roots.imag) < 1e-7) & (roots.real > 0.) & (roots.real < 1.)]


def dot_poly(a, b):
    return sum((np.convolve(x, y) for x, y in zip(a.T, b.T, strict=True)))


def norm_peak(coefficients):
    interior = roots01(poly.polyder(dot_poly(coefficients, coefficients)))
    return float(np.linalg.norm(poly.polyval(np.r_[0., interior, 1.], coefficients), axis=0).max())


def edge_metrics(velocity, acceleration, jerk, snap, sign):
    """Measure actual speed lost while launching or regained in the final approach."""
    speed_sq = dot_poly(velocity, velocity)
    power = dot_poly(velocity, acceleration)
    changes = np.sort(np.r_[0., roots01(power), 1.])
    speed = np.linalg.norm(poly.polyval(changes, velocity), axis=0)
    reverse = np.maximum(-sign*np.diff(speed), 0.)
    derivative = poly.polysub(2.*poly.polymul(poly.polyder(power), speed_sq),
                              poly.polymul(power, poly.polyder(speed_sq)))
    trial = np.r_[np.linspace(0., 1., 17), roots01(derivative)]
    v = poly.polyval(trial, velocity)
    norm = np.linalg.norm(v, axis=0)
    tangential = np.sum(v*poly.polyval(trial, acceleration), axis=0)/np.maximum(norm, 1e-10)
    return dict(speed_variation_against_motion_mps=float(reverse.sum()),
                max_speed_mps=float(speed.max()), max_opposing_accel_mps2=max(0., float((-sign*tangential).max())),
                max_jerk_mps3=norm_peak(jerk), max_snap_mps4=norm_peak(snap))


def check_pieces(curve, anchor_times, model, samples=17):
    """Polynomial near-rest extrema and a separate time-domain rotor sampling check."""
    if samples < 3 or len(anchor_times) != NODE_COUNT:
        raise ValueError("Expected the pinned clock times and at least three samples per piece")
    edge = {"launch": [], "approach": []}
    grid = np.linspace(0., 1., samples)
    derivatives = []
    for end, piece in zip(curve.ends, curve.segments, strict=True):
        coeffs = [poly.polyder(piece.coefficients, d, scl=1./piece.duration_s) for d in range(1, 5)]
        derivatives.append(np.stack([poly.polyval(grid, c).T for c in coeffs[1:]]))
        if end <= anchor_times[3]+1e-9:
            edge["launch"].append(edge_metrics(*coeffs, 1.))
        if end-piece.duration_s >= anchor_times[-4]-1e-9:
            edge["approach"].append(edge_metrics(*coeffs, -1.))
    rotor = smooth_rotors(*np.concatenate(derivatives, axis=1), model)
    if not np.isfinite(rotor).all() or not all(edge.values()):
        raise ValueError("Invalid rotor or near-rest diagnostics")
    stats = {key: {k: (sum if k.startswith("speed_variation") else max)(x[k] for x in records)
                   for k in records[0]} for key, records in edge.items()}
    if not all(np.isfinite(list(row.values())).all() for row in stats.values()):
        raise ValueError("Non-finite near-rest extrema")
    stats["time_domain_rotors"] = dict(samples_per_piece=samples, samples=len(rotor),
        min_n=float(rotor.min()), max_n=float(rotor.max()), includes_both_sides=True,
        passed=bool(rotor.min() >= 0. and rotor.max() <= model["max_thrust_per_rotor_n"]),
        description="minimum tilt gauge, smooth pieces only, no jump impulses or actual motor readings")
    return stats
