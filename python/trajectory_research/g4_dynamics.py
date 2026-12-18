"""Reconstruct a discrete TOPPQuad witness from a final cubic phase clock."""
import numpy as np

from .toppquad import NODE_COUNT


def multiply(q, r):
    a, u = q[:, :1], q[:, 1:]
    b, v = r[:, :1], r[:, 1:]
    return np.column_stack(((a*b).ravel() - np.sum(u*v, axis=1), a*v + b*u + np.cross(u, v)))


def witness(acceleration, ds, model):
    """ENU and FLU. The yaw gauge is free in the pinned discrete equations."""
    g = model["nominal_gravity_mps2"]
    mass = model["mass_kg"]
    inertia = np.asarray(model["inertia_diag_kgm2"])
    mapping = np.asarray(model["thrust_allocation_flu"])
    f = acceleration[:, [1, 0, 2]] + [0., 0., g]
    size = np.linalg.norm(f, axis=1)
    n = f / size[:, None]
    scalar = np.sqrt(.5 * (1. + n[:, 2]))
    q = np.column_stack((scalar, -n[:, 1]/(2*scalar), n[:, 0]/(2*scalar), np.zeros(len(n))))
    relative = multiply(q[:-1] * [1., -1., -1., -1.], q[1:])
    w = np.vstack((2. * relative[:, 1:] / (ds * relative[:, :1]), np.zeros(3)))
    dw = np.diff(w, axis=0) / ds
    # Match the enabled G2 torque equation. w is per unit of path phase.
    torque = inertia * (dw + np.cross(w[:-1], w[:-1] * inertia))
    thrust = np.linalg.solve(mapping, np.column_stack((mass * size[:-1], torque)).T).T
    hover = mass * g / 4.
    thrust = np.vstack((thrust, np.full(4, hover)))
    controls = thrust @ mapping.T
    step = q[:-1] + .5 * ds * multiply(q[:-1], np.column_stack((np.zeros(len(w)-1), w[:-1])))
    step /= np.linalg.norm(step, axis=1)[:, None]
    z = multiply(multiply(q, np.tile([0., 0., 0., 1.], (len(q), 1))),
                 q * [1., -1., -1., -1.])[:, 1:]
    residual = dict(q=np.max(abs(step-q[1:])), force_n=np.max(abs(controls[:, :1]*z-mass*f)),
                    torque_nm=np.max(abs(controls[:-1, 1:]-torque)))
    limits = dict(rotor_min=-thrust.min(), rotor_max=thrust.max()-model["max_thrust_per_rotor_n"],
                  hover_n=np.max(abs(thrust[[0, -1]]-hover))-.001,
                  dw=np.max(abs(dw))-10., w_edge=np.max(abs(w[[0, -1]]))-.01,
                  dw_initial=np.max(abs(dw[0]))-.1, dw_final=np.max(abs(dw[-1]))-.01,
                  quaternion=max(-scalar.min(), .766-scalar[0], scalar.max()-1.))
    if not np.isfinite([*residual.values(), *limits.values()]).all():
        raise ValueError("Non-finite discrete dynamics")
    return dict(passed=bool(max(residual.values()) <= 1e-7 and max(limits.values()) <= 1e-6),
                residual=residual, signed_excess=limits, min_n=float(thrust.min()), max_n=float(thrust.max()),
                q_wxyz=q.tolist(), w_phase=w.tolist(), rotor_n=thrust.tolist())


def check_dynamics(path, clock, model, final=None):
    """Check both forward h differences (G2) and actual cubic-clock node accelerations."""
    s = np.linspace(0., path.duration_s, NODE_COUNT)
    ds = s[1]
    if not np.allclose(s, clock.phase, atol=1e-10, rtol=0.):
        raise ValueError("Expected the common phase grid")
    spline = clock.spline()
    t = spline.x
    rate = spline(t, 1)
    h = rate**2
    dh = np.diff(h) / ds
    v, a = path.sample(s, 1), path.sample(s, 2)
    limits = path.spec["small_field"]
    speed = np.linalg.norm(v, axis=1)
    cap = np.where(speed >= .001, np.minimum(100., (limits["reference_speed_mps"]/np.maximum(speed,.001))**2), 1.)
    acc = a*h[:, None] + v*spline(t, 2)[:, None]
    if final is not None:
        if np.max(abs(acc-final.sample(np.minimum(t, final.duration_s), 2))) > 1e-6:
            raise ValueError("Inconsistent acceleration after export")
    forward = a[:-1]*h[:-1, None] + v[:-1]*.5*dh[:, None]
    backward = a[1:]*h[1:, None] + v[1:]*.5*dh[:, None]
    g2 = witness(np.vstack((forward, acc[-1])), ds, model)
    physical = witness(acc, ds, model)
    excess = dict(h=np.max(h-cap), dh=np.max(abs(dh))-50.,
                  acceleration=max(np.linalg.norm(x, axis=1).max() for x in
                                   (acc, forward, backward))-limits["reference_acceleration_mps2"])
    return dict(passed=bool(g2["passed"] and physical["passed"] and max(excess.values()) <= 1e-6),
                g2=g2, cubic=physical, signed_excess=excess, h=h.tolist(), times_s=t.tolist(),
                rotor_thrust_step_limit_n=None, torque_equation="pinned_G2_phase",
                attitude_gauge="minimum tilt, no z quaternion component", nodes=NODE_COUNT)
