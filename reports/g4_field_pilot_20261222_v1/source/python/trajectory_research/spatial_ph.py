"""Spatial C2 quintic PH interpolation via a C1 quaternion spline."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BSpline
from scipy.optimize import minimize


# Symmetric forms for the three components of Q i Q*, scalar first.
HOPF = np.array([
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]],
    [[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]],
    [[0, 0, -1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, 1, 0, 0]],
])


def lift_velocities(velocities):
    quaternions = []
    previous = None
    for velocity in velocities.reshape(-1, 3):
        speed = np.linalg.norm(velocity)
        if speed < 1e-12:
            quaternions.append(np.zeros(4))
            continue
        x, y, z = velocity / speed
        unit = np.array([1 + x, 0., -z, y])
        length = np.linalg.norm(unit)
        unit = unit / length if length > 1e-12 else np.array([0., 0., 1., 0.])
        if previous is not None:
            # The right phase leaves the Hopf image invariant.
            right_i = unit[[1, 0, 3, 2]] * [-1., 1., 1., -1.]
            phase = np.array([previous @ unit, previous @ right_i])
            length = np.linalg.norm(phase)
            if length > 1e-12:
                unit = (phase[0] * unit + phase[1] * right_i) / length
        previous = unit
        quaternions.append(np.sqrt(speed) * unit)
    return np.asarray(quaternions)


def spatial_ph(points, times):
    widths = np.diff(times)
    count = len(widths)
    knots = np.r_[[times[0]] * 2, times, [times[-1]] * 2]
    # Zero endpoint quaternion controls give both zero velocity and zero acceleration.
    spline = BSpline(knots, np.eye(count + 2)[:, 1:-1], 2)
    nodes, weights = leggauss(3)
    u = (nodes + 1) / 2
    sample_times = times[:-1, None] + widths[:, None] * u
    basis = spline(sample_times)
    gram = np.einsum("sqi,sqj,s,q->sij", basis, basis, widths, weights / 2)
    chords = np.diff(points, axis=0)
    lengths = np.linalg.norm(chords, axis=1)

    # Quintic Hermite velocities supply the initial guess for the nonlinear solve.
    tangents = np.vstack([np.zeros(3), (points[2:] - points[:-2]) / (times[2:] - times[:-2])[:, None],
                          np.zeros(3)])
    velocities = (30 * u**2 * (1 - u)**2)[None, :, None] * (chords / widths[:, None])[:, None, :]
    velocities += (1 - 18*u**2 + 32*u**3 - 15*u**4)[None, :, None] * tangents[:-1, None, :]
    velocities += (-12*u**2 + 28*u**3 - 15*u**4)[None, :, None] * tangents[1:, None, :]
    initial = np.linalg.lstsq(basis.reshape(-1, count), lift_velocities(velocities), rcond=None)[0].ravel()

    def residual(values):
        quaternion = values.reshape(-1, 4)
        displacement = np.einsum("sij,ia,kab,jb->sk", gram, quaternion, HOPF, quaternion, optimize=True)
        return ((displacement - chords) / lengths[:, None]).ravel()

    def jacobian(values):
        gradient = 2 * np.einsum("sij,kab,jb->skia", gram, HOPF, values.reshape(-1, 4), optimize=True)
        return (gradient / lengths[:, None, None, None]).reshape(3 * count, -1)

    def objective(values):
        difference = values - initial
        return .5 * (difference @ difference), difference

    result = minimize(objective, initial, jac=True, method="SLSQP",
                      constraints={"type": "eq", "fun": residual, "jac": jacobian},
                      options={"maxiter": 150, "ftol": 1e-12})
    if not np.isfinite(result.x).all() or np.max(np.abs(residual(result.x))) > 1e-10:
        raise ValueError(f"三维 C² 五次 PH 样条未能插值全部航点：{result.message}")

    quaternion = result.x.reshape(-1, 4)
    powers = np.stack([
        spline(times[:-1]) @ quaternion,
        widths[:, None] * (spline(times[:-1], nu=1) @ quaternion),
        widths[:, None]**2 / 2 * (spline(sample_times[:, 1], nu=2) @ quaternion),
    ], axis=1)
    hodograph = np.zeros((count, 5, 3))
    products = np.einsum("sia,kab,sjb->sijk", powers, HOPF, powers)
    for order in range(3):
        hodograph[:, order:order+3] += products[:, order]
    pieces = np.concatenate([points[:-1, None, :],
                             widths[:, None, None] * hodograph / np.arange(1, 6)[None, :, None]], axis=1)
    return times, pieces, dict(quaternion_power_coefficients=powers.tolist(), solver_iterations=int(result.nit))
