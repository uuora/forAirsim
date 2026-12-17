"""SmallField translational prediction, driven by the geometric outer loop."""
import math

import numpy as np

from dual_target_control.geometric_control import track_zup
from dual_target_control.small_field import start_tangent_yaw
from .model_identification import Response


def metrics(position_error, velocity, reference_velocity):
    """Use every frame for position and the moving frames for the tangent projection."""
    error = np.asarray(position_error)
    speed = np.linalg.norm(reference_velocity, axis=1)
    active = speed > .2
    if not active.any() or not np.isfinite([error, velocity, reference_velocity]).all():
        raise ValueError("No usable moving reference or non-finite trajectory")
    tangent = reference_velocity[active] / speed[active, None]
    transverse = np.linalg.norm(np.cross(tangent, error[active]), axis=1)
    distance = np.linalg.norm(error, axis=1)
    return dict(p95_m=float(np.percentile(transverse, 95)), coverage=float(active.mean()),
                samples=len(speed), active_samples=int(active.sum()),
                rmse_m=float(np.sqrt(np.mean(distance**2))), peak_m=float(distance.max()),
                terminal_error_m=float(distance[-1]), terminal_speed_mps=float(np.linalg.norm(velocity[-1])))


def _integrator(tau, dt):
    # Exact position, velocity and acceleration for constant delayed input.
    response = -np.expm1(-dt / tau)
    return tau * (dt - tau * response), tau * response, response


def _controller_check(p, v, ref, heading, gains):
    # a_command is upstream of the projection on measured attitude. The identity
    # quaternion is used only to read this attitude-independent vector.
    result = track_zup(p, v, [0., 0., 0., 1.], ref, heading, gains)
    return np.array(result["a_command"]) * [1., 1., -1.]


class ClosedLoop:
    def __init__(self, parameters, gains, rules):
        axes = []
        for channel in ("horizontal", "horizontal", "vertical"):
            fields = {k: parameters[channel][k] for k in Response.__dataclass_fields__}
            axes.append(Response(**fields))
        self.tau = np.array([axis.tau_s for axis in axes])
        self.delay = np.array([axis.delay_s for axis in axes])
        self.gain = np.array([axis.gain for axis in axes])
        self.bias = np.array([axis.bias_mps2 for axis in axes])
        self.dt = 1. / rules["control_hz"]
        self.yaw_rate = math.radians(rules["max_yaw_rate_deg_s"])
        self.gains = gains
        self.kp, self.kv = np.array(gains["kp"]), np.array(gains["kv"])
        self.gravity = gains["gravity"]
        self.cone = math.tan(gains["max_tilt_rad"])
        self.max_force = self.gravity * gains["max_throttle"] / gains["hover_throttle"]
        self.min_vertical = gains.get("min_vertical_specific_force", .1 * self.gravity)

    def grid(self, duration):
        return np.r_[np.arange(0., duration - 1e-9, self.dt), duration]

    def forecast(self, curve, verify=True):
        times = self.grid(curve.duration_s)
        reference = [curve.sample(times, d) for d in (0, 1, 2)]
        return self.rollout(times, *reference, heading=start_tangent_yaw(curve), verify=verify)

    def rollout(self, t, q, qv, qa, heading, verify=False):
        p, v, limited = self.trajectory(t, q, qv, qa, heading, verify)
        return dict(**metrics(p - q, v, qv), limited_ticks=limited)

    def trajectory(self, t, q, qv, qa, heading, verify=False):
        """Predict from rest at the planned start. No measured tracking state is used."""
        if (len(t) < 2 or t[0] != 0. or not np.allclose(np.diff(t)[:-1], self.dt)
                or not 0. < t[-1] - t[-2] <= self.dt + 1e-8):
            raise ValueError("Expected a uniform control grid plus the exact end time")
        p, v = np.empty_like(q, dtype=float), np.empty_like(q, dtype=float)
        p[0], v[0] = q[0], 0.
        a = np.zeros(3)
        lag = np.floor(self.delay / self.dt).astype(int)
        fraction = self.delay - lag * self.dt
        # Prehistory is a hover command. Each delayed interval straddles at most
        # one command change on each axis, including for fractional delays.
        padding = int(lag.max()) + 1
        u = np.zeros((len(t) + padding, 3))
        indices = np.arange(3)
        previous = padding - lag - 1
        full = _integrator(self.tau, self.dt)
        tail = _integrator(self.tau, self.dt - fraction)
        holding = True
        initial_heading = heading
        limited = 0
        for i in range(len(t) - 1):
            dt = t[i+1] - t[i]
            wanted = qa[i] - self.kp * (p[i] - q[i]) - self.kv * (v[i] - qv[i])
            fz = self.gravity + wanted[2]
            lateral = math.hypot(wanted[0], wanted[1])
            clipped = (math.hypot(*wanted) > self.gains["max_acceleration"] or fz < self.min_vertical
                       or lateral > fz * self.cone or math.hypot(lateral, fz) > self.max_force)
            if verify or clipped:
                moving = math.hypot(*qv[i, :2]) > .2
                holding = holding and not moving
                direction = qv[i] if moving else q[-1] - p[i]
                target = initial_heading if holding else heading
                if not holding and math.hypot(*direction[:2]) > .05:
                    target = math.atan2(direction[1], direction[0])
                bound = self.yaw_rate * (self.dt if i else .001)
                change = math.remainder(target - heading, 2 * math.pi)
                heading = math.remainder(heading + min(bound, max(-bound, change)), 2 * math.pi)
                checked = _controller_check(p[i], v[i], dict(p=q[i], v=qv[i], a=qa[i]), heading, self.gains)
                if not clipped and np.max(np.abs(checked - wanted)) > 1e-9:
                    raise ValueError("Controller and prediction disagree")
                wanted = checked
            limited += int(clipped)
            u[padding + i] = wanted
            if i == len(t) - 2:
                full = _integrator(self.tau, dt)
                tail = _integrator(self.tau, np.maximum(0., dt - fraction))
            first = u[i + previous, indices]
            second = u[i + previous + 1, indices]
            target_a = first * self.gain + self.bias
            jump = (second - first) * self.gain
            # Constant-input solution plus the response to the intra-step change.
            p[i+1] = (p[i] + dt * v[i] + .5 * dt**2 * target_a
                      + full[0] * (a - target_a) + (.5 * np.maximum(dt - fraction, 0.)**2 - tail[0]) * jump)
            v[i+1] = (v[i] + dt * target_a + full[1] * (a - target_a)
                      + (np.maximum(dt - fraction, 0.) - tail[1]) * jump)
            a = a + full[2] * (target_a - a) + tail[2] * jump
        return p, v, limited
