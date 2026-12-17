"""Estimate a delayed, first-order response from the SmallField flight recorder."""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter


@dataclass(frozen=True)
class Response:
    tau_s: float
    delay_s: float
    gain: float
    bias_mps2: float

    def __post_init__(self):
        if (not np.isfinite(list(asdict(self).values())).all() or self.tau_s <= 0
                or self.delay_s < 0 or self.gain <= 0):
            raise ValueError("Invalid acceleration response")


def acceleration_series(trace, max_gap_s):
    """Pair each recorded state with the command subsequently issued on that tick."""
    states, commands = trace["states"], trace["commands"]
    if len(states) != len(commands) or len(states) < 2 or any(s["paused"] for s in states):
        raise ValueError("Missing, paused or unpaired samples")
    stamps = np.array([s["sim_timestamp_ns"] for s in states], dtype=np.int64)
    t = (stamps - stamps[0]) * 1e-9
    if np.any(np.diff(t) <= 0) or np.max(np.diff(t)) > max_gap_s + 1e-9:
        raise ValueError("Invalid simulator clock")
    for samples in (states, commands):
        if not np.allclose(t, [s["reference_elapsed_s"] for s in samples], rtol=0., atol=1e-8):
            raise ValueError("State and command clocks disagree")
    u = np.array([c["geometric"]["a_command"] for c in commands], dtype=float)
    a = np.array([s["acceleration_zup_mps2"] for s in states], dtype=float)
    if u.shape != (len(t), 3) or a.shape != u.shape or not np.isfinite([a, u]).all():
        raise ValueError("Invalid acceleration samples")
    # The controller logs a_command in NED, the state recorder logs Z up.
    return t, u * [1., 1., -1.], a


def fit_response(examples):
    """Fit each channel to actual acceleration, resetting the filter on every flight.

    Reconstruct the held input on a 5 ms grid. Fit at original state timestamps,
    excluding the first second so the unknown pre-flight command history decays.
    For a fixed time constant and delay the gain and bias have a linear solution.
    """
    step = .005
    examples = list(examples)
    if not examples or any(t[-1] <= 1. for t, _, _ in examples):
        raise ValueError("Complete flights longer than one second are required")
    width = int(np.ceil(max(t[-1] for t, _, _ in examples) / step)) + 2
    held = np.zeros((3, len(examples), width))
    samples, observed = [], []
    for i, (t, command, measured) in enumerate(examples):
        grid = np.arange(width - 1) * step
        indices = np.searchsorted(t, grid + 1e-10, side="right") - 1
        held[:, i, 1:] = command[indices].T
        keep = t >= 1.
        samples.extend(i * width + t[keep] / step)
        observed.append(measured[keep])
    sample_index = np.asarray(samples)
    measured = np.vstack(observed).T

    def fit(axes):
        target = measured[axes]
        centered = target - target.mean()

        def evaluate(params):
            tau, delay = params
            decay = np.exp(-step / tau)
            filtered = lfilter([1. - decay], [1., -decay], held[axes], axis=-1)
            lookup = sample_index - delay / step
            left = np.floor(lookup).astype(int)
            frac = lookup - left
            filtered = filtered.reshape(len(target), -1)
            x = filtered[:, left] * (1. - frac) + filtered[:, left + 1] * frac
            x_mean = x.mean()
            x -= x_mean
            variance = np.sum(x * x)
            if variance < 1e-10:
                raise ValueError("Insufficient command excitation")
            gain = np.sum(x * centered) / variance
            bias = target.mean() - gain * x_mean
            loss = np.mean((centered - gain * x)**2)
            return float(loss), float(gain), float(bias)

        solution = minimize(lambda p: evaluate(p)[0], [.12, .04], method="Powell",
                            bounds=[(.005, .6), (0., .30)], options={"xtol": 1e-5})
        if not solution.success:
            raise ValueError(solution.message)
        mse, gain, bias = evaluate(solution.x)
        response = Response(*map(float, solution.x), gain, bias)
        return dict(**asdict(response), train_rmse_mps2=float(np.sqrt(mse)))

    return {"horizontal": fit(slice(0, 2)), "vertical": fit(slice(2, 3))}
