"""Evaluate recorded polynomial segments and their time derivatives."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


MAX_DEGREE = 21  # A seventh-degree path composed with a cubic G4-B clock.


def _array(value, name: str, ndim: int | None = None) -> np.ndarray:
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite numeric array") from error
    if raw.dtype.kind not in "iuf" or (ndim is not None and raw.ndim != ndim):
        raise ValueError(f"{name} must be a finite numeric array of dimension {ndim}")
    result = raw.astype(float, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _positive_duration(value) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)) \
            or np.iscomplexobj(value) or not math.isfinite(float(value)) or value <= 0:
        raise ValueError("duration_s must be finite and positive")
    return float(value)


def _derivative(value) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) \
            or not 0 <= value <= 3:
        raise ValueError("derivative must be an integer in [0, 3]")
    return int(value)


def _parameter(value, upper: float = 1.0) -> np.ndarray:
    result = _array(value, "curve parameter")
    if result.ndim > 1 or np.any(result < 0) or np.any(result > upper):
        raise ValueError(f"curve parameter must be scalar or one-dimensional in [0, {upper}]")
    return result


@dataclass(frozen=True)
class PolynomialSegment:
    """A vector polynomial with ascending powers of normalized ``u``.

    ``coefficients[k]`` multiplies u**k and has shape (spatial_dimension,).
    ``evaluate`` defaults to derivatives in u; ``sample`` always uses physical
    seconds and time derivatives.  Both refuse extrapolation.  The coefficient
    array is defensively copied and made read-only on construction. Stored
    degrees must be between zero and MAX_DEGREE, including zero padding.
    """

    coefficients: np.ndarray
    duration_s: float = 1.0

    def __post_init__(self) -> None:
        coefficients = _array(self.coefficients, "coefficients", 2)
        if not coefficients.shape[0] or not coefficients.shape[1]:
            raise ValueError("coefficients must have nonempty degree and spatial axes")
        if coefficients.shape[0] - 1 > MAX_DEGREE:
            raise ValueError(f"polynomial degree must be at most {MAX_DEGREE}")
        coefficients.setflags(write=False)
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "duration_s", _positive_duration(self.duration_s))

    @property
    def degree(self) -> int:
        """Stored polynomial degree, including intentionally retained zeros."""
        return self.coefficients.shape[0] - 1

    def evaluate(self, u, derivative: int = 0, *, wrt: str = "u") -> np.ndarray:
        """Evaluate position or derivatives 1..3 at normalized ``u``.

        ``wrt='time'`` divides the u derivative by duration_s**derivative.
        A scalar input returns (dimension,); a vector returns (samples, dimension).
        """
        derivative = _derivative(derivative)
        if wrt not in ("u", "time"):
            raise ValueError("wrt must be 'u' or 'time'")
        parameter = _parameter(u)
        coefficients = self.coefficients.copy()
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                for _ in range(derivative):
                    if coefficients.shape[0] == 1:
                        coefficients = np.zeros_like(coefficients)
                    else:
                        coefficients = coefficients[1:] * np.arange(1, coefficients.shape[0])[:, None]
                    if wrt == "time":
                        coefficients = coefficients / self.duration_s
                result = np.zeros(parameter.shape + (self.coefficients.shape[1],))
                for coefficient in coefficients[::-1]:
                    result = result * parameter[..., None] + coefficient
        except FloatingPointError as error:
            raise ValueError("curve evaluation exceeded finite floating-point range") from error
        return result

    def sample(self, time_s, derivative: int = 0) -> np.ndarray:
        """Evaluate at elapsed seconds; derivatives are physical time derivatives."""
        time_s = _parameter(time_s, self.duration_s)
        return self.evaluate(time_s / self.duration_s, derivative, wrt="time")
