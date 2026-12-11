from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np


def validate_lp_alpha(alpha: object, *, label: str = "lp_alpha") -> float:
    """Validate a first-order low-pass filter smoothing factor in (0.0, 1.0]."""
    if isinstance(alpha, bool) or not isinstance(alpha, int | float):
        raise ValueError(f"{label} must be a real number in (0.0, 1.0], got {alpha!r}")
    val = float(alpha)
    if not math.isfinite(val) or val <= 0.0 or val > 1.0:
        raise ValueError(f"{label} must be finite and in (0.0, 1.0], got {alpha!r}")
    return val


class FirstOrderLowPassFilter:
    """Pure first-order exponential low-pass filter over numeric vectors."""

    def __init__(self, alpha: float) -> None:
        self._alpha = validate_lp_alpha(alpha, label="alpha")
        self._y: np.ndarray | None = None

    @property
    def alpha(self) -> float:
        return self._alpha

    def reset(self) -> None:
        self._y = None

    def update(self, x: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        if self._y is None:
            self._y = arr.copy()
            return self._y.copy()
        if self._y.shape != arr.shape:
            raise ValueError(
                f"FirstOrderLowPassFilter expected shape {self._y.shape}, got {arr.shape}"
            )
        if self._alpha == 1.0:
            self._y = arr.copy()
            return self._y.copy()
        self._y = self._y + self._alpha * (arr - self._y)
        return self._y.copy()
