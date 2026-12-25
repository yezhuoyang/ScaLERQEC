"""The S-curve of the ScaLER paper."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import ScurveModelBase


class OurScurveModel(ScurveModelBase):
    """The published S-curve, definition 3 of arXiv:2602.04921, with a = 1/2 for one observable::

        f(w) = a / (1 + exp(-(w - mu) / alpha + beta / sqrt(w - t)))

    It is linear in y(w) = log(a / f - 1) = -w / alpha + mu / alpha + beta / sqrt(w - t).

    It describes the strata that can be sampled very well. Towards w = t + 1, however, it falls much faster than
    real codes do, because their failures follow the number of sets of t + 1 faults: extrapolated from there, the
    logical error rate at p = 1e-4 came out at 0.3 of its value for the surface code with d = 5, and at 0.1 for
    d = 7. It is kept to reproduce the paper; :class:`OnsetScurveModel` has the right onset.
    """

    name = "OurModel"
    param_names = ("alpha", "mu", "beta")
    _FREE = 3
    _DEFAULTS = (10.0, 0.0, 1.0)
    _flat = False  # whether beta is held at 0, because the best fit had a negative one

    def fit(self, *args: Any, **options: Any) -> None:
        before, self._flat = self._params, False
        super().fit(*args, **options)
        if self.is_fitted and self._params["beta"] < 0:
            self._flat = True
            super().fit(*args, **options)
            if not self.is_fitted:
                self.set_params(**before)

    def calculate_sweet_spot(self) -> int:
        """The w at which ``y'' = gamma |y'|`` if y' is that of large w: t + (3 alpha beta / (4 gamma))^(2/5). Below it the curve bends."""
        alpha, _, beta = self._params.values()
        return max(self.t + 1, int(self.t + (0.75 * alpha * beta / self.gamma) ** 0.4))

    def get_internal_params(self) -> dict[str, float]:
        """a, b and c of y(w) = a w + b + c / sqrt(w - t)."""
        return dict(zip("abc", self._linear(self._params).tolist()))

    def set_internal_params(self, a: float, b: float, c: float) -> None:
        """Set a, b and c of y(w) = a w + b + c / sqrt(w - t)."""
        self.set_params(alpha=-1 / a, mu=-b / a, beta=c)

    def _design(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.stack([w, np.ones_like(w), 1 / np.sqrt(w - self.t)], axis=-1), np.zeros_like(w)

    def _rises(self, beta: np.ndarray) -> bool:
        return bool(beta[0] < 0)

    def _stiffness(self, size: int) -> np.ndarray:
        return np.array([0, 0, 1e18 if self._flat else 0])

    def _linear(self, values: dict[str, float]) -> np.ndarray:
        return np.array([-1 / values["alpha"], values["mu"] / values["alpha"], values["beta"]])

    def _named(self, beta: np.ndarray) -> dict[str, float]:
        a, b, c = beta.tolist()
        return {"alpha": -1 / a, "mu": -b / a, "beta": 0.0 if self._flat else c}

    def _check(self, values: dict[str, float]) -> None:
        if values["alpha"] <= 0 or values["beta"] < 0:
            raise ValueError("alpha must be positive, and beta must not be negative")

    def _failing(self, eta: np.ndarray) -> np.ndarray:
        return self.saturation / (1 + np.exp(np.clip(eta, -700, 700)))

    def _inverse(self, f: np.ndarray) -> np.ndarray:
        return np.log(self.saturation / f - 1)

    def _slope(self, eta: np.ndarray) -> np.ndarray:
        f = self._failing(eta)
        return -f * (1 - f / self.saturation) - 1e-100
