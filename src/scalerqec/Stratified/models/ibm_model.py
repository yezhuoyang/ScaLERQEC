"""A power law that saturates, used as an S-curve."""

from __future__ import annotations

import numpy as np

from .base import ScurveModelBase


class IBMScurveModel(ScurveModelBase):
    """The power law of arXiv:2511.15177, definition 2 of the ScaLER paper, with a = 1/2 for one observable::

        f(w) = a (1 - exp(-f0 (w / w0)^gamma_ibm / a))

    A change of w0 only rescales f0. So a fit keeps w0, which is the onset t + 1, and determines the other two. For w
    near the onset, the number of sets of t + 1 faults grows faster than any fixed power of w. Extrapolated from the
    strata that can be sampled, this form therefore gives too many rare failures: 5 to 8 times the true logical error
    rate at p = 1e-5 for surface codes with d = 5 and 7.
    """

    name = "IBMModel"
    param_names = ("f0", "w0", "gamma_ibm")
    _FREE = 2
    _DEFAULTS = (0.5, 1.0, 1.0)

    def __init__(self, t: int = 0, gamma: float = 0.05, saturation: float = 0.5, graphlike: bool = True):
        super().__init__(t, gamma, saturation, graphlike)
        self.set_params(w0=self.t + 1)

    def calculate_sweet_spot(self) -> int:
        """The w at which ``y'' = gamma |y'|`` for y = log(a / f - 1) while failures are rare: 1 / gamma, but at least t + 1."""
        return max(self.t + 1, int(1 / self.gamma))

    def get_onset_weight(self) -> float:
        """w0."""
        return self._params["w0"]

    def _design(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.stack([np.ones_like(w), np.log(w / self._params["w0"])], axis=-1), np.zeros_like(w)

    def _rises(self, beta: np.ndarray) -> bool:
        return bool(beta[1] > 0)

    def _linear(self, values: dict[str, float]) -> np.ndarray:
        return np.array([np.log(values["f0"]), values["gamma_ibm"]])

    def _named(self, beta: np.ndarray) -> dict[str, float]:
        return {"f0": float(np.exp(beta[0])), "w0": self._params["w0"], "gamma_ibm": float(beta[1])}

    def _check(self, values: dict[str, float]) -> None:
        if min(values.values()) <= 0:
            raise ValueError("f0, w0 and gamma_ibm must be positive")

    # eta = log(f0 (w / w0)^gamma_ibm)

    def _failing(self, eta: np.ndarray) -> np.ndarray:
        return -self.saturation * np.expm1(-np.exp(np.minimum(eta, 50)) / self.saturation)

    def _inverse(self, f: np.ndarray) -> np.ndarray:
        return np.log(-self.saturation * np.log1p(-f / self.saturation))

    def _slope(self, eta: np.ndarray) -> np.ndarray:
        eta = np.minimum(eta, 50)
        return np.exp(eta - np.exp(eta) / self.saturation) + 1e-100
