"""The S-curve with the right onset, which is the default."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.special import expit, gammaln

from .base import ScurveModelBase

KNOT = 0.15  # distance of the places where the drift may change, in log n
KNOTS = 40  # they reach up to 400 times the onset


class Usual(NamedTuple):
    """What the curves of many circuits have in common, and how much they differ."""

    soft: float  # the exponent r of the saturation is soft / sqrt(n0)
    drift: float  # standard deviation of the drift at the onset, between circuits
    bend: float  # that of its change per unit of log n
    step: float  # mean change of the drift soon after the onset
    rise: float  # its mean change per unit of log n


class OnsetScurveModel(ScurveModelBase):
    """Failures follow the number of sets of n0 = t + 1 faults among n, until they saturate::

        f(n) = a (1 + (a / g(n))^r)^(-1/r),    g(n) = A C(n, n0) (n / n0)^drift

    A is the probability that n0 random faults cause a failure. The drift would be zero if only sets of n0 faults
    mattered. But most of the failing sets in a large code have more faults than that, so f rises faster. The drift differs between
    circuits, and it changes slowly with n. So a fit may change it a little at each of a series of points, as in a smoothing
    spline: where precise data ask for it, and hardly where there are none. There, it is what we found in circuits whose f(n) we
    measured down to the onset:

    * ``graphlike``, in 29 circuits with surface codes, repetition codes and the like, d = 5 to 17: the drift begins with
      0 +- 0.15 and is soon 0.1 (n0 - 3), and r = 2.2 / sqrt(n0).
    * Otherwise, in 32 circuits with bicycle codes, color codes and hypergraph products that were decoded with BP+OSD: the drift
      begins with 0 +- 0.7 and grows by 0.55 +- 0.7 per unit of log n, and r = 3.2 / sqrt(n0).

    g(n) is the mean number of failing sets in a shot. If it were the same for all shots with n faults, f would be
    a (1 - exp(-g / a)). But faults lie closer together in some shots than in others, and the more so counts for large sets. So
    f begins to saturate earlier, and saturates more slowly, the larger the code is. A smaller exponent r describes that.
    """

    name = "OnsetModel"
    param_names = ("A", "drift")
    _FREE = 1
    _DEFAULTS = (1e-3, 0.0)
    fits_rare = True

    def calculate_sweet_spot(self) -> int:
        """The smallest n at which 1 % / gamma of the shots fail: from there on, failures can be counted directly."""
        n = np.arange(self.t + 1, 10_000)
        often = self.predict(n) >= min(0.01 / self.gamma, 0.5 * self.saturation)
        return int(n[np.argmax(often)]) if often.any() else int(n[-1])

    def get_onset_weight(self) -> int:
        """n0, the smallest number of faults that can fail."""
        return self.t + 1

    def _design(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n0 = self.t + 1
        x = np.log(w / n0)[..., None]
        bends = np.maximum(x - KNOT * np.arange(1, KNOTS + 1), 0)
        mean = self._usual.step * bends[..., 0] + self._usual.rise * KNOT * bends.sum(axis=-1)
        return np.concatenate([np.ones_like(x), x, bends], axis=-1), gammaln(w + 1) - gammaln(n0 + 1) - gammaln(w - n0 + 1) + mean

    def _stiffness(self, size: int) -> np.ndarray:
        return np.append([0, self._usual.drift**-2], np.full(size - 2, 1 / (self._usual.bend**2 * KNOT)))

    def _linear(self, values: dict[str, float]) -> np.ndarray:
        return np.append([np.log(values["A"]), values["drift"]], np.zeros(KNOTS))

    def _named(self, beta: np.ndarray) -> dict[str, float]:
        return {"A": float(np.exp(beta[0])), "drift": float(beta[1])}

    def _check(self, values: dict[str, float]) -> None:
        if values["A"] <= 0:
            raise ValueError("A must be positive")

    # eta = log g

    @property
    def _usual(self) -> Usual:
        n0 = self.t + 1
        if self.graphlike:
            # The most likely values for the strata of all 29 circuits together, from n0 up to f = 0.45, rounded. (With those
            # for d <= 13 alone, 2.08, 0.14, 0.03 and 0.10, the intervals contain 98 % of the strata for d = 15 and 17.)
            return Usual(soft=2.2, drift=0.15, bend=0.04 * (n0 + 1), step=0.1 * max(n0 - 3, 0), rise=0.0)
        # Likewise for the 32 other circuits. (With constants from the other kinds of codes alone, the intervals still contain 82 of the 83
        # logical error rates that are known for the bicycle codes, the color codes, the products and Steane's code.)
        return Usual(soft=3.2, drift=0.7, bend=0.7, step=0.0, rise=0.55)

    @property
    def _softness(self) -> float:
        return self._usual.soft / (self.t + 1) ** 0.5

    def _failing(self, eta: np.ndarray) -> np.ndarray:
        r = self._softness
        return self.saturation * np.exp(-np.logaddexp(0, r * (np.log(self.saturation) - eta)) / r)

    def _inverse(self, f: np.ndarray) -> np.ndarray:
        r = self._softness
        return np.log(self.saturation) - np.log(np.expm1(-r * np.log(f / self.saturation))) / r

    def _slope(self, eta: np.ndarray) -> np.ndarray:
        return self._failing(eta) * expit(self._softness * (np.log(self.saturation) - eta)) + 1e-100
