"""The S-curve: a formula for f(n) = P(failure | n faults), and how it is fitted.

The logical error rate does not depend on it: :class:`~scalerqec.Stratified.Scaler` measures it. The
curve is for the picture, and for strata that nothing has measured.

It becomes linear in its parameters if f is transformed in the right way:

    f(n) = F(eta(n)),    eta(n) = design(n) @ beta + offset(n),

with a monotone function F. So the most likely parameters for given counts of failures are found by
Fisher scoring, without a starting guess and without bounds, and their errors come with them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from scipy.special import expit, gammaln

FORM_ERROR = 0.02  # of f, relative; no formula is better than that
# of log f. If a fit cannot tell the height of the curve better than that, there is no fit
ERROR = 0.6
# of a fit. In 15,480 fits to strata of 29 circuits, 121 were enough. Data that are no S-curve at
# all can need any number
STEPS = 200
KNOT = 0.15  # distance of the places where the drift may change, in log n
KNOTS = 40  # they reach up to 400 times the onset


class Usual(NamedTuple):
    """What the curves of many circuits have in common, and how much they differ."""

    soft: float  # the exponent r of the saturation is soft / sqrt(n0)
    drift: float  # standard deviation of the drift at the onset, between circuits
    bend: float  # that of its change per unit of log n
    early: float  # and so much more at the onset, falling like (n0 / n)^3.3
    rise: float  # its mean change per unit of log n


def r_squared(y_true: Sequence[float], y_pred: Sequence[float], clip: bool = False) -> float:
    """The fraction of the variance of ``y_true`` that ``y_pred`` explains: 1 for a perfect fit, 0
    for a horizontal line, negative for something worse, unless ``clip`` replaces that by 0.
    """
    true, pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    rest, spread = ((true - pred) ** 2).sum(), ((true - true.mean()) ** 2).sum()
    if spread == 0:
        return float(rest == 0)
    return float(max(0.0, 1 - rest / spread) if clip else 1 - rest / spread)


class ScurveModel:
    """Failures follow the number of sets of n0 = t + 1 faults among n, until they saturate::

        f(n) = a (1 + (a / g(n))^r)^(-1/r),    g(n) = A C(n, n0) (n / n0)^drift

    A is the probability that n0 random faults cause a failure. The drift would be zero if only sets
    of n0 faults mattered. But most of the failing sets in a large code have more faults than that,
    so f rises faster. The drift differs between circuits, and it changes slowly with n. So a fit
    may change it a little at each of a series of points, as in a smoothing spline: where precise
    data ask for it, and less where there are none. There, it is what we found in circuits whose
    f(n) we measured down to the onset:

    * ``graphlike``, in 109 circuits with surface codes, repetition codes and the like, d = 4 to 25:
      r = 2.2 / sqrt(n0), and the drift begins with 0 +- 0.5 (n0 - 2). It changes by 0 +- 5 per unit
      of log n at the onset, and later by 0 +- 1.2. In rotated surface codes the drift is small at
      the onset (-1 to 0.5). But the fewer shortest chains of faults there are among the longer
      ones, the larger it is: up to 1.3 in other surface codes, and up to 7 in repetition codes,
      where it then falls again. Data from many faults do not show this. So they tell little about
      f(n0), and `fit` should be told what to expect there.
    * Otherwise, in 32 circuits with bicycle codes, color codes and hypergraph products that were
      decoded with BP+OSD: the drift begins with 0 +- 0.7 and grows by 0.55 +- 0.7 per unit of log
      n, and r = 3.2 / sqrt(n0).

    g(n) is the mean number of failing sets in a shot. If it were the same for all shots with n
    faults, f would be a (1 - exp(-g / a)). But faults lie closer together in some shots than in
    others, and the more so counts for large sets. So f begins to saturate earlier, and saturates
    more slowly, the larger the code is. A smaller exponent r describes that.

    Args:
        t: The number of faults that never cause a failure: f(n) = 0 for n <= t.
        gamma: Moves the sweet spot, see ``calculate_sweet_spot``. The larger, the lower it lies.
        saturation: The value a that f(n) approaches for many faults: 1/2 for one observable, 1 -
            2^-K for K.
        graphlike: Whether every error flips at most two detectors or splits into such parts, so
            that matching can correct it. That is true for surface codes, and false for color codes
            and bicycle codes.
    """

    def __init__(
        self, t: int = 0, gamma: float = 0.05, saturation: float = 0.5, graphlike: bool = True
    ):
        self.t, self.gamma, self.saturation, self.graphlike = int(t), gamma, saturation, graphlike
        self.set_params(A=1e-3, drift=0.0)

    def _forget(self) -> None:
        self._cov: np.ndarray | None = None  # of beta, if it was fitted
        self._r_squared, self.misfit = 0.0, 1.0
        # log of the probability of the data for this onset, whatever the parameters are. Only
        # differences mean something
        self.evidence = 0.0
        self.rivals: tuple[ScurveModel, ...] = ()  # curves with other onsets for the same data

    @property
    def is_fitted(self) -> bool:
        """Whether the last fit succeeded. Parameters that were set by hand are not a fit."""
        return self._cov is not None

    @property
    def r_squared(self) -> float:
        """R^2 of the last fit, for log f.

        It says how well the curve describes the strata that it was fitted to. It says nothing about
        the others: a curve with R^2 = 0.99 can miss them by a factor of 100.
        """
        return self._r_squared

    def get_params(self) -> dict[str, float]:
        """The parameters by name."""
        return self._params.copy()

    def set_params(self, **params: float) -> None:
        """Choose parameters by hand."""
        if unknown := set(params) - {"A", "drift"}:
            raise ValueError(
                f"the S-curve has the parameters A and drift, not {', '.join(sorted(unknown))}"
            )
        values = getattr(self, "_params", {}) | {key: float(value) for key, value in params.items()}
        if not np.isfinite(list(values.values())).all():
            raise ValueError("the parameters must be finite numbers")
        if values["A"] <= 0:
            raise ValueError("A must be positive")
        self._forget()
        self._params, self._beta = (
            values,
            np.append([np.log(values["A"]), values["drift"]], np.zeros(KNOTS)),
        )

    def predict(self, w: float | np.ndarray) -> float | np.ndarray:
        """f(w). It is zero for w <= t."""
        w = np.asarray(w, float)
        design, offset = self._design(np.maximum(w, self.t + 1))
        f = np.where(w > self.t, self._failing(design @ self._beta + offset), 0.0)
        return f if w.ndim else float(f)

    def curves(self, w: np.ndarray, size: int = 1000) -> np.ndarray:
        """`size` curves f(w), one per row.

        They spread around the fitted one as its errors allow. If it has `rivals`, some of the
        curves spread around these: as many as their `evidence` says.
        """
        if self._cov is None:
            raise RuntimeError("without a fit nothing is known about the errors")
        w, family, found = np.asarray(w, float), (self, *self.rivals), []
        share = np.exp([curve.evidence - self.evidence for curve in family])
        for curve, number in zip(family, np.rint(size * share / share.sum()).astype(int)):
            design, offset = curve._design(np.maximum(w, curve.t + 1))
            values, vectors = np.linalg.eigh(curve._cov)
            noise = np.random.default_rng(0x5C).standard_normal((number, len(values))) * np.sqrt(
                np.maximum(values, 0)
            )
            found.append(
                np.where(
                    w > curve.t,
                    curve._failing((curve._beta + noise @ vectors.T) @ design.T + offset),
                    0.0,
                )
            )
        return np.concatenate(found)

    def interval(self, w: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The 95 % interval of f(w), from the errors of the parameters.

        For w <= t the curve is zero, but this is only an assumption. A few special sets of fewer
        faults can fail, too: matching trusts likely faults more than rare ones, and is misled. In
        16 of 22 circuits with d up to 13 there were such sets with one fault less, and f was then
        smaller by a factor of 15 to 1800. The upper end allows for a factor of n0 = t + 1 per
        missing fault, as if failures began there.

        For w > t, the interval was tested with fits to the strata where at least 1 % of the shots
        fail. If `fit` was told what to expect at the onset, it contained 99 % of the f(w) below in
        97 circuits with repetition codes and surface codes, 21 of which were measured after the
        constants had been chosen. Repetition codes with 3 rounds are not described well: with d =
        13, the curve is 2 to 3 times too high at the onset, and the interval begins above f there.
        If `fit` was not told, the interval contains only 60 % of the f(w) of repetition codes, and
        97 % of those of surface codes. For the codes that are not like a graph it was 90 % or more.
        """
        w, n0 = np.asarray(w), self.t + 1
        low, high = np.quantile(self.curves(np.append(w, n0)), (0.025, 0.975), axis=0)
        early = high[-1] * float(n0) ** np.minimum(w - n0, 0)
        low, high = low[:-1].reshape(w.shape), high[:-1].reshape(w.shape)
        return low, np.where(w < n0, np.maximum(high, early), high)

    def fit(
        self,
        weights: Sequence[int],
        p_values: Sequence[float],
        sample_counts: Sequence[int],
        le_counts: Sequence[int],
        *,
        covariance: np.ndarray | None = None,
        expected: tuple[float, float] | None = None,
    ) -> None:
        """Find the most likely parameters.

        Afterwards ``is_fitted`` says whether the data determine them. If not, the parameters stay
        as they were.

        Args:
            weights: Numbers of faults.
            p_values: Measured f(n). Only used where there are no counts.
            sample_counts: Shots with so many faults, 0 if f(n) was measured in another way than by
                counting.
            le_counts: Failures among these shots.
            covariance: Of the errors of ``p_values``, for the strata without counts.
            expected: What is known about f(n0) from elsewhere: a value, and the standard deviation
                of its logarithm. `fitting.count_chains` finds it for codes that are like a graph.
        """
        self._forget()
        if not len(weights) == len(p_values) == len(sample_counts) == len(le_counts):
            raise ValueError(
                "weights, p_values, sample_counts and le_counts must have the same length"
            )
        n, f, shots, failures = (
            np.asarray(x, float) for x in (weights, p_values, sample_counts, le_counts)
        )
        error = np.zeros((len(n), len(n))) if covariance is None else np.asarray(covariance, float)
        counted, a = shots > 0, self.saturation
        # the others say little about the parameters
        use = (n > self.t) & (counted | (np.diag(error) < f**2) & (0 < f) & (f < 0.9 * a))
        n, f, shots, failures, error, counted = (
            n[use],
            f[use],
            np.maximum(shots[use], 1),
            failures[use],
            error[np.ix_(use, use)],
            counted[use],
        )
        # not saturated
        rising = ~counted | (failures + 2 * np.sqrt(failures * (1 - failures / shots)) < a * shots)
        if rising.sum() < 2 or (rising & (~counted | (failures > 0))).sum() < 1:
            return
        design, offset = self._design(n)
        stiff = self._stiffness(design.shape[1])
        usual = np.zeros(len(stiff))
        if expected is not None:
            usual[0], stiff[0] = np.log(expected[0]), expected[1] ** -2
        seen = eta = self._inverse(
            np.clip(np.where(counted, (failures + 0.5) / (shots + 1), f), 1e-300, 0.98 * a)
        )
        apart = (
            np.outer(~counted, ~counted) * error / np.outer(self._slope(seen), self._slope(seen))
        )
        try:
            for _ in range(STEPS):
                now, slope = np.clip(self._failing(eta), 1e-300, 1 - 1e-12), self._slope(eta)
                noise = (
                    apart
                    + np.diag((FORM_ERROR * now) ** 2 + counted * now * (1 - now) / shots)
                    / slope**2
                )
                target = (
                    np.where(counted, eta + np.clip((failures / shots - now) / slope, -2, 2), seen)
                    - offset
                )
                solved = np.linalg.solve(noise, np.column_stack([design, target]))
                matrix = design.T @ solved[:, :-1] + np.diag(stiff)
                beta = np.linalg.solve(matrix, design.T @ solved[:, -1] + stiff * usual)
                old, eta = eta, design @ beta + offset
                if np.abs(eta - old).max() < 1e-9:
                    break
            else:
                return
        except np.linalg.LinAlgError:
            return
        if np.linalg.solve(noise, np.ones(len(n))).sum() < ERROR**-2 or now.min() > 2 / 3 * a:
            return  # the height of the curve is not known, or it is flat
        rest = np.where(counted, (failures / shots - now) / slope, seen - eta)
        chi2 = float(rest @ np.linalg.solve(noise, rest) + stiff @ (beta - usual) ** 2)
        self.evidence = (
            float(np.log(stiff[stiff > 0]).sum() - np.linalg.slogdet(matrix)[1] - chi2) / 2
        )
        # larger errors for a form that misses the data
        self.misfit = max(1.0, chi2 / max(1, len(n) - 1)) ** 0.5
        self._beta, self._cov, self._params = (
            beta,
            self.misfit**2 * np.linalg.inv(matrix),
            {"A": float(np.exp(beta[0])), "drift": float(beta[1])},
        )
        measured = np.where(counted, failures / shots, f)
        self._r_squared = r_squared(
            np.log(measured[measured > 0]), np.log(self.predict(n[measured > 0])), clip=True
        )

    def calculate_sweet_spot(self) -> int:
        """The smallest n at which 1 % / gamma of the shots fail: from there on, failures can be
        counted directly.
        """
        n = np.arange(self.t + 1, 10_000)
        often = self.predict(n) >= min(0.01 / self.gamma, 0.5 * self.saturation)
        return int(n[np.argmax(often)]) if often.any() else int(n[-1])

    def _design(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """eta(w) = design @ beta + offset, for w > t."""
        n0 = self.t + 1
        x = np.log(w / n0)[..., None]
        bends = np.maximum(x - KNOT * np.arange(1, KNOTS + 1), 0)
        mean = self._usual.rise * KNOT * bends.sum(axis=-1)
        return np.concatenate([np.ones_like(x), x, bends], axis=-1), gammaln(w + 1) - gammaln(
            n0 + 1
        ) - gammaln(w - n0 + 1) + mean

    def _stiffness(self, size: int) -> np.ndarray:
        """What is known about beta before the fit: 1 / variance between circuits, around 0.

        It is 0 if nothing is known.
        """
        x = KNOT * np.arange(1, size - 1)
        bend = self._usual.bend + self._usual.early * np.exp(-x / 0.3)
        return np.append([0, self._usual.drift**-2], 1 / (bend**2 * KNOT))

    # eta = log g

    @property
    def _usual(self) -> Usual:
        n0 = self.t + 1
        if self.graphlike:
            # r is the most likely value for the strata of 29 circuits, from n0 up to f = 0.45. The
            # others are the smallest round numbers with which the intervals contain f(n) and the
            # logical error rates in 95 % of the cases for repetition codes, too. In those with few
            # rounds the drift changes fast.
            return Usual(soft=2.2, drift=0.5 * max(n0 - 2, 0.5), bend=1.2, early=4.0, rise=0.0)
        # Likewise for the 32 other circuits. (With constants from the other kinds of codes alone,
        # the intervals still contain 82 of the 83 logical error rates that are known for the
        # bicycle codes, the color codes, the products and Steane's code.)
        return Usual(soft=3.2, drift=0.7, bend=0.7, early=0.0, rise=0.55)

    @property
    def _softness(self) -> float:
        return self._usual.soft / (self.t + 1) ** 0.5

    def _failing(self, eta: np.ndarray) -> np.ndarray:
        """F(eta)."""
        r = self._softness
        return self.saturation * np.exp(-np.logaddexp(0, r * (np.log(self.saturation) - eta)) / r)

    def _inverse(self, f: np.ndarray) -> np.ndarray:
        """The eta with F(eta) = f, for 0 < f < a."""
        r = self._softness
        return np.log(self.saturation) - np.log(np.expm1(-r * np.log(f / self.saturation))) / r

    def _slope(self, eta: np.ndarray) -> np.ndarray:
        """DF / deta. Never exactly zero."""
        return self._failing(eta) * expit(self._softness * (np.log(self.saturation) - eta)) + 1e-100
