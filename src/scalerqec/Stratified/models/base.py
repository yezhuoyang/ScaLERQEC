"""What all S-curves have in common.

An S-curve is a formula for f(n) = P(failure | n faults). Every form in this package becomes linear in its
parameters if f is transformed in the right way:

    f(n) = F(eta(n)),    eta(n) = design(n) @ beta + offset(n),

with a monotone function F. So the most likely parameters for given counts of failures are found by Fisher
scoring, without a starting guess and without bounds, and their errors come with them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

FORM_ERROR = 0.02  # of f, relative; no formula is better than that
ERROR = 0.6  # of log f. If a fit cannot tell the height of the curve better than that, there is no fit
STEPS = 200  # of a fit. In 15,480 fits to strata of 29 circuits, 121 were enough. Data that are no S-curve at all can need any number


def r_squared(y_true: Sequence[float], y_pred: Sequence[float], clip: bool = False) -> float:
    """The fraction of the variance of ``y_true`` that ``y_pred`` explains: 1 for a perfect fit, 0 for a horizontal
    line, negative for something worse, unless ``clip`` replaces that by 0."""
    true, pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    rest, spread = ((true - pred) ** 2).sum(), ((true - true.mean()) ** 2).sum()
    if spread == 0:
        return float(rest == 0)
    return float(max(0.0, 1 - rest / spread) if clip else 1 - rest / spread)


class ScurveModelBase(ABC):
    """An S-curve: a formula for the failure probability of shots with n faults, and how to fit it.

    Args:
        t: The number of faults that never cause a failure: f(n) = 0 for n <= t.
        gamma: Moves the sweet spot, see ``calculate_sweet_spot``. The larger, the lower it lies.
        saturation: The value that f(n) approaches for many faults: 1/2 for one observable, 1 - 2^-K for K.
        graphlike: Whether every error flips at most two detectors or splits into such parts, so that matching can correct it. That is
            true for surface codes, and false for color codes and bicycle codes. Only :class:`OnsetScurveModel` makes use of it.
    """

    name: str
    param_names: tuple[str, ...]
    _FREE: int  # number of parameters that only the data determine
    _DEFAULTS: tuple[float, ...]
    fits_rare = False  # whether the form describes the strata below the sweet spot, too. Else it is fitted only to those above

    def __init__(self, t: int = 0, gamma: float = 0.05, saturation: float = 0.5, graphlike: bool = True):
        self.t, self.gamma, self.saturation, self.graphlike = int(t), gamma, saturation, graphlike
        self.set_params(**dict(zip(self.param_names, self._DEFAULTS)))

    def _forget(self) -> None:
        self._cov: np.ndarray | None = None  # of beta, if it was fitted
        self._r_squared, self.misfit = 0.0, 1.0
        self.evidence = 0.0  # log of the probability of the data for this onset, whatever the parameters are. Only differences mean something
        self.rivals: tuple[ScurveModelBase, ...] = ()  # curves with other onsets for the same data

    @property
    def is_fitted(self) -> bool:
        """Whether the last fit succeeded. Parameters that were set by hand are not a fit."""
        return self._cov is not None

    @property
    def r_squared(self) -> float:
        """R^2 of the last fit, for log f. It says how well the curve describes the strata that it was fitted to. It
        says nothing about the others: a curve with R^2 = 0.99 can miss them by a factor of 100."""
        return self._r_squared

    def get_params(self) -> dict[str, float]:
        """The parameters by name."""
        return self._params.copy()

    def set_params(self, **params: float) -> None:
        """Choose parameters by hand."""
        if unknown := set(params) - set(self.param_names):
            raise ValueError(f"{self.name} has the parameters {', '.join(self.param_names)}, not {', '.join(sorted(unknown))}")
        values = getattr(self, "_params", {}) | {key: float(value) for key, value in params.items()}
        if not np.isfinite(list(values.values())).all():
            raise ValueError("the parameters must be finite numbers")
        self._check(values)
        self._forget()
        self._params, self._beta = values, self._linear(values)

    def predict(self, w: float | np.ndarray) -> float | np.ndarray:
        """f(w). It is zero for w <= t."""
        w = np.asarray(w, float)
        design, offset = self._design(np.maximum(w, self.t + 1))
        f = np.where(w > self.t, self._failing(design @ self._beta + offset), 0.0)
        return f if w.ndim else float(f)

    def curves(self, w: np.ndarray, size: int = 1000) -> np.ndarray:
        """`size` curves f(w), one per row. They spread around the fitted one as its errors allow. If it has `rivals`, some of the
        curves spread around these: as many as their `evidence` says."""
        if self._cov is None:
            raise RuntimeError("without a fit nothing is known about the errors")
        w, family, found = np.asarray(w, float), (self, *self.rivals), []
        share = np.exp([curve.evidence - self.evidence for curve in family])
        for curve, number in zip(family, np.rint(size * share / share.sum()).astype(int)):
            design, offset = curve._design(np.maximum(w, curve.t + 1))
            values, vectors = np.linalg.eigh(curve._cov)
            noise = np.random.default_rng(0x5C).standard_normal((number, len(values))) * np.sqrt(np.maximum(values, 0))
            found.append(np.where(w > curve.t, curve._failing((curve._beta + noise @ vectors.T) @ design.T + offset), 0.0))
        return np.concatenate(found)

    def interval(self, w: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The 95 % interval of f(w), from the errors of the parameters.

        For w <= t the curve is zero, but this is only an assumption. A few special sets of fewer faults can fail, too:
        matching trusts likely faults more than rare ones, and is misled. In 16 of 22 circuits with d up to 13 there were
        such sets with one fault less, and f was then smaller by a factor of 15 to 1800. The upper end allows for a
        factor of n0 = t + 1 per missing fault, as if failures began there.

        For w > t, the interval of :class:`OnsetScurveModel` was tested with 64 memory circuits in which 185 to 18,625 different
        faults are possible: fitted where at least 1 % of the shots fail, it contained 99 % of the f(w) below. With fewer than 50
        faults, a shot often has the same one twice: there, that form is wrong by up to a factor of 2.4 at the onset, and the
        interval does not know it. But then f can be computed exactly.
        """
        w, n0 = np.asarray(w), self.t + 1
        low, high = np.quantile(self.curves(np.append(w, n0)), (0.025, 0.975), axis=0)
        early = high[-1] * float(n0) ** np.minimum(w - n0, 0)
        low, high = low[:-1].reshape(w.shape), high[:-1].reshape(w.shape)
        return low, np.where(w < n0, np.maximum(high, early), high)

    def transform(self, p_w: float | np.ndarray) -> float | np.ndarray:
        """log(a / f - 1): large for rare failures, falling, and negative near saturation."""
        f = np.clip(np.asarray(p_w, float), 1e-300, self.saturation * (1 - 1e-12))
        y = np.log(self.saturation / f - 1)
        return y if y.ndim else float(y)

    def inverse_transform(self, y: float | np.ndarray) -> float | np.ndarray:
        """The f that belongs to y = log(a / f - 1)."""
        f = self.saturation / (1 + np.exp(np.minimum(np.asarray(y, float), 700)))
        return f if f.ndim else float(f)

    def linear_prediction(self, w: float | np.ndarray) -> float | np.ndarray:
        """log(a / f(w) - 1), and infinity for w <= t."""
        w = np.asarray(w, float)
        y = np.where(w > self.t, self.transform(self.predict(np.maximum(w, self.t + 1))), np.inf)
        return y if w.ndim else float(y)

    def fit(
        self,
        weights: Sequence[int],
        p_values: Sequence[float],
        sample_counts: Sequence[int],
        le_counts: Sequence[int],
        *,
        covariance: np.ndarray | None = None,
    ) -> None:
        """Find the most likely parameters. Afterwards ``is_fitted`` says whether the data determine them. If not, the parameters stay as they were.

        Args:
            weights: Numbers of faults.
            p_values: Measured f(n). Only used where there are no counts.
            sample_counts: Shots with so many faults, 0 if f(n) was measured in another way than by counting.
            le_counts: Failures among these shots.
            covariance: Of the errors of ``p_values``, for the strata without counts.
        """
        self._forget()
        if not len(weights) == len(p_values) == len(sample_counts) == len(le_counts):
            raise ValueError("weights, p_values, sample_counts and le_counts must have the same length")
        n, f, shots, failures = (np.asarray(x, float) for x in (weights, p_values, sample_counts, le_counts))
        error = np.zeros((len(n), len(n))) if covariance is None else np.asarray(covariance, float)
        counted, a = shots > 0, self.saturation
        use = (n > self.t) & (counted | (np.diag(error) < f**2) & (0 < f) & (f < 0.9 * a))  # the others say little about the parameters
        n, f, shots, failures, error, counted = n[use], f[use], np.maximum(shots[use], 1), failures[use], error[np.ix_(use, use)], counted[use]
        rising = ~counted | (failures + 2 * np.sqrt(failures * (1 - failures / shots)) < a * shots)  # not saturated
        if rising.sum() < 2 or (rising & (~counted | (failures > 0))).sum() < self._FREE:
            return
        design, offset = self._design(n)
        stiff = self._stiffness(design.shape[1])
        seen = eta = self._inverse(np.clip(np.where(counted, (failures + 0.5) / (shots + 1), f), 1e-300, 0.98 * a))
        apart = np.outer(~counted, ~counted) * error / np.outer(self._slope(seen), self._slope(seen))
        try:
            for _ in range(STEPS):
                now, slope = np.clip(self._failing(eta), 1e-300, 1 - 1e-12), self._slope(eta)
                noise = apart + np.diag((FORM_ERROR * now) ** 2 + counted * now * (1 - now) / shots) / slope**2
                target = np.where(counted, eta + np.clip((failures / shots - now) / slope, -2, 2), seen) - offset
                solved = np.linalg.solve(noise, np.column_stack([design, target]))
                matrix = design.T @ solved[:, :-1] + np.diag(stiff)
                beta = np.linalg.solve(matrix, design.T @ solved[:, -1])
                old, eta = eta, design @ beta + offset
                if np.abs(eta - old).max() < 1e-9:
                    break
            else:
                return
        except np.linalg.LinAlgError:
            return
        if np.linalg.solve(noise, np.ones(len(n))).sum() < ERROR**-2 or now.min() > 2 / 3 * a or not self._rises(beta):
            return  # the height of the curve is not known, or it is flat
        rest = np.where(counted, (failures / shots - now) / slope, seen - eta)
        chi2 = float(rest @ np.linalg.solve(noise, rest) + stiff @ beta**2)
        self.evidence = float(np.log(stiff[stiff > 0]).sum() - np.linalg.slogdet(matrix)[1] - chi2) / 2
        self.misfit = max(1.0, chi2 / max(1, len(n) - self._FREE)) ** 0.5  # larger errors for a form that misses the data
        self._beta, self._cov, self._params = beta, self.misfit**2 * np.linalg.inv(matrix), self._named(beta)
        measured = np.where(counted, failures / shots, f)
        self._r_squared = r_squared(np.log(measured[measured > 0]), np.log(self.predict(n[measured > 0])), clip=True)

    @abstractmethod
    def calculate_sweet_spot(self) -> int:
        """The number of faults around which direct sampling tells most about the curve."""

    # What a form has to define

    @abstractmethod
    def _design(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """eta(w) = design @ beta + offset, for w > t."""

    @abstractmethod
    def _failing(self, eta: np.ndarray) -> np.ndarray:
        """F(eta)."""

    @abstractmethod
    def _inverse(self, f: np.ndarray) -> np.ndarray:
        """The eta with F(eta) = f, for 0 < f < a."""

    @abstractmethod
    def _slope(self, eta: np.ndarray) -> np.ndarray:
        """dF / deta. Never exactly zero."""

    @abstractmethod
    def _linear(self, values: dict[str, float]) -> np.ndarray:
        """beta for the parameters by name."""

    @abstractmethod
    def _named(self, beta: np.ndarray) -> dict[str, float]:
        """The parameters by name for beta."""

    @abstractmethod
    def _check(self, values: dict[str, float]) -> None:
        """Raise a ValueError if the parameters make no sense."""

    def _rises(self, beta: np.ndarray) -> bool:
        """Whether more faults fail more often. If the best fit says the opposite, there is no S-curve."""
        return True

    def _stiffness(self, size: int) -> np.ndarray:
        """What is known about beta before the fit: 1 / variance between circuits, around 0. It is 0 if nothing is known."""
        return np.zeros(size)
