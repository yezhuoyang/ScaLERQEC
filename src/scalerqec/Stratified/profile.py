"""Measure once, and know the logical error rate at every noise strength.

A profile holds f(n), the failure probability of shots with n faults, for one circuit, one decoder
and one kind of noise. The strength of the noise decides only how often n faults occur. So the
logical error rate at any strength is a weighted sum over the f(n), without new samples, and the
errors of f(n) give its interval.

This holds exactly if all fault rates are multiplied by the same factor, the ``scale``. For uniform
depolarizing noise a change of p does just that. For other noise models it is only roughly so: at p
= 0.02, the rate of the measurement errors of SI1000 is 11 % larger than 20 times that at p = 0.001.
So their profiles know scales, but no p.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import gammaln, xlogy
from scipy.stats import binom

from ..rare.estimate import (
    HEAVY,
    UNMEASURED,
    Estimate,
    binomial_interval,
    gamma_interval,
    next_one,
    poisson_tail,
    two_digits,
)

if TYPE_CHECKING:
    import os
    from collections.abc import Iterator

    from matplotlib.axes import Axes

    from .noise_polynomial import LERPolynomial
    from .scurve import ScurveModel

# the part of a logical error rate that may be guessed or missing before we say so
UNSURE = UNMEASURED


@dataclass(frozen=True)
class LERCurve:
    """Logical error rates with 95 % intervals [low, high], at several strengths of the noise.

    ``p`` is the strength of uniform depolarizing noise (None for other noise), and ``scale`` the
    factor between all fault rates and those of the measurement (None for profiles of version 1.1).
    ``modeled_ler`` is the part of ``ler`` that comes from f(n) which were not measured but taken
    from a fitted curve or interpolated, and ``modeled_probability_mass`` is the probability of
    these n. The interval contains the errors of the samples and those of the curve, and all shots
    with so many faults that nothing is known of them. ``possible`` is what failures could add at
    most that need fewer faults than all that were met, if nothing excludes them. It is in the
    interval only where it is less than a tenth of ``ler``.
    """

    p: np.ndarray | None
    ler: np.ndarray
    modeled_ler: np.ndarray
    modeled_probability_mass: np.ndarray
    low: np.ndarray
    high: np.ndarray
    scale: np.ndarray | None
    possible: np.ndarray


class LERProfile:
    """f(n) = P(failure | n faults) with its errors, for a fixed circuit, decoder and kind of noise.

    ``Scaler.profile_from_file`` measures one, and :meth:`from_estimate` takes it from a result of
    :mod:`scalerqec.rare`. There n counts the fault *events* that the decoder or an observable can
    notice. Their number has a Poisson distribution, with the mean ``total_rate`` for the noise of
    the measurement. Without a ``total_rate``, entry w belongs to shots in which exactly w of N =
    len(conditional_ler) - 1 places are faulty, noticed or not, each with probability p. Profiles of
    version 1.1 are of this kind.

    Args:
        conditional_ler: f(0), f(1), ...
        modeled_weights: True where f(n) was not measured but comes from a fitted curve or an
            interpolation.
        sample_counts: Shots with n faults; 0 where f(n) is exact or was not measured by counting.
        failure_counts: Failures among these shots.
        metadata: Anything that can be written as JSON.
        total_rate: Mean number of fault events in a shot, for the noise of the measurement.
        reference_p: Strength of this noise if it is uniform depolarizing noise, whose rates are
            proportional to -log(1 - 4p/3). None for any other noise: the profile then only accepts
            a ``scale``.
        low, high: 95 % interval of every f(n). By default from the counts, and [0, 1] for modeled
            ones.
        covariance: Matrix of the errors of the measured f(n), or only its diagonal. By default from
            the counts.
        more: What one more failure would have added to every f(n). By default 1 / shots.
        df: Degrees of freedom behind the covariance.
        groups: If f(n) is a mean over independent groups, such as the islands of the ladder, what
            each group (a row) adds to f(0), f(1), ... The upper limits then allow for a group
            beyond the largest one.
        joint: What one more observation would have added to all f(n) at once, if they follow from
            the same ones.
        hidden: The same for a failure with fewer faults than all that were met, if nothing excludes
            it.
        tops: If f(n) is a mean over tries that differ much, such as those of ``min_weight``, the
            largest things that single ones have added to it, with a column for f(0), f(1), ... The
            upper limits then allow for a larger one.
        tries: How many tries have added anything.
    """

    FORMAT = "scalerqec.ler-profile"
    SCHEMA_VERSION = 2

    def __init__(
        self,
        conditional_ler: Any,
        *,
        modeled_weights: Any = None,
        sample_counts: Any = None,
        failure_counts: Any = None,
        metadata: dict | None = None,
        total_rate: float | None = None,
        reference_p: float | None = None,
        low: Any = None,
        high: Any = None,
        covariance: Any = None,
        more: Any = None,
        df: float = np.inf,
        groups: Any = None,
        joint: Any = None,
        hidden: Any = None,
        tops: Any = None,
        tries: int = 0,
    ):
        f = _probabilities(conditional_ler)
        if f.ndim != 1 or not f.size:
            raise ValueError(
                "conditional_ler must be a list with one probability for every number of faults"
            )
        self._f, size = _readonly(f, float), f.size
        self._modeled = _column(modeled_weights, np.zeros(size, bool), "modeled_weights")
        self._shots = _column(sample_counts, np.zeros(size, np.int64), "sample_counts")
        self._failures = _column(failure_counts, np.zeros(size, np.int64), "failure_counts")
        if (self._failures > self._shots).any():
            raise ValueError("failure_counts cannot exceed sample_counts")
        counted, shots = (self._shots > 0) & ~self._modeled, np.maximum(self._shots, 1)
        ends = np.where(self._modeled[:, None], (0.0, 1.0), f[:, None])
        if counted.any():
            ends[counted] = [
                binomial_interval(int(k), int(m))
                for k, m in zip(self._failures[counted], self._shots[counted])
            ]
        self._low, self._high = _column(low, ends[:, 0], "low"), _column(high, ends[:, 1], "high")
        self._more, self._joint, self._hidden = (
            _column(more, counted / shots, "more"),
            _column(joint, np.zeros(size), "joint"),
            _column(hidden, np.zeros(size), "hidden"),
        )
        error = (
            counted * f * (1 - f) / shots if covariance is None else np.asarray(covariance, float)
        )
        diagonal = np.diag(error) if error.ndim == 2 else error
        if (
            error.shape not in ((size,), (size, size))
            or not np.isfinite(error).all()
            or (diagonal < 0).any()
        ):
            raise ValueError(
                "covariance must be a matrix with one row for every number of faults, or its "
                "diagonal"
            )
        # Strata with many faults are sampled one by one, so only a corner of the matrix is needed.
        corner = (
            0
            if error.ndim == 1
            else int(np.flatnonzero((error != np.diag(diagonal)).any(axis=1)).max(initial=-1)) + 1
        )
        self._corner = _readonly(error[:corner, :corner] if corner else np.zeros((0, 0)), float)
        self._variance = _readonly(np.where(np.arange(size) < corner, 0, diagonal), float)
        self._groups = _readonly(np.zeros((0, 0)) if groups is None else groups, float)
        if (
            self._groups.ndim != 2
            or self._groups.shape[1] > size
            or not np.isfinite(self._groups).all()
        ):
            raise ValueError(
                "groups must be a matrix of finite numbers, with a row for every group and no more "
                "columns than f has entries"
            )
        self._tops, self._tries = (
            _readonly(np.zeros((0, 0)) if tops is None else tops, float),
            int(tries),
        )
        if (
            self._tops.ndim != 2
            or self._tops.shape[1] > size
            or not np.isfinite(self._tops).all()
            or (self._tops < 0).any()
            or self._tries < 0
        ):
            raise ValueError(
                "tops must be a matrix of finite numbers that are not negative, with no more "
                "columns than f has entries, and tries a number"
            )
        if total_rate is not None and not 0 <= total_rate < np.inf:
            raise ValueError("total_rate must be a finite number that is not negative")
        if reference_p is not None and (total_rate is None or not 0 < reference_p < 0.75):
            raise ValueError(
                "reference_p must lie between 0 and 3/4, and it belongs to a total_rate"
            )
        self.total_rate, self.reference_p, self.df = total_rate, reference_p, float(df)
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata must be a dictionary")
        self._metadata = json.dumps(metadata or {}, allow_nan=False)

    @classmethod
    def from_estimate(
        cls,
        estimate: Estimate,
        *,
        curve: ScurveModel | None = None,
        reference_p: float | None = None,
        metadata: dict | None = None,
    ) -> LERProfile:
        """The profile that a method of :mod:`scalerqec.rare` has measured on its way to a logical
        error rate.

        Args:
            estimate: Of ``stratified``, ``ladder`` or ``min_weight``, or an ``Answer`` that used
                one of them.
            curve: A fitted S-curve. It gives the f(n) that the method did not measure. Without it
                they are interpolated, and their intervals are [0, 1].
            reference_p, metadata: See :class:`LERProfile`. "sources" is added to the metadata: the
                n whose f(n) was sampled directly ("sampled"), measured by the "ladder", or by
                "chains" around the smallest failing sets, computed exactly ("exact", "enumerated"),
                or not measured ("curve", "interpolated").
        """
        s = estimate.spectrum
        if s is None:
            raise ValueError(f"{estimate.method} does not measure f(n)")
        if estimate.acceptance is not None:
            raise ValueError("a profile cannot describe post-selection")
        n, unknown, strata, sources = (
            np.arange(len(s.f)),
            ~np.isfinite(s.f),
            {x.n: x for x in estimate.strata},
            {},
        )
        f = np.where(unknown, 0, np.clip(s.f, 0, 1))  # an exact zero can be -1e-16
        low, high = f.copy(), np.where(unknown, 1, f)
        shots, failures = np.zeros((2, len(n)), np.int64)
        for i in np.flatnonzero(~unknown):
            if i in strata:
                low[i], high[i] = np.clip((strata[i].low, strata[i].high), 0, 1)
                # else these counts belong to a part of the stratum only
                if strata[i].source == "sampled":
                    shots[i], failures[i] = strata[i].shots, strata[i].failures
        for i in n.tolist():
            source = (
                strata[i].source if i in strata else "interpolated" if curve is None else "curve"
            )
            sources.setdefault(source, []).append(i)
        if curve is not None and unknown.any():
            f[unknown] = curve.predict(n[unknown])
            low[unknown], high[unknown] = curve.interval(n[unknown])
        elif unknown.any():
            f[unknown] = np.interp(n[unknown], n[~unknown], f[~unknown])
        return cls(
            f,
            modeled_weights=unknown,
            sample_counts=shots,
            failure_counts=failures,
            total_rate=s.total_rate,
            low=low,
            high=high,
            covariance=s.cov,
            more=np.where(unknown, 0, s.more),
            df=s.df,
            groups=s.groups,
            joint=s.joint,
            hidden=s.hidden,
            tops=s.tops,
            tries=s.tries,
            reference_p=reference_p,
            metadata=(metadata or {}) | {"sources": sources},
        )

    @property
    def num_noise(self) -> int:
        """The largest number of faults for which there is an entry; for profiles of version 1.1 the
        number of fault places.
        """
        return self._f.size - 1

    @property
    def conditional_ler(self) -> np.ndarray:
        """f(0), f(1), ..."""
        return self._f

    @property
    def modeled_weights(self) -> np.ndarray:
        """Which f(n) were not measured."""
        return self._modeled

    @property
    def sample_counts(self) -> np.ndarray:
        """Shots with n faults that were counted for f(n)."""
        return self._shots

    @property
    def failure_counts(self) -> np.ndarray:
        """Failures among them."""
        return self._failures

    @property
    def interval(self) -> tuple[np.ndarray, np.ndarray]:
        """The ends of the 95 % intervals of all f(n)."""
        return self._low, self._high

    @property
    def metadata(self) -> dict:
        """A copy of the metadata."""
        return json.loads(self._metadata)

    def curve(
        self, p_values: Any = None, *, scale: Any = None, max_working_elements: int = 1_000_000
    ) -> LERCurve:
        """The logical error rates at many strengths of the noise, with intervals, and how much of
        them was not measured.

        Args:
            p_values: Strengths of uniform depolarizing noise, in an array of any shape.
            scale: Factors for all fault rates of the measurement, instead of ``p_values``. For any
                noise.
            max_working_elements: Size of the largest temporary array.
        """
        if (
            isinstance(max_working_elements, bool)
            or not isinstance(max_working_elements, (int, np.integer))
            or max_working_elements < 1
        ):
            raise ValueError("max_working_elements must be a positive integer")
        p, factor = self._asked(p_values, scale)
        shape, size, corner = (
            (p if factor is None else factor).shape,
            self._f.size,
            len(self._corner),
        )
        x = p.ravel() if factor is None else self.total_rate * factor.ravel()
        exact = ~self._modeled & (self._more == 0) & (self._variance == 0)
        exact[:corner] &= np.diag(self._corner) == 0
        columns = np.column_stack(
            [
                self._f,
                self._f * self._modeled,
                self._modeled,
                self._f * exact,
                self._low * self._modeled,
                self._high * self._modeled,
                self._joint,
                self._hidden,
            ]
        )
        sums, variance, one = (
            np.zeros((x.size, columns.shape[1])),
            np.zeros(x.size),
            np.zeros(x.size),
        )
        grouped = self._groups.shape[1]
        # the n with correlated errors stay together
        wide = min(size, max(max_working_elements, corner, grouped))
        tall = max(1, max_working_elements // wide)

        def weights() -> Iterator[tuple[slice, slice, np.ndarray]]:
            """P(n faults) for a part of the x (rows) and a part of the n."""
            for i in range(0, x.size, tall):
                for j in range(0, size, wide):
                    rows, part = slice(i, i + tall), slice(j, j + wide)
                    yield rows, part, self._weights(x[rows, None], np.arange(size)[part])

        for rows, part, weight in weights():
            sums[rows] += weight @ columns[part]
            one[rows] = np.maximum(one[rows], (weight * self._more[part]).max(axis=1))
            if part.start == 0 and len(self._groups):  # as in Spectrum.interval
                added = weight[:, :grouped] @ self._groups.T
                one[rows] = np.maximum(one[rows], 2 * (added.max(axis=1) - added.mean(axis=1)))
        ler, modeled, mass, known, least, most, together, hidden = sums.T
        # as in Spectrum.possible
        possible = np.minimum(1, [gamma_interval(0.0, 0.0, x)[1] for x in hidden])
        one = np.maximum(np.maximum(one, together), self._next_try(x)[0])
        # in this unit the errors can be squared, even if they are below 1e-154
        unit = np.maximum(ler + one, 1e-300)
        for rows, part, weight in weights():
            weight /= unit[rows, None]
            variance[rows] += (weight * self._variance[part] * weight).sum(axis=1)
            if part.start == 0:
                variance[rows] += (weight[:, :corner] @ self._corner * weight[:, :corner]).sum(
                    axis=1
                )
        # of the sampled part
        ends = [
            gamma_interval(max(0.0, mean), v, m, self.df)
            for mean, v, m in zip((ler - modeled - known) / unit, variance, one / unit)
        ]
        low, high = np.array(ends).reshape(-1, 2).T * unit
        extra = self._beyond(x) + np.where(possible <= UNSURE * ler, possible, 0)
        low, high = (
            np.minimum(ler, known + least + low),
            np.minimum(1, np.maximum(ler, known + most + high) + extra),
        )
        return LERCurve(
            *(
                None if y is None else _readonly(y.reshape(shape), float)
                for y in (p, ler, modeled, mass, low, high, factor, possible)
            )
        )

    def evaluate(
        self, p_values: Any = None, *, scale: Any = None, max_working_elements: int = 1_000_000
    ) -> float | np.ndarray:
        """The logical error rate: a number, or an array of the shape of ``p_values`` or ``scale``,
        see :meth:`curve`.

        It refuses noise so strong that numbers of faults matter which were not measured, and it
        warns if a value is not much better than a guess, or if failures may be missing in it.
        :meth:`curve` gives the intervals.
        """
        result = self.curve(p_values, scale=scale, max_working_elements=max_working_elements)
        name, x = ("p", result.p) if scale is None else ("scale", result.scale)
        beyond = (
            np.zeros(x.shape)
            if result.scale is None
            else self._beyond(self.total_rate * result.scale)
        )
        if (wrong := beyond > np.maximum(UNSURE * result.ler, 1e-15)).any():
            raise ValueError(
                f"{name} = {x[wrong].min():g} is too much for this profile: shots with more than "
                f"{self.num_noise} faults matter there, and they were not measured"
            )
        most = np.max(result.possible / np.maximum(result.ler, 1e-300), initial=0)
        larger, shape = (
            y.reshape(x.shape)
            for y in self._next_try(
                (x if result.scale is None else self.total_rate * result.scale).ravel()
            )
        )
        for doubtful, reason in (
            (
                result.modeled_ler > UNSURE * result.ler,
                "much of the logical error rate comes from numbers of faults that were not "
                "measured: see the intervals",
            ),
            (
                result.high > 10 * result.low,
                "hardly more than the order of magnitude of the logical error rate is known: see "
                "the intervals",
            ),
            (
                result.possible > UNSURE * result.ler,
                "nothing excludes failures with fewer faults than those that were met. They "
                f"could add up to {two_digits(most)} times the value, which is not in the "
                "interval: see "
                "`possible`",
            ),
            (
                (shape > HEAVY) & (larger > UNSURE * result.ler),
                "a few tries carry the logical error rate, and larger ones may have been missed, "
                "for which only the upper limits allow: see the intervals",
            ),
        ):
            doubtful = doubtful & (result.high > 0)
            if doubtful.any():
                first, last = x[doubtful].min(), x[doubtful].max()
                warnings.warn(
                    f"at {name} = {first:g}{f' ... {last:g}' if last > first else ''}, {reason} "
                    f"of curve({name}{'=...' if name == 'scale' else ''})",
                    stacklevel=2,
                )
        return float(result.ler) if result.ler.ndim == 0 else result.ler

    @property
    def max_scale(self) -> float:
        """The largest ``scale`` that :meth:`evaluate` accepts."""
        if not self.total_rate:
            return np.inf
        n, low, high = np.arange(self._f.size), 0.0, 2 * self._f.size / self.total_rate
        for _ in range(50):
            middle = (low + high) / 2
            rate = middle * self.total_rate
            enough = poisson_tail(n[-1], rate) <= max(UNSURE * (_poisson(rate, n) @ self._f), 1e-15)
            low, high = (middle, high) if enough else (low, middle)
        return low

    @property
    def max_p(self) -> float | None:
        """The largest p that :meth:`evaluate` accepts. None if the noise is not uniform."""
        if self.total_rate is None:
            return 1.0
        return (
            None if self.reference_p is None else float(strength(self.max_scale, self.reference_p))
        )

    def _asked(self, p_values: Any, scale: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
        """The p and the factors for all rates that were asked for.

        One is None if it means nothing for this profile.
        """
        if (p_values is None) == (scale is None):
            raise TypeError("give either p_values or scale")
        if scale is None:
            p = _probabilities(p_values)
            if self.total_rate is None:
                return p, None
            if self.reference_p is None:
                raise ValueError(
                    "a p means nothing here, because the rates of this noise are not proportional "
                    "to it: give scale=..., a factor for all rates of the noise that was measured"
                )
            return p, noise_factor(p, self.reference_p)
        if self.total_rate is None:
            raise ValueError(
                "this profile was not measured at a certain strength of the noise: give p_values "
                "instead of scale"
            )
        factor = np.asarray(scale, float)
        if not np.isfinite(factor).all() or (factor < 0).any():
            raise ValueError("scale must be finite and not negative")
        return None if self.reference_p is None else strength(factor, self.reference_p), factor

    def _weights(self, x: np.ndarray, n: np.ndarray) -> np.ndarray:
        """P(n faults) if their mean number is x, or for profiles of version 1.1, if x is the
        probability of each fault.
        """
        return binom.pmf(n, self.num_noise, x) if self.total_rate is None else _poisson(x, n)

    def _next_try(self, x: np.ndarray) -> np.ndarray:
        """What a try adds that exceeds all others, and the shape of their tail (see `next_one`),
        for every x of :meth:`_weights`.
        """
        if not self._tops.size:
            return np.zeros((2, x.size))
        n = np.arange(self._tops.shape[1])
        return (
            np.array([next_one(self._tops * self._weights(y, n), self._tries) for y in x])
            .reshape(-1, 2)
            .T
        )

    def _beyond(self, rate: np.ndarray) -> np.ndarray:
        """P(more faults than there are entries), if their mean number is `rate`."""
        return (
            np.zeros(rate.shape)
            if self.total_rate is None
            else np.array([poisson_tail(self.num_noise, x) for x in rate.ravel()]).reshape(
                rate.shape
            )
        )

    def to_polynomial(self) -> LERPolynomial:
        """The same logical error rate as a polynomial in p, whose terms are all positive.

        Only for uniform noise.

        Values that were not measured stay in it, and the metadata names them. The errors do not,
        nor what is ``possible``: they are in :meth:`curve`.
        """
        from .noise_polynomial import LERPolynomial

        about = {
            "noise_model": "uniform independent DEPOLARIZE1",
            "profile_metadata": self.metadata,
            "modeled_weights": np.flatnonzero(self._modeled).tolist(),
        }
        n = np.flatnonzero(self._f > 0)
        if self.total_rate is None:
            logs = binom.logpmf(n, self.num_noise, 0.5) + np.log(self._f[n])
            return LERPolynomial(
                0.5, [1.0], n, (self.num_noise - n)[:, None], logs, max_p=1.0, metadata=about
            )
        if self.reference_p is None:
            raise ValueError("a polynomial in p needs uniform depolarizing noise")
        # With x = 4p/3 and L = -log(1 - x), LER = (1 - x)^power G(L), where G is the sum of g(n)
        # L^n / n!, g(n) = f(n) power^n. As dL/dx = 1 / (1 - x), the coefficients of the powers of x
        # follow from each other: if a(k, j) is the one of x^k for the numbers g(j), g(j + 1), ...,
        # then (k + 1) a(k + 1, j) = k a(k, j) + a(k, j + 1). A factor (1 - x)^-rest, which makes
        # the exponent of 1 - x an integer, only replaces k by k + rest on the right.
        largest = min(self.max_p, 0.5)
        power = -self.total_rate / np.log1p(-4 * self.reference_p / 3)
        misses, logs, best = int(np.ceil(power)), [], -np.inf
        with np.errstate(divide="ignore"):
            a = np.log(self._f) + np.arange(self._f.size) * np.log(power)
            while len(n) and (
                not logs
                or len(logs) <= n[0]
                or logs[-1] + (len(logs) - 1) * np.log(4 * largest / 3) > best - 35
            ):
                k = len(logs)
                logs.append(a[0])
                best = max(best, a[0] + k * np.log(4 * largest / 3))
                a = np.logaddexp(
                    np.log(k + misses - power) + a, np.append(a[1:], -np.inf)
                ) - np.log(k + 1)
        k = np.flatnonzero(np.isfinite(logs))
        x = 4 * self.reference_p / 3
        logs = np.array(logs)[k] + k * np.log(x) + misses * np.log1p(-x)
        return LERPolynomial(
            self.reference_p,
            [4 / 3],
            k,
            np.full((len(k), 1), misses),
            logs,
            max_p=0.75,
            covered=[(0, largest)],
            metadata=about,
        )

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the profile as JSON."""
        data = {
            "format": self.FORMAT,
            "schema_version": self.SCHEMA_VERSION,
            "conditional_ler": self._f.tolist(),
            "modeled_weights": self._modeled.tolist(),
            "sample_counts": self._shots.tolist(),
            "failure_counts": self._failures.tolist(),
            "metadata": self.metadata,
            "total_rate": self.total_rate,
            "reference_p": self.reference_p,
            "low": self._low.tolist(),
            "high": self._high.tolist(),
            "more": self._more.tolist(),
            "variance": self._variance.tolist(),
            # of the first f(n), lower triangle
            "covariance": [row[: i + 1].tolist() for i, row in enumerate(self._corner)],
            "df": self.df if np.isfinite(self.df) else None,
            "groups": self._groups.tolist(),
            "joint": self._joint.tolist(),
            "hidden": self._hidden.tolist(),
            "tops": [column[column > 0].tolist() for column in self._tops.T],
            "tries": self._tries,
        }
        Path(path).write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> LERProfile:
        """Read a profile that :meth:`save` has written, also with version 1.1."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except ValueError:  # no text, or no JSON
            data = None
        old = {
            "format",
            "schema_version",
            "conditional_ler",
            "modeled_weights",
            "sample_counts",
            "failure_counts",
            "metadata",
        }
        fields = {
            1: old | {"num_noise"},
            2: old
            | {
                "total_rate",
                "reference_p",
                "low",
                "high",
                "more",
                "variance",
                "covariance",
                "df",
                "groups",
                "joint",
                "hidden",
                "tops",
                "tries",
            },
        }
        version = data.get("schema_version") if isinstance(data, dict) else None
        if type(version) is not int or version not in fields or data.get("format") != cls.FORMAT:
            raise ValueError(f"{path} is not a profile that this version of ScaLERQEC can read")
        if set(data) != fields[version]:
            raise ValueError(f"{path} is damaged: its fields are not those of a profile")
        del data["format"], data["schema_version"]
        if version == 1:
            if data.pop("num_noise") != len(data["conditional_ler"]) - 1:
                raise ValueError(
                    f"{path} is damaged: num_noise does not fit to the number of entries"
                )
            return cls(**data)
        variance, corner = np.array(data.pop("variance"), float), data["covariance"]
        covariance = np.diag(variance) if corner else variance
        for i, row in enumerate(corner):
            covariance[i, : i + 1] = covariance[: i + 1, i] = row
        tops = np.zeros((max(map(len, data["tops"]), default=0), len(data["tops"])))
        for column, values in zip(tops.T, data["tops"]):
            column[: len(values)] = values
        return cls(
            **(
                data
                | {
                    "covariance": covariance,
                    "df": np.inf if data["df"] is None else data["df"],
                    "groups": data["groups"] or None,
                    "tops": tops,
                }
            )
        )

    def plot(
        self, p_values: Any = None, *, scale: Any = None, ax: Axes | None = None, **plot_kwargs: Any
    ) -> Axes:
        """Draw the logical error rate over p, or over ``scale``, with its 95 % interval, and return
        the axes.

        The line is dashed where more than a tenth of the value comes from f(n) that were not
        measured. A second, lighter band shows what is ``possible`` where it is not in the interval.
        ``plot_kwargs`` go to Matplotlib's ``plot``.
        """
        result = self.curve(p_values, scale=scale)
        x = result.p if scale is None else result.scale
        if x.ndim != 1 or not x.size:
            raise ValueError("p_values or scale must be a list of at least one number")
        with warnings.catch_warnings():  # what they say, the picture shows
            warnings.simplefilter("ignore")
            self.evaluate(p_values, scale=scale)
        if ax is None:
            import matplotlib.pyplot as plt

            _, ax = plt.subplots(layout="constrained")
        guessed = result.modeled_ler > UNSURE * result.ler
        (line,) = ax.plot(x, np.where(guessed, np.nan, result.ler), **plot_kwargs)
        if guessed.any():  # one more point on each side, so that there is no gap
            near = guessed | np.append(guessed[1:], False) | np.append(False, guessed[:-1])
            ax.plot(
                x,
                np.where(near, result.ler, np.nan),
                **(plot_kwargs | {"label": None, "color": line.get_color(), "linestyle": "--"}),
            )
        ax.fill_between(x, result.low, result.high, color=line.get_color(), alpha=0.2, linewidth=0)
        if (left := result.possible > UNSURE * result.ler).any():
            ax.fill_between(
                x,
                result.high,
                np.minimum(1, result.high + left * result.possible),
                color=line.get_color(),
                alpha=0.08,
                linewidth=0,
            )
        if (x > 0).all():
            ax.set_xscale("log")
        if (result.ler > 0).all():
            ax.set_yscale("log")
            ax.set_ylim(bottom=result.ler.min() / 3)  # an interval may begin at 0
        ax.set_xlabel("physical error rate p" if scale is None else "factor for all fault rates")
        ax.set_ylabel("logical error rate")
        return ax


def noise_factor(p_values: Any, reference_p: float) -> np.ndarray:
    """What multiplies all fault rates if uniform depolarizing noise gets the strength p instead of
    ``reference_p``.
    """
    p = _probabilities(p_values)
    if (p >= 0.75).any():
        raise ValueError(
            "uniform depolarizing noise with p >= 3/4 is not a series of independent faults"
        )
    return np.log1p(-4 * p / 3) / np.log1p(-4 * reference_p / 3)


def strength(factor: Any, reference_p: float) -> np.ndarray:
    """The p of uniform depolarizing noise whose fault rates are ``factor`` times those for
    ``reference_p``.
    """
    return -0.75 * np.expm1(np.asarray(factor, float) * np.log1p(-4 * reference_p / 3))


def _probabilities(values: Any) -> np.ndarray:
    result = np.asarray(values, float)
    if not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise ValueError("probabilities must be finite and lie between 0 and 1")
    return result


def _readonly(values: Any, dtype: Any) -> np.ndarray:
    array = np.asarray(values, dtype)
    # nobody can make this writable again
    return np.frombuffer(array.tobytes(), array.dtype).reshape(array.shape)


def _column(values: Any, default: np.ndarray, name: str) -> np.ndarray:
    """`values` or the default, checked: one entry for every number of faults."""
    array = default if values is None else np.asarray(values)
    kinds = {"b": "b", "i": "iu", "f": "iuf"}[default.dtype.kind]
    if (
        array.shape != default.shape
        or array.dtype.kind not in kinds
        or not np.isfinite(array).all()
        or (array < 0).any()
    ):
        raise ValueError(
            f"{name} must have one entry for every number of faults: "
            + {"b": "True or False", "i": "an integer >= 0", "f": "a number >= 0"}[
                default.dtype.kind
            ]
        )
    return _readonly(array, default.dtype)


def _poisson(rate: Any, n: np.ndarray) -> np.ndarray:
    return np.exp(xlogy(n, rate) - rate - gammaln(n + 1))
