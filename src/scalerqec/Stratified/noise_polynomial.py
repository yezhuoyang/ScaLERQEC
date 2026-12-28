"""A logical error rate as a polynomial in p, estimated from samples or exact.

The factored basis avoids the cancellation of high-degree power coefficients. All coefficients are
fixed when the polynomial is created; no curve fitting occurs.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import numpy as np

Ranges = tuple[tuple[float, float], ...]
CERTAIN = 1 - 4e-16  # a trial of a larger probability (it is 1 up to rounding) fires for certain


def _frozen(values, dtype):
    array = np.asarray(values, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=dtype).reshape(array.shape)


def _nonnegative_integers(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "iu" or np.any(array < 0) or np.any(array > np.iinfo(np.int64).max):
        raise ValueError(f"{name} must contain nonnegative integers.")
    return array


def integer(value: Any, name: str, minimum: int = 0) -> int:
    """`value` as an int. ValueError if it is no whole number, or less than `minimum`."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def log_rest(q):
    """log(1 - q)"""
    with np.errstate(divide="ignore"):
        return np.log1p(-np.where(q > CERTAIN, 1.0, q))


def log_sum(logs: np.ndarray) -> np.ndarray:
    """log(sum of exp(logs)) over the first axis"""
    peak = logs.max(axis=0)
    with np.errstate(divide="ignore"):
        return peak + np.log(np.exp(logs - np.where(np.isfinite(peak), peak, 0.0)).sum(axis=0))


def log_sums(logs: np.ndarray, first: np.ndarray) -> np.ndarray:
    """log(sum of exp(logs)) for each of the stretches that begin at the places `first`"""
    peak = np.maximum.reduceat(logs, first)
    # reduceat adds in pairs: a running sum of ten million equal numbers would be wrong by 1e-10.
    return peak + np.log(
        np.add.reduceat(np.exp(logs - np.repeat(peak, np.diff(first, append=len(logs)))), first)
    )


def covered_ranges(
    reference_p: float, max_p: float, good: Callable[[np.ndarray], np.ndarray]
) -> Ranges | None:
    """The ranges of p in which `good(ps)` holds: p = 0, and from 1e-9 reference_p to max_p.

    None: everywhere.

    Tested at 8 points per decade, and at 15 points between a good and a bad one.
    """
    if math.isinf(max_p):  # without noise all p are alike
        return None if good(np.zeros(1))[0] else ()
    low = max(1e-9 * reference_p, 1e-300)
    grid = np.geomspace(low, max_p, 2 + math.ceil(8 * math.log10(max_p / low)))
    grid[-1] = max_p
    inside = good(np.append(0.0, grid))
    ranges, inside = [(0.0, 0.0)] if inside[0] else [], inside[1:]
    change = np.flatnonzero(inside[1:] != inside[:-1])  # between these points and the next ones
    steps = np.exp(np.linspace(np.log(grid[change]), np.log(grid[change + 1]), 17)[1:-1])
    hits = good(steps.ravel()).reshape(steps.shape)
    borders = []
    for i, points, hit in zip(change, steps.T, hits.T):
        if inside[i]:
            borders.append(np.append(grid[i], points)[np.argmin(np.append(hit, False))])
        else:
            borders.append(
                np.append(grid[i + 1], points[::-1])[np.argmin(np.append(hit[::-1], False))]
            )
    ends = [*([grid[0]] if inside[0] else []), *borders, *([max_p] if inside[-1] else [])]
    return tuple(ranges + [(float(a), float(b)) for a, b in zip(ends[::2], ends[1::2])])


def arrays_in(path):
    """Opens a file with arrays.

    If it is of another kind, the error of NumPy recommends to allow pickled objects, which can run
    any code.
    """
    try:
        return np.load(path, allow_pickle=False)
    except ValueError:
        raise ValueError(f"Unsupported format: {path} contains no arrays.") from None


class LERPolynomial:
    r"""A polynomial in the positive factored likelihood basis.

    .. math::

        \widehat L(p) = \sum_s A_s (p/p_0)^{K_s}
          \prod_g [(1-c_g p)/(1-c_g p_0)]^{M_{sg}}.

    ``log_coefficients`` stores log(A_s), allowing tiny reference contributions to become measurable
    at other p without underflow. Repeated terms are combined.

    Samples that were taken for some p say little about very different p. ``covered`` lists the
    ranges of p in which the samples determine the value; outside, calling the polynomial is refused
    unless ``extrapolate=True``. It is None if there is no such limit, because the terms are exact,
    or if nothing is known about it: for files of version 1.1.0 and for terms given by hand.

    This object contains the estimated function, not its sampling uncertainty. Use the originating
    profile for standard errors and intervals. Increasing export precision does not remove the
    uncertainty of the coefficients.
    """

    def __init__(
        self,
        reference_p,
        rates,
        active,
        misses,
        log_coefficients,
        *,
        max_p,
        metadata=None,
        covered: Sequence[Sequence[float]] | None = None,
    ):
        reference_p, max_p = float(reference_p), float(max_p)
        rates = np.asarray(rates, dtype=float)
        active = _nonnegative_integers(active, "active")
        misses = _nonnegative_integers(misses, "misses")
        logs = np.asarray(log_coefficients, dtype=float)
        if (
            not math.isfinite(reference_p)
            or reference_p <= 0
            or math.isnan(max_p)
            or reference_p >= max_p
            or rates.ndim != 1
            or not np.isfinite(rates).all()
            or np.any(rates < 0)
            or np.any(rates * reference_p >= 1)
        ):
            raise ValueError("Invalid reference probability, domain, or rate coefficients.")
        n = active.size
        if (
            active.shape != (n,)
            or misses.shape != (n, len(rates))
            or logs.shape != (n,)
            or not np.isfinite(logs).all()
        ):
            raise ValueError(
                "Polynomial term arrays have incompatible shapes or nonfinite coefficients."
            )
        if len(rates) and rates.max() > 0 and max_p > 1 / rates.max():
            raise ValueError("Polynomial domain exceeds the channel probability domain.")
        small = np.min_scalar_type(int(max(active.max(initial=0), misses.max(initial=0))))
        rows = np.column_stack([active.astype(small), misses.astype(small)]).astype(
            small.newbyteorder(">"), order="C"
        )
        # Strings of bytes are compared much faster than rows of numbers, and in the same order if
        # the first byte is the highest.
        _, first, inverse = np.unique(
            rows.view(f"V{rows.shape[1] * rows.itemsize}").ravel(),
            return_index=True,
            return_inverse=True,
        )
        unique, order = rows[first], np.argsort(inverse, kind="stable")
        logs = log_sums(logs[order], np.searchsorted(inverse[order], np.arange(len(unique))))
        self.reference_p = reference_p
        self.max_p = max_p
        self.rates = _frozen(rates, np.float64)
        self.active = _frozen(unique[:, 0], np.int64)
        self.misses = _frozen(unique[:, 1:], np.min_scalar_type(int(unique[:, 1:].max(initial=0))))
        self.log_coefficients = _frozen(logs, np.float64)
        self.covered: Ranges | None = (
            None if covered is None else tuple((float(a), float(b)) for a, b in covered)
        )
        if self.covered is not None and not all(0 <= a <= b <= max_p for a, b in self.covered):
            raise ValueError("The covered ranges must lie inside the domain of the polynomial.")
        self._metadata = json.dumps(metadata or {}, allow_nan=False)

    @property
    def metadata(self):
        """What was written down about the origin of the polynomial, as a new dictionary."""
        return json.loads(self._metadata)

    @property
    def num_terms(self):
        """The number of different products of rates."""
        return len(self.active)

    @property
    def degree(self):
        """Degree upper bound; cancellations may reduce the actual degree."""
        return int(
            np.max(
                self.active + self.misses[:, self.rates > 0].sum(axis=1, dtype=np.int64), initial=0
            )
        )

    def is_covered(self, probabilities) -> np.ndarray:
        """Whether the samples determine the value at these p (True everywhere if `covered` is
        None).
        """
        p = np.asarray(probabilities, float)
        if self.covered is None:
            return np.ones(p.shape, bool)
        inside = np.zeros(p.shape, bool)
        for a, b in self.covered:
            inside |= (p >= a * (1 - 1e-12)) & (p <= b * (1 + 1e-12))
        return inside

    def __call__(self, probabilities, *, extrapolate: bool = False):
        """The value at one p or at an array of p.

        Outside the `covered` ranges this raises ValueError, unless `extrapolate` is true: then the
        result is what the samples say, and that can be wrong by orders of magnitude.
        """
        p = np.asarray(probabilities, dtype=float)
        if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > self.max_p):
            raise ValueError(f"p must be finite and between 0 and {self.max_p}.")
        if not extrapolate and not self.is_covered(p).all():
            outside = float(p[~self.is_covered(p)].flat[0])
            known = [
                f"p = {a:.3g}" if a == b else f"{a:.3g} <= p <= {b:.3g}"
                for a, b in self.covered or ()
                if b > 0
            ]
            places = (
                f"at p = {outside:g}, only for "
                + " or ".join(known[:9] + ["..."] * (len(known) > 9))
                if known
                else "at any p > 0"
            )
            # of `sample_until_accuracy`: it draws for the requested p, and all weights
            control = self.metadata.get("accuracy_control")
            sampled, advice = (
                (control["requested_p_values"], "more samples")
                if control
                else ([self.reference_p], "more samples or larger weights")
            )
            if not any(math.isclose(outside, q, rel_tol=0.5) for q in sampled):
                advice = (
                    "samples for this p, with sample_until_accuracy or from "
                    "LinearNoiseModel(model.circuit_at(p), p)"
                )
            raise ValueError(
                f"The samples behind this polynomial do not determine it {places}. Take {advice}, "
                "or pass extrapolate=True to evaluate it all the same."
            )
        flat = p.ravel()
        result = np.concatenate(
            [self._values(flat[i : i + 1000]) for i in range(0, max(1, len(flat)), 1000)]
        ).reshape(p.shape)
        return float(result) if p.ndim == 0 else result

    def _values(self, p: np.ndarray) -> np.ndarray:
        used = self.rates > 0
        rest = (
            log_rest(np.outer(self.rates[used], p))
            - log_rest(self.rates[used] * self.reference_p)[:, None]
        )
        # these trials fire: terms in which one of them did not are impossible
        certain = np.isneginf(rest)
        rest[certain] = 0.0
        ratio = np.log(np.where(p > 0, p, 1.0)) - math.log(self.reference_p)
        total, step = np.full(len(p), -np.inf), 1 + 2_000_000 // (len(p) + len(self.rates) + 1)
        for start in range(0, self.num_terms, step):
            part = slice(start, start + step)
            active, misses = self.active[part], self.misses[part][:, used].astype(float)
            logs = np.outer(active, ratio) + misses @ rest + self.log_coefficients[part, None]
            logs[np.ix_(active > 0, p == 0)] = -np.inf
            if certain.any():
                logs[misses @ certain > 0] = -np.inf
            total = np.logaddexp(total, log_sum(logs))
        with np.errstate(over="raise"):
            return np.exp(total)

    def power_coefficients(self, *, precision=50, max_degree=100):
        """Return Decimal coefficients (constant first), with guarded expansion.

        Prefer the factored callable for numerical evaluation. Even accurately exported coefficients
        can catastrophically cancel in ordinary floating point for large circuits. The guard
        requires explicit opt-in to costly expansion; the factored polynomial has no such degree
        restriction.
        """
        precision = integer(precision, "precision", 16)
        max_degree = integer(max_degree, "max_degree")
        if self.degree > max_degree:
            raise ValueError(
                f"Polynomial degree {self.degree} exceeds max_degree={max_degree}; use its "
                "factored form or explicitly increase the guard."
            )
        with localcontext() as context:
            context.prec = precision
            p0 = Decimal(str(self.reference_p))
            rates = [Decimal(str(rate)) for rate in self.rates]
            coefficients = [Decimal(0)] * (self.degree + 1)
            for k, ms, log_a in zip(self.active, self.misses, self.log_coefficients):
                k = int(k)
                amplitude = Decimal(str(log_a)).exp() / p0**k
                term = [Decimal(1)]
                for rate, m in zip(rates, ms):
                    m = int(m)
                    if not m or not rate:
                        continue
                    amplitude /= (1 - rate * p0) ** m
                    factor = [Decimal(math.comb(m, j)) * (-rate) ** j for j in range(m + 1)]
                    product = [Decimal(0)] * (len(term) + m)
                    for i, a in enumerate(term):
                        for j, b in enumerate(factor):
                            product[i + j] += a * b
                    term = product
                for j, coefficient in enumerate(term):
                    coefficients[k + j] += amplitude * coefficient
            return tuple(+coefficient for coefficient in coefficients)

    def to_sympy(self, symbol="p", *, expanded=False, precision=30, max_degree=100):
        """Export a symbolic function of p, without fitting p-grid values."""
        import sympy as sp

        precision = integer(precision, "precision", 16)
        p = sp.Symbol(symbol) if isinstance(symbol, str) else symbol
        if not isinstance(p, sp.Symbol):
            raise TypeError("symbol must be a name or a SymPy Symbol.")
        if expanded:
            coefficients = self.power_coefficients(precision=precision, max_degree=max_degree)
            return sp.Add(
                *(sp.Float(str(c), precision) * p**j for j, c in enumerate(coefficients) if c)
            )
        p0 = sp.Float(str(self.reference_p), precision)
        terms = []
        for k, ms, log_a in zip(self.active, self.misses, self.log_coefficients):
            a = sp.exp(sp.Float(str(log_a), precision)).evalf(precision)
            factors = [a, (p / p0) ** int(k)]
            for rate, m in zip(self.rates, ms):
                if rate and m:
                    c = sp.Float(str(rate), precision)
                    factors.append(((1 - c * p) / (1 - c * p0)) ** int(m))
            terms.append(sp.Mul(*factors))
        return sp.Add(*terms)

    def save(self, path):
        """Write the polynomial to a file that `load` reads."""
        manifest = {
            "format": "scalerqec.ler-polynomial",
            "version": 1,
            "reference_p": self.reference_p,
            "max_p": self.max_p if math.isfinite(self.max_p) else None,
            "metadata": self.metadata,
            "covered": self.covered,
        }
        with Path(path).open("wb") as file:
            np.savez_compressed(
                file,
                manifest=np.array(json.dumps(manifest, allow_nan=False)),
                rates=self.rates,
                active=self.active,
                misses=self.misses,
                log_coefficients=self.log_coefficients,
            )

    @classmethod
    def load(cls, path):
        """A polynomial from a file that `save` wrote. ValueError if the file holds another thing."""
        with arrays_in(path) as data:
            manifest = json.loads(str(data["manifest"]))
            if manifest.get("format") != "scalerqec.ler-polynomial" or manifest.get("version") != 1:
                raise ValueError("Unsupported LER polynomial format.")
            return cls(
                manifest["reference_p"],
                data["rates"],
                data["active"],
                data["misses"],
                data["log_coefficients"],
                max_p=manifest["max_p"] if manifest["max_p"] is not None else math.inf,
                metadata=manifest["metadata"],
                covered=manifest.get("covered"),
            )
