"""Thresholds: below which noise does a larger code help?

    from scalerqec import SD6NoiseModel, codes, threshold

    def memory(d, p):
        return SD6NoiseModel(p).apply(codes.surface_code(d).memory(rounds=d))

    result = threshold(memory, sizes=(5, 7, 9), ps=(0.001, 0.02))
    print(result)            # the threshold with its error, the quality of the fit, and all points
    result.save("threshold.html")    # interactive curves. In a notebook, `result` alone shows them

The family is any function of a size and a noise strength that returns a noisy circuit, or anything
else that `logical_error_rate` accepts. So the threshold of a code, of a decoder and of a noise
model are all found in the same way.

**Method.** Near the threshold p_c, the logical error rates of all sizes d follow one curve in the
variable x = (p - p_c) d^(1/nu), where nu is a critical exponent (Wang, Harrington and Preskill,
quant-ph/0207088). `Threshold` fits A + B x + C x^2 to all points at once. The error of p_c comes
from the errors of the points; if the points scatter more around the curve than that explains, it is
enlarged accordingly. Small codes follow the curve only roughly. `without_smallest` is the result
without the smallest size: a difference beyond the errors says that larger codes are needed.
"""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, ClassVar

import numpy as np

from .curves import Curves, Point, _read, checked, kept_points, own_seed, per_round, write_points
from .inputs import experiment
from .rare.monte_carlo import monte_carlo

SPREAD = 0.15  # the points of the fit lie so far around the crossing, relative to it
POINTS = 7  # so many values of p for the fit
MOVES = 5  # so often more points are added on one side if the crossing is not well inside
QUICK = 10  # the search for the crossing compares two sizes with 1/QUICK of the shots of a point


@dataclass(frozen=True)
class Threshold(Curves):
    """The result of `threshold`: the points, and the threshold if they show one.

    `Curves` has more about the points.
    """

    p: float = field(default=math.nan, compare=False)  # the threshold
    error: float = field(default=math.nan, compare=False)  # its standard error
    nu: float = field(default=math.nan, compare=False)  # the critical exponent
    curve: tuple[float, float, float] = field(default=(math.nan,) * 3, compare=False)  # A, B and C
    # sum of the squared deviations from the curve, in units of the errors of the points
    chi2: float = field(default=math.nan, compare=False)
    # number of points minus the five parameters: chi2 should be about as large
    freedom: int = field(default=0, compare=False)
    # the threshold without the smallest size
    without_smallest: float = field(default=math.nan, compare=False)
    reason: str = field(default="", compare=False)  # why there is none

    _title: ClassVar[str] = "Threshold: logical error rates by ScaLERQEC"

    @classmethod
    def fit(cls, points: Iterable[Point], unit: str = "shot") -> Threshold:
        """Fit the curve to points that were measured before."""
        points = tuple(sorted(points, key=lambda x: (x.size, x.p)))
        try:
            p, error, nu, curve, chi2 = _fit(points)
        except ValueError as no:
            return cls(points, reason=str(no), unit=unit)
        sizes = sorted({x.size for x in points})
        try:
            other = _fit([x for x in points if x.size > sizes[0]])[0]
        except ValueError:
            other = math.nan
        return cls(points, p, error, nu, curve, chi2, len(points) - 5, other, unit=unit)

    def at(self, size: float, p: float) -> float:
        """The logical error rate on the fitted curve."""
        x = (p - self.p) * size ** (1 / self.nu)
        return self.curve[0] + self.curve[1] * x + self.curve[2] * x * x

    @classmethod
    def load(cls, file: str | os.PathLike[str]) -> Threshold:
        """Reads what `save` wrote into a .json file, or the `file` of `threshold`, and fits it
        again.
        """
        return cls.fit(*_read(file))

    def _threshold(self) -> dict[str, Any]:
        names = "p", "error", "nu", "curve", "chi2", "freedom", "without_smallest", "reason"
        return {
            name: None
            if isinstance(x := getattr(self, name), float) and not math.isfinite(x)
            else x
            for name in names
            if not (name == "curve" and self.reason)
        }

    def plot(self, axes: Any = None) -> Any:
        """Draw the points and the curves with matplotlib. Returns the axes."""
        import matplotlib.pyplot as plt

        axes = plt.subplots()[1] if axes is None else axes
        for size in self.sizes:
            mine = [x for x in self.points if x.size == size and x.failures]
            ps = [x.p for x in mine]
            below, above = [x.ler - x.low for x in mine], [x.high - x.ler for x in mine]
            line = axes.errorbar(
                ps,
                [x.ler for x in mine],
                (below, above),
                fmt="o",
                ms=4,
                capsize=2,
                label=f"size {size:g}",
            )
            if ps and not self.reason:
                fine = np.linspace(min(ps), max(ps), 100)
                axes.plot(fine, [self.at(size, p) for p in fine], color=line[0].get_color(), lw=1)
        if not self.reason:
            axes.axvline(self.p, color="gray", lw=1, ls="--")
        axes.set(
            xlabel="noise strength p", ylabel=f"logical error rate per {self.unit}", yscale="log"
        )
        axes.legend()
        return axes

    def _head(self) -> str:
        if self.reason:
            return f"no threshold: {self.reason}"
        head = (
            f"threshold p = {_short(self.p, self.error)}, nu = {self.nu:.2f}, chi^2 = "
            f"{self.chi2:.1f} for {self.freedom} degrees of freedom"
        )
        return head + (
            f"\nwithout the smallest size: p = {self.without_smallest:.4g}"
            if math.isfinite(self.without_smallest)
            else ""
        )

    @property
    def findings(self) -> tuple[str, ...]:
        """What the points say, in sentences."""
        said = [
            f"There is no threshold here: {self.reason}."
            if self.reason
            else f"The threshold is p = {_short(self.p, self.error)}: below it, larger codes are better."
        ]
        if (
            not self.reason
            and self.freedom > 0
            and self.chi2 > self.freedom + 3 * math.sqrt(2 * self.freedom)
        ):
            said.append(
                "The points scatter around the fitted curve more than their errors explain (chi^2 "
                f"= {self.chi2:.0f} for {self.freedom} degrees of freedom), so the error was "
                "enlarged. Larger codes or points closer to the threshold would help."
            )
        if (
            math.isfinite(self.without_smallest)
            and abs(self.without_smallest - self.p) > 3 * self.error
        ):
            said.append(
                f"Without the smallest size, the threshold is {self.without_smallest:.4g}. This "
                "differs by more than the error, so the codes are too small for the last digits."
            )
        return tuple(said)


def threshold(
    family: Callable[[Any, float], Any],
    sizes: Sequence[float],
    ps: Sequence[float],
    *,
    decoder: Any = None,
    shots: int = 100_000,
    failures: int | None = None,
    rounds: Callable[[Any], float] | None = None,
    file: str | os.PathLike[str] | None = None,
    workers: int = 1,
    seed: int = 0,
) -> Threshold:
    """Measure the logical error rates of a family of circuits around its threshold, and fit it.

    Args:
        family: A function of a size and of the noise strength p that returns a noisy circuit.
        sizes: Two or more sizes, usually the distances of the codes. They enter the fit as numbers.
        ps: The strengths of the noise. Only two of them are the limits of a search: the crossing
            between is found by bisection, and then the points of the fit are placed around it.
        decoder: As for `logical_error_rate`.
        shots: For every point.
        failures: Stop a point after so many failures.
        rounds: A function of the size, such as ``lambda d: d``: then the logical error rates, and
            so the threshold, are those per round, (1 - (1 - 2 P)^(1 / rounds)) / 2 for P per shot.
            By default they are per shot.
        file: A JSON file that keeps all points. A run that was interrupted goes on where it ended,
            and a point that is already there is not measured again. Use one file for one family and
            one decoder.
        workers: Number of processes.
        seed: Starts the random numbers.
    """
    sizes, ps = checked(sizes, ps, least=2)
    for name, value in ("shots", shots), ("failures", failures):
        if value is not None and not (isinstance(value, Integral) and value >= 3):
            raise ValueError(f"{name} must be an integer, at least 3, not {value!r}")
    unit = "shot" if rounds is None else "round"
    points = kept_points(file, unit)
    known = {(x.size, x.p) for x in points}

    def measure(size: Any, p: float, n: int) -> Point:
        e = experiment(family(size, p), decoder=decoder, workers=workers)
        try:
            found = monte_carlo(e, shots=n, failures=failures, seed=own_seed(seed, size, p, n))
        finally:
            e.close()
        # by the last of `failures`: this shot ends the experiment
        stopped = found.details.get("stopped_at")
        n, bad = (
            (stopped, failures) if stopped else (found.details["kept"], found.details["failures"])
        )
        values = (
            x if rounds is None else per_round(x, rounds(size))
            for x in (found.ler, found.low, found.high)
        )
        return Point(float(size), p, int(n), int(bad), *values)

    def fill(ps: Iterable[float]) -> Threshold:
        for p in ps:
            for size in sizes:
                if (float(size), p) not in known:
                    points.append(measure(size, p, shots))
                    known.add((float(size), p))
                    if file is not None:
                        write_points(file, points, unit)
        return Threshold.fit(points, unit)

    if len(ps) > 2:
        return fill(ps)
    small, large = min(sizes), max(sizes)
    center = _crossing(
        lambda size, p: measure(size, p, max(shots // QUICK, 1000)), small, large, *ps
    )
    if isinstance(center, str):
        return Threshold(tuple(points), reason=center, unit=unit)
    half = POINTS // 2
    first, last = -half, half
    for _ in range(1 + MOVES):  # until the threshold is well inside the points
        ps = [float(f"{center * (1 + SPREAD * i / half):.4g}") for i in range(first, last + 1)]
        result = fill(p for p in ps if 0 < p < 1)
        if result.reason:
            ler = {(x.size, x.p): x.ler for x in points}
            helps = sum(ler[large, p] < ler[small, p] for p in ps if (large, p) in ler)
            up = 2 * helps > len(ps)
        elif ps[1] < result.p < ps[-2]:
            break
        else:
            up = result.p > ps[len(ps) // 2]
        first, last = (first, last + half) if up else (first - half, last)
    return result


def _crossing(
    measure: Callable[[Any, float], Point], small: Any, large: Any, low: float, high: float
) -> float | str:
    """Where the larger code begins to be worse than the smaller one: the middle of the range where
    both are equal within errors.
    """

    def compare(
        p: float, last: tuple[Point, Point] | None
    ) -> tuple[bool | None, tuple[Point, Point]]:
        """Is the larger code worse? None if one cannot see it."""
        a, b = two = measure(small, p), measure(large, p)
        if abs(b.ler - a.ler) >= 2.5 * math.hypot(a.error, b.error):
            return b.ler > a.ler, two
        if max(a.failures, b.failures) < 10:  # far below the threshold
            return False, two
        if last and all(
            abs(x.ler - y.ler) < 2.5 * math.hypot(x.error, y.error) for x, y in zip(two, last)
        ):
            return True, two  # as bad as with the strongest noise: nothing is corrected any more
        return None, two

    def edge(
        low: float, high: float, wanted: Callable[[bool | None], bool]
    ) -> tuple[float, float, bool | None]:
        """Bisection.

        It ends early where the two codes are equal, if that is not `wanted` to be on one side.
        """
        while high / low > 1.05:
            middle = math.sqrt(low * high)
            worse = compare(middle, last)[0]
            if worse is None and wanted is None:
                return middle, middle, None
            low, high = (
                (low, middle) if (worse if wanted is None else wanted(worse)) else (middle, high)
            )
        return low, high, True

    worse, last = compare(high, None)
    if worse is False:
        return f"at p = {high:g} the larger code is still better: the threshold is higher"
    if compare(low, last)[0] is True:
        return (
            f"at p = {low:g} the larger code is already worse: the threshold is lower, or there is "
            "none"
        )
    a, b, seen = edge(low, high, None)
    if seen is None:  # both ends of the range where the two are equal within errors
        a, b = (
            edge(low, a, lambda worse: worse is not False)[1],
            edge(b, high, lambda worse: worse is True)[0],
        )
    return math.sqrt(a * b)


def _fit(points: Sequence[Point]) -> tuple[float, float, float, tuple[float, float, float], float]:
    from scipy.optimize import OptimizeWarning, curve_fit

    size, p, ler, error = (
        np.array([(x.size, x.p, x.ler, max(x.error, 1e-300)) for x in points]).reshape(-1, 4).T
    )
    if len({*size}) < 2 or len({*p}) < 3 or len(points) < 6:
        raise ValueError("a fit needs at least two sizes, three values of p and six points")

    def curve(at: np.ndarray, pc: float, nu: float, *abc: float) -> np.ndarray:
        x = (at[1] / unit - pc) * at[0] ** (1 / nu)
        return abc[0] + abc[1] * x + abc[2] * x * x

    unit, best = float(np.mean(p)), None
    at = np.array([size, p])
    for pc in np.linspace(p.min(), p.max(), 9) / unit:
        for nu in 1.0, 1.7:
            x = (p / unit - pc) * size ** (1 / nu)
            design = np.vander(x, 3, increasing=True) / error[:, None]
            abc = np.linalg.lstsq(design, ler / error, rcond=None)[0]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", (OptimizeWarning, RuntimeWarning))
                    found, cov = curve_fit(
                        curve,
                        at,
                        ler,
                        (pc, nu, *abc),
                        error,
                        absolute_sigma=True,
                        bounds=([0, 0.2] + [-np.inf] * 3, [np.inf, 20] + [np.inf] * 3),
                    )
            except RuntimeError:  # it did not converge from here
                continue
            chi2 = float((((curve(at, *found) - ler) / error) ** 2).sum())
            if best is None or chi2 < best[0]:
                best = chi2, found, cov
    if best is None:
        raise ValueError("the fit does not converge")
    chi2, found, cov = best
    pc, wide = (
        found[0] * unit,
        math.sqrt(max(cov[0, 0], 0)) * unit * math.sqrt(max(1.0, chi2 / max(len(points) - 5, 1))),
    )
    if (
        not (p.min() <= pc <= p.max())
        or not math.isfinite(wide)
        or found[3] <= 2 * math.sqrt(max(cov[3, 3], 0))
    ):
        raise ValueError(
            "the curves of the different sizes do not cross between the smallest and the largest p"
        )
    curve_of_p = tuple(float(x / unit**i) for i, x in enumerate(found[2:]))
    return float(pc), wide, float(found[1]), curve_of_p, chi2


def _short(value: float, error: float) -> str:
    """Such as 0.00734(5): the error of the last digit is in brackets."""
    if not (error > 0 and math.isfinite(error)):
        return f"{value:.4g}"
    digits = max(0, 1 - math.floor(math.log10(error)))
    last = round(error * 10**digits)
    if last >= 30:
        digits, last = max(0, digits - 1), round(error * 10 ** max(0, digits - 1))
    return f"{value:.{digits}f}({last})" if digits else f"{value:.4g} +- {error:.2g}"
