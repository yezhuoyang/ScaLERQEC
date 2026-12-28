"""Thresholds: below which noise does a larger code help?

    from scalerqec import SD6NoiseModel, codes, threshold

    def memory(d, p):
        return SD6NoiseModel(p).apply(codes.surface_code(d).memory(rounds=d))

    result = threshold(memory, sizes=(5, 7, 9), ps=(0.001, 0.02))
    print(result)            # the threshold with its error, what to think of the fit, and all points
    result.save("threshold.html")    # interactive curves. In a notebook, `result` alone shows them

The family is any function of a size and a noise strength that returns a noisy circuit, or anything
else that `logical_error_rate` accepts. So the threshold of a code, of a decoder and of a noise
model are all found in the same way.

**Method.** Near the threshold p_c, the logical error rates of all sizes d follow one curve in the
variable x = (p - p_c) d^(1/nu), where nu is a critical exponent (Wang, Harrington and Preskill,
quant-ph/0207088). `Threshold` fits A + B x + C x^2 to all points at once. The error of p_c comes
from the errors of the points. If the points scatter around the curve more than that explains, it is
enlarged by all of the excess, because such a deviation is not random. Another term D x^3 would hide
it: p_c would be nearly the same, and its error too small.

**When there is no threshold.** The fit also finds a crossing where there is none. So its curves are
compared with a single one for all sizes. If chi^2 is not smaller by GAIN, the result says that no
threshold is seen, and why. In 18,000 simulated families whose sizes were all alike, this never
failed.

**What the error does not contain.** The crossing of small codes moves with their size, and points
of small codes can follow the curve well and still give a value that is a few per cent off.
`without_smallest` is the result without the smallest size: a difference beyond the errors says that
larger codes are needed.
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
from numpy.typing import NDArray

from .curves import Curves, Plan, Point, checked, own_seed, read_points, write_points
from .inputs import experiment
from .rare.monte_carlo import monte_carlo

SPREAD = 0.15  # the points of the fit lie so far around the crossing, relative to it
POINTS = 7  # so many values of p for the fit
MOVES = 5  # so often more points are added on one side if the crossing is not well inside
NU = 0.2, 20.0  # the critical exponent is looked for between these limits
# So much smaller must chi^2 be if every size has a curve of its own. For equal curves the gain was
# 15 at most (18,000 simulated families). At real crossings it was 26 or more with 100,000 shots, and
# with 20,000 shots half of the time above 8 to 300, depending on how steep the curves are.
GAIN = 16
QUICK = 10  # the search for the crossing compares two sizes with 1/QUICK of the shots of a point


@dataclass(frozen=True, repr=False)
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
        """Fit the curve to points that were measured before.

        If they show no threshold, `reason` says why, and there is no error.
        """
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

        Raises:
            ValueError: If it is another kind of file.
        """
        points, data = read_points(file)
        return cls.fit(points, data.get("unit", "shot"))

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
        head = (
            f"threshold p = {_short(self.p, self.error)}, nu = {self.nu:.2f}, chi^2 = "
            f"{self.chi2:.1f} for {self.freedom} degrees of freedom"
            if not self.reason
            else f"no threshold: {self.reason}"
        )
        if math.isfinite(self.without_smallest):
            head += f"\nwithout the smallest size: p = {self.without_smallest:.4g}"
        return "\n  warning: ".join([head, *self.findings[1:]])

    @property
    def findings(self) -> tuple[str, ...]:
        """What the points say, in sentences."""
        said = [
            f"There is no threshold here: {self.reason}."
            if self.reason
            else f"The threshold is p = {_short(self.p, self.error)}: below it, larger codes are better."
        ]
        if not self.reason and self.freedom > 0 and _strange(self.chi2, self.freedom):
            said.append(
                "The points scatter around the fitted curve more than their errors explain (chi^2 "
                f"= {self.chi2:.0f} for {self.freedom} degrees of freedom), so the error was "
                "enlarged. Larger codes, only odd or only even sizes, or points closer to the "
                "threshold would help."
            )
        if (
            math.isfinite(self.without_smallest)
            and abs(self.without_smallest - self.p) > 3 * self.error
        ):
            said.append(
                f"Without the smallest size, the threshold is {self.without_smallest:.4g}. This "
                "differs by more than the error, so the codes are too small for the last digits."
            )
        return (*said, *self.warnings)


def threshold(
    family: Callable[[Any, float], Any],
    sizes: Sequence[float],
    ps: Sequence[float],
    *,
    noise: Callable[[float], Any] | None = None,
    decoder: Any = None,
    postselect: Any = (),
    shots: int = 100_000,
    failures: int | None = None,
    rounds: Callable[[Any], float] | None = None,
    file: str | os.PathLike[str] | None = None,
    workers: int = 1,
    seed: int = 0,
    unproved: bool = False,
) -> Threshold:
    """Measure the logical error rates of a family of circuits around its threshold, and fit it.

    Args:
        family: A function of a size and of the noise strength p that returns a noisy circuit. With
            `noise`, it returns a circuit or a `Program` without noise. Called twice, it must return
            the same.
        sizes: Two or more sizes, usually the distances of the codes. They enter the fit as numbers.
        ps: The strengths of the noise. Only two of them are the limits of a search: the crossing
            between is found by bisection, and then the points of the fit are placed around it. If
            there is none, the result has the points of the search.
        noise: The noise model as a function of p, such as `SD6NoiseModel`. A `Program` needs it.
        decoder, postselect: As for `logical_error_rate`.
        shots: For every point.
        failures: Stop a point after so many failures.
        rounds: A function of the size, such as ``lambda d: d``: then the logical error rates, and
            so the threshold, are those per round, see `scalerqec.curves.per_round`. By default they
            are per shot.
        file: A JSON file that keeps all points. A run that was interrupted goes on where it ended,
            and a point that is already there is not measured again. The file must belong to the same
            family, noise and decoder, as for `sweep`, which says how this is checked.
        workers: Number of processes.
        seed: Starts the random numbers.
        unproved: Whether a program, a noise model or a decoder is also used if its specification is
            not proved.

    Raises:
        Unproved: If a specification is not proved, except with ``unproved=True``.
        ValueError: For sizes, strengths, rounds or numbers of shots that make no sense, for a file
            with points of something else, and for circuits that `logical_error_rate` refuses.
    """
    sizes, ps = checked(sizes, ps, least=2)
    for name, value in ("shots", shots), ("failures", failures):
        if value is not None and not (isinstance(value, Integral) and value >= 3):
            raise ValueError(f"{name} must be an integer, at least 3, not {value!r}")
    plan = Plan(family, sizes, noise, decoder, postselect, rounds, {"unproved": unproved})
    points, unit = plan.kept(file), plan.unit
    known = {(x.size, x.p) for x in points}
    searched: list[Point] = []

    def measure(size: Any, p: float, n: int) -> Point:
        case = plan(size, p)
        e = experiment(
            case.source,
            decoder=decoder,
            postselect=case.postselect,
            workers=workers,
            unproved=unproved,
        )
        try:
            found = monte_carlo(e, shots=n, failures=failures, seed=own_seed(seed, size, p, n))
            return plan.point(case, size, p, found, found.kept if e.postselect else None, e.event)
        finally:
            if e is not case.source:
                e.close()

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

    def quick(size: Any, p: float) -> Point:
        searched.append(measure(size, p, max(shots // QUICK, 1000)))
        return searched[-1]

    center = _crossing(quick, small, large, *ps)
    if isinstance(center, str):  # what was measured says why
        found = points or sorted(searched, key=lambda x: (x.size, x.p))
        return Threshold(tuple(found), reason=center, unit=unit)
    half = POINTS // 2
    first, last = -half, half
    for _ in range(1 + MOVES):  # until the threshold is well inside the points
        ps = [float(f"{center * (1 + SPREAD * i / half):.4g}") for i in range(first, last + 1)]
        result = fill(p for p in ps if 0 < p < 1)
        if result.reason and result.reason != APART:  # other points would not change this
            break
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


def _middle(points: Sequence[Point]) -> float:
    """The geometric mean of the sizes."""
    return math.exp(sum(math.log(x.size) for x in points) / len(points))


def _minimum(
    points: Sequence[Point],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    """The scaling law with the smallest chi^2: p_c, nu and the curve, their covariance matrix, this
    chi^2, and by how much it is smaller than that of one curve for all sizes.

    The sizes count in units of their geometric mean. So the second term of the curve is the slope
    at a typical size, and its error does not contain that of nu.
    """
    from scipy.optimize import OptimizeWarning, curve_fit

    size, p, ler, error = np.array([(x.size, x.p, x.ler, x.error) for x in points]).T
    error = np.maximum(error, 1e-6 * ler.max() or 1.0)  # a rate can be exact
    size = size / _middle(points)
    unit, y = float(p.mean()), ler / error
    q = p / unit

    def law(at: NDArray[np.float64], pc: Any, nu: Any) -> NDArray[np.float64]:
        """The columns 1, x and x^2 in units of the errors: for given p_c and nu the rest is a
        linear fit.
        """
        x = (at - pc) * size ** (1 / nu)
        return np.stack([np.ones_like(x), x, x * x], axis=-1) / error[:, None]

    # A grid of p_c and nu shows where the minimum lies.
    pc, nu = np.meshgrid(np.linspace(q.min(), q.max(), 21), np.geomspace(*NU, 16))
    designs = law(q, pc.reshape(-1, 1), nu.reshape(-1, 1))
    rest = np.linalg.pinv(designs) @ y
    k = int((((designs @ rest[:, :, None])[:, :, 0] - y) ** 2).sum(axis=1).argmin())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", (OptimizeWarning, RuntimeWarning))
        found, cov = curve_fit(
            lambda at, pc, nu, *curve: law(at, pc, nu) @ np.array(curve),
            q,
            y,
            (pc.flat[k], nu.flat[k], *rest[k]),
            bounds=([0, NU[0]] + [-np.inf] * 3, [np.inf, NU[1]] + [np.inf] * 3),
            x_scale="jac",
            sigma=np.ones(len(y)),
            absolute_sigma=True,
        )
    chi2 = float(((law(q, *found[:2]) @ found[2:] - y) ** 2).sum())
    alike = np.vander(q, 3) / error[:, None]
    gain = float(((alike @ (np.linalg.pinv(alike) @ y) - y) ** 2).sum()) - chi2
    units = np.array([unit, 1, 1, 1 / unit, 1 / unit**2])
    return found * units, cov * np.outer(units, units), chi2, gain


# why there is no threshold
APART = "the curves of the different sizes do not cross between the smallest and the largest p"
ALIKE = (
    "the curves of the different sizes do not differ by more than chance explains, so either the "
    "size makes no difference, or it takes more shots to see it"
)


def _strange(chi2: float, freedom: int) -> bool:
    """Whether chi^2 is larger than chance explains, by more than three standard deviations."""
    return chi2 > freedom + 3 * math.sqrt(2 * freedom)


def _scatter(chi2: float, freedom: int) -> float:
    """By which factor the variances are too small.

    This is chi^2 / freedom if the points scatter by chance. If they do not follow the law, they
    deviate together, and then all of the excess counts.
    """
    excess = chi2 - freedom - 3 * math.sqrt(2 * freedom)
    return max(1.0, chi2 / max(freedom, 1), excess)


def _fit(
    points: Sequence[Point],
) -> tuple[float, float, float, tuple[float, float, float], float]:
    """p_c, its standard error, nu, the curve and chi^2, or a ValueError that says why there is no
    threshold.
    """
    ps = sorted({x.p for x in points})
    if len({x.size for x in points}) < 2 or len(ps) < 3 or len(points) < 6:
        raise ValueError("a fit needs at least two sizes, three values of p and six points")
    try:
        found, cov, chi2, gain = _minimum(points)
    except RuntimeError:
        raise ValueError("the fit does not converge") from None
    freedom, (pc, nu, a, b, c) = len(points) - 5, map(float, found)
    steep = math.sqrt(max(cov[3, 3], 0))
    if gain < GAIN:
        raise ValueError(ALIKE)
    if not ps[0] <= pc <= ps[-1] or b <= 2 * steep:
        raise ValueError(APART)
    if nu > 0.99 * NU[1]:
        raise ValueError(ALIKE)
    wide = math.sqrt(max(cov[0, 0], 0) * _scatter(chi2, freedom))
    if not wide < ps[-1] - ps[0]:
        raise ValueError(
            f"the points do not follow the law of a threshold (chi^2 = {chi2:.0f} for {freedom} "
            "degrees of freedom): give strengths of the noise closer to the crossing, such as two "
            "limits for a search, larger codes, or only odd or only even sizes"
        )
    unit = _middle(points) ** (1 / nu)
    return pc, wide, nu, (a, b / unit, c / unit**2), chi2


def _short(value: float, error: float) -> str:
    """Such as 0.00734(5): the error of the last digit is in brackets."""
    if not (error > 0 and math.isfinite(error)):
        return f"{value:.4g}"
    digits = max(0, 1 - math.floor(math.log10(error)))
    last = round(error * 10**digits)
    if last >= 30:
        digits, last = max(0, digits - 1), round(error * 10 ** max(0, digits - 1))
    return f"{value:.{digits}f}({last})" if digits else f"{value:.4g} +- {error:.2g}"
