"""Logical error rates of a family of codes, for several sizes and strengths of the noise.

.. code-block:: python

    from scalerqec import SI1000NoiseModel, codes, sweep

    def memory(d, p):
        return SI1000NoiseModel(p).apply(codes.surface_code(d).memory(d, common_readout=True))

    result = sweep(memory, sizes=(3, 5, 7, 9), ps=(0.0005, 0.001, 0.002), rounds=lambda d: d, workers=8)
    print(result)                          # a table, and what it says
    result.save("surface.html")            # interactive curves. In a notebook, `result` alone shows them
    result.suppression(0.001)              # by which factor the logical error rate falls if the distance grows by 2
    result.needed(1e-12, 0.001)            # the size with this logical error rate

Every point is a call of `logical_error_rate`, which chooses the method: so the curves go on where
failures are too rare for ordinary shots. `threshold` looks at the strengths where the curves cross.
Its result has all that is here, too.

**Between the sizes.** At a fixed strength of the noise below the threshold, the logical error rate
of most families falls by the same factor with every step in size. A line through ln(LER) against
the size gives this factor and the size for any target. With `rounds`, the rates are per round. This
is closer to a line, because the number of rounds usually grows with the size. The line is a law of
experience and no theorem: a result for sizes that were not measured is marked as extrapolated.
Families with a more irregular growth, such as many LDPC codes, need a look at the curves first.
"""

from __future__ import annotations

import json
import math
import os
import zlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from numbers import Integral, Real
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from .auto import logical_error_rate
from .pages import Shown
from .rare.estimate import Z95

__all__ = ["Curves", "Needed", "Point", "Trend", "sweep"]


@dataclass(frozen=True)
class Point:
    """The logical error rate of one size at one strength of the noise."""

    size: float
    p: float
    shots: int
    failures: int | None  # None if the method does not count them
    ler: float  # per shot, or per round if there is a number of rounds
    low: float  # 95 % interval
    high: float
    method: str = "monte_carlo"
    kept: float | None = None  # with post-selection, the share of the shots that are kept

    @property
    def error(self) -> float:
        """The standard error of `ler`."""
        return (self.high - self.low) / (2 * Z95)


@dataclass(frozen=True)
class Trend:
    """How the logical error rate follows the size at one strength of the noise: ln(LER) = start +
    slope * size.

    Attributes:
        sizes: The measured sizes.
        spread: The covariance matrix of start and slope, as three numbers: of start, of both, of
            slope.
    """

    p: float
    start: float
    slope: float
    spread: tuple[float, float, float]
    sizes: tuple[float, ...]

    @property
    def factor(self) -> float:
        """By this factor the logical error rate falls if the size grows by 2.

        It is often called Lambda.
        """
        return math.exp(-2 * self.slope)

    @property
    def error(self) -> float:
        """The standard error of `factor`."""
        return 2 * self.factor * math.sqrt(self.spread[2])

    def at(self, size: float) -> float:
        """The logical error rate on the line."""
        return math.exp(self.start + self.slope * size)

    def needed(self, target: float) -> Needed:
        if not (isinstance(target, Real) and 0 < target < 1):
            raise ValueError(f"the target must be a probability, not {target!r}")
        if self.slope + 2 * math.sqrt(self.spread[2]) >= 0:
            raise ValueError(
                f"at p = {self.p:g} a larger size does not help clearly, so no size can be named "
                "for a target"
            )
        exact = (math.log(target) - self.start) / self.slope
        a, b, c = self.spread
        error = math.sqrt(max(0.0, a + 2 * exact * b + exact * exact * c)) / -self.slope
        step = 2 if all(x % 2 == 1 for x in self.sizes) else 1
        first = min(self.sizes)
        whole = first + step * max(0, math.ceil((exact - first) / step - 1e-9))
        return Needed(
            int(whole) if whole == int(whole) else whole,
            exact,
            error,
            max(self.sizes),
            self.at(whole),
        )


@dataclass(frozen=True)
class Needed:
    """The smallest size with a logical error rate below a target.

    Attributes:
        size: At least the smallest measured size, and odd if all measured sizes are.
        exact, error: Where the line through the logical error rates meets the target, and the
            standard error of this.
        measured: The largest measured size.
        ler: The logical error rate on the line at `size`.
    """

    size: float
    exact: float
    error: float
    measured: float
    ler: float

    @property
    def extrapolated(self) -> bool:
        return self.size > self.measured

    def __str__(self) -> str:
        return (
            f"size {self.size:g} ({self.exact:.1f} +- "
            f"{self.error:.1g}{f', extrapolated from sizes up to {self.measured:g}' if self.extrapolated else ''})"
        )


@dataclass(frozen=True)
class Curves(Shown):
    """Logical error rates for several sizes and strengths of the noise.

    Print it, `save` it as a page, or `plot` it.

    Attributes:
        points: All of them, by size and strength.
        unit: "shot" or "round": for how long the logical error rates count.
    """

    points: tuple[Point, ...]
    unit: str = field(default="shot", compare=False, kw_only=True)

    _view: ClassVar[str] = "curves"
    _title: ClassVar[str] = "How it scales: logical error rates by ScaLERQEC"

    @property
    def sizes(self) -> list[float]:
        return sorted({x.size for x in self.points})

    @property
    def ps(self) -> list[float]:
        return sorted({x.p for x in self.points})

    def trend(self, p: float) -> Trend:
        """The line through ln(LER) against the size, at a strength of the noise that was measured."""
        mine = [
            x for x in self.points if math.isclose(x.p, p, rel_tol=1e-9) and x.ler > 0 and x.low > 0
        ]
        if len(mine) < 2:
            known = ", ".join(f"{x:g}" for x in self.ps)
            raise ValueError(
                f"at p = {p:g} there are not two sizes with failures. The strengths of the noise "
                f"are {known}"
            )
        size, y = np.array([(x.size, math.log(x.ler)) for x in mine]).T
        # a rate can be exact
        error = np.maximum([math.log(x.high / x.low) / (2 * Z95) for x in mine], 1e-6)
        design = np.stack([np.ones(len(size)), size], axis=1) / error[:, None]
        cov = np.linalg.inv(design.T @ design)
        start, slope = cov @ design.T @ (y / error)
        # they scatter more than their errors explain
        more = max(
            1.0, float((((start + slope * size - y) / error) ** 2).sum()) / max(1, len(mine) - 2)
        )
        return Trend(
            float(p),
            float(start),
            float(slope),
            tuple(float(more * cov[i]) for i in ((0, 0), (0, 1), (1, 1))),
            tuple(x.size for x in mine),
        )

    @property
    def trends(self) -> list[Trend]:
        """`trend` for every strength of the noise where it is known."""
        found = []
        for p in self.ps:
            try:
                found.append(self.trend(p))
            except ValueError:
                pass
        return found

    def suppression(self, p: float) -> tuple[float, float]:
        """By which factor the logical error rate falls if the size grows by 2, and the standard
        error. Below 1, a larger code is worse.
        """
        trend = self.trend(p)
        return trend.factor, trend.error

    def needed(self, target: float, p: float) -> Needed:
        """The smallest size whose logical error rate is below the target, at a strength of the
        noise that was measured.
        """
        return self.trend(p).needed(target)

    @property
    def findings(self) -> tuple[str, ...]:
        """What the points say, in sentences."""
        said, trends = [], self.trends
        better = [t for t in trends if t.factor - 1 > 2 * t.error]
        worse = [t for t in trends if 1 - t.factor > 2 * t.error]
        if better:
            t = better[0]
            said.append(
                f"At p = {t.p:g}, the logical error rate falls by a factor of {t.factor:.3g} (+- "
                f"{t.error:.1g}) if the size grows by 2."
            )
        if better and worse and better[-1].p < worse[0].p:
            said.append(
                f"Larger codes are better up to p = {better[-1].p:g} and worse from p = "
                f"{worse[0].p:g} on: a threshold lies between them."
            )
        elif trends and len(better) == len(trends):
            said.append("Larger codes are better at all these strengths of the noise.")
        elif trends and len(worse) == len(trends):
            said.append("Larger codes are worse at all these strengths of the noise.")
        for target in (1e-12,) if better else ():
            said.append(
                f"For a logical error rate of {target:g} per {self.unit} at p = {better[0].p:g}: "
                f"{better[0].needed(target)}."
            )
        if none := [x for x in self.points if x.ler == 0]:
            said.append(
                f"{len(none)} of the {len(self.points)} points saw no failure: they are only upper "
                "limits."
            )
        return tuple(said)

    def to_dict(self) -> dict[str, Any]:
        """Everything as numbers and text. docs/diagnosis.md says what is where."""
        return {
            "format": "scalerqec curves 1",
            "unit": self.unit,
            "findings": [*self.findings],
            "points": [asdict(x) for x in self.points],
            "trends": [{**asdict(t), "factor": t.factor, "error": t.error} for t in self.trends],
            "threshold": self._threshold(),
        }

    def _threshold(self) -> dict[str, Any] | None:
        return None

    @classmethod
    def load(cls, file: str | os.PathLike[str]) -> Curves:
        """Reads what `save` wrote into a .json file, or the `file` of `sweep`."""
        points, unit = _read(file)
        return cls(tuple(sorted(points, key=lambda x: (x.size, x.p))), unit=unit)

    def plot(self, axes: Any = None) -> Any:
        """Draw the points with matplotlib. Returns the axes."""
        import matplotlib.pyplot as plt

        axes = plt.subplots()[1] if axes is None else axes
        for size in self.sizes:
            mine = [x for x in self.points if x.size == size and x.ler > 0]
            errors = [x.ler - x.low for x in mine], [x.high - x.ler for x in mine]
            axes.errorbar(
                [x.p for x in mine],
                [x.ler for x in mine],
                errors,
                fmt="o-",
                ms=4,
                lw=1,
                capsize=2,
                label=f"size {size:g}",
            )
        axes.set(
            xlabel="noise strength p",
            ylabel=f"logical error rate per {self.unit}",
            xscale="log",
            yscale="log",
        )
        axes.legend()
        return axes

    def _head(self) -> str:
        return "\n".join(self.findings)

    def __str__(self) -> str:
        rows = [f"{'size':>6} {'p':>10} {'LER':>10} {'95 % interval':>23} {'failures / shots':>21}"]
        for x in self.points:
            seen = f"{x.failures} / {x.shots}" if x.failures is not None else x.method
            rows.append(
                f"{x.size:>6g} {x.p:>10.4g} {x.ler:>10.3g} {f'{x.low:.3g} to {x.high:.3g}':>23} "
                f"{seen:>21}"
            )
        return "\n".join([self._head(), *rows] if self._head() else rows)


def sweep(
    family: Callable[[Any, float], Any],
    sizes: Sequence[float],
    ps: Sequence[float],
    *,
    decoder: Any = None,
    rel_err: float | None = 0.1,
    seconds: float | None = 60.0,
    rounds: Callable[[Any], float] | None = None,
    file: str | os.PathLike[str] | None = None,
    workers: int = 1,
    seed: int = 0,
    **options: Any,
) -> Curves:
    """Measure the logical error rates of a family of circuits for all sizes and strengths of the
    noise.

    Args:
        family: A function of a size and of the noise strength p that returns a noisy circuit, or
            anything else that `logical_error_rate` accepts.
        sizes: Usually the distances of the codes.
        ps: The strengths of the noise.
        decoder, rel_err, seconds, workers, options: As for `logical_error_rate`, for every single
            point.
        rounds: A function of the size, such as ``lambda d: d``: then the logical error rates are
            those per round, (1 - (1 - 2 P)^(1 / rounds)) / 2 for P per shot. By default they are
            per shot.
        file: A JSON file that keeps all points. A run that was interrupted goes on where it ended,
            and a point that is already there is not measured again. Use one file for one family,
            one decoder and one unit.
        seed: Starts the random numbers. They differ between the points.
    """
    sizes, ps = checked(sizes, ps, least=1)
    unit = "shot" if rounds is None else "round"
    points = kept_points(file, unit)
    known = {(x.size, x.p) for x in points}
    for p in ps[::-1]:  # the strong noise first, because its points are ready soon
        for size in sizes:
            if (float(size), p) in known:
                continue
            a = logical_error_rate(
                family(size, p),
                decoder=decoder,
                rel_err=rel_err,
                seconds=seconds,
                workers=workers,
                seed=own_seed(seed, size, p),
                **options,
            )
            values = (
                x if rounds is None else per_round(x, rounds(size)) for x in (a.ler, a.low, a.high)
            )
            failures = a.details.get("failures") if a.method == "monte_carlo" else None
            points.append(
                Point(
                    float(size),
                    p,
                    int(a.shots),
                    None if failures is None else int(failures),
                    *map(float, values),
                    a.method,
                    a.kept if a.postselect else None,
                )
            )
            if file is not None:
                write_points(file, points, unit)
    return Curves(tuple(sorted(points, key=lambda x: (x.size, x.p))), unit=unit)


def checked(
    sizes: Sequence[float], ps: Sequence[float], least: int
) -> tuple[list[float], list[float]]:
    sizes, ps = list(sizes), sorted(float(p) for p in ps)
    many = {1: "one or more", 2: "two or more"}[least]
    if len(set(sizes)) < least or not all(isinstance(d, Real) and d > 0 for d in sizes):
        raise ValueError(f"sizes must be {many} different positive numbers, not {sizes!r}")
    if len(set(ps)) < least or not all(0 < p < 1 for p in ps):
        raise ValueError(
            "ps must be "
            f"{'probabilities' if least == 1 else 'two limits or a list of probabilities'}, not "
            f"{ps!r}"
        )
    return sizes, ps


def own_seed(seed: int, size: float, p: float, *more: Integral) -> int:
    """The random numbers depend on the point only: a run that was interrupted ends with the same
    result as one that was not.
    """
    return zlib.crc32(" ".join(map(str, (seed, repr(float(size)), repr(p), *more))).encode())


def per_round(ler: float, rounds: float) -> float:
    flip = 1 - 2 * ler
    return (1 - math.copysign(abs(flip) ** (1 / rounds), flip)) / 2


def write_points(file: str | os.PathLike[str], points: Iterable[Point], unit: str) -> None:
    text = json.dumps({"unit": unit, "points": [asdict(x) for x in points]}, indent=1)
    new = Path(f"{os.fspath(file)}.new")  # so that an interruption leaves the old file
    new.write_text(text, encoding="utf-8")
    new.replace(file)


def kept_points(file: str | os.PathLike[str] | None, unit: str) -> list[Point]:
    """The points of an earlier run."""
    if file is None or not Path(file).exists():
        return []
    points, was = _read(file)
    if was != unit:
        raise ValueError(
            f"the logical error rates in {os.fspath(file)} are per {was}, not per {unit}"
        )
    return points


def _read(file: str | os.PathLike[str]) -> tuple[list[Point], str]:
    try:
        data = json.loads(Path(file).read_text(encoding="utf-8"))
        return [Point(**x) for x in data["points"]], data.get("unit", "shot")
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(
            f"{os.fspath(file)} is no file with the points of a threshold or a sweep"
        ) from error
