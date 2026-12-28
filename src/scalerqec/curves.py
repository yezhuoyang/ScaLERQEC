"""Logical error rates of a family of codes, for several sizes and strengths of the noise.

.. code-block:: python

    from scalerqec import SI1000NoiseModel, codes, sweep

    def memory(d, p):
        return SI1000NoiseModel(p).apply(codes.surface_code(d).memory(d, common_readout=True))

    result = sweep(memory, sizes=(3, 5, 7, 9), ps=(0.0005, 0.001, 0.002), rounds=lambda d: d, workers=8, target=1e-12)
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
experience and no theorem: a result for sizes that were not measured is marked as extrapolated. The
factor of most codes still changes a little with the size. So the line is also drawn without the
smallest size, and the error of a size for a target contains the difference. If the line goes on
bending, this is too little: for smooth laws, such as a factor ln(size) in the exponent, the true
size lies two to five times this difference away, on the side of the result without the smallest
size. Families with a more irregular growth, such as many LDPC codes, need a look at the curves
first.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import warnings
import zlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from functools import partial
from numbers import Integral, Real
from pathlib import Path
from types import CodeType, FunctionType
from typing import Any, ClassVar, NamedTuple

import numpy as np
import stim

from . import _engine
from .auto import logical_error_rate
from .decoding import Decoder
from .event import together
from .inputs import _anyway, _doubtful, _read, _specified, _trial, _with_noise
from .logical import Program
from .pages import Shown, opened, version
from .postselection import OBSERVABLE, Discard, listed
from .rare.estimate import Z95, Estimate, about_shots, in_short, not_proved, worst
from .rare.experiment import Experiment
from .specified import Specified

__all__ = ["Curves", "Needed", "Point", "Trend", "sweep"]


@dataclass(frozen=True)
class Point:
    """The logical error rate of one size at one strength of the noise."""

    size: float
    p: float
    # With post-selection, those that are kept. If the run ended with a certain failure: those up to
    # this one, so that shots and failures belong to `ler`.
    shots: int
    failures: int | None  # None if the method does not count them
    ler: float  # per shot, or per round if there is a number of rounds
    low: float  # 95 % interval
    high: float
    method: str = "monte_carlo"
    kept: float | None = None  # with post-selection, the share of the shots that are kept
    # What was simulated, in short texts: a checksum of the noisy circuit, the decoder, and what else
    # makes a difference. None if nobody noted it, as in the files of older versions. If the decoder
    # was not proved then, "unproved" says so.
    origin: dict[str, str] | None = field(default=None, compare=False, repr=False)
    # For how many shots the decoder had no answer or broke a promise, such as "no answer for 632 of
    # the 1,744 shots". Empty if there are none.
    doubts: list[str] = field(default_factory=list, compare=False, repr=False)
    # What `ler` is the probability of. Empty if nobody noted it, as in the files of older versions.
    event: str = field(default="", compare=False, repr=False)

    @property
    def error(self) -> float:
        """The standard error of `ler`."""
        return (self.high - self.low) / (2 * Z95)


@dataclass(frozen=True)
class Trend:
    """How the logical error rate follows the size at one strength of the noise: ln(LER) = start +
    slope * size.

    Attributes:
        p: The strength of the noise.
        start, slope: The line.
        spread: The covariance matrix of start and slope, as three numbers: of start, of both, of
            slope.
        sizes: The measured sizes.
        scatter: The factor in `spread` that allows for points that scatter around the line more
            than their errors explain. 1 if they do not.
        without_smallest: The same line without the smallest size. None with only two sizes.
    """

    p: float
    start: float
    slope: float
    spread: tuple[float, float, float]
    sizes: tuple[float, ...]
    scatter: float = 1.0
    without_smallest: Trend | None = None

    @classmethod
    def of(cls, points: Sequence[Point]) -> Trend:
        """The line through two or more points with failures, at one strength of the noise."""
        points = sorted(points, key=lambda x: x.size)
        size, y = np.array([(x.size, math.log(x.ler)) for x in points]).T
        # a rate can be exact
        error = np.maximum([math.log(x.high / x.low) / (2 * Z95) for x in points], 1e-6)
        # Not with the matrix of the normal equations: if one point is exact and another one is not,
        # their weights differ by a factor of 1e10, and all digits would be lost.
        q, r = np.linalg.qr(np.stack([np.ones(len(size)), size], axis=1) / error[:, None])
        back = np.linalg.inv(r)
        start, slope = map(float, back @ (q.T @ (y / error)))
        chi2 = float((((start + slope * size - y) / error) ** 2).sum())
        more, cov = max(1.0, chi2 / max(1, len(points) - 2)), back @ back.T
        return cls(
            points[0].p,
            start,
            slope,
            (float(more * cov[0, 0]), float(more * cov[0, 1]), float(more * cov[1, 1])),
            tuple(x.size for x in points),
            more,
            cls.of(points[1:]) if len(points) > 2 else None,
        )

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

    @property
    def falls(self) -> bool:
        """Whether a larger size clearly helps."""
        return self.slope + 2 * math.sqrt(self.spread[2]) < 0

    def at(self, size: float) -> float:
        """The logical error rate on the line."""
        return math.exp(self.start + self.slope * size)

    def needed(self, target: float) -> Needed:
        """The smallest size with a logical error rate below the target.

        Its error contains the errors of the points, and how much the result changes without the
        smallest size, as far as chance does not explain this.

        Raises:
            ValueError: If the target is no probability, or if a larger size does not clearly help.
        """
        if not (isinstance(target, Real) and 0 < target < 1):
            raise ValueError(f"the target must be a probability, not {target!r}")
        if not self.falls:
            raise ValueError(
                f"at p = {self.p:g} a larger size does not help clearly, so no size can be named "
                "for a target"
            )
        (exact, variance), other = self._meets(target), None
        if (rest := self.without_smallest) is not None and rest.falls:
            other, wide = rest._meets(target)
            # By chance, the results with and without a point differ as much as their variances do.
            chance = max(0.0, wide / rest.scatter - variance / self.scatter)
            variance += max(0.0, (other - exact) ** 2 - chance)
        step = 2 if all(x % 2 == 1 for x in self.sizes) else 1
        first = min(self.sizes)
        whole = first + step * max(0, math.ceil((exact - first) / step - 1e-9))
        return Needed(
            int(whole) if whole == int(whole) else whole,
            exact,
            math.sqrt(variance),
            max(self.sizes),
            self.at(whole),
            other,
        )

    def _meets(self, target: float) -> tuple[float, float]:
        """Where the line meets the target, and the variance of this size."""
        exact, (a, b, c) = (math.log(target) - self.start) / self.slope, self.spread
        return exact, max(0.0, a + 2 * exact * b + exact * exact * c) / self.slope**2


@dataclass(frozen=True)
class Needed:
    """The smallest size with a logical error rate below a target.

    Attributes:
        size: At least the smallest measured size, and odd if all measured sizes are.
        exact, error: Where the line through the logical error rates meets the target, and the
            standard error of this. The error contains the difference from `without_smallest`, as
            far as chance does not explain it.
        measured: The largest measured size.
        ler: The logical error rate on the line at `size`.
        without_smallest: Where the line without the smallest size meets the target. None if there
            are only two sizes, or if the others are not precise enough: then nothing tests whether
            the logical error rates follow a line, and `error` contains only the errors of the
            points. A clear difference from `exact` says that the line is bent. Then the true size
            is further away than `error` says, on this side: measure larger codes.
    """

    size: float
    exact: float
    error: float
    measured: float
    ler: float
    without_smallest: float | None = None

    @property
    def extrapolated(self) -> bool:
        """Whether the size is larger than all that were measured."""
        return self.size > self.measured

    def __str__(self) -> str:
        said = [
            plus_minus(self.exact, self.error)
            + " if the line is straight, which these sizes cannot test"
            * (self.without_smallest is None)
        ]
        if self.without_smallest is not None:
            said.append(f"{self.without_smallest:.1f} without the smallest size")
        if self.extrapolated:
            said.append(f"extrapolated from sizes up to {self.measured:g}")
        return f"size {self.size:g} ({', '.join(said)})"


@dataclass(frozen=True, repr=False)
class Curves(Shown):
    """Logical error rates for several sizes and strengths of the noise.

    Print it, `save` it as a page, or `plot` it.

    Attributes:
        points: All of them, by size and strength.
        unit: "shot" or "round": for how long the logical error rates count.
        target: The logical error rate for which `findings` name the size, if somebody asked for it.
    """

    points: tuple[Point, ...]
    unit: str = field(default="shot", compare=False, kw_only=True)
    target: float | None = field(default=None, compare=False, kw_only=True)

    _view: ClassVar[str] = "curves"
    _title: ClassVar[str] = "How it scales: logical error rates by ScaLERQEC"

    @property
    def sizes(self) -> list[float]:
        """The measured sizes."""
        return sorted({x.size for x in self.points})

    @property
    def event(self) -> str:
        """What the logical error rates are the probabilities of."""
        return together([x.event for x in self.points])

    @property
    def ps(self) -> list[float]:
        """The measured strengths of the noise."""
        return sorted({x.p for x in self.points})

    @property
    def warnings(self) -> tuple[str, ...]:
        """What is the matter with the decoder, in short: it had no answer for some shots, or it is not
        proved. They are the last of the `findings`.
        """
        said = worst((w, f"at size {x.size:g}, p = {x.p:g}") for x in self.points for w in x.doubts)
        said += [
            origin["unproved"] for x in self.points if (origin := x.origin or {}).get("unproved")
        ]
        return tuple(dict.fromkeys(said))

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
        return Trend.of(mine)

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
                f"At p = {t.p:g}, the logical error rate falls by a factor of "
                f"{plus_minus(t.factor, t.error)} if the size grows by 2."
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
        if better and self.target is not None:
            said.append(
                f"For a logical error rate of {self.target:g} per {self.unit} at p = "
                f"{better[0].p:g}: {better[0].needed(self.target)}."
            )
        if none := [x for x in self.points if x.ler == 0]:
            said.append(
                f"{len(none)} of the {len(self.points)} points saw no failure: there, the rate is "
                "only known to be probably below `high`."
            )
        return (*said, *self.warnings)

    def to_dict(self) -> dict[str, Any]:
        """Everything as numbers and text. docs/diagnosis_reference.md says what is where."""
        return {
            "format": FORMATS[0],
            "version": version(),
            "unit": self.unit,
            "target": self.target,
            "event": self.event,
            "findings": [*self.findings],
            "warnings": [*self.warnings],
            "points": [asdict(x) for x in self.points],
            "trends": [{**asdict(t), "factor": t.factor, "error": t.error} for t in self.trends],
            "threshold": self._threshold(),
        }

    def _threshold(self) -> dict[str, Any] | None:
        return None

    @classmethod
    def load(cls, file: str | os.PathLike[str]) -> Curves:
        """Reads what `save` wrote into a .json file, or the `file` of `sweep` or `threshold`.

        Raises:
            ValueError: If it is another kind of file.
        """
        points, data = read_points(file)
        return cls(
            tuple(sorted(points, key=lambda x: (x.size, x.p))),
            unit=data.get("unit", "shot"),
            target=data.get("target"),
        )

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
                f"{seen:>21}{''.join(f'  {w}' for w in x.doubts)}"
            )
        event = f"event: {self.event}" if self.event else ""
        return "\n".join([*filter(None, [self._head(), event]), *rows])

    def __repr__(self) -> str:
        return str(self)


def sweep(
    family: Callable[[Any, float], Any],
    sizes: Sequence[float],
    ps: Sequence[float],
    *,
    noise: Callable[[float], Any] | None = None,
    decoder: Any = None,
    postselect: Any = (),
    rel_err: float | None = 0.1,
    seconds: float | None = 60.0,
    rounds: Callable[[Any], float] | None = None,
    target: float | None = None,
    file: str | os.PathLike[str] | None = None,
    workers: int = 1,
    seed: int = 0,
    **options: Any,
) -> Curves:
    """Measure the logical error rates of a family of circuits for all sizes and strengths of the
    noise.

    Args:
        family: A function of a size and of the noise strength p that returns a noisy circuit, or
            anything else that `logical_error_rate` accepts. With `noise`, it returns a circuit or a
            `Program` without noise. Called twice, it must return the same.
        sizes: Usually the distances of the codes.
        ps: The strengths of the noise.
        noise: The noise model as a function of p, such as `SD6NoiseModel` or
            ``lambda p: CustomNoiseModel(...)``. A `Program` needs it: what discards a shot belongs
            to the program and not to its circuit.
        decoder, postselect, rel_err, seconds, workers, options: As for `logical_error_rate`, for
            every single point, also with ``unproved=True``.
        rounds: A function of the size, such as ``lambda d: d``: then the logical error rates are
            those per round, see `per_round`. By default they are per shot.
        target: A logical error rate, per round with `rounds`: the summary then names the size that
            reaches it.
        file: A JSON file that keeps all points. A run that was interrupted goes on where it ended.
            A point that is already there is not measured again, also if the precision, the time or
            the seed was another one. The circuits of all points in the file are made again and
            compared, and so are the decoder, the post-selection and the rounds: use one file for
            one family, noise and decoder. A decoder of your own is known by its name, its code
            and its arguments, not by the functions that it calls.
        seed: Starts the random numbers. They differ between the points.

    Raises:
        ValueError: For sizes, strengths or rounds that make no sense, for a file with points of
            something else, and for circuits that `logical_error_rate` refuses.
    """
    sizes, ps = checked(sizes, ps, least=1)
    if target is not None and not (isinstance(target, Real) and 0 < target < 1):
        raise ValueError(f"the target must be a logical error rate, not {target!r}")
    plan = Plan(family, sizes, noise, decoder, postselect, rounds, options)
    points = plan.kept(file)
    known = {(x.size, x.p) for x in points}
    for p in ps[::-1]:  # the strong noise first, because its points are ready soon
        for size in sizes:
            if (float(size), p) in known:
                continue
            case = plan(size, p)
            a = logical_error_rate(
                case.source,
                decoder=decoder,
                postselect=case.postselect,
                rel_err=rel_err,
                seconds=seconds,
                workers=workers,
                seed=own_seed(seed, size, p),
                **options,
            )
            points.append(plan.point(case, size, p, a, a.kept if a.postselect else None, a.event))
            if file is not None:
                write_points(file, points, plan.unit)
    points.sort(key=lambda x: (x.size, x.p))
    return Curves(tuple(points), unit=plan.unit, target=target)


def checked(
    sizes: Sequence[float], ps: Sequence[float], least: int
) -> tuple[list[float], list[float]]:
    """The sizes, and the strengths of the noise in their order, if both make sense."""
    try:
        sizes, ps = list(sizes), sorted(float(p) for p in ps)
    except TypeError:
        raise TypeError(
            f"sizes and ps must be lists of numbers, not {sizes!r} and {ps!r}"
        ) from None
    many = {1: "one or more", 2: "two or more"}[least]
    if not all(isinstance(d, Real) and 0 < d < math.inf for d in sizes) or not least <= len(
        set(sizes)
    ) == len(sizes):
        raise ValueError(f"sizes must be {many} different positive numbers, not {sizes!r}")
    if not all(0 < p < 1 for p in ps) or not least <= len(set(ps)) == len(ps):
        raise ValueError(
            f"ps must be {'' if least == 1 else 'two limits or a list of '}different probabilities, "
            f"not {ps!r}"
        )
    return sizes, ps


def own_seed(seed: int, size: float, p: float, *more: Integral) -> int:
    """The random numbers depend on the point only: a run that was interrupted ends with the same
    result as one that was not.
    """
    return zlib.crc32(" ".join(map(str, (seed, repr(float(size)), repr(p), *more))).encode())


def per_round(ler: float, rounds: float, observables: int = 1) -> float:
    """The logical error rate per round, from the one per shot.

    An observable that flips with probability e in each of r rounds is wrong at the end with
    probability q = (1 - (1 - 2 e)^r) / 2. A shot fails if any of the K observables is wrong, and
    they are treated as equal and independent: P = 1 - (1 - q)^K per shot becomes 1 - (1 - e)^K per
    round. At low rates this is P / r.

    Args:
        ler: P, the probability that a shot fails.
        rounds: r, or any other number of equal parts of a shot.
        observables: K, how many observables can fail.
    """
    if rounds == 1 or ler >= 1:
        return ler
    wrong = -math.expm1(math.log1p(-ler) / observables)
    less = min(wrong, 1 - wrong)  # the rule is symmetric about 1/2
    flips = 0.5 if less == 0.5 else -math.expm1(math.log1p(-2 * less) / rounds) / 2
    if wrong > 0.5:
        flips = 1 - flips
    return -math.expm1(observables * math.log1p(-flips)) if flips < 1 else 1.0


def plus_minus(value: float, error: float) -> str:
    """Such as 21.8 +- 0.2: a value with as many decimals as its standard error tells, or alone if
    it is known to four digits.
    """
    if error <= 1e-4 * abs(value):
        return f"{value:.4g}"
    if not error < math.inf:
        return f"{value:.4g} +- {error}"
    digits = max(0, -math.floor(math.log10(error)))
    return f"{value:.{digits}f} +- {error:.{digits}f}"


# What the points of `sweep` and `threshold` are made of


class Case(NamedTuple):
    """What is simulated for one point."""

    source: Any  # the noisy circuit, or an Experiment
    postselect: tuple[int | str | Discard, ...]
    observables: int  # so many can fail
    origin: dict[str, str]  # see `Point`


class Plan:
    """The circuits of a family with everything that decides about a logical error rate."""

    def __init__(
        self,
        family: Callable[[Any, float], Any],
        sizes: Sequence[float],
        noise: Callable[[float], Any] | None,
        decoder: Any,
        postselect: Any,
        rounds: Callable[[Any], float] | None,
        options: dict[str, Any],
    ):
        if not callable(family):
            raise TypeError(
                "the family must be a function of a size and of the noise strength p that returns "
                f"a circuit, not {type(family).__name__}"
            )
        if noise is not None and (
            not callable(noise)
            or hasattr(noise, "apply")
            and not (isinstance(noise, type) or getattr(noise, "missing", None))
        ):
            raise TypeError(
                "noise must be a function of p that returns a noise model, such as SD6NoiseModel, "
                f"and not one of a fixed strength: {type(noise).__name__}"
            )
        if rounds is not None and not callable(rounds):
            raise TypeError(
                f"rounds must be a function of the size, such as lambda d: d, not {rounds!r}"
            )
        self.family, self.noise, self.postselect = family, noise, listed(postselect)
        self.rounds, self.unit = rounds, "shot" if rounds is None else "round"
        self.sizes = {float(d): d for d in sizes}  # as they were given
        self.decoder = decoder
        # these change how long it takes, and not what comes out
        self.options = {
            k: x for k, x in options.items() if k not in ("method", "check", "unproved")
        }
        self.unproved = bool(options.get("unproved"))
        for size in sizes:  # all of them, before the long part begins
            self._length(size)

    def _length(self, size: float) -> float:
        """The number of rounds, 1 if nobody asks for it."""
        n = 1 if self.rounds is None else self.rounds(size)
        if not (isinstance(n, Real) and 0 < n < math.inf):
            raise ValueError(
                f"rounds must give a positive number for every size, not {n!r} for the size "
                f"{size:g}"
            )
        return float(n)

    def __call__(self, size: float, p: float) -> Case:
        """What to simulate for this size and strength of the noise."""
        source, chosen, decoder = self.family(size, p), self.postselect, self.decoder
        program = source if isinstance(source, Program) else None
        if isinstance(source, Experiment):
            if self.noise is not None:
                raise ValueError("an Experiment brings its noise with it: leave out noise")
            text, count = source.text, source.decoder.num_observables
            what, decoder = source.postselect, source.decoder
        else:
            trial = _trial(source, {}, self.unproved)
            circuit = (
                _read(source if program is None else program.circuit())
                if trial is None
                else stim.Circuit()
            )
            if self.noise is not None:
                noise = _anyway(self.noise(p)) if self.unproved else self.noise(p)
                if not isinstance(circuit, stim.Circuit):
                    raise ValueError(
                        "noise needs a family of circuits that Stim can read, with S[T] for T: an "
                        "error model, or a circuit with leakage, must bring its noise"
                    )
                circuit, said = (
                    _with_noise(circuit, None, noise)
                    if trial is None
                    else _specified(trial, None, noise)
                )
                _doubtful(said)
            elif isinstance(circuit, stim.Circuit) and circuit == circuit.without_noise():
                raise ValueError(
                    "the family returns a circuit without noise: say which noise model it gets, "
                    "such as noise=SD6NoiseModel, or write the noise into the circuit"
                )
            what = chosen = chosen if program is None else program.selected(circuit, chosen)
            source, text = circuit, str(circuit)
            count = (
                _engine.circuit_info(circuit)["observables"]
                if isinstance(circuit, str)
                else circuit.num_observables
            )
        given = {
            "circuit": hashlib.sha256(text.encode()).hexdigest()[:16],
            "decoder": told(decoder),
            "postselect": ", ".join(map(told, what)),
            "rounds": "" if self.rounds is None else f"{self._length(size):g}",
            "options": ", ".join(f"{k}={told(x)}" for k, x in sorted(self.options.items())),
        }
        for name, said in given.items():
            if len(said) > 80:
                given[name] = hashlib.sha256(said.encode()).hexdigest()[:16]
        fixed = sum(isinstance(x, str) and bool(OBSERVABLE.fullmatch(x)) for x in what)
        return Case(source, chosen, max(1, count - fixed), {k: x for k, x in given.items() if x})

    def point(
        self, case: Case, size: float, p: float, a: Estimate, kept: float | None, event: str
    ) -> Point:
        """A result as a point of the curves."""
        shots, failures = counted(a)
        n = self._length(size)
        ler, low, high = (per_round(x, n, case.observables) for x in (a.ler, a.low, a.high))
        kept = None if kept is None else float(kept)
        origin = {**case.origin, "unproved": " ".join(not_proved([a]))}
        origin = {k: x for k, x in origin.items() if x}
        said = [in_short(w) for w in about_shots(a)]
        return Point(
            float(size), p, shots, failures, ler, low, high, a.method, kept, origin, said, event
        )

    def kept(self, file: str | os.PathLike[str] | None) -> list[Point]:
        """The points of an earlier run, if they belong to this family."""
        if file is None or not Path(file).exists():
            return []
        points, data = read_points(file)
        name, unit = os.fspath(file), data.get("unit", "shot")
        if unit != self.unit:
            raise ValueError(
                f"the logical error rates in {name} are per {unit}, not per {self.unit}"
            )
        for x in points:
            if x.origin is None:
                continue
            size = self.sizes.get(x.size, int(x.size) if x.size.is_integer() else x.size)
            now = self(size, x.p).origin
            if other := [
                WHAT.get(k, k)
                for k in {**now, **x.origin}
                if k != "unproved" and now.get(k) != x.origin.get(k)
            ]:
                raise ValueError(
                    f"{name} holds the point size {x.size:g}, p = {x.p:g} of another "
                    f"{' and another '.join(other)}: use one file for one family, noise and "
                    "decoder"
                )
        if any(x.origin is None for x in points):
            warnings.warn(
                f"{name} has points of an older version, which did not note what was simulated. "
                "They are used without a check that they belong to this family, noise and "
                "decoder: use a new file if you are not sure",
                stacklevel=3,
            )
        return points


WHAT = {"postselect": "post-selection", "rounds": "number of rounds", "options": "set of options"}


def told(x: Any) -> str:
    """A text for a decoder, a condition or an option: the same in every run, and another one after
    a change of its arguments or its code.
    """
    if isinstance(x, Decoder):
        return told(x._arguments[1])
    if isinstance(x, Specified):  # its text, and what builds it. Its status can change
        return f"{x.program} {told(x.given)}"
    if isinstance(x, partial):
        named = (f"{k}={told(v)}" for k, v in sorted(x.keywords.items()))
        return f"{told(x.func)}({', '.join([*map(told, x.args), *named])})"
    if isinstance(x, Discard):
        rule = getattr(x, "function", None)
        return f"{x} of {x.detectors} by {told(rule)}" if rule else str(x)
    if isinstance(x, FunctionType):
        around = [cell.cell_contents for cell in x.__closure__ or ()]
        # by its name, if it is a function: it can be this one
        near = (y.__qualname__ if isinstance(y, FunctionType) else told(y) for y in around)
        said = " ".join([_code(x.__code__), told(x.__defaults__), told(x.__kwdefaults__), *near])
        return f"{x.__module__}.{x.__qualname__} {zlib.crc32(said.encode()):08x}"
    if isinstance(x, type):
        return f"{x.__module__}.{x.__qualname__}"
    if hasattr(x, "compile_decoder_for_dem") or hasattr(x, "decode_via_files"):
        # a decoder of sinter: its attributes are what it was made with
        return f"{told(type(x))}({told(getattr(x, '__dict__', {}))})"
    if hasattr(x, "decode_batch"):  # its attributes can change while it works
        return told(type(x))
    return "automatic" if x is None else re.sub(r" at 0x[0-9a-fA-F]+", "", str(x))


def _code(code: CodeType) -> str:
    """What a function does, without the file and the line where it is written."""
    constants = (
        _code(x)
        if isinstance(x, CodeType)
        else repr(sorted(x, key=repr) if isinstance(x, frozenset) else x)
        for x in code.co_consts
    )
    return " ".join([code.co_code.hex(), *code.co_names, *constants])


def counted(a: Estimate) -> tuple[int, int | None]:
    """The shots and the failures that belong to a logical error rate, see `Point`."""
    if a.method != "monte_carlo":
        return int(a.shots), None
    if shots := a.details.get("stopped_at"):
        # The estimate is (K - 1) / (N - 1) if the K-th failure in the shot N ended the run.
        return int(shots), int(a.details.get("stopped_after", round(a.ler * (shots - 1)) + 1))
    return int(a.details["kept"]), int(a.details["failures"])


# The first one is written by `save`, the second one by `sweep` and `threshold`. Older versions
# wrote no format into the latter.
FORMATS = "scalerqec curves 1", "scalerqec points 1"


def write_points(file: str | os.PathLike[str], points: Iterable[Point], unit: str) -> None:
    """Keeps the points in a JSON file."""
    data = {"format": FORMATS[1], "version": version(), "unit": unit}
    text = json.dumps({**data, "points": [asdict(x) for x in points]}, indent=1)
    new = Path(f"{os.fspath(file)}.new")  # so that an interruption leaves the old file
    new.write_text(text, encoding="utf-8")
    new.replace(file)


def read_points(file: str | os.PathLike[str]) -> tuple[list[Point], dict[str, Any]]:
    """The points in a file, and all that is there."""
    what = "file with the points of a threshold or a sweep"
    data = opened(file, what, *FORMATS, None)
    try:
        return [Point(**x) for x in data["points"]], data
    except (KeyError, TypeError) as error:
        raise ValueError(f"{os.fspath(file)} is no {what}, or it is damaged") from error
