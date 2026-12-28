"""The same logical error rate by several methods, compared pair by pair."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy.special import ndtri

from .ansatz import ansatz
from .estimate import UNMEASURED, Z95, Estimate, Stratum, sensible
from .exact import Exact
from .experiment import Experiment
from .importance import importance
from .ladder import ladder
from .min_weight import min_weight
from .monte_carlo import monte_carlo
from .sectors import sectors, suits
from .splitting import splitting
from .strata import TooLittleTime
from .stratified import stratified

METHODS: dict[str, Callable[..., Estimate]] = {
    "ladder": ladder,
    "min_weight": min_weight,
    "splitting": splitting,
    "importance": importance,
    "stratified": stratified,
    "sectors": sectors,
    "ansatz": ansatz,
}
# these take the lowest strata from the same exact enumeration
SAME_STRATA = ("ladder", "min_weight", "stratified")
CHANCE = 0.01  # how often a report may find a disagreement although all methods are right
ENOUGH = 10  # failures that Monte Carlo must expect to see


@dataclass(frozen=True)
class Comparison:
    """How far two results are apart, in standard errors on the logarithmic scale; z > 0 if the
    first is larger.
    """

    first: str
    second: str
    z: float
    where: str  # "scale 0.1", or "f(5)" for the failure probability with 5 fault events


@dataclass
class Report:
    """The results of `cross_check`.

    `print(report)` shows them as a table, with the verdict in words.
    """

    estimates: dict[str, Estimate]
    scales: tuple[float, ...]
    comparisons: list[Comparison] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)  # method: why it gave no result

    @property
    def limit(self) -> float:
        """The size of z that is exceeded by chance in a fraction CHANCE of all reports with so many
        comparisons.
        """
        return float(ndtri(1 - CHANCE / 2 / max(1, len(self.comparisons))))

    @property
    def disagreements(self) -> list[Comparison]:
        """The comparisons in which ``|z|`` is above `limit`."""
        return [c for c in self.comparisons if abs(c.z) > self.limit]

    @property
    def consistent(self) -> bool:
        """True if at least two methods could be compared and none disagrees with another one."""
        return bool(self.comparisons) and not self.disagreements

    @property
    def verdict(self) -> str:
        """In words: do the methods agree, how sharp is this test, and what can all have missed?"""
        if not self.comparisons:
            return "nothing could be compared: fewer than two methods gave a result"
        if self.disagreements:
            lines = []
            for pair in dict.fromkeys((c.first, c.second) for c in self.disagreements):
                worst = max(
                    (c for c in self.disagreements if (c.first, c.second) == pair),
                    key=lambda c: abs(c.z),
                )
                lines.append(
                    f"{pair[0]} is {'above' if worst.z > 0 else 'below'} {pair[1]} at "
                    f"{worst.where} (z = {worst.z:+.1f})"
                )
            text = (
                "NOT consistent: "
                + "; ".join(lines)
                + f". By chance |z| exceeds {self.limit:.1f} in only {100 * CHANCE:g} % of such reports. Do not use these numbers before you know why"
            )
            blamed = {
                name
                for c in self.disagreements
                for name in (c.first, c.second)
                if all(name in (d.first, d.second) for d in self.disagreements)
            }
            return text + (
                f"; all others agree without {blamed.pop()}"
                if len(blamed) == 1 and len(self.estimates) > 2
                else ""
            )
        worst = max(self.comparisons, key=lambda c: abs(c.z))
        text = (
            f"consistent: the largest |z| of {len(self.comparisons)} is {abs(worst.z):.1f} "
            f"({worst.first} and {worst.second}, {worst.where}); {self.limit:.1f} would be too much"
            + self._missing()
        )
        # How sharp the test is: the most precise pair at each scale, if possible one that shares no
        # strata.
        shared = self._shared()
        pairs = [
            (a in shared and b in shared, _width(x, y), a, b, s)
            for s in self.scales
            for (a, x), (b, y) in combinations(self._evidence(s).items(), 2)
        ]
        _, width, a, b, s = max(
            (min(p for p in pairs if p[4] == s) for s in {p[4] for p in pairs}), key=lambda p: p[1]
        )
        if width > 1:
            return text + ". But the errors are so large that this means little"
        size = (
            f"{100 * (np.exp(width) - 1):.2g} %"
            if width < 0.4
            else f"a factor of {np.exp(width):.1f}"
        )
        return (
            text
            + f". At scale {s:g} the sharpest test, {a} against {b}, would not have shown a difference below {size}"
        )

    def _missing(self) -> str:
        """What no method excludes, if it is more than a small part of the logical error rate.

        Methods that start from the failures at stronger noise can all miss the same ones.
        """
        found: list[tuple[float, float, float]] = []
        for s in self.scales:
            results = list(self._evidence(s).values())
            if any(e.possible > UNMEASURED * e.ler for e in results):
                best = min(results, key=lambda e: e.rel_err)
                # a small `possible` is already in the interval
                most = min(
                    e.high + (e.possible if e.possible > UNMEASURED * e.ler else 0.0)
                    for e in results
                )
                if (more := most - best.ler) > UNMEASURED * best.ler:
                    found.append((more / best.ler if best.ler else np.inf, more, s))
        if not found:
            return ""
        _, more, s = max(found)
        return (
            ". But none of them excludes failures with fewer faults than those that were met: at "
            f"scale {s:g} they could add up to {min(more, 1.0):.1e}"
        )

    def _evidence(self, scale: float | None = None) -> dict[str, Estimate]:
        """The results that count, at one scale.

        An extrapolation does not; Monte Carlo has only one scale.
        """
        results = {name: e for name, e in self.estimates.items() if name != "ansatz"}
        return (
            results
            if scale is None
            else {name: at for name, e in results.items() if (at := _at(e, scale))}
        )

    def _shared(self) -> list[str]:
        """Methods that took a part of their result from the same exact strata."""
        return [
            name
            for name in SAME_STRATA
            if name in self.estimates
            and any(s.source == "enumerated" and s.f > 0 for s in self.estimates[name].strata)
        ]

    def __str__(self) -> str:
        lines = []
        for scale in self.scales:
            lines.append(f"noise scale {scale:g}")
            lines.append(
                f"  {'method':12s} {'LER':>10s}   {'95 % interval':24s} {'error':>7s} "
                f"{'decodes':>10s} {'seconds':>8s}"
            )
            for name, full in self.estimates.items():
                if e := _at(full, scale):
                    error = f"{100 * e.rel_err:5.1f} %" if e.rel_err < 9.99 else "> 999 %"
                    lines.append(
                        f"  {name:12s} {e.ler:10.3e}   [{e.low:.3e}, {e.high:.3e}]   {error} "
                        f"{e.decodes:10d} {full.seconds:8.1f}"
                    )
            pairs = {
                (c.first, c.second): c.z for c in self.comparisons if c.where == f"scale {scale:g}"
            }
            names = [name for name in self.estimates if any(name in pair for pair in pairs)]
            if pairs:
                lines.append("  z: row - column" + "".join(f"{name:>12s}" for name in names[:-1]))
                for i, name in enumerate(names[1:], 1):
                    lines.append(
                        f"  {name:15s}"
                        + "".join(f"{-pairs[other, name]:+12.1f}" for other in names[:i])
                    )
        inside = [c for c in self.comparisons if c.where.startswith("f(")]
        if inside:
            worst = max(inside, key=lambda c: abs(c.z))
            lines.append(
                f"{len(inside)} comparisons of f(n) = P(failure | n fault events): largest |z| "
                f"{abs(worst.z):.1f} ({worst.first} and {worst.second}, {worst.where})"
            )
        lines += [f"no result from {name}: {reason}" for name, reason in self.skipped.items()]
        lines += [
            f"{name}: {warning}"
            for name, e in self.estimates.items()
            for warning in dict.fromkeys(w for s in self.scales for w in (_at(e, s) or e).warnings)
        ]
        shared = self._shared()
        if len(shared) > 1:
            lines.append(
                f"{', '.join(shared)} take the lowest f(n) from the same enumeration, so these "
                "parts are one piece of evidence. All other samples are independent."
            )
        lines.append(
            "All methods use the same fault table and the same decoder: an error there would go "
            "unnoticed."
        )
        return "\n".join([*lines, "verdict: " + self.verdict])


def cross_check(
    experiment: Experiment,
    methods: Iterable[str] | None = None,
    seconds: float = 60,
    seed: int = 0,
    *,
    scales: Sequence[float] = (1.0,),
) -> Report:
    """Runs several methods for about `seconds` in total and compares their results at all noise
    `scales`.

    `methods` are names from "exact", "monte_carlo", "ladder", "min_weight", "splitting",
    "importance", "stratified", "sectors" and "ansatz". By default all are used that can say
    something about this circuit: exact if there are at most 22 detectors and observables, sectors
    if there are T gates and every detector discards the shot, Monte Carlo if it can expect ten
    failures. The ansatz is an extrapolation, so it must be asked for, and it does not count in the
    verdict.
    """
    scales = tuple(scales)
    sensible(scales, seconds=seconds, seed=seed)
    names = (
        list(methods)
        if methods is not None
        else [
            "exact",
            *["sectors"] * suits(experiment),
            "ladder",
            "min_weight",
            "splitting",
            "importance",
            "stratified",
            "monte_carlo",
        ]
    )
    unknown = set(names) - set(METHODS) - {"exact", "monte_carlo"}
    if unknown:
        raise ValueError(
            f"unknown method {min(unknown)!r}: choose from exact, monte_carlo, {', '.join(METHODS)}"
        )
    # or methods would share samples
    seeds = dict(
        zip(
            sorted(["exact", "monte_carlo", *METHODS]),
            np.random.SeedSequence(seed).generate_state(len(METHODS) + 2).tolist(),
        )
    )
    share = seconds / max(1, len([name for name in names if name != "exact"]))
    report = Report({}, scales)
    for name in names:
        try:
            if name == "exact":
                report.estimates[name] = _exact(experiment, scales, share)
            elif name == "monte_carlo":
                if methods is None:
                    _check_monte_carlo(
                        experiment,
                        [e.at(1.0).high for e in report.estimates.values() if _at(e, 1.0)],
                        share,
                    )
                if 1.0 not in scales:
                    raise ValueError("it samples only at noise scale 1")
                report.estimates[name] = monte_carlo(experiment, seconds=share, seed=seeds[name])
            else:
                report.estimates[name] = METHODS[name](
                    experiment, seconds=share, scales=scales, seed=seeds[name]
                )
        except (ValueError, MemoryError) as error:
            report.skipped[name] = (str(error) or "not enough memory") + (
                f" (its share was {share:.3g} s)" if isinstance(error, TooLittleTime) else ""
            )
    for (a, first), (b, second) in combinations(report._evidence().items(), 2):
        for scale in scales:
            x, y = _at(first, scale), _at(second, scale)
            if x and y:
                report.comparisons.append(Comparison(a, b, _distance(x, y), f"scale {scale:g}"))
        others = {two.n: two for two in second.strata}
        for one in first.strata:
            if (
                (two := others.get(one.n))
                and "enumerated" not in (one.source, two.source)
                and min(one.f, two.f) > 0
                and max(_side(one, 1), _side(two, 1)) < 0.5
            ):
                report.comparisons.append(Comparison(a, b, _distance(one, two), f"f({one.n})"))
    return report


def _exact(experiment: Experiment, scales: tuple[float, ...], seconds: float) -> Estimate:
    start, before = time.perf_counter(), experiment.decoder.decoded
    referee = Exact(experiment, seconds=seconds)
    curve = [
        Estimate(ler, ler, ler, "exact", 0.0, scale=s, warnings=referee.warnings())
        for s in scales
        for ler in [referee.ler(s)]
    ]
    curve[0].curve, curve[0].decodes, curve[0].seconds = (
        tuple(curve),
        experiment.decoder.decoded - before,
        time.perf_counter() - start,
    )
    return curve[0]


def _at(e: Estimate, scale: float) -> Estimate | None:
    try:
        return e.at(scale)
    except ValueError:  # not measured there
        return None


def _check_monte_carlo(experiment: Experiment, limits: list[float], seconds: float) -> None:
    """Raises a ValueError if Monte Carlo cannot expect to see enough failures in this time, given
    the largest LERs that the others have not excluded.
    """
    if not limits:
        return
    start, shots = time.perf_counter(), 256
    experiment.failures(shots, 0)
    speed = shots / (time.perf_counter() - start) * experiment.workers
    expected = min(limits) * speed * seconds
    if expected < ENOUGH:
        raise ValueError(f"at most {expected:.2g} failures expected in {seconds:.0f} s")


def _side(e: Estimate | Stratum, direction: int) -> float:
    """Standard error of log(LER) towards larger (1) or smaller (-1) values, read off the 95 %
    interval.
    """
    value = e.ler if isinstance(e, Estimate) else e.f
    end = e.high if direction > 0 else e.low
    return abs(np.log(end / value)) / Z95 if end > 0 and value > 0 else np.inf


def _distance(a: Estimate | Stratum, b: Estimate | Stratum) -> float:
    """(log a - log b) / standard error, with the errors on the sides that face each other."""
    x, y = (e.ler if isinstance(e, Estimate) else e.f for e in (a, b))
    if abs(x - y) <= 1e-9 * max(x, y):  # also two exact values that differ by rounding
        return 0.0
    if min(x, y) <= 0:
        return -_surprise(a, b) if x <= 0 else _surprise(b, a)
    sign = 1 if x > y else -1
    error = np.hypot(_side(a, -sign), _side(b, sign))
    return float(np.log(x / y) / error) if error > 0 else sign * np.inf


def _surprise(nothing: Estimate | Stratum, other: Estimate | Stratum) -> float:
    """How far `other` is from a result without a failure, whose interval begins at 0.

    The truth can be smaller than `other`, too: the value counts that fits best to both.
    """
    value = other.ler if isinstance(other, Estimate) else other.f
    if nothing.high <= 0:
        return np.inf
    if np.isinf(error := _side(other, -1)):
        return 0.0
    away = np.linspace(0, 10, 1001)  # standard errors
    # 3.69 expected failures are the 95 % limit
    unseen = np.exp(-3.69 * value * np.exp(-error * away) / nothing.high)
    return float(np.hypot(ndtri(np.maximum(unseen, 1e-300) / 2), away).min())


def _width(a: Estimate, b: Estimate) -> float:
    """Half the width of the 95 % interval of log(a / b)."""
    return Z95 * float(np.hypot(max(_side(a, 1), _side(a, -1)), max(_side(b, 1), _side(b, -1))))
