"""Does ScaLERQEC find the logical error rates that a paper has published?

The rules of all scripts in this folder.

A study is one paper. Its items are single curves or tables, and the points of an item are the
published numbers, which published/<paper>.json holds with their source. For every point the script
builds a circuit and names a decoder with the public interface of ScaLERQEC, `logical_error_rate`
measures it, and `compare` puts the two numbers next to each other.

The verdict on an item follows from the numbers alone:

* "measured, agrees": the differences are no larger than chance explains. Neither the sum of all squared
  deviations, nor the largest one, nor the average ratio of the two has a probability below 0.001.
* "measured, agrees within 10 %" (or another number up to 25 %): the study says beforehand that a
  small difference is expected, and why, such as another version of the decoder. The average ratio must be
  within this tolerance, a factor of 1.1 up or down. So must be all points, up to chance: what is
  beyond the tolerance, for all points together, must have a probability of at least 0.01.
* "measured, too weak": one of the above, but the average ratio is not known to 10 % or better. Such a
  comparison could not have found a difference that matters.
* "measured, does not agree": everything else. The study must then explain it.

None of them is about a proof. Which numbers are reproduced by one is in bounds.py.

If a paper gives the number of failures, the probability is that of its count under the rate that
ScaLERQEC finds, and with the error of that rate. If it has only values, the errors of both and the
error of reading the figure are added in quadrature. If ScaLERQEC finds no failure, `high` of its
interval must not be below the published number.
"""

from __future__ import annotations

import inspect
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy import stats

from scalerqec.logicalq import Trial
from scalerqec.logicalq._lean import Proved

HERE = Path(__file__).parent
PROGRAMS = HERE / "programs.json"  # what Lean says about the programs: see `programs.py`
if PROGRAMS.exists():
    Proved.library = replace(Proved.library, more=(PROGRAMS,))
Z95 = 1.959964
SURE = 0.001  # a smaller probability is no chance
BEYOND = 0.01  # the same for what is beyond a tolerance: it already allows for a difference
SHARP = 1.1  # the average ratio must be known up to this factor


@dataclass(frozen=True)
class Ours:
    """What ScaLERQEC finds for one point, with its 95 % interval."""

    value: float
    low: float
    high: float
    how: str = ""  # method, shots and time
    seconds: float = 0.0


@dataclass(frozen=True)
class Item:
    """One curve or table of a paper.

    Args:
        name: As in published/<paper>.json, where its points are.
        build: From the labels of a point to its noisy circuit, or to anything else that
            `logical_error_rate` takes, such as a program in LogicalQ between perfect measurements.
        noise: From the labels of a point to its noise model, if `build` or `of` gives something without
            noise. If both are texts in LogicalQ, their specifications say what the circuit and the
            noise do.
        decoder: For `logical_error_rate`, or a function of the labels that returns one. With `measure`, "none" says that
            the number needs no decoder, such as an average number of rounds.
        convert: From the logical error rate per shot and the labels to the quantity of the paper.
        measure: Instead of `build`: a function of the labels that returns `Ours`, such as for a
            threshold.
        of: With `measure`: the function that builds the experiment without noise, such as the memory
            of which the threshold is measured.
        counted: With `measure`: the function that builds the noisy circuit that is counted, or
            several. If there are many, one of them is enough. See `circuits.py`.
        tolerance: The difference that is expected, relative to the value. It needs a reason.
        why: The reason for the tolerance, or for a difference that remains.
        options: More arguments for `logical_error_rate`.
        quick: The labels of the point for the test suite. By default the one with the largest
            value.
        says: With `measure`: what the numbers are, for claims and pictures, such as "ℙ[fail | kept]". By default the name of the curve.
        agrees: False if it does not agree so far. Then `differs` of the study says what is known about
            the reason.
    """

    name: str
    build: Callable[..., Any] | None = None
    noise: Callable[..., Any] | None = None
    decoder: Any = None
    convert: Callable[..., float] | None = None
    measure: Callable[..., Ours] | None = None
    of: Callable[..., Any] | None = None
    counted: Callable[..., Any] | None = None
    tolerance: float = 0.0
    why: str = ""
    options: dict[str, Any] = field(default_factory=dict)
    quick: dict[str, Any] | None = None
    says: str = ""
    agrees: bool = True

    def __post_init__(self) -> None:
        if (self.build is None) == (self.measure is None):
            raise ValueError(f"{self.name}: give either build or measure")
        if self.measure is None and (self.of is not None or self.counted is not None):
            raise ValueError(f"{self.name}: `of` and `counted` are only for `measure`")
        if self.noise is not None and self.build is None and self.of is None:
            raise ValueError(f"{self.name}: only with `build` or `of` there is a noise model")
        if self.decoder == "none" and self.measure is None:
            raise ValueError(f'{self.name}: "none" is only for `measure`')
        if not 0 <= self.tolerance <= 0.25 or (self.tolerance and not self.why):
            raise ValueError(f"{self.name}: a tolerance is at most 0.25 and needs a reason")

    def experiment(self, known: dict[str, Any]) -> tuple[Any, Any]:
        """What is measured for the point with these labels, and its noise model or None."""
        assert self.build is not None
        return call(self.build, **known), None if self.noise is None else call(self.noise, **known)

    def circuit(self, known: dict[str, Any]) -> Any:
        """The noisy circuit for the point with these labels, or what `build` gives if it has no noise model.

        A program that decides something by its results has no circuit, but it is a dynamic one, without its noise.
        """
        made, noise = self.experiment(known)
        if noise is None:
            return made
        return made.dynamic() if getattr(made, "decides", False) else made.circuit(noise)


def decoder_of(item: Item, known: dict[str, Any]) -> Any:
    """The decoder for the point with these labels: that of the item, or what its function gives for them."""
    decoder = item.decoder
    if (
        callable(decoder)
        and not isinstance(decoder, type)
        and not hasattr(decoder, "decode")
        and not hasattr(decoder, "compile_decoder_for_dem")
    ):
        return call(decoder, **known)
    return decoder


class Choice(NamedTuple):
    """Something that a paper leaves open.

    Attributes:
        what: What is done here.
        other: What could be done instead. If no `tests` measure it, also what this gives.
        looked: Whether it was chosen after a look at the published numbers. None if nobody has written it down.
        about: Which numbers depend on it, such as "pseudothresholds".
        tests: Tests of the paper with the other choice, with the same names and claims.
    """

    what: str
    other: str
    looked: bool | None = False
    about: Sequence[str] = ()
    tests: Sequence[Any] = ()


# above the choices, for each value of `looked`
LEFT_OPEN = {
    False: "The paper leaves this open:",
    True: "The paper leaves this open, and we chose after a look at its numbers:",
    None: "The paper leaves this open, and nobody wrote down whether we chose before or after a look at its numbers:",
}


@dataclass(frozen=True)
class Study:
    """One paper."""

    paper: str  # its arXiv number
    title: str
    authors: str
    journal: str
    items: Sequence[Item]
    notes: str = ""  # what else a reader has to know
    others: int = 0  # so many other comparisons with this paper do not agree so far
    choices: Sequence[Choice] = ()  # what the paper leaves open
    differs: str = ""  # what does not agree, and what is known about the reason
    errors: str = ""  # what else there is to say about the errors in the paper than published/ does
    drawn: tuple[str, Callable[[], Any]] | None = (
        None  # the title of a picture, and its code or circuit, if no experiment gives one
    )

    @property
    def said(self) -> str:
        """The choices, the differences, the errors and the notes as one text."""
        parts = []
        for looked, title in LEFT_OPEN.items():
            some = [f"{c.what} {c.other}" for c in self.choices if c.looked is looked]
            parts += [title, *some] if some else []
        every = (*parts, self.differs.replace("\n", " "), self.errors, self.notes)
        return " ".join(x for x in every if x)

    def published(self) -> dict[str, dict[str, Any]]:
        """The items of published/<paper>.json by name: {"source": ..., "errors": ..., "said": ..., "points": [...]}.

        `errors` is what the errors of the paper are, and `said` is whether the paper says this. If not, it is assumed, and
        `about` says what speaks for it, and which words would change.
        """
        data = json.loads(
            (HERE / "published" / f"{name_of(self.paper)}.json").read_text(encoding="utf-8")
        )
        items = {item["name"]: item for item in data["items"]}
        for item in self.items:
            if item.name not in items:
                raise ValueError(
                    f"{self.paper} has no published item {item.name!r}, only {list(items)}"
                )
            if missing := {"errors", "said"} - {*items[item.name]}:
                raise ValueError(
                    f"{self.paper}, {item.name}: {' and '.join(sorted(missing))} missing"
                )
            if not items[item.name]["said"] and not items[item.name].get("about"):
                raise ValueError(
                    f"{self.paper}, {item.name}: say in 'about' what speaks for the errors that are assumed"
                )
        return items


WRITTEN = {
    "program": "The rounds, their noise and what they promise are texts in LogicalQ.",
    "noise": "The noise has a text in LogicalQ, and a test compares it with the circuit, which is written with the Python "
    "interface.",
    "python": "The circuit and its noise are written with the Python interface.",
}


def written(study: Study, item: Item | None = None) -> str:
    """How an item is written, or else what is not one of them: one of the keys of `WRITTEN`.

    It is "program" if `build`, or `of`, says that it returns a `Trial`: a program in LogicalQ. The tests compare this with
    what it returns.
    """
    from noises import PAPERS

    made = item and (item.build or item.of)
    if made and inspect.signature(made).return_annotation is Trial:
        return "program"
    return "noise" if study.paper in PAPERS else "python"


def proofs(study: Study) -> dict[str, list[dict[str, Any]]]:
    """What is proved about the programs of each item, and of each test in `claims.py`, from the table that `programs.py` writes.

    Each entry has "program", its name with its numbers, "spec", its specification, "covers", what the proof is about,
    "status", what is known about the proof as a sentence, "checked", whether Lean has accepted it, and "size", how much work
    that is, roughly. They are the smallest and the largest size, and between them the largest one that Lean has checked.
    What is not written in LogicalQ is not there.
    """
    found: dict[str, list[dict[str, Any]]] = json.loads(PROGRAMS.read_text(encoding="utf-8"))[
        "papers"
    ].get(study.paper, {})
    return found


def errors_of(published: dict[str, Any]) -> str:
    """What the errors of an item are, and what is known about them: ``95 % intervals, ASSUMED. …``."""
    assumed = "" if published["said"] else ", ASSUMED"
    return f"{published['errors']}{assumed}. {published.get('about', '')}".strip()


def name_of(paper: str) -> str:
    """The name of the files of a paper: quant-ph/0207088 has a slash."""
    return paper.replace("/", "_")


def script_of(paper: str) -> Path:
    """s2204_13834.py for 2204.13834: a name that Python can import."""
    return HERE / f"s{re.sub(r'[^0-9A-Za-z]', '_', paper)}.py"


FOUND = ["value", "low", "high", "shots", "failures", "taken", "reading", "errors", "comment"]
"""The keys of a point in published/<paper>.json that are no labels. With "errors": "none", `reading` is a calculation of ours that must not decide whether the number is reproduced by a proof (bounds.py)."""


def labels(point: dict[str, Any]) -> dict[str, Any]:
    """What defines a point, without the numbers that were found."""
    return {key: x for key, x in point.items() if key not in FOUND}


def call(function: Callable[..., Any], *first: Any, **known: Any) -> Any:
    """Call a function with those of the labels that it has as parameters."""
    wanted = inspect.signature(function).parameters
    if any(x.kind is x.VAR_KEYWORD for x in wanted.values()):
        return function(*first, **known)
    return function(*first, **{key: x for key, x in known.items() if key in wanted})


def deviation(point: dict[str, Any], ours: Ours) -> float:
    """The difference ours - published in standard deviations of what chance explains."""
    if ours.value == 0:  # no failure was seen
        return (
            min(0.0, deviation(point, Ours(ours.high, ours.high, ours.high)))
            if ours.high > 0
            else math.nan
        )
    spread = _log_error(ours.low, ours.high, ours.value)
    if point.get("failures") is not None and point.get("shots"):
        # The published count is binomial, and the rate itself is known up to a factor exp(spread *
        # x), x normal.
        k, n = int(point["failures"]), int(point["shots"])
        # if the paper converts P per shot to something else
        share = k / n / point["value"] if k and point.get("value") else 1.0
        nodes, weights = np.polynomial.hermite_e.hermegauss(61)
        rates = np.clip(ours.value * share * np.exp(spread * nodes), 0, 1)
        weights = weights / weights.sum()
        equal = weights @ stats.binom.pmf(k, n, rates)
        below, above = (
            float(max(weights @ f(k, n, rates), 0.0) + side * equal / 2)
            for f, side in ((stats.binom.cdf, -1), (stats.binom.sf, 1))
        )
        # Each side has half of the probability of the count itself. The smaller one is known
        # precisely: 1 - 1e-20 is 1 for a computer.
        return float(
            -stats.norm.ppf(max(below, 1e-300))
            if below < above
            else stats.norm.ppf(max(above, 1e-300))
        )
    error = math.hypot(
        spread,
        _log_error(point.get("low"), point.get("high"), point["value"]),
        point.get("reading") or 0.0,
    )
    if ours.value <= 0:
        return math.nan
    apart = math.log(ours.value / point["value"])
    return apart / error if error > 0 else math.copysign(math.inf, apart) if apart else 0.0


def _log_error(low: float | None, high: float | None, value: float) -> float:
    """The standard error of the logarithm, from a 95 % interval."""
    if low is None or high is None:
        return 0.0
    if low <= 0:
        return math.log(high / value) / Z95 if value > 0 else math.inf
    return math.log(high / low) / (2 * Z95)


AGREES, DIFFERS, WEAK = "measured, agrees", "measured, does not agree", "measured, too weak"


@dataclass(frozen=True)
class Verdict:
    text: str
    points: int
    ratio: float  # the average of ours / published, weighted with the errors
    low: float  # its 95 % interval
    high: float
    worst: float  # the largest deviation, in standard deviations
    chance: float  # the probability of a sum of squares that is as large

    @property
    def good(self) -> bool:
        return self.text.startswith(AGREES)


def compare(points: Sequence[tuple[dict[str, Any], Ours]], tolerance: float = 0.0) -> Verdict:
    """The verdict on an item, by the rules at the top of this file."""
    pairs = list(points)
    if not pairs:
        return Verdict("not measured", 0, *(math.nan,) * 5)
    z = np.array([deviation(point, ours) for point, ours in pairs])
    logs, errors = [], []
    for point, ours in pairs:
        if point["value"] > 0 and ours.value > 0:
            logs.append(math.log(ours.value / point["value"]))
            theirs = (
                1 / math.sqrt(point["failures"])
                if point.get("failures")
                else _log_error(point.get("low"), point.get("high"), point["value"])
            )
            errors.append(
                max(
                    math.hypot(
                        _log_error(ours.low, ours.high, ours.value),
                        theirs,
                        point.get("reading") or 0.0,
                    ),
                    1e-9,
                )
            )
    z = z[~np.isnan(z)]
    worst = float(z[abs(z).argmax()]) if len(z) else math.nan
    chance = float(stats.chi2.sf((z**2).sum(), len(z))) if len(z) else 0.0
    single = 1 - (1 - 2 * stats.norm.sf(abs(worst))) ** len(z) if len(z) else 0.0
    if not logs:  # no point has a failure on both sides, so there is no ratio
        text = DIFFERS if len(z) and min(chance, single) < SURE else WEAK
        return Verdict(text, len(pairs), *(math.nan,) * 3, worst, chance if len(z) else math.nan)
    logs, errors = np.array(logs), np.array(errors)
    weights = errors**-2 / (errors**-2).sum()
    mean, wide = float(weights @ logs), Z95 * float((errors**-2).sum() ** -0.5)
    average = 2 * stats.norm.sf(abs(mean) * Z95 / wide)
    limit = math.log(1 + tolerance)
    if min(chance, single, average) >= SURE:
        text = AGREES
    elif tolerance and abs(mean) <= limit and _beyond(pairs, limit) >= BEYOND:
        text = f"{AGREES} within {100 * tolerance:.0f} %"
    else:
        text = DIFFERS
    if text != DIFFERS and wide > math.log(SHARP):
        text = WEAK
    return Verdict(
        text,
        len(pairs),
        math.exp(mean),
        math.exp(mean - wide),
        math.exp(mean + wide),
        worst,
        chance,
    )


def _beyond(pairs: Sequence[tuple[dict[str, Any], Ours]], limit: float) -> float:
    """The probability that points are so far beyond the limit, if the true ones are not.

    The limit is one for the logarithm of ours / published. In the worst case all true values are
    just at the limit. Then the deviation from it is a normal number, and the squares of the k
    points beyond it have the chi-square distribution with k degrees of freedom.
    """
    squares = []
    for point, ours in pairs:
        side = deviation(point, ours)
        factor = math.exp(-math.copysign(limit, side))
        nearer = Ours(*(factor * x for x in (ours.value, ours.low, ours.high)))
        beyond = deviation(point, nearer)
        if side * beyond > 0:  # still on the same side of the published value
            squares.append(beyond**2)
    return float(stats.chi2.sf(sum(squares), len(squares))) if squares else 1.0
