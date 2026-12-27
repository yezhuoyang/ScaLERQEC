"""A test: a program, its noise and its decoder, and what is claimed about them.

    >>> test = Test("Memory", circuit, SI1000NoiseModel(0.001), claims="P[fail] <= 1/100 by measure")
    >>> test.measure(seconds=10)
    >>> test
    test Memory ⊨ ℙ[fail] ≤ 1/100 by measure
    -- ℙ[fail] ≤ 1/100 by measure   CONFIRMED: ℙ[fail] = 7.89·10⁻³

`Test.review` is one page for a person who has to decide whether to believe the number: what was tested, what counts as
a failure, how each number is known, and what one has to trust.

A claim is about one of these:

* ``ℙ[fail]``: the probability that a shot fails, among those that are not discarded. This is the logical error rate;
* ``ℙ[accept]``: the share of the shots that are not discarded;
* ``ℙ[given up]``: the share of the shots in which a loop has reached its limit;
* ``𝔼[attempts]``: the mean of what the program counts with this name, over all shots, also the discarded ones.

It says ``≤``, ``≥``, ``lo ≤ … ≤ hi`` or ``= value ± error``, and ``by measure`` if a measurement is enough for it. On a
normal keyboard: ``P[fail] = 4e-5 +- 5% by measure``.

After a measurement, a claim is CONFIRMED if a 99.9 % interval is inside of its limits, REFUTED if it is outside, and else
OPEN. So all claims about one number can be decided at once, also those that somebody makes after a look at it. Who
measures again and again until a claim has the word that he wants would find it some day: therefore the interval gets
wider with every run of a `Test`, so that all runs together give a wrong word with a probability below 0.001.
"""

from __future__ import annotations

import operator
import re
import textwrap
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from functools import reduce
from importlib.metadata import version as installed
from typing import Any, NamedTuple

import numpy as np
import stim
from scipy.optimize import brentq
from scipy.special import gammaincinv, ndtri, stdtrit

from .auto import NAMES, Answer, Check, logical_error_rate
from .feedback.experiment import GROUPS, ProgramExperiment
from .feedback.program import DEFAULTS, Dynamic
from .feedback.text import UNLIMITED
from .inputs import experiment
from .language.expressions import Binary, Expression, Expressions, Number, Unary
from .language.reader import COMMON, RAISED, WORDS
from .language.shown import Shown, Text, listed, many
from .language.source import LanguageError, Node
from .logical import Program
from .pages import version
from .rare.estimate import Share
from .rare.experiment import Experiment
from .sampling import circuit_text

CONFIRMED, REFUTED, OPEN = "CONFIRMED", "REFUTED", "OPEN"
"""What a claim about numbers is. The signs ✓, ○ and ✗ are for proofs."""
SURE = 0.001
"""A claim that is true, or whose limit is just the truth, gets the wrong word with a smaller probability, however often
the test is measured again.
"""
WIDTH, INDENT = 116, 20  # of a review
FLOAT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)[eE]\+?(-?\d+)\b")  # 4e-05, as Python prints it
RULES = {
    "+": operator.add,
    "−": operator.sub,
    "·": operator.mul,
    "/": operator.truediv,
    "^": operator.pow,
}
FAIL, ACCEPT, GIVEN_UP = "ℙ[fail]", "ℙ[accept]", "ℙ[given up]"

# what a review says
UNKNOWN = "nobody has measured it yet"
UNPROVED = "No specification yet"
KNOWS = "It knows the noise of the test"
BY_HAND = "Nobody has proved that this is what the program is for"
ENDS = {"fail": "fails", "discard": "is discarded"}
# The words of the table "What is verified" in the README
RATES = "the formulas for the rates of the noise"
SHOTS = "the law of the shots, and the C code of the inner loops that draws them"
PROVED = {
    "monte_carlo": (RATES, SHOTS),
    "stratified": (RATES, SHOTS, "that stratified sampling is unbiased"),
    "ladder": (RATES, SHOTS, "that the ladder is unbiased"),
    "importance": (RATES, SHOTS, "that importance sampling is unbiased"),
    "splitting": (RATES, SHOTS),
    "faults": (RATES, "that this sum over the faults gives the exact probabilities"),
}
FLIPS = "what every error flips in this circuit (verified/tools/certify.py in the repository can prove it)"
AROUND = "the C++ and Python around it"


@dataclass(frozen=True)
class Quantity(Node):
    """``ℙ[fail]``, or ``𝔼[attempts]``."""

    sign: str
    of: str

    def __str__(self) -> str:
        return f"{self.sign}[{self.of}]"


@dataclass(frozen=True)
class Near(Node):
    """``4·10⁻⁵ ± 5 %``: a value, and how far from it the truth may be."""

    value: Expression
    error: Expression
    percent: bool = False

    def __str__(self) -> str:
        return f"{self.value} ± {self.error}{' %' * self.percent}"


@dataclass(frozen=True)
class Claim(Node):
    """``ℙ[fail] ≤ 1/100 by measure``. The limits are numbers, or one `Near`."""

    of: Quantity
    low: Expression | None = None
    high: Expression | None = None
    near: Near | None = None
    measured: bool = False
    """Whether it says that a measurement is enough. If not, only a proof is."""

    def __str__(self) -> str:
        if self.near:
            text = f"{self.of} = {self.near}"
        elif self.low and self.high:
            text = f"{self.low} ≤ {self.of} ≤ {self.high}"
        else:
            text = f"{self.of} {'≥' if self.low else '≤'} {self.low or self.high}"
        return text + " by measure" * self.measured

    @property
    def limits(self) -> tuple[float, float]:
        """Between these numbers the truth is, if the claim is true."""
        if self.near:
            value, error = fraction(self.near.value), fraction(self.near.error)
            error *= abs(value) / 100 if self.near.percent else 1
            return float(value - error), float(value + error)
        return (
            float(fraction(self.low)) if self.low else -np.inf,
            float(fraction(self.high)) if self.high else np.inf,
        )


def fraction(of: Expression) -> Fraction:
    """The value of a number, or of a sum, a product, a quotient or a power of numbers."""
    if isinstance(of, Number):
        return Fraction(of.value)
    if isinstance(of, Unary) and of.sign == "−":
        return -fraction(of.of)
    if isinstance(of, Binary) and of.sign in RULES:
        parts = [fraction(p) for p in of.parts]
        whole = of.sign != "^" or all(p.denominator == 1 and abs(p) < 1000 for p in parts[1:])
        try:
            if whole:
                return Fraction(reduce(RULES[of.sign], parts))
        except ZeroDivisionError:
            pass
    raise LanguageError(f"{of} is no number. Write one, such as 1/100 or 4·10⁻⁵", of.place)


class Reader(Expressions):
    """Reads claims."""

    signs, points = COMMON._replace(words=(*WORDS, "by")), True

    def __init__(self, text: str) -> None:
        def power(m: re.Match[str]) -> str:
            return f"({'' if m[1] == '1' else m[1] + '*'}10^{int(m[2])})"

        super().__init__(FLOAT.sub(power, text))

    def claims(self) -> tuple[Claim, ...]:
        """One or more, with commas between them."""
        found = self.many(self.claim)
        self.end("the claim")
        return found

    def claim(self) -> Claim:
        """``ℙ[fail] ≤ 1/100 by measure``."""
        place, near = self.now.place, None
        low: Expression | None = None
        high: Expression | None = None
        if self._quantity:
            of = self.quantity()
            if self.take("="):
                near = self.near()
            elif self.take("≤"):
                high = self.expression(5)
            elif self.take("≥"):
                low = self.expression(5)
            else:
                raise self.expected("≤, ≥ or =")
        else:
            low = self.expression(5)
            self.need("≤", "and what is claimed, such as ℙ[fail]")
            of = self.quantity()
            self.need("≤", "and the upper limit")
            high = self.expression(5)
        if self.now.text == "for":
            raise LanguageError("a test in Python has all its numbers: leave 'for' out", place)
        measured = self.now.text == "by"
        if measured:
            self.at += 1
            if self.kind("word", "'measure'") != "measure":
                raise LanguageError("only 'by measure' can stand here", place)
        found = Claim(of, low, high, near, measured, place=place)
        least, most = found.limits  # a mistake in the numbers is found here
        if least > most:
            raise LanguageError(f"no number is between the limits of '{found}'", place)
        return found

    @property
    def _quantity(self) -> bool:
        return self.now.text in ("ℙ", "P", "𝔼", "E") and self.all[self.at + 1].text == "["

    def quantity(self) -> Quantity:
        """``ℙ[given up]``, or ``𝔼[attempts]``. A name of a counter can be any text without a bracket."""
        place = self.now.place
        if not self._quantity:
            raise self.expected("ℙ[fail], ℙ[accept], ℙ[given up] or 𝔼[a counter]")
        sign = {"P": "ℙ", "E": "𝔼"}.get(self.now.text, self.now.text)
        self.at += 2
        words = [self.kind("word", "what it is about")]
        while self.now.kind == "word":
            words.append(self.kind("word", ""))
        self.need("]", f"after {sign}[ and a name")
        found = Quantity(sign, " ".join(words), place=place)
        if sign == "ℙ" and str(found) not in (FAIL, ACCEPT, GIVEN_UP):
            raise LanguageError(
                f"{found} is not known: there are {FAIL}, {ACCEPT}, {GIVEN_UP}", place
            )
        return found

    def near(self) -> Near:
        """``4·10⁻⁵ ± 5 %``."""
        place, value = self.now.place, self.expression(5)
        self.need("±", "and how far from it the truth may be, such as ± 5 % (or +- 5%)")
        if self.now.kind == "number" and self.all[self.at + 1].text == "%":
            error: Expression = self.part()
            self.at += 1
            return Near(value, error, True, place=place)
        return Near(value, self.expression(5), place=place)


def read(claims: str) -> tuple[Claim, ...]:
    """The claims in a text, with commas between them."""
    return Reader(claims).claims()


def surely(
    found: Share, tail: float, df: float = np.inf, *, share: bool = True
) -> tuple[float, float]:
    """The interval that belongs to other tails than the 95 % interval: the truth is below it with this probability,
    and above it, too.

    It counts as if n equal events had been seen, where n follows from the 95 % interval. For Monte Carlo and rare
    failures this is exact.

    Args:
        found: The value with its 95 % interval.
        tail: The probability of each side, such as 0.0005 for 99.9 %.
        df: The degrees of freedom of the standard error, if it was estimated from few numbers.
        share: Whether it is a probability. A share near 1 counts by what is missing. Any other mean has a symmetric
            interval.
    """
    value, low, high = float(found), found.low, found.high
    if low == high:
        return low, high
    normal, wide = (ndtri(1 - tail) / ndtri(0.975), stdtrit(df, 1 - tail) / stdtrit(df, 0.975))
    nothing = np.log(tail) / np.log(0.025)  # so much wider if nothing was seen
    if not share:
        wide = max(wide, nothing)
        return value - wide * (value - low), value + wide * (high - value)
    if value > 1 / 2:
        low, high = surely(Share(1 - value, 1 - high, 1 - low), tail, df)
        return 1 - high, 1 - low
    if value == 0:
        return low, high * nothing
    fewer = (normal / wide) ** 2 if np.isfinite(df) else 1.0

    def end(size: float, more: int, usual: float, other: float) -> float:
        """This end of the interval, if `size` is its ratio to the value for the tail `usual`."""

        def ratio(n: float, tail: float) -> float:
            return float(gammaincinv(n + more, tail) / n)

        n = fewer * np.exp(brentq(lambda x: ratio(np.exp(x), usual) - size, -50, 60))
        return value * ratio(n, other)

    return (
        end(low / value, 0, 0.025, tail) if low > 0 else low,
        end(high / value, 1, 0.975, 1 - tail) if high > value else high,
    )


@dataclass(frozen=True)
class Outcome:
    """What a claim is after the test: CONFIRMED, REFUTED or OPEN, and why."""

    claim: Claim
    word: str
    why: str

    def __str__(self) -> str:
        return f"{self.claim}   {self.word}: {self.why}"

    __repr__ = __str__


def judged(claim: Claim, found: Share, sure: tuple[float, float]) -> Outcome:
    """Compares a claim with what was found, and with the interval in which the truth is nearly surely."""
    (low, high), (least, most) = claim.limits, sure
    why = f"{claim.of} {number(found)}"
    if least == most:  # computed: only floating-point numbers can be wrong
        low, high = low - 1e-9 * abs(least), high + 1e-9 * abs(least)
    if most < low or least > high:
        return Outcome(claim, REFUTED, why)
    if not claim.measured:
        why += ", which is no proof, and the claim does not say 'by measure'"
    elif low <= least and most <= high:
        return Outcome(claim, CONFIRMED, why)
    else:
        why += ". This does not decide it: a longer run can"
    return Outcome(claim, OPEN, why)


def number(found: Share) -> str:
    """``= 7.89·10⁻³`` if it was computed, ``≈ 7.92·10⁻³ (7.84 to 8.00)`` if it was measured."""
    value, low, high = float(found), found.low, found.high
    if value == 0 and high >= 1:
        return "is unknown: no shot was kept"
    if value == 0 < high:
        return f"≈ 0: nothing was seen, so it is below {number(Share(high, high, high))[2:]}"
    exponent = int(np.floor(np.log10(abs(value)))) if value else 0
    exponent = 0 if -3 < exponent < 6 else exponent
    # what shall be seen: the width of the interval, or 3 digits and how far it is from 1
    step = (high - low) / 10 or min(abs(value) / 100, abs(1 - value) / 10 or 1) or 1
    digits = int(np.clip(np.ceil(exponent - np.log10(step)), 0, 15))
    text, *ends = (f"{x / 10.0**exponent:.{digits}f}" for x in (value, low, high))
    text += f"·10{str(exponent).translate(RAISED)}" if exponent else ""
    return f"≈ {text} ({ends[0]} to {ends[1]})" if high > low else f"= {text}"


class Built(NamedTuple):
    """An experiment, the number of its workers, and what was said when it was made."""

    experiment: Experiment
    workers: int
    said: tuple[str, ...]


class Test(Shown):
    """A program with its noise and its decoder, and what is claimed about them.

    ``print`` shows all of it, and the name alone the claims and what is known about them.

    Args:
        name: The name of the test.
        program, noise, decoder, postselect, p, options: What is tested, as in `scalerqec.logical_error_rate`: a
            circuit, a program with ``if`` and ``while``, or logical operations.
        claims: Such as ``"P[fail] <= 1/100 by measure"``: one text, or several.
    """

    __test__ = False  # pytest would take it for a class with tests

    def __init__(
        self,
        name: str,
        program: Any,
        noise: Any = None,
        decoder: Any = None,
        *,
        claims: str | Iterable[str] = (),
        postselect: Any = (),
        p: float | None = None,
        **options: Any,
    ) -> None:
        self.name, self.source = name, program
        self.asked = dict(noise=noise, decoder=decoder, postselect=postselect, p=p, **options)
        texts = [claims] if isinstance(claims, str) else claims
        self.claims = tuple(claim for text in texts for claim in read(text))
        self.answer: Answer | None = None
        """What the last measurement has found, with its checks and its `diagnose`."""
        self.found: dict[str, Share] = {}
        """The numbers that it has found: "ℙ[fail]", "ℙ[accept]", and so on."""
        self.runs = 0
        """How often it was measured. The more often, the surer a claim must be before it gets its word."""
        self.seed, self._when = 0, ""
        self._df: dict[str, float] = {}  # of the standard errors that come from few numbers
        self._built: Built | None = None

    # The numbers

    def experiment(self, workers: int = 1) -> Experiment:
        """The program with its noise and its decoder, ready for the methods of `scalerqec.rare`."""
        if self._built is None or self._built.workers != workers:
            with warnings.catch_warnings(record=True) as heard:
                warnings.simplefilter("always", UserWarning)
                made = experiment(self.source, workers=workers, **self.asked)
            self._built = Built(made, workers, tuple(str(w.message) for w in heard))
        return self._built.experiment

    def measure(
        self, seconds: float | None = 60.0, *, seed: int = 0, workers: int = 1, **options: Any
    ) -> Answer:
        """Finds the numbers, and returns the answer of `scalerqec.logical_error_rate`.

        Args:
            seconds: Stop after this time. For a program with decisions, a tenth more is spent on the means.
            seed: Starts the random numbers.
            workers, options: See `scalerqec.logical_error_rate`.
        """
        if "scales" in options:
            raise TypeError("a test has one noise: make another test, or use test.answer.at(scale)")
        e = self.experiment(workers)
        assert self._built
        try:
            answer = logical_error_rate(e, seconds=seconds, seed=seed, **options)
            answer.warnings += self._built.said
            found = {FAIL: Share(answer.ler, answer.low, answer.high)}
            if isinstance(e, ProgramExperiment):
                found |= _exact(answer) or e.means((seconds or answer.seconds) / 10, seed)
            elif answer.kept is not None:
                found[ACCEPT] = answer.kept
        finally:
            e.close()
        self.answer, self.found, self.seed = answer, found, seed
        self.runs += answer.method != "exact"
        self._df = {name: GROUPS - 1.0 for name in found if name[0] == "𝔼"} | {
            FAIL: _freedom(answer)
        }
        self._when = f"{date.today()}, ScaLERQEC {version()}"
        return answer

    # The claims

    def claim(self, text: str) -> Outcome:
        """Adds one more claim, and says what is known about it."""
        new = read(text)
        if len(new) > 1:
            raise ValueError("this adds one claim: call it once for each")
        self.claims += new
        return self._judged(new[0])

    @property
    def _tail(self) -> float:
        """How likely the truth may be below the interval that decides, or above it, in this run.

        For run k it is SURE / (k (k + 1)). For all runs together this is no more than SURE, however many there are.
        """
        k = max(self.runs, 1)
        return SURE / (k * (k + 1))

    def _judged(self, claim: Claim) -> Outcome:
        name = str(claim.of)
        if (found := self.found.get(name)) is not None:
            share = claim.of.sign == "ℙ"
            sure = surely(found, self._tail, self._df.get(name, np.inf), share=share)
            return judged(claim, found, sure)
        if self.answer is None:
            why = UNKNOWN
        elif claim.of.sign == "𝔼":
            why = f"the program counts {listed(x[2:-1] for x in self.found if x[0] == '𝔼') or 'nothing'}"
        else:
            loops = "without if and while, nothing can give up"
            why = loops if name == GIVEN_UP else f"{self.answer.method} does not tell this"
        return Outcome(claim, OPEN, why)

    @property
    def outcomes(self) -> tuple[Outcome, ...]:
        """What is known about each claim."""
        return tuple(map(self._judged, self.claims))

    @property
    def confirmed(self) -> bool:
        """Whether all claims are CONFIRMED: ``assert test.confirmed`` is a line for a test suite."""
        return all(x.word == CONFIRMED for x in self.outcomes)

    # The texts

    @property
    def spec(self) -> Text:
        """The name and the claims."""
        claims = (",\n" + " " * 8).join(map(str, self.claims))
        return Text(f"test {self.name}" + (f" ⊨ {claims}" if claims else ""))

    @property
    def program(self) -> Text:
        """The whole program."""
        if isinstance(self.source, Dynamic):
            return Text(self.source.source)
        circuit = self.source.circuit() if isinstance(self.source, Program) else self.source
        ready = isinstance(circuit, (stim.Circuit, stim.DetectorErrorModel))
        return Text(str(circuit) if ready else circuit_text(circuit).rstrip())

    @property
    def text(self) -> str:
        """The claims, the program, its noise and its decoder, and what is known about the claims."""
        e, program = self.experiment(), textwrap.indent(self.program, "  ")
        parts = f"  | {e.noise}\n  | {e.decoder.name.replace('none', 'no decoder')}"
        return "\n".join([f"{self.spec} ≔", program, parts, *self._known])

    @property
    def brief(self) -> str:
        """The claims, and what is known about them."""
        more = ".review says what was tested, print(…) shows the program"
        if self.answer is None:
            more = ".measure(seconds=60) finds the numbers, " + more
        return "\n".join([self.spec, *self._known, f"-- {more}"])

    @property
    def _known(self) -> list[str]:
        if self.answer is None or any(str(c.of) == FAIL for c in self.claims):
            return [f"-- {x}" for x in self.outcomes]
        return [f"-- {x}" for x in (f"{FAIL} {number(self.found[FAIL])}", *self.outcomes)]

    @property
    def review(self) -> Text:
        """One page: what was tested, what a failure is, how each number is known, and what one has to trust."""
        e = self.experiment()
        about = _Program(self, e) if isinstance(e, ProgramExperiment) else _Circuit(self, e)
        rows = {
            "The program": about.program(),
            "The code": ["not named: nothing here says which one it is"],
            "The noise": [e.noise, "Faults do not depend on each other", UNPROVED],
            "The decoder": about.decoder(),
            "A failure is": about.failure(),
            ACCEPT: about.accept(),
            FAIL: self._fail(),
            **{name: [number(x)] for name, x in self.found.items() if name not in (FAIL, ACCEPT)},
        }
        lines = [self.name, *(_row(f"{n}. {k}", v) for n, (k, v) in enumerate(rows.items(), 1))]
        titles = [f"{len(rows) + 1}. The claims", *[""] * len(self.claims)]
        lines += [
            _row(title, [str(x)]) for title, x in zip(titles, [*self.outcomes, *self._decided])
        ]
        for title, parts in about.trust().items():
            lines.append(_row(title, ["; ".join(parts)]))
        remarks = self.answer.warnings if self.answer else ()
        lines += [_row(f"⚠ Remark {n}", [x]) for n, x in enumerate(remarks, 1)]
        return Text("\n".join(lines), prose=True)

    @property
    def _decided(self) -> list[str]:
        """How sure a word is."""
        if not self.runs or not self.claims:
            return []
        how = f"A claim is decided with the {100 - 200 * self._tail:.4g} % interval. Those shown here are of 95 %"
        again = f"This is run {self.runs}, and each one must be surer than the one before, because more runs are more chances"
        return [". ".join([how, again] if self.runs > 1 else [how])]

    def _fail(self) -> list[str]:
        a = self.answer
        if a is None:
            return [UNKNOWN]
        value = number(self.found[FAIL])
        note = f"⚠ {many(len(a.warnings), 'remark')} at the end of this page" if a.warnings else ""
        if a.method == "exact":
            return [f"{value}, computed on {self._when}", a.reason, note]
        return [
            f"{value}, measured with {NAMES.get(a.method, a.method)}: {a.shots:,} shots, seed {self.seed}, {self._when}",
            *map(_checked, a.checks),
            "" if a.checks else "No second method was compared",
            note,
        ]


class _Circuit:
    """What the review says about a circuit."""

    def __init__(self, test: Test, experiment: Any) -> None:
        self.test, self.of = test, experiment

    def program(self) -> list[str]:
        """What it is."""
        m = self.of.model
        what = f"{many(m.num_detectors, 'detector')} and {many(m.num_observables, 'observable')}"
        return [f"a circuit with {what}", UNPROVED]

    def decoder(self) -> list[str]:
        """What it sees and what it knows."""
        d, all_ = self.of.decoder, self.of.model.num_detectors
        used = int(np.count_nonzero(d.sees))
        uses = f"all {all_}" if used == all_ else f"{used} of the {all_}"
        made = hasattr(self.test.asked["decoder"], "decode_batch")
        knows = "It was made before: nobody here knows for which noise" if made else KNOWS
        return [_named(d.name), d.reason, f"It uses {uses} detectors", knows, UNPROVED]

    def failure(self) -> list[str]:
        """When a shot fails."""
        n = self.of.model.num_observables
        what = "the observable" if n == 1 else f"any of the {n} observables"
        return [f"a wrong value of {what} after the correction", BY_HAND]

    def accept(self) -> list[str]:
        """Which shots count, with and without noise."""
        if not self.of.postselect:
            return ["= 1: nothing is discarded"]
        found, quiet = self.test.found.get(ACCEPT), self.quiet()
        return [
            UNKNOWN if found is None else number(found),
            f"Without noise it is {quiet:.3g}",
            "" if quiet > 0.5 else "⚠ A test that discards everything can claim anything",
        ]

    def quiet(self) -> float:
        """The share of the shots without faults that count."""
        return float(self.of.keeps_quiet)

    def trust(self) -> dict[str, Iterable[str]]:
        """What the numbers rest on, for the way that was taken."""
        rows: dict[str, Iterable[str]] = {}
        if answer := self.test.answer:
            proved, rows["Only tested"] = self.proved(answer)
            rows = {"Proved in Lean": proved or ["nothing about this way to the number"], **rows}
        if self.of.decoder.name != "none":
            rows["Compared"] = [
                "every answer of the decoder with the true values: it needs no trust"
            ]
        return {**rows, "Assumed": ["a machine has this noise"]}

    def proved(self, answer: Answer) -> tuple[Iterable[str], list[str]]:
        """What the README calls verified, and the rest."""
        if type(self.of) is not Experiment:
            return (), [
                "the rules for leakage, T gates and other rotations",
                "all that comes after them",
            ]
        exact = answer.method == "exact"
        way = answer.details.get("sum over", "") if exact else answer.method
        proved = PROVED.get(way, (RATES,))
        if exact:
            return proved, [FLIPS, "the sum, which is made of floating-point numbers"]
        name = NAMES.get(way, way)
        method = [] if len(proved) > 2 or way == "monte_carlo" else [f"the method, {name}"]
        return proved, [FLIPS, *method, AROUND, "the random numbers", "the error bars"]


class _Program(_Circuit):
    """What the review says about a program with decisions."""

    def program(self) -> list[str]:
        nodes = [node for node, _ in self.of.counting.sampler.pieces]
        asks = {node.lines[-1] for node in nodes if node.piece and node.piece.kind == "ask"}
        return [f"a program that decides at {many(len(asks), 'place')}", UNPROVED]

    def decoder(self) -> list[str]:
        d = self.of.decoder
        if d.name == "none":
            return [d.reason or "none: the program corrects itself"]
        return [_named(d.name), d.reason, KNOWS, UNPROVED]

    def failure(self) -> list[str]:
        most, then, _ = self.of.counting.reading.program.settings(*DEFAULTS)
        ends = f"A loop gives up after {most} turns: then the shot {ENDS[then]}"
        ends = "Every WHILE says itself when it gives up" if most == UNLIMITED else ends
        return [
            "what the program calls so, or an observable that is wrong at the end",
            ends,
            BY_HAND,
        ]

    def quiet(self) -> float:
        ends = self.of.counting.quiet
        return 1 - ends["discard"] / ends.total()

    def proved(self, answer: Answer) -> tuple[Iterable[str], list[str]]:
        exact = "the sum over all paths, results and faults"
        way = [exact] if answer.method == "exact" else ["the random numbers", "the error bars"]
        return (), ["the engine for programs with if and while", *way]


def _freedom(answer: Answer) -> float:
    """The degrees of freedom of the standard error."""
    df = getattr(answer.spectrum, "df", np.inf)
    if np.isfinite(df):  # as in `gamma_interval`
        return max(1.0, 1 / (1 / (df + 1) + answer.rel_err**2) - 1)
    return answer.details.get("families", np.inf) - 1


def _exact(answer: Answer) -> dict[str, Share]:
    """The other numbers of a program, if all of them were computed."""
    if answer.method != "exact" or "program" not in answer.details:
        return {}
    program = answer.details["program"]
    # paths that are too unlikely were not followed: they may give up
    limit, counts = program["ends"]["limit"] or program["lost"], program["counts"]
    means = {f"𝔼[{name}]": Share(x, x, x) for name, x in counts.items()}
    return {ACCEPT: answer.details["kept"], GIVEN_UP: Share(limit, limit, limit), **means}


def _checked(check: Check) -> str:
    """What a second method has said."""
    if not check.passed:
        return f"⚠ A CHECK FAILED: {check}"
    where = "" if abs(check.scale - 1) < 0.005 else f" at {check.scale:.3g} times the noise"
    found = number(Share(check.ler, check.low, check.high))
    return f"Checked by {NAMES.get(check.method, check.method)}{where}: {found}"


def _named(decoder: str) -> str:
    """A decoder with the version of its package."""
    package = "pymatching" if decoder.startswith("PyMatching") else ""
    return f"{decoder} {installed(package)}" if package else decoder


def _row(title: str, sentences: Iterable[str]) -> str:
    text = ". ".join(s.rstrip(".") for s in sentences if s)
    return textwrap.fill(
        text, WIDTH, initial_indent=f"{title:<{INDENT}}", subsequent_indent=" " * INDENT
    )
