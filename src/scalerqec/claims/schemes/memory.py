"""Both ends of the error rate of a memory, with the form of theorem that is best for it.

A memory is a program, its noise a model, and its decoder one that stays close to a lightest set of edges. There are several forms of theorems about it. They say
the same and count in different ways, so each one is good for other sizes. `memory_rate` tries them, and takes the one whose ends are closest:

* `Near` adds up all patterns of the detectors. Both ends are nearly the same, for any p, and it is for small codes.
* `Curved` is one theorem for every p up to a limit, for the same sizes.
* `Ranged` is one, too, for more detectors: it adds up all cases with two errors at most, so it is good for distance 3.
* `Few` adds up all cases with two errors at most. It has no limit for the detectors, and is good for little noise and distance 3.
* `Walked` adds up chains of errors, for larger patches. The ends are a factor of 2 to 4 apart, and the search needs the extra "proofs".
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from typing import Any

from ...language.checked import Checked
from ...language.lean import Answer
from ...language.shown import Shown, Text
from ...logicalq import Code, Noise, Program, Trial
from ...logicalq._lean import RULES
from .curved import At, Curved
from .few import Few
from .near import Near
from .parts import ask
from .ranged import Ranged, RangedAt
from .walked import Walked
from .whole import whole

CURVES = (Curved, Ranged)
"""The forms for every p"""
LARGE = replace(RULES, memory=8000)
"""A file with all layers needs up to 5 GB. This is only a limit."""
ALL = 18
"""So many detectors that count for L can have all their patterns added up."""
SCALE = 100
"""With more than 20 detectors, `Blossom` and the sum have the same weights: 100·ln((1 − P)/P), rounded."""


@dataclass(frozen=True)
class Way:
    """One form of theorem for a memory.

    Attributes:
        form: Its class.
        says: How it counts.
        of: The theorem, or None if this form is not for this memory.
        why: Why it is not.
    """

    form: str
    says: str
    of: Near | None = None
    why: str = ""

    @property
    def ends(self) -> tuple[Fraction, Fraction] | None:
        """Both ends for one shot, if they are numbers."""
        return (
            None if self.of is None or isinstance(self.of, CURVES) else (self.of.low, self.of.high)
        )

    def __str__(self) -> str:
        if self.of is None:
            return f"{self.form}: {self.why}"
        if self.ends is None:
            return f"{self.form}: {self.says}"
        low, high = self.ends
        return f"{self.form}: {float(low):.6e} to {float(high):.6e}, {self.says}"


class RateProof(Checked):
    """The proof of both ends: one file for Lean, with the code, the program, the noise, the decoder and the rate."""

    library = LARGE
    gap = ""

    def __init__(self, of: MemoryRate) -> None:
        self.of = of

    @cached_property
    def lean(self) -> Text:
        """What Lean checks: these lines, and nothing else."""
        return Text(whole(self.of.by, self.of.code))

    @property
    def theorems(self) -> int:
        """How many theorems are in this text."""
        return self.lean.count("#print axioms ")

    @property
    def answer(self) -> Answer | None:
        """What Lean says. A file that is too large for one run is checked in parts."""
        if not self.of.by.large:
            return super().answer
        self._answer = (
            self._answer
            or self.library.record(self.lean)
            or ask(LARGE, self.lean, self.of.name, fine=True)
        )
        return self._answer

    @property
    def text(self) -> str:
        """The status, and what the file has."""
        return f"{self.status}\n-- {self.theorems} theorems, {len(self.lean) // 1000} kB: .lean shows the file, .check() asks the Lean of this computer"


class MemoryRate(Shown):
    """Both ends of ℙ[ c ≠ L ] for a memory and every decoder that is close to a lightest set of edges.

    Attributes:
        ways: The forms of theorems that were tried, the best one first.
        code: The code of the memory. That it is ⟦n, k, d⟧ is a part of the proof.
    """

    def __init__(self, ways: list[Way], code: Code) -> None:
        self.ways, self.code = ways, code
        self.proof = RateProof(self)

    @property
    def by(self) -> Near:
        """The theorem."""
        of = self.ways[0].of
        assert of is not None
        return of

    @property
    def name(self) -> str:
        """The name of the theorem."""
        return self.by.name

    @property
    def spec(self) -> Text:
        """What the theorem says. Lean prints these lines, too, and compares them."""
        return Text(self.by.spec)

    def at(self, p: float | Fraction | str | None = None) -> tuple[Fraction, Fraction]:
        """Both ends at one p. A theorem for every p has them for those of `at`, and the others are calculated from its formulas."""
        of = self.by
        if not isinstance(of, (Curved, Ranged)):
            if p is not None and _exact(p) != of.p:
                raise ValueError(f"the theorem is about p = {of.p}. `up_to` gives one for every p")
            return of.printed
        if p is None:
            raise ValueError("the theorem is about every p, so `at` needs one")
        x, least = _exact(p), of.least if isinstance(of, Ranged) else Fraction(0)
        if not (0 < x and least <= x <= of.top):
            raise ValueError(f"the theorem is about {least} ≤ p ≤ {of.top}, and not about {x}")
        return (RangedAt if isinstance(of, Ranged) else At)("here", of, x).printed  # type: ignore[arg-type]

    @property
    def text(self) -> str:
        """The theorem, its status, and how it counts."""
        rows = [str(self.spec), "", str(self.proof.status), *(f"-- {way}" for way in self.ways)]
        return "\n".join(rows)


def memory_rate(
    memory: Program | Trial,
    noise: Callable[..., Noise],
    p: float | Fraction | str | None = None,
    *,
    up_to: float | Fraction | str | None = None,
    at: Iterable[float | Fraction | str] = (),
    within: float | Fraction | str = Fraction(1, 20),
    copies: int | None = None,
    name: str = "",
) -> MemoryRate:
    """Both ends of the error rate of a memory, as a theorem for Lean.

    .. code-block:: python

        memory = memory_program(SurfaceRound)(3, 3)       # distance 3, three rounds
        rate = memory_rate(memory, SI1000, p="1/1000")
        rate.at()                                         # both ends
        rate.proof.check()                                # Lean checks everything, in a few minutes
        memory_rate(memory, SI1000, up_to="1/200", at=["1/1000", "1/500"])    # one theorem for every p

    The theorem is about every decoder that answers with a set of edges at most `within` heavier than a lightest one. `Blossom` is proved to be one of them.

    Args:
        memory: A program of `memory_program` with its numbers: two rounds or more.
        noise: A noise model with one open number p.
        p: The value of p, for a theorem about this one.
        up_to: A largest p, 1/b, for one theorem about every p up to it.
        at: Values of p for which that theorem gets a line of its own.
        within: How much heavier than a lightest set the edges of a decoder may be. An edge with the probability P weighs ln((1 − P)/P).
        copies: The ends are for 1 − ((1 + (1 − 2·P)^(1/rounds))/2)^copies, the rate at which any of so many copies fails in a round, and not for P = ℙ[ c ≠ L ].
        name: The name of the theorem.

    Raises:
        ValueError: If no form of theorem is for this memory. The text says why.
    """
    if (p is None) == (up_to is None):
        raise ValueError("either p, or up_to for one theorem about every p")
    trial = memory if isinstance(memory, Trial) else memory.trial(unproved=True)
    program = trial.program
    rounds = program.numbers.get("n")
    codes = [x for x in program.cases[0].codes.values() if isinstance(x, Code)]
    if type(rounds) is not int or rounds < 2 or len(codes) != 1:
        raise ValueError(
            "this is no memory of one code with two rounds or more, as `memory_program` makes it"
        )
    values = "_".join(map(str, program.numbers.values()))
    top = _exact(up_to if up_to is not None else 1)
    here = _exact(p) if p is not None else min(top, Fraction(1, 1000))
    base = Near(
        name or f"{program.definition.name}_{values}",
        trial,
        noise(p=here),
        here,
        rounds,
        1,
        _exact(within),
        copies,
    )
    base = replace(
        base, unit=math.lcm(*(x.denominator for row in base._errors.shares for _, x in row))
    )
    ways = list(_ways(base) if up_to is None else _curve(base, top, [_exact(x) for x in at], noise))
    ways.sort(key=lambda way: (way.of is None, way.ends is not None and _apart(*way.ends)))
    if ways[0].of is None:
        raise ValueError(f"no form of theorem is for {base.name}: " + "; ".join(map(str, ways)))
    return MemoryRate(ways, codes[0])


def _exact(x: float | Fraction | str) -> Fraction:
    """0.001 is 1/1000, and not the binary number next to it."""
    return x if isinstance(x, Fraction) else Fraction(str(x))


def _side(base: Near) -> int:
    """How many detectors count for L: those that are connected with an edge that flips it."""
    side = {d for at, flips, _ in base.edges if flips for d in at}
    while more := {d for at, _, _ in base.edges if side & {*at} for d in at} - side:
        side |= more
    return len(side)


def _apart(low: Fraction, high: Fraction) -> float:
    return float(high / low) if low else math.inf


def _tried(form: str, says: str, make: Callable[[], Near]) -> Way:
    """This form, if its search ends well."""
    try:
        of = make()
        if not isinstance(of, Curved) and not 0 < of.low <= of.high:
            return Way(form, says, why="it finds no lower end")
    except (ValueError, ArithmeticError, ImportError) as error:
        return Way(form, says, why=str(error))
    return Way(form, says, of)


def _ways(base: Near) -> Iterator[Way]:
    """The forms for one p, the cheap ones first. If one has both ends nearly the same, no other one is tried."""
    side = _side(base)
    says = f"the sum over all 2^{side} patterns of the detectors that count for L"
    if side <= ALL:
        yield _tried("Near", says, lambda: base)
        return
    yield Way("Near", says, why=f"{side} detectors count for L, and {ALL} are the most")
    shared: dict[str, Any] = {f: getattr(base, f) for f in base.__dataclass_fields__}
    shared["scale"] = SCALE
    says = "all cases with two errors at most"
    few = _tried("Few", says, lambda: Few(**shared))
    yield few
    if few.ends is None or _apart(*few.ends) > 2:
        yield _tried("Walked", "chains of errors", lambda: Walked.of(Near(**shared)))


def _curve(
    base: Near, top: Fraction, at: list[Fraction], noise: Callable[..., Noise]
) -> Iterator[Way]:
    """The form for every p up to `top`."""
    if off := [str(x) for x in at if not 0 < x <= top]:
        raise ValueError(f"{', '.join(off)}: this is not between 0 and {top}")
    shared: dict[str, Any] = {f: getattr(base, f) for f in base.__dataclass_fields__}
    names = {f"{base.name}_at_{x.numerator}_{x.denominator}": x for x in at}
    side = _side(base)
    says = f"for every p up to {top}, from the sum over all 2^{side} patterns of the detectors that count for L"
    if side > ALL:
        yield Way("Curved", says, why=f"{side} detectors count for L, and {ALL} are the most")
        says = f"for every p up to {top}, from all cases with two errors at most"
        # the shares of the errors are multiples of p/parts
        parts = math.lcm(*((x / base.p).denominator for row in base._errors.shares for _, x in row))
        shared |= {"noise": noise(p=top), "p": top, "unit": parts * top.denominator}
        yield _tried("Ranged", says, lambda: Ranged(**shared, published=names, parts=parts))
        return
    yield _tried("Curved", says, lambda: Curved(**shared, top=top, published=names, terms=7))
