"""One theorem for each distance: the rate of a memory for every ``p`` up to a limit and up to 100000 rounds.

:func:`surface_memory` gives the theorem for the rotated surface code. Its two ends are polynomials in ``p``, and their
coefficients stand in the theorem. A search gets them in three steps, and only the last one is a proof:

1. Lean's kernel adds up all ways from side to side, and prints its numbers (`numbers`).
2. Python takes few coefficients from them, and rounds them to the safe side (`few`, `least`).
3. Lean checks the theorem with these coefficients (`prove`).
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import date
from fractions import Fraction
from functools import cache, cached_property
from math import ceil, prod
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from ..language.reader import RAISED
from ..matching import Edge, Unsupported, matching_graph
from . import _lean as lean
from ._exact import FINE, numbers, rounded
from ._exact import power as _power
from ._exact import shown as _shown
from ._exact import text as _text
from ._exact import times as _times
from ._lean import LeanError, Step, say
from ._others import CLOSE as NEAR
from ._others import DIGITS as TABLES
from ._others import FEES, KEPT, Digits, Others, tables

if TYPE_CHECKING:
    import stim

    from ..certified import CertifiedOneBasis
    from ..summary import Summary

RECORDS = Path(__file__).with_name("curves.json")
LIMIT = Fraction(1, 1000)
MOST_ROUNDS = 100_000
"""The program of the decoder keeps its numbers in 32 bits, and so many rounds fit for each distance up to 15."""
GRAIN = 2**64 + 13
"""The numbers of `Fits` in Lean are multiples of its inverse."""
SHORT = 4
"""The kernel counts the ways that stay in a memory for so many rounds at most. Each further round adds as many ways as start in one layer, and hardly
any way with few errors goes over more layers."""
CLOSE = 1.02
"""The upper end with few coefficients is at most so many times the whole sum, for every p up to the limit."""


class Weights(NamedTuple):
    """The weights of the decoder, and with what the kernel counts for them.

    Attributes:
        says: The weights in words.
        across, side, level, time: What an error weighs that leads from a check to one of another level, from a check to a side,
            to another check of its level, and to the same check of the next round.
        shrink: For each unit of weight, the ways with more errors count so many times: see `Fits` in Lean.
        spare: So much is left of the weight of the other errors in each set of the lower end: `j` in `Meets` in Lean.
    """

    says: str
    across: int
    side: int
    level: int
    time: int
    shrink: Fraction
    spare: int

    @property
    def load(self) -> int:
        """What an error weighs at most."""
        return max(self.across, self.side, self.level, self.time)


WEIGHTS = {
    "uneven": Weights(
        "5 for a step to another level, 6 for one in a level, 4 for one in time or at a side",
        *(5, 4, 6, 4),
        shrink=Fraction(10, 7),
        spare=6,
    ),
    "balanced": Weights(
        "3 for a step to another level or at a side, 2 for every other one",
        *(3, 3, 2, 2),
        shrink=Fraction(2),
        spare=2,
    ),
}
"""Both are for every distance."""


@dataclass(frozen=True)
class RateCurve:
    """Both ends of the logical error rate of one memory, for every ``p`` up to a limit and 1 to 100000 rounds.

    There are lower ends for the same decoder as the upper end, and one for every decoder. `at` takes the largest one. `least` is only
    the one for every decoder.

    The memory is the rotated surface code of this distance in the basis Z, with the noise SD6. That is the circuit
    ``SD6NoiseModel(p).apply(codes.surface_code(d).memory(rounds, basis="Z", common_readout=True))``.

    Attributes:
        distance: The distance of the code.
        limit: The theorem is about every ``p`` up to this one.
        weights: The name of the weights with which the program `matching` decodes, one of `WEIGHTS`.
        coefficients: Of the upper end, ``pʰ · ((r + 1) · (a₀ + a₁ p + …) − (m₀ + m₁ p + …))`` with ``h = (d + 1) / 2``. It is
            about the program `matching` with these weights, and about 1 to 100000 rounds: more do not fit into the 32 bits of its
            numbers for each distance.
        leaving: The second bracket of the upper end, ``m₀, m₁, …``. It stands for the ways that would leave the memory at its first
            or last round.
        short: The second bracket is there from so many rounds on.
        sets: S and M of the lower end for the same program, ``Q · pʰ · (S (r + 1) − M)`` from d rounds on. They count the sets of
            h errors after which every lightest correction has another logical value, and Q is the probability that nothing else
            happens.
        others: More lower ends for the same program, which allow other errors. Each one is for ``p`` up to its own limit.
        window: The lower end for every decoder has one window for so many rounds, and one more layer. For fewer rounds it is 0.
        four, ten: How many flips of probability 4p/15 and 10p/15 must not happen in a window.
        first, second: One window loses ``A = (1 − 4p/15)^four · (1 − 10p/15)^ten · pʰ · (first − second · p)``, for every
            decoder.
        reach: How far the kernel went for the upper end: errors, turns and layers.
        upper, sure, lower: The derivations of the upper end, of the lower one for `matching` and of the one for every decoder, as
            Lean has printed them from the proofs.
        source: ``"record"`` if it comes with the package, or ``"checked now"``.
        seconds: How long Lean needed.
        memory: How much memory it needed, in GB, if this was measured.
        day: The day of the proof.
        lean: The version of Lean.
    """

    distance: int
    limit: Fraction
    weights: str
    coefficients: tuple[Fraction, ...]
    leaving: tuple[Fraction, ...]
    short: int
    sets: tuple[Fraction, Fraction]
    window: int
    four: int
    ten: int
    first: Fraction
    second: Fraction
    reach: tuple[int, int, int]
    upper: tuple[Step, ...] = ()
    sure: tuple[Step, ...] = ()
    lower: tuple[Step, ...] = ()
    others: tuple[Others, ...] = ()
    source: str = "record"
    seconds: float | None = None
    memory: float | None = None
    day: str = ""
    lean: str = ""

    @property
    def errors(self) -> int:
        """The fewest errors that can change the logical value and stay unseen, one half of the distance: h."""
        return (self.distance + 1) // 2

    def _asked(self, p: float | Fraction, rounds: int | None) -> tuple[Fraction, int]:
        p = p if isinstance(p, Fraction) else Fraction(str(p))
        r = self.distance if rounds is None else rounds
        if not 0 <= p <= self.limit:
            raise ValueError(f"the theorem is about p from 0 to {self.limit}, and not about {p}")
        if not 1 <= r <= MOST_ROUNDS:
            raise ValueError(f"the theorem is about 1 to {MOST_ROUNDS} rounds, and not about {r}")
        return p, r

    def at(self, p: float | Fraction, rounds: int | None = None) -> tuple[Fraction, Fraction]:
        """The lower and the upper end for `decoder` at one ``p``.

        The lower one is rounded down after 20 digits, and the upper one is exact.

        Args:
            p: The strength of the noise. A float is the fraction that it stands for, as in ``0.001`` for 1/1000.
            rounds: The rounds of the memory. As many as the distance if it is not given.

        Raises:
            ValueError: If the theorem does not say anything about this ``p`` or this number of rounds.
        """
        p, r = self._asked(p, rounds)
        high = (r + 1) * _upper(self.errors, self.coefficients, p)
        if r >= self.short:
            high -= _upper(self.errors, self.leaving, p)
        first, less = self.sets
        low = self.least(p, r)
        if r >= self.distance:
            quiet = [_times(x, n, FINE, up=False) for x, n in _quiet(self.distance, r, p)]
            low = max(low, prod(quiet) * p**self.errors * (first * (r + 1) - less))
            some = (x.at(self.distance, self.sets, p, r) for x in self.others if p <= x.limit)
            low = max([low, *some])
        return low, min(high, Fraction(1))

    __call__ = at

    def least(self, p: float | Fraction, rounds: int | None = None) -> Fraction:
        """The lower end for every decoder that reads the Z checks, also for one that nobody has written yet. As in `at`."""
        p, r = self._asked(p, rounds)
        one = _least(self.errors, self.four, self.ten, self.first, self.second, p)
        if one <= 0:
            return Fraction(0)
        unit = Fraction(1, 10 ** (20 + len(str(int(1 / one)))))
        rest = _times(1 - 2 * one, (r + 1) // (self.window + 1), unit, up=True)
        return max((1 - rest) / 2, Fraction(0))

    @property
    def _formulas(self) -> Formulas:
        ph = _power("p", self.errors)
        in_, out = (
            " + ".join(_shown(a) + f" {_power('p', i)}" * (i > 0) for i, a in enumerate(some))
            for some in (self.coefficients, self.leaving)
        )
        first, less = map(_shown, self.sets)
        return Formulas(
            high=f"{ph} · ((r + 1) · ({in_}) − [r ≥ {self.short}] · ({out}))",
            sure=f"Q · {ph} · ({first} (r + 1) − {less})",
            quiet=" · ".join(_quiet_text(self.distance)),
            low=f"½ (1 − (1 − 2A)^⌊(r + 1)/{self.window + 1}⌋)",
            one=f"(1 − 4p/15){_power('', self.four) or '¹'} · (1 − 10p/15){_power('', self.ten) or '¹'} · {ph} · "
            f"({_shown(self.first)} − {_shown(self.second)} p)",
        )

    @property
    def says(self) -> str:
        """The theorem as text."""
        return str(self)

    def __str__(self) -> str:
        of = self._formulas
        how = (
            f"○ proof recorded (Lean {self.lean}, {self.day}), not checked here"
            if self.source == "record"
            else f"✓ proved, checked by Lean now ({self.seconds:.0f} s)"
        )
        d = self.distance
        more = [
            f"      {{ ℙ[ c = ⊥ ∨ c ≠ L(T) ] ≥ {x.formula(d, self.sets)} }}     for r ≥ {d} and p ≤ {x.limit}\n"
            f"      F = {x.quiet(d)}"
            for x in self.others
        ]
        return "\n".join(
            [
                f"theorem SurfaceMemory({d})   for every p ≤ {self.limit}",
                f"  {{ |0̄⟩ }}  Memory({d}, r) ∥ SD6(p) ;  c ← matching(s)     for 1 ≤ r ≤ {MOST_ROUNDS}",
                f"      {{ ℙ[ c ≠ ⊥ ∧ c ≠ L(T) ] ≤ {of.high} }}",
                f"      {{ ℙ[ c = ⊥ ∨ c ≠ L(T) ] ≥ {of.sure} }}     for r ≥ {d}",
                f"      Q = {of.quiet}",
                *more,
                f"  {{ |0̄⟩ }}  Memory({d}, r) ∥ SD6(p) ;  c ← D(s)     for every r ≥ 1 and every decoder D",
                f"      {{ ℙ[ c = ⊥ ∨ c ≠ L(T) ] ≥ {of.low} }}",
                f"      A = {of.one}",
                f"  {how}",
                "  T: the errors.  s: the checks that they flip.  L(T) = 1 if they flip Z̄, and 0 if not.",
                f"  [r ≥ {self.short}] = 1 from {self.short} rounds on, and 0 for fewer.",
                f"  matching: a lightest set of errors, with the weights {WEIGHTS[self.weights].says}.",
            ]
        )

    __repr__ = __str__

    def derivation(self) -> str:
        """The derivations of all ends, as Lean has printed them from its proofs."""
        lines = []
        for title, steps in (
            ("The upper end, for the program matching", self.upper),
            ("The lower end, for the program matching", self.sure),
            *(
                (
                    f"The lower end with other errors, for the program matching and p ≤ {x.limit}",
                    x.steps,
                )
                for x in self.others
            ),
            ("The lower end, for every decoder", self.lower),
        ):
            lines += [title]
            for i, s in enumerate(steps):
                lines.append(f"  {i or '':2} {s.rule:9} {s.formula}")
                of = "from " + ", ".join(map(str, s.uses)) if s.uses else ""
                if why := "; ".join(filter(None, (of, s.because))):
                    lines.append(f"  {'':12}   {why}")
            if steps is self.sure:
                lines += [f"  {x}" for x in _sets_text(self)]
            if any(steps is x.steps for x in self.others):
                lines += [f"  {x}" for x in OTHERS_TEXT]
        return "\n".join(lines)

    def decoder(self, model: stim.DetectorErrorModel) -> CertifiedOneBasis:
        """The decoder of the theorem: the program `matching` with these weights.

        ::

            circuit = SD6NoiseModel(1e-3).apply(codes.surface_code(3).memory(3, basis="Z", common_readout=True))
            logical_error_rate(circuit, decoder=surface_memory(3).decoder)

        Raises:
            Unsupported: If this is not a circuit of the memory of this distance.
        """
        from ..certified import CertifiedOneBasis

        return CertifiedOneBasis(model, edges=_weighted(self, model))

    @cached_property
    def text(self) -> str:
        """The theorem and its proof in Lean. `check` gives this to Lean."""
        return _theorem(self)

    def text_of(self, other: Others) -> str:
        """The same for one of the ends in `others`. Most of it are tables, which are made anew each time."""
        return _theorem_others(self, other)

    def check(self, tell: Callable[[str], None] = say) -> RateCurve:
        """Has Lean prove it again, and gives the theorem that says so.

        This needs Lean and the compiled rules: ``scalerqec lean --build rates``. It takes from some seconds to some minutes, and
        most of it is for the ends in `others`.

        Raises:
            LeanError: If Lean is not here, or if it refuses the proof.
        """
        lean.library(tell)
        return prove(self)

    def summary(self, rounds: int | None = None) -> Summary:
        """The picture of both ends, for one number of rounds. More rates can be added to it."""
        from ..summary import Summary

        r = self.distance if rounds is None else rounds
        picture = Summary(f"Surface code of distance {self.distance}, {r} rounds, noise SD6")
        return picture.proved(
            f"d = {self.distance}",
            lambda p: self.at(p, rounds=r),
            upto=float(self.limit),
            says=str(self),
        )

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


class Formulas(NamedTuple):
    """The upper end, the lower end for `matching` with its Q, and the lower end for every decoder with its A."""

    high: str
    sure: str
    quiet: str
    low: str
    one: str


def _quiet(d: int, r: int, p: Fraction) -> list[tuple[Fraction, int]]:
    """The factors of `calm` in Lean, and how often each one is there: how likely it is at least that nothing else happens."""
    return [
        (1 - (8 * p / 15) ** 2, 4 * d * (d - 1) * r),
        (1 - p, (d * d - 1) * r),
        (1 - 2 * p / 5, 2 * d * d),
        (1 - 4 * p / 15, (d - 1) * (11 * d - 1) * r),
        (1 - 2 * p / 3, (d * d + 6 * d - 2) * r + d * d),
    ]


def _quiet_text(d: int) -> list[str]:
    def often(n: int, more: int = 0) -> str:
        return f"{n}r".translate(RAISED_R) + (f"⁺{more}".translate(RAISED) if more else "")

    return [
        f"(1 − (8p/15)²){often(4 * d * (d - 1))}",
        f"(1 − p){often(d * d - 1)}",
        _power("(1 − 2p/5)", 2 * d * d),
        f"(1 − 4p/15){often((d - 1) * (11 * d - 1))}",
        f"(1 − 2p/3){often(d * d + 6 * d - 2, d * d)}",
    ]


RAISED_R: dict[int, str | int | None] = {**RAISED, ord("r"): "ʳ"}


def _sets_text(c: RateCurve) -> list[str]:
    """What stands for the sets in the lower end for `matching`."""
    return [
        f"𝓔: sets E of {c.errors} errors, no two of them over the same level. For each one, every lightest C with ∂C = ∂E has L(C) ≠ L(E).",
        "p(e): the probability 4p/15 or 10p/15 of the error e.  quiet: no other error happens, and ℙ[quiet] ≥ Q.",
    ]


def _weighted(
    c: RateCurve, model: stim.DetectorErrorModel, check: Callable[[int], object] | None = None
) -> list[Edge]:
    """The matching graph of the Z checks with the weights of the theorem."""
    of = WEIGHTS[c.weights]
    return [
        Edge(getattr(of, kind), e.detectors, e.observables)
        for kind, e in kinds(c.distance, model, check)
    ]


def kinds(
    distance: int, model: stim.DetectorErrorModel, check: Callable[[int], object] | None = None
) -> list[tuple[str, Edge]]:
    """The matching graph of the Z checks, and for each edge its kind, a name in `Weights`. Its weight is the whole number that PyMatching uses.

    Level l is l steps away from the side at which Z̄ is flipped. ``check`` says from which check of the code a detector is. If it is not given,
    their coordinates say it.
    """
    edges = matching_graph(model)
    beside: dict[int, set[int]] = {}
    level = {e.detectors[0]: 1 for e in edges if len(e.detectors) == 1 and e.observables}
    for e in edges:
        for u in e.detectors:
            beside.setdefault(u, set()).update(e.detectors)
    todo = deque(level)
    while todo:
        u = todo.popleft()
        for v in beside[u]:
            if v not in level:
                level[v] = level[u] + 1
                todo.append(v)
    if set(level.values()) != {*range(1, distance)}:
        raise Unsupported(
            f"the theorem is about the memory of a surface code with distance {distance}, and not about this circuit"
        )
    if check is None:
        at = model.get_detector_coordinates()
        place: dict[int, object] = {v: x[:1] for v, x in at.items()}
    else:
        place = {v: check(v) for v in range(model.num_detectors)}

    def kind(ends: tuple[int, ...]) -> str:
        if len(ends) == 1:
            return "side"
        u, v = ends
        if level[u] != level[v]:
            return "across"
        return "time" if place[u] == place[v] else "level"

    return [(kind(e.detectors), e) for e in edges if e.detectors[0] in level]


def _upper(h: int, coefficients: Iterable[Fraction], p: Fraction) -> Fraction:
    return p**h * sum((a * p**i for i, a in enumerate(coefficients)), Fraction(0))


def _least(h: int, four: int, ten: int, first: Fraction, second: Fraction, p: Fraction) -> Fraction:
    quiet = [(1 - 4 * p / 15, four), (1 - 10 * p / 15, ten)]
    a, b = (_times(x, n, FINE, up=False) for x, n in quiet)
    return a * b * p**h * (first - second * p)


def surface_memory(
    distance: int,
    *,
    weights: str = "uneven",
    limit: float | Fraction | None = None,
    check: bool = False,
) -> RateCurve:
    """Both ends of the logical error rate of a surface code memory, for every ``p`` up to 1/1000 and 1 to 100000 rounds.

    ::

        from scalerqec.certify import surface_memory

        curve = surface_memory(7)
        print(curve)                          # the theorem
        low, high = curve.at(1e-5, rounds=7)  # both ends as fractions

    Args:
        distance: An odd number from 3 on. For the distances in the records of the package the theorem is there at once.
        weights: With what weights the decoder looks for a lightest set of errors: ``"uneven"``, which has the lower error rate, or
            ``"balanced"``, for which both ends are closer together. `RateCurve.decoder` is this decoder.
        limit: The largest ``p``. Without it, 1/1000.
        check: Lean proves it now. A distance that is not in the records needs this, and much memory: 5 GB for 13.

    Raises:
        KeyError: If the records have no such theorem, and ``check`` is not set.
        LeanError: If Lean is not here, or if it refuses the proof.
    """
    if distance < 3 or distance % 2 == 0:
        raise ValueError(f"the theorem is about odd distances from 3 on, and not about {distance}")
    if weights not in WEIGHTS:
        raise ValueError(f"weights is one of {', '.join(map(repr, WEIGHTS))}, and not {weights!r}")
    most = None if limit is None else Fraction(str(limit))
    found = _records().get((distance, weights))
    if found and (most is None or most <= found.limit):
        return found.check() if check else found
    if not check:
        known = ", ".join(str(d) for d, w in _records() if w == weights)
        raise KeyError(
            f"no theorem for distance {distance} up to p = {most or LIMIT}: the records have the distances {known} up to "
            f"p = {LIMIT}. With check=True, Lean looks for this one, and every_surface_memory() is about every distance"
        )
    lean.library()
    return prove(search(distance, most or LIMIT, weights))


@cache
def _records() -> dict[tuple[int, str], RateCurve]:
    if not RECORDS.exists():
        return {}
    data = json.loads(RECORDS.read_text(encoding="utf-8"))
    return {
        (int(d), w): read(int(d), w, one, data["lean"])
        for w, some in data["surface_memory"].items()
        for d, one in some.items()
    }


def read(distance: int, weights: str, one: Mapping[str, Any], version: str) -> RateCurve:
    """A theorem from its record."""
    own, low = one["matching"], one["every decoder"]
    return RateCurve(
        distance=distance,
        limit=Fraction(one["limit"]),
        weights=weights,
        coefficients=tuple(map(Fraction, own["coefficients"])),
        leaving=tuple(map(Fraction, own["leaving"])),
        short=own["short"],
        sets=(Fraction(own["sets"][0]), Fraction(own["sets"][1])),
        window=low["window"],
        four=low["four"],
        ten=low["ten"],
        first=Fraction(low["first"]),
        second=Fraction(low["second"]),
        reach=tuple(own["reach"]),
        upper=tuple(map(Step.read, own["upper"])),
        sure=tuple(map(Step.read, own["lower"])),
        lower=tuple(map(Step.read, low["lower"])),
        others=tuple(
            Others(
                limit=Fraction(x["limit"]),
                near=x["near"],
                ways=Fraction(x["ways"]),
                spoiled=Fraction(x["spoiled"]),
                lost=Fraction(x["lost"]),
                digits=Digits(**x["digits"]),
                pieces=tuple((n, m) for n, m in x.get("pieces", ())),
                steps=tuple(map(Step.read, x["lower"])),
                seconds=x["seconds"],
                memory=x["memory"],
                day=x["day"],
                lean=version,
            )
            for x in own.get("with other errors", ())
        ),
        seconds=one["seconds"],
        memory=one.get("memory"),
        day=one["day"],
        lean=version,
    )


def written(curve: RateCurve) -> dict[str, Any]:
    """The record of a theorem: what `read` needs, and nothing that Lean can make again."""
    return {
        "limit": str(curve.limit),
        "matching": {
            "coefficients": [str(a) for a in curve.coefficients],
            "leaving": [str(a) for a in curve.leaving],
            "short": curve.short,
            "sets": [str(a) for a in curve.sets],
            "reach": [*curve.reach],
            "upper": [s.texts() for s in curve.upper],
            "lower": [s.texts() for s in curve.sure],
            "with other errors": [
                {
                    "limit": str(x.limit),
                    "near": x.near,
                    "ways": str(x.ways),
                    "spoiled": str(x.spoiled),
                    "lost": str(x.lost),
                    "digits": x.digits._asdict(),
                    "pieces": [[*piece] for piece in x.pieces],
                    "lower": [s.texts() for s in x.steps],
                    "seconds": x.seconds,
                    "memory": x.memory,
                    "day": x.day,
                }
                for x in curve.others
            ],
        },
        "every decoder": {
            "window": curve.window,
            "four": curve.four,
            "ten": curve.ten,
            "first": str(curve.first),
            "second": str(curve.second),
            "lower": [s.texts() for s in curve.lower],
        },
        "seconds": curve.seconds,
        "memory": curve.memory,
        "day": curve.day,
    }


# the theorem in Lean


def _reach(reach: tuple[int, int, int], of: Weights) -> str:
    errors, turns, layers = reach
    num, den = of.shrink.denominator, of.shrink.numerator
    return f"{{ num := {num}, den := {den}, errors := {errors}, turns := {turns}, layers := {layers} }}"


HEAD = """import LerProof.EveryCertain
import LerProof.EveryShort
import LerProof.ShowDerivation
open LerProof DecoderProof Memory Ways
set_option maxRecDepth 100000
"""


def _listed(some: Iterable[Fraction]) -> str:
    return "[" + ", ".join(map(_text, some)) + "]"


def _counted(c: RateCurve) -> str:
    """The count of all ways from side to side."""
    of, d = WEIGHTS[c.weights], c.distance
    shrink = f"(({of.shrink.numerator} / {of.shrink.denominator}) ^ {of.load})"
    curve = f"(Curve {c.reach[0]} {c.errors} {shrink} ({_text(c.limit)}) {_listed(c.coefficients)})"
    return f"theorem counted : Counted {c.weights} {d} {_reach(c.reach, of)} {curve} = true := by decide +kernel\n"


def _meets(c: RateCurve) -> str:
    """The count of the sets that every lightest correction misses."""
    d, spare = c.distance, WEIGHTS[c.weights].spare
    count, less = map(_text, c.sets)
    return f"theorem meets : Meets {c.weights} {d} {d - 1} {spare} ({count}) ({less}) = true := by decide +kernel\n"


def _memory(d: int) -> str:
    """The memory with its noise."""
    return f"((memory {d} r a b).withNoise (memory_proper (by decide) (by omega) hr pos small))"


def _matching(c: RateCurve) -> str:
    d = c.distance
    return f"(matching (heavy {c.weights} {d} r).graph (net {d} r).n (2 ^ 24) propose)"


def _theorem(c: RateCurve) -> str:
    d, h, p0, of, w = c.distance, c.errors, f"({_text(c.limit)})", WEIGHTS[c.weights], c.weights
    both, few_ = (c.coefficients, c.leaving), h - 1 + len(c.leaving)
    listed, leaving = map(_listed, both)
    terms, out = (
        " + ".join(
            _text(a) + ("" if i == 0 else " * p" if i == 1 else f" * p ^ {i}")
            for i, a in enumerate(some)
        )
        for some in both
    )
    given = f"(r a b : Nat) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) (low : (a : Rat) / b ≤ {_text(c.limit)})"
    most = f"(most : r ≤ {MOST_ROUNDS})"
    noise, decoder = _memory(d), _matching(c)
    window, first, second = c.window, _text(c.first), _text(c.second)
    count, less = map(_text, c.sets)
    quiet = " * ".join(
        f"(1 - {x}) ^ {n}"
        for x, n in (
            ("(8 * p / 15) ^ 2", f"({4 * d * (d - 1)} * r)"),
            ("p", f"({d * d - 1} * r)"),
            ("2 * p / 5", 2 * d * d),
        )
    )
    flips = f"((1 - 4 * p / 15) ^ ({(d - 1) * (11 * d - 1)} * r) * (1 - 2 * p / 3) ^ ({d * d + 6 * d - 2} * r + {d * d}))"
    return (
        f"""{HEAD}
{_counted(c)}
theorem left : Counted {w} {d} {_reach((few_, *c.reach[1:]), of)} (fun N _ _ => Fewer {w} {d} {c.short} {few_} {leaving} N) = true := by decide +kernel

{_meets(c)}
theorem windowed : Windowed {d} {window} (Least {d} {c.four} {c.ten} ({first}) ({second}) {p0}) = true := by decide +kernel

theorem upper_derived {given} {most} (propose : Nat → List Nat) :
    Derives {decoder} {noise} {noise}.otherAnswer .le ((a / b) ^ {h} * ((r + 1) * poly {listed} (a / b) - if {c.short} ≤ r then poly {leaving} (a / b) else 0)) :=
  memory_curve_inside counted left r a b (2 ^ 24) (by decide) (by decide) hr pos small (by decide +kernel) low (by omega) propose

theorem sure_derived {given} {most} (long : {d} ≤ r) (propose : Nat → List Nat) :
    Derives {decoder} {noise} {noise}.noneOrOther .ge (calm {d} r (a / b) * ((a / b) ^ {h} * (({count}) * (r + 1) - {less}))) :=
  memory_meets meets r a b (2 ^ 24) (by decide) (by decide) long pos (quarter pos low (by decide +kernel)) (by omega) propose

theorem lower_derived {given} (D : Nat → Option Nat) :
    Derives D {noise} {noise}.noneOrOther .ge ((1 - (1 - 2 * least {h} {c.four} {c.ten} ({first}) ({second}) (a / b)) ^ ((r + 1) / {window + 1})) / 2) :=
  memory_curve_least windowed r a b (by decide) (by decide) hr pos small (by decide +kernel) low D

/-- The rotated surface code of distance {d}, `r` rounds, the noise SD6 with `p = a / b`, decoded by `matching`. -/
theorem upper {given} {most} (propose : Nat → List Nat) : let p : Rat := a / b
    {noise}.risk {decoder} {noise}.otherAnswer ≤
      p ^ {h} * ((r + 1) * ({terms}) - if {c.short} ≤ r then {out} else 0) := by
  intro p
  have e : {terms} = poly {listed} p := by simp only [poly]; grind
  have e' : {out} = poly {leaving} p := by simp only [poly]; grind
  rw [e, e']; exact (upper_derived r a b hr pos small low most propose).sound

/-- The same memory and decoder, from {d} rounds on. -/
theorem sure {given} {most} (long : {d} ≤ r) (propose : Nat → List Nat) : let p : Rat := a / b
    {noise}.risk {decoder} {noise}.noneOrOther ≥
      {quiet} * {flips} * (p ^ {h} * (({count}) * (r + 1) - {less})) :=
  (sure_derived r a b hr pos small low most long propose).sound

/-- The same memory with every decoder. -/
theorem lower {given} (D : Nat → Option Nat) :
    let p : Rat := a / b; let A := (1 - 4 * p / 15) ^ {c.four} * (1 - 10 * p / 15) ^ {c.ten} * (p ^ {h} * ({first} - {second} * p))
    {noise}.risk D {noise}.noneOrOther ≥ (1 - (1 - 2 * A) ^ ((r + 1) / {window + 1})) / 2 :=
  (lower_derived r a b hr pos small low D).sound

"""
        + "".join(f"#print axioms {x}\n" for x in ENDS)
        + "".join(f'show_derivation {x}_derived "{x}.txt"\n' for x in ENDS)
    )


ENDS = ("upper", "sure", "lower")
"""The three theorems of the file."""


def _theorem_others(c: RateCurve, x: Others) -> str:
    """The text for one of the ends that allow other errors."""
    d, h, w, spare = c.distance, c.errors, c.weights, WEIGHTS[c.weights].spare
    count, less, p0 = _text(c.sets[0]), _text(c.sets[1]), _text(x.limit)
    ways, spoiled, lost = map(_text, (x.ways, x.spoiled, x.lost))
    # the largest whole numbers that `Fair` allows, and not those that the kernel found: the tables can differ a little from machine to machine
    pieces = x.pieces or [(x.spoiled * x.limit * 2**KEPT * 15**h // 1, x.lost * 15**h // 1)]
    most = [sum(column) for column in zip(*pieces, strict=True)]
    parts, sets = len(pieces), f"uneven {d} (({d} + 1) / 2) {spare} {KEPT}"
    words = "\n".join(
        f"theorem words_{q} : store.words {sets} {parts} {q} {n} {m} = true := by decide +kernel\n"
        for q, (n, m) in enumerate(pieces)
    )
    every = "".join(f" |>.next words_{q}" for q in range(parts))
    table = f"uneven {d} {FEES} {NEAR}"
    noise, decoder = _memory(d), _matching(c)
    given = f"(r a b : Nat) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) (low : (a : Rat) / b ≤ {p0}) (most : r ≤ {MOST_ROUNDS}) (long : {d} ≤ r) (propose : Nat → List Nat)"
    return f"""import LerProof.EveryOthers
{HEAD}
{tables(d, x.limit, x.digits)}
{_counted(c)}
{_meets(c)}
theorem ready : store.Ready {table} := by decide +kernel

theorem spans : store.mid.spans uneven ({d} - 2) {FEES} {NEAR} (store.mid.frame.cut + store.mid.frame.low - 13) store.n store.mids = true := by decide +kernel

theorem shores : store.side.shores uneven {d} {FEES} store.bank {NEAR} (store.side.frame.cut + store.side.frame.low - 13) store.n store.shores = true := by decide +kernel

theorem moved : store.moved uneven {d} = true := by decide +kernel

theorem plain : uneven.Plain {d} (({d} + 1) / 2) {spare} 4 := by decide +kernel

theorem near : (sd6Tube uneven {d} {NEAR}).run (fun M => Nat.ble M {x.near}) = true := by decide +kernel

{words}
theorem words : store.Upto {sets} {parts} {parts} {most[0]} {most[1]} :=
  Store.upto_zero (by decide){every}

theorem fair : Fair uneven store {FEES} {d} {d - 1} {NEAR} {KEPT} {most[0]} {most[1]} ({count}) ({less}) ({p0}) ({_text(c.limit)}) {_listed(c.coefficients)} ({ways}) ({spoiled}) ({lost}) := by decide +kernel

theorem others_derived {given} :
    Derives {decoder} {noise} {noise}.noneOrOther .ge
      (hush {d} r {h} {x.near} (a / b) * ((a / b) ^ {h} * ((1 - ({ways}) * (r + 1) * (a / b)) * (({count}) * (r + 1) - {less}) - (r + 1) * (({spoiled}) * (a / b) + {lost})))) :=
  memory_others (W := {w}) meets counted ready ⟨spans, shores, moved⟩ plain near words fair r a b (2 ^ 24) (by decide) (by decide) (by omega) pos (quarter pos low (by decide +kernel)) low (by omega) propose

/-- The rotated surface code of distance {d}, `r` rounds with {d} ≤ r, the noise SD6 with `p = a / b`, decoded by `matching`. -/
theorem others {given} : let p : Rat := a / b
    {noise}.risk {decoder} {noise}.noneOrOther ≥
      (1 - (8 * p / 15) ^ 2) ^ ({4 * d * (d - 1)} * r) * (1 - 2 * p ^ 2 / 3) ^ {2 * d * d} * (1 - p / (15 - 58 * p)) ^ {x.near} * (1 - 58 * p / 15) ^ {h} *
        (p ^ {h} * ((1 - ({ways}) * (r + 1) * p) * (({count}) * (r + 1) - {less}) - (r + 1) * (({spoiled}) * p + {lost}))) :=
  (others_derived r a b hr pos small low most long propose).sound

#print axioms others
show_derivation others_derived "others.txt"
"""


OTHERS_TEXT = [
    "𝓔: sets E of h errors, no two of them over the same level. For each one, every lightest C with ∂C = ∂E has L(C) ≠ L(E).",
    "F: for each E ∈ 𝓔, ℙ[no other error is close to the curve of E] ≥ F.",
    "(r + 1) · (… p + …) · pʰ ≥ Σ E ∈ 𝓔, Π e ∈ E, p(e) · ℙ[an arc of other errors is as good as its part of the curve].",
    "… (r + 1) p ≥ ℙ[other errors are a way from side to side].",
]


def _inside(text: str, c: RateCurve, end: Others | None = None) -> str:
    """A formula that Lean has printed, with the names of the theorem for the graph, the events and the two ends."""
    text = re.sub(r"\s+", " ", text)
    graph = r"\(let __src := net \d+ r; \{[^{}]*\}\)\.graph"
    noisy = r"\(\(memory \d+ r a b\)\.withNoise ⋯\)"
    run = rf"\({noisy}\.(?:seen|flips) T\)"
    other = "∃ C, ∂C = s ∧ C is lightest ∧ L(C) ≠ L(T)"
    text = re.sub(rf"Ambiguous {graph} 0 {run} {run}", other, text)
    text = re.sub(
        rf"DecoderProof\.IR\.Decoder\.mk \{{ c = none ∨ ∃ x, {graph}\.Best s x ∧ c = some \({graph}\.observables x\) \}}",
        "c ← matching(s) { c = ⊥ ∨ ∃ C, ∂C = s ∧ C is lightest ∧ c = L(C) }",
        text,
    )
    # the errors in pairs are other letters for the same errors
    text = re.sub(r"c ≠ some \(\{ Error := Nat,.*?\}\.flips T\)", "c = ⊥ ∨ c ≠ L(T)", text)
    text = text.replace("↑a / ↑b", "p").replace("(↑r + 1)", "(r + 1)").replace("(p)", "p")
    d, h = c.distance, c.errors
    # the sets of the lower end for `matching`: see `_sets_text`
    within = rf"Within {c.weights} {d} \(\({d} \+ 1\) / 2\) \d+ none 0"
    seen = rf"\(2 \^ \(net {d} r\)\.n \* {noisy}\.flips T \+ {noisy}\.seen T\)"
    like = rf"Like {d} r \(fun x => {within} x\) {seen}"
    text = re.sub(
        rf"Differs {c.weights} {d} r {seen}", "∀ C, ∂C = s ∧ C is lightest → L(C) ≠ L(T)", text
    )
    text = re.sub(rf"\(fun T => {like}\) T|{like}", "∃ E ∈ 𝓔, ∂E = s ∧ L(E) = L(T)", text)
    text = re.sub(
        rf"still {d} r p \* overSets \(p / 15\) \(floors \(flipsFrom {d} 0 r\) 0 {d}\) fun T => "
        rf"ind \((?:\(fun x => {within} x\)|{within}) T\)",
        "ℙ[quiet] · Σ E ∈ 𝓔, Π e ∈ E, p(e)",
        text,
    )
    text = text.replace(f"({d} + 1) / 2", str(h)).replace(f"({h})", str(h))
    text = text.replace(f"({c.window} + 1)", str(c.window + 1))
    high, sure, _, low, _ = c._formulas
    listed, leaving = (", ".join(map(_text, some)) for some in (c.coefficients, c.leaving))
    text = text.replace(
        f"p ^ {h} * ((r + 1) * poly [{listed}] p - if {c.short} ≤ r then poly [{leaving}] p else 0)",
        high,
    )
    count, less = map(_text, c.sets)
    if end:
        ways, spoiled, lost = map(_text, (end.ways, end.spoiled, end.lost))
        text = text.replace(
            f"hush {d} r {h} {end.near} p * (p ^ {h} * ((1 - {ways} * (r + 1) * p) * ({count} * (r + 1) - {less}) - (r + 1) * ({spoiled} * p + {lost})))",
            end.formula(d, c.sets),
        )
    text = text.replace(f"calm {d} r p * (p ^ {h} * ({count} * (r + 1) - {less}))", sure)
    first, second = (
        _text(x) if x.denominator == 1 else f"({_text(x)})" for x in (c.first, c.second)
    )
    one = f"least {h} {c.four} {c.ten} {first} {second} p"
    return text.replace(f"(1 - (1 - 2 * {one}) ^ ((r + 1) / {c.window + 1})) / 2", low)


def _proved(
    curve: RateCurve,
    text: str,
    names: Iterable[str],
    folder: Path | None,
    other: Others | None = None,
) -> tuple[dict[str, tuple[Step, ...]], float]:
    """Has Lean check a file: the derivation of each theorem in it, and how long that took."""
    at = folder or Path(tempfile.mkdtemp(prefix="scalerqec-"))
    seconds = 0.0
    try:
        files = _apart(text) if other and other.digits.parts > 1 else {"Curve": text}
        for module, own in files.items():
            (at / f"{module}.lean").write_text(own, encoding="utf-8", newline="\n")
            said = lean.compile_file(at, module, memory=16_000)
            seconds += said.seconds
        for name in names:
            used = lean.axioms_of(said.messages, name)
            if not used <= lean.AXIOMS:
                raise LeanError(f"the proof uses other axioms: {sorted(used - lean.AXIOMS)}")
        found = {
            name: tuple(_steps((at / f"{name}.txt").read_text(encoding="utf-8"), curve, other))
            for name in names
        }
    finally:
        if folder is None:
            shutil.rmtree(at, ignore_errors=True)
    return found, round(seconds, 1)


LARGE = re.compile(r"theorem (counted|spans|near|words_\d+) .*:= by decide \+kernel\n")
"""The theorems for which the kernel has the most to calculate."""


def _apart(text: str) -> dict[str, str]:
    """The same theorems in several files. Lean gives the memory for one of them back before it begins with the next one."""
    head, rest = text.split("\ntheorem ", 1)
    rest = "theorem " + rest
    lines = head.splitlines()
    first = next(i for i, line in enumerate(lines) if not line.startswith("import "))
    opened = next(i for i, line in enumerate(lines) if line.startswith("set_option ")) + 1
    imports, opens = lines[:first], "\n".join(lines[first:opened]) + "\n"
    files = {"Tables": head + "\n"}
    for x in LARGE.finditer(rest):
        files[f"Check_{x[1]}"] = f"import Tables\n{opens}{x[0]}"
    every = "\n".join([*imports, *(f"import {module}" for module in files)]) + "\n"
    return {**files, "Curve": every + opens + LARGE.sub("", rest)}


def _today() -> tuple[str, str]:
    """The day, and Lean's version."""
    return date.today().isoformat(), lean._version().rpartition(":v")[2]


def prove(curve: RateCurve, folder: Path | None = None) -> RateCurve:
    """Has Lean check the theorem, and then each of the ends in `RateCurve.others`.

    Args:
        curve: What `search` or a record says.
        folder: Where the text and the compiled proof go. Without it, both are deleted afterwards: they can be made
            again at any time.

    Raises:
        LeanError: If Lean refuses it, or if the proof uses other axioms than those of Lean's logic.
    """
    ends, seconds = _proved(curve, curve.text, ENDS, folder)
    day, version = _today()
    found = replace(
        curve,
        **ends,  # type: ignore[arg-type]
        source="checked now",
        seconds=seconds,
        day=day,
        lean=version,
    )
    return replace(found, others=tuple(prove_other(found, x, folder) for x in curve.others))


def prove_other(curve: RateCurve, other: Others, folder: Path | None = None) -> Others:
    """Has Lean check one of the ends that allow other errors. As `prove`."""
    ends, seconds = _proved(curve, curve.text_of(other), ("others",), folder, other)
    day, version = _today()
    return replace(other, steps=ends["others"], seconds=seconds, day=day, lean=version)


def _steps(rows: str, curve: RateCurve, other: Others | None = None) -> Iterable[Step]:
    """The lines of a derivation. A formula can have line breaks, but a row has always three tabs."""
    parts = re.findall(r"([^\t]*)\t([^\t]*)\t([^\t]*)\t([\d ]*)(?:\n|$)", rows)
    for rule, formula, because, uses in parts:
        yield Step(rule, _inside(formula, curve, other), because, tuple(map(int, uses.split())))


# the search: it finds what to prove, and proves nothing


def _left(count: list[int], rate: int, start: int, more: Fraction, p: Fraction, n: int) -> Fraction:
    """All ways with more than ``n`` errors: `left` in Lean. The ways with more than all in ``count`` are a geometric series."""
    q, known = p / 15, len(count)
    fade = q * more * rate
    if fade >= 1:
        raise ValueError(f"the sum over all numbers of errors has no end at p = {p}")
    tail = q * more * Fraction(start, GRAIN**3) * fade**known / (1 - fade)
    return sum((q ** (j + 1) * count[j] for j in range(n, known)), tail)


def few(
    h: int, count: list[int], rate: int, start: int, more: Fraction, limit: Fraction
) -> tuple[Fraction, ...]:
    """As few coefficients as possible that stay close to the whole sum. The last one stands for all ways with more errors."""
    grid = [limit * Fraction(k, 20) for k in range(1, 21)]
    whole = [_left(count, rate, start, more, p, 0) for p in grid]
    for terms in range(1, len(count) - h + 2):
        first = [Fraction(count[h - 1 + i], 15 ** (h + i)) for i in range(terms - 1)]
        rest = _left(count, rate, start, more, limit, h + terms - 2) / limit ** (h + terms - 1)
        found = tuple(rounded(a, up=True) for a in [*first, rest])
        if all(_upper(h, found, p) <= CLOSE * w for p, w in zip(grid, whole, strict=True)):
            return found
    raise ValueError(f"no few coefficients are close to the sum with {len(count)} numbers")


def leave(
    d: int, weights: str, count: list[int], limit: Fraction, rounds: int
) -> tuple[Fraction, ...]:
    """The second bracket of the upper end: the ways that begin in the memory and do not stay in it, in a memory with so many rounds."""
    h, top = (d + 1) // 2, WEIGHTS[weights].load
    most = h + 2
    room = 2 ** (((rounds + 1) * count[most - 1]).bit_length() + 1) + 11400714819323198485
    (stay,) = numbers(f"spins {weights} {d} {rounds} {most} {room} {most * top}")
    out = [
        rounded(Fraction((rounds + 1) * count[n] - stay[n], 15 ** (n + 1)), up=False)
        for n in range(h - 1, most)
    ]
    while len(out) > 1 and out[-1] * limit ** (len(out) - 1) * 200 < out[0]:
        out.pop()
    return tuple(out)


def search(
    distance: int,
    limit: Fraction = LIMIT,
    weights: str = "uneven",
    tell: Callable[[str], None] = say,
) -> RateCurve:
    """Looks for a theorem that `prove` can check."""
    d, h, of, start_time = distance, (distance + 1) // 2, WEIGHTS[weights], time.time()
    windows = [s for s in range(d, 0, -1) if (d + 1) % (s + 1) == 0]
    window = next((s for s in windows if s <= max(1, 45 // d)), 1)
    first, second, four, ten = numbers(f"Windowed {d} {window}")
    reach = (max(12, 2 * d + 6), 12 if d < 7 else 24, 12)
    count, rate, start = numbers(f"Counted {weights} {d} {_reach(reach, of)}")
    # all sets that every lightest correction misses, for d - 1 rounds and for one more: each round after them adds as many
    fewer, more = (
        Fraction(numbers(f"certain {weights} {d} {s} {of.spare} {h}")[0], 15**h) for s in (d - 1, d)
    )
    each = rounded(more - fewer, up=False)
    short = min(d, SHORT)
    tell(f"distance {d}: the sums were found in {time.time() - start_time:.0f} s")
    return RateCurve(
        distance=d,
        limit=limit,
        weights=weights,
        coefficients=few(h, count, rate, start, of.shrink**of.load, limit),
        leaving=leave(d, weights, count, limit, short),
        short=short,
        sets=(each, rounded((d + 1) * each - more, up=True)),
        window=window,
        four=four,
        ten=ten,
        first=rounded(Fraction(first, 15**h), up=False),
        second=rounded(Fraction(second, 65536 ** (d - h) * 4 * 15 ** (h + 1)), up=True),
        reach=reach,
    )


def search_other(curve: RateCurve, limit: Fraction, digits: Digits | None = None) -> Others:
    """Looks for a lower end that allows other errors, for every ``p`` up to ``limit``. `prove_other` can check it."""
    d, h, spare = curve.distance, curve.errors, WEIGHTS[curve.weights].spare
    if curve.weights != "uneven":
        raise ValueError("this end is only for the weights 'uneven'")
    digits = digits or TABLES.get((d, int(1 / limit)), Digits())
    table, more = tables(d, limit, digits), 1 + Fraction(1, 10**6)
    pieces = []
    for q in range(digits.parts):
        term = f"(store.adds (α := Bool) uneven {d} {h} {spare} {KEPT} {digits.parts} {q})"
        pieces.append(tuple(ceil(n * more) for n in numbers(term, table)))
    spoiled, lost = map(sum, zip(*pieces, strict=True))
    (near,) = numbers(f"(sd6Tube uneven {d} {NEAR}).run")
    return Others(
        limit=limit,
        near=near,
        ways=rounded(_upper(h, curve.coefficients, limit) / limit, up=True),
        spoiled=rounded(Fraction(spoiled, 2**KEPT * 15**h) / limit, up=True),
        lost=rounded(Fraction(lost, 15**h), up=True),
        digits=digits,
        pieces=tuple(pieces) if digits.parts > 1 else (),
    )
