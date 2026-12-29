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
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import date
from fractions import Fraction
from functools import cache, cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..language.reader import RAISED
from . import _lean as lean
from ._lean import LeanError, Step, say

if TYPE_CHECKING:
    from ..summary import Summary

RECORDS = Path(__file__).with_name("curves.json")
LIMIT = Fraction(1, 1000)
MOST_ROUNDS = 100_000
"""The program of the decoder keeps its numbers in 32 bits, and so many rounds fit for each distance up to 15."""
WEIGHTS = "the weights 5 for a step to another level, 6 for one in a level, 4 for one in time or at a side"
LOAD, SHRINK, GRAIN = 6, Fraction(10, 7), 2**64 + 13
"""What an error weighs at most, and with what the kernel counts all ways with more errors: see `Fits` in Lean."""
DIGITS = 4
CLOSE = 1.02
"""The upper end with few coefficients is at most so many times the whole sum, for every p up to the limit."""


def _text(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator} / {x.denominator}"


def _shown(x: Fraction) -> str:
    """A number with few digits as a factor and a power of ten, such as 6.571·10⁶."""
    if 1 <= x < 10_000:
        return f"{float(x):.{DIGITS}g}"
    digits, power = f"{float(x):.{DIGITS - 1}e}".split("e")
    digits = digits.rstrip("0").rstrip(".")
    up = str(int(power)).translate(RAISED)
    return f"{digits}·10{up}" if int(power) else digits


def _power(base: str, n: int) -> str:
    return "" if n == 0 else base if n == 1 else base + str(n).translate(RAISED)


@dataclass(frozen=True)
class RateCurve:
    """Both ends of the logical error rate of one memory, for every ``p`` up to a limit and 1 to 100000 rounds.

    The memory is the rotated surface code of this distance in the basis Z, with the noise SD6. That is the circuit
    ``SD6NoiseModel(p).apply(codes.surface_code(d).memory(rounds, basis="Z", common_readout=True))``.

    Attributes:
        distance: The distance of the code.
        limit: The theorem is about every ``p`` up to this one.
        coefficients: Of the upper end, ``(r + 1) · pʰ · (a₀ + a₁ p + …)`` with ``h = (d + 1) / 2``. It is about the program
            `matching` with fixed weights, and about 1 to 100000 rounds: more do not fit into the 32 bits of its numbers for
            each distance. The lower end is about every number of rounds.
        window: The lower end has one window for so many rounds, and one more layer. For fewer rounds it is 0.
        four, ten: How many flips of probability 4p/15 and 10p/15 must not happen in a window.
        first, second: One window loses ``A = (1 − 4p/15)^four · (1 − 10p/15)^ten · pʰ · (first − second · p)``, for every
            decoder.
        reach: How far the kernel went for the upper end: errors, turns and layers.
        upper, lower: The derivations, as Lean has printed them from the proofs.
        source: ``"record"`` if it comes with the package, or ``"checked now"``.
        seconds: How long Lean needed.
        day: The day of the proof.
        lean: The version of Lean.
    """

    distance: int
    limit: Fraction
    coefficients: tuple[Fraction, ...]
    window: int
    four: int
    ten: int
    first: Fraction
    second: Fraction
    reach: tuple[int, int, int]
    upper: tuple[Step, ...] = ()
    lower: tuple[Step, ...] = ()
    source: str = "record"
    seconds: float | None = None
    day: str = ""
    lean: str = ""

    @property
    def errors(self) -> int:
        """The fewest errors that can change the logical value and stay unseen, one half of the distance: h."""
        return (self.distance + 1) // 2

    def at(self, p: float | Fraction, rounds: int | None = None) -> tuple[Fraction, Fraction]:
        """The lower and the upper end at one ``p``. The lower one is rounded down after 20 digits, and the upper one is exact.

        Args:
            p: The strength of the noise. A float is the fraction that it stands for, as in ``0.001`` for 1/1000.
            rounds: The rounds of the memory. As many as the distance if it is not given.

        Raises:
            ValueError: If the theorem does not say anything about this ``p`` or this number of rounds.
        """
        p = p if isinstance(p, Fraction) else Fraction(str(p))
        r = self.distance if rounds is None else rounds
        if not 0 <= p <= self.limit:
            raise ValueError(f"the theorem is about p from 0 to {self.limit}, and not about {p}")
        if not 1 <= r <= MOST_ROUNDS:
            raise ValueError(f"the theorem is about 1 to {MOST_ROUNDS} rounds, and not about {r}")
        high = (r + 1) * _upper(self.errors, self.coefficients, p)
        one = _least(self.errors, self.four, self.ten, self.first, self.second, p)
        if one <= 0:
            return Fraction(0), min(high, Fraction(1))
        unit = Fraction(1, 10 ** (20 + len(str(int(1 / one)))))
        rest = _times(1 - 2 * one, (r + 1) // (self.window + 1), unit, up=True)
        return max((1 - rest) / 2, Fraction(0)), min(high, Fraction(1))

    __call__ = at

    @property
    def _formulas(self) -> tuple[str, str, str]:
        """The upper end, the lower end, and what stands for A in it."""
        ph = _power("p", self.errors)
        terms = [
            _shown(a) + f" {_power('p', i)}" * (i > 0) for i, a in enumerate(self.coefficients)
        ]
        high = f"(r + 1) · {ph} · ({' + '.join(terms)})"
        low = f"½ (1 − (1 − 2A)^⌊(r + 1)/{self.window + 1}⌋)"
        one = (
            f"(1 − 4p/15){_power('', self.four) or '¹'} · (1 − 10p/15){_power('', self.ten) or '¹'} · {ph} · "
            f"({_shown(self.first)} − {_shown(self.second)} p)"
        )
        return high, low, one

    @property
    def says(self) -> str:
        """The theorem as text."""
        return str(self)

    def __str__(self) -> str:
        high, low, one = self._formulas
        how = (
            f"○ proof recorded (Lean {self.lean}, {self.day}), not checked here"
            if self.source == "record"
            else f"✓ proved, checked by Lean now ({self.seconds:.0f} s)"
        )
        d = self.distance
        return "\n".join(
            [
                f"theorem SurfaceMemory({d})   for every p ≤ {self.limit}",
                f"  {{ |0̄⟩ }}  Memory({d}, r) ∥ SD6(p) ;  c ← matching(s)     for 1 ≤ r ≤ {MOST_ROUNDS}",
                f"      {{ ℙ[ c ≠ ⊥ ∧ c ≠ L(T) ] ≤ {high} }}",
                f"  {{ |0̄⟩ }}  Memory({d}, r) ∥ SD6(p) ;  c ← D(s)     for every r ≥ 1 and every decoder D",
                f"      {{ ℙ[ c = ⊥ ∨ c ≠ L(T) ] ≥ {low} }}",
                f"      A = {one}",
                f"  {how}",
                "  T: the errors.  s: the checks that they flip.  L(T) = 1 if they flip Z̄, and 0 if not.",
                f"  matching: a lightest set of errors, with {WEIGHTS}.",
            ]
        )

    __repr__ = __str__

    def derivation(self) -> str:
        """Both derivations, as Lean has printed them from its proofs."""
        lines = []
        for title, steps in (
            ("The upper end, for the program matching", self.upper),
            ("The lower end, for every decoder", self.lower),
        ):
            lines += [title]
            for i, s in enumerate(steps):
                lines.append(f"  {i or '':2} {s.rule:9} {s.formula}")
                of = "from " + ", ".join(map(str, s.uses)) if s.uses else ""
                if why := "; ".join(filter(None, (of, s.because))):
                    lines.append(f"  {'':12}   {why}")
        return "\n".join(lines)

    @cached_property
    def text(self) -> str:
        """The theorem and its proof in Lean. `check` gives this to Lean."""
        return _theorem(self)

    def check(self, tell: Callable[[str], None] = say) -> RateCurve:
        """Has Lean prove it again, and gives the theorem that says so.

        This needs Lean and the compiled rules: ``scalerqec lean --build rates``. It takes from some seconds to a minute.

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


def _upper(h: int, coefficients: Iterable[Fraction], p: Fraction) -> Fraction:
    return p**h * sum((a * p**i for i, a in enumerate(coefficients)), Fraction(0))


def _least(h: int, four: int, ten: int, first: Fraction, second: Fraction, p: Fraction) -> Fraction:
    quiet = [(1 - 4 * p / 15, four), (1 - 10 * p / 15, ten)]
    a, b = (_times(x, n, Fraction(1, 10**30), up=False) for x, n in quiet)
    return a * b * p**h * (first - second * p)


def _times(x: Fraction, n: int, unit: Fraction, up: bool) -> Fraction:
    """``x ** n`` for ``x`` from 0 to 1, or a little more if ``up``, and else a little less. Every product is a multiple of ``unit``."""

    def near(value: Fraction) -> Fraction:
        return min((-(-value // unit) if up else value // unit) * unit, Fraction(1))

    found, x = Fraction(1), near(x)
    while n:
        if n % 2:
            found = near(found * x)
        x, n = near(x * x), n // 2
    return found


def surface_memory(
    distance: int, *, limit: float | Fraction | None = None, check: bool = False
) -> RateCurve:
    """Both ends of the logical error rate of a surface code memory, for every ``p`` up to 1/1000 and 1 to 100000 rounds.

    ::

        from scalerqec.certify import surface_memory

        curve = surface_memory(7)
        print(curve)                          # the theorem
        low, high = curve.at(1e-5, rounds=7)  # both ends as fractions

    Args:
        distance: An odd number from 3 on. For the distances in the records of the package the theorem is there at once.
        limit: The largest ``p``. Without it, 1/1000.
        check: Lean proves it now. A distance that is not in the records needs this, and much memory: 5 GB for 13.

    Raises:
        KeyError: If the records have no such theorem, and ``check`` is not set.
        LeanError: If Lean is not here, or if it refuses the proof.
    """
    if distance < 3 or distance % 2 == 0:
        raise ValueError(f"the theorem is about odd distances from 3 on, and not about {distance}")
    most = None if limit is None else Fraction(str(limit))
    found = _records().get(distance)
    if found and (most is None or most <= found.limit):
        return found.check() if check else found
    if not check:
        known = ", ".join(map(str, _records()))
        raise KeyError(
            f"no theorem for distance {distance} up to p = {most or LIMIT}: the records have the distances {known} up to "
            f"p = {LIMIT}. With check=True, Lean looks for this one"
        )
    lean.library()
    return prove(search(distance, most or LIMIT))


@cache
def _records() -> dict[int, RateCurve]:
    if not RECORDS.exists():
        return {}
    data = json.loads(RECORDS.read_text(encoding="utf-8"))
    return {int(d): read(int(d), one, data["lean"]) for d, one in data["surface_memory"].items()}


def read(distance: int, one: Mapping[str, Any], version: str) -> RateCurve:
    """A theorem from its record."""
    low = one["lower"]
    return RateCurve(
        distance=distance,
        limit=Fraction(one["limit"]),
        coefficients=tuple(map(Fraction, one["coefficients"])),
        window=low["window"],
        four=low["four"],
        ten=low["ten"],
        first=Fraction(low["first"]),
        second=Fraction(low["second"]),
        reach=tuple(one["reach"]),
        upper=tuple(map(Step.read, one["upper"])),
        lower=tuple(map(Step.read, low["steps"])),
        seconds=one["seconds"],
        day=one["day"],
        lean=version,
    )


def written(curve: RateCurve) -> dict[str, Any]:
    """The record of a theorem: what `read` needs, and nothing that Lean can make again."""
    return {
        "limit": str(curve.limit),
        "coefficients": [str(a) for a in curve.coefficients],
        "reach": [*curve.reach],
        "upper": [s.texts() for s in curve.upper],
        "lower": {
            "window": curve.window,
            "four": curve.four,
            "ten": curve.ten,
            "first": str(curve.first),
            "second": str(curve.second),
            "steps": [s.texts() for s in curve.lower],
        },
        "seconds": curve.seconds,
        "day": curve.day,
    }


# the theorem in Lean


def _reach(reach: tuple[int, int, int]) -> str:
    errors, turns, layers = reach
    return f"{{ errors := {errors}, turns := {turns}, layers := {layers} }}"


HEAD = """import LerProof.EveryCurve
import LerProof.ShowDerivation
open LerProof DecoderProof Memory Ways
set_option maxRecDepth 100000
"""


def _theorem(c: RateCurve) -> str:
    d, h, p0 = c.distance, c.errors, f"({_text(c.limit)})"
    listed = "[" + ", ".join(map(_text, c.coefficients)) + "]"
    terms = " + ".join(
        _text(a) + ("" if i == 0 else " * p" if i == 1 else f" * p ^ {i}")
        for i, a in enumerate(c.coefficients)
    )
    given = f"(r a b : Nat) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) (low : (a : Rat) / b ≤ {_text(c.limit)})"
    noise = f"((memory {d} r a b).withNoise (memory_proper (by decide) (by omega) hr pos small))"
    decoder = f"(matching (heavy uneven {d} r).graph (net {d} r).n (2 ^ 24) propose)"
    window, first, second = c.window, _text(c.first), _text(c.second)
    return f"""{HEAD}
theorem counted : Counted uneven {d} {_reach(c.reach)} (Curve {c.reach[0]} {h} ((10 / 7) ^ {LOAD}) {p0} {listed}) = true := by decide +kernel

theorem windowed : Windowed {d} {window} (Least {d} {c.four} {c.ten} ({first}) ({second}) {p0}) = true := by decide +kernel

theorem upper_derived {given} (most : r ≤ {MOST_ROUNDS}) (propose : Nat → List Nat) :
    Derives {decoder} {noise} {noise}.otherAnswer .le ((r + 1) * ((a / b) ^ {h} * poly {listed} (a / b))) :=
  memory_curve counted r a b (2 ^ 24) (by decide) (by decide) hr pos small (by decide +kernel) low (by omega) propose

theorem lower_derived {given} (D : Nat → Option Nat) :
    Derives D {noise} {noise}.noneOrOther .ge ((1 - (1 - 2 * least {h} {c.four} {c.ten} ({first}) ({second}) (a / b)) ^ ((r + 1) / {window + 1})) / 2) :=
  memory_curve_least windowed r a b (by decide) (by decide) hr pos small (by decide +kernel) low D

/-- The rotated surface code of distance {d}, `r` rounds, the noise SD6 with `p = a / b`, decoded by `matching`. -/
theorem upper {given} (most : r ≤ {MOST_ROUNDS}) (propose : Nat → List Nat) : let p : Rat := a / b
    {noise}.risk {decoder} {noise}.otherAnswer ≤
      (r + 1) * (p ^ {h} * ({terms})) := by
  intro p
  have e : p ^ {h} * ({terms}) = p ^ {h} * poly {listed} p := by simp only [poly]; grind
  rw [e]; exact (upper_derived r a b hr pos small low most propose).sound

/-- The same memory with every decoder. -/
theorem lower {given} (D : Nat → Option Nat) :
    let p : Rat := a / b; let A := (1 - 4 * p / 15) ^ {c.four} * (1 - 10 * p / 15) ^ {c.ten} * (p ^ {h} * ({first} - {second} * p))
    {noise}.risk D {noise}.noneOrOther ≥ (1 - (1 - 2 * A) ^ ((r + 1) / {window + 1})) / 2 :=
  (lower_derived r a b hr pos small low D).sound

#print axioms upper
#print axioms lower
show_derivation upper_derived "upper.txt"
show_derivation lower_derived "lower.txt"
"""


def _inside(text: str, c: RateCurve) -> str:
    """A formula that Lean has printed, with the names of the theorem for the graph, the events and the two ends."""
    text = re.sub(r"\s+", " ", text)
    graph = r"\(let __src := net \d+ r; \{[^{}]*\}\)\.graph"
    run = r"\(\(\(memory \d+ r a b\)\.withNoise ⋯\)\.(?:seen|flips) T\)"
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
    text = text.replace(f"({d} + 1) / 2", str(h)).replace(f"({h})", str(h))
    text = text.replace(f"({c.window} + 1)", str(c.window + 1))
    high, low, _ = c._formulas
    listed = ", ".join(map(_text, c.coefficients))
    text = text.replace(f"(r + 1) * (p ^ {h} * poly [{listed}] p)", high)
    first, second = (
        _text(x) if x.denominator == 1 else f"({_text(x)})" for x in (c.first, c.second)
    )
    one = f"least {h} {c.four} {c.ten} {first} {second} p"
    return text.replace(f"(1 - (1 - 2 * {one}) ^ ((r + 1) / {c.window + 1})) / 2", low)


def prove(curve: RateCurve, folder: Path | None = None) -> RateCurve:
    """Has Lean check the theorem.

    Args:
        curve: What `search` or a record says.
        folder: Where the text and the compiled proof go. Without it, both are deleted afterwards: they can be made
            again at any time.

    Raises:
        LeanError: If Lean refuses it, or if the proof uses other axioms than those of Lean's logic.
    """
    at = folder or Path(tempfile.mkdtemp(prefix="scalerqec-"))
    try:
        (at / "Curve.lean").write_text(curve.text, encoding="utf-8", newline="\n")
        said = lean.compile_file(at, "Curve", memory=16_000)
        for name in ("upper", "lower"):
            used = lean.axioms_of(said.messages, name)
            if not used <= lean.AXIOMS:
                raise LeanError(f"the proof uses other axioms: {sorted(used - lean.AXIOMS)}")
        ends = []
        for name in ("upper", "lower"):
            rows = (at / f"{name}.txt").read_text(encoding="utf-8")
            ends.append(tuple(_steps(rows, curve)))
    finally:
        if folder is None:
            shutil.rmtree(at, ignore_errors=True)
    return replace(
        curve,
        upper=ends[0],
        lower=ends[1],
        source="checked now",
        seconds=round(said.seconds, 1),
        day=date.today().isoformat(),
        lean=lean._version().rpartition(":v")[2],
    )


def _steps(rows: str, curve: RateCurve) -> Iterable[Step]:
    """The lines of a derivation. A formula can have line breaks, but a row has always three tabs."""
    parts = re.findall(r"([^\t]*)\t([^\t]*)\t([^\t]*)\t([\d ]*)(?:\n|$)", rows)
    for rule, formula, because, uses in parts:
        yield Step(rule, _inside(formula, curve), because, tuple(map(int, uses.split())))


# the search: it finds what to prove, and proves nothing


def numbers(text: str) -> list[Any]:
    """What the kernel finds for ``show_numbers`` of this sum, as lists of numbers."""
    at = Path(tempfile.mkdtemp(prefix="scalerqec-"))
    try:
        (at / "Numbers.lean").write_text(
            f"import LerProof.EveryCurve\nimport LerProof.ShowNumbers\nopen LerProof Memory Ways\n"
            f"set_option maxRecDepth 100000\nshow_numbers {text}\n",
            encoding="utf-8",
            newline="\n",
        )
        messages = lean.compile_file(at, "Numbers", memory=16_000).messages
        return json.loads(next(m for m in messages if m.startswith("[")))
    finally:
        shutil.rmtree(at, ignore_errors=True)


def rounded(value: Fraction, up: bool, digits: int = DIGITS) -> Fraction:
    """The nearest number with so many digits that is not on the other side."""
    if value <= 0:
        return Fraction(0)
    unit = Fraction(10) ** (len(str(value.numerator)) - len(str(value.denominator)) - digits)
    while value / unit >= 10**digits:
        unit *= 10
    return (-(-value // unit) if up else value // unit) * unit


def _left(count: list[int], rate: int, start: int, p: Fraction, n: int) -> Fraction:
    """All ways with more than ``n`` errors: `left` in Lean. The ways with more than all in ``count`` are a geometric series."""
    q, x, more = p / 15, SHRINK**LOAD, len(count)
    fade = q * x * rate
    if fade >= 1:
        raise ValueError(f"the sum over all numbers of errors has no end at p = {p}")
    tail = q * x * Fraction(start, GRAIN**3) * fade**more / (1 - fade)
    return sum((q ** (j + 1) * count[j] for j in range(n, more)), tail)


def few(h: int, count: list[int], rate: int, start: int, limit: Fraction) -> tuple[Fraction, ...]:
    """As few coefficients as possible that stay close to the whole sum. The last one stands for all ways with more errors."""
    grid = [limit * Fraction(k, 20) for k in range(1, 21)]
    whole = [_left(count, rate, start, p, 0) for p in grid]
    for terms in range(1, len(count) - h + 2):
        first = [Fraction(count[h - 1 + i], 15 ** (h + i)) for i in range(terms - 1)]
        rest = _left(count, rate, start, limit, h + terms - 2) / limit ** (h + terms - 1)
        found = tuple(rounded(a, up=True) for a in [*first, rest])
        if all(_upper(h, found, p) <= CLOSE * w for p, w in zip(grid, whole, strict=True)):
            return found
    raise ValueError(f"no few coefficients are close to the sum with {len(count)} numbers")


def search(distance: int, limit: Fraction = LIMIT, tell: Callable[[str], None] = say) -> RateCurve:
    """Looks for a theorem that `prove` can check."""
    h, start_time = (distance + 1) // 2, time.time()
    windows = [s for s in range(distance, 0, -1) if (distance + 1) % (s + 1) == 0]
    window = next((s for s in windows if s <= max(1, 45 // distance)), 1)
    first, second, four, ten = numbers(f"Windowed {distance} {window}")
    reach = (max(12, 2 * distance + 6), 12 if distance < 7 else 24, 12)
    count, rate, start = numbers(f"Counted uneven {distance} {_reach(reach)}")
    tell(f"distance {distance}: the sums were found in {time.time() - start_time:.0f} s")
    return RateCurve(
        distance=distance,
        limit=limit,
        coefficients=few(h, count, rate, start, limit),
        window=window,
        four=four,
        ten=ten,
        first=rounded(Fraction(first, 15**h), up=False),
        second=rounded(Fraction(second, 65536 ** (distance - h) * 4 * 15 ** (h + 1)), up=True),
        reach=reach,
    )
