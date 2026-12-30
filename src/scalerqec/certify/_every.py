"""One theorem for the rotated surface code of every odd distance, and which distance is enough for a rate.

:func:`every_surface_memory` gives the theorem. Its distance is a variable, as the rounds and ``p`` are, so there is nothing to
calculate for a new distance. The noise is SD6, SI1000 or a model of your own. The upper end has three numbers for each strength of the
noise, and Lean's kernel checks two inequalities for them. :func:`distance_for` asks this theorem and those of
:func:`~scalerqec.certify.surface_memory`.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from math import comb
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from ..matching import Edge, Unsupported, matching_graph
from ..QEC.noisemodel import SD6NoiseModel
from . import _lean as lean
from ._curves import MOST_ROUNDS, _records, _today, kinds, surface_memory
from ._exact import FINE, shown, text, times
from ._lean import LeanError, Step, say
from ._noise import Model, Rates, Strength, full_graph, rates_of, strengths_of, times_p

if TYPE_CHECKING:
    import stim

    from ..certified import CertifiedOneBasis
    from ..summary import Summary

RECORD = Path(__file__).with_name("every.json")
ROOM = 2**30 - 2**24 - 11
"""The program of the decoder keeps its numbers in 32 bits, and 2²⁴ words of its memory are for proposals: see `fits`."""
ENDS = ("upper", "lower")


def fits(distance: int, rounds: int) -> bool:
    """Whether the program of the decoder has room for this memory."""
    d = distance
    return (rounds + 1) * (39 * d * (d + 1) + 3 * (d * d - 1)) < ROOM


@dataclass(frozen=True)
class EveryDistance:
    """Both ends of the logical error rate of a memory of the rotated surface code, for every odd distance.

    The memory is the circuit ``noise(p).apply(codes.surface_code(d).memory(rounds, basis="Z", common_readout=True))``, where ``noise`` is
    `SD6NoiseModel` or another model. In Lean it is a family of circuits with ``d``, ``r`` and the rates of the noise as variables. A test
    compares it with ScaLERQEC's circuits for some sizes and models.

    Attributes:
        noise: The rates of the noise, as multiples of ``p``.
        strengths: The numbers of the upper end, for some strengths of the noise. `at` takes the best line for each ``p``.
        upper, lower: The derivations of both ends, as Lean has printed them from the proofs.
        source: ``"record"`` if it comes with the package, or ``"checked now"``.
        seconds: How long Lean needed.
        day: The day of the proof.
        lean: The version of Lean.
    """

    noise: Rates
    strengths: tuple[Strength, ...]
    upper: tuple[Step, ...] = ()
    lower: tuple[Step, ...] = ()
    source: str = "record"
    seconds: float | None = None
    day: str = ""
    lean: str = ""

    @property
    def limit(self) -> Fraction:
        """The upper end is about every ``p`` up to this one. It goes to 0 as the distance grows, so the threshold of a decoder that answers
        with a lightest set is at least as large.
        """
        return max(x.limit for x in self.strengths)

    def _asked(
        self, p: float | Fraction, distance: int, rounds: int | None, most: Fraction
    ) -> tuple[Fraction, int]:
        p = p if isinstance(p, Fraction) else Fraction(str(p))
        r = distance if rounds is None else rounds
        if distance < 3 or distance % 2 == 0:
            raise ValueError(
                f"the theorem is about odd distances from 3 on, and not about {distance}"
            )
        if not 0 <= p <= most:
            raise ValueError(f"the theorem is about p from 0 to {most}, and not about {p}")
        if r < 1:
            raise ValueError(f"the theorem is about 1 round or more, and not about {r}")
        return p, r

    def at(
        self, p: float | Fraction, distance: int, rounds: int | None = None
    ) -> tuple[Fraction, Fraction]:
        """The lower and the upper end for `decoder`. The lower one is rounded down after 20 digits, and the upper one is exact.

        Args:
            p: The strength of the noise. A float is the fraction that it stands for, as in ``0.001`` for 1/1000.
            distance: The distance of the code, an odd number from 3 on.
            rounds: The rounds of the memory. As many as the distance if it is not given.

        Raises:
            ValueError: If the theorem does not say anything about this ``p`` or this size.
        """
        p, r = self._asked(p, distance, rounds, self.limit)
        if not fits(distance, r):
            raise ValueError(
                f"a memory of distance {distance} with {r} rounds is too large for the 32 bits of the decoder"
            )
        h = (distance + 1) // 2
        lines = (
            x.constant * (p / x.limit) ** h / x.gain**distance
            for x in self.strengths
            if p <= x.limit
        )
        return self.least(p, distance, r), min((r + 1) * h * min(lines), Fraction(1))

    __call__ = at

    def least(self, p: float | Fraction, distance: int, rounds: int | None = None) -> Fraction:
        """The lower end, for every decoder and every ``p`` up to `Rates.most`, which is 1/2 for SD6. As in `at`.

        It is 0 if the noise does not flip the data qubits in each layer: then this theorem has no lower end.
        """
        p, r = self._asked(p, distance, rounds, self.noise.most)
        h, q = (distance + 1) // 2, self.noise.shakes * p
        one = comb(distance, h) * q**h * times(1 - q, h - 1, up=False)
        if not one:
            return Fraction(0)
        unit = min(FINE, Fraction(1, 10 ** (20 + len(str(int(1 / one))))))
        return max((1 - times(1 - 2 * one, (r + 1) * distance, unit, up=True)) / 2, Fraction(0))

    @property
    def says(self) -> str:
        """The theorem as text."""
        return str(self)

    def __str__(self) -> str:
        how = (
            f"○ proof recorded (Lean {self.lean}, {self.day}), not checked here"
            if self.source == "record"
            else f"✓ proved, checked by Lean now ({self.seconds:.0f} s)"
        )
        # the strengths that are powers of ten, and the largest one
        some = [x for x in self.strengths if str(x.limit).strip("0") in ("1/1", "1/")]
        some = [max(self.strengths), *(x for x in some if x.limit != self.limit)]
        lines = [
            f"      p₀ = {x.limit!s:9}  μ = {shown(x.gain):6}  K = {shown(x.constant)}"
            for x in some
        ]
        if more := len(self.strengths) - len(some):
            lines.append(f"      and {more} more lines: `strengths`")
        run, q = f"  {{ |0̄⟩ }}  Memory(d, r) ∥ {self.noise.name}(p) ; ", times_p(self.noise.shakes)
        least = [
            f"{run} c ← D(s)     for p ≤ {self.noise.most} and every decoder D",
            "      { ℙ[ c = ⊥ ∨ c ≠ L(T) ] ≥ ½ (1 − (1 − 2A)⁽ʳ⁺¹⁾ᵈ) }",
            f"      A = (d choose h) · ({q})ʰ · (1 − {q})ʰ⁻¹".replace("(p)", "p"),
        ]
        return "\n".join(
            [
                "theorem SurfaceMemory   for every odd d ≥ 3 and every r ≥ 1",
                f"{run} c ← matching(s)     for p ≤ p₀, with one of these lines, and (r + 1) (42d² + 39d − 3) < {ROOM}",
                "      { ℙ[ c ≠ ⊥ ∧ c ≠ L(T) ] ≤ (r + 1) · h · K · (p/p₀)ʰ / μᵈ }     with h = (d + 1)/2",
                *lines,
                f"{run} c ← D(s)     for p ≤ p₀, every size, and every D with {{ ∃ C, ∂C = s }} c ← D(s) {{ ∃ C, ∂C = s ∧ C is lightest ∧ c = L(C) }}",
                "      { ℙ[ c ≠ L(T) ] ≤ the same }",
                *(least if self.noise.shakes else []),
                f"  {how}",
                f"  {self.noise.name}(p): {self.noise}.",
                "  T: the errors.  s: the checks that they flip.  L(T) = 1 if they flip Z̄, and 0 if not.",
                "  C is lightest: no other set that flips the same checks has fewer errors. matching is the program of such a decoder.",
                f"  Every μ is larger than 1, so for p ≤ {self.limit} the rate goes to 0 for large d: the threshold is at least {self.limit * 10_000 // 1 / 100:.2f}%.",
            ]
        )

    __repr__ = __str__

    def derivation(self) -> str:
        """The derivations of both ends, as Lean has printed them from its proofs."""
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

    def decoder(self, model: stim.DetectorErrorModel) -> CertifiedOneBasis:
        """The decoder of the upper end: the program `matching`, with the weight 1 for every edge.

        ::

            circuit = SI1000NoiseModel(5e-4).apply(codes.surface_code(13).memory(13, basis="Z", common_readout=True))
            logical_error_rate(circuit, decoder=every_surface_memory(SI1000NoiseModel).decoder)

        Raises:
            Unsupported: If the graph of this circuit is no part of the graph of a memory. Nothing else is compared.
        """
        from ..certified import CertifiedOneBasis

        return CertifiedOneBasis(model, edges=_equal(model))

    @property
    def text(self) -> str:
        """The theorem and its proof in Lean. `check` gives this to Lean."""
        return _theorem(self.noise, self.strengths)

    def check(self, tell: Callable[[str], None] = say) -> EveryDistance:
        """Has Lean prove it again, and gives the theorem that says so.

        This needs Lean and the compiled rules: ``scalerqec lean --build rates``. It takes some seconds.

        Raises:
            LeanError: If Lean is not here, or if it refuses the proof.
        """
        lean.library(tell)
        return prove(self.noise, self.strengths)

    def summary(
        self, p: float | Fraction, distances: tuple[int, ...] = (3, 5, 7, 9, 11, 13, 15, 17, 19, 21)
    ) -> Summary:
        """The picture of both ends against the distance, with as many rounds."""
        return _picture(
            f"Every distance, d rounds, noise {self.noise.called} with p = {_plain(p)}",
            {d: self.at(p, d) for d in distances},
            {"every distance": str(self)},
        )

    def _repr_html_(self) -> str:
        some = next((x.limit for x in self.strengths if 3 * x.limit <= self.limit), self.limit)
        return self.summary(some)._repr_html_()


def _equal(model: stim.DetectorErrorModel) -> list[Edge]:
    """The matching graph of the Z checks, and each edge has the weight 1. `kinds` looks whether this is a memory.

    Not every noise makes all steps of the theorem's graph. Then the graph is the one of a memory with so many detectors.
    """
    distance = 3
    while (checks := (distance**2 - 1) // 2) <= model.num_detectors:
        try:
            return [Edge(1, e.detectors, e.observables) for _, e in kinds(distance, model)]
        except Unsupported:
            rounds, rest = divmod(model.num_detectors, 2 * checks)  # of both bases
            if rounds and not rest:
                full = full_graph(distance, rounds)
                given, all_ = (
                    {(e.detectors, e.observables) for e in matching_graph(x)} for x in (model, full)
                )
                if given and given <= all_:
                    return _equal(full)
            distance += 2
    matching_graph(model)  # it may have a better reason
    raise Unsupported("this is no memory of a rotated surface code")


# the proof


def _q(x: Fraction) -> str:
    return f"({text(x)})"


GIVEN = "(d r a b h : Nat) (hd : 3 ≤ d) (odd : d + 1 = 2 * h) (hr : 1 ≤ r) (pos : 0 < b)"


def _theorem(noise: Rates, strengths: tuple[Strength, ...]) -> str:
    most, given = (
        noise.most,
        f"{GIVEN} (small : a * {noise.most.denominator} ≤ {noise.most.numerator} * b)",
    )
    at_most = f"ours.times {most.numerator} {most.denominator}"
    lines = "".join(
        f"theorem line_{i} : ours.Gains {_q(x.x)} {_q(x.gain)} {_q(x.limit)} {_q(x.constant)} ∧ (1 : Rat) < {_q(x.gain)} ∧ {_q(x.limit)} ≤ {_q(most)} := "
        "⟨by constructor <;> decide +kernel, by decide +kernel, by decide +kernel⟩\n"
        for i, x in enumerate(strengths)
    )
    run = "((memoryOf (ours.times a b) d r).withNoise (Memory.memoryOf_proper (by omega) (by omega) hr (fine pos small)))"
    c = _q(noise.shakes)
    lower = f"""
theorem mild {{a b : Nat}} (pos : 0 < b) (small : a * {most.denominator} ≤ {most.numerator} * b) : (ours.times a b).Mild :=
  Rates.Mild.smaller (show ({at_most}).Mild by decide) (by decide) small

theorem lower_derived {given} (D : Nat → Option Nat) :
    Derives D {run} {run}.noneOrOther .ge
      ((1 - (1 - 2 * (choose d h * (({c} * (a / b)) ^ h * (1 - {c} * (a / b)) ^ (h - 1)))) ^ ((r + 1) * d)) / 2) :=
  memory_least_of (by decide) (by decide +kernel) d r a b h (by omega) hd hr odd (fine pos small) (mild pos small) D

#print axioms lower_derived
show_derivation lower_derived "lower.txt"
"""
    return f"""import LerProof.EveryModelLeast
import LerProof.ShowDerivation
open LerProof DecoderProof

/-- {noise.name}(p): {noise}. -/
abbrev ours : Rates := {noise.lean}

theorem fine {{a b : Nat}} (pos : 0 < b) (small : a * {most.denominator} ≤ {most.numerator} * b) : (ours.times a b).Fine :=
  Rates.Fine.smaller (show ({at_most}).Fine by decide) pos small

{lines}
theorem upper_derived {{x μ p₀ K : Rat}} (line : ours.Gains x μ p₀ K) {given}
    (low : (a : Rat) / b ≤ p₀) (fits : (r + 1) * (39 * (d * (d + 1)) + 3 * (d ^ 2 - 1)) < {ROOM}) (propose : Nat → List Nat) :
    Derives (matching (Memory.net d r).graph (Memory.net d r).n (2 ^ 24) propose) {run}
      {run}.otherAnswer .le ((r + 1) * ((d + 1) / 2) * K * (a / b / p₀) ^ h / μ ^ d) :=
  memory_matching_of line d r a b h (2 ^ 24) (by omega) hd hr (by omega) (fine pos small) low (by
    rw [Nat.mul_add] at fits
    have e : 39 * (r + 1) * (d * (d + 1)) = (r + 1) * (39 * (d * (d + 1))) := by
      rw [Nat.mul_comm 39, Nat.mul_assoc]
    have e' : 3 * ((r + 1) * (d ^ 2 - 1)) = (r + 1) * (3 * (d ^ 2 - 1)) := by
      rw [Nat.mul_left_comm]
    omega) propose

theorem of_each_size {{x μ p₀ K : Rat}} (line : ours.Gains x μ p₀ K) {given}
    (low : (a : Rat) / b ≤ p₀) {{D : Nat → Option Nat}} (promise : Memory.Lightest (Memory.net d r).graph D) :
    ((memoryOf (ours.times a b) d r).expect fun s l => ind (D s ≠ some l)) ≤ (r + 1) * ((d + 1) / 2) * K * (a / b / p₀) ^ h / μ ^ d :=
  memory_lightest_of line d r a b h (by omega) hd hr (by omega) (fine pos small) low promise

{"".join(f"#print axioms line_{i}{chr(10)}" for i in range(len(strengths)))}#print axioms upper_derived
#print axioms of_each_size
show_derivation upper_derived "upper.txt"
{lower if noise.shakes else ""}"""


GRAPH = r"\(let __src := Memory\.net d r; \{[^{}]*\}\)\.graph"
NOISY = r"\(\(memoryOf \(ours\.times a b\) d r\)\.withNoise ⋯\)"


def _inside(formula: str) -> str:
    """A formula that Lean has printed, with the names of the theorem."""
    found = re.sub(r"\s+", " ", formula)
    run = rf"\({NOISY}\.(?:seen|flips) T\)"
    other = "∃ C, ∂C = s ∧ C is lightest ∧ L(C) ≠ L(T)"
    found = re.sub(rf"Ambiguous {GRAPH} 0 {run} {run}", other, found)
    promise = "c ← matching(s) { c = ⊥ ∨ ∃ C, ∂C = s ∧ C is lightest ∧ c = L(C) }"
    decoder = rf"DecoderProof\.IR\.Decoder\.mk \{{ c = none ∨ ∃ x, {GRAPH}\.Best s x ∧ c = some \({GRAPH}\.observables x\) \}}"
    found = re.sub(decoder, promise, found)
    found = re.sub(r"c ≠ some \(\{ Error := Nat,.*?\}\.flips T\)", "c = ⊥ ∨ c ≠ L(T)", found)
    for lean_, ours in (
        ("↑a / ↑b", "p"),
        ("(p)", "p"),
        ("↑r + 1", "r + 1"),
        ("((↑d + 1) / 2)", "h"),
        ("↑(choose d h)", "(d choose h)"),
    ):
        found = found.replace(lean_, ours)
    return found


def prove(
    noise: Rates, strengths: tuple[Strength, ...], folder: Path | None = None
) -> EveryDistance:
    """Has Lean check the theorem with these numbers.

    Args:
        noise: The rates of the noise.
        strengths: The numbers of the upper end. Python has found them, and proves nothing about them.
        folder: Where the text and the compiled proof go. Without it, both are deleted afterwards.

    Raises:
        LeanError: If Lean refuses it, or if the proof uses other axioms than those of Lean's logic.
    """
    at = folder or Path(tempfile.mkdtemp(prefix="scalerqec-"))
    try:
        (at / "Every.lean").write_text(_theorem(noise, strengths), encoding="utf-8", newline="\n")
        said = lean.compile_file(at, "Every")
        ends_here = ENDS if noise.shakes else ENDS[:1]
        for name in (
            *(f"line_{i}" for i in range(len(strengths))),
            *(f"{x}_derived" for x in ends_here),
            "of_each_size",
        ):
            used = lean.axioms_of(said.messages, name)
            if not used <= lean.AXIOMS:
                raise LeanError(f"the proof uses other axioms: {sorted(used - lean.AXIOMS)}")
        ends: dict[str, tuple[Step, ...]] = dict.fromkeys(ENDS, ())
        for name in ends_here:
            rows = re.findall(
                r"([^\t]*)\t([^\t]*)\t([^\t]*)\t([\d ]*)(?:\n|$)",
                (at / f"{name}.txt").read_text(encoding="utf-8"),
            )
            ends[name] = tuple(
                Step(rule, _inside(formula), _inside(why), tuple(map(int, uses.split())))
                for rule, formula, why, uses in rows
            )
    finally:
        if folder is None:
            shutil.rmtree(at, ignore_errors=True)
    day, version = _today()
    return EveryDistance(
        noise,
        strengths,
        ends["upper"],
        ends["lower"],
        "checked now",
        round(said.seconds, 1),
        day,
        version,
    )


def every_surface_memory(noise: Model = SD6NoiseModel) -> EveryDistance:
    """Both ends of the logical error rate of a surface code memory, for every odd distance, every number of rounds and every ``p``.

    ::

        from scalerqec import NoiseModel, SI1000NoiseModel
        from scalerqec.certify import every_surface_memory

        every = every_surface_memory(SI1000NoiseModel)
        print(every)                                  # the theorem
        low, high = every.at(1e-4, distance=25)       # with 25 rounds
        every.at("1/2000", distance=17, rounds=1000)

        every_surface_memory(lambda p: NoiseModel(p, p_2q=p / 2, p_idle=p / 10))  # Lean proves it now

    `surface_memory` has closer ends for SD6 and the distances that are recorded there. So take this one for larger distances, for ``p``
    from 1/1000 to 1/580, and for other noise.

    Args:
        noise: From p to the noise: `SD6NoiseModel`, `SI1000NoiseModel`, or a function of your own that gives a `NoiseModel`. Each of its
            rates has to be a multiple of p. The theorems for SD6 and SI1000 come with the package. For another one, Lean checks the
            inequalities now, which takes some seconds, and the compiled rules have to be here: ``scalerqec lean --build rates``.

    Raises:
        ValueError: If a rate is no multiple of p, or if the model has noise that the theorem does not know.
        LeanError: If the theorem is not recorded and Lean is not here.
    """
    return _every(rates_of(noise))


@cache
def _every(rates: Rates) -> EveryDistance:
    for data in json.loads(RECORD.read_text(encoding="utf-8")):
        found = read(data)
        if found.noise == rates:
            return found
    if not lean.RULES.find():
        raise LeanError(
            f"the theorem for this noise ({rates}) is not in the package, so Lean has to check it here. "
            "Compile the rules once with 'scalerqec lean --build rates'"
        )
    return prove(rates, strengths_of(rates))


def read(data: Mapping[str, Any]) -> EveryDistance:
    """The theorem from its record."""
    unit, gate, idle, waits, measure, reset = data["noise"]
    upper, lower = (tuple(map(Step.read, data[name])) for name in ENDS)
    return EveryDistance(
        Rates(unit, gate, idle, tuple(waits), measure, reset),
        tuple(Strength(*map(Fraction, x)) for x in data["strengths"]),
        upper,
        lower,
        seconds=data["seconds"],
        day=data["day"],
        lean=data["lean"],
    )


def written(found: EveryDistance) -> dict[str, Any]:
    """The record of the theorem: what `read` needs."""
    return {
        "noise": [list(x) if isinstance(x, tuple) else x for x in found.noise],
        "lean": found.lean,
        "day": found.day,
        "seconds": found.seconds,
        "strengths": [[*map(str, x)] for x in found.strengths],
        "upper": [s.texts() for s in found.upper],
        "lower": [s.texts() for s in found.lower],
    }


# which distance is enough


class Bound(NamedTuple):
    """One proved end for one distance.

    Attributes:
        distance: The distance of the code.
        rounds: The rounds of the memory.
        value: The end.
        theorem: The theorem that has it, as it is called in Python. Its decoder is ``theorem.decoder``.
        every: Whether it is about every decoder.
    """

    distance: int
    rounds: int
    value: Fraction
    theorem: str
    every: bool = False


@dataclass(frozen=True)
class Distances:
    """Which distance is enough for a rate, as far as it is proved. `distance_for` makes it.

    Attributes:
        rate: The rate that was asked for.
        p: The strength of the noise.
        noise: The rates of the noise, as multiples of ``p``.
        rounds: The rounds of the memory, or None for as many as the distance.
        enough: The upper end of the smallest distance for which one is at most `rate`. None if there is none.
        too_small: For the smaller distances the lower end, where it is above `rate`.
        open: The smaller distances about which neither is proved.
        largest: The largest distance for which the program of the decoder has room, if none is enough.
    """

    rate: Fraction
    p: Fraction
    noise: Rates
    rounds: int | None
    enough: Bound | None
    too_small: tuple[Bound, ...]
    open: tuple[int, ...]
    largest: int | None = None

    @property
    def distance(self) -> int | None:
        """The smallest distance that is proved to be enough."""
        return self.enough and self.enough.distance

    @property
    def theorem(self) -> Any:
        """The theorem about this distance, with its decoder."""
        if self.enough is None:
            raise ValueError("no distance is proved to be enough")
        return _theorem_of(self.enough.theorem, self.enough.distance, self.noise)

    def decoder(self, model: stim.DetectorErrorModel) -> CertifiedOneBasis:
        """The decoder for which this distance is enough."""
        return self.theorem.decoder(model)

    @property
    def says(self) -> str:
        """The answer as text."""
        return str(self)

    def __str__(self) -> str:
        how = "d" if self.rounds is None else str(self.rounds)
        lines = [
            f"The rotated surface code with {how} rounds and the noise {self.noise.called}, p = {_plain(self.p)}: which distance d has a rate of at most {_plain(self.rate)}?"
        ]
        if self.enough:
            lines.append(
                f"  ✓ d = {self.distance} is enough:   ℙ[ c ≠ ⊥ ∧ c ≠ L(T) ] ≤ {_shown(self.enough.value, up=True)}   with the decoder of {self.enough.theorem}"
            )
        else:
            lines.append(
                f"  No distance is proved to be enough, up to d = {self.largest}, the largest one for which the decoder has room."
            )
        for every, who in ((True, "every decoder"), (False, "the decoder of ")):
            some = [x for x in self.too_small if x.every == every]
            if some:
                last = some[-1]
                one = len(some) == 1
                lines.append(
                    f"  ✓ d = {_runs([x.distance for x in some])} {'is' if one else 'are'} not:   ℙ[ c = ⊥ ∨ c ≠ L(T) ] ≥ "
                    f"{_shown(last.value, up=False)}{'' if one else f' for d = {last.distance}'}   with {who}{'' if every else last.theorem}"
                )
        if self.open:
            lines.append(f"  ? d = {_runs(self.open)}: open")
        return "\n".join(lines)

    __repr__ = __str__

    def summary(self) -> Summary:
        """The picture: both ends for each distance, and the rate that was asked for."""
        last = self.distance or min(max([x.distance for x in self.too_small] + [11]), 41)
        ends, says = {}, {}
        for d in range(3, last + 3, 2):
            names = _names(d, self.p, self.rounds, self.noise)
            if names:  # the first one is about this distance alone, and closer
                ends[d] = _ends_of(names[0], d, self.p, self.rounds, self.noise)
                says[names[0]] = str(_theorem_of(names[0], d, self.noise))
        found = (
            f"d = {self.distance} is enough"
            if self.enough
            else "no distance is proved to be enough"
        )
        how = "d" if self.rounds is None else str(self.rounds)
        title = f"Rate {_plain(self.rate)} for p = {_plain(self.p)} ({self.noise.called}, {how} rounds): {found}"
        return _picture(title, ends, says, float(self.rate))

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def _runs(some: Sequence[int]) -> str:
    """Odd numbers as text: 3, 5, 13 to 21."""
    runs: list[list[int]] = []
    for d in some:
        if runs and d == runs[-1][-1] + 2:
            runs[-1].append(d)
        else:
            runs.append([d])
    return ", ".join(
        ", ".join(map(str, run)) if len(run) < 4 else f"{run[0]} to {run[-1]}" for run in runs
    )


SD6 = rates_of(SD6NoiseModel)


def _every_name(noise: Rates) -> str:
    """How the theorem about every distance is called in Python."""
    own = {"SD6": "", "Noise": "noise"}
    return f"every_surface_memory({own.get(noise.name, f'{noise.name}NoiseModel')})"


def _theorem_of(name: str, distance: int, noise: Rates) -> Any:
    return _every(noise) if name == _every_name(noise) else surface_memory(distance)


def _ends_of(
    name: str, distance: int, p: Fraction, rounds: int | None, noise: Rates
) -> tuple[Fraction, Fraction]:
    found = _theorem_of(name, distance, noise)
    return (
        found.at(p, distance, rounds) if isinstance(found, EveryDistance) else found.at(p, rounds)
    )


def _names(distance: int, p: Fraction, rounds: int | None, noise: Rates) -> list[str]:
    """The theorems that say something about this memory."""
    r, found = distance if rounds is None else rounds, []
    own = _records().get((distance, "uneven")) if noise == SD6 else None
    if own and p <= own.limit and r <= MOST_ROUNDS:
        found.append(f"surface_memory({distance})")
    if p <= _every(noise).limit and fits(distance, r):
        found.append(_every_name(noise))
    return found


def _plain(x: float | Fraction) -> str:
    """1/2000 stays a fraction, and 1e-12 is easier to read as this."""
    x = x if isinstance(x, Fraction) else Fraction(str(x))
    power = len(str(x.denominator)) - 1
    if x.denominator == 10**power and power > 4:
        return f"{x.numerator}e-{power}"
    return str(x)


def _shown(x: Fraction, up: bool) -> str:
    """With three digits, rounded to the safe side."""
    from ._exact import rounded

    return f"{float(rounded(x, up, 3)):.2e}"


def _picture(
    title: str,
    ends: Mapping[int, tuple[Fraction, Fraction]],
    says: Mapping[str, str],
    goal: float | None = None,
) -> Summary:
    from ..summary import Summary

    found = Summary(title, x="distance d", says=dict(says), even=True, goal=goal)
    return found.proved("", {float(d): pair for d, pair in ends.items()})


def distance_for(
    rate: float | str | Fraction,
    p: float | str | Fraction,
    rounds: int | None = None,
    noise: Model = SD6NoiseModel,
) -> Distances:
    """The smallest distance of the rotated surface code that is proved to have at most this logical error rate.

    ::

        from scalerqec.certify import distance_for

        found = distance_for(1e-12, p=1e-4)
        print(found)      # 11 is enough, and 9 is not: both are proved
        found.distance    # 11
        distance_for(1e-12, p=1e-4, noise=SI1000NoiseModel)

    It is an answer from the theorems of `surface_memory` and `every_surface_memory`, without a sample. No Lean is needed for it.

    Args:
        rate: The largest logical error rate of the whole memory.
        p: The strength of the noise, up to 1/580 for SD6.
        rounds: The rounds of the memory. Without it, as many as the distance.
        noise: From p to the noise, as in `every_surface_memory`.

    Raises:
        ValueError: If nothing is proved for so much noise, or if the rate is not between 0 and 1.
    """
    rate, p = (x if isinstance(x, Fraction) else Fraction(str(x)) for x in (rate, p))
    rates = rates_of(noise)
    every = _every(rates)
    if not 0 < rate < 1:
        raise ValueError(f"the rate must be between 0 and 1, and not {rate}")
    if not 0 < p <= every.limit:
        raise ValueError(
            f"the upper ends are proved for p up to {every.limit} = {float(every.limit):.2%}, and not for p = {float(p):g}"
        )
    if rounds is not None and rounds < 1:
        raise ValueError(f"a memory has 1 round or more, and not {rounds}")
    enough, small, unknown = None, [], []
    d = 3
    while names := _names(d, p, rounds, rates):
        r = d if rounds is None else rounds
        value, name = min((_ends_of(x, d, p, rounds, rates)[1], x) for x in names)
        if value <= rate:
            enough = Bound(d, r, value, name)
            break
        low = max(
            Bound(
                d,
                r,
                every.least(p, d, r) if x == _every_name(rates) else surface_memory(d).least(p, r),
                x,
                every=True,
            )
            for x in names
        )
        own = max(Bound(d, r, _ends_of(x, d, p, rounds, rates)[0], x) for x in names)
        if low.value > rate:
            small.append(low)
        elif own.value > rate:
            small.append(own)
        else:
            unknown.append(d)
        d += 2
    return Distances(
        rate, p, rates, rounds, enough, tuple(small), tuple(unknown), None if enough else d - 2
    )
