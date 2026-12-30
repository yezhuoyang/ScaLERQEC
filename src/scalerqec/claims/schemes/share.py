"""How often a shot of a memory with an injected state is kept, as a file for Lean.

A shot counts only if no detector of its rounds fires. The assertion has the memory as a program in LogicalQ, its noise with the parameter p, and both ends of ℙ[ d = 0 ], where d are
these detectors. There is no decoder. Both ends are written for every p up to the largest one:

    P₀·(1 + H₁·p + H₂·p² + …) ≤ ℙ[ d = 0 ] ≤ P₀·(1 + H₁·p + H₂·p² + … + K·p⁷)

P₀ is a product of factors such as (1 − p)³⁷⁵, and all numbers are positive. Each published value of p is a short theorem from this one.

The probability is the mean over all sets χ of detectors of a product over the places of errors, with the factor 1 − 2·ℙ[ the error flips an odd number of the detectors in χ ].
The kernel does this sum one place after the other, in a table with a bit for each part of χ that later places need, too. It does it twice: with p = −L·2^b, where the digits of the
result are the numbers Hₖ, and at the largest p, which gives the last number K.

Python finds the numbers in this file: what each error flips, the steps of the sum, and the digits. Lean checks all of them.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property

import stim

from ...certify import _kept, _spectrum, _spectrum_curve
from ...logicalq import Noise, Program
from ...logicalq._noise_on import NoisyCircuit
from ..derived import Read, read_back
from ..edges import shares_of
from . import outputs
from .form import AtP, EveryP
from .kept import timed
from .near import (
    Near,
    Shares,
    _commas,
    _each,
    _limits,
    _lines,
    _proved,
    _runs,
    _set,
    _strings,
    _table,
    _tenths,
)

ROWS = 2000


class Often(EveryP):
    """What all these assertions have: the sum over all sets of detectors, and both ends for every p.

    Attributes:
        name: The name of the theorem.
        p: The largest value of p.
        published: The values of p for which there is a theorem with numbers.
        digits: These numbers have so many digits after the point.
        unit: The shares are parts of 1/unit at the largest p.
        several: The ends have so many numbers Hₖ, and the upper one has one more. Fewer of them need less memory, and then the ends are not as close.
    """

    name: str
    p: Fraction
    published: tuple[Fraction, ...]
    digits: int
    unit: int
    several: int

    what = "ℙ[ d = 0 ]"
    joint = " ∧ "

    @property
    def detectors(self) -> Sequence[Sequence[int]]:
        """The results whose sum is each bit of d."""
        raise NotImplementedError

    @property
    def shares(self) -> Shares:
        """What the errors of each place flip."""
        raise NotImplementedError

    @property
    def reads(self) -> str:
        """The bits of d for Lean."""
        raise NotImplementedError

    @property
    def lean(self) -> str:
        """The file: the program, the noise, and the theorem."""
        raise NotImplementedError

    @cached_property
    def curve(self) -> _spectrum_curve.Curve:
        """The sum over all sets of detectors."""
        if self.p.numerator != 1:
            raise ValueError("the largest p has to be 1/n")
        table = _kept.Table(self.unit, len(self.detectors), tuple(map(tuple, self.shares)))
        return _spectrum_curve.kept_curve(table, self.unit // self.p.denominator, self.several)

    @cached_property
    def points(self) -> dict[Fraction, Point]:
        """The theorems with numbers, by the value of p."""
        names = (f"{self.name}_{str(float(p)).replace('.', '_')}" for p in self.published)
        return {p: Point(name, self, p) for name, p in zip(names, self.published, strict=True)}

    def ends(self, p: Fraction) -> tuple[Fraction, Fraction]:
        """Both ends at this p, rounded outward."""
        return self.curve.ends(p, self.digits)

    def _head(self) -> list[str]:
        """The block of the assertion: what begins, and what the program gives."""
        raise NotImplementedError

    def _written(self, name: str, range_: str, ends: list[str]) -> str:
        """The assertion as people read it, with this range of p and these ends."""
        first, *rest = self._head()
        return "\n".join([f"theorem {name} (p : ℝ)", range_, first, *ends, *rest, "no decoder"])

    @property
    def spec(self) -> str:
        """The assertion as people read it. Lean compares this text with the one that it writes itself."""
        low, high = (_end(self.curve, x) for x in (self.curve.low, self.curve.high))
        ends = [f"{{ {low}", f"  ≤ {self.what} ≤", f"  {high} }}"]
        return self._written(self.name, f"0 ≤ p ≤ {self.p}", ends)

    @property
    def _sum_lines(self) -> list[str]:
        """Both sums over all sets of detectors, for Lean."""
        of, bits = self.curve, _spectrum.BITS
        parts = [f"steps{k}" for k in range(1, len(of.parts) + 1)]
        steps = " ++ (".join(parts) + ")" * (len(parts) - 1)
        return [
            "/-! The sum over all sets of detectors, one place after the other -/",
            *(
                f"def {name} : List Noise.Spectrum.Step := {_lines([_spectrum.step_text(x) for x in part])}"
                for name, part in zip(parts, of.parts, strict=True)
            ),
            "-- the value at the largest p, and the digits",
            f"sum_tables most {_spectrum.WIDTH} {bits} {bits} {' '.join(parts)}",
            f"{'wide_' * of.wide}digit_tables digits {of.width} {of.modulus} {of.digit} {' '.join(parts)}",
            "/-- The places of the circuit are sorted for this sum: they are dealt to two lists, once for each number. -/",
            f"def deals : List ℕ := {_lines([str(x) for x in of.deals])}",
            "/-- The unit of the shares, the largest p, and how many places have each rate -/",
            f'def curve : Curved := ⟨"p", {of.unit}, {of.largest}, kinds, {[*of.units]}, shares⟩',
            f"theorem places : Noise.Spectrum.matched shares ({steps}) deals = true := by decide +kernel",
        ]

    @property
    def read(self) -> Read:
        """The derivation line by line. Both ends come from one theorem, so its proof is read in the place of its name."""
        found = re.search(r"^  H_curve .*$", self.derived, re.MULTILINE)
        assert found
        return read_back(
            re.sub(r"^  \(ends V h\)\.[12]$", found[0], self.derived, flags=re.MULTILINE)
        )

    def _lines_of(self, flow: str) -> list[tuple[str, str, str]]:
        """The lines: the fact, its text, and the proof."""
        of, numbers = self.curve, self.curve.numbers
        x = f"(p/{of.unit})" if of.unit > 1 else "p"
        kernel = "(by decide +kernel)"
        return [
            (".flow", flow, "H_flow_known (V := V) known shared"),
            (
                f".numbers {[*numbers]}",
                f"ℙ[ ∂T = 0 ] = P₀·(N₀ + N₁·{x} + N₂·{x}² + …),  all Nₖ ≥ 0,  N₀, …, N{str(len(numbers) - 1).translate(LOWERED)} = {', '.join(map(str, numbers))}",
                f"H_digits (c := curve) (t := {_spectrum.BITS}) (b := {of.digit}) shared places {kernel} {kernel} rfl {kernel} {kernel} {kernel} digits {kernel}",
            ),
            (
                f".top (.num {of.top[0]} {of.top[1]})",
                f"ℙ[ ∂T = 0 ] ≤ {_tenths(Fraction(of.top[0], 10 ** of.top[1]))}  for p = 1/{of.largest}",
                f"H_top (c := curve) (q := ({of.top[0]}, {of.top[1]})) shared places rfl {kernel} most {kernel}",
            ),
            *(
                (
                    f".often .{which} {name}",
                    f"ℙ[ ∂T = 0 ] {sign} {_end(of, end)}",
                    f"(ends V h).{side}",
                )
                for which, name, sign, end, side in (
                    ("ge", "low", "≥", of.low, 1),
                    ("le", "high", "≤", of.high, 2),
                )
            ),
        ]

    def _file(
        self, program: str, noisy: NoisyCircuit, runs: str, flow: str, right: str = ""
    ) -> str:
        """The file for Lean.

        Args:
            program: The text with the program and its proof.
            noisy: The program with its noise.
            runs: The calls of the assertion.
            flow: What the errors of the program flip, as people read it.
            right: Proves that the program is right, if this is a part of the assertion.
        """
        parts = [program, str(noisy.proof.lean)]
        imports = dict.fromkeys(
            x for text in parts for x in re.findall(r"^import .*$", text, re.MULTILINE)
        )
        program, noise = (
            re.sub(r"^(set_option|import) .*\n", "", text, flags=re.MULTILINE).strip()
            for text in parts
        )
        of, lines, n = self.curve, self._lines_of(flow), len(noisy.resting)
        low, high, kinds = (str([*x])[1:-1] for x in (of.low, of.high, of.kinds))
        about = [
            "T ≔ the errors that happen",
            "∂T ≔ the bits of d that T flips",
            f"P₀ ≔ {_none(of)}",
        ]
        proofs = _proved([(proof, "h)" in proof) for _, _, proof in lines], "assertion found curve")
        ends = [
            "theorem ends (V : Values) (h : assertion.InRange V) : fact4.Holds assertion found curve V ∧ fact5.Holds assertion found curve V :=",
            f"  H_curve (K := {of.last}) (top := ({of.top[0]}, {of.top[1]})) (line2 V) (line3 V) (by decide +kernel) ((Experiment.inside rfl V).1 h)",
            "",
        ]
        fourth = proofs.index(
            "theorem line4 (V : Values) (h : assertion.InRange V) : fact4.Holds assertion found curve V :="
        )
        text = [
            *imports,
            "import LogicalQ.CurveShare",
            *["import LogicalQ.SpectrumWide"] * of.wide,
            "set_option autoImplicit false",
            "set_option Elab.async false",
            "set_option maxRecDepth 1000000",
            "",
            program,
            "",
            noise,
            "",
            "namespace LogicalQ.Stated",
            "open Noise",
            "/-- How many places have an error with the probability a·p/b: `(a, b, how many)` -/",
            f"abbrev kinds : List (ℕ × ℕ × ℕ) := [{kinds}]",
            "/-- Both ends. `(n, d)` is the number n/10ᵈ. -/",
            f'abbrev low : Rate := .curve "p" kinds [{low}]',
            f'abbrev high : Rate := .curve "p" kinds [{high}]',
            "/-- The assertion. It has no event: `L = L` always holds. -/",
            f"def assertion : Experiment {n} where",
            f'  name := "{self.name}"',
            '  numbers := ["p"]',
            f'  range := [[.num 0 0, .name "p", .div (.num 1 0) (.num {of.largest} 0)]]',
            "  input := []",
            "  event := .unequal (.is (.all 0)) (.is (.all 0))",
            "  ends := []",
            f"  runs := {runs}",
            "  noise := Noise.Checked.model",
            "  data := Noise.Checked.data",
            "  resting := Noise.Checked.resting",
            "  circuit := Noise.Checked.circuit",
            "  whose := .kept [(.ge, low), (.le, high)]",
            f"  reads := {self.reads}",
            "",
            "/-- What the proof uses. -/",
            "def found : Found where",
            "  given := (clean (unroll Noise.Checked.circuit)).map fun _ => []",
            f"  asked := {{ bits := {self.detectors}, parts := [⟨[], [], []⟩], event := .unequal 0 }}",
            "  operators := []",
            "  places := []",
            "  errors := 1",
            "  parts := 1",
            '  parameter := "p"',
            f"  most := (1, {of.largest})",
            "  graph := []",
            "",
            "-- This text is the one that people read.",
            f"#guard assertion.curveText = {_strings(self.spec.splitlines())}",
            "theorem same : found.same assertion = true := by decide +kernel",
            "theorem known : found.known assertion = true := Found.known_of (by decide +kernel)",
            f"/-- For each place of an error: what its errors flip, and their shares of p/{of.unit}. -/",
            *_rows(self.shares),
            f'theorem shared : found.shared assertion [("p", 1, 1, 1)] {_limits(self.shares, self.unit, self.p)} shares = true := by decide +kernel',
            *self._sum_lines,
            "",
            *([f"theorem right : assertion.Right := {right}"] if right else []),
            *(f"def fact{i} : CurveFact := {fact}" for i, (fact, _, _) in enumerate(lines, 1)),
            f"#guard assertion.curveAbout curve = {_strings(about)}",
            f"#guard [{', '.join(f'fact{i + 1}' for i in range(len(lines)))}].map (·.text assertion curve) = {_strings([x for _, x, _ in lines])}",
            "",
            *proofs[:fourth],
            *ends,
            *proofs[fourth:],
            f"/-- **{self.name}**, for every p, from these lines, by Born's rule -/",
            f"theorem {self.name} : assertion.Holds :=",
            "  assertion.holds_curve found curve rfl rfl same known shared Noise.Checked.fits rfl rfl (fun V h => by simpa using (Experiment.inside rfl V).1 h) (fun _ _ => rfl) (by simp)",
            f"    (fun V h => {_each('line4 V h', 'line5 V h')})" + " right" * bool(right),
            *(line for one in self.points.values() for line in one.lines(n)),
            "",
            f"#print axioms {self.name}",
            "end LogicalQ.Stated",
            "",
        ]
        return "\n".join(text)


@dataclass(frozen=True)
class Point(AtP):
    """The same assertion at one p, with numbers as its ends. It is a theorem in the file of the curve."""

    of: Often

    @cached_property
    def ends(self) -> tuple[Fraction, Fraction]:
        """Both ends, rounded outward."""
        return self.of.ends(self.p)

    @property
    def spec(self) -> str:
        """The assertion as people read it."""
        low, high = (f"{float(x):.{self.of.digits}f}" for x in self.ends)
        ends = [f"{{ {low} ≤ {self.what} ≤ {high} }}"]
        return self.of._written(self.name, f"p = {self.p}", ends)

    def lines(self, qubits: int) -> list[str]:
        """The theorem for Lean."""
        p = f"(.div (.num {self.p.numerator} 0) (.num {self.p.denominator} 0))"[1:-1]
        digits = self.of.digits
        few, many = (f"(.num {int(x * 10**digits)} {digits})" for x in self.ends)
        at = "at_" + self.name
        return [
            "",
            f'def {at} : Experiment {qubits} := assertion.with "{self.name}" [[{p}, .name "p", {p}]] [(.ge, {few}), (.le, {many})]',
            f"#guard {at}.shareText = {_strings(self.spec.splitlines())}",
            f"/-- **{self.name}**, from the curve -/",
            f"theorem {self.name} : {at}.Holds := Experiment.holds_point {self.of.name} curve rfl rfl rfl (by decide +kernel) (by decide +kernel)",
        ]


LOWERED = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
RAISED = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _rows(shares: Shares) -> list[str]:
    """This table for Lean. A long one has parts, because the interpreter puts all rows of a list on its stack."""
    parts = [shares[i : i + ROWS] for i in range(0, len(shares), ROWS)]
    if len(parts) == 1:
        return [f"def shares : Shares := {_table(shares)}"]
    names = [f"shares{i}" for i in range(1, len(parts) + 1)]
    return [
        *(
            f"def {name} : Shares := {_table(part)}"
            for name, part in zip(names, parts, strict=True)
        ),
        f"def shares : Shares := {' ++ '.join(names)}",
    ]


def _none(of: _spectrum_curve.Curve) -> str:
    return none_text(of.kinds)


def none_text(kinds: Sequence[tuple[int, int, int]]) -> str:
    """``(1 − p/10)⁵⁰⁰·(1 − p)¹⁴⁹·(1 − 2·p)¹²³``: the probability of no error, if so many places have the rate a·p/b."""
    out = []
    for a, b, many in kinds:
        rate = ("p" if a == 1 else f"{a}·p") + ("" if b == 1 else f"/{b}")
        out.append(f"(1 − {rate}){str(many).translate(RAISED)}")
    return "·".join(out)


def _end(of: _spectrum_curve.Curve, numbers: Sequence[_spectrum_curve.Decimal]) -> str:
    """``(1 − p)³⁷⁵·(1 + 49.0666·p + 1868.82·p² + …)``, as Lean writes it."""
    return f"{_none(of)}·({sum_text(numbers)})"


def sum_text(numbers: Sequence[_spectrum_curve.Decimal]) -> str:
    """``1 + 49.0666·p + 1868.82·p² + …``, as Lean writes it."""
    out = []
    for k, (n, d) in enumerate(numbers):
        if n:
            digits = f"{n:0{d + 1}d}"
            number = f"{digits[:-d]}.{digits[-d:]}" if d else digits
            power = "p" if k == 1 else f"p{str(k).translate(RAISED)}"
            out.append(number if k == 0 else power if number == "1" else f"{number}·{power}")
    return " + ".join(out)


@dataclass(frozen=True)
class Share(Often, Near):
    """An assertion about how often no detector of the rounds fires.

    Attributes:
        published: The values of p for which there is a theorem with numbers.
        digits: These numbers have so many digits after the point.
    """

    published: tuple[Fraction, ...] = ()
    digits: int = 7
    several: int = _spectrum_curve.NUMBERS

    @cached_property
    def detectors(self) -> list[list[int]]:
        """The results whose sum is each detector of the rounds."""
        known, m, _ = self.seen
        return self.bits[0][: len(known) + (self.rounds - 1) * m]

    @cached_property
    def _bare(self) -> stim.Circuit:
        """The memory without noise and without its detectors."""
        return stim.Circuit("\n".join(str(op) for op in self.plain if op.name not in NOTES))

    @cached_property
    def noisy_memory(self) -> NoisyCircuit:
        """The memory with its noise."""
        return self.noisy(self._bare)

    @cached_property
    def shares(self) -> Shares:
        """What the errors of each place flip: only the detectors of the rounds."""
        circuit = self._bare.copy()
        count = circuit.num_measurements
        for bits in self.detectors:
            circuit.append("DETECTOR", [stim.target_rec(b - 1 - count) for b in bits])
        rows = [[(v, r * self.unit) for v, r in row] for row in shares_of(self.noisy(circuit))]
        if any(k.denominator > 1 for row in rows for _, k in row):
            raise ValueError(f"1/{self.unit} is no common unit of the shares")
        return [[(v, int(k)) for v, k in row] for row in rows]

    def _head(self) -> list[str]:
        known, m, last_ = self.seen
        first, many = last_[0], len(last_)
        assert self.rounds == 2
        (memory,) = re.findall(r"def code1 : Rows where\n  name := \"(.*?)\"", self._memory)[:1]
        state, last = ("X̄", "") if first == 0 else ("Z̄", f" + {first}")
        gets = [
            *(f"s[0, i] | i ∈ {{{a}..{b}}}" if a < b else f"s[0, {a}]" for a, b in _runs(known)),
            f"s[0, i] ⊕ s[1, i] | i ∈ {{0..{m - 1}}}",
        ]
        begins = "" if known == last_ else f" and S[i](q) = 1 | i ∈ {_set(known)}"
        of_noise = "\n".join(self._noise)
        return f"""\
{{ any state }}
L, s, e ← {self.title}(0)
  q : {memory}, one logical qubit, prepared with {state}(q) = 1{begins}
  (−1)^s[r, i] ≔ S[i](q), measured in round r | r ∈ {{0..1}}, i ∈ {{0..{m - 1}}}
  (−1)^L ≔ {state}(q), measured at the end
  (−1)^e[i] ≔ (−1)^s[1, i{last}] · S[i{last}](q), measured at the end | i ∈ {{0..{many - 1}}}
{of_noise}
{_commas("d ≔ ", gets)}""".splitlines()

    @property
    def reads(self) -> str:
        """The detectors of the rounds for Lean."""
        known, m, _ = self.seen
        rows = [
            f'.all "i" {a} {b - a} fun i => .is (.part 1 i)'
            if a < b
            else f".one (.is (.part 1 {a}))"
            for a, b in _runs(known)
        ]
        rows.append(f'.all "i" 0 {m - 1} fun i => .xor (.is (.part 1 i)) (.is (.part 1 ({m} + i)))')
        return f'.rows "d" [{", ".join(rows)}]'

    @cached_property
    def lean(self) -> str:
        """The file: the memory, the noise, and the theorem."""
        runs = (
            f'[{{ calls := [{{ returns := [⟨"L", none⟩, ⟨"s", none⟩, ⟨"e", none⟩], calls := "{self.title}", takes := ["0"], '
            f"program := .memory LogicalQ.Checked.memory {self.rounds} }}] }}]"
        )
        return self._file(
            self._memory,
            self.noisy_memory,
            runs,
            f"{{ any state }} L, s, e ← {self.title}(0) with errors T {{ d = ∂T }}",
            "Experiment.right_one rfl LogicalQ.Checked.begins LogicalQ.Checked.keeps LogicalQ.Checked.ends (by decide +kernel)",
        )


@dataclass(frozen=True)
class Prepared(Often):
    """An assertion about how often a program that prepares a state is kept: one with time steps, that gives a block `q` and the results `s[k, i]` of its rounds.

    Attributes:
        name: The name of the theorem.
        program: The program. Its specification says which results or sums of results are 0 without errors.
        noise: The noise. The value of p is in it.
        p: The same value, the largest p of the theorem.
        published: The values of p for which there is a theorem with numbers.
        counts: Only these checks count. None for all.
        digits: These numbers have so many digits after the point.
    """

    name: str
    program: Program
    noise: Noise
    p: Fraction
    published: tuple[Fraction, ...] = ()
    counts: frozenset[int] | None = None
    digits: int = 7
    several: int = _spectrum_curve.NUMBERS

    @property
    def title(self) -> str:
        """``Hook(5, 2, 1)``: the program with its numbers."""
        return f"{self.head}({', '.join(map(str, self.program.numbers.values()))})"

    @property
    def head(self) -> str:
        """The name of the program."""
        return self.program.definition.name

    @cached_property
    def _names(self) -> list[str]:
        return [n for typed in self.program.cases[0].returned for n in typed.names]

    @cached_property
    def rows(self) -> list[tuple[tuple[int, ...], int, int]]:
        """The bits of d: ``s[0, i]`` or ``s[0, i] ⊕ s[1, i]`` as the rounds, the first i, and how many more i there are."""
        out: list[tuple[tuple[int, ...], int, int]] = []
        for line in self.program.instances:
            if str(line.before) != "1" or not (found := SIGN.fullmatch(str(line.after))):
                continue
            bits = [(int(k), int(i)) for k, i in BIT.findall(found[1])]
            (check,) = {i for _, i in bits}
            if self.counts is not None and check not in self.counts:
                continue
            rounds = tuple(k for k, _ in bits)
            if out and out[-1][0] == rounds and out[-1][1] + out[-1][2] + 1 == check:
                out[-1] = rounds, out[-1][1], out[-1][2] + 1
            else:
                out.append((rounds, check, 0))
        return out

    @property
    def _checks(self) -> int:
        """How many checks a round has."""
        return len(outputs.block(self.program).code.checks)

    @cached_property
    def detectors(self) -> list[list[int]]:
        """The results whose sum is each bit of d."""
        return [
            [1 + self._numbers[k * self._checks + i] for k in rounds]
            for rounds, first, more in self.rows
            for i in range(first, first + more + 1)
        ]

    @cached_property
    def _numbers(self) -> list[int]:
        """The number of the measurement that each bit of s is."""
        return outputs.numbers(self.program, "s")

    @cached_property
    def plain(self) -> stim.Circuit:
        """The program without noise, with its time steps."""
        ops = [
            op
            for op in self.program.trial(unproved=True).circuit().flattened()
            if op.name not in (*NOTES, "MPP")
        ]
        return stim.Circuit("\n".join(map(str, ops)))

    @cached_property
    def noisy(self) -> NoisyCircuit:
        """The program with its noise."""
        return self.noise.on(self.plain)

    @cached_property
    def _found(self) -> tuple[int, Shares]:
        circuit = self.plain.copy()
        count = circuit.num_measurements
        for bits in self.detectors:
            circuit.append("DETECTOR", [stim.target_rec(b - 1 - count) for b in bits])
        rows = shares_of(self.noise.on(circuit))
        unit = math.lcm(*((k / self.p).denominator for row in rows for _, k in row))
        unit *= self.p.denominator
        return unit, [[(v, int(k * unit)) for v, k in row] for row in rows]

    @property
    def unit(self) -> int:  # type: ignore[override]
        """The shares are parts of 1/unit at the largest p."""
        return self._found[0]

    @property
    def shares(self) -> Shares:
        """What the errors of each place flip."""
        return self._found[1]

    @property
    def _call(self) -> str:
        return f"{', '.join(self._names)} ← {self.title}()"

    def _head(self) -> list[str]:
        gets = []
        for rounds, first, more in self.rows:
            i = "i" if more else first
            row = " ⊕ ".join(f"s[{k}, {i}]" for k in rounds)
            gets.append(f"{row} | i ∈ {{{first}..{first + more}}}" if more else row)
        return f"""\
{{ any state }}
{self._call}
  q : {outputs.block(self.program).code.name}, one logical qubit
{self.noise.name.partition("(")[0]}(p)
{_commas("d ≔ ", gets)}""".splitlines()

    @property
    def reads(self) -> str:
        """The bits of d for Lean."""
        place, rows = self._names.index("s"), []
        for rounds, first, more in self.rows:
            bits = [
                (
                    f"(.is (.part {place} ({k * self._checks} + i)))"
                    if k
                    else f"(.is (.part {place} i))"
                )
                if more
                else f"(.is (.part {place} {k * self._checks + first}))"
                for k in rounds
            ]
            tree = bits[0]
            for x in bits[1:]:
                tree = f"(.xor {tree} {x})"
            rows.append(f'.all "i" {first} {more} fun i => {tree}' if more else f".one {tree}")
        return f'.rows "d" [{", ".join(rows)}]'

    @cached_property
    def lean(self) -> str:
        """The file: the program with its time steps, the noise, and the theorem."""
        given = ", ".join(f'⟨"{n}", none⟩' for n in self._names)
        runs = (
            f'[{{ calls := [{{ returns := [{given}], calls := "{self.title}", takes := [], '
            f"program := .timed Checked.program Checked.steps }}] }}]"
        )
        return self._file(
            timed(self.program),
            self.noisy,
            runs,
            f"{{ any state }} {self._call} with errors T {{ d = ∂T }}",
        )


SIGN = re.compile(r"\(−1\)\^(\w+\[\d+, \d+\]|\([^()]*\))")
BIT = re.compile(r"s\[(\d+), (\d+)\]")
NOTES = ("DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS")
