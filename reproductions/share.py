"""How often a shot of a memory with an injected state is kept, as a file for Lean.

A shot counts only if no detector of its rounds fires. The assertion has the memory as a program in LogicalQ, its noise at one value of p, and both ends of ℙ[ d = 0 ], where d are these
detectors. There is no decoder.

This probability is the mean over all sets χ of detectors of a product over the places of errors, with the factor 1 − 2·ℙ[ the error flips an odd number of the detectors in χ ].
The kernel does this sum one place after the other, in a table with a bit for each part of χ that later places need, too.

Python finds the numbers in this file: what each error flips, and the steps of the sum. Lean checks all of them.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property

import stim
from kept import timed
from near import (
    Near,
    Shares,
    _commas,
    _each,
    _limits,
    _lines,
    _number,
    _proved,
    _rate,
    _runs,
    _set,
    _strings,
    _table,
    _tenths,
)

from scalerqec.certify import _kept, _spectrum
from scalerqec.claims.edges import shares_of
from scalerqec.logicalq import Noise, Program
from scalerqec.logicalq._meaning import Measure, Plus, Prepare
from scalerqec.logicalq._noise_on import NoisyCircuit


class Often:
    """What all these assertions have: the sum over all sets of detectors, and both ends.

    Attributes:
        name: The name of the theorem.
        p: The value of p.
        digits: Both ends have so many digits after the point.
        unit: The shares are parts of 1/unit.
        detectors: The results whose sum is each bit of d.
        shares: What the errors of each place flip.
        spec: The assertion as people read it.
        reads: The bits of d for Lean.
    """

    name: str
    p: Fraction
    digits: int
    unit: int
    detectors: Sequence[Sequence[int]]
    shares: Shares
    spec: str
    reads: str

    large = False
    what = "ℙ[ d = 0 ]"
    decoders = "none"

    @cached_property
    def sum(self) -> _spectrum.Spectrum:
        """The sum over all sets of detectors."""
        table = _kept.Table(self.unit, len(self.detectors), tuple(map(tuple, self.shares)))
        return _spectrum.kept_share(table, self.digits)

    @property
    def often(self) -> tuple[Fraction, Fraction]:
        """Both ends, rounded outward."""
        return self.sum.kept

    @property
    def low(self) -> Fraction:
        return self.often[0]

    @property
    def high(self) -> Fraction:
        return self.often[1]

    @property
    def _sum_lines(self) -> list[str]:
        """The sum over all sets of detectors, for Lean."""
        w, t = _spectrum.WIDTH, _spectrum.BITS
        parts = [f"steps{k}" for k in range(1, len(self.sum.parts) + 1)]
        low, high = (f"({x.numerator} / {x.denominator})" for x in self.often)
        steps = " ++ (".join(parts) + ")" * (len(parts) - 1)
        many = sum(map(len, self.sum.parts))
        return [
            "/-! The sum over all sets of detectors, one place after the other -/",
            *(
                f"def {name} : List Noise.Spectrum.Step := {_lines([_spectrum.step_text(x) for x in part])}"
                for name, part in zip(parts, self.sum.parts, strict=True)
            ),
            f"sum_tables total {w} {t} {t} {' '.join(parts)}",
            "/-- The places of the circuit are sorted for this sum: they are dealt to two lists, once for each number. -/",
            f"def deals : List ℕ := {_lines([str(x) for x in self.sum.deals])}",
            f"theorem ready : Noise.Spectrum.ready {w} {t} {t} errors ({steps}) deals = true := by decide +kernel",
            f"theorem sum : {low} ≤ zeros errors ∧ zeros errors ≤ {high} :=",
            f"  Noise.Spectrum.zeros_ends ready total (by norm_num) (by rw [show ({steps}).length = {many} by decide +kernel]; norm_num)",
        ]

    def _lines_of(self, flow: str) -> list[tuple[str, str, str]]:
        """The lines: the fact, its text, and the proof."""
        out = [(".flow", flow, "H_flow_known (V := V) known shared")]
        for x, name, sign, side in ((self.low, ".ge", "≥", "l"), (self.high, ".le", "≤", "r")):
            proof = f"H_sum_zeros sum.1 sum.2 (.in{side} ⟨rfl, by norm_num [Rate.at]⟩)"
            out.append((f".often {name} {_number(x)}", f"ℙ[ ∂T = 0 ] {sign} {_tenths(x)}", proof))
        return out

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
        p, lines = _rate(self.p), self._lines_of(flow)
        value = f"{self.p.numerator} / {self.p.denominator}"
        text = [
            *imports,
            "import LogicalQ.SpectrumRun",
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
            "/-- The assertion. It has no event: `L = L` always holds. -/",
            f"def assertion : Experiment {len(noisy.resting)} where",
            f'  name := "{self.name}"',
            '  numbers := ["p"]',
            f'  range := [[{p[1:-1]}, .name "p", {p[1:-1]}]]',
            "  input := []",
            "  event := .unequal (.is (.all 0)) (.is (.all 0))",
            "  ends := []",
            f"  runs := {runs}",
            "  noise := Noise.Checked.model",
            "  data := Noise.Checked.data",
            "  resting := Noise.Checked.resting",
            "  circuit := Noise.Checked.circuit",
            f"  whose := .kept [(.ge, {_number(self.low)}), (.le, {_number(self.high)})]",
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
            f"  most := ({self.p.numerator}, {self.p.denominator})",
            "  graph := []",
            "",
            "-- This text is the one that people read.",
            f"#guard assertion.shareText = {_strings(self.spec.splitlines())}",
            "theorem same : found.same assertion = true := by decide +kernel",
            "theorem known : found.known assertion = true := Found.known_of (by decide +kernel)",
            f"/-- For each place of an error: what its errors flip, and their shares of 1/{self.unit}. -/",
            f"def shares : Shares := {_table(self.shares)}",
            f'def names : Terms := [("p", {self.p.numerator}, 1, 1)]',
            f"theorem shared : found.shared assertion names {_limits(self.shares, self.unit, self.p)} shares = true := by decide +kernel",
            f"abbrev errors : LerProof.Circuit := asCircuit {self.unit} {len(self.detectors)} 1 shares",
            *self._sum_lines,
            f'theorem value (V : Values) (h : assertion.InRange V) : V.number "p" = {value} := by',
            "  have h := h _ (List.mem_singleton.2 rfl)",
            "  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h",
            "  obtain ⟨⟨a, -⟩, b, -⟩ := h",
            "  revert a b",
            "  values",
            "  exact fun a b => le_antisymm b a",
            "",
            *([f"theorem right : assertion.Right := {right}"] if right else []),
            *(f"def fact{i} : KeptFact := {fact}" for i, (fact, _, _) in enumerate(lines, 1)),
            '#guard assertion.shareAbout = ["T ≔ the errors that happen", "∂T ≔ the bits of d that T flips"]',
            f"#guard [{', '.join(f'fact{i + 1}' for i in range(len(lines)))}].map (·.shareText assertion) = {_strings([x for _, x, _ in lines])}",
            "",
            *_proved([(proof, False) for _, _, proof in lines], "assertion found errors"),
            f"/-- **{self.name}**, from these lines, by Born's rule -/",
            f"theorem {self.name} : assertion.Holds :=",
            f"  assertion.holds_share found (den := {self.unit}) (t := 1 / {self.p.denominator}) rfl rfl same known shared Noise.Checked.fits rfl rfl rfl (by norm_num) (by norm_num) (by norm_num)",
            "    (fun V h => by simpa [names, Terms.Right] using value V h) (by simp)",
            f"    (fun V _ => {_each('line2 V', 'line3 V')})" + " right" * bool(right),
            "",
            f"#print axioms {self.name}",
            "end LogicalQ.Stated",
            "",
        ]
        return "\n".join(text)


@dataclass(frozen=True)
class Share(Often, Near):
    """An assertion about how often no detector of the rounds fires.

    Attributes:
        digits: Both ends have so many digits after the point.
    """

    digits: int = 10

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

    @property
    def spec(self) -> str:
        """The assertion as people read it. Lean compares this text with the one that it writes itself."""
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
theorem {self.name} (p : ℝ)
p = {self.p}
{{ any state }}
{{ {_tenths(self.low)} ≤ ℙ[ d = 0 ] ≤ {_tenths(self.high)} }}
L, s, e ← {self.title}(0)
  q : {memory}, one logical qubit, prepared with {state}(q) = 1{begins}
  (−1)^s[r, i] ≔ S[i](q), measured in round r | r ∈ {{0..1}}, i ∈ {{0..{m - 1}}}
  (−1)^L ≔ {state}(q), measured at the end
  (−1)^e[i] ≔ (−1)^s[1, i{last}] · S[i{last}](q), measured at the end | i ∈ {{0..{many - 1}}}
{of_noise}
{_commas("d ≔ ", gets)}
no decoder"""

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
        p: The same value.
        counts: Only these checks count. None for all.
        digits: Both ends have so many digits after the point.
    """

    name: str
    program: Program
    noise: Noise
    p: Fraction
    counts: frozenset[int] | None = None
    digits: int = 10

    @property
    def title(self) -> str:
        """``Hook(5, 2, 1)``: the program with its numbers."""
        return f"{self.head}({', '.join(map(str, self.program.numbers.values()))})"

    @property
    def head(self) -> str:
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
        return len(self.program.cases[0].outputs["q"].code.checks)

    @cached_property
    def detectors(self) -> list[list[int]]:
        return [
            [1 + self._numbers[k * self._checks + i] for k in rounds]
            for rounds, first, more in self.rows
            for i in range(first, first + more + 1)
        ]

    @cached_property
    def _numbers(self) -> list[int]:
        """The number of the measurement that each bit of s is."""
        commands = [c for row in self.program.cases[0].timed for c in row.commands]
        # |0⟩ is a measurement and a correction, too, but its result has no name
        results = [
            isinstance(c, Measure) for c in commands if isinstance(c, (Measure, Prepare, Plus))
        ]
        return [sum(results[: b.of.bit_length() - 1]) for b in self.program.cases[0].outputs["s"]]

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
    def unit(self) -> int:
        return self._found[0]

    @property
    def shares(self) -> Shares:
        """What the errors of each place flip."""
        return self._found[1]

    @property
    def _call(self) -> str:
        return f"{', '.join(self._names)} ← {self.title}()"

    @property
    def spec(self) -> str:
        """The assertion as people read it. Lean compares this text with the one that it writes itself."""
        gets = []
        for rounds, first, more in self.rows:
            i = "i" if more else first
            row = " ⊕ ".join(f"s[{k}, {i}]" for k in rounds)
            gets.append(f"{row} | i ∈ {{{first}..{first + more}}}" if more else row)
        return f"""\
theorem {self.name} (p : ℝ)
p = {self.p}
{{ any state }}
{{ {_tenths(self.low)} ≤ ℙ[ d = 0 ] ≤ {_tenths(self.high)} }}
{self._call}
  q : {self.program.cases[0].outputs["q"].code.name}, one logical qubit
{self.noise.name.partition("(")[0]}(p)
{_commas("d ≔ ", gets)}
no decoder"""

    @property
    def reads(self) -> str:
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
