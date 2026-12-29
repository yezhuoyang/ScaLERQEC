"""How often a shot of a memory with an injected state is kept, as a file for Lean.

A shot counts only if no detector of its rounds fires. The assertion has the memory as a program in LogicalQ, its noise at one value of p, and both ends of ℙ[ d = 0 ], where d are these
detectors. There is no decoder.

This probability is the mean over all sets χ of detectors of a product over the places of errors, with the factor 1 − 2·ℙ[ the error flips an odd number of the detectors in χ ].
The kernel does this sum one place after the other, in a table with a bit for each part of χ that later places need, too.

Python finds the numbers in this file: what each error flips, and the steps of the sum. Lean checks all of them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property

import stim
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
from scalerqec.logicalq._noise_on import NoisyCircuit


@dataclass(frozen=True)
class Share(Near):
    """An assertion about how often no detector of the rounds fires.

    Attributes:
        digits: Both ends have so many digits after the point.
    """

    digits: int = 10

    large = False
    what = "ℙ[ d = 0 ]"
    decoders = "none"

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

    @property
    def _derivation(self) -> list[tuple[str, str, str]]:
        """The lines: the fact, its text, and the proof."""
        flow = f"{{ any state }} L, s, e ← {self.title}(0) with errors T {{ d = ∂T }}"
        out = [(".flow", flow, "H_flow_known (V := V) known shared")]
        for x, name, sign, side in ((self.low, ".ge", "≥", "l"), (self.high, ".le", "≤", "r")):
            proof = f"H_sum_zeros sum.1 sum.2 (.in{side} ⟨rfl, by norm_num [Rate.at]⟩)"
            out.append((f".often {name} {_number(x)}", f"ℙ[ ∂T = 0 ] {sign} {_tenths(x)}", proof))
        return out

    @cached_property
    def lean(self) -> str:
        """The file: the memory, the noise, and the theorem."""
        noisy = self.noisy_memory
        parts = [self._memory, str(noisy.proof.lean)]
        imports = dict.fromkeys(
            x for text in parts for x in re.findall(r"^import .*$", text, re.MULTILINE)
        )
        memory, noise = (
            re.sub(r"^(set_option|import) .*\n", "", text, flags=re.MULTILINE).strip()
            for text in parts
        )
        p, lines = _rate(self.p), self._derivation
        value = f"{self.p.numerator} / {self.p.denominator}"
        text = [
            *imports,
            "import LogicalQ.SpectrumRun",
            "set_option autoImplicit false",
            "set_option Elab.async false",
            "set_option maxRecDepth 1000000",
            "",
            memory,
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
            f'  runs := [{{ calls := [{{ returns := [⟨"L", none⟩, ⟨"s", none⟩, ⟨"e", none⟩], calls := "{self.title}", takes := ["0"], '
            f"program := .memory LogicalQ.Checked.memory {self.rounds} }}] }}]",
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
            "theorem right : assertion.Right := Experiment.right_one rfl LogicalQ.Checked.begins LogicalQ.Checked.keeps LogicalQ.Checked.ends (by decide +kernel)",
            *(f"def fact{i} : KeptFact := {fact}" for i, (fact, _, _) in enumerate(lines, 1)),
            '#guard assertion.shareAbout = ["T ≔ the errors that happen", "∂T ≔ the bits of d that T flips"]',
            f"#guard [{', '.join(f'fact{i + 1}' for i in range(len(lines)))}].map (·.shareText assertion) = {_strings([x for _, x, _ in lines])}",
            "",
            *_proved([(proof, False) for _, _, proof in lines], "assertion found errors"),
            f"/-- **{self.name}**, from these lines, by Born's rule -/",
            f"theorem {self.name} : assertion.Holds :=",
            f"  assertion.holds_share found (den := {self.unit}) (t := 1 / {self.p.denominator}) rfl rfl same known shared Noise.Checked.fits rfl rfl rfl (by norm_num) (by norm_num) (by norm_num)",
            "    (fun V h => by simpa [names, Terms.Right] using value V h) (by simp)",
            f"    (fun V _ => {_each('line2 V', 'line3 V')}) right",
            "",
            f"#print axioms {self.name}",
            "end LogicalQ.Stated",
            "",
        ]
        return "\n".join(text)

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


NOTES = ("DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS")
