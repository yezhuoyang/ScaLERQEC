"""The rate of the shots that are kept, for every p, for a program that measures checks once and has no decoder. As a file for Lean.

A shot counts only if all results are 0. The noise is on each qubit before the program, with one number p. Then the share of the kept shots, and how likely it is that also no logical
qubit is flipped, are short sums of powers of x = 1 − 2·P, where P is how likely a qubit has an error that flips something: a product of bits that the errors of m places flip has the
mean x^m, and the errors flip none of the bits as often as the mean of all these products says. So the rate is a quotient of two polynomials.

Python finds the numbers in this file. Lean checks all of them.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property, reduce

import stim

from ...language.expressions import Expression
from ...logicalq import Noise, Program
from ...logicalq._algebra import Word
from ...logicalq._meaning import Block
from ...logicalq._noise_lean import Writer
from ...logicalq._noise_on import NoisyCircuit
from ..syntax import Reader
from . import outputs
from .form import HOLDS, Form
from .kept import _rounded
from .near import _strings

Powers = Mapping[int, int]
"""Σ how many·x^m, as ``{m: how many}``."""


@dataclass(frozen=True)
class KeptExactly(Form):
    """An assertion about a program ``q, d ← Program(q)``, for the shots with d = 0.

    At the beginning all X̄(q) are 1, and the event is that one of them is not.

    Attributes:
        name: The name of the theorem.
        program: The program. It only measures checks, and its bits are their results.
        noise: The noise. Its only number is p, and each qubit has the errors `letters` with the same probability.
        p: Where the paper has a number.
        each: The number of the paper is the rate, divided by this.
        letters: The errors of a qubit, in the order of the noise: ``Z``, or ``XYZ``.
        parts: Each of these errors has the probability p/parts.
        kept: The share of the kept shots, as it stands in the assertion.
        rate: The rate of the event in these shots, as it stands in the assertion.
        most: The range is 0 ≤ p ≤ most.
        figure: For distillation: the qubits of each rotation in the figure of the paper, in the order of the qubits of the code, with a minus in front for a rotation by −π/8.
            The first qubits come out, and the others are measured.
        errors: The errors of a rotation as the paper has them.
    """

    name: str
    program: Program
    noise: Noise
    kept: str
    rate: str
    p: Fraction
    each: int = 1
    letters: str = "Z"
    parts: int = 1
    most: int = 1
    figure: tuple[str, ...] = ()
    errors: str = "zErrors"

    @cached_property
    def _block(self) -> Block:
        (block,) = (b for b in self.program.cases[0].inputs.values() if isinstance(b, Block))
        return block

    @cached_property
    def measured(self) -> list[Word]:
        """The operators that the program measures."""
        return outputs.words(self.program)

    @property
    def logical(self) -> list[Word]:
        """The operators of the event."""
        return [self._block.code.X[i] for i in range(self._block.code.k)]

    @cached_property
    def noisy(self) -> NoisyCircuit:
        """The noise on each qubit, and then the program."""
        qubits = range(self._block.code.n)
        rows = ["I_ERROR[round] " + " ".join(map(str, qubits))]
        rows += [f"MPP {'*'.join(f'{a}{q}' for q, a in _letters(w))}" for w in self.measured]
        return self.noise.on(stim.Circuit("\n".join(rows)))

    @cached_property
    def places(self) -> list[list[int]]:
        """What each error of each qubit flips: the bits of d, and then the operators of the event."""
        every = [*self.measured, *self.logical]
        out = []
        for q in range(self._block.code.n):
            row = []
            for letter in self.letters:
                anti = {"X": lambda w, q=q: w.z >> q, "Z": lambda w, q=q: w.x >> q}
                anti["Y"] = lambda w, q=q: (w.x ^ w.z) >> q
                row.append(sum((anti[letter](w) & 1) << i for i, w in enumerate(every)))
            out.append(row)
        return out

    @cached_property
    def few(self) -> int:
        """How many errors of a qubit flip something. All of these flip the same."""
        (few,) = {sum(v != 0 for v in row) for row in self.places}
        assert all(len({*row} - {0}) == 1 for row in self.places)
        return few

    def words(self, every: bool) -> dict[int, int]:
        """How many products of the bits of d, or with `every` also of the operators of the event, the errors of so many places flip."""
        size = len(self.measured) + every * len(self.logical)
        flips = [max(row) & (1 << size) - 1 for row in self.places]
        count = Counter(sum((v & u).bit_count() & 1 for v in flips) for u in range(1 << size))
        return dict(sorted(count.items()))

    @property
    def x(self) -> str:
        """1 − 2·P, where P is how likely a qubit has an error that flips something."""
        few, parts = self.few, self.parts
        return f"(1 - {2 * few} * p / {parts})" if parts > 1 else f"(1 - {2 * few} * p)"

    @property
    def _head(self) -> str:
        return self.program.definition.name

    @property
    def _any(self) -> str:
        return f"i ∈ {{0..{len(self.logical) - 1}}}"

    @property
    def spec(self) -> str:
        """The assertion as people read it. Lean compares this text with the one that it writes itself."""
        q = f"q : {self._block.code.name}"
        noise = self.noise.name.partition("(")[0] + "(p)"
        if len(self.logical) == 1:
            given, event = "X̄(q) = 1", "X̄(q) ≠ 1"
        else:
            given, event = f"∀ {self._any}, X̄[i](q) = 1", f"∃ {self._any}, X̄[i](q) ≠ 1"
        return f"""\
theorem {self.name} (p : ℝ)
0 ≤ p ≤ {self.most}
{{ {q}, {given} }}
{{ ℙ[ d = 0 ] = {self._shown(self.kept)},
  ℙ[ {event} | d = 0 ] = {self._shown(self.rate)} }}
q, d ← {self._head}(q)
{noise}
no decoder: only the shots with d = 0 count"""

    @property
    def shown_rate(self) -> str:
        """The rate as the assertion prints it."""
        return self._shown(self.rate)

    @staticmethod
    def _read(text: str) -> Expression:
        reader = Reader(text)
        found = reader.expression(5)
        reader.end("the number")
        return found

    def _shown(self, text: str) -> str:
        return str(self._read(text))

    def _lean(self, text: str) -> str:
        return Writer({"p": "ℝ"}).rate(self._read(text))

    def power_sum(self, words: Powers) -> str:
        """``(1 + 15·(1 − 2·p)⁸)/16``"""
        total = sum(words.values())
        parts = [
            (f"{many} * " * (many > 1) + f"{self.x} ^ {m}") if m else str(many)
            for m, many in words.items()
        ]
        return f"({' + '.join(parts)}) / {total}"

    @property
    def both(self) -> str:
        """How likely it is that the errors flip none of the bits and none of the operators."""
        return self.power_sum(self.words(True))

    @property
    def _derivation(self) -> list[tuple[str, str, str]]:
        """The lines: the fact, its text, and the proof."""
        first, second = self.words(False), self.words(True)
        bits, every = len(self.measured), len(self.measured) + len(self.logical)
        one = len(self.logical) == 1

        def flipped(of: Powers, size: int, what: str) -> str:
            some = ", ".join(f"m = {m} for {many} χ" for m, many in of.items())
            each = f"{self.few} errors at each of " * (self.few > 1)
            return (
                f"∀ χ ∈ 𝔹{str(size).translate(RAISED)}: {each}m places flip χ·{what}, with {some}"
            )

        state = f"{{ q : {self._block.code.name}, "
        state += "X̄(q) = 1 }" if one else f"∀ {self._any}, X̄[i](q) = 1 }}"
        ends = "X̄(q) = (−1)^L(T)" if one else f"∀ {self._any}, X̄[i](q) = (−1)^L(T)[i]"
        flow = f"{state} q, d ← {self._head}(q) with errors T {{ d = ∂T, {ends} }}"

        x = self.x.strip("()").replace("p", 'V.number "p"')

        def value(every: bool) -> str:
            size = len(self.measured) + every * len(self.logical)
            same = f"show found.outputs {str(every).lower()} = {size} from rfl, show found.parts = {self.parts} from rfl"
            return (
                f'by\n      rw [{same}, show found.parameter = "p" from rfl]\n'
                f'      have x : (1 : ℝ) - 2 * (({self.few} : ℕ) * (V.number "p" / ({self.parts} : ℕ))) = {x} := by push_cast; ring1\n'
                "      simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, x]; values\n"
                f"      generalize {x} = x; ring1"
            )

        return [
            ("flow", flow, "H_flow (V := V) checked"),
            (
                "decided",
                "∀ T: E ⇔ L(T) = 1" if one else "∀ T: E ⇔ L(T) ≠ 0",
                "H_values (by decide +kernel)",
            ),
            (
                f"words false {self.few} {_groups(first)}",
                flipped(first, bits, "∂T"),
                "H_words (by decide +kernel)",
            ),
            (
                f"none false {self._lean(self.kept)}",
                f"ℙ[ ∂T = 0 ] = {self._shown(self.kept)}",
                f"H_sum_words line3 (by decide +kernel) ({value(False)})",
            ),
            (
                f"words true {self.few} {_groups(second)}",
                flipped(second, every, "(∂T, L(T))"),
                "H_words (by decide +kernel)",
            ),
            (
                f"none true {self._lean(self.both)}",
                f"ℙ[ ∂T = 0 ∧ L(T) = 0 ] = {self._shown(self.both)}",
                f"H_sum_words line5 (by decide +kernel) ({value(True)})",
            ),
            (
                f"given {self._lean(self.rate)}",
                f"ℙ[ L(T) {'= 1' if one else '≠ 0'} | ∂T = 0 ] = {self._shown(self.rate)}",
                f"H_minus_kept line4 line6 (pos V) (by have h := pos V; revert h; values; generalize {x} = x; intro h; field_simp; ring1)",
            ),
        ]

    @property
    def meanings(self) -> list[str]:
        """What the names in the derivation mean."""
        last = self._block.code.n - 1
        if len(self.letters) == 1:
            a = self.letters
            errors = f"out of {a}(q[0]), …, {a}(q[{last}]), each with probability p, independent"
        else:
            errors = f"at most one of {', '.join(self.letters)} on each of q[0], …, q[{last}], each with probability p/{self.parts}, independent on different qubits"
        if len(self.logical) == 1:
            event = "X̄(q) ≠ 1"
            flips = "L(T) ≔ 1 if T changes the sign of X̄(q), otherwise 0"
        else:
            event = f"∃ {self._any}, X̄[i](q) ≠ 1"
            flips = (
                f"L(T)[i] ≔ 1 if T changes the sign of X̄[i](q), otherwise 0, for each {self._any}"
            )
        return [
            f"E ≔ {event}",
            f"T ≔ the errors that happen, {errors}",
            "∂T ≔ the bits of d that T flips",
            flips,
            "χ·v ≔ the XOR of the bits of v where χ is 1",
        ]

    @cached_property
    def value(self) -> Fraction:
        """The published number, at `p`: the rate for each of the logical qubits."""
        x = 1 - 2 * self.few * self.p / self.parts
        silent, both = (
            sum(many * x**m for m, many in words.items()) / sum(words.values())
            for words in (self.words(False), self.words(True))
        )
        return Fraction(1 - both / silent) / self.each

    @property
    def low(self) -> Fraction:
        """The published number."""
        return self.value

    @property
    def high(self) -> Fraction:
        """The same."""
        return self.value

    @property
    def how(self) -> str:
        """How the number follows, in words."""
        each = f", divided by the {self.each} logical qubits" if self.each > 1 else ""
        return f"the formula at p = {self.p}{each}"

    @property
    def formula(self) -> str:
        """The statement in one line, without its parts."""
        return f"ℙ[E | d = 0] = {self.shown_rate}"

    @property
    def claims(self) -> list[str]:
        """The rate, and that it is the output error of the paper, as it is defined there."""
        return [HOLDS, "Stated.Density"][: 1 + bool(self.figure)]

    @property
    def proofs(self) -> list[str]:
        """The names of the proofs."""
        return [f"Stated.{self.name}", "Stated.density"][: len(self.claims)]

    @property
    def ends(self) -> tuple[Fraction, Fraction]:
        """Both ends of the published number, with 10 digits, rounded outward."""
        return _rounded((self.value, self.value), 10)

    def _given(self) -> str:
        """What each line of the circuit measures."""
        measured = iter(self.measured)
        rows = []
        for part in self.noisy.lines:
            for line in part.lines:
                if line.name == "MPP":
                    some = [f".measure false {_product(next(measured))}" for _ in line.groups]
                    rows.append(f"[{', '.join(some)}]")
                elif line.name == "at round":
                    rows.append("[]")
        return "[" + ",\n    ".join(rows) + "]"

    @property
    def _density(self) -> list[str]:
        """The same number from the density matrices of the paper."""
        if not self.figure:
            return []
        k, n = len(self.logical), len(self.logical) + len(self.measured)
        rotations = ", ".join(
            f"([{', '.join(x.lstrip('−'))}], {str(x.startswith('−')).lower()})" for x in self.figure
        )
        x = self.x.strip("()").replace("p", 'V.number "p"')
        one = 'V.number "p"' if self.parts == 1 else f'{self.few} * V.number "p" / {self.parts}'
        return [
            "/-- The rotations in the figure of the paper: on which qubits, and whether the angle is −π/8 -/",
            f"def figure : Distillation.Protocol {n} where",
            f"  rotations := [{rotations}].map fun r => .at r.1 r.2",
            f"  output := fun q => q.val < {k}",
            "/-- The qubit k of the code is the rotation k: it is in the checks and in the logical operators of the qubits on which the rotation acts. -/",
            f"theorem same_rotations : found.places.map (·.foldl max 0) = figure.rotations.map (·.flips {k}) := by decide +kernel",
            "/-- Without errors, the state is `ρ_ideal`. -/",
            "theorem prepares : figure.Prepares := by decide +kernel",
            f"theorem seen : figure.Counts true {_groups(self.words(False))} := by decide +kernel",
            f"theorem seen_all : figure.Counts false {_groups(self.words(True))} := by decide +kernel",
            "/-- **The density matrices of the paper give the same number**, `p_out = 1 − tr(ρ_ideal·ρ_out)`, for every p. -/",
            "def Density : Prop := ∀ V : Values, assertion.InRange V →",
            f'  figure.error (Distillation.{self.errors} (V.number "p")) = ((({self._lean(self.rate)} : Rate).at V : ℝ) : ℂ)',
            "theorem density : Density := fun V _ => by",
            f'  rw [Distillation.Protocol.error_eq (Distillation.{self.errors}_like (V.number "p")) prepares seen seen_all, show figure.measured = {n - k} from by decide +kernel]',
            "  have h := pos V",
            "  revert h",
            "  values",
            f"  have same : (1 : ℂ) - 2 * (({one} : ℝ) : ℂ) = (({x} : ℝ) : ℂ) := by push_cast; ring1",
            "  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, same]",
            f"  generalize {x} = x",
            "  intro h",
            "  have h : _ ≠ (0 : ℂ) := Complex.ofReal_ne_zero.2 h.ne'",
            "  push_cast at h ⊢",
            "  have h := (div_ne_zero_iff.1 h).1",
            "  simp only [Nat.cast_one, Nat.cast_ofNat, pow_zero, one_mul, mul_one, add_zero, ← add_assoc]",
            "  field_simp",
            "  ring1",
            "",
        ]

    @cached_property
    def lean(self) -> str:
        """The file: the program, the noise, and the theorem."""
        parts = [str(self.program.proof.lean), str(self.noisy.proof.lean)]
        imports = dict.fromkeys(
            x for text in parts for x in re.findall(r"^import .*$", text, re.MULTILINE)
        )
        program, noise = (
            re.sub(r"^(set_option|import) .*\n", "", text, flags=re.MULTILINE).strip()
            for text in parts
        )
        n, k = self._block.code.n, len(self.logical)
        checks, last = len(self._block.code.checks), k - 1
        if k == 1:
            given, event = "[.is (.xbar none 0) .one]", ".differ (.xbar none 0) .one"
        else:
            given = f'[.all "i" 0 {last} fun i => (.xbar (some i) 0, .one)]'
            event = f'.any "i" 0 {last} fun i => .differ (.xbar (some i) 0) .one'
        asked = reduce(lambda a, b: f"(.or {a} {b})", [f"(.unequal {i})" for i in range(k)])
        lines, (low, high) = self._derivation, self.ends
        value = 'V.number "p"'
        text = [
            *imports,
            "import LogicalQ.StepsKeptExact",
            *["import LogicalQ.Distillation"] * bool(self.figure),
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
            "/-- The assertion. -/",
            f"def assertion : Experiment {n} where",
            f'  name := "{self.name}"',
            '  numbers := ["p"]',
            f'  range := [[.num 0 0, .name "p", .num {self.most} 0]]',
            f"  input := {given}",
            f"  event := {event}",
            f"  ends := [(.eq, {self._lean(self.rate)})]",
            f'  runs := [{{ calls := [{{ returns := [⟨"q", none⟩, ⟨"d", none⟩], calls := "{self._head}", takes := ["q"], program := LogicalQ.Checked.program }}] }}]',
            "  noise := Noise.Checked.model",
            "  data := Noise.Checked.data",
            "  resting := Noise.Checked.resting",
            "  circuit := Noise.Checked.circuit",
            f"  whose := .kept [(.eq, {self._lean(self.kept)})]",
            "  reads := 1",
            "",
            "/-- What the proof uses. Lean computes it again (`checked`). -/",
            "def found : Found where",
            f"  given := {self._given()}",
            f"  asked := {{ bits := {[[checks + k + i] for i in range(len(self.measured))]}, parts := [{', '.join(f'⟨[{i}], [], []⟩' for i in range(k))}], event := {asked} }}",
            f"  operators := [{', '.join(map(_product, self.logical))}]",
            f"  places := {self.places}",
            f"  errors := {len(self.letters)}",
            f"  parts := {self.parts}",
            '  parameter := "p"',
            f"  most := ({self.most}, 1)",
            "  graph := []",
            "",
            "/-- The circuit is the program, the errors flip what `found` says, and without errors nothing is flipped. -/",
            "theorem checked : found.checked assertion = true := by decide +kernel",
            "",
            *(f"def fact{i} : CleanFact := .{fact}" for i, (fact, _, _) in enumerate(lines, 1)),
            "",
            "-- Lean prints the assertion, and the lines of the derivation. These are the texts that people read.",
            f"#guard assertion.text = {_strings(self.spec.splitlines())}",
            f"#guard assertion.exactText found = {_strings(self.meanings)}",
            f"#guard [{', '.join(f'fact{i}' for i in range(1, len(lines) + 1))}].map (·.text assertion found) = {_strings([x for _, x, _ in lines])}",
            "",
            "/-- The p of the range -/",
            f"theorem range (V : Values) (h : assertion.InRange V) : 0 ≤ {value} ∧ {value} ≤ {self.most} := by",
            "  have h := h _ (List.mem_singleton.2 rfl)",
            "  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h",
            "  obtain ⟨⟨a, -⟩, b, -⟩ := h",
            "  revert a b",
            "  values",
            "  exact fun a b => ⟨a, b⟩",
            "",
            "/-- Some shots are kept. -/",
            f"theorem pos (V : Values) : 0 < ({self._lean(self.kept)} : Rate).at V := by values; positivity",
            "",
        ]
        for i, (_, says, proof) in enumerate(lines, 1):
            proof = re.sub(r"\bline(\d+)\b", r"(line\1 V h)", proof)
            text += [
                f"/-- {i}  {says} -/",
                f"theorem line{i} (V : Values) (h : assertion.InRange V) : fact{i}.Holds assertion found V :=",
                f"    {proof}",
                "",
            ]
        text += [
            f"/-- **{self.name}**, from these lines, by Born's rule -/",
            f"theorem {self.name} : assertion.Holds :=",
            "  assertion.holds_exactly found rfl rfl checked Noise.Checked.fits rfl (by simp [found]) (fun _ => rfl)",
            "    (fun V h => ⟨(range V h).1, (range V h).2.trans (le_of_eq (by simp [found]))⟩)",
            "    (fun V b => line2 V b) (fun V b => line4 V b) (fun V b => line7 V b)",
            "",
            f"/-- At p = {self.p}{f', divided by {self.each}' * (self.each > 1)} -/",
            f'theorem here (V : Values) (p : V.number "p" = {self.p.numerator} / {self.p.denominator}) : assertion.InRange V ∧',
            f"    {_real(low)} ≤ ({self._lean(self.rate)} : Rate).at V / {self.each} ∧ ({self._lean(self.rate)} : Rate).at V / {self.each} ≤ {_real(high)} := by",
            "  refine ⟨?_, ?_⟩",
            "  · intro r hr",
            "    obtain rfl := List.mem_singleton.1 hr",
            "    simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]",
            "    values; norm_num [p]",
            "  · values; rw [p]; norm_num",
            "",
            *self._density,
            f"#print axioms {self.name}",
            "#print axioms here",
            *["#print axioms density"] * bool(self.figure),
            "end LogicalQ.Stated",
            "",
        ]
        return "\n".join(text)


RAISED = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _groups(of: Powers) -> str:
    return "[" + ", ".join(f"({many}, {m})" for m, many in of.items()) + "]"


def _real(x: Fraction) -> str:
    return f"{x.numerator} / {x.denominator}"


def _letters(word: Word) -> Iterator[tuple[int, str]]:
    for q in range((word.x | word.z).bit_length()):
        if a := (word.x >> q & 1) + 2 * (word.z >> q & 1):
            yield q, " XZY"[a]


def _product(word: Word) -> str:
    of = [f"⟨{q}, {str(a in 'XY').lower()}, {str(a in 'YZ').lower()}⟩" for q, a in _letters(word)]
    return f"[{', '.join(of)}]"
