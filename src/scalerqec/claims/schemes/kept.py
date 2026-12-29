"""The rate of the shots that are kept, for a program without a decoder, as a file for Lean.

A shot counts only if some results are 0. So there are two numbers: how often this is, and the rate of an event in these shots. The assertion has both ends
of both. The program runs beside the noise of the paper, and then a second program measures all checks of the code beside `nothing`: these results have to be
0, too.

Python finds the numbers in this file: what each error flips, and the two sums. Lean checks all of them.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from copy import copy
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property, reduce
from operator import mul
from typing import Any

import stim

from ...certify import _kept
from ...logicalq import Noise, Program
from ...logicalq._algebra import Word
from ...logicalq._meaning import (
    LETTERS,
    Bits,
    Block,
    Line,
    Measure,
    Plus,
    Row,
    Tick,
    at,
)
from ...logicalq._noise_on import NoisyCircuit
from ..edges import shares_of
from . import outputs
from .form import THEN_CHECKS, Form
from .near import (
    _commas,
    _each,
    _limits,
    _lines,
    _number,
    _proved,
    _rate,
    _rounded,
    _strings,
    _table,
    _tenths,
)

Bit = tuple[tuple[str, int], ...]
"""An XOR of results, each with its name and its number, such as ``m[4] ⊕ s[1]``. A result ``s`` that is one bit has the number `ALONE`."""
ALONE = -1


@dataclass(frozen=True)
class Kept(Form):
    """An assertion about a program that prepares a state, for the shots in which all results are 0 that have to be 0.

    Attributes:
        name: The name of the theorem.
        program: The program. Its last output but the bits is a block `q` of `code`. A result has to be 0 if its specification says so.
        checks: A program that measures all checks of the code, ``q, e ← FinalChecks(q)``. It runs beside `nothing`.
        event: An operator: one letter for each qubit of the block, or ``X̄``, ``Ȳ`` or ``Z̄``. Its value without errors is 1, or −1 if there is a minus in front, as in
            ``−XXX``.
        noise: The noise. The value of p is in it.
        p: The same value.
        digits: Both ends have so many digits.
    """

    name: str
    program: Program
    checks: Program
    event: str
    noise: Noise
    p: Fraction
    digits: int = 10

    @cached_property
    def heads(self) -> tuple[str, str]:
        """The names of both programs."""
        return self.program.definition.name, self.checks.definition.name

    @property
    def letters(self) -> str:
        """The letter for each qubit of the block, or ``X̄``, ``Ȳ`` or ``Z̄``."""
        return self.event.removeprefix("−")

    @cached_property
    def _on(self) -> list[tuple[int, str]]:
        """The letters of the operator, each with the number of its qubit in the block."""
        if self.letters not in BARS:
            found = [(i, a) for i, a in enumerate(self.letters) if a != "I"]
        else:
            code = self._block.code
            some = {"X̄": code.X[:1], "Ȳ": code.X[:1] + code.Z[:1], "Z̄": code.Z[:1]}[self.letters]
            word = reduce(mul, some)
            pairs = ((i, (word.x >> i & 1) + 2 * (word.z >> i & 1)) for i in range(code.n))
            found = [(i, "IXZY"[k]) for i, k in pairs if k]
        return found

    @cached_property
    def operator(self) -> str:
        """The operator as people read it: ``YYYYYYY(q)``, ``ZZZ(q[0], q[1], q[6])`` or ``Z̄(q)``."""
        if self.letters in BARS or "I" not in self.letters:
            return f"{self.letters}(q)"
        letters = "".join(a for _, a in self._on)
        return f"{letters}({', '.join(f'q[{i}]' for i, _ in self._on)})"

    @property
    def minus(self) -> bool:
        """Whether the operator is −1 without errors."""
        return self.event.startswith("−")

    @property
    def title(self) -> str:
        """``Cultivation(0)``: the program with its numbers."""
        numbers = ", ".join(map(str, self.program.numbers.values()))
        return f"{self.heads[0]}({numbers})" if numbers else self.heads[0]

    @cached_property
    def _names(self) -> list[str]:
        """The names of what comes out at the end of both programs, in this order."""
        given = [n for typed in self.program.cases[0].returned for n in typed.names]
        checks = [n for typed in self.checks.cases[0].returned for n in typed.names]
        return given + [n for n in checks if n not in given]

    @cached_property
    def _zero(self) -> tuple[list[Bit], dict[int, Bit]]:
        """The results that have to be 0, and the results whose XOR is the sign of each check of the block."""
        zero, signs = [], {}
        for line in self.program.instances:
            if "(−1)^" not in str(line.after):
                continue
            found = str(line.before) == "1" and SIGN.fullmatch(str(line.after))
            check = found and re.fullmatch(r"S\[(\d+)\]\(q\)", found[2] or "")
            if not found or (found[2] and not check):
                raise ValueError(
                    f"{self.heads[0]}: the line {line} is neither about a result that is 0 without errors nor about the sign of a check"
                )
            bit = tuple((name, int(i) if i else ALONE) for name, i in BIT.findall(found[1]))
            if check:
                signs[int(check[1])] = bit
            else:
                zero.append(bit)
        return zero, signs

    @cached_property
    def bits(self) -> list[Bit]:
        """All bits that have to be 0: those of the program, and then what the perfect checks say, compared with their signs."""
        zero, signs = self._zero
        (last,) = self._names[-1:]
        return zero + [
            (*signs.get(i, ()), (last, i)) for i in range(len(outputs.bits(self.checks, last)))
        ]

    @cached_property
    def rows(self) -> list[tuple[Bit, int]]:
        """The same, where bits with one name that follow each other are one row: the first bit, and how many more there are."""
        out: list[tuple[Bit, int]] = []
        for bit in self.bits:
            if out and len(bit) == 1 == len(out[-1][0]):
                ((name, first),), more = out[-1]
                if bit[0] == (name, first + more + 1):
                    out[-1] = out[-1][0], more + 1
                    continue
            out.append((bit, 0))
        return out

    @cached_property
    def _numbers(self) -> dict[tuple[str, int], int]:
        """The number of each result, first those of the program and then those of the checks."""
        size = self.plain.num_measurements
        given = self.program.cases[0].outputs
        out = {
            (name, i): number
            for name in given
            if isinstance(given[name], Bits)
            for i, number in enumerate(outputs.numbers(self.program, name))
        }
        out |= {(name, ALONE): number for (name, i), number in out.items() if i == 0}
        for i in range(len(self.bits) - len(self._zero[0])):
            out[self._names[-1], i] = size + i
        return out

    @cached_property
    def plain(self) -> stim.Circuit:
        """The program without noise, with its time steps."""
        ops = [
            op
            for op in self.program.trial(unproved=True).circuit().flattened()
            if op.name not in NOTES
        ]
        last = max(i for i, op in enumerate(ops) if op.name == "TICK")
        return stim.Circuit("\n".join(map(str, ops[: last + 1])))

    @cached_property
    def measured(self) -> list[list[tuple[str, int]]]:
        """The operators of the perfect checks, on the qubits of the program."""
        q = self._block
        found = [re.findall(r"([XYZ])(\d+)", line) for line in self._perfect]
        assert len(found) == len(outputs.bits(self.checks, self._names[-1]))
        return [sorted(((a, q[int(i)]) for a, i in one), key=lambda x: x[1]) for one in found]

    @property
    def _perfect(self) -> list[str]:
        text = str(self.checks.compile(unproved=True))
        return re.findall(r"^.*? = MPP (.*)$", text, re.MULTILINE)

    @cached_property
    def noisy(self) -> NoisyCircuit:
        """The program with the noise, and the perfect checks."""
        whole = self.plain.copy()
        for one in self.measured:
            whole.append_from_stim_program_text(f"MPP[ideal] {'*'.join(f'{a}{i}' for a, i in one)}")
        whole.append("TICK")
        return self.noise.on(whole)

    @cached_property
    def shares(self) -> tuple[int, list[list[tuple[int, int]]]]:
        """What the errors of each place flip, the bits that have to be 0 and then the event, and their probabilities as whole numbers, divided by the first
        number.
        """
        circuit = stim.Circuit(str(self.noisy.without))
        q = self._block
        letters = "*".join(f"{a}{q[i]}" for i, a in self._on)
        circuit.append_from_stim_program_text(f"MPP[ideal] {letters}")
        count = circuit.num_measurements
        for bit in self.bits:
            circuit.append("DETECTOR", [stim.target_rec(self._numbers[x] - count) for x in bit])
        circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
        found = shares_of(self.noise.on(circuit))
        unit = self.p.denominator * max(
            (share / self.p).denominator for row in found for _, share in row
        )
        rows = [[(flips, share * unit) for flips, share in row] for row in found]
        assert all(k.denominator == 1 for row in rows for _, k in row)
        return unit, [[(flips, int(k)) for flips, k in row] for row in rows]

    @cached_property
    def found(self) -> _kept.Kept:
        """The sums over all errors."""
        unit, rows = self.shares
        table = _kept.Table(unit, len(self.bits), tuple(tuple(row) for row in rows))
        return _kept.kept_rate(table, digits=self.digits + 2)

    @property
    def what(self) -> str:
        """What the second pair of ends is about."""
        return f"ℙ[ {self.operator} ≠ {'−1' if self.minus else '1'} | d = 0 ]"

    @cached_property
    def often(self) -> tuple[Fraction, Fraction]:
        """Both ends of the probability that a shot is kept, rounded outward."""
        return _rounded(self.found.kept, self.digits)

    @property
    def low(self) -> Fraction:
        """The lower end of the rate."""
        return self.ends[0]

    @property
    def high(self) -> Fraction:
        """The upper end of the rate."""
        return self.ends[1]

    @property
    def link(self) -> str:
        """The proof of the code is joined to the program and to the perfect checks after it."""
        first, last = self.heads
        return THEN_CHECKS.replace("«first»", first).replace("«last»", last)

    @property
    def formula(self) -> str:
        """The statement in one line, without its parts."""
        low, high = map(float, self.ends)
        return f"{low:.7e} ≤ {self.what} ≤ {high:.7e}"

    @cached_property
    def ends(self) -> tuple[Fraction, Fraction]:
        """Both ends of the rate of the shots that are kept, rounded outward."""
        return _rounded(self.found.rate, self.digits)

    @staticmethod
    def _written(bit: Bit) -> str:
        return " ⊕ ".join(name if i == ALONE else f"{name}[{i}]" for name, i in bit)

    @property
    def gets(self) -> list[str]:
        """``s[i] | i ∈ {0..6}`` and so on: the bits that have to be 0."""
        return [
            f"{bit[0][0]}[i] | i ∈ {{{bit[0][1]}..{bit[0][1] + more}}}"
            if more
            else self._written(bit)
            for bit, more in self.rows
        ]

    @cached_property
    def _block(self) -> Block:
        """The block that comes out. It has one logical qubit."""
        block = outputs.block(self.program)
        assert block.code.k == 1
        return block

    @cached_property
    def _logical(self) -> tuple[str, list[tuple[str, Word]]]:
        """What the operator of the event is for the logical qubit, ``YYYYYYY(q) = −Ȳ(q)·S[2](q)·S[5](q)``, and the operators in it."""
        code = self._block.code
        n = code.n

        def bits(word: Word) -> int:
            return word.x | word.z << n

        def without(bits: int, used: int) -> tuple[int, int]:
            """What is left after these checks, and which of them they are."""
            for row, those in rows:
                if bits >> row.bit_length() - 1 & 1:
                    bits, used = bits ^ row, used ^ those
            return bits, used

        rows: list[tuple[int, int]] = []
        for i, check in enumerate(code.checks):
            if (row := without(bits(check), 1 << i))[0]:
                rows.append(row)
        (x,), (z,) = code.X, code.Z
        whole = reduce(mul, (at(LETTERS[a], i) for i, a in self._on))
        for name, logical in ("X̄", x), ("Ȳ", (x * z).times(1)), ("Z̄", z):
            left, used = without(bits(whole) ^ bits(logical), 0)
            if not left:
                some = [i for i in range(len(code.checks)) if used >> i & 1]
                found = reduce(mul, (code.checks[i] for i in some), logical)
                assert whole in (found, -found)
                named = [(f"{name}(q)", logical), *((f"S[{i}](q)", code.checks[i]) for i in some)]
                parts = "·".join(x for x, _ in named)
                return f"{self.operator} = {'−' * (whole != found)}{parts}", named
        raise ValueError(f"{self.letters} is no logical operator of {code.name}")

    @property
    def spelled(self) -> list[str]:
        """These operators qubit by qubit: ``S[2](q) = XXXX(q[3], q[4], q[5], q[6])``."""
        out: list[str] = []
        for name, word in () if self.letters in BARS else self._logical[1]:
            on = [i for i in range(self._block.code.n) if (word.x | word.z) >> i & 1]
            letters = "".join("IXZY"[(word.x >> i & 1) + 2 * (word.z >> i & 1)] for i in on)
            plain = reduce(mul, (at(LETTERS[a], i) for a, i in zip(letters, on, strict=True)))
            assert word in (plain, -plain)
            qubits = ", ".join(f"q[{i}]" for i in on)
            out.append(f"{name} = {'−' * (word != plain)}{letters}({qubits})")
        return out

    @property
    def spec(self) -> str:
        """The assertion as people read it. Lean compares this text with the one that it writes itself."""
        noise = self.noise.name.partition("(")[0] + "(p)"
        given = self.program.cases[0].returned
        names = ", ".join(n for typed in given for n in typed.names)
        equal = "" if self.letters in BARS else f", {self._logical[0]}"
        return f"""\
theorem {self.name} (p : ℝ)
{self._says[0]}
{{ any state }}
{self._says[1]}
({names} ← {self.title}()) ∥ {noise}
(q, {self._names[-1]} ← {self.heads[1]}(q)) ∥ nothing
  q : {self._block.code.name}, one logical qubit{equal}
{_commas("d ≔ ", self.gets)}
no decoder: only the shots with d = 0 count"""

    def _programs(self) -> Iterator[str]:
        """Both programs on the same qubits, with their proofs, each in a namespace of its own, and the time steps of the first one."""
        first = timed(self.program)
        second = _placed(self.checks, self._block, _qubits(first))
        for head, text in zip(self.heads, (first, second), strict=True):
            yield text.replace(
                "namespace LogicalQ.Checked\n", f"namespace LogicalQ.Checked.{head}\n"
            ).replace("end LogicalQ.Checked\n", f"end LogicalQ.Checked.{head}\n")

    @property
    def _both(self) -> str:
        """Both programs, one after the other."""
        names = ", ".join(n for typed in self.program.cases[0].returned for n in typed.names)
        return f"{names} ← {self.title}() ; q, {self._names[-1]} ← {self.heads[1]}(q)"

    @property
    def _about(self) -> list[str]:
        """The names in the lines of the derivation."""
        operator = self.operator
        return [
            f"E ≔ {operator} ≠ {'−1' if self.minus else '1'}",
            "T ≔ the errors that happen",
            "∂T ≔ the bits of d that T flips",
            f"L(T) ≔ 1 if T changes the sign of {operator}, otherwise 0",
        ]

    @property
    def _derivation(self) -> list[str]:
        """The lines that the theorem follows from, as Lean prints them, each with its proof."""
        few, many, low, high = (*self.often, *self.ends)
        operator, sign = self.operator, "−" if self.minus else ""
        flow = (
            f"{{ any state }} {self._both} with errors T {{ d = ∂T, {operator} = {sign}(−1)^L(T) }}"
        )
        lines = [
            (".flow", flow, "H_flow_known (V := V) known shared"),
            (".decided", "∀ T: E ⇔ L(T) = 1", "H_flipped rfl rfl rfl"),
        ]
        for fact, what, rule, ends in (
            ("often", "∂T = 0", "H_sum_often rate", (few, many)),
            ("given", "L(T) = 1 | ∂T = 0", "H_sum_given rate (by norm_num)", (low, high)),
        ):
            for end, (name, is_) in zip(ends, ((".ge", "≥"), (".le", "≤")), strict=True):
                side = "l" if name == ".ge" else "r"
                lines.append(
                    (
                        f".{fact} {name} {_number(end)}",
                        f"ℙ[ {what} ] {is_} {_tenths(end)}",
                        f"{rule} (.in{side} ⟨rfl, by norm_num [Rate.at]⟩)",
                    )
                )
        return [
            *(f"def fact{i} : KeptFact := {fact}" for i, (fact, _, _) in enumerate(lines, 1)),
            f"#guard assertion.keptText = {_strings(self._about)}",
            f"#guard [{', '.join(f'fact{i + 1}' for i in range(len(lines)))}].map (·.text assertion) = {_strings([text for _, text, _ in lines])}",
            "",
            *_proved([(proof, False) for _, _, proof in lines], "assertion found errors"),
        ]

    @cached_property
    def lean(self) -> str:
        """The file: both programs, the noise, and the theorem."""
        parts = [*self._programs(), str(self.noisy.proof.lean)]
        imports = dict.fromkeys(
            x for text in parts for x in re.findall(r"^import .*$", text, re.MULTILINE)
        )
        first, second, noise = (
            re.sub(r"^(set_option|import) .*\n", "", text, flags=re.MULTILINE).strip()
            for text in parts
        )
        resting, (unit, shares), q = len(self.noisy.resting), self.shares, self._block
        place = {name: i for i, name in enumerate(self._names)}
        head, last = self.heads
        given = ", ".join(
            f'⟨"{n}", none⟩' for typed in self.program.cases[0].returned for n in typed.names
        )
        rows = []
        for bit, more in self.rows:
            if more:
                ((name, start),) = bit
                rows.append(f'.all "i" {start} {more} fun i => .is (.part {place[name]} i)')
            else:
                one = [
                    f"(.is (.all {place[name]}))"
                    if i == ALONE
                    else f"(.is (.part {place[name]} {i}))"
                    for name, i in bit
                ]
                tree = one[0]
                for x in one[1:]:
                    tree = f"(.xor {tree} {x})"
                rows.append(f".one {tree}")
        range_, event_ends, often_ends = self._ends
        count = len(self.measured) + 1
        factors = {"X": "true, false", "Y": "true, true", "Z": "false, true"}
        measured = [
            "[.measure false [" + ", ".join(f"⟨{i}, {factors[a]}⟩" for a, i in one) + "]]"
            for one in self.measured
        ]
        event = sorted((q[i], a) for i, a in self._on)
        letters = ", ".join(f".{a}" for _, a in self._on)
        whole = len(self._on) == len(q)
        places = ".all 0" if whole else ", ".join(f".part 0 {i}" for i, _ in self._on)
        operator = BARS.get(self.letters, f"(.on [{letters}] [{places}])")
        results = [sorted(1 + self._numbers[x] for x in bit) for bit in self.bits]
        lines = [
            *imports,
            f"import LogicalQ.{self._rules}",
            "set_option autoImplicit false",
            "set_option Elab.async false",
            "set_option maxRecDepth 1000000",
            "",
            first,
            "",
            second,
            "",
            noise,
            "",
            "namespace LogicalQ.Stated",
            "open Noise",
            *self._numbers_of_the_ends,
            "/-- The assertion. -/",
            f"def assertion : Experiment {resting} where",
            f'  name := "{self.name}"',
            '  numbers := ["p"]',
            f"  range := [[{range_}]]",
            "  input := []",
            f"  event := .differ {operator} {'(.neg .one)' if self.minus else '.one'}",
            f"  ends := [{event_ends}]",
            "  runs := [",
            f'    {{ calls := [{{ returns := [{given}], calls := "{self.title}", takes := [], program := .timed Checked.{head}.program Checked.{head}.steps }}] }},',
            f'    {{ calls := [{{ returns := [⟨"q", none⟩, ⟨"{self._names[-1]}", none⟩], calls := "{last}", takes := ["q"], program := Checked.{last}.program, noise := .nothing }}] }}]',
            "  noise := Noise.Checked.model",
            "  data := Noise.Checked.data",
            "  resting := Noise.Checked.resting",
            "  circuit := Noise.Checked.circuit",
            f"  whose := .kept [{often_ends}]",
            f'  reads := .rows "d" [{", ".join(rows)}]',
            "",
            "/-- What the proof uses. -/",
            "def found : Found where",
            f"  given := (((clean (unroll Noise.Checked.circuit)).drop {count}).map fun _ => []) ++ [{', '.join(measured)}, []]",
            f"  asked := {{ bits := {results}, parts := [⟨[0], [], []⟩], event := .unequal 0{', minus := [0]' * self.minus} }}",
            f"  operators := [[{', '.join(f'⟨{i}, {factors[a]}⟩' for i, a in event)}]]",
            "  places := []",
            "  errors := 1",
            "  parts := 1",
            '  parameter := "p"',
            f"  most := ({self.p.numerator}, {self.p.denominator})",
            "  graph := []",
            "",
            f"#guard assertion.spelled = {_strings(self.spelled)}",
            "-- This text is the one that people read.",
            f"#guard assertion.{self._text} = {_strings(self.spec.splitlines())}",
            "theorem same : found.same assertion = true := by decide +kernel",
            "theorem known : found.known assertion = true := Found.known_of (by decide +kernel)",
            *self._proof(unit, shares),
            "",
            f"#print axioms {self.name}",
            "end LogicalQ.Stated",
            "",
        ]
        return "\n".join(lines)

    # What a theorem for all p says and proves in another way

    _text = "text"

    @property
    def _rules(self) -> str:
        """The rules of the derivation, as a module for Lean."""
        return "StepsKept"

    @property
    def _says(self) -> tuple[str, str]:
        """The range of p and the ends, as people read them."""
        few, many, low, high = map(_tenths, (*self.often, *self.ends))
        return (
            f"p = {self.p}",
            f"{{ {few} ≤ ℙ[ d = 0 ] ≤ {many},\n  {low} ≤ {self.what} ≤ {high} }}",
        )

    @property
    def _numbers_of_the_ends(self) -> list[str]:
        """Names for the numbers in both ends, for Lean."""
        return []

    @property
    def _ends(self) -> tuple[str, str, str]:
        """For Lean: the range of p, both ends of the rate, and both ends of how often a shot is kept."""
        p = _rate(self.p)[1:-1]
        (few, many), (low, high) = ((_number(x) for x in ends) for ends in (self.often, self.ends))
        return (
            f'{p}, .name "p", {p}',
            f"(.ge, {low}), (.le, {high})",
            f"(.ge, {few}), (.le, {many})",
        )

    def _proof(self, unit: int, shares: list[list[tuple[int, int]]]) -> list[str]:
        """The proof of the assertion, from what the errors flip."""
        found, t = self.found, f"1 / {self.p.denominator}"
        return [
            f"/-- For each place of an error: what its errors flip, and their shares of 1/{unit}. -/",
            f"def shares : Shares := {_table(shares)}",
            f'def names : Terms := [("p", {self.p.numerator}, 1, 1)]',
            f"theorem shared : found.shared assertion names {_limits(shares, unit, self.p)} shares = true := by decide +kernel",
            f"def steps : List LerProof.Kept.Step := {_kept.steps_text(found)}",
            f"abbrev errors : LerProof.Circuit := asCircuit {unit} {len(self.bits)} 1 shares",
            _kept.theorem_text(found, "rate", "errors", "steps").strip(),
            f'theorem value (V : Values) (h : assertion.InRange V) : V.number "p" = {self.p.numerator} / {self.p.denominator} := by',
            "  have h := h _ (List.mem_singleton.2 rfl)",
            "  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h",
            "  obtain ⟨⟨a, -⟩, b, -⟩ := h",
            "  revert a b",
            "  values",
            "  exact fun a b => le_antisymm b a",
            "",
            *self._derivation,
            f"/-- **{self.name}**, from these lines, by Born's rule -/",
            f"theorem {self.name} : assertion.Holds :=",
            f"  assertion.holds_shots found (den := {unit}) (t := {t}) rfl same known shared Noise.Checked.fits (by simp [found]) (by norm_num) (by norm_num) (by norm_num)",
            "    (fun V h => by simpa [names, Terms.Right] using value V h) (by simp) (fun V _ => line2 V)",
            f"    (fun V _ => {_each('line3 V', 'line4 V')})",
            f"    (fun V _ => {_each('line5 V', 'line6 V')})",
        ]


BARS = {"X̄": "(.xbar none 0)", "Ȳ": "(.ybar none 0)", "Z̄": "(.zbar none 0)"}
"""The operators of the logical qubit, and how they stand in the assertion for Lean."""
NOTES = ("DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS")
SIGN = re.compile(r"\(−1\)\^(\w+(?:\[\d+\])?|\(\w+(?:\[\d+\])?(?: ⊕ \w+(?:\[\d+\])?)*\))(?:·(.*))?")
BIT = re.compile(r"(\w+)(?:\[(\d+)\])?")


def timed(program: Program) -> str:
    """The Lean text of a program with its proof, and with its time steps: the circuit, cut at each `tick`."""
    lean = str(program.proof.lean)
    # a long circuit is written in pieces, circuit0 (rest), circuit1 (rest) and so on
    pieces = re.findall(
        r"^def circuit\d+ \(rest .*?:=(.*?)^  rest$", lean, re.MULTILINE | re.DOTALL
    )
    if not pieces:
        start = lean.index(":=", lean.index("\ndef circuit : ")) + 2
        pieces = [lean[start : lean.index("\n\n", start)]]
    words = [w.strip(" ()\n") for piece in pieces for w in piece.split(";;")]
    parts = iter(w for w in words if w not in (".skip", ""))
    out: list[list[str]] = [[]]
    for command in outputs.commands(program, timed=True):
        if isinstance(command, Tick):
            out.append([])
        else:
            # |+⟩ is |0⟩ and then H
            out[-1] += [next(parts) for _ in range(1 + isinstance(command, Plus))]
    assert next(parts, None) is None
    rows = [" ;; ".join([*step, ".skip"]) for step in out]
    steps = (
        f"/-- The time steps. -/\ndef steps : List (Circuit {_qubits(lean)}) := {_lines(rows)}\n"
    )
    return lean.replace("end LogicalQ.Checked\n", f"{steps}end LogicalQ.Checked\n")


def _qubits(lean: str) -> int:
    """How many qubits the program of this text has."""
    found = re.search(r"^def program : Program (\d+)", lean, re.MULTILINE)
    assert found
    return int(found[1])


def _placed(program: Program, q: tuple[int, ...], n: int) -> str:
    """The Lean text of a program whose only qubits are its block, where these are the qubits `q` of `n`."""
    made = program.cases[0]
    assert len(made.qubits) == len(q)

    def word(w: Word) -> Word:
        x, z = (sum(1 << at for i, at in enumerate(q) if part >> i & 1) for part in (w.x, w.z))
        return Word(w.a, x, z)

    def side(values: Mapping[str, Any]) -> dict[str, Any]:
        return {
            name: Block([q[i] for i in v], v.code, v.signs, v.bits) if isinstance(v, Block) else v
            for name, v in values.items()
        }

    def rows(rows_: tuple[Row, ...]) -> tuple[Row, ...]:
        out: list[Row] = []
        for row in rows_:
            assert isinstance(row, Line)
            some = [c for c in row.commands if isinstance(c, Measure)]
            assert len(some) == len(row.commands)
            commands = tuple(replace(c, word=word(c.word)) for c in some)
            out.append(replace(row, commands=commands))
        return tuple(out)

    names = [f"rest[{i}]" for i in range(n)]
    for name, i in zip(made.qubits, q, strict=True):
        names[i] = name
    placed = replace(
        made,
        rows=rows(made.rows),
        timed=rows(made.timed),
        qubits=names,
        inputs=side(made.inputs),
        outputs=side(made.outputs),
        given=[(name, word(w)) for name, w in made.given],
        wanted=[c._replace(word=word(c.word)) for c in made.wanted],
        data={q[i] for i in made.data},
    )
    whole = copy(program)
    for name, of in vars(type(program)).items():
        if isinstance(of, cached_property):
            vars(whole).pop(name, None)
    vars(whole)["cases"] = (placed,)
    return str(whole.proof.lean)
