"""A lower end for every decoder, for six rounds of the bicycle code [[72,12,6]] with noise at every operation: writes the derivation and its certificate.

    python verified/prob/bicycle_count.py standard OUT      noise on all resting qubits, X̄
    python verified/prob/bicycle_count.py once OUT          one error on each resting qubit in a round, Z̄

The event is that at least one of the 12 logical qubits has another sign than the decoder says. For the second one, for 0 ≤ p ≤ 1/100,

    58968·p³ − 4710000·p⁴ − 359000000·p⁵ − 9410000000·p⁶ ≤ ℙ[E]

`search` (ways.py) finds all sets of three errors that no decoder can tell apart, in about 20 minutes. This is a proposal, and the kernel of Lean
checks each family. That the errors are those of the circuit is checked one round after the other (LogicalQ/StepsStretch.lean).

The files in OUT have about 1.4 MB, so they are not kept here. Copy them beside LogicalQ.lean, and compile the one with the name of the theorem.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from itertools import islice
from pathlib import Path

import stim
import ways
from rounds import both

from scalerqec.claims.ends import Places, merged
from scalerqec.claims.rates import _Flips
from scalerqec.language.expressions import Expression
from scalerqec.logicalq import noise, program
from scalerqec.logicalq._algebra import Word
from scalerqec.logicalq._meaning import Gate, Measure, Plus, Prepare, Tick, commands
from scalerqec.logicalq._program import Program
from scalerqec.logicalq._statement import body, column
from scalerqec.logicalq.rounds import ZEROS, bicycle, bicycle_round

CODE = bicycle("[[72,12,6]]", name="Bicycle")
DATA, HALF, LOGICAL, ROUNDS = 72, 36, 12, 6
QUBITS = DATA + 2 * HALF
MOST = Fraction(1, 100)
"""The lower end is for p up to here."""
STANDARD = """noise SD6 (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0,
    gate₁, gate₂, reset, measure = p, idle = p ≔
  gate₁   ↦ depolarize(p) after ;
  gate₂   ↦ depolarize₂(p) after ;
  reset   ↦ flip(p) after ;
  measure ↦ flip(p) before ;
  idle    ↦ depolarize(p)
"""
ONCE = """noise IdleOnce (p : ℝ) (left right : Set 𝒬) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0,
    gate₂, reset, measure = p ≔
  gate₂   ↦ depolarize₂(p) after ;
  reset   ↦ flip(p) after ;
  measure ↦ flip(p) before ;
  idle(q) during gate₂ if q ∈ left  ↦ depolarize(p) ;
  idle(q) during reset if q ∈ right ↦ depolarize(p) ;
  idle ↦ nothing
"""
OPTIONS = """set_option autoImplicit false
set_option maxRecDepth 1000000
set_option Elab.async false
set_option linter.dupNamespace false
"""


def row(of: Iterable[object]) -> str:
    """A list of Lean."""
    return "[" + ", ".join(map(str, of)) + "]"


def on(word: Word) -> list[tuple[str, int]]:
    """The letters of an operator, each with its qubit."""
    return [(str(word.letter(q)), q) for q in range(QUBITS) if word.qubits >> q & 1]


def factors(word: Word) -> str:
    """The same for Lean."""
    return row(f"⟨{q}, {str(a in 'XY').lower()}, {str(a in 'ZY').lower()}⟩" for a, q in on(word))


class Timed:
    """A program with its time steps, as lines for the noise and as text for Lean."""

    def __init__(self, of: Program) -> None:
        made = of.cases[0]
        self.of, self.qubits, self.inputs = of, len(made.qubits), made.inputs
        self.steps: list[str] = []
        self.lines: list[str] = []
        flat = [*commands(made.timed)]
        if not flat or not isinstance(flat[-1], Tick):
            flat.append(Tick())
        step: list = []
        begin = count = 0
        for c in flat:
            if not isinstance(c, Tick):
                step.append(c)
                count += c.size
                continue
            parts = [p for x in step for p in (x.parts if isinstance(x, Plus) else [x])]
            self.steps.append(body(parts, begin, self.qubits))
            if plus := [x.qubit for x in step if isinstance(x, Plus)]:
                self.lines.append("RX " + " ".join(map(str, plus)))
            for x in step:
                if isinstance(x, Gate):
                    self.lines.append(f"{x.name} " + " ".join(map(str, x.qubits)))
                elif isinstance(x, Prepare):
                    self.lines.append(f"R {x.qubit}")
                elif isinstance(x, Measure):
                    ((letter, q),) = on(x.word)
                    self.lines.append({"X": "MX", "Z": "M"}[letter] + f" {q}")
                elif not isinstance(x, Plus):
                    raise ValueError(f"there is no line for {x}")
            self.lines.append("TICK")
            step, begin = [], count
        measured = [i for i, c in enumerate(c for c in flat if c.size) if isinstance(c, Measure)]
        self.results = len(measured)
        self.own = [measured.index(b.of.bit_length() - 1) for b in made.outputs.get("s", ())]
        """For each check, which result of the program it is."""


@dataclass(frozen=True)
class Experiment:
    """Six rounds, and then the checks without noise.

    Attributes:
        name: The name of the theorem, and of the folder with its parts.
        noise: The text of the noise model, and `sets` its sets of qubits.
        letter: The logical operators in the event.
        first, each, last: The programs. Without `first`, the theorem is about each state of the block with the value 1 of all these operators.
        about: What it is, for the first line of each file.
    """

    name: str
    noise: str
    sets: dict[str, range]
    letter: str
    first: Program | None
    each: Program
    last: Program | None
    about: str

    @cached_property
    def programs(self) -> list[Timed]:
        """Those with noise, in the order of time."""
        return [Timed(x) for x in (self.first, self.each, self.last) if x]

    @property
    def loop(self) -> Timed:
        """The program of the loop."""
        return self.programs[1 if self.first else 0]

    @property
    def turns(self) -> int:
        """How often the loop is run."""
        return ROUNDS - (self.last is not None)

    @property
    def shift(self) -> int:
        """The number of the first check of this kind: the X checks stand before the Z checks."""
        return 0 if self.letter == "X" else HALF

    @cached_property
    def checks(self) -> list[Word]:
        """The checks that the decoder reads about."""
        block = self.loop.inputs["q"]
        if [*block] != [*range(DATA)]:
            raise ValueError("the block has the first qubits")
        return [block.code.checks[self.shift + i] for i in range(HALF)]

    @cached_property
    def operators(self) -> list[Word]:
        """The logical operators in the event."""
        return list(getattr(self.loop.inputs["q"].code, self.letter))

    @property
    def known(self) -> int:
        """So many results stand before those of the circuit: the signs of what goes in."""
        return 1 if self.first else DATA + HALF + LOGICAL

    @property
    def results(self) -> int:
        """With them, and with the checks at the end."""
        return self.known + ROUNDS * DATA + HALF

    @cached_property
    def asked(self) -> list[list[int]]:
        """Which results each bit has that the decoder reads."""

        def result(t: int, i: int) -> int:
            of = self.programs[-1] if t == ROUNDS - 1 and self.last else self.loop
            return self.known + DATA * t + of.own[self.shift + i]

        found = [[result(0, i)] for i in range(HALF)]
        found += [[result(t - 1, i), result(t, i)] for t in range(1, ROUNDS) for i in range(HALF)]
        end = self.known + ROUNDS * DATA
        return found + [[result(ROUNDS - 1, i), end + i] for i in range(HALF)]

    @property
    def lines(self) -> tuple[list[str], list[str], list[str]]:
        """What comes before the loop, in one round, and behind the loop."""
        ideal = ["MPP[ideal] " + "*".join(f"{a}{q}" for a, q in on(w)) for w in self.checks]
        last = self.programs[-1].lines if self.last else []
        return (
            self.programs[0].lines if self.first else [],
            self.loop.lines,
            [*last, *ideal, "TICK"],
        )

    @cached_property
    def noisy(self):
        """The circuit with a loop, and its noise."""
        first, each, last = self.lines
        found = self.model.on(
            stim.Circuit("\n".join([*first, f"REPEAT {self.turns} {{", *each, "}", *last]))
        )
        if found.why:
            raise ValueError(found.why)
        return found

    @cached_property
    def model(self):
        """The noise with its sets of qubits."""
        of = noise(self.noise)
        return of(**self.sets) if self.sets else of

    @cached_property
    def table(self) -> list[list[tuple[int, Expression, int]]]:
        """What the outcomes of the noise flip at each place, in the order of the circuit."""
        first, each, last = self.lines
        rows = [*first, *each * self.turns, *last]
        for ones in self.asked:
            rows.append("DETECTOR " + " ".join(f"rec[{i - self.results}]" for i in ones))
        for k, w in enumerate(self.operators):
            rows.append(f"OBSERVABLE_INCLUDE({k}) " + " ".join(f"{a}{q}" for a, q in on(w)))
        found = _Flips(self.model.on(stim.Circuit("\n".join(rows)))).rows
        return [[(v, rate.of, rate.parts) for v, rate in r.sets] for r in found]

    @cached_property
    def places(self) -> Places:
        """The errors that flip something."""
        of = merged(self.table, "p", len(self.asked), LOGICAL, several=True)
        if isinstance(of, str):
            raise ValueError(of)
        return of

    @cached_property
    def sizes(self) -> list[int]:
        """How many of them there are in each part of the circuit, for one turn."""
        flips = iter([any(v for v, _, _ in x) for x in self.table])
        found = []
        for part in self.noisy.parts:
            size = sum(len(x.groups) for x in part.lines if x.source)
            turns = {sum(islice(flips, size)) for _ in range(part.times)}
            if len(turns) > 1:
                raise ValueError("the rounds do not have the same places")
            found += turns
        if next(flips, None) is not None:
            raise ValueError("the circuit has more places than its parts")
        return found


def experiment(which: str) -> Experiment:
    """The experiment with this name: `standard` or `once`."""
    each = bicycle_round(CODE, steps=8)
    if which == "standard":
        about = f"{ROUNDS} rounds of [[72,12,6]] with SD6"
        return Experiment("BicycleCount", STANDARD, {}, "X", None, each, None, about)
    if which != "once":
        raise ValueError(f"{which!r}: the experiments are 'standard' and 'once'")
    head = f"{CODE}\n{ZEROS}\n\n"
    first = program(f"""{head}def Begin : (q : Bicycle[?], z : Zeros({HALF}))
  ⊨ 1 ↦ Z̄[i](q) | i ∈ {{0..{LOGICAL - 1}}}, 1 ↦ S[i](q) | i ∈ {{{HALF}..{DATA - 1}}} ≔
  for i ∈ {{0..{DATA - 1}}} {{ q[i] ← |0⟩ }} ;
  for k ∈ {{0..{HALF - 1}}} {{ z[k] ← |0⟩ }} ;
  return q, z
""")
    text = str(each).split("\n-- ")[0].replace("q : Bicycle,", "q : Bicycle[?],")
    end = f" ;\n  for k ∈ {{0..{HALF - 1}}} {{ z[k] ← |0⟩ }} ;\n  return q, z, s"
    if text.count(end) != 1:
        raise ValueError("the round has another last step")
    last = text.replace(end, " ;\n  return q, s").replace("def BicycleRound", "def LastRound")
    last = last.replace(f": (q : Bicycle[?], z : Zeros({HALF}), s", ": (q : Bicycle[?], s", 1)
    sets = {"left": range(HALF), "right": range(HALF, DATA)}
    about = f"{ROUNDS} rounds of [[72,12,6]] with one error on each resting qubit in a round"
    programs = first, program(head + text), program(head + last)
    return Experiment("BicycleOnce", ONCE, sets, "Z", *programs, about)


# ---- the end of the theorem ----


def _short(x: Fraction) -> int:
    """This number or a little more, with three digits."""
    unit = 10 ** max(0, len(str(int(x))) - 3)
    return -(-x // unit) * unit


@dataclass(frozen=True)
class End:
    """The lower end as a polynomial: ``c[0]·p³ − c[1]·p⁴ − c[2]·p⁵ − c[3]·p⁶``, and what the kernel needs to compare it with the sums of the families."""

    terms: tuple[int, ...]
    """The four numbers."""
    parts: int
    whole: int
    cuts: list[int]
    more: list[int]

    @property
    def shares(self) -> list[int]:
        """The same polynomial in ``u = p/parts``."""
        return [0, 0, 0] + [
            (c if k == 3 else -c) * self.parts**k for k, c in enumerate(self.terms, 3)
        ]

    def at(self, p: Fraction) -> Fraction:
        """Its value."""
        first, *rest = self.terms
        return first * p**3 - sum(c * p**k for k, c in enumerate(rest, 4))

    @property
    def positive(self) -> Fraction:
        """Up to this p, with four decimals, the end is more than 0. Above it, it says nothing."""
        return max(p for k in range(1, 101) if self.at(p := Fraction(k, 10_000)) > 0)

    @property
    def lean(self) -> str:
        """The rate of the assertion."""

        def term(c: int, k: int) -> str:
            return f'(.mul (.num {c} 0) (.pow (.name "p") (.num {k} 0)))'

        text = term(self.terms[0], 3)
        for k, c in enumerate(self.terms[1:], 4):
            text = f"(.sub {text} {term(c, k)})"
        return text


def end(of: ways.Families, parts: int) -> End:
    """Numbers with three digits that are not above the sums of the families, for each ``p ≤ MOST``."""
    exact = [Fraction(x) for x in of.twice_least]
    first, *rest = (abs(exact[k]) / 2 / parts**k for k in (3, 4, 5, 6))
    for more in range(30):
        terms = (int(first), *map(_short, (*rest[:2], rest[2] * (1 + Fraction(more, 10)))))
        found = End(terms, parts, 0, [], [])
        twice = [2 * x for x in found.shares]
        twice[3] += 1
        a = [
            (exact[k] if k < len(exact) else 0) - (twice[k] if k < len(twice) else 0)
            for k in range(max(len(exact), len(twice)))
        ]
        try:
            whole, cuts, others = both([int(x) for x in a], [-x for x in twice], MOST / parts)
        except ValueError:
            continue
        return End(terms, parts, whole, cuts, others)
    raise ValueError("no short numbers were found")


# ---- the files for Lean ----


def _clean(text: str) -> str:
    """The text without the lines at the head of a file."""
    return re.sub(r"^(import .*|set_option .*)\n", "", text, flags=re.MULTILINE).strip()


class Written:
    """All files of one experiment."""

    def __init__(self, of: Experiment, families: ways.Families) -> None:
        self.of, self.families = of, families
        self.end = end(families, of.places.parts)
        self.folder = of.name
        self.space = f"LogicalQ.Stated.{of.name}"
        self.made = f"LogicalQ.Checked.{of.name}"
        self.noise = f"LogicalQ.Noise.Checked.{of.name}"

    # -- the programs --

    @cached_property
    def checks(self) -> Program:
        """What stands behind the last round: the checks are measured without noise, and the bits for the decoder are computed."""
        a, shift, r, last = self.of.letter, self.of.shift, self.of.turns, self.of.last
        at = f"i + {shift}" if shift else "i"
        every = f"i ∈ {{0..{HALF - 1}}}"
        takes = f"(a : 𝔹^({r} × {DATA}))" + (f" (b : 𝔹^{DATA})" if last else "")
        steps = [
            f"for {every} {{ m[i] ← M(S[{at}](q)) }}",
            f"for {every} {{ d[0, i] ← a[0, {at}] }}",
            f"for t ∈ {{1..{r - 1}}}, {every} {{ d[t, i] ← a[t − 1, {at}] ⊕ a[t, {at}] }}",
        ]
        if last:
            steps.append(f"for {every} {{ d[{r}, i] ← a[{r - 1}, {at}] ⊕ b[{at}] }}")
        end = f"b[{at}]" if last else f"a[{r - 1}, {at}]"
        steps.append(f"for {every} {{ d[{ROUNDS}, i] ← {end} ⊕ m[i] }}")
        text = " ;\n  ".join(steps)
        return program(f"""{CODE}
def Checks (q : Bicycle[?]) {takes} : (q : Bicycle[?], d : 𝔹^({ROUNDS + 1} × {HALF}))
  ⊨ {a}̄[j](q) ↦ {a}̄[j](q) | j ∈ {{0..{LOGICAL - 1}}} ≔
  {text} ;
  return q, d
""")

    def proof(self, of: Program, qubits: int) -> str:
        """The triple of a program, on the qubits of the whole experiment."""
        text = of.found._written.text
        if qubits != QUBITS:
            at = text.index("\ndef circuit")
            before, text = text[:at], text[at:]
            for name in "Circuit ", "Program ", "Plan ", "Line ", "Word ", "Circuit.reads ", "#":
                text = re.sub(rf"{name}{qubits}\b", f"{name}{QUBITS}", text)
            for name in "Many.goals ", "(products := products) ":  # so many digits for a qubit
                text = text.replace(
                    f"{name}{qubits.bit_length()} ", f"{name}{QUBITS.bit_length()} "
                )
            text = before + text
        return text.replace("LogicalQ.Checked", f"{self.made}.{of.name}")

    @cached_property
    def proofs(self) -> dict[str, str]:
        """The triple of each program."""
        timed = {x.of.name: self.proof(x.of, x.qubits) for x in self.of.programs}
        return timed | {"Checks": self.proof(self.checks, DATA)}

    @cached_property
    def noises(self) -> str:
        """The noise of the circuit is that of its text."""
        return self.of.noisy.proof.lean.text.replace(
            "Noise.Checked", f"Noise.Checked.{self.folder}"
        )

    @cached_property
    def imports(self) -> str:
        """The files that the texts of the programs and of the noise need."""
        found = re.findall(
            r"^import .*$", "\n".join([*self.proofs.values(), self.noises]), re.MULTILINE
        )
        return "\n".join(dict.fromkeys(found)) + "\n"

    def head(self, *files: str) -> str:
        """The first lines of a file."""
        here = "".join(f"import {self.folder}.{x}\n" for x in files)
        return f"{here}{OPTIONS}"

    def title(self, what: str) -> str:
        """What stands at the head of a file."""
        return (
            f"/-!\n# {self.of.about}: {what}\n\nWritten by `verified/prob/bicycle_count.py`.\n-/\n"
        )

    def programs(self) -> str:
        """Each program with its proof, and its time steps."""
        found = [self.imports + OPTIONS + self.title("the programs")]
        for x in self.of.programs:
            space = f"{self.made}.{x.of.name}"
            found.append(f"""{_clean(self.proofs[x.of.name])}

namespace {space}
open Circuit
/-- The time steps. -/
def steps : List (Circuit {QUBITS}) := {column(f"({s})" for s in x.steps)}
end {space}
""")
        return "\n".join(found)

    # -- the assertion --

    @cached_property
    def assertion(self) -> str:
        """The lower end as an assertion about the programs, their noise, and every decoder."""

        def call(
            name: str, returns: Sequence[str], takes: Sequence[str], timed: bool = True
        ) -> str:
            space = f"{self.made}.{name}"
            what = f".timed {space}.program {space}.steps" if timed else f"{space}.program"
            quiet = "" if timed else ", noise := .nothing"
            given = row('"' + x + '"' for x in takes)
            return f'{{ returns := {row(returns)}, calls := "{name}", takes := {given}, program := {what}{quiet} }}'

        def one(name: str, turn: int | str | None = None) -> str:
            return f'⟨"{name}", none⟩' if turn is None else f'⟨"{name}", some "{turn}"⟩'

        of = self.of
        block, runs = ["q", "z"], []
        if of.first:
            runs.append(f"{{ calls := [{call(of.first.name, [*map(one, block)], [])}] }}")
        each = call(of.each.name, [*map(one, block), one("a", "t")], block)
        runs.append(f'{{ loop := some ("t", {of.turns}), calls := [{each}] }}')
        behind = []
        if of.last:
            behind.append(call(of.last.name, [one("q"), one("b")], block))
        behind.append(
            call(
                "Checks",
                [one("q"), one("d")],
                ["q", "a", "b"] if of.last else ["q", "a"],
                timed=False,
            )
        )
        runs.append("{ calls := [" + ",\n        ".join(behind) + "] }")
        letter = f".{of.letter.lower()}bar (some i) 0"
        # what has a name at the end: `q`, `z` if there is one, the results of each round, `d`, and `c`
        bits = ROUNDS + 1 + (of.last is None)
        given = f'.all "i" 0 {LOGICAL - 1} fun i => (({letter}), .one)'
        bit = f"(.sign (.is (.part {bits + 1} i)))"
        most = f"(.div (.num {MOST.numerator} 0) (.num {MOST.denominator} 0))"
        return f"""/-- A program that does nothing stands here for the decoder: the assertion is about each function of these bits, and this name is in no text. -/
def nobody : DecoderProof.IR.Tabled := ⟨.skip, 0, 0, 0, [], 0⟩
/-- The lower end. -/
def low : Rate := {self.end.lean}
/-- The assertion. -/
def assertion : Experiment {QUBITS} where
  name := "{self.folder}"
  numbers := ["p"]
  bits := []
  range := [[(.num 0 0), (.name "p"), {most}]]
  apart := []
  input := [{"" if of.first else given}]
  event := (.any "i" 0 {LOGICAL - 1} fun i => (.differ ({letter}) {bit}))
  ends := [(.ge, low)]
  runs := [{f",{chr(10)}    ".join(runs)}]
  noise := {self.noise}.model
  data := {self.noise}.data
  resting := {self.noise}.resting
  circuit := {self.noise}.circuit
  decoded := "D"
  decoder := nobody
  whose := .every
  reads := {bits}
  answer := ("c", {LOGICAL})
"""

    # -- what an error flips --

    @property
    def width(self) -> int:
        """So many bits say what an error flips."""
        return len(self.of.asked) + LOGICAL

    def pack(self, digits: Sequence[int]) -> str:
        """Many such numbers as one."""
        return hex(sum(x << i * self.width for i, x in enumerate(digits)))

    @cached_property
    def flips(self) -> tuple[str, list[str]]:
        """What a wrong result flips, and what an X or a Z on each qubit flips: at the beginning, before each round, behind the loop, and at the end."""
        of, high = self.of, len(self.of.asked)
        lanes = [0] * of.results
        for j, ones in enumerate(of.asked):
            for i in ones:
                lanes[i] ^= 1 << j
        x, z = [0] * QUBITS, [0] * QUBITS

        def read(letters: Iterable[tuple[str, int]], what: int) -> None:
            for a, q in letters:
                if a in "ZY":
                    x[q] ^= what
                if a in "XY":
                    z[q] ^= what

        found: list[str] = []

        def keep() -> None:
            found.append(f"⟨{self.pack(x)}, {self.pack(z)}, wrong⟩")

        at = of.results

        def back(lines: Sequence[str]) -> None:
            nonlocal at
            for line in reversed(lines):
                name, *rest = line.split()
                if name == "MPP[ideal]":
                    at -= 1
                    read([(a[0], int(a[1:])) for a in rest[0].split("*")], lanes[at])
                    continue
                qubits = [*map(int, rest)]
                if name == "CX":
                    for c, t in zip(qubits[-2::-2], qubits[::-2], strict=True):
                        x[c] ^= x[t]
                        z[t] ^= z[c]
                elif name in ("R", "RX"):
                    for q in qubits:
                        x[q] = z[q] = 0
                elif name in ("M", "MX"):
                    for q in reversed(qubits):
                        at -= 1
                        read([("Z" if name == "M" else "X", q)], lanes[at])
                elif name != "TICK":
                    raise ValueError(f"there is no rule for {name}")

        for k, w in enumerate(of.operators):
            read(on(w), 1 << high + k)
        keep()
        first, each, last = of.lines
        back(last)
        keep()
        for _ in range(of.turns):
            back(each)
            keep()
        if first:
            back(first)
            keep()
        if at != of.known:
            raise ValueError("the results are not those of the circuit")
        wrong = self.pack([*lanes, *(1 << high + k for k in range(LOGICAL))])
        return wrong, found[::-1]

    def measured(self) -> list[str]:
        """What the lines of the circuit measure besides single qubits, for each part of it."""
        left = [f"[.measure false {factors(w)}]" for w in self.of.checks]
        parts = []
        for part in self.of.noisy.parts:
            found = []
            for x in part.lines:
                if x.name == "MPP":
                    k = len(x.groups)
                    found.append(row(g[1:-1] for g in left[:k]))
                    left = left[k:]
                elif not x.source:
                    found.append("[]")
            parts.append(row(found))
        if left or [p.times for p in self.of.noisy.parts][-2:] != [self.of.turns, 1]:
            raise ValueError("the circuit has other parts than its text")
        return parts

    def experiment(self) -> str:
        """The assertion, and the table of its errors."""
        of, places = self.of, self.of.places
        wrong, states = self.flips
        parts = self.measured()
        names = ["before", "once", "behind"][-len(parts) :]
        lists = [
            f"def {name} : List (List Op) := {x}" for name, x in zip(names, parts, strict=True)
        ]
        given = f"(List.replicate {of.turns} once).flatten ++ behind"
        given = f"before ++ ({given})" if of.first else given
        event = "(.unequal 0)"
        for k in range(1, LOGICAL):
            event = f"(.or {event} (.unequal {k}))"
        asked = row(row(x) for x in of.asked)
        groups = row(f"⟨[{k}], [], [{k}]⟩" for k in range(LOGICAL))
        operators = row(map(factors, of.operators))
        lines = "\n".join(lists)
        return f"""import LogicalQ.StepsStretch
{self.imports}{self.head("Programs", "Table")}{self.title("the assertion, and its errors")}
{_clean(self.proofs["Checks"])}

{_clean(self.noises)}

namespace {self.space}
open Noise ScalerCore.Clifford
{self.assertion}
/-! What the lines of the circuit measure besides single qubits. -/
{lines}
def given : List (List Op) := {given}

/-- What the decoder reads, and what an error flips at each place of the circuit. -/
def found : Found where
  given := given
  asked := {{ bits := {asked}, parts := {groups}, event := {event} }}
  operators := {operators}
  places := LogicalQ.{self.folder}.places.flatten.map Ways.Site.flips
  shares := LogicalQ.{self.folder}.places.flatten.map Ways.Site.share
  errors := 3
  parts := {places.parts}
  parameter := "p"
  most := ({MOST.numerator}, {MOST.denominator})
  graph := []

/-- What a result flips, if it is wrong: first those of the circuit, then those of the operators in the event. -/
def wrong : ℕ := {wrong}
/-- What an error flips at the beginning, before each round, and at the end. -/
def states : List Flat := {column(states)}
def state (t : ℕ) : Flat := states.getD t {{}}
def lines (k : ℕ) : List Noisy := ({self.noise}.circuit.getD k ⟨0, []⟩).lines
/-- The place before round `t`. -/
def at_ (t : ℕ) : Pos := ⟨{of.known} + {DATA} * t, 0⟩
end {self.space}
"""

    # -- the derivation --

    def small(self, name: str, about: str, theorem: str, proof: str, *imports: str) -> str:
        """A file with one check of the kernel."""
        head = "".join(f"import {x}\n" for x in imports)
        return f"""{head}{self.head("Experiment")}{self.title(about)}namespace {self.space}
open Noise
theorem {name} : {theorem} := {proof}
end {self.space}
"""

    def rounds(self) -> str:
        """The errors of the circuit are those of the table, one round after the other."""
        of, turns = self.of, self.of.turns
        *first, each, _ = of.sizes
        before = sum(first)
        skip = 1 if of.first else 0
        final = turns + skip + 1
        table = [
            f"(found.{x}.drop {before})" if before else f"found.{x}" for x in ("places", "shares")
        ]
        where = f"⟨{of.results}, 0⟩"

        def piece(t: object) -> str:
            some = " ".join(f"(({x}.drop ({each} * {t})).take {each})" for x in table)
            return f"(at_ {t}) (at_ ({t} + 1)) (state ({t} + {skip})) (state ({t} + 1 + {skip})) {some}"

        rest = " ".join(f"({x}.drop ({each} * {turns}))" for x in table)
        last, one = len(of.noisy.parts) - 1, len(of.noisy.parts) - 2
        lines = [
            f"theorem ends_ : found.asked.last {QUBITS} start last_ found.operators (state {final}) = true := by decide +kernel",
            f"theorem behind_ : stretch reading behind (lines {last}) (at_ {turns}) last_ (state {turns + skip}) (state {final}) {rest} = true := by decide +kernel",
        ]
        if before:
            some = " ".join(f"(found.{x}.take {before})" for x in ("places", "shares"))
            lines.append(
                f"theorem before_ : stretch reading before (lines 0) (at_ 0) (at_ 0) (state 0) (state 1) {some} = true := by decide +kernel"
            )
        lines += [
            f"theorem round{t} : stretch reading once (lines {one}) {piece(t)} = true := by decide +kernel"
            for t in range(turns)
        ]
        lines.append(
            f"theorem each_round : ∀ t < {turns}, Stretch reading once (lines {one}) {piece('t')}"
        )
        lines += [f"  | {t}, _ => .of round{t}" for t in range(turns)]
        loop = f"(List.replicate {turns} (lines {one})).flatten ++ lines {last}"
        flow = f"Stretch.rounds (at_ := at_) (state := fun t => state (t + {skip})) {turns} each_round (.of behind_)"
        if before:
            loop = f"lines 0 ++ ({loop})"
            close = f"""  have all := (Stretch.of before_).join ({flow})
  rw [List.take_append_drop, List.take_append_drop] at all
  exact all"""
        else:
            close = f"  exact {flow}"
        text = "\n".join(lines)
        return f"""{self.head("Experiment")}{self.title("its errors, one round after the other")}namespace {self.space}
open Noise ScalerCore.Clifford
def reading : Reading := found.reading {QUBITS}
def last_ : Pos := {where}
def start : Start := (assertion.start []).getD []
theorem begins : assertion.start [] = some start := by decide +kernel
theorem first_ : after (start.map fun x => (.pad x.2 : Op)) = at_ 0 := by decide +kernel
{text}
theorem loop : unroll assertion.circuit = {loop} := rfl
/-- The errors of all rounds have the places of the certificate. -/
theorem all_rounds : Stretch reading found.given (unroll assertion.circuit) (after (start.map fun x => (.pad x.2 : Op))) last_ (state 0) (state {final}) found.places found.shares := by
  rw [first_, loop]
{close}
end {self.space}
"""

    def close(self) -> str:
        """The derivation, and the theorem."""
        name, parts = self.folder, self.of.places.parts
        first, *rest = self.end.terms
        last, small = self.end.positive, Fraction(1, 1000)
        value = Fraction(int(self.end.at(small) * 10**8), 10**8)
        big = f"{self.end.whole}"
        return f"""import LogicalQ.StepsWays
{self.head("Rounds", "Same", "Asked", "Walk", "Groups")}/-!
# {self.of.about}: a lower end for every decoder

At p = 1/1000 the end is {float(value)} (`at_small`). It is more than 0 for 0 < p ≤ {float(last)} (`positive`). For larger p it says nothing.

Written by `verified/prob/bicycle_count.py`.
-/
namespace {self.space}
open Noise LogicalQ.{name} Ways Layers ScalerCore.Clifford

/-- What an error flips, and its share, are in the certificate. -/
theorem fitting : families.Fits data found where
  places := rfl
  shares := rfl
  some := by decide +kernel
  each := by decide +kernel
  table := table_right
  sites := sites_right
  size := by decide
theorem shares_some : found.shares ≠ [] := by
  rw [fitting.shares]; exact fun h => fitting.some (List.map_eq_nil_iff.1 h)
/-- The table has the errors of the circuit, and without errors nothing is flipped. -/
theorem right : found.Right assertion := .of (by
    simp only [Found.same, Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨is_the_text, is_asked⟩) (Found.known_of walks) shares_some begins all_rounds ends_

theorem rate_is (V : Values) : found.rate V = V.number "p" / {parts} := by unfold Found.rate; rfl
theorem is_lower (V : Values) : poly {row(self.end.shares)} (V.number "p" / {parts}) = low.at V := by
  rw [low]; values; simp only [poly]; push_cast; ring
/-! The lines of the derivation. -/
def fact1 : FamiliesFact := .fact .flow
def fact2 : FamiliesFact := .effects
def fact3 : FamiliesFact := .independent
def fact4 : FamiliesFact := .families
def fact5 : FamiliesFact := .fact (.bound true .ge low)
section
variable (V : Values) (h0 : 0 ≤ V.number "p") (h1 : V.number "p" ≤ {MOST.numerator} / {MOST.denominator})
include h0 h1
omit h0 h1 in
theorem line1 : fact1.Holds assertion found families data V := right.flow (V := V)
theorem line2 : fact2.Holds assertion found families data V := H_merged right rfl h0 (h1.trans (le_of_eq (by norm_num [found])))
theorem line3 : fact3.Holds assertion found families data V :=
  H_independent fitting (by rw [rate_is]; positivity) (by rw [rate_is]; simp only [families]; push_cast; linarith)
omit h0 h1 in
theorem line4 : fact4.Holds assertion found families data V := H_families whole tally pairs_right many
theorem line5 : fact5.Holds assertion found families data V :=
  H_parts fitting (line1 V) (line3 V h0 h1) (line4 V) (by rw [rate_is]; simp only [families]; push_cast; nlinarith)
    (by
      rw [← is_lower, rate_is]
      exact end_right (D := {big}) (cuts := {row(self.end.cuts)}) (more := {row(self.end.more)}) (by decide +kernel) (by positivity) (by push_cast; norm_num; linarith))
end
theorem range (V : Values) (h : assertion.InRange V) : 0 ≤ V.number "p" ∧ V.number "p" ≤ {MOST.numerator} / {MOST.denominator} := by
  have h := h _ (List.mem_singleton.2 rfl)
  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h
  obtain ⟨⟨a, -⟩, b, -⟩ := h
  revert a b
  values
  exact fun a b => ⟨a, b⟩
/-- For these p the end is more than 0. -/
theorem positive (V : Values) (h0 : 0 < V.number "p") (h1 : V.number "p" ≤ {last}) : 0 < low.at V := by
  have two := pow_le_pow_left₀ h0.le h1 2
  have three := pow_le_pow_left₀ h0.le h1 3
  have := mul_pos (pow_pos h0 3) (show 0 < {first} - {rest[0]} * V.number "p" - {rest[1]} * V.number "p" ^ 2 - {rest[2]} * V.number "p" ^ 3 by norm_num at two three; linarith)
  rw [low]; values; linarith
theorem at_small (V : Values) (h : V.number "p" = 1 / 1000) : {value} ≤ low.at V := by
  rw [low]; values; rw [h]; norm_num
/-- **The lower end, for every decoder.** -/
theorem {name} : assertion.Holds :=
  right.every rfl (fun b hb => by obtain rfl := List.mem_singleton.1 hb; rfl) {self.noise}.fits (fun _ => rfl)
    (fun V h => ⟨(range V h).1, (range V h).2.trans (le_of_eq (by norm_num [found]))⟩)
    fun V h b hb => by obtain rfl := List.mem_singleton.1 hb; exact line5 V (range V h).1 (range V h).2
end {self.space}
#print axioms {self.space}.{name}
#eval IO.println ("\\n".intercalate {self.space}.assertion.text)
#eval IO.println ("\\n".intercalate ((LogicalQ.Families.text {self.space}.assertion {self.space}.found LogicalQ.{name}.families) ++
  [{", ".join(f"{self.space}.fact{i}" for i in range(1, 6))}].map (·.text {self.space}.assertion {self.space}.found LogicalQ.{name}.families)))
"""

    def files(self) -> dict[str, str]:
        """The text of each file. The last one has the theorem."""
        found = ways.modules(
            self.families, f"LogicalQ.{self.folder}", self.folder, "bicycle_count.py", self.of.about
        )
        found |= {
            "Programs": self.programs(),
            "Experiment": self.experiment(),
            "Rounds": self.rounds(),
            "Same": self.small(
                "is_the_text",
                "its circuit is that of the text",
                "assertion.same found.given = true",
                "Experiment.same_of (by decide +kernel)",
                "LogicalQ.StepsSame",
            ),
            "Asked": self.small(
                "is_asked",
                "what the decoder reads, and the event",
                "assertion.asked = some (found.asked, found.operators)",
                "by decide +kernel",
            ),
            "Walk": self.small(
                "walks",
                "without errors nothing is flipped, back from the end with one rule for each operation",
                "found.walk assertion = true",
                "by decide +kernel",
            ),
        }
        found = {f"{self.folder}/{name}": text for name, text in found.items()}
        return found | {self.folder: self.close()}


ORDER = "Programs", "Table", "Experiment", "Pairs", "Groups", "Same", "Asked", "Walk", "Rounds"


def write(which: str, out: Path) -> None:
    """Search the families, and write all files."""
    of = experiment(which)
    keep = out / f"{of.name}.pickle"
    out.mkdir(parents=True, exist_ok=True)
    made = Written(of, ways.search(of.places, keep))
    for name, text in made.files().items():
        file = out / f"{name}.lean"
        file.parent.mkdir(exist_ok=True)
        file.write_text(text, encoding="utf-8", newline="\n")
        print(name, len(text) // 1024, "kB")
    print(made.end.terms)


if __name__ == "__main__":
    write(sys.argv[1], Path(sys.argv[2]))
