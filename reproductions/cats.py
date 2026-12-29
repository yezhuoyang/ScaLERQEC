"""Numbers about syndrome measurement with cat states, d = 3 (arXiv:2208.05601), as files for Lean.

`Mean` is the mean number of rounds of a program with `if`. Its file has the assertion that people read, its derivation line by line, and at last a theorem with all layers: the code, the programs
with their triples, the noise, and the assertion. The error rates of the same programs are in `cat_curves.py`.

What does not depend on p stands once in the library `verified/prob/CatStates`: the programs, the order in which the kernel adds up the errors, and the steps
from its sums to the assertions. So a file has only the sums for its p. Python finds these numbers, and Lean checks all of them. Nothing is sampled.

    python reproductions/cats.py            # writes the modules of the library that come from Python: the code, the programs, and the order of the sums
    python reproductions/cats.py --check    # says whether they are still the same
"""

from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction
from functools import cache, cached_property
from math import lcm
from pathlib import Path

import stim

from scalerqec.certify import _factors
from scalerqec.certify._factors import Chance, Test, bit, every
from scalerqec.certify._kept import Table, table_of
from scalerqec.claims.averages import Average, between
from scalerqec.claims.averages import _expression as expression
from scalerqec.claims.schemes.form import Form
from scalerqec.language import LanguageError
from scalerqec.logicalq import Code, Program
from scalerqec.logicalq._noise_lean import Writer, row
from scalerqec.logicalq._noise_lean import text as quoted

LIBRARY = Path(__file__).parents[1] / "verified/prob/CatStates"
X_CHECKS = [[1, 2, 3, 4], [0, 1, 3, 5], [3, 4, 5, 6]]
MEASURED = [("CZ", [0, 1, 3, 5], 4), ("CZ", [1, 2, 3, 4], 3), ("CZ", [3, 4, 5, 6], 5)]
MEASURED += [("CX", [0, 1, 3, 5], 1), ("CX", [1, 2, 3, 4], 0), ("CX", [3, 4, 5, 6], 2)]
ALL = " ".join("*".join(f"{x}{q}" for q in check) for x in "XZ" for check in X_CHECKS)


def circuit(k: int, p: str = "0.001") -> stim.Circuit:
    """``k`` rounds of the six checks with cat states, and then all checks and Z̄ without errors.

    Result ``i`` of round ``r`` is detector ``6r + i``, compared with the check at the beginning. ``6k + i`` is the check at the end, compared with the
    last round.
    """
    apart = 7 + 24 * k
    logical = f"MPP Z0*Z1*Z2*Z{apart}"
    lines, count = [f"R {apart}", logical, f"MPP {ALL}"], 7
    for r in range(k):
        places = {}
        for j, (gate, qubits, check) in enumerate(MEASURED):
            a = 7 + 24 * r + 4 * j
            cat = " ".join(str(a + i) for i in range(4))
            both = " ".join(f"{a + i} {q}" for i, q in enumerate(qubits))
            lines += [f"R {a}", f"RX {a + 1} {a + 2} {a + 3}"]
            lines += [f"CX {a + i} {a}" for i in (1, 2, 3)]
            lines += [f"H {cat}", f"DEPOLARIZE1({p}) {cat}", f"{gate} {both}"]
            lines += [f"DEPOLARIZE2({p}) {both}", f"MX({p}) {cat}"]
            places[check] = [count + 4 * j + i for i in range(4)]
        count += 24
        for i in range(6):
            lines += ["DETECTOR " + " ".join(f"rec[{x - count}]" for x in [1 + i, *places[i]])]
        lines += ["TICK"]
    lines += [f"MPP {ALL}"]
    for i in range(6):
        lines += [f"DETECTOR rec[{i - 6}] " + " ".join(f"rec[{x - count - 6}]" for x in places[i])]
    lines += [logical, f"OBSERVABLE_INCLUDE(0) rec[{-count - 7}] rec[-1]"]
    return stim.Circuit("\n".join(lines))


@cache
def table(k: int) -> Table:
    """What each error flips in ``k`` rounds, with the shares 5, 1 and 15 of p/15."""
    found = table_of(circuit(k))
    assert found.denominator == 15000
    return found


# The conditions


def same(r: int, q: int) -> list[Test]:
    """Rounds ``r`` and ``q`` have the same results."""
    return [~bit(6 * r + i, 6 * q + i) for i in range(6)]


zero = [~bit(i) for i in range(6)]
differ = ~every(same(0, 1))
again = ~every(same(1, 2))


@dataclass(frozen=True)
class Sum:
    """One sum of the kernel: how likely it is that all conditions hold after ``k`` rounds. The order of its steps is the same for every p."""

    name: str
    k: int
    tests: tuple[Test, ...]
    lean: str
    """These conditions in Lean"""

    @cached_property
    def plan(self) -> tuple[list[tuple], int]:
        """The steps with the shares of p/15, and how many sets of results are open at a time."""
        steps, slots = _factors.plan(table(self.k), self.tests)
        found = []
        for step in steps:
            if step[0] == "errors":
                _, _, common, kind, entry = step
                shares = [(share * common, flips) for share, flips in kind]
                (common,) = [c for c in (15, 5, 3, 1) if all(x % c == 0 for x, _ in shares)][:1]
                step = ("errors", common, [(x // common, flips) for x, flips in shares], entry)
            found.append(step)
        return found, slots

    @property
    def order(self) -> str:
        """The steps for Lean."""
        lines, number = [], 0
        for name, *rest in self.plan[0]:
            if name == "enter":
                words = f"{rest[0]} {[*rest[1]]}"
            elif name == "leave":
                words = f"{rest[0]}"
            elif name == "times":
                how = ", ".join(f"({_factors._places(s)}, {[*x]})" for s, x in rest[1].items())
                words = f"{rest[0].text()} [{how}]"
            else:
                words, number = f"{number} {rest[0]} {rest[1]}", number + 1
            lines.append(f".{name} {words}")
        return f"def {self.name} : List Line := [{f',{NEW}'.join(lines)}]"

    def at(self, a: int, b: int) -> tuple[Chance, int]:
        """The sum for p = a/b, and for each place with errors a bit: how far Lean shifts the entries after it."""
        steps: list[tuple] = []
        for step in self.plan[0]:
            if step[0] == "errors":
                _, common, kind, entry = step
                kind = tuple((x * a, flips) for x, flips in kind)
                step = ("errors", 15 // common * b, common, kind, entry)
            steps.append(step)
        found = _factors.add_up(steps, self.plan[1], self.tests)
        shifts = [r - den.bit_length() + 1 for name, den, _, r, _ in _errors(found)]
        assert set(shifts) <= {0, 1}
        return found, sum(x << i for i, x in enumerate(shifts))

    def theorem(self, name: str, a: int, b: int) -> tuple[list[str], Fraction, Fraction]:
        """The theorem that the kernel adds up, and its two ends."""
        found, shifts = self.at(a, b)
        size = lcm(found.low.denominator, found.high.denominator)
        ends = [f"({int(x * size)} / {size})" for x in (found.low, found.high)]
        lines = [
            f"theorem {name} : LerProof.Factors.Within (after{self.k} {a} {b}) {self.lean} {' '.join(ends)} :=",
            f"  LerProof.Factors.ok_sound (w := {found.width}) (n := {found.slots}) (s := {found.bits}) (steps := steps {a} {b} {shifts:#x} {self.name}) (by decide +kernel)",
        ]
        return lines, found.low, found.high


NEW = "\n  "


def _errors(found: Chance) -> Iterator[tuple]:
    return (step for step in found.steps if step[0] == "errors")


AB = Sum("twoDiffer", 2, (differ,), "[differs 0 1]")
BC = Sum("threeDiffer", 3, (differ, again), "[differs 0 1, differs 1 2]")
A0 = Sum("oneFires", 1, (~every(zero),), "[nonzero 0]")


@dataclass(frozen=True)
class Rule:
    """One of the three rules for the number of rounds."""

    plan: str
    """its name in `CatStates/Rounds.lean`"""
    qubits: int
    turns: int
    """the most rounds"""
    means: tuple[Sum, ...]
    """how likely each further round is"""


RULES = {
    "Shor": Rule("shor", 103, 4, (AB, BC)),
    "AdaptiveStrong": Rule("strong", 79, 3, (AB,)),
    "AdaptiveWeak": Rule("weak", 55, 2, (A0,)),
}
"""By the names of the programs"""
PROVED = {
    "Shor": "shorRule",
    "AdaptiveStrong": "adaptiveStrong",
    "AdaptiveWeak": "adaptiveWeak",
}
"""The theorem in the library that a program keeps its specification"""
SUMS = (AB, BC, A0)


def fraction(p: str) -> tuple[int, int]:
    """``0.001`` is 1/1000, with a power of ten below the line.

    Raises:
        LanguageError: If the noise model has no such p.
    """
    if not 0 < Decimal(p) <= Decimal("0.75"):
        raise LanguageError(f"`CatGates` is for p ≤ 3/4, and p is {p}")
    exponent = -int(Decimal(p).as_tuple().exponent)
    return int(Decimal(p).scaleb(exponent)), 10**exponent


@dataclass(frozen=True)
class Mean(Form):
    """The mean number of rounds of a program at one value of p.

    Attributes:
        name: The name of the theorem.
        program: `Shor`, `AdaptiveStrong` or `AdaptiveWeak`.
        p: A decimal up to 0.75, or 1: then the noise is written by the probability of each error.
        digits: So many digits stand after the point.
    """

    name: str
    program: Program
    p: str
    digits: int = 9

    what = "𝔼[ rounds ]"

    @property
    def title(self) -> str:
        """The name of the file and of its namespace: the theorem and p."""
        return f"{self.name}_{self.p.replace('.', '_')}"

    @property
    def at(self) -> tuple[int, int]:
        """The numbers a and b with p = a/b."""
        return (1, 1) if self.p == "1" else fraction(self.p)

    @property
    def rule(self) -> Rule:
        return RULES[self.program.definition.name]

    @property
    def model(self) -> str:
        return "CatGatesTo1" if self.p == "1" else "CatGates"

    @cached_property
    def _sums(self) -> list[tuple[list[str], Fraction, Fraction]]:
        return [x.theorem(f"sum{i}", *self.at) for i, x in enumerate(self.rule.means, 1)]

    @cached_property
    def _ways(self) -> list:
        """The ends of each way with a call, and at last those of the mean, as the text has them."""
        return self._open.added([(low, high) for _, low, high in self._sums], self.digits)

    @cached_property
    def _open(self) -> Average:
        """The assertion without its ends."""
        return Average.of(
            self.name,
            self.program,
            range=[f"p = {self.p}"],
            ends=(),
            noise=f"{self.model}(p, data)",
            sets=["data ≔ {q[i] | i ∈ {0..6}}"],
        )

    @cached_property
    def assertion(self) -> Average:
        """What people read."""
        return replace(self._open, ends=self._ways[-1])

    @property
    def spec(self) -> str:
        return str(self.assertion)

    @property
    def ends(self) -> tuple[Fraction, Fraction]:
        """Both ends, as they are printed."""
        (_, low), (_, high) = self._ways[-1]
        return Fraction(low), Fraction(high)

    @property
    def low(self) -> Fraction:
        """The lower end."""
        return self.ends[0]

    @property
    def high(self) -> Fraction:
        """The upper end."""
        return self.ends[1]

    @property
    def formula(self) -> str:
        """The statement in one line."""
        low, high = map(float, self.ends)
        return f"{low:.10g} ≤ {self.what} ≤ {high:.10g} at p = {self.p}"

    def whole(self, code: Code) -> str:
        """The file for Lean with all layers."""
        return self.lean

    @cached_property
    def lean(self) -> str:
        """The file, with all layers."""
        rule, (a, b), of = self.rule, self.at, self.assertion
        noise, program = "upTo1" if self.p == "1" else "usual", self.program.definition.name
        limit = "one_allowed" if self.p == "1" else "gates_allowed"
        both, plan = "(by simp [both])", f"{rule.plan} {noise}"
        begins = {x.k: f"{rule.plan.title()}{x.k}" for x in rule.means}
        out = [
            "import CatStates.Averages",
            f"import CatStates.Runs{rule.plan.title()}",
            f"/-! {program}, p = {self.p}: `reproductions/p2208_05601.py` writes this file. -/",
            "set_option maxRecDepth 1000000",
            "set_option maxHeartbeats 0",
            "set_option linter.dupNamespace false",
            f"namespace LogicalQ.Noise.CatStates.{self.title}",
            "open AverageCalls",
            "",
            "/-! ## The sums of the kernel -/",
        ]
        out += [
            f"theorem table{k} : isTable {k} {rule.qubits} ({x}.before {noise}) {a} {b} (after{k} {a} {b}) = true := by decide +kernel"
            for k, x in begins.items()
        ]
        out += [line for lines, _, _ in self._sums for line in lines]
        turns = row([f"r{'₀₁₂₃'[r]} {noise}" for r in range(rule.turns)])
        own = of.lean(
            (31, rule.qubits),
            program=f"Checked.{program}.counted",
            body="Checked.ShorRound.program",
            spec="Checked.ShorRound.spec",
            noise=f"{noise}.model",
            data="data",
            turns=turns,
        )
        out += ["", own, "", "/-! ## The derivation -/"]
        write = Writer({"p": "ℝ"})

        def ends(some: Sequence[tuple[str, str]]) -> str:
            return row([f"(.{SIGNS[s]}, {write.rate(expression(x))})" for s, x in some])

        counted = [i for i, (_, calls) in enumerate(of.ways) if calls]
        ways, mean = self._ways[:-1], self._ways[-1]
        facts = [f".way {i} {ends(e)}" for i, e in zip(counted, ways, strict=True)]
        facts += [".split", f".mean {ends(mean)}"]
        says = [between(of.ways[i][0], e) for i, e in zip(counted, ways, strict=True)]
        says += [of.split, between(of.asks, mean)]
        out += [f"def R : Deciding := ({plan}).run (bits 3)"]
        out += [f"def fact{i} : AverageCalls.Fact := {x}" for i, x in enumerate(facts, 1)]
        names = ", ".join(f"fact{i}" for i in range(1, len(facts) + 1))
        out += [f"#guard [{names}].map (assertion.line R) = ["]
        out += [f"  {f',{NEW}'.join(map(quoted, says))}]", ""]
        out += [
            f"/-- `p = {self.p}` -/",
            f"theorem value {{V : Values}} (h : assertion.InRange V) : at_ {a} {b} V := at_right h.1 h.2 (by norm_num [Rate.at])",
            "",
        ]
        for i, x in enumerate(rule.means, 1):
            out += [
                f"theorem line{i} (V : Values) (h : assertion.InRange V) : assertion.fact R start V fact{i} :=",
                "  H_way_plan rfl (by norm_num [Rate.at]) (by norm_num [Rate.at]) fun ψ hψ =>",
                f"    ends (N := {noise}) (by decide) ({begins[x.k]}.noise _ {both}) ({begins[x.k]}.quiet _ {both}) table{x.k} sum{i} (by decide +kernel) (by decide) (by decide) (value h) hψ",
                "",
            ]
        s = len(ways) + 1
        out += [
            f"theorem line{s} (V : Values) : assertion.fact R start V fact{s} :=",
            f"  H_calls (Plan.fine_right ({rule.plan}_fine _ {both}))",
            "",
        ]
        pairs, found, left = [], ".nil", iter(ways)
        for _, calls in of.ways:
            some = next(left) if calls else ()
            two = ", ".join(f"({write.rate(expression(x))} : Rate).at V" for _, x in some)
            pairs.append(f"({two or '0, 0'})")
        number = s
        for _, calls in reversed(of.ways):
            number -= bool(calls)
            one = f".inr (between (line{number} V h) rfl hψ)" if calls else ".inl rfl"
            found = f".cons ({one}) {found if found == '.nil' else f'({found})'}"
        first, counts = of.split.split(" ")[4], row([str(calls) for _, calls in of.ways])
        sign = "by constructor <;> norm_num [Rate.at, Sign.Holds]"
        out += [
            f"theorem line{s + 1} (V : Values) (h : assertion.InRange V) : assertion.fact R start V fact{s + 1} :=",
            f"  H_mean_plan (line{s} V) (first := {first}) (counts := {counts}) rfl rfl (qs := [{', '.join(pairs)}])",
            f"    (fun ψ hψ => {found})",
            f"    (List.forall_mem_cons.2 ⟨{sign}, List.forall_mem_cons.2 ⟨{sign}, List.forall_mem_nil _⟩⟩)",
            "",
            "/-- **The assertion**, from the last line -/",
            f"theorem {self.name} : assertion.Holds :=",
            f"  assertion.holds (by decide +kernel) Checked.ShorRound.meets (fun V h => {limit} (value h).2 (by norm_num)) (by simp [assertion]) (start := start) (by decide +kernel)",
            f"    (reads := roundReads) (by decide +kernel) (k := 3) (P := {plan}) rfl (B := bits 3) (by decide +kernel) ({rule.plan}_runs _ {both}) (fun V h => line{s + 1} V h)",
            "",
            "/-- **All layers**: the code, the program that is called, the program with its counter, the noise, and the assertion. -/",
            f"theorem layers : Code ∧ ShorRound ∧ {program} ∧ {noise}.model.Promised ∧ assertion.Holds :=",
            f"  ⟨code, shorRound, {PROVED[program]}, {'gatesTo1' if self.p == '1' else 'gates'}_promised, {self.name}⟩",
            "#print axioms layers",
            f"end LogicalQ.Noise.CatStates.{self.title}",
            "",
        ]
        return "\n".join(out)


SIGNS = {"≥": "ge", "≤": "le", "=": "eq"}
LOOKUP = (0, 1, 1, 1, 0, 0, 0, 0)
"""What the decoder answers for the eight syndromes 000, 100, 010, 110, …"""


# The library


def _module(name: str, title: str, text: str) -> str:
    """The text that Python writes for a program or a code, as a module with a namespace of its own."""
    head, body = text.split("namespace LogicalQ.Checked\n", 1)
    imports = "".join(x for x in head.splitlines(True) if x.startswith("import "))
    body = body.replace("end LogicalQ.Checked\n", f"end LogicalQ.Checked.{name}\n")
    return (
        f"{imports}/-!\n# {title}\n\nPython writes this file: `python reproductions/cats.py`.\n-/\n"
        "set_option maxRecDepth 1000000\nset_option maxHeartbeats 0\nset_option linter.dupNamespace false\n"
        f"namespace LogicalQ.Checked.{name}\n{body}"
    )


def library() -> dict[str, str]:
    """The modules of the library that come from Python, by their names."""
    from p2208_05601 import AdaptiveStrong, AdaptiveWeak, Shor, ShorRound

    from scalerqec.logicalq.library import Color

    out = {"Code": _module("Steane", "The Steane code", str(Color(3).proof.lean))}
    for program, title in (
        (ShorRound, "A round: the six checks, each with a cat state"),
        (Shor, "Shor's rule: until two rounds in a row agree, at most four"),
        (AdaptiveStrong, "The strong rule: a third round if the first two differ"),
        (AdaptiveWeak, "The weak rule: a second round if a check is violated"),
    ):
        name = program.definition.name
        out[name] = _module(name, title, str(program.proof.lean))
    return {
        **out,
        "Sums": sums(SUMS, (1, 2, 3), SUMS_HEAD),
        "Rows4": sums((), (4,), ROWS_HEAD),
    }


def sums(some: Sequence[Sum], rounds: Sequence[int], head: str) -> str:
    """What each error flips after so many rounds, and the order of these sums."""
    out = [head]
    for k in rounds:
        found = table(k)
        rows = f",{NEW}".join(str([*places]) for places in found.rows)
        out += [
            f"/-- The errors of {k} rounds, and at last of the six checks without noise: none -/",
            f"def rows{k} : List (List (ℕ × ℕ)) := [{rows}]",
            f"def after{k} : ℕ → ℕ → LerProof.Circuit := after {found.detectors} rows{k}",
            "",
        ]
    out += [x.order + "\n" for x in some]
    return "\n".join([*out, "end LogicalQ.Noise.CatStates", ""])


ROWS_HEAD = """import CatStates.Sums
/-!
# What each error of four rounds flips

Python writes this file: `python reproductions/cats.py`.  Nobody has to believe it: the kernel compares the table with the program and its noise.
-/
set_option maxRecDepth 1000000
namespace LogicalQ.Noise.CatStates
"""
SUMS_HEAD = """import LerProof.Factors
import Mathlib.Data.Nat.Notation
/-!
# What each error flips, and the order in which the kernel adds up the errors

Python writes this file: `python reproductions/cats.py`.  It is the same for every `p = a/b`.  Nobody has to believe it: the kernel compares the table with the program and its noise, for each
`p`, and checks every step of a sum.
-/
set_option maxRecDepth 1000000
namespace LogicalQ.Noise.CatStates
open LerProof (Factors.Test Factors.Step)

/-- The errors of a circuit for `p = a/b`: a pair `(v, s)` is an error with the probability `s·p/15` that flips the bits of `v`. -/
def after (bits : ℕ) (rows : List (List (ℕ × ℕ))) (a b : ℕ) : LerProof.Circuit where
  den := 15 * b
  ops := rows.map fun r => .noise (r.map fun x => ⟨x.2 * a, [], [], (List.range (bits + 1)).filter x.1.testBit⟩)
  detectors := (List.range bits).map ([·])
  observables := [[bits]]

/-- One step of a sum, for every `p` -/
inductive Line
  | enter (i : ℕ) (φ : List ℕ)
  | leave (i : ℕ)
  /-- The errors of the place number `i`: a pair `(s, v)` has the probability `c·s·p/15`. -/
  | errors (i c : ℕ) (kind : List (ℕ × ℕ))
  | times (t : Factors.Test) (how : List (List ℕ × List ℕ))
/-- The steps for `p = a/b`.  Bit `i` of `shifts` says how far the entries are shifted after the place number `i`. -/
def steps (a b shifts : ℕ) (l : List Line) : List Factors.Step := l.map fun
  | .enter i φ => .enter i φ
  | .leave i => .leave i
  | .errors i c kind => .errors (15 / c * b) c (Nat.log2 (15 / c * b) + (if shifts.testBit i then 1 else 0)) (kind.map fun x => (x.1 * a, x.2))
  | .times t how => .times t how
"""


def main() -> None:
    only_look = "--check" in sys.argv[1:]
    for name, text in library().items():
        file = LIBRARY / f"{name}.lean"
        same = file.exists() and file.read_text(encoding="utf-8") == text
        if not (same or only_look):
            file.write_text(text, encoding="utf-8", newline="\n")
        print(name, len(text.splitlines()), "lines", "as before" if same else "other text")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
