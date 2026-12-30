"""The mean number of rounds, if a round is repeated until a rule stops it, as a file for Lean.

All rounds have the same noise, and an error changes only the results of its own round and those after it. So for each two results s[r − 1] and s[r] it only matters
whether they are the same. Where two runs of such comparisons have a comparison between them, they are independent. So with

    Eₖ ≔ ℙ[ k comparisons in a row say equal ]

there is a sum of products of the Eₖ above the counter for each word of comparisons, and another one below it. Python has these sums, and Lean checks them for each word.
Each Eₖ has two ends for every p, as in `share`. So the number of rounds that the rule allows makes no table larger.

For a large p two results are almost never the same, so the calls go on up to the limit. Then one upper end of E₁ for all these p is enough for each rule: see `Limit`.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property, reduce
from itertools import product
from math import ceil, floor, prod
from typing import ClassVar

import stim

from scalerqec.certify import _kept, _spectrum, _spectrum_curve
from scalerqec.claims.derived import Read, Step
from scalerqec.claims.edges import shares_of
from scalerqec.claims.schemes.form import HOLDS, AtP, EveryP
from scalerqec.claims.schemes.near import Shares, _lines, _strings, _tenths
from scalerqec.claims.schemes.share import RAISED, _end, _none, _rows
from scalerqec.logicalq import Noise, Program
from scalerqec.logicalq._algebra import Word
from scalerqec.logicalq._noise_on import NoisyCircuit

LOWERED = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
Run = tuple[bool, int]
"""``(False, 2)``: two comparisons in a row, with a result before them. ``(True, 2)``: the first two of all, where the first result is compared with 0."""
Sum = tuple[tuple[int, tuple[Run, ...]], ...]
"""``5 − E₁ + 2·E₁²``: each multiple, and the runs whose probabilities are multiplied."""


def _runs(places: str) -> tuple[Run, ...]:
    """The runs of 1 in ``0110100``. The place 0 is the comparison of the first result with 0."""
    found = re.finditer("1+", places)
    return tuple(
        sorted(((x.start() == 0, len(x[0])) for x in found), key=lambda k: 2 * k[1] + k[0])
    )


@dataclass(frozen=True)
class Rule:
    """When the calls end.

    Attributes:
        calls: The name of the program that repeats the round.
        most: The most rounds.
        equal: It ends when the last ``equal + 1`` results are the same.
        words: Or it ends when the comparisons are one of these words, such as ``"011"``, where 1 is a comparison of two results that differ.
        zero: The words begin with the comparison of the first result with 0.
        low: Sums that are at most the counter: how many times each ``[ the comparisons in this set are equal ]`` is taken, for sets such as ``"01100000"``.
        high: Sums that are at least the counter.
    """

    calls: str
    most: int
    equal: int = 0
    words: tuple[str, ...] = ()
    zero: bool = False
    low: tuple[Mapping[str, int], ...] = ()
    high: tuple[Mapping[str, int], ...] = ()

    @property
    def comparisons(self) -> int:
        """Those that the rule can look at before the last round."""
        return self.most - 1

    def rounds(self, equal: Sequence[bool]) -> int:
        """The counter, if these comparisons say equal."""
        for r in range(1, len(equal) + 1):
            here = equal[:r]
            word = "".join("01"[not x] for x in here[not self.zero :])
            if all(here[-self.equal :]) and r > self.equal if self.equal else word in self.words:
                return r
        return len(equal) + 1

    def check(self) -> None:
        """Compare the sums with the counter for each word.

        Raises:
            ValueError: If one of them is on the other side.
        """
        for equal in product((False, True), repeat=self.comparisons):
            counter = self.rounds(equal)
            for some, sign in ((self.low, 1), (self.high, -1)):
                for one in some:
                    value = sum(
                        k
                        for places, k in one.items()
                        if all(x or y == "0" for x, y in zip(equal, places, strict=True))
                    )
                    if sign * value > sign * counter:
                        raise ValueError(f"{one} is {value} for {equal}, and the counter {counter}")

    @property
    def period(self) -> int:
        """If it ends the calls early, one of the comparisons number k, 2·k, … says equal."""
        return self.equal or 1

    @property
    def first(self) -> bool:
        """Whether this can be the comparison of the first result with 0."""
        return self.zero and any("0" not in word[1:] for word in self.words)

    @property
    def singles(self) -> Sum:
        """A sum that is at most the counter: it loses at most what is left after the first of these comparisons that says equal."""
        many = self.comparisons
        later = sum(many - k for k in range(1, many) if (k + 1) % self.period == 0)
        return (
            (self.most, ()),
            (-later, ((False, 1),)),
            *([(-many, ((True, 1),))] if self.first else []),
        )

    @staticmethod
    def sum(one: Mapping[str, int]) -> Sum:
        """The sum of products that has the same mean."""
        found: Counter[tuple[Run, ...]] = Counter()
        for places, k in one.items():
            found[_runs(places)] += k
        # first those with few comparisons
        order = sorted(found, key=lambda x: (sum(k for _, k in x), len(x), x))
        return tuple((found[x], x) for x in order if found[x])

    @property
    def runs(self) -> tuple[Run, ...]:
        """All runs in these sums."""
        sums = [self.sum(one) for one in (*self.low, *self.high)]
        return tuple(
            sorted({k for x in sums for _, some in x for k in some}, key=lambda k: (k[0], k[1]))
        )

    @property
    def lean(self) -> str:
        if self.equal:
            return f".equal {self.equal}"
        words = ", ".join(f"[{', '.join(_bool(x == '1') for x in word)}]" for word in self.words)
        return f".words {_bool(self.zero)} [{words}]"

    def lines(self, s: str) -> list[str]:
        """The rule as people read it."""
        if self.equal:
            some = [f"{s}[r − {k}]" if k else f"{s}[r]" for k in range(self.equal, -1, -1)]
            return [f"until {' = '.join(some)}, at most {self.most} times"]
        first = f"{s}[0] ≠ 0, {s}[0] ≠ {s}[1]" if self.zero else f"{s}[0] ≠ {s}[1], {s}[1] ≠ {s}[2]"
        return [
            f"until δ ∈ {{{', '.join(self.words)}}}, at most {self.most} times",
            f"δ ≔ ({first}, …)",
        ]


@dataclass(frozen=True)
class Calls:
    """A round with its noise, and what Lean finds out about it once for all rules.

    Attributes:
        round: The program that is called. It takes a block and gives it back with its results.
        noise: The noise, with its values.
        p: Its value of p, which is the largest one of the theorems.
        sets: What the names of sets in the noise stand for, as people read it.
    """

    round: Program
    noise: Noise
    p: Fraction
    sets: tuple[str, ...] = ()

    @cached_property
    def plain(self) -> stim.Circuit:
        """One call without noise. The next one uses the same qubits, because each call prepares them again."""
        ops = [
            op
            for op in self.round.trial(unproved=True).circuit().flattened()
            if op.name not in (*NOTES, "MPP")
        ]
        return stim.Circuit("\n".join(map(str, ops)))

    @cached_property
    def noisy(self) -> NoisyCircuit:
        return self.noise.on(self.plain)

    @cached_property
    def reads(self) -> list[list[int]]:
        """The measurements of a call whose sum each result is."""
        meaning = self.round.cases[0]
        # |0⟩ is a measurement and a correction, too, but its result has no name
        number, count = [], 0
        for name in meaning.results:
            number.append(count)
            count += bool(name)
        return [[number[k] for k in _bits(b.of)] for b in meaning.outputs[self._results]]

    @property
    def _block(self) -> str:
        return self.round.definition.parameters[0].names[0]

    @property
    def _results(self) -> str:
        return self.round.definition.results[1].names[0]

    @cached_property
    def shares(self) -> Shares:
        """What the errors of a round flip: first in the comparison with the round before, and then in that of the next round with it."""
        many, three = self.plain.num_measurements, self.plain * 3
        for r in (1, 2):
            for bits in self.reads:
                places = [(r + k) * many + b - 3 * many for k in (-1, 0) for b in bits]
                three.append("DETECTOR", [stim.target_rec(x) for x in places])
        rows = shares_of(self.noise.on(three))
        rows = rows[len(rows) // 3 : 2 * len(rows) // 3]
        out = [[(v, k / self.p * UNIT) for v, k in row] for row in rows]
        if any(k.denominator > 1 for row in out for _, k in row):
            raise ValueError(f"1/{UNIT} is no common unit of the shares")
        return [[(v, int(k)) for v, k in row] for row in out]

    def table(self, run: Run) -> Shares:
        """The places for a run: its own rounds, and the one before it, if there is one."""
        size = len(self.reads)
        bits = (1 << size * run[1]) - 1
        before = [] if run[0] else [[(v >> size & bits, k) for v, k in row] for row in self.shares]
        return before + [
            [(v << size * r & bits, k) for v, k in row]
            for r in range(run[1])
            for row in self.shares
        ]

    def curve(self, run: Run, many: int) -> _spectrum_curve.Curve:
        """Both ends of this Eₖ for every p, from so many numbers. All rules use the same ones."""
        if (run, many) not in self._found:
            size, unit = len(self.reads) * run[1], UNIT * self.p.denominator
            whole = _kept.Table(unit, size, tuple(map(tuple, self.table(run))))
            self._found[run, many] = _spectrum_curve.kept_curve(whole, UNIT, many)
        return self._found[run, many]

    @cached_property
    def _found(self) -> dict[tuple[Run, int], _spectrum_curve.Curve]:
        return {}

    @property
    def qubits(self) -> int:
        return self.plain.num_qubits

    # The text

    def text(self, name: str, range_: str, ends: str, rule: Rule, lets: Sequence[str] = ()) -> str:
        """An assertion as people read it."""
        q, s, one = self._block, self._results, self.round.definition
        return "\n".join(
            [
                f"theorem {name} (p : ℝ)",
                range_,
                f"{{ {self._before} }}",
                f"{{ {ends} }}",
                *(f"  {x}" for x in lets),
                f"rounds ← {rule.calls}({q})",
                f"  repeat {q}, {s}[r] ← {one.name}({q}) for r = 0, 1, …",
                *(f"  {x}" for x in rule.lines(s)),
                f"  rounds counts the calls of {one.name}",
                f"  {one.name}({q}) : ({q}, {s}) ⊨ {', '.join(map(str, one.flows))}",
                f"{self.noise.name.partition('(')[0].strip()}({', '.join(self.noise.numbers)})",
                *(f"  {x}" for x in self.sets),
            ]
        )

    @property
    def _before(self) -> str:
        return f"{self.round.definition.parameters[0]}, any state of the code"

    # For Lean

    def file(self, *body: str) -> str:
        """The file: the round, its noise, and this."""
        parts = [str(self.round.proof.lean), str(self.noisy.proof.lean)]
        imports = dict.fromkeys(
            x for text in parts for x in re.findall(r"^import .*$", text, re.MULTILINE)
        )
        program, noise = (
            re.sub(r"^(set_option|import) .*\n", "", text, flags=re.MULTILINE).strip()
            for text in parts
        )
        head = [
            *imports,
            "import LogicalQ.RepeatInLine" if self.long else "import LogicalQ.RepeatLines",
            "set_option autoImplicit false",
            "set_option Elab.async false",
            "set_option maxRecDepth 1000000",
            "",
            program,
            "",
            noise,
            "",
            "namespace LogicalQ.Stated",
            "open Noise RepeatCalls",
        ]
        return "\n".join([*head, *body, "end LogicalQ.Stated", ""])

    @cached_property
    def checks(self) -> Sequence[Word]:
        """The checks of the block."""
        found: Sequence[Word] = self.round.cases[0].inputs[self._block].code.checks
        return found

    @property
    def long(self) -> bool:
        """Whether the kernel goes through the round for one check at a time, because it needs too much memory for all together. Then each large proof is a part of its own, for one run of Lean."""
        return len(self.checks) > 30

    def _part(self, name: str) -> list[str]:
        """Here a new part of a long text begins (`scalerqec.claims.schemes.parts`)."""
        return [f"-- part {name}"] * self.long

    def assertion(
        self, name: str, range_: str, ends: str, rule: Rule, text: str, lets: Sequence[str] = ()
    ) -> list[str]:
        """The assertion for Lean, and that its text is this one."""
        return [
            "/-- One turn: a call beside its noise -/",
            "def turn : Straight := .of (unroll Noise.Checked.circuit) 1",
            "/-- The assertion -/",
            f"def assertion : RepeatCalls {self.qubits} where",
            "  call := {",
            f'    name := "{name}"',
            '    numbers := ["p"]',
            f"    range := {range_}",
            f"    ends := {ends}",
            f'    calls := "{rule.calls}"',
            "    program := .run .skip",
            f'    round := "{self.round.definition.name}"',
            "    body := Checked.program",
            "    spec := Checked.spec",
            "    tree := .done",
            "    noise := Noise.Checked.model",
            "    data := Noise.Checked.data",
            "    turns := [turn] }",
            f"  lets := {_lines(lets)}",
            f"  rule := {rule.lean}",
            f"  most := {rule.most}",
            "-- This text is the one that people read.",
            f"#guard assertion.text = {_strings(text.splitlines())}",
            "",
        ]

    def found(self) -> list[str]:
        """What the kernel finds once: the errors, the beginning, and that a turn is a call that does what it promises."""
        known = [f"({x}, ⟨0, false⟩)" for x in map(_product, self.checks)]
        kernel = "by decide +kernel"
        right, gives, large = kernel, kernel, []
        if self.long:
            right, gives = "AverageCalls.right_of in_line", "gives"
            large = [
                *self._part("Same"),
                f"theorem in_line : assertion.call.rightInLine = true := {kernel}",
                *self._part("Reads"),
                f"theorem gives : assertion.call.reads = some found.reads := AverageCalls.reads_of ({kernel})",
            ]
        return [
            "/-- The checks are 1 at the beginning. -/",
            f"def known : SignSums := {_lines(known)}",
            f"/-- For each place of an error in a round: what its errors flip, and their shares of p/{UNIT}. The first {len(self.reads)} bits compare this round with the one before, and the next ones the next round with this one. -/",
            *_rows(self.shares),
            "def found : RoundFound where",
            "  turn := turn",
            "  start := known",
            f"  reads := ({self.plain.num_measurements}, {self.reads})",
            "  shares := shares",
            '  x := "p"',
            f"  L := {UNIT}",
            f"  P := {self.p.denominator}",
            "",
            *large,
            f"theorem once : assertion.Once found := ⟨{right}, Checked.meets, rfl, {kernel}, {gives}⟩",
        ]

    def calls(self, runs: Sequence[Run]) -> list[str]:
        """What the errors of a few calls flip: of the first ones, or of some after any others."""
        q, s, one, kernel = self._block, self._results, self.round.definition, "by decide +kernel"
        keeps = kernel
        if self.long:
            n = len(self.checks)
            keeps = f"keeps_each ({f'List.forall_mem_cons.2 ⟨{kernel}, ' * n}List.forall_mem_nil _{'⟩' * n})"
        out = [
            f"theorem call : assertion.OneCall turn known found.reads := ⟨{kernel}, {kernel}, {kernel}, rfl, {kernel}, {keeps}⟩"
        ]
        if self.long:
            out += [
                *self._part("Fits"),
                f"theorem fits : assertion.call.noise.fits assertion.call.data (List.range {self.qubits}) turn.tick.circuit = true := Model.fits_of ({kernel})",
            ]
        for run in runs:
            first, k = run
            before = self._before if first else f"S[i]({q}) = ±1"
            some = ", ".join(map(str, range(k + (not first))))
            says = (
                f"{{ {before} }} {q}, {s}[r] ← {one.name}({q}) for r = {some} with errors T "
                f"{{ {s}[r] ⊕ {s}[r − 1] = ∂T[r]{' for r ≥ 1' * (not first)} }}"
            )
            name = f"calls{k}{'first' * first}"
            out += [
                f"def {name} : RepeatFact := .calls {_run(run)}",
                f"#guard assertion.line {name} = {_strings([says])[4:-1]}",
            ]
            if first:
                proof = "edges"
                asked = f"(Until.asked (known.at 0 []).length found.reads {k})"
                whole, by = f"(turn.times ({k} - 1)).tick", kernel
                if self.long:
                    by = "RepeatCalls.flows_of call fits quiet errors"
                    out += [
                        *self._part("First"),
                        f"theorem {name}.quiet : ({asked}.walk known {whole}.does [] || {asked}.settledAll known {whole}.does []) = true := {kernel}",
                        f"theorem {name}.errors : (({asked}.quick {self.qubits} (known.at 0 []) {whole}.given {whole}.circuit []).bind fun T =>",
                        f"    sharesOf T ({asked}.bits.length + {asked}.parts.length) [(found.x, 1, 1, 1)] found.L found.L 1 found.P).elim false (fun W => decide (W = RoundMeans.rounds found.reads.2.length shares {k})) = true := {kernel}",
                    ]
                out.append(
                    f"theorem {name}.edges : assertion.flows turn known found.reads shares found.x found.L found.L 1 found.P {k} = true := {by}"
                )
            else:
                proof = "⟨noise, still, errors⟩"
                by = f"fits_times fits {k}" if self.long else kernel
                out += [
                    f"theorem {name}.noise : assertion.call.noise.fits assertion.call.data (List.range {self.qubits}) (turn.times {k}).tick.circuit = true := {by}",
                    *self._part("Flips"),
                    f"theorem {name}.still : (Until.next {k} known.length found.reads).walk (signsOf (known.map (·.1))) (turn.times {k}).tick.does [] = true := {kernel}",
                    f"theorem {name}.errors : ((Until.next {k} known.length found.reads).quick {self.qubits} ((signsOf (known.map (·.1))).at known.length []) (turn.times {k}).tick.given (turn.times {k}).tick.circuit []).elim false (fun T =>",
                    f"    (sharesOf T (found.reads.2.length * {k}) [(found.x, 1, 1, 1)] found.L found.L 1 found.P).elim false fun W => decide (W = RoundMeans.runTable found.reads.2.length shares (false, {k}))) = true := {kernel}",
                ]
            out += [
                f"theorem {name}.right (V : Values) : assertion.fact found V {name} := ⟨call, {proof}⟩"
            ]
        return out


@dataclass(frozen=True)
class Repeated(EveryP):
    """The assertion about the mean number of rounds for every p, and the theorems for the published values of p.

    Attributes:
        name: The name of the theorem.
        of: The round that is repeated, with its noise.
        rule: When the calls end.
        published: The values of p for which there is a theorem with numbers, by their names.
        several: So many numbers Nₖ for each run.
        digits: The ends at one p have so many digits after the point.
    """

    name: str
    of: Calls
    rule: Rule
    published: Mapping[str, Fraction]
    several: Mapping[Run, int] = field(default_factory=dict)
    digits: int = 4

    large = True
    what = "𝔼[ rounds ]"

    @property
    def at_one(self) -> type[Point]:  # type: ignore[override]
        return Point

    @property
    def p(self) -> Fraction:  # type: ignore[override]
        """The largest p."""
        return self.of.p

    @cached_property
    def curves(self) -> dict[Run, _spectrum_curve.Curve]:
        """Both ends of each Eₖ for every p."""
        self.rule.check()
        numbers = _spectrum_curve.NUMBERS
        return {run: self.of.curve(run, self.several.get(run, numbers)) for run in self.rule.runs}

    # The ends

    def value(self, one: Mapping[str, int], p: Fraction, up: bool) -> Fraction:
        """An end of the mean at this p, with all digits."""
        out = Fraction(0)
        for k, runs in self.rule.sum(one):
            upper = (k > 0) == up
            of = [self.curves[x] for x in runs]
            out += k * prod(x.at(p, x.high if upper else x.low) for x in of)
        return out

    def ends(self, p: Fraction) -> tuple[Fraction, Fraction]:
        """Both ends at this p, rounded outward."""
        ten = 10**self.digits
        low = max(self.value(x, p, False) for x in self.rule.low)
        high = min(self.value(x, p, True) for x in self.rule.high)
        return Fraction(floor(low * ten), ten), Fraction(ceil(high * ten), ten)

    @property
    def _names(self) -> list[tuple[str, Run, bool]]:
        """``a₁`` for the lower end of E₁, ``b₁`` for the upper one, and ``a′₁`` for that of E′₁."""
        return [
            (("b" if up else "a") + _number(run), run, up)
            for run in self.rule.runs
            for up in (False, True)
        ]

    def _written(self, some: Sequence[Mapping[str, int]], up: bool) -> str:
        """``5 − 2·b₁ + a₁² − b₂``: a positive multiple has the end on this side, and a negative one the other end."""
        out = [
            _said(self.rule.sum(one), lambda x, k: "ab"[(k > 0) == up] + _number(x)) for one in some
        ]
        return out[0] if len(out) == 1 else f"{'min' if up else 'max'}({', '.join(out)})"

    def _end(self, up: bool, low: str, high: str) -> str:
        """The same for Lean. `low` and `high` write the ends of each Eₖ."""
        some, before = (self.rule.high, len(self.rule.low)) if up else (self.rule.low, 0)
        names = f"({high}) ({low})" if up else f"({low}) ({high})"
        out = [f"(sum{i}.rate {names})" for i in range(before + 1, before + len(some) + 1)]
        return reduce(lambda a, b: f"(.{'min' if up else 'max'} {a} {b})", out)

    @property
    def often(self) -> tuple[tuple[str, str], ...]:
        """Both ends for every p, with the names of the ends of the Eₖ."""
        return (
            ("≥", self._written(self.rule.low, False)),
            ("≤", self._written(self.rule.high, True)),
        )

    @property
    def formula(self) -> str:
        """Both ends at the largest published p. The formulas need the names of the ends of each Eₖ."""
        p = max(self.published.values())
        low, high = map(float, self.ends(p))
        return f"{low} ≤ {self.what} ≤ {high} at p = {p}, and for every p ≤ {self.p} by a formula"

    # The text

    def _between(self, low: str, high: str) -> str:
        return f"{low} ≤ {self.what} ≤ {high}"

    @property
    def spec(self) -> str:
        """The assertion as people read it. Lean compares this text with the one that it writes itself."""
        lets = [
            f"{name} ≔ {_end(self.curves[run], self.curves[run].high if up else self.curves[run].low)}"
            for name, run, up in self._names
        ]
        ends = self._between(*(x for _, x in self.often))
        return self.of.text(self.name, f"0 ≤ p ≤ {self.p}", ends, self.rule, lets)

    # For Lean

    @cached_property
    def lean(self) -> str:
        """The file: the round, its noise, and the theorems."""
        return self.of.file(
            *self._assertion(),
            *self._found(),
            *(line for run in self.rule.runs for line in self._run(run)),
            *self._last(),
            *self.singles,
            "",
            f"#print axioms {self.name}",
        )

    @cached_property
    def read(self) -> Read:
        """What the errors flip, on which side of the counter each sum is, both ends of each Eₖ, and the mean."""
        said = _said_by_lean(self.lean)
        runs, sums = len(self.rule.runs), len(self.rule.low) + len(self.rule.high)
        noise, words = range(1, runs + 1), range(runs + 1, runs + sums + 1)
        steps = [("flow", ())] * runs + [("words", (*noise,))] * sums
        for i in range(runs):
            digits = runs + sums + 4 * i + 1
            steps += [("digits", (i + 1,)), ("top", (i + 1,))]
            steps += [("curve", (digits, digits + 1))] * 2
        ends = [x for x in range(words.stop, len(said)) if (x - words.stop) % 4 > 1]
        steps.append(("mean", (*words, *ends)))
        return _read(self.spec, self.rule.runs, said, steps, (len(said),))

    def _assertion(self) -> list[str]:
        of = self.curves
        table = [
            f"  | ({_bool(run[0])}, {run[1]}) => ⟨{[*c.kinds]}, {[*c.units]},\n    {[*c.low]},\n    {[*c.high]}⟩"
            for run, c in of.items()
        ]
        lets = [
            f'("{name}", .curve "p" (table {_run(run)}).kinds (table {_run(run)}).{"high" if up else "low"})'
            for name, run, up in self._names
        ]
        names = 'endName "a"', 'endName "b"'
        ends = [f"(.{sign}, {self._end(up, *names)})" for sign, up in (("ge", False), ("le", True))]
        sums = [self.rule.sum(x) for x in (*self.rule.low, *self.rule.high)]
        return [
            "/-- Both ends of each `Eₖ`: how many places have an error with the probability a·p/b, as `(a, b, how many)`, the same in units of "
            f"p/{UNIT}, and the numbers of the ends. `(n, d)` is the number n/10ᵈ. -/",
            "def table : Bool × ℕ → RunEnds",
            *table,
            "  | _ => ⟨[], [], [], []⟩",
            "/-- The sums of products that are at most the counter, and those that are at least the counter -/",
            *(f"def sum{i} : Runs := {_sum(x)}" for i, x in enumerate(sums, 1)),
            *self.of.assertion(
                self.name,
                f'[[.num 0 0, .name "p", .div (.num 1 0) (.num {self.p.denominator} 0)]]',
                f"[{', '.join(ends)}]",
                self.rule,
                self.spec,
                lets,
            ),
        ]

    @property
    def _pairs(self) -> list[tuple[int, int]]:
        """The numbers of the sums. Each theorem is about one from below and one from above."""
        low, high = len(self.rule.low), len(self.rule.high)
        return [(min(i, low), low + min(i, high)) for i in range(1, max(low, high) + 1)]

    def words(self, i: int, allowed: str) -> str:
        """The theorem that says on which side of the counter the sum number i is."""
        side = int(i > len(self.rule.low))
        a, b = next(x for x in self._pairs if x[side] == i)
        return f"(words{a}_{b} V {allowed}).{side + 1}"

    def _found(self) -> list[str]:
        """The first lines: what the errors flip, and the sums for the counter."""
        out = [
            *self.of.found(),
            *self.of.calls(self.rule.runs),
            "/-- These values are allowed. -/",
            f'def Small (V : Values) : Prop := 0 ≤ V.number "p" ∧ V.number "p" ≤ 1 / ({self.p.denominator} : ℕ)',
            "def Allowed (V : Values) : Prop := Noise.Checked.data.Fits V ∧ Small V",
            "",
        ]
        both = [("ge", "≥", x) for x in self.rule.low] + [("le", "≤", x) for x in self.rule.high]
        for i, (sign, says, x) in enumerate(both, 1):
            parts = [f"({k}, [{', '.join(_bool(b == '1') for b in p)}])" for p, k in x.items()]
            out += [
                f"def parts{i} : Parts := [{', '.join(parts)}]",
                f"def words{i} : RepeatFact := .words .{sign} sum{i}",
                f'#guard assertion.line words{i} = "{self.what} {says} {_said(self.rule.sum(x))}"',
            ]
        kernel = "(by decide +kernel)"
        for a, b in self._pairs:
            parts = f"(few := parts{a}) (many := parts{b})"
            proof = f"H_words (M := {self.rule.comparisons}) {parts} ({_each(f'{_calls(k)}.right V' for k in self.rule.runs)}) rfl (by decide) (.of {kernel}) {kernel} {kernel} {kernel} h.1 rfl h.2"
            out += [
                f"theorem words{a}_{b} (V : Values) (h : Allowed V) : assertion.fact found V words{a} ∧ assertion.fact found V words{b} :=",
                f"  {proof}",
            ]
        return out

    def _run(self, run: Run) -> list[str]:
        """The lines about one of the `Eₖ`."""
        of, bits, kernel = self.curves[run], _spectrum.BITS, "(by decide +kernel)"
        name, x, none = _name(run), f"(p/{of.unit})", _none(of)
        numbers = f"{name} = {none}·(N₀ + N₁·{x} + N₂·{x}² + …),  all Nₖ ≥ 0,  N₀, …, N{str(len(of.numbers) - 1).translate(LOWERED)} = {', '.join(map(str, of.numbers))}"
        k, top = _run(run), Fraction(of.top[0], 10 ** of.top[1])
        lines = [
            (f".run {k} curve (.numbers {[*of.numbers]})", numbers),
            (
                f".run {k} curve (.top (.num {of.top[0]} {of.top[1]}))",
                f"{name} ≤ {_tenths(top)}  for p = 1/{of.largest}",
            ),
            *(
                (
                    f'.run {k} curve (.often .{sign} (.curve "p" (table {k}).kinds (table {k}).{side}))',
                    f"{name} {says} {_end(of, end)}",
                )
                for sign, says, side, end in (
                    ("ge", "≥", "low", of.low),
                    ("le", "≤", "high", of.high),
                )
            ),
        ]
        return [
            "",
            f"/-! ### {name} -/",
            f"namespace {_space(run)}",
            *_steps(of),
            f'def curve : Curved := ⟨"p", {of.unit}, {of.largest}, (table {k}).kinds, (table {k}).units, RoundMeans.runTable {len(self.of.reads)} shares {k}⟩',
            _places(of, "curve.shares"),
            *(f"def fact{i} : RepeatFact := {fact}" for i, (fact, _) in enumerate(lines, 1)),
            f"#guard [{', '.join(f'fact{i}' for i in range(1, 5))}].map assertion.line = {_strings([x for _, x in lines])}",
            "theorem line1 (V : Values) : assertion.fact found V fact1 :=",
            f"  H_digits_run (t := {bits}) (b := {of.digit}) ⟨rfl, rfl, rfl⟩ rfl places {kernel} {kernel} rfl {kernel} {kernel} {kernel} digits {kernel}",
            "theorem line2 (V : Values) : assertion.fact found V fact2 :=",
            f"  H_top_run (q := ({of.top[0]}, {of.top[1]})) ⟨rfl, rfl, rfl⟩ places rfl {kernel} most {kernel}",
            "theorem line34 (V : Values) (h : Small V) : assertion.fact found V fact3 ∧ assertion.fact found V fact4 :=",
            f"  H_curve_run (K := {of.last}) (top := ({of.top[0]}, {of.top[1]})) (line1 V) (line2 V) {kernel} h",
            f"end {_space(run)}",
        ]

    def _last(self) -> list[str]:
        """The last line, and the assertion."""
        runs = ", ".join(map(_run, self.rule.runs))
        ends = _each(
            f"between_run (c := {x}.curve) (by decide +kernel) small ({x}.line34 V small)"
            for x in map(_space, self.rule.runs)
        )
        some, many = len(self.rule.low), len(self.rule.low) + len(self.rule.high)
        lows, highs = (
            ", ".join(f"sum{i}" for i in x) for x in (range(1, some + 1), range(some + 1, many + 1))
        )

        def each(which: str, some: Sequence[int]) -> str:
            return _each(
                f"{which} {self.words(i, 'h')} (known_right V h.2) (by decide +kernel) hψ"
                for i in some
            )

        curves = [f'fun k => .curve "p" (table k).kinds (table k).{x}' for x in ("low", "high")]
        names = 'endName "a"', 'endName "b"'
        concrete = [
            f"theorem end{i} : assertion.whole {self._end(up, *names)} = {self._end(up, *curves)} := by decide +kernel"
            for i, up in enumerate((False, True), 1)
        ]
        one = "exact both.{} _ (by simp [{}])"
        lower = (
            [one.format(1, "lows")]
            if some == 1
            else ["exact max_le (both.1 _ (by simp [lows])) (both.1 _ (by simp [lows]))"]
        )
        upper = (
            [one.format(2, "highs")]
            if many - some == 1
            else ["exact le_min (both.2 _ (by simp [highs])) (both.2 _ (by simp [highs]))"]
        )
        return [
            "",
            "/-! ### The mean -/",
            f"def runs : List (Bool × ℕ) := [{runs}]",
            'noncomputable abbrev lo (V : Values) (k : Bool × ℕ) : ℝ := (Rate.curve "p" (table k).kinds (table k).low).at V',
            'noncomputable abbrev hi (V : Values) (k : Bool × ℕ) : ℝ := (Rate.curve "p" (table k).kinds (table k).high).at V',
            "theorem known_right (V : Values) (small : Small V) : ∀ k ∈ runs, 0 ≤ lo V k ∧ lo V k ≤ RoundMeans.P found.D found.shares (V.number found.x / found.L) k ∧ RoundMeans.P found.D found.shares (V.number found.x / found.L) k ≤ hi V k :=",
            f"  {ends}",
            f"def lows : List Runs := [{lows}]",
            f"def highs : List Runs := [{highs}]",
            "/-- The mean is at least each of the first ones, and at most each of the others. -/",
            f"theorem ends (V : Values) (h : Allowed V) {{ψ : ScalerCore.Clifford.State}} (hψ : (found.start.at 0 []).Of {self.of.qubits} ψ) :",
            "    (∀ q ∈ lows, q.least (lo V) (hi V) ≤ assertion.mean found V ψ) ∧ ∀ q ∈ highs, assertion.mean found V ψ ≤ q.least (hi V) (lo V) :=",
            f"  ⟨{each('H_least', range(1, some + 1))},",
            f"    {each('H_most', range(some + 1, many + 1))}⟩",
            *concrete,
            "def last : RepeatFact := .mean assertion.call.ends",
            f'#guard assertion.line last = "{self._between(*(x for _, x in self.often))}"',
            "theorem last_right (V : Values) (h : Allowed V) : assertion.fact found V last := fun ψ hψ => by",
            "  have both := ends V h hψ",
            "  refine List.forall_mem_cons.2 ⟨?_, List.forall_mem_cons.2 ⟨?_, List.forall_mem_nil _⟩⟩",
            "  · show (assertion.whole _).at V ≤ _",
            f"    rw [end1]; simp only [{'Rate.at, ' * (some > 1)}Runs.rate_at]",
            *(f"    {x}" for x in lower),
            "  · show _ ≤ (assertion.whole _).at V",
            f"    rw [end2]; simp only [{'Rate.at, ' * (many - some > 1)}Runs.rate_at]",
            *(f"    {x}" for x in upper),
            "",
            "theorem noise_allowed {V : Values} (h : Allowed V) : Noise.Checked.model.InRange V := by",
            '  have : V.number "p" ≤ 3 / 4 := h.2.2.trans (by norm_num)',
            "  simp [Model.InRange, Model.numbers, Model.tables, Noise.Checked.model, Rate.at, h.2.1, this]",
            f"/-- **{self.name}**, for every p -/",
            f"theorem {self.name} : assertion.Holds :=",
            "  have allowed (V : Values) (h : assertion.call.InRange V) : Allowed V := ⟨h.1, (Experiment.inside rfl V).1 h.2⟩",
            "  once.holds (fun V h => noise_allowed (allowed V h)) (List.cons_ne_nil _ _) fun V h => last_right V (allowed V h)",
        ]


@dataclass(frozen=True)
class Point(AtP):
    """The same assertion at one p, with numbers as its ends."""

    of: Repeated

    @cached_property
    def ends(self) -> tuple[Fraction, Fraction]:
        """Both ends, rounded outward."""
        return self.of.ends(self.p)

    @property
    def spec(self) -> str:
        """The assertion as people read it."""
        low, high = (f"{float(x):.{self.of.digits}f}" for x in self.ends)
        between = self.of._between(low, high)
        return self.of.of.text(self.name, f"p = {self.p}", between, self.of.rule)

    @property
    def rows(self) -> list[str]:
        """The theorem, and what Lean prints for it."""
        a, b, digits = self.p.numerator, self.p.denominator, self.of.digits
        few, many = (f"{int(x * 10**digits)} {digits}" for x in self.ends)
        p, at, largest = f".div (.num {a} 0) (.num {b} 0)", "at_" + self.name, self.of.p.denominator
        pair = " ".join(f"({x.replace(' ', ', ')})" for x in (few, many))
        return [
            "",
            f'def {at} : RepeatCalls {self.of.of.qubits} := assertion.saying "{self.name}" [[{p}, .name "p", {p}]] [(.ge, .num {few}), (.le, .num {many})]',
            f"#guard {at}.text = {_strings(self.spec.splitlines())}",
            f"/-- **{self.name}**, from the ends for every p -/",
            f"theorem {self.name} : {at}.Holds :=",
            f"  have here (V : Values) (h : {at}.call.InRange V) := RepeatCalls.point_right (table := table) (L := {UNIT}) (P := {largest}) (a := {a}) (b := {b}) (lows := lows) (highs := highs) (by decide +kernel : point table {UNIT} {largest} {a} {b} lows highs {pair} = true) (Experiment.value_is rfl h.2)",
            f"  have allowed (V : Values) (h : {at}.call.InRange V) : Allowed V := ⟨h.1, (here V h).1⟩",
            "  once.says (fun V h => noise_allowed (allowed V h)) (List.cons_ne_nil _ _) fun V h ψ hψ =>",
            "    (here V h).2 (ends V (allowed V h) hψ).1 (ends V (allowed V h) hψ).2",
        ]


@dataclass(frozen=True)
class Limit(EveryP):
    """The mean number of rounds for every p from `least` to 1, for several rules.

    There E₁ is so small that almost every experiment goes on up to the limit of its rule. One sum of the kernel gives an end of E₁ for all these p, and each rule adds one line.

    Attributes:
        rules: The rules by the names of their theorems.
        of: The round that is repeated, with its noise at p = 1.
        least: The smallest p.
        digits: The lower ends have so many digits after the point.
    """

    rules: Mapping[str, Rule]
    of: Calls
    least: Fraction
    digits: int = 4

    large = True
    what = "𝔼[ rounds ]"
    p = Fraction(1)
    published: ClassVar[Mapping[str, Fraction]] = {}

    @property
    def name(self) -> str:  # type: ignore[override]
        return next(iter(self.rules))

    @property
    def low(self) -> Fraction:
        """The lower end for the first rule."""
        return self.lower(self.name)

    @property
    def high(self) -> Fraction:
        """The upper end for the first rule."""
        return Fraction(self.rules[self.name].most)

    @property
    def formula(self) -> str:
        """The statement for the first rule in one line."""
        return f"{float(self.low)} ≤ {self.what} ≤ {self.high} for {self.least} ≤ p ≤ 1"

    @cached_property
    def runs(self) -> list[Run]:
        """E₁, and E′₁ if a rule asks for it."""
        return [(False, 1), (True, 1)][: 1 + any(x.first for x in self.rules.values())]

    @property
    def ranges(self) -> list[tuple[Fraction, Fraction]]:
        """For p up to 1 − `least` the noise at `least` is the one with less noise. From 1/2 to 1 it is that of p = 1/2 without the results that are flipped."""
        return [(self.least, 1 - self.least), (Fraction(1, 2), Fraction(1))]

    @cached_property
    def quieter(self) -> dict[Run, list[_spectrum_curve.Top]]:
        """An upper end for each of them and each range."""
        out = {}
        for run in self.runs:
            table = self.of.table(run)
            some = [table, [row for row in table if len(row) > 1]]
            out[run] = [
                _spectrum_curve.kept_top(
                    _kept.Table(UNIT * p.denominator, len(self.of.reads), tuple(map(tuple, places)))
                )
                for (p, _), places in zip(self.ranges, some, strict=True)
            ]
        return out

    def top_of(self, run: Run) -> tuple[int, int]:
        """The larger one of the two ends, as (n, d) for n/10ᵈ."""
        return max((x.top for x in self.quieter[run]), key=lambda x: Fraction(x[0], 10 ** x[1]))

    def upper(self, run: Run) -> Fraction:
        """The same as a fraction."""
        n, d = self.top_of(run)
        return Fraction(n, 10**d)

    def lower(self, name: str) -> Fraction:
        """The lower end for this rule, rounded outward."""
        low, ten = Fraction(0), 10**self.digits
        for k, runs in self.rules[name].singles:
            low += k * prod(map(self.upper, runs))
        return Fraction(floor(low * ten), ten)

    def says(self, name: str, p: Fraction) -> AtLimit:
        """What the theorem for this rule says for one p."""
        if not self.least <= p <= 1:
            raise ValueError(f"the theorem is about {self.least} ≤ p ≤ 1, and not about {p}")
        return AtLimit(name, self, p)

    def text(self, name: str) -> str:
        """The assertion for this rule, as people read it."""
        ends = f"{float(self.lower(name)):.{self.digits}f} ≤ {self.what} ≤ {self.rules[name].most}"
        return self.of.text(name, f"{self.least} ≤ p ≤ 1", ends, self.rules[name])

    @property
    def spec(self) -> str:
        """The assertions for all rules as people read them. Lean compares each text with the one that it writes itself."""
        return "\n\n".join(map(self.text, self.rules))

    @property
    def claims(self) -> list[str]:
        """One statement for each rule."""
        return [HOLDS, *(f"Stated.at_{name}.Holds" for name in list(self.rules)[1:])]

    @property
    def proofs(self) -> list[str]:
        """Their names."""
        return [f"Stated.{name}" for name in self.rules]

    @cached_property
    def lean(self) -> str:
        """The file: the round, its noise, and the theorems."""
        return self.of.file(
            *self.of.assertion(
                self.name,
                self._range,
                self._ends(self.name),
                self.rules[self.name],
                self.text(self.name),
            ),
            *self.of.found(),
            *self.of.calls(self.runs),
            *(line for run in self.runs for line in self._sum(run)),
            *self._tops(),
            "",
            'theorem noise_allowed (V : Values) (_ : Noise.Checked.data.Fits V) (h : 0 ≤ V.number "p") (h\' : V.number "p" ≤ 1) : Noise.Checked.model.InRange V := by',
            "  simp [Model.InRange, Model.numbers, Model.tables, Noise.Checked.model, Rate.at, h, h']",
            *(line for name in self.rules for line in self._rule(name)),
            "",
            f"#print axioms {self.name}",
        )

    @cached_property
    def read(self) -> Read:
        """What the errors flip, an upper end of E₁ for all these p, and one line for each rule."""
        runs, ranges = len(self.runs), len(self.ranges)
        steps: list[tuple[str, tuple[int, ...]]] = [("flow", ())] * runs
        steps += [("large", (i,)) for i in range(1, runs + 1) for _ in range(ranges)]
        steps += [("words", (*range(1, runs + 1),))] * len(self.rules)
        ends = (*range(runs + 1, len(steps) + 1),)
        return _read(self.spec, self.runs, _said_by_lean(self.lean), steps, ends)

    @property
    def _range(self) -> str:
        a, b = self.least.numerator, self.least.denominator
        return f'[[.div (.num {a} 0) (.num {b} 0), .name "p", .num 1 0]]'

    def _ends(self, name: str) -> str:
        few = int(self.lower(name) * 10**self.digits)
        return f"[(.ge, .num {few} {self.digits}), (.le, .num {self.rules[name].most} 0)]"

    def _sum(self, run: Run) -> list[str]:
        """The lines about one of them."""
        k, (n, d), (a, b) = _run(run), self.top_of(run), self.least.as_integer_ratio()
        out = ["", f"/-! ### {_name(run)} -/"]
        for i, (of, (p, u)) in enumerate(zip(self.quieter[run], self.ranges, strict=True), 1):
            table = f"RoundMeans.runTable {len(self.of.reads)} shares {k}"
            places, kernel = f"(placesOf {UNIT * (i == 1)})", "(by decide +kernel)"
            out += [
                f"namespace {_space(run)}.part{i}",
                *_steps(of),
                f"/-- The places with less noise: for every p from {p} to {u} each factor is at least as large, without its sign. -/",
                f"def less : Shares := (lessNoise {places} ({table})).getD []",
                f"theorem is_less : lessNoise {places} ({table}) = some less := by decide +kernel",
                _places(of, "less"),
                f'def fact : RepeatFact := .large {k} "p" {p.as_integer_ratio()} {u.as_integer_ratio()} ({n}, {d})',
                f'#guard assertion.line fact = "{_name(run)} ≤ {_tenths(self.upper(run))}  for {p} ≤ p ≤ {u}"',
                "theorem line (V : Values) : assertion.fact found V fact :=",
                f"  H_large_run (o := found) (L' := {UNIT * p.denominator}) (kinds := {places}) {kernel} is_less places (q := ({n}, {d})) {kernel} most {kernel}",
                f"end {_space(run)}.part{i}",
            ]
        return [
            *out,
            f'theorem {_space(run)}.line (V : Values) : assertion.fact found V (.large {k} "p" ({a}, {b}) (1, 1) ({n}, {d})) :=',
            f"  large_both ({_space(run)}.part1.line V) ({_space(run)}.part2.line V) (by decide +kernel)",
        ]

    def _tops(self) -> list[str]:
        """These ends together."""
        runs = ", ".join(map(_run, self.runs))
        a, b = self.least.as_integer_ratio()
        return [
            "",
            "def tops : Bool × ℕ → ℕ × ℕ",
            *(f"  | {_run(run)} => {self.top_of(run)}" for run in self.runs),
            "  | _ => (0, 0)",
            f'theorem large (V : Values) : ∀ k ∈ [{runs}], assertion.fact found V (.large k "p" ({a}, {b}) (1, 1) (tops k)) :=',
            f"  {_each(f'{_space(run)}.line V' for run in self.runs)}",
        ]

    def _rule(self, name: str) -> list[str]:
        """The lines for a rule, and its theorem."""
        rule, first, kernel = self.rules[name], name == self.name, "(by decide +kernel)"
        at, most, low = "assertion" if first else f"at_{name}", rule.most, f"{name}.sum"
        again = f'"{name}" "{rule.calls}" {self._range} {self._ends(name)} ({rule.lean}) {most}'
        calls, once = [f"{_calls(run)}.right V" for run in self.runs], "once"
        if not first:
            calls = [f"calls_ruled ({x}) _ _ _ _ _ _" for x in calls]
            once = "(once.ruled _ _ _ _ _ _)"
        here, out = f"{at}.fact found V (.words", ["", f"/-! ### {rule.calls} -/"]
        if not first:
            out += [
                f"def {at} : RepeatCalls {self.of.qubits} := assertion.ruled {again}",
                f"#guard {at}.text = {_strings(self.text(name).splitlines())}",
            ]
        return [
            *out,
            f"def {low} : Runs := {_sum(rule.singles)}",
            f'#guard {at}.line (.words .ge {low}) = "{self.what} ≥ {_said(rule.singles)}"',
            f'theorem {name}.words (V : Values) (fits : Noise.Checked.data.Fits V) (h : 0 ≤ V.number "p" ∧ V.number "p" ≤ 1 / (1 : ℕ)) : {here} .ge {low}) ∧ {here} .le [({most}, [])]) :=',
            f"  H_words (M := {most - 1}) ({_each(calls)}) rfl (by decide) (Until.singles_right (first := {_bool(rule.first)}) (t := {rule.period}) {kernel} _) {kernel} {kernel} {kernel} fits rfl h",
            f"/-- **{name}**, for every p from {self.least} to 1 -/",
            f"theorem {name} : {at}.Holds :=",
            f"  Once.limit (e := {at}) {once} (r := {self.least.as_integer_ratio()}) (tops := tops) rfl rfl rfl rfl {kernel} noise_allowed {name}.words large {kernel} {kernel}",
        ]


@dataclass(frozen=True)
class AtLimit(AtP):
    """What `Limit` says about one rule and one p."""

    of: Limit

    @property
    def ends(self) -> tuple[Fraction, Fraction]:  # type: ignore[override]
        return self.of.lower(self.name), Fraction(self.of.rules[self.name].most)

    @property
    def how(self) -> str:
        """How the two numbers follow, in words."""
        return f"at p = {self.p}, from the theorem for all {self.of.least} ≤ p ≤ 1"

    @property
    def spec(self) -> str:
        """The assertion for all these p."""
        return self.of.text(self.name)

    @property
    def claims(self) -> list[str]:
        """The statement for this rule."""
        return [HOLDS if self.name == self.of.name else f"Stated.at_{self.name}.Holds"]


def _said_by_lean(text: str) -> list[str]:
    """The lines of the derivation, in their order: those that Lean compares with what it prints."""
    guard = r'^#guard [^\n]*?\bline\b[^\n]*? = (?:"([^\n]*)"|\[\n(.*?)\])$'
    found = re.findall(guard, text, re.MULTILINE | re.DOTALL)
    return [x for one, some in found for x in ([one] if one else re.findall(r'"(.*)"', some))]


def _read(
    spec: str,
    runs: Sequence[Run],
    said: Sequence[str],
    steps: Sequence[tuple[str, tuple[int, ...]]],
    ends: tuple[int, ...],
) -> Read:
    """The derivation with these lines. For each of them there is the rule and which lines it uses."""
    lines = [
        Step(x, RULE.get(rule, f"H-{rule}"), uses, not uses, WHY[rule])
        for x, (rule, uses) in zip(said, steps, strict=True)
    ]
    return Read(tuple(spec.splitlines()), tuple(map(_meant, runs)), tuple(lines), ends)


def _meant(run: Run) -> str:
    """``E₂ ≔ ℙ[ s[r] = s[r + 1] = s[r + 2] ]``: so many comparisons in a row see no change."""
    first, k = run
    some = [f"s[{i}]" if first else f"s[r{f' + {i}' * (i > 0)}]" for i in range(k + (not first))]
    return f"{_name(run)} ≔ ℙ[ {' = '.join([*some, *['0'] * first])} ]"


WHY = {
    "flow": "the kernel carries each error through the calls",
    "words": "for each word δ, and comparisons that are not neighbours are independent",
    "digits": "the kernel counts the errors, once for all p",
    "top": "the same sum at the largest p",
    "curve": "the first numbers, and the largest p for all the others",
    "large": "more noise makes it smaller, and the kernel has the sum for the least one",
    "mean": "each Eₖ with a plus takes the end on its side, and with a minus the other end",
}
"""What each rule does, in a few words."""
RULE = {"digits": "H-sum", "top": "H-sum", "curve": "H-weaken"}
"""The names for people of those that are special cases"""

UNIT = 15
"""The shares are parts of p/15."""


def _steps(of: _spectrum_curve.Curve | _spectrum_curve.Top) -> list[str]:
    """The sum over all sets of comparisons: the value at the largest p, and for a curve the digits."""
    parts, bits = [f"steps{k}" for k in range(1, len(of.parts) + 1)], _spectrum.BITS
    names = " ".join(parts)
    curve = isinstance(of, _spectrum_curve.Curve)
    return [
        *(
            f"def {part} : List Noise.Spectrum.Step := {_lines([_spectrum.step_text(x) for x in some])}"
            for part, some in zip(parts, of.parts, strict=True)
        ),
        f"sum_tables most {_spectrum.WIDTH} {bits} {bits} {names}",
        *([f"digit_tables digits {of.width} {of.modulus} {of.digit} {names}"] if curve else []),
        "/-- The places are sorted for this sum: they are dealt to two lists, once for each number. -/",
        f"def deals : List ℕ := {_lines([str(x) for x in of.deals])}",
    ]


def _places(of: _spectrum_curve.Curve | _spectrum_curve.Top, shares: str) -> str:
    """That these steps take each place once."""
    parts = [f"steps{k}" for k in range(1, len(of.parts) + 1)]
    steps = " ++ (".join(parts) + ")" * (len(parts) - 1)
    return f"theorem places : Noise.Spectrum.matched ({shares}) ({steps}) deals = true := by decide +kernel"


NOTES = ("DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS", "TICK")


def _bool(x: bool) -> str:
    return "true" if x else "false"


def _run(run: Run) -> str:
    return f"({_bool(run[0])}, {run[1]})"


def _space(run: Run) -> str:
    """The namespace of the lines about this Eₖ"""
    return f"E{run[1]}{'first' * run[0]}"


def _calls(run: Run) -> str:
    """The name of the line about these calls"""
    return f"calls{run[1]}{'first' * run[0]}"


def _each(proofs: Iterable[str]) -> str:
    """The proof for a list, from those for its elements"""
    out = "List.forall_mem_nil _"
    for one in reversed([*proofs]):
        out = f"List.forall_mem_cons.2 ⟨{one}, {out}⟩"
    return out


def _number(run: Run) -> str:
    return "′" * run[0] + str(run[1]).translate(LOWERED)


def _name(run: Run) -> str:
    return "E" + _number(run)


def _bits(bits: int) -> list[int]:
    """The numbers of the bits that are 1."""
    return [k for k in range(bits.bit_length()) if bits >> k & 1]


def _sum(of: Sum) -> str:
    return "[" + ", ".join(f"({k}, [{', '.join(map(_run, runs))}])" for k, runs in of) + "]"


def _said(of: Sum, name: Callable[[Run, int], str] | None = None) -> str:
    """``5 − E₁ + 2·E₁² − 3·E₂``, or with other names for the Eₖ."""
    out = ""
    for k, runs in of:
        parts = [
            (name(x, k) if name else _name(x)) + (str(n).translate(RAISED) if n > 1 else "")
            for x, n in Counter(runs).items()
        ]
        term = "·".join([str(abs(k))] * (abs(k) != 1 or not parts) + parts)
        out += f" {'+' if k > 0 else '−'} {term}" if out else "−" * (k < 0) + term
    return out


def _product(word: Word) -> str:
    """``X[1]·X[2]`` for Lean: each qubit with its X and its Z part."""
    parts = [
        f"⟨{q}, {_bool(word.x >> q & 1 == 1)}, {_bool(word.z >> q & 1 == 1)}⟩"
        for q in _bits(word.x | word.z)
    ]
    return f"[{', '.join(parts)}]"
