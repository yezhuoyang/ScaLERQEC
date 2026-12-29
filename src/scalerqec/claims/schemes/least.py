"""A lower end of the error rate of a memory, for every decoder that reads d: also for BP+OSD, and for any other one of which nothing is proved.

If two sets of three errors flip the same bits of d and other logical qubits, then E happens for one of them, whatever the decoder answers. `ways.py` finds all families of
such sets in the noise of the whole circuit, and the kernel of Lean checks them. That these are the errors of the program with its noise is checked one round after the
other. The end is a polynomial, for every p up to a limit. There is no upper end: a decoder can be as bad as it likes.

The program is one of two:

* one round, as in ``Cycle(code).memory(6, "X", detectors="X")``: it runs six times, and before and after it nothing has noise (`Between`),
* a whole memory of `memory_program`, with its preparation and its last measurements (`Whole`).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from itertools import groupby, islice

import stim

from ...logicalq import Code, Noise, Program, Trial
from ...logicalq._noise_on import Line, NoisyCircuit
from ...logicalq._noise_outcomes import Fault
from ..ends import Places, merged
from ..rates import _Flips
from . import ways
from .form import AtP, EveryP
from .found import FoundRate, Way, exact
from .near import (
    _lines,
    _number,
    _rate,
    _strings,
    _tenths,
    noise_text,
)
from .runs import Between, Runs, Whole, factors, over, row

MOST = Fraction(1, 100)
"""The largest p, if nobody says another one."""
DIGITS = 4
"""So many digits has the end at one p."""


def _bare(text: str) -> str:
    """The text without the lines at the head of a file."""
    return re.sub(r"^(import .*|set_option .*)\n", "", text, flags=re.MULTILINE).strip()


@dataclass(frozen=True)
class LeastAt(AtP):
    """The end at one p, as a number. If the paper prints the rate of one round, there is a second statement in this unit."""

    of: Least

    upper = False

    @cached_property
    def ends(self) -> tuple[Fraction, Fraction]:
        """The lower end, rounded down, and 1: nothing is said about an upper one."""
        return _down(self.of.end.at(self.p)), Fraction(1)

    @cached_property
    def printed(self) -> tuple[Fraction, Fraction]:
        """The same in the unit of the paper."""
        n = self.of.per
        return (self.low, Fraction(1)) if n == 1 else (_root(self.low, n), Fraction(1))

    @property
    def what(self) -> str:
        """What the end is about, in the unit of the paper."""
        n = self.of.per
        return self.of.what if n == 1 else f"1 − (1 − {self.of.what})^(1/{n})"

    @property
    def formula(self) -> str:
        """The statement in one line, without its parts."""
        return f"{self.what} ≥ {_tenths(self.printed[0])} at p = {self.p}"

    @property
    def spec(self) -> str:
        """The assertion as people read it."""
        return self.of.said(self.name, f"p = {self.p}", _tenths(self.low))

    @property
    def claims(self) -> list[str]:
        """The statements for Lean."""
        unit = [f"OneRound {self.of.per} {_fraction(self.low)} {_fraction(self.printed[0])}"]
        return [*super().claims, *unit * (self.of.per > 1)]

    @property
    def proofs(self) -> list[str]:
        """The names of their proofs."""
        return [*super().proofs, f"Stated.unit_{self.name}"][: len(self.claims)]

    @property
    def rows(self) -> list[str]:
        """The theorem, and what Lean prints for it."""
        name, p = f"at_{self.name}", _rate(self.p)
        head = self.spec.split("\n")[:4]
        number = _number(self.low)
        n, digits = number.strip("()").split()[1:]
        out = [
            f"/-- **p = {self.p}**, from the theorem for every p -/",
            f'def {name} : Experiment {self.of.qubits} := {{ assertion with range := [[{p}, .name "p", {p}]], ends := [(.ge, {number})], name := "{self.name}" }}',
            f"#guard {name}.text.take 4 = {_strings(head)}",
            f"theorem {self.name} : {name}.Holds := by",
            f"  refine {self.of.name}.at rfl (by decide +kernel) (fun V h => ?_) fun V h b hb => ⟨_, List.mem_singleton.2 rfl, ?_⟩",
            "  · have is := h.point rfl",
            "    refine Experiment.inRange_of rfl ?_ ?_ <;> rw [is] <;> values <;> norm_num",
            "  · have is := h.point rfl",
            "    obtain rfl := List.mem_singleton.1 hb",
            "    refine ⟨rfl, ?_⟩",
            f"    show (({n} : ℕ) : ℝ) / 10 ^ {digits} ≤ low.at V",
            "    revert is; rw [low]; values; intro is; rw [is]; norm_num",
        ]
        if self.of.per > 1:
            out += [
                "/-- The same in the unit of the paper -/",
                f"theorem unit_{self.name} : {self.claims[1]} := oneRound_least (by norm_num)",
            ]
        return [*out, ""]


@dataclass(frozen=True)
class Least(EveryP):
    """The assertion for every p up to a limit: ``ℙ[E] ≥ a·p³ − b·p⁴ − c·p⁵ − d·p⁶``, for every decoder that reads d.

    Attributes:
        name: The name of the theorem.
        memory: One round that is repeated, or a memory of `memory_program`.
        noise: A noise model with one open number p.
        p: The largest p.
        published: The values of p that get a theorem of their own, by the names of these theorems.
        each: Whether the paper prints 1 − (1 − ℙ[E])^(1/rounds), the rate of one round if all are equally good and independent.
        terms: The numbers a, b, c, d, if they are known. Otherwise a search finds them. The kernel compares them with the families in any case.
    """

    name: str
    memory: Trial
    noise: Callable[..., Noise]
    p: Fraction = MOST
    published: dict[str, Fraction] = field(default_factory=dict, hash=False)
    each: bool = False
    terms: tuple[int, ...] = ()

    at_one = LeastAt
    large = True
    searches = True
    upper = False
    decoders = "every decoder that reads d"

    @cached_property
    def runs(self) -> Runs:
        """What runs."""
        return (Between if self.memory.repeat > 1 else Whole)(self.memory)

    @property
    def code(self) -> Code:
        """The code of the memory."""
        return self.runs.code

    @property
    def per(self) -> int:
        """For so many rounds together the theorem has a rate, and the paper prints that of one."""
        return self.runs.rounds if self.each else 1

    @cached_property
    def end(self) -> ways.End:
        """The lower end."""
        return (
            ways.End(self.terms)
            if self.terms
            else ways.end(self.families, self.places.parts, self.p)
        )

    @property
    def low(self) -> Fraction:
        """The lower end."""
        raise ValueError(f"{self.name}: the end is a formula in p")

    high = low

    # The noise, and what each error flips

    @property
    def _model(self) -> Noise:
        return self.noise(p=self.p)

    @cached_property
    def noisy(self) -> NoisyCircuit:
        """The circuit with its noise. Rounds that are the same stand in a loop."""
        rows, parts = [], self.runs.parts
        for lines, some in groupby(parts):
            many = len([*some])
            rows += [f"REPEAT {many} {{", *lines, "}"] if many > 1 else lines
        found = self._model.on(stim.Circuit("\n".join(rows)))
        if found.why:
            raise ValueError(found.why)
        return found

    @property
    def qubits(self) -> int:
        """How many qubits the program has."""
        return len(self.noisy.resting)

    @cached_property
    def _table(self) -> list[bool]:
        """For each place of the noise, in the order of the circuit, whether an error there flips something."""
        return [any(v for v, _ in row.sets) for row in self._rows]

    @cached_property
    def counted(self) -> NoisyCircuit:
        """The same circuit, with the bits that the decoder reads as detectors, and what changes the logical values as observables."""
        runs = self.runs
        rows = [line for part in runs.parts for line in part]
        total = runs.known + stim.Circuit("\n".join(rows)).num_measurements
        for ones in runs.asked:
            rows.append("DETECTOR " + " ".join(f"rec[{i - total}]" for i in ones))
        for k, some in enumerate(runs.logical):
            rows.append(f"OBSERVABLE_INCLUDE({k}) " + " ".join(f"rec[{i - total}]" for i in some))
        for k, letters in enumerate(runs.operators):
            rows.append(f"OBSERVABLE_INCLUDE({k}) " + " ".join(f"{a}{q}" for a, q in letters))
        return self._model.on(stim.Circuit("\n".join(rows)))

    @cached_property
    def _rows(self) -> list[Fault]:
        return _Flips(self.counted).rows

    @cached_property
    def places(self) -> Places:
        """The errors that flip something."""
        table = [[(v, rate.of, rate.parts) for v, rate in row.sets] for row in self._rows]
        of = merged(table, "p", len(self.runs.asked), self.runs.k, several=True)
        if isinstance(of, str):
            raise ValueError(of)
        return of

    @cached_property
    def families(self) -> ways.Families:
        """The sets of errors that no decoder can tell apart."""
        return ways.search(self.places)

    # What people read

    @property
    def what(self) -> str:
        """What the end is about."""
        return f"ℙ[ {self.runs.event} ]"

    @property
    def formula(self) -> str:
        """The statement in one line, without its parts."""
        return f"{self.what} ≥ {self.end} for all p ≤ {self.p}"

    @property
    def how(self) -> str:
        """How the end follows, in words."""
        return (
            f"for every p ≤ {self.p}, from families of three errors that no decoder can tell apart"
        )

    @cached_property
    def _noise(self) -> list[str]:
        names = {q: f"q[{i}]" for i, q in enumerate(self.runs.block)}
        return noise_text(self._model, names)

    def said(self, name: str, range_: str, end: str) -> str:
        """The assertion as people read it, with this range of p and this end."""
        runs, (noise, *sets) = self.runs, self._noise
        calls = runs.said(noise) if isinstance(runs, Between) else [*runs.says, noise]
        return "\n".join(
            [
                f"theorem {name} (p : ℝ)",
                range_,
                runs.input,
                f"{{ {self.what} ≥ {end} }}",
                *calls,
                *sets,
                *runs.gets,
                "c ← D(d), for every decoder D",
            ]
        )

    @property
    def spec(self) -> str:
        """The assertion as people read it. Lean compares this text with the one that it writes itself."""
        return self.said(self.name, f"0 ≤ p ≤ {self.p}", str(self.end))

    # What Lean reads

    @property
    def link(self) -> str:
        """The last part of the file."""
        return self.runs.link

    @property
    def others(self) -> Sequence[Code]:
        """The other codes of the program."""
        return self.runs.others

    @property
    def needs(self) -> Sequence[str]:
        """The rules."""
        return "LogicalQ.Least", "LogicalQ.StepsSame"

    @property
    def files(self) -> Mapping[str, str]:
        """The table of the errors, the pairs in the sets, and the families."""
        found = ways.modules(self.families, "LogicalQ.Errors", self.name)
        return {f"{name}.lean": text for name, text in found.items()}

    @cached_property
    def lean(self) -> str:
        """The programs, their noise, the assertion and its derivation."""
        return self._text([*self._found, *self._derived])

    def record_text(self, code: Code) -> str:
        """The same file without the certificate and without the derivation. All numbers of the statement are in it, so with `terms` nothing is searched."""
        return self._with(code, self._text([]), {})

    def _text(self, derivation: list[str]) -> str:
        return "\n".join([self._stated, *derivation, *self.singles, "end LogicalQ.Stated", ""])

    @cached_property
    def _stated(self) -> str:
        """The programs, their noise and the assertion."""
        texts = [*self.runs.texts, str(self.noisy.proof.lean)]
        imports = dict.fromkeys(re.findall(r"^import .*$", "\n".join(texts), re.MULTILINE))
        of = self.runs.lean
        assertion = {
            "name": f'"{self.name}"',
            "numbers": '["p"]',
            "bits": "[]",
            "range": f'[[(.num 0 0), (.name "p"), {_rate(self.p)}]]',
            "apart": "[]",
            "input": of["input"],
            "event": of["event"],
            "ends": "[(.ge, low)]",
            "runs": of["runs"],
            **{x: f"Noise.Checked.{x}" for x in ("noise", "data", "resting", "circuit")},
            "decoded": '"D"',
            "decoder": "⟨.skip, 0, 0, 0, [], 0⟩",
            "whose": ".every",
            "reads": of["reads"],
            "answer": f'("c", {self.runs.k})',
        }
        assertion["noise"] = "Noise.Checked.model"
        return "\n".join(
            [
                *imports,
                "set_option autoImplicit false",
                "set_option Elab.async false",
                "set_option maxRecDepth 1000000",
                "",
                *(f"{_bare(x)}\n" for x in texts),
                "namespace LogicalQ.Stated",
                "open Noise ScalerCore.Clifford",
                "/-- The lower end -/",
                f"def low : Rate := {self.end.lean}",
                "/-- **The assertion**, about every function from the bits d to an answer or ⊥. So the program that stands for the decoder does nothing. -/",
                f"def assertion : Experiment {self.qubits} where",
                *(f"  {x} := {y}" for x, y in assertion.items()),
                "-- This text is the one that people read.",
                f"#guard assertion.text = {_strings(self.spec.split(chr(10)))}",
            ]
        )

    @cached_property
    def segments(self) -> list[tuple[str, list[Line]]]:
        """The rounds of the circuit with noise and what comes behind them: what the lines are in Lean, and the lines."""
        ticks = [part.count("TICK") for part in self.runs.parts]
        out: list[tuple[str, list[Line]]] = []
        for i, part in enumerate(self.noisy.parts):
            for _ in range(part.times):
                first = 0
                while first < len(part.lines):
                    ends = [j for j, x in enumerate(part.lines) if x.name == "TICK" and j >= first]
                    last = ends[ticks[len(out)] - 1] + 1
                    text = f"part_ {i}"
                    if last - first < len(part.lines):
                        text = f"((part_ {i}).drop {first}).take {last - first}"
                    out.append((text, part.lines[first:last]))
                    first = last
        if len(out) != len(ticks):
            raise ValueError("the noise does not end with the rounds")
        return out

    @cached_property
    def sizes(self) -> list[int]:
        """How many places with an error that flips something each of these segments has."""
        flips = iter(self._table)
        found = [
            sum(islice(flips, sum(len(x.groups) for x in lines if x.source)))
            for _, lines in self.segments
        ]
        if next(flips, None) is not None or sum(found) != self.places.count:
            raise ValueError("the circuit has other places than its rounds")
        return found

    def _measured(self) -> list[str]:
        """What the lines of each segment measure besides single qubits."""
        left = [f"[.measure false {factors(w)}]" for w in self.runs.perfect]
        out = []
        for _, lines in self.segments:
            found = []
            for x in lines:
                if x.name == "MPP":
                    found.append(row(g[1:-1] for g in left[: len(x.groups)]))
                    left = left[len(x.groups) :]
                elif not x.source:
                    found.append("[]")
            out.append(row(found))
        return out

    @cached_property
    def _flat(self) -> tuple[str, list[str], list[int]]:
        """What a wrong result flips, what an X or a Z on each qubit flips before each segment and at the end, and how many results there are at these places."""
        runs, high = self.runs, len(self.runs.asked)
        wide = high + runs.k
        parts = [[line.split() for line in part] for part in runs.parts]
        results = runs.known + sum(
            len(rest) for part in parts for name, *rest in part if name[0] == "M"
        )
        lanes = [0] * results
        for j, ones in enumerate([*runs.asked, *runs.logical]):
            for i in ones:
                lanes[i] ^= 1 << j
        x, z, at = [0] * self.qubits, [0] * self.qubits, results
        states, counts = [], []

        def pack(digits: Sequence[int]) -> str:
            return hex(sum(d << i * wide for i, d in enumerate(digits)))

        def read(letters: Iterable[tuple[str, int]], what: int) -> None:
            for a, q in letters:
                if a in "ZY":
                    x[q] ^= what
                if a in "XY":
                    z[q] ^= what

        def keep() -> None:
            states.append(f"⟨{pack(x)}, {pack(z)}, wrong⟩")
            counts.append(at)

        for k, letters in enumerate(runs.operators):
            read(letters, 1 << high + k)
        keep()
        for part in reversed(parts):
            for name, *rest in reversed(part):
                if name == "MPP[ideal]":
                    at -= 1
                    read([(a[0], int(a[1:])) for a in rest[0].split("*")], lanes[at])
                    continue
                qubits = [*map(int, rest)]
                if name == "CX":
                    for c, t in zip(qubits[-2::-2], qubits[::-2], strict=True):
                        x[c] ^= x[t]
                        z[t] ^= z[c]
                elif name == "H":
                    for q in qubits:
                        x[q], z[q] = z[q], x[q]
                elif name in ("R", "RX"):
                    for q in qubits:
                        x[q] = z[q] = 0
                elif name in ("M", "MX"):
                    for q in reversed(qubits):
                        at -= 1
                        read([("Z" if name == "M" else "X", q)], lanes[at])
                elif name != "TICK":
                    raise ValueError(f"there is no rule for {name}")
            keep()
        if at != runs.known:
            raise ValueError("the results are not those of the circuit")
        wrong = pack([*lanes, *(1 << high + k for k in range(len(runs.operators)))])
        return wrong, states[::-1], counts[::-1]

    @property
    def _found(self) -> list[str]:
        """What the decoder reads, the errors, and that they are those of the circuit, one round after the other."""
        runs, places = self.runs, self.places
        wrong, states, counts = self._flat
        measured, sizes = self._measured(), self.sizes
        kinds = [*dict.fromkeys(measured)]
        given = [f"perfect{kinds.index(x)}" for x in measured]
        event = "(.unequal 0)"
        for k in range(1, runs.k):
            event = f"(.or {event} (.unequal {k}))"
        parts = row(
            f"⟨[{k}], [], [{k}]⟩" if runs.operators else f"⟨[], {runs.logical[k]}, [{k}]⟩"
            for k in range(runs.k)
        )

        def chain(some: Sequence[str]) -> str:
            return " ++ (".join(some) + ")" * (len(some) - 1)

        last = len(sizes) - 1
        ranges = [
            f"(at_ {counts[j]}) (at_ {counts[j + 1]}) (state {j}) (state {j + 1})"
            for j in range(last + 1)
        ]
        take = [f" (places{j}.take {n}) (shares{j}.take {n})" for j, n in enumerate(sizes[:-1])]
        take.append(f" places{last} shares{last}")
        flow = f"(.of round{last})"
        for j in reversed(range(last)):
            flow = f"((Stretch.of round{j}).next {flow})"
        return [
            "",
            "-- part Sum",
            "/-! What the lines of the circuit measure besides single qubits -/",
            *(f"def perfect{i} : List (List Op) := {x}" for i, x in enumerate(kinds)),
            f"def given : List (List Op) := {chain(given)}",
            "/-- What the decoder reads, and what an error flips at each place of the circuit -/",
            "def found : Found where",
            "  given := given",
            f"  asked := {{ bits := {runs.asked}, parts := {parts}, event := {event} }}",
            f"  operators := {row(map(factors, runs.operators))}",
            "  places := LogicalQ.Errors.places.flatten.map Ways.Site.flips",
            "  shares := LogicalQ.Errors.places.flatten.map Ways.Site.share",
            f"  errors := {ways.WAY}",
            f"  parts := {places.parts}",
            '  parameter := "p"',
            f"  most := ({self.p.numerator}, {self.p.denominator})",
            "  graph := []",
            "/-- What a result flips, if it is wrong: first those of the circuit, then those of the operators in the event -/",
            f"def wrong : ℕ := {wrong}",
            "/-- What an error flips before each round, behind the last one, and at the end -/",
            f"def states : List Flat := {_lines(states)}",
            "def state (t : ℕ) : Flat := states.getD t {}",
            "def part_ (k : ℕ) : List Noisy := (Noise.Checked.circuit.getD k ⟨0, []⟩).lines",
            "def at_ (results : ℕ) : Pos := ⟨results, 0⟩",
            "-- part Circuit",
            "/-- The circuit is the one of the text. -/",
            "theorem is_the_text : assertion.same found.given = true := Experiment.same_of (by decide +kernel)",
            "-- part Asked",
            "/-- What the decoder reads, and the event -/",
            "theorem is_asked : assertion.asked = some (found.asked, found.operators) := by decide +kernel",
            "-- part Quiet",
            "/-- Without errors nothing is flipped: back from the end, with one rule for each operation. -/",
            "theorem walks : found.walk assertion = true := by decide +kernel",
            "",
            "-- part Rounds",
            f"def reading : Reading := found.reading {self.qubits}",
            "def start : Start := (assertion.start []).getD []",
            "theorem begins : assertion.start [] = some start := by decide +kernel",
            f"theorem first_ : after (start.map fun x => (.pad x.2 : Op)) = at_ {counts[0]} := by decide +kernel",
            f"theorem ends_ : found.asked.last {self.qubits} start (at_ {counts[-1]}) found.operators (state {last + 1}) = true := by decide +kernel",
            "def places0 := found.places",
            "def shares0 := found.shares",
            *(
                f"def {x}{j + 1} := {x}{j}.drop {n}"
                for j, n in enumerate(sizes[:-1])
                for x in ("places", "shares")
            ),
            "-- part Round",
            *(
                f"theorem round{j} : stretch reading {given[j]} ({text}) {ranges[j]}{take[j]} = true := by decide +kernel"
                for j, (text, _) in enumerate(self.segments)
            ),
            f"theorem loop : unroll assertion.circuit = {chain([f'({x})' for x, _ in self.segments])} := rfl",
            "/-- **The errors of all rounds have the places of the certificate.** -/",
            f"theorem all_rounds : Stretch reading found.given (unroll assertion.circuit) (after (start.map fun x => (.pad x.2 : Op))) (at_ {counts[-1]}) (state 0) (state {last + 1}) found.places found.shares := by",
            "  rw [first_, loop]",
            f"  exact {flow}",
        ]

    @cached_property
    def _facts(self) -> list[tuple[str, str, str]]:
        """The lines of the derivation: for Lean, as people read them, and the proof of each one."""
        of, places = self.families, self.places
        sorts = [(len(x), k) for x, k in zip(places.flips, places.shares, strict=True)]

        def share(k: int) -> str:
            times = f"{k}·" if k > 1 else ""
            return "p" if k == places.parts else f"{times}p/{places.parts}"

        kinds = ", ".join(
            f"{sorts.count((n, k))} with {'one error' if n == 1 else f'{n} errors'}, {share(k)}{' each' * (n > 1)}"
            for n, k in dict.fromkeys(sorts)
        )
        whole, cuts, more = self.end.below(of, places.parts, self.p)
        return [
            (".fact .flow", self.runs.flow[0], "H_flow_circuit right"),
            (
                ".effects",
                f"at each place, what flips the same is one error: {places.count} places, {kinds}",
                "H_merged right rfl (value V h).1 ((value V h).2.trans most_is)",
            ),
            (
                ".independent",
                f"the errors at each place have the same law as independent ones: {len(of.values)} errors, one that has k·u here has at least k·u·(1 − k·u) and at most k·u·(1 + {of.twice}·u), for u = {share(1)}",
                "H_independent fitting (rate_pos V h) (by have := rate_small V h; simp only [families]; push_cast; linarith)",
            ),
            (
                ".families",
                f"{len(of.groups)} families F with {of.sets} sets; Σ over F: the shares of all parts but the largest one = {of.totals[0]}",
                "H_families whole tally pairs_right many",
            ),
            (
                ".fact (.bound true .ge low)",
                f"for every decoder that reads d: ℙ[E] ≥ {self.end}",
                f"""H_parts fitting (line1 V h) (line3 V h) (line4 V h) (by have := rate_pos V h; have := rate_small V h; simp only [families]; push_cast; nlinarith)
    (by
      have := rate_pos V h; have := rate_small V h
      rw [← is_lower]
      exact end_right (D := {whole}) (cuts := {row(cuts)}) (more := {row(more)}) (by decide +kernel) (by assumption) (by push_cast; norm_num; linarith))""",
            ),
        ]

    @property
    def _about(self) -> list[str]:
        """The names in the lines of the derivation."""
        runs, k = self.runs, self.runs.k
        change = runs.flow[1]
        each = "" if k == 1 else f", for each {over('i', range(k))}"
        one = "" if k == 1 else "[i]"
        return [
            f"E ≔ {runs.event}",
            f"T ≔ the errors that happen, at most one at each of {self.places.count} places, independent at different places",
            "|T| ≔ the number of errors in T",
            "∂T ≔ the bits of d that T flips",
            f"L(T){one} ≔ 1 if T changes {change}, otherwise 0{each}",
            f"c{one} ≔ 1 if D says that the errors changed {change}, otherwise 0{each}",
            "c = ⊥ if the decoder has no answer, and then E happens",
            "F ranges over families of sets of 3 errors, with one ∂ for all sets of F, and another L in each part of F",
        ]

    @property
    def _derived(self) -> list[str]:
        """The derivation."""
        parts, top = self.places.parts, self.p
        of = "assertion found LogicalQ.Errors.families"
        facts = self._facts
        limit = f"{top.numerator} / {top.denominator}"
        return [
            "open LogicalQ.Errors Ways Layers",
            "-- part Ways",
            "/-- What an error flips, and its share, are in the certificate. -/",
            "theorem fitting : families.Fits data found where",
            "  places := rfl",
            "  shares := rfl",
            "  some := by decide +kernel",
            "  each := by decide +kernel",
            "  table := LogicalQ.Errors.table_right",
            "  sites := sites_right",
            "  size := by decide",
            "theorem shares_some : found.shares ≠ [] := by",
            "  rw [fitting.shares]; exact fun h => fitting.some (List.map_eq_nil_iff.1 h)",
            "/-- The table has the errors of the circuit, and without errors nothing is flipped. -/",
            "theorem right : found.Right assertion := .of (by",
            "    simp only [Found.same, Bool.and_eq_true, decide_eq_true_eq]",
            "    exact ⟨is_the_text, is_asked⟩) (Found.known_of walks) shares_some begins all_rounds ends_",
            f'theorem value (V : Values) (h : assertion.InRange V) : 0 ≤ V.number "p" ∧ V.number "p" ≤ {limit} := by',
            "  have h := h _ (List.mem_singleton.2 rfl)",
            "  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h",
            "  obtain ⟨⟨a, -⟩, b, -⟩ := h",
            "  revert a b",
            "  values",
            "  exact fun a b => ⟨a, b⟩",
            f"theorem most_is : ({limit} : ℝ) ≤ found.most.1 / found.most.2 := le_of_eq (by norm_num [found])",
            f'theorem rate_is (V : Values) : found.rate V = V.number "p" / {parts} := by unfold Found.rate; rfl',
            "theorem rate_pos (V : Values) (h : assertion.InRange V) : 0 ≤ found.rate V := by rw [rate_is]; have := (value V h).1; positivity",
            f"theorem rate_small (V : Values) (h : assertion.InRange V) : found.rate V ≤ {top.numerator} / {top.denominator * parts} := by rw [rate_is]; have := (value V h).2; linarith",
            f"theorem is_lower (V : Values) : poly {row(self.end.shares(parts))} (found.rate V) = low.at V := by",
            "  rw [low, rate_is]; values; simp only [poly]; push_cast; ring",
            "",
            *(f"def fact{i} : FamiliesFact := {fact}" for i, (fact, _, _) in enumerate(facts, 1)),
            f"#guard LogicalQ.Families.text {of} = {_strings(self._about)}",
            f"#guard [{', '.join(f'fact{i}' for i in range(1, len(facts) + 1))}].map (·.text {of}) = {_strings([x for _, x, _ in facts])}",
            "",
            *(
                f"theorem line{i} (V : Values) (h : assertion.InRange V) : fact{i}.Holds {of} data V :=\n  {proof}\n"
                for i, (_, _, proof) in enumerate(facts, 1)
            ),
            f"/-- **{self.name}**, for every decoder, by Born's rule -/",
            f"theorem {self.name} : assertion.Holds :=",
            "  right.every rfl (fun b hb => by obtain rfl := List.mem_singleton.1 hb; rfl) Noise.Checked.fits (fun _ => rfl) (fun V h => ⟨(value V h).1, (value V h).2.trans most_is⟩)",
            f"    (fun V h b hb => (List.mem_singleton.1 hb) ▸ (fun V h => line5 V h) V h) {self.runs.right}".rstrip(),
            f"#print axioms {self.name}",
            "",
        ]


def _down(x: Fraction, digits: int = DIGITS) -> Fraction:
    """This number or a little less, with so many digits. 0 for a negative one."""
    if x <= 0:
        return Fraction(0)
    ten = Fraction(10) ** (digits - 1 - math.floor(math.log10(x)))
    return math.floor(x * ten) / ten


def _root(low: Fraction, n: int) -> Fraction:
    """A number that is not above ``1 − (1 − low)^(1/n)``."""
    found = _down(Fraction(-math.expm1(math.log1p(-float(low)) / n)))
    step = found / 10**DIGITS
    while (1 - found) ** n < 1 - low:
        found -= step
    return found


def _fraction(x: Fraction) -> str:
    return f"({x.numerator} / {x.denominator})"


class LeastRate(FoundRate[Least]):
    """A lower end of the error rate of a memory for every decoder that reads d. `at` has 1 in the place of the upper end."""


def least_rate(
    memory: Program | Trial,
    noise: Callable[..., Noise],
    *,
    up_to: float | Fraction | str = MOST,
    at: Iterable[float | Fraction | str] = (),
    each: bool = False,
    terms: Sequence[int] = (),
    name: str = "",
) -> LeastRate:
    """A lower end of the error rate of a memory for every decoder that reads d, as a theorem for Lean.

    .. code-block:: python

        round = bicycle_round("[[72,12,6]]")
        memory = round.memory(6, "X", detectors="X", unproved=True)     # six rounds, and nothing else has noise
        rate = least_rate(memory, SD6, at=["1/1000"])
        rate.at("1/1000")                                               # the end, and 1
        rate.proof.check()                                              # Lean checks everything

    So this is about BP+OSD, too, and about each other decoder of which nothing is proved. There is no upper end.

    Args:
        memory: One round with ``.memory(n, "X", detectors="X")``, or a program of `memory_program` with its numbers. In a circuit with this noise, four
            errors or fewer never flip a logical qubit alone, and some six do.
        noise: A noise model with one open number p.
        up_to: The largest p.
        at: Values of p for which the theorem gets a line of its own.
        each: These lines are about 1 − (1 − ℙ[E])^(1/n), too: the rate of one of n rounds, if all are equally good and independent.
        terms: The numbers a, b, c, d in the end a·p³ − b·p⁴ − c·p⁵ − d·p⁶, if they are known. A search finds them in some seconds. It needs the package numba.
        name: The name of the theorem.

    Raises:
        ValueError: If this form is not for the memory or its noise. The text says why.
    """
    trial = memory if isinstance(memory, Trial) else memory.trial(unproved=True)
    words = [trial.program.definition.name, *trial.program.numbers.values()]
    if trial.repeat > 1:
        words += [trial.repeat, str(trial.observables)]
    name = name or "_".join(map(str, ["Least", *words]))
    points = {f"{name}_at_{x.numerator}_{x.denominator}": x for x in map(exact, at)}
    of = Least(name, trial, noise, exact(up_to), points, each, tuple(terms))
    if off := [str(x) for x in points.values() if not 0 < x <= of.p]:
        raise ValueError(f"{', '.join(off)}: this is not between 0 and {of.p}")
    return LeastRate([Way("Least", of.how, of)], of.code)
