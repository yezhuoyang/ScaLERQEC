"""One theorem for a memory of one distance: every number of rounds n, every p up to a limit, and every decoder that answers with a lightest set of edges.

`scalerqec.certify.surface_memory` has both ends of this rate for a circuit. Here they are about the program in LogicalQ, with its noise, its code and its decoders,
all in one file. The program is only a value: another round of checks can stand here if its circuit has the same errors, and Lean compares the two.

Lean looks at three parts of the memory, its start, a round and its end, and at the numbers in the ends. So the work does not grow with n or with p.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import cached_property
from typing import Any, ClassVar

import stim

from ...certified import CertifiedOneBasis
from ...certify._curves import WEIGHTS, RateCurve, _reach, _text, _weighted, kinds, surface_memory
from ...language.reader import RAISED
from ...logicalq import Code, Noise, Program, Trial
from ...logicalq import noises as shared
from ...logicalq._noise_lean import bare, written
from ...logicalq._noise_on import Line, NoisyCircuit
from ...matching import Unsupported
from ..derived import _commas
from .form import MEMORY, EveryP
from .found import FoundRate, Way, exact

SMALL = 5
"""For a larger distance the rate is cut into parts, so that each of them needs less memory."""
PIECE = 4
"""So many checks of the code are in one computation of Lean, and in one part of a large file."""
STEPS = 5
"""The time steps of a round: four with gates, and one with the measurements."""
_TOGETHER = [3, 2, 1, 3]
"""So many time steps are in one computation about the noise, and the others in the last one. The step with the measurements is alone."""
_X, _Z = ((1, 1), (1, -1), (-1, 1), (-1, -1)), ((1, 1), (-1, 1), (1, -1), (-1, -1))
"""Where the data qubit of each gate is, seen from the ancilla, for the checks X and Z in the four steps."""
_FITS = (
    "known timed regular loose first round last sizes checks numbers value row ends basis changes"
)
_KNOWN = {
    x: f"(Stored.found_parts isIn).{i}"
    for x, i in (("first", "1"), ("round", "2.1"), ("last", "2.2"))
}


@dataclass(frozen=True)
class EveryRound(EveryP):
    """Both ends of ℙ[ c ≠ L ] as formulas of n and p.

    Attributes:
        name: The name of the theorem.
        memory: A program of `memory_program`, with the distance and the rounds open.
        noise: A noise model with one open number p.
        curve: The numbers in both ends, from the theorem about the circuit.
    """

    name: str
    memory: Program
    noise: Callable[..., Noise]
    curve: RateCurve
    published: dict[str, Fraction] = field(default_factory=dict)

    @property
    def p(self) -> Fraction:
        """The largest p."""
        return self.curve.limit

    @property
    def distance(self) -> int:
        """The distance d of the code."""
        return self.curve.distance

    @cached_property
    def trial(self) -> Trial:
        """The memory with two rounds. It has all three parts."""
        return self.memory(self.distance, 2).trial(unproved=True)

    @property
    def code(self) -> Code:
        """The code of the memory."""
        (code,) = (x for x in self.trial.program.cases[0].codes.values() if isinstance(x, Code))
        return code

    @property
    def small_parts(self) -> bool:
        """Whether the rate is cut into parts, too."""
        return self.distance > SMALL

    # What people read

    @property
    def what(self) -> str:
        """What both ends are about."""
        return "ℙ[ c ≠ L ]"

    @property
    def decoders(self) -> str:
        """The decoders that it is about, in words."""
        return f"every decoder that answers with a lightest set of edges: {self._weigh}"

    @property
    def _weigh(self) -> str:
        """The weights in words."""
        return WEIGHTS[self.curve.weights].says

    def covers(self, weights: Iterable[tuple[str, int]]) -> bool:
        """Whether the theorem is about a decoder with these weights. Each edge has its kind, one of ``across``, ``side``, ``level`` and ``time``."""
        of = WEIGHTS[self.curve.weights]
        return _between(weights, lambda kind: (getattr(of, kind),) * 2)

    @property
    def how(self) -> str:
        """How both ends follow, in words."""
        return f"for every n ≥ 1 and every p ≤ {self.top}"

    @property
    def formula(self) -> str:
        """The statement in one line, without its parts."""
        named = dict(x.strip().split(" ≔ ") for x in self._formulas if " ≔ " in x)
        return self._formulas[0].strip("{ }").replace("U", f"({named['U']})")

    @cached_property
    def _formulas(self) -> list[str]:
        c, d, h = self.curve, self.distance, self.curve.errors
        ph = _power("p", h)
        in_, out = (
            " + ".join(
                _shown(a) + ("" if i == 0 else f"·{_power('p', i)}") for i, a in enumerate(some)
            )
            for some in (c.coefficients, c.leaving)
        )
        first, less = map(_shown, c.sets)

        def rounds(k: int, more: int = 0) -> str:
            return f"^({k}·n + {more})" if more else f"^({k}·n)"

        quiet = [
            f"(1 − (8·p/15)²){rounds(4 * d * (d - 1))}",
            f"(1 − p){rounds(d * d - 1)}",
            f"(1 − 2·p/5){_raised(2 * d * d)}",
            f"(1 − 4·p/15){rounds((d - 1) * (11 * d - 1))}",
            f"(1 − 2·p/3){rounds(d * d + 6 * d - 2, d * d)}",
        ]
        return [
            f"{{ (1 − (1 − 2·A)^m)/2 ≤ {self.what} ≤ (n + 1)·{ph}·U }}",
            f"{{ {self.what} ≤ {ph}·((n + 1)·U − V), if n ≥ {c.short} }}",
            f"{{ Q·{ph}·({first}·(n + 1) − {less}) ≤ {self.what}, if n ≥ {d} }}",
            f"  U ≔ {in_}",
            f"  V ≔ {out}",
            f"  A ≔ (1 − 4·p/15){_raised(c.four)}·(1 − 10·p/15){_raised(c.ten)}·{ph}·({_shown(c.first)} − {_shown(c.second)}·p)",
            f"  m ≔ ⌊(n + 1)/{c.window + 1}⌋",
            f"  Q ≔ {'·'.join(quiet)}",
        ]

    def _programs(self, rounds: int | None = None) -> list[str]:
        """The call, what the memory does, the noise, and what the decoder gets."""
        m, all_ = self._first, self.distance**2 - 1

        def n(less: int) -> str:
            return str(rounds - less) if rounds else f"n − {less}" if less else "n"

        those, some = f"i ∈ {{{m}..{all_ - 1}}}", f"i ∈ {{0..{all_ - m - 1}}}"
        bits = [
            f"s[0, i] | {those}",
            f"s[r, i] ⊕ s[r + 1, i] | r ∈ {{0..{n(2)}}}, {those}",
            f"e[i] | {some}",
        ]
        return [
            f"L, s, e ← {self.memory.definition.name}({self.distance}, {n(0)})(0)",
            f"  q : {self._code_name}, one logical qubit, prepared with Z̄(q) = 1",
            f"  (−1)^s[r, i] ≔ S[i](q), measured in round r | r ∈ {{0..{n(1)}}}, i ∈ {{0..{all_ - 1}}}",
            "  (−1)^L ≔ Z̄(q), measured at the end",
            f"  (−1)^e[i] ≔ (−1)^s[{n(1)}, i + {m}] · S[i + {m}](q), measured at the end | {some}",
            f"{self._model.name}(p)",
            *_commas("d ≔ ", bits),
        ]

    @property
    def spec(self) -> str:
        """The theorem as people read it. Lean writes the same lines, and compares them."""
        return "\n".join(
            [
                f"theorem {self.name} (n : ℕ) (p : ℝ)",
                f"n ≥ 1, 0 ≤ p ≤ {self.top}",
                "{ any state }",
                *self._formulas,
                *self._programs(),
                "c ← D(d), for every decoder D with",
                "  c = L(C), where ∂C = d, and C is a lightest such set of edges",
                f"  an edge is what one error of {self._model.name}(p) flips: one or two bits of d, and maybe L",
                *self._weights,
                "  a check on the columns l − 1 and l of the qubits has the level l",
            ]
        )

    @property
    def _weights(self) -> list[str]:
        """What an edge weighs."""
        w = WEIGHTS[self.curve.weights]
        return [
            f"  it weighs {w.across} from a level to the next one, {w.level} in a level, {w.time} in time, and {w.side} if it flips one bit alone"
        ]

    # What Lean reads

    large = True
    _table, _said, _by, _what = "", "said", ("holds", "edges_are counts"), "Counts"
    _names = ("Counted", "Fewer", "")
    """What counts the ways through the graph, and those that leave it, and what both get more."""
    _needs: ClassVar[tuple[str, ...]] = ("BridgeEdges", "BridgeCounts")
    """The rules in Lean that it needs."""
    _counts_need: ClassVar[tuple[str, ...]] = ("LerProof.EveryCertain", "LerProof.EveryShort")
    """The rules for the counts."""

    @property
    def _first(self) -> int:
        """The first check that the decoder gets. Those before it are the X checks."""
        return (self.distance**2 - 1) // 2

    @property
    def _code_name(self) -> str:
        found = re.search(r"def code1 : Rows where\n  name := \"(.*?)\"", self._memory)
        assert found is not None
        return found[1]

    @cached_property
    def _memory(self) -> str:
        return str(self.trial.program.proof.lean)

    @property
    def _model(self) -> Any:
        return self.noise(p=self.top).definition

    @cached_property
    def _noisy(self) -> NoisyCircuit:
        """The memory with two rounds, with its noise."""
        plain = stim.Circuit()
        for op in self.trial.circuit().flattened():
            if op.name not in ("DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS", "QUBIT_COORDS"):
                plain.append(op)
        return self.noise(p=self.top).on(plain)

    @cached_property
    def _laps(self) -> list[list[Line]]:
        """The lines of the start, of a round and of the end, with their noise."""
        noisy = self._noisy
        steps: list[list[Line]] = [[]]
        for line in (x for part in noisy.parts for x in part.lines if not x.note):
            steps[-1].append(line)
            if line.name == "TICK":
                steps.append([])
        if noisy.why or steps.pop() or len(steps) != 1 + 2 * STEPS:
            raise ValueError(
                f"{self.name}: a round of this memory has to have {STEPS} time steps, and a tick after each"
            )
        middle = 1 + STEPS
        return [steps[0], sum(steps[1:middle], []), sum(steps[middle:], [])]

    @cached_property
    def _cells(self) -> list[int]:
        """The number of each qubit in the circuit of the theorem, whose qubits are on a grid with 2d + 1 columns."""
        d = self.distance
        at = {q: (2 * (q % d) + 1, 2 * (q // d) + 1) for q in range(d * d)}
        gates = [x.groups for x in self._laps[2] if x.name == "CX"]
        for step, groups in enumerate(gates):
            for a, b in groups:
                ancilla, data, (x, y) = (a, b, _X[step]) if a >= d * d else (b, a, _Z[step])
                cell = at[data][0] - x, at[data][1] - y
                if at.setdefault(ancilla, cell) != cell:
                    raise ValueError(
                        f"{self.name}: the gates of this round have another order than the theorem"
                    )
        if len(gates) != STEPS - 1 or len(at) != self.qubits:
            raise ValueError(
                f"{self.name}: this is no memory with {self.qubits} qubits and four steps of CNOT gates"
            )
        return [at[q][1] * (2 * d + 1) + at[q][0] for q in range(self.qubits)]

    @property
    def qubits(self) -> int:
        """How many qubits it has."""
        return 2 * self.distance**2 - 1

    @property
    def _order(self) -> list[int]:
        """Check i of the graph, counted level by level, is the check `first + order[i]` of the program."""
        d = self.distance
        cells = [
            (2 * (1 + i), 4 * (j + (2 + i) // 2) - 2 * (1 + i))
            for i in range(d - 1)
            for j in range(d // 2 + 1)
        ]
        return [self._cells.index(y * (2 * d + 1) + x) - d * d - self._first for x, y in cells]

    @property
    def link(self) -> str:
        """The last part of the file."""
        return MEMORY

    @property
    def claim(self) -> str:
        """The statement for Lean, for every k: the assertion about k + 1 rounds holds, and the edges of its graph are what single errors flip."""
        return f"(∀ k, {self._holds('Stated.')} ∧ Stated.every.EdgesAre k)"

    def _holds(self, at: str = "") -> str:
        """The assertion about ``k + 1`` rounds, for Lean."""
        return f"({at}every.stored.at_ k).HoldsForLightest ({at}every.graph k)"

    @cached_property
    def lean(self) -> str:
        """The program, the noise and the theorem for Lean."""
        memory = re.sub(r"^(set_option|import) .*\n", "", self._memory, flags=re.MULTILINE).strip()
        needs = dict.fromkeys(re.findall(r"^import .*$", self._memory, re.MULTILINE))
        noise = self._model
        lines = [
            *needs,
            "import LogicalQ.NoiseText",
            *(f"import LogicalQ.{x}" for x in ("BridgeTime", "BridgePacked", *self._needs)),
            "set_option autoImplicit false",
            "set_option Elab.async false",
            "set_option maxRecDepth 1000000",
            "",
            memory,
            "",
            "namespace LogicalQ.Noise.Checked",
            f"/-!\n{bare(noise)}\n-/",
            "",
            written(noise),
            "end LogicalQ.Noise.Checked",
            "",
            "namespace LogicalQ.Stated",
            "open Noise",
            *self._data,
            *self._counts,
            *self._computed,
            *self._calm,
            *self._same("round", 1),
            *self._same("last", 2),
            *self._links,
            "end LogicalQ.Stated",
            "",
        ]
        return "\n".join(lines)

    @property
    def files(self) -> dict[str, str]:
        """The counts for both ends, each in a file of its own."""
        return {f"{x}.lean": y for x, y in self._counted.items()}

    @property
    def _data(self) -> list[str]:
        """The program with its noise, and all numbers."""
        c, d, m = self.curve, self.distance, self._first
        parts = [",\n  ".join(map(self._noisy.proof.writer.line, lap)) for lap in self._laps]
        first, less = map(_short, c.sets)
        results = [q for x in self._laps[2] if x.name in ("M", "MX") for (q,) in x.groups]
        text = ",\n  ".join(f'"{x}"' for x in self.spec.split("\n"))
        return [
            *(
                f"def {x} : List Noisy := [\n  {lap}]"
                for x, lap in zip(("start", "round", "finish"), parts)
            ),
            "def lap (l : List Noisy) : Lap := ⟨l, (clean l).map fun _ => []⟩",
            "",
            f"/-- **All numbers** for the distance {d} -/",
            f"def every : Every {self.qubits} where",
            f'  name := "{self.name}"',
            f'  title n := s!"{self.memory.definition.name}({d}, {{n}})"',
            "  memory := LogicalQ.Checked.memory",
            "  noise := Noise.Checked.model",
            "  data := ⟨[], []⟩",
            f"  resting := {[*range(self.qubits)]}",
            "  laps := ⟨lap start, lap round, lap finish⟩",
            f"  first := {m}",
            f"  more := {m - 1}",
            f"  weights := {self._table or f'LerProof.Memory.{c.weights}'}",
            f"  order := {self._order}",
            "  ends := {",
            f"    distance := {d}, top := ({c.limit.numerator}, {c.limit.denominator}), coefficients := [{', '.join(map(_short, c.coefficients))}],",
            f"    leaving := [{', '.join(map(_short, c.leaving))}], short := {c.short},",
            f"    sets := ({first}, {less}), window := {c.window}, four := {c.four}, ten := {c.ten}, first := {_short(c.first)}, second := {_short(c.second)} }}",
            "-- This is the theorem, and for 3 and 4 rounds it is what the assertion says about itself.",
            f"#guard every.{self._said} = [\n  {text}]",
            "#guard every.programs (.num 3) = every.linesAt 2 && every.programs (.num 4) = every.linesAt 3",
            "",
            "/-- The qubits and the results in the circuit of the theorem -/",
            f"def qubits : List ℕ := {self._cells}",
            f"def results : List ℕ := {[self._cells[q] for q in results]}",
            "",
        ]

    @property
    def _reached(self) -> tuple[str, int]:
        """How far the count of the upper end goes, and what is left of the weight in a set of the lower end."""
        of = WEIGHTS[self.curve.weights]
        return _reach(self.curve.reach, of), of.spare

    @property
    def _odd(self) -> list[str]:
        """What the kernel checks about the numbers themselves."""
        return ["by decide +kernel"] * 2

    @property
    def _counted(self) -> dict[str, str]:
        """The counts for both ends, each in a file of its own. They are only about numbers, so these files need no mathlib."""
        c, d = self.curve, self.distance
        (reach, spare), half = self._reached, (d + 1) // 2
        few = half - 1 + len(c.leaving)
        short = reach.replace(f"errors := {c.reach[0]}", f"errors := {few}")
        a, m = ("[" + ", ".join(map(_text, some)) + "]" for some in (c.coefficients, c.leaving))
        num, den = re.findall(r"(?:num|den) := (\d+)", reach)
        many, fewer, more = self._names
        files = {
            "upper": (
                {"x": f"({den} / {num}) ^ weights.top", "p": _text(c.limit), "a": a},
                f"{many} weights {d}{more} {reach} (Curve {c.reach[0]} {half} x p a)",
            ),
            "left": (
                {"m": m},
                f"{many} weights {d}{more} {short} (fun N _ _ => {fewer} weights {d} {c.short}{more} {few} m N)",
            ),
            "sure": (
                dict(zip("st", map(_text, c.sets))),
                f"Ways.Meets weights {d} {d - 1} {spare} s t",
            ),
            "lower": (
                {"p": _text(c.limit), "f": _text(c.first), "g": _text(c.second)},
                f"Ways.Windowed {d} {c.window} (Ways.Least {d} {c.four} {c.ten} f g p)",
            ),
        }
        return {
            f"{self.name}_{name}": "\n".join(
                [
                    *(f"import {x}" for x in self._counts_need),
                    f"/-! One of the counts for the ends of `{self.name}`. It needs no mathlib. -/",
                    f"namespace {self.name}_{name}",
                    "open LerProof LerProof.Memory",
                    "set_option maxRecDepth 1000000",
                    f"def weights : Weights := {self._table or c.weights}",
                    *(
                        f"def {x} : {'List Rat' if y[0] == '[' else 'Rat'} := {y}"
                        for x, y in given.items()
                    ),
                    f"theorem holds : {about} = true := by decide +kernel",
                    f"end {self.name}_{name}",
                    "",
                ]
            )
            for name, (given, about) in files.items()
        }

    @property
    def _counts(self) -> list[str]:
        """The numbers in both ends."""
        reach, spare = self._reached
        return [
            "/-- **The numbers in both ends**, with the counts from the files behind this one -/",
            f"theorem counts : every.{self._what} {reach} {spare} :=",
            f"  .of {' '.join(f'({x})' for x in self._odd)} {' '.join(f'{x}.holds' for x in self._counted)}",
            "",
        ]

    @property
    def _computed(self) -> list[str]:
        """What the three parts do, and what the decoder gets."""
        five = ", ".join(["by decide +kernel"] * 5)
        # one walk through the operations of both circuits, and not one for each qubit
        lists = ", ".join([".of_lists (by decide +kernel)"] * 3)
        sizes = [
            f"theorem {name}Size : every.stored.found.{x}.size = {self._results(name)} := by decide +kernel"
            for x, name in (("b", "round"), ("c", "last"))
        ]
        return [
            "-- part Fits",
            "/-- **What the three parts do**, and what the decoder gets from them -/",
            "theorem isIn : every.stored.runs_ = true := by decide +kernel",
            "-- part Fits",
            "theorem fits : every.stored.Fits every.stored.found where",
            "  inputs := onlyBit_right (by decide +kernel)",
            *(f"  {x} := {_KNOWN.get(x, 'by decide +kernel')}" for x in _FITS.split()),
            "-- part Fits",
            f"theorem gets : every.stored.Gets every.stored.found := ⟨{five}⟩",
            "-- part Fits",
            f"theorem runs : every.stored.Runs every.stored.found := ⟨by decide +kernel, {lists}, by decide +kernel, by decide +kernel⟩",
            *sizes,
            "",
        ]

    @property
    def _calm(self) -> list[str]:
        """Without errors nothing is flipped."""
        first, many = self._first, -(-self._first // PIECE)
        listed = ", ".join(
            f"({first + i}, {[2 * first + q for q in range(self.distance**2) if x.z >> q & 1]})"
            for i, x in enumerate(self.code.sheet.checks[first:])
        )
        pieces, end = _cut(
            "calm",
            "listed",
            [PIECE] * (many - 1),
            lambda x: f"({x}.all fun x => every.stored.laps.quick x.1 x.2) = true",
        )
        return [
            "-- part Calm",
            "/-- The results of each check in a round and at the end, written out -/",
            f"def listed : List (ℕ × List ℕ) := [{listed}]",
            "def reading : ReadsAs := every.stored.found.reading every.stored.first every.stored.more",
            "theorem listed_is : listed = reading.cs.zip reading.ds := by decide +kernel",
            *(x for piece in pieces for x in ("-- part Calm", piece)),
            "-- part Calm",
            "/-- **Without errors all bits of the decoder are 0**, for every number of rounds. -/",
            "theorem calm : every.stored.Calm every.stored.found :=",
            f"  ⟨by decide +kernel, Laps.quick_all (listed_is ▸ {end}), by decide +kernel⟩",
            "",
        ]

    def _same(self, name: str, at: int) -> list[str]:
        """This part of the program has the errors of the circuit: the gates with their noise, and the rest."""
        ends = [i for i, x in enumerate(self._laps[at]) if x.name == "TICK"]
        k = sum(
            len(x.groups) for x in self._laps[at][: ends[STEPS - 2]] if x.source or x.name == "CX"
        )
        what, part, size = (
            ("The last round", "LastRound", "c") if name == "last" else ("A round", "Round", "b")
        )
        own, d = f"every.stored.laps.{name}.asOps Every.terms 15", self.distance
        # the same circuit as `Surface.round`, and Lean finds the qubits without a gate faster
        quick = f"Surface.quick{name.capitalize()} {d}"
        cut, meets = f"theorem {name}", f"Same.packed qubits results {self._results(name)}"
        return [
            f"-- part {part}",
            f"{cut}Gates : {meets} (({own}).take {k}) (({quick}).take {k}) = true := by decide +kernel",
            f"-- part {part}",
            f"{cut}Rest : {meets} (({own}).drop {k}) (({quick}).drop {k}) = true := by decide +kernel",
            f"/-- **{what} of the program has the errors of the circuit.** -/",
            f"{cut}Same : Same qubits.length every.stored.found.{size}.size (Same.named qubits) (Same.named results) ({own}) (Surface.{name} {d}) :=",
            f"  .of_{name} (.next {k} {k} (.of_packed {name}Size {name}Gates) (.of_packed {name}Size {name}Rest))",
            "",
        ]

    def _results(self, name: str) -> int:
        """How many results this part of the program has."""
        data = self.distance**2
        return 2 * data - 1 if name == "last" else data - 1

    @property
    def _links(self) -> list[str]:
        pieces, end = _cut(
            "noisy",
            "toCheck [] (every.laps.circuit k)",
            _TOGETHER,
            lambda x: f"∀ k < 3, ({x}.all (every.noise.fits every.data every.resting)) = true",
            "k h",
        )
        return [
            *(x for piece in pieces for x in ("-- part Noisy", piece)),
            "-- part Links",
            "/-- **The program with its noise is the circuit that the numbers are about.** -/",
            "theorem links : every.Links qubits results where",
            "  fits := fits",
            "  gets := gets",
            "  runs := runs",
            "  calm := calm",
            "  turns := by decide +kernel",
            "  same := ⟨Same.of_packed rfl (by decide +kernel), roundSame, lastSame, by decide +kernel, by decide +kernel⟩",
            "  can := by decide +kernel",
            "  tick := by decide +kernel",
            f"  noise := fun k h => {end}",
            "  lets := rfl",
            "/-- The levels are what the text says. -/",
            "theorem levels : every.Levels Checked.Round.code1 = true := by decide +kernel",
            "/-- **The theorem**, for every `k`: the assertion about `k + 1` rounds holds, and the edges of the graph are what single errors flip. -/",
            f"theorem {self.name} : ∀ k, {self._holds()} ∧ every.EdgesAre k := fun k =>",
            f"  ⟨every.{self._by[0]} counts links LogicalQ.Checked.begins LogicalQ.Checked.keeps LogicalQ.Checked.ends (by decide +kernel) k, every.{self._by[1]} links k⟩",
            f"#print axioms {self.name}",
        ]


class MemoryCurve(FoundRate[EveryRound]):
    """Both ends of ℙ[ c ≠ L ] for a memory, as formulas of the number of rounds n and of p."""

    @property
    def curve(self) -> RateCurve:
        """The same numbers for the circuit, with the program `matching`, which is one of these decoders.

        Raises:
            ValueError: If there is no theorem about the circuit alone, as for ``weights="near"``.
        """
        if self.by.curve.weights not in WEIGHTS:
            raise ValueError(f"there is no theorem about the circuit alone for {self.name}")
        return self.by.curve

    def at(
        self, p: float | Fraction | str | None = None, rounds: int | None = None
    ) -> tuple[Fraction, Fraction]:
        """Both ends at one p for so many rounds, as many as the distance if this is not given. They are calculated from the formulas."""
        if p is None:
            raise ValueError("the theorem is about every p, so this needs one")
        return self.by.curve.at(exact(p), rounds)

    def decoder(self, model: stim.DetectorErrorModel) -> CertifiedOneBasis:
        """One of these decoders: the program `matching` with these weights, for a circuit of the memory. For ``weights="near"`` it has those of PyMatching.

        ::

            circuit = Memory(3, 9).trial(unproved=True).circuit(noise=SD6(p="1/1000"))
            logical_error_rate(circuit, decoder=memory_curve(3).decoder)

        Raises:
            Unsupported: If this is not a circuit of this memory, or if the theorem is not about these weights.
        """
        if self.by.curve.weights in WEIGHTS:
            return CertifiedOneBasis(model, edges=_weighted(self.curve, model, self._check(model)))
        if not self.covers(model):
            raise Unsupported(f"the weights of PyMatching are not in the ranges of {self.name}")
        return CertifiedOneBasis(
            model, edges=[e for _, e in kinds(self.by.distance, model, self._check(model))]
        )

    def covers(self, model: stim.DetectorErrorModel) -> bool:
        """Whether the theorem is about the weights that PyMatching uses for this circuit of the memory. They are whole numbers, after its rounding.

        This is calculated for one circuit, and it is no proof. It is also only tested that PyMatching finds a lightest set.

        Raises:
            Unsupported: If this is not a circuit of this memory.
        """
        found = kinds(self.by.distance, model, self._check(model))
        return self.by.covers((kind, e.weight) for kind, e in found)

    def _check(self, model: stim.DetectorErrorModel) -> Callable[[int], int]:
        """From which check of the code each detector is."""
        first, all_ = self.by._first, self.by.distance**2 - 1
        end = model.num_detectors - (all_ - first)

        def check(v: int) -> int:
            return first + v - end if v >= end else (first + v) % all_

        return check


def memory_curve(
    distance: int,
    noise: Callable[..., Noise] | None = None,
    memory: Program | None = None,
    *,
    weights: str = "uneven",
    name: str = "",
) -> MemoryCurve:
    """Both ends of the error rate of a memory of the rotated surface code, in one theorem for every number of rounds and every p ≤ 1/1000.

    .. code-block:: python

        curve = memory_curve(3)
        print(curve.spec)                  # the theorem: both ends are formulas of n and p
        curve.at("1/10000", rounds=100)    # both ends as numbers
        curve.proof.check()                # Lean checks everything, in about two minutes

    The theorem is about every decoder that answers with a lightest set of edges, for whole numbers as weights. `MemoryCurve.decoder` is one of them.

    Args:
        distance: An odd number for which `scalerqec.certify.surface_memory` has a record.
        noise: The noise, `noises.SD6` if it is not given.
        memory: A program of `memory_program` with open numbers. If it is not given, ``memory_program(SurfaceRound, tick=False)``. Another one has to have the same errors.
        weights: ``"uneven"`` or ``"balanced"``, see `scalerqec.certify.surface_memory`. With ``"near"`` the theorem is about all weights in some
            ranges, for distance 3 and p ≤ 1/1000, and for distance 5 and p ≤ 1/10000. `MemoryCurve.covers` calculates whether those of PyMatching are in them.
        name: The name of the theorem.

    Raises:
        KeyError: If there are no numbers for this distance.
        ValueError: If the program has other time steps or other gates.
    """
    from ...logicalq.rounds import SurfaceRound, memory_program
    from .every_weight import EveryWeight, near

    form, curve = (
        (EveryWeight, near(distance))
        if weights == "near"
        # its ends with other errors are about the circuit only
        else (EveryRound, replace(surface_memory(distance, weights=weights), others=()))
    )
    of = form(
        name or f"SurfaceMemory_{distance}" + "_near" * (weights == "near"),
        memory or memory_program(SurfaceRound, tick=False),
        noise or shared.SD6,
        curve,
    )
    return MemoryCurve(
        [Way("EveryRound", f"three parts of the memory and three counts, {of.how}", of)], of.code
    )


def _between(weights: Iterable[tuple[str, int]], range_: Callable[[str], tuple[int, int]]) -> bool:
    """Whether there is one whole number ``a`` with which each weight is from ``a`` times the first number of its kind to ``a`` times the second one."""
    all_ = {(w, *range_(kind)) for kind, w in weights}
    least, most = max(-(-w // high) for w, _, high in all_), min(w // low for w, low, _ in all_)
    return max(least, 1) <= most


def _cut(
    name: str, of: str, sizes: list[int], says: Callable[[str], str], given: str = ""
) -> tuple[list[str], str]:
    """A list in pieces, so that Lean needs less memory: a theorem for each piece, and the proof about the whole list.

    Args:
        name: The theorems are `name0`, `name1` and so on.
        of: The list, for Lean.
        sizes: How long the pieces are. What is left is the last one.
        says: What is true for each entry of a list.
        given: What the theorems need as arguments.
    """
    out, rest = list[str](), f"({of})"
    for i, size in enumerate(sizes):
        out.append(f"theorem {name}{i} : {says(f'({rest}.take {size})')} := by decide +kernel")
        rest = f"({rest}.drop {size})"
    out.append(f"theorem {name}{len(sizes)} : {says(rest)} := by decide +kernel")
    one = [f"({name}{i} {given})" if given else f"{name}{i}" for i in range(len(out))]
    end = one[-1]
    for size, piece in zip(reversed(sizes), reversed(one[:-1]), strict=True):
        end = f"(all_next {size} {piece} {end})"
    return out, end


def _raised(n: int) -> str:
    return "" if n == 1 else str(n).translate(RAISED)


def _power(base: str, n: int) -> str:
    return base + _raised(n)


def _digits(x: Fraction) -> tuple[int, int, int]:
    """Digits, how many of them are behind the point, and a power of ten: 1.008·10⁵ is (1008, 3, 5)."""
    up = 0
    while x >= 10_000:
        x, up = x / 10, up + 1
    if up:
        while x >= 10:
            x, up = x / 10, up + 1
    places = 0
    while (x * 10**places).denominator != 1:
        places += 1
    return int(x * 10**places), places, up


def _short(x: Fraction) -> str:
    return "⟨{}, {}, {}⟩".format(*_digits(x))


def _shown(x: Fraction) -> str:
    digits, places, up = _digits(x)
    text = str(digits)
    if places:
        text = text.rjust(places + 1, "0")
        text = f"{text[:-places]}.{text[-places:]}"
    return f"{text}·{_power('10', up)}" if up else text


__all__: Sequence[str] = ["EveryRound", "MemoryCurve", "memory_curve"]
