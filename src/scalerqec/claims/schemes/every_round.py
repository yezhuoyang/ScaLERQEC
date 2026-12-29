"""One theorem for a memory of one distance: every number of rounds n, every p up to a limit, and every decoder that answers with a lightest set of edges.

`scalerqec.certify.surface_memory` has both ends of this rate for a circuit. Here they are about the program in LogicalQ, with its noise, its code and its decoders,
all in one file. The program is only a value: another round of checks can stand here if its circuit has the same errors, and Lean compares the two.

Lean looks at three parts of the memory, its start, a round and its end, and at the numbers in the ends. So the work does not grow with n or with p.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from typing import Any

import stim

from ...certified import CertifiedOneBasis
from ...certify._curves import WEIGHTS, RateCurve, _reach, _weighted, surface_memory
from ...language.reader import RAISED
from ...logicalq import Code, Noise, Program, Trial
from ...logicalq import noises as shared
from ...logicalq._noise_lean import bare, written
from ...logicalq._noise_on import Line, NoisyCircuit
from .form import MEMORY, EveryP
from .found import FoundRate, Way, exact

SMALL = 5
"""Lean checks the file for a larger distance in parts."""
MIDDLE = 7
"""For a larger distance the parts are smaller, so that each of them needs less memory."""
PIECE = 4
"""So many checks of the code are in one computation of Lean."""
STEPS = 5
"""The time steps of a round: four with gates, and one with the measurements."""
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
    def large(self) -> bool:
        """Whether Lean checks the file in parts."""
        return self.distance > SMALL

    # What people read

    @property
    def what(self) -> str:
        """What both ends are about."""
        return "ℙ[ c ≠ L ]"

    @property
    def decoders(self) -> str:
        """The decoders that it is about, in words."""
        return f"every decoder that answers with a lightest set of edges: {WEIGHTS[self.curve.weights].says}"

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
        return [
            f"L, s, e ← {self.memory.definition.name}({self.distance}, {n(0)})(0)",
            f"  q : {self._code_name}, one logical qubit, prepared with Z̄(q) = 1",
            f"  (−1)^s[r, i] ≔ S[i](q), measured in round r | r ∈ {{0..{n(1)}}}, i ∈ {{0..{all_ - 1}}}",
            "  (−1)^L ≔ Z̄(q), measured at the end",
            f"  (−1)^e[i] ≔ (−1)^s[{n(1)}, i + {m}] · S[i + {m}](q), measured at the end | {some}",
            f"{self._model.name}(p)",
            f"d ≔ s[0, i] | {those}, s[r, i] ⊕ s[r + 1, i] | r ∈ {{0..{n(2)}}}, {those}, e[i] | {some}",
        ]

    @property
    def spec(self) -> str:
        """The theorem as people read it. Lean writes the same lines, and compares them."""
        w = WEIGHTS[self.curve.weights]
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
                f"  it weighs {w.across} from a level to the next one, {w.level} in a level, {w.time} in time, and {w.side} if it flips one bit alone",
                "  a check on the columns l − 1 and l of the qubits has the level l",
            ]
        )

    # What Lean reads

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
        return "(∀ k, (Stated.every.stored.at_ k).HoldsForLightest (Stated.every.graph k) ∧ Stated.every.EdgesAre k)"

    @cached_property
    def lean(self) -> str:
        """The program, the noise and the theorem for Lean."""
        memory = re.sub(r"^(set_option|import) .*\n", "", self._memory, flags=re.MULTILINE).strip()
        needs = dict.fromkeys(re.findall(r"^import .*$", self._memory, re.MULTILINE))
        noise = self._model
        lines = [
            *needs,
            "import LogicalQ.NoiseText",
            "import LogicalQ.BridgeQuick",
            "import LogicalQ.BridgeEdges",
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
            f"  weights := LerProof.Memory.{c.weights}",
            f"  order := {self._order}",
            "  ends := {",
            f"    distance := {d}, top := ({c.limit.numerator}, {c.limit.denominator}), coefficients := [{', '.join(map(_short, c.coefficients))}],",
            f"    leaving := [{', '.join(map(_short, c.leaving))}], short := {c.short},",
            f"    sets := ({first}, {less}), window := {c.window}, four := {c.four}, ten := {c.ten}, first := {_short(c.first)}, second := {_short(c.second)} }}",
            "-- This is the theorem, and for 3 and 4 rounds it is what the assertion says about itself.",
            f"#guard every.said = [\n  {text}]",
            "#guard every.programs (.num 3) = every.linesAt 2 && every.programs (.num 4) = every.linesAt 3",
            "",
            "/-- The qubits and the results in the circuit of the theorem -/",
            f"def qubits : List ℕ := {self._cells}",
            f"def results : List ℕ := {[self._cells[q] for q in results]}",
            "",
        ]

    def _apart(self, part: str) -> list[str]:
        """The line at which a further part begins, for a large distance."""
        return [f"-- part {part}"] if self.distance > MIDDLE else []

    @property
    def _counts(self) -> list[str]:
        """The numbers in both ends."""
        c = self.curve
        of = WEIGHTS[c.weights]
        return [
            "-- part Counts",
            "/-- **The numbers in both ends** -/",
            f"theorem counts : every.Counts {_reach(c.reach, of)} {of.spare} :=",
            "  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩",
            "",
        ]

    @property
    def _computed(self) -> list[str]:
        """What the three parts do, and what the decoder gets."""
        five, six = (", ".join(["by decide +kernel"] * k) for k in (5, 6))
        return [
            "-- part Fits",
            "/-- **What the three parts do**, and what the decoder gets from them -/",
            "theorem isIn : every.stored.runs_ = true := by decide +kernel",
            *self._apart("Fits"),
            "theorem fits : every.stored.Fits every.stored.found where",
            "  inputs := onlyBit_right (by decide +kernel)",
            *(f"  {x} := {_KNOWN.get(x, 'by decide +kernel')}" for x in _FITS.split()),
            *self._apart("Fits"),
            f"theorem gets : every.stored.Gets every.stored.found := ⟨{five}⟩",
            *self._apart("Fits"),
            f"theorem runs : every.stored.Runs every.stored.found := ⟨{six}⟩",
            "",
        ]

    @property
    def _calm(self) -> list[str]:
        """Without errors nothing is flipped."""
        many = -(-self._first // PIECE)
        end, rest, out = "(by decide +kernel)", "checks", []
        for i in range(many):
            if i and i % 3 == 0:
                out += self._apart("Calm")
            out.append(
                f"theorem calm{i} : ((({rest}).take {PIECE}).all fun x => every.stored.laps.quick x.1 x.2) = true := by decide +kernel"
            )
            rest = f"({rest}).drop {PIECE}"
        for i in reversed(range(many)):
            end = f"(all_next {PIECE} calm{i} {end})"
        return [
            "-- part Calm",
            "/-- The results of each check in a round and at the end -/",
            "def reading : ReadsAs := every.stored.found.reading every.stored.first every.stored.more",
            "def checks : List (ℕ × List ℕ) := reading.cs.zip reading.ds",
            *out,
            "/-- **Without errors all bits of the decoder are 0**, for every number of rounds. -/",
            f"theorem calm : every.stored.Calm every.stored.found := ⟨by decide +kernel, Laps.quick_all {end}, by decide +kernel⟩",
            "",
        ]

    def _same(self, name: str, at: int) -> list[str]:
        """This part of the program has the errors of the circuit, one time step after the other."""
        steps, n = [], 0
        part = "LastRound" if name == "last" else "Round"
        for line in self._laps[at]:
            if line.name == "TICK":
                steps.append(n)
                n = 0
            elif line.source or line.name == "CX":
                n += len(line.groups)
        size = f"every.stored.found.{'c' if name == 'last' else 'b'}.size"
        own, other = (
            f"every.stored.laps.{name}.asOps Every.terms 15",
            f"Surface.{name} {self.distance}",
        )
        about = (
            f"Same qubits.length {size} (Same.named qubits) (Same.named results) ({own}) ({other})"
        )
        end, out = f"(Same.of_meets {name}{STEPS - 1})", []
        for i, k in enumerate(steps[:-1]):
            if i:
                out += self._apart(part)
            out.append(
                f"theorem {name}{i} : Same.meets qubits results {size} (({own}).take {k}) (({other}).take {k}) = true := by decide +kernel"
            )
            own, other = f"({own}).drop {k}", f"({other}).drop {k}"
        out += self._apart(part)
        out.append(
            f"theorem {name}{STEPS - 1} : Same.meets qubits results {size} ({own}) ({other}) = true := by decide +kernel"
        )
        for i, k in reversed([*enumerate(steps[:-1])]):
            end = f"(Same.next {k} {k} (Same.of_meets {name}{i}) {end})"
        what = "The last round" if name == "last" else "A round"
        return [
            f"-- part {part}",
            *out,
            f"/-- **{what} of the program has the errors of the circuit.** -/",
            f"theorem {name}Same : {about} := {end}",
            "",
        ]

    @property
    def _links(self) -> list[str]:
        return [
            "-- part Links",
            "/-- **The program with its noise is the circuit that the numbers are about.** -/",
            "theorem links : every.Links qubits results where",
            "  fits := fits",
            "  gets := gets",
            "  runs := runs",
            "  calm := calm",
            "  turns := by decide +kernel",
            "  same := ⟨Same.of_meets (by decide +kernel), roundSame, lastSame, by decide +kernel, by decide +kernel⟩",
            "  can := by decide +kernel",
            "  tick := by decide +kernel",
            "  noise := by decide +kernel",
            "  lets := rfl",
            "/-- The levels are what the text says. -/",
            "theorem levels : every.Levels Checked.Round.code1 = true := by decide +kernel",
            "/-- **The theorem**, for every `k`: the assertion about `k + 1` rounds holds, and the edges of the graph are what single errors flip. -/",
            f"theorem {self.name} : ∀ k, (every.stored.at_ k).HoldsForLightest (every.graph k) ∧ every.EdgesAre k := fun k =>",
            "  ⟨every.holds counts links LogicalQ.Checked.begins LogicalQ.Checked.keeps LogicalQ.Checked.ends (by decide +kernel) k, every.edges_are counts links k⟩",
            f"#print axioms {self.name}",
        ]


class MemoryCurve(FoundRate[EveryRound]):
    """Both ends of ℙ[ c ≠ L ] for a memory, as formulas of the number of rounds n and of p."""

    @property
    def curve(self) -> RateCurve:
        """The same numbers for the circuit, with the program `matching`, which is one of these decoders."""
        return self.by.curve

    def at(
        self, p: float | Fraction | str | None = None, rounds: int | None = None
    ) -> tuple[Fraction, Fraction]:
        """Both ends at one p for so many rounds, as many as the distance if this is not given. They are calculated from the formulas."""
        if p is None:
            raise ValueError("the theorem is about every p, so this needs one")
        return self.curve.at(exact(p), rounds)

    def decoder(self, model: stim.DetectorErrorModel) -> CertifiedOneBasis:
        """One of these decoders: the program `matching` with these weights, for a circuit of the memory.

        ::

            circuit = Memory(3, 9).trial(unproved=True).circuit(noise=SD6(p="1/1000"))
            logical_error_rate(circuit, decoder=memory_curve(3).decoder)

        Raises:
            Unsupported: If this is not a circuit of this memory.
        """
        first, all_ = self.by._first, self.by.distance**2 - 1
        end = model.num_detectors - (all_ - first)

        def check(v: int) -> int:
            return first + v - end if v >= end else (first + v) % all_

        return CertifiedOneBasis(model, edges=_weighted(self.curve, model, check))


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
        weights: ``"uneven"`` or ``"balanced"``, see `scalerqec.certify.surface_memory`.
        name: The name of the theorem.

    Raises:
        KeyError: If there are no numbers for this distance.
        ValueError: If the program has other time steps or other gates.
    """
    from ...logicalq.rounds import SurfaceRound, memory_program

    of = EveryRound(
        name or f"SurfaceMemory_{distance}",
        memory or memory_program(SurfaceRound, tick=False),
        noise or shared.SD6,
        surface_memory(distance, weights=weights),
    )
    return MemoryCurve(
        [Way("EveryRound", f"three parts of the memory and three counts, {of.how}", of)], of.code
    )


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
