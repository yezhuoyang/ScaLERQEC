"""What an experiment sees: the detectors and observables of a circuit with noise, and how likely they are.

The table comes from the engine: for every channel, the sets of outputs that its errors flip. Lean gets this table, the
lines of the circuit, and the text of the model. It walks through the circuit itself, compares, and proves that quantum
mechanics gives the outputs exactly the law of the table.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from functools import cached_property, reduce
from itertools import count, pairwise, product
from operator import xor
from typing import TYPE_CHECKING, NamedTuple

import stim

from ..language.expressions import Binary, Expression, Number
from ..language.shown import Shown, Text, listed, many
from ._lean import Proved
from ._noise_lean import CannotSay, row
from ._walk import operands

if TYPE_CHECKING:
    from ._noise_on import Line, NoisyCircuit

PARTS = {"X": "true, false", "Y": "true, true", "Z": "false, true"}
CONTROLLED = {"CX": "X.", "CY": "Y.", "CZ": "ZZ", "XCZ": ".X", "YCZ": ".Y"}
"""The Pauli operator that a result controls, for each side of the gate that may be the result."""
_AT_ONCE = 1000
"""So many rows of a table are one list in Lean."""


class Share(NamedTuple):
    """The probability `of`, divided equally into `parts`."""

    of: Expression
    parts: int = 1

    def __str__(self) -> str:
        return str(self.of if self.parts == 1 else Binary("/", (self.of, Number(self.parts))))


class Fault(NamedTuple):
    """One source of errors. At most one of its sets of outputs is flipped.

    Attributes:
        sets: The sets, each as a number, and their probabilities. Output ``i`` is in the set if the bit ``i`` is 1. The
            outputs are the reports of erasures, then the detectors, and then the observables.
        most: The largest probability that Stim allows for all of them together.
        place: The channel and its qubits.
        words: The error of each set, such as ``X``, if the source is a channel.
    """

    sets: tuple[tuple[int, Share], ...]
    most: tuple[int, int]
    place: str
    words: tuple[str, ...] = ()


def factor(of: stim.GateTarget | tuple[str, int]) -> str:
    """A Pauli operator on a qubit, in Lean."""
    letter, qubit = of if isinstance(of, tuple) else (of.pauli_type, of.value)
    return f"⟨{qubit}, {PARTS[letter]}⟩"


def note(of: str) -> list[str]:
    """What a note does, in Lean: a detector, an observable, or gates that a result controls."""
    (op,) = stim.Circuit(of)
    targets = op.targets_copy()
    if op.name in ("QUBIT_COORDS", "SHIFT_COORDS"):
        return []
    if op.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
        if not all(t.is_measurement_record_target for t in targets):
            raise CannotSay("an observable with Pauli operators")
        back = row([str(-t.value) for t in targets])
        if op.name == "DETECTOR":
            return [f".detector {back}"]
        return [f".observable {int(op.gate_args_copy()[0])} {back} []"]
    if op.name not in CONTROLLED:
        raise CannotSay(f"{op.name} for detectors")
    found = []
    for pair in op.target_groups():
        if any(t.is_sweep_bit_target for t in pair):
            raise CannotSay("sweep bits")
        results = [i for i, t in enumerate(pair) if t.is_measurement_record_target]
        if len(results) == 1:  # a result that is controlled by a result does not change
            k = results[0]
            at = CONTROLLED[op.name][k], pair[1 - k].value
            found.append(f".feedback {-pair[k].value} [{factor(at)}]")
    return found


def given(line: Line) -> list[str]:
    """What Lean has to be told about a line: all of a note, and the operators of ``MPP`` and ``SPP``."""
    if line.note:
        return note(line.note)
    if line.source or line.name.startswith("at "):
        return []
    if line.name not in ("MPP", "SPP", "SPP_DAG"):
        if "!" in line.targets:
            raise CannotSay("a result that is written the other way round, such as M !0")
        return []
    found = []
    for target in line.targets.split():
        (op,) = stim.Circuit(f"{line.name} {target}")
        (factors,) = op.target_groups()
        if len({t.value for t in factors}) < len(factors):
            raise CannotSay("a product with two operators on one qubit")
        inverted = sum(t.is_inverted_result_target for t in factors) % 2 == 1
        of = row([*map(factor, factors)])
        if line.name == "MPP":
            found.append(f".measure {str(inverted).lower()} {of}")
        elif inverted:
            raise CannotSay("a rotation by a product with a sign, such as SPP !X0*X1")
        else:
            found.append(f".spp {str(line.name == 'SPP_DAG').lower()} {of}")
    return found


def words(size: int) -> list[str]:
    """All words of so many letters, in the order of Stim."""
    return ["".join(w) for w in product("IXYZ", repeat=size)]


def channel(line: Line) -> tuple[list[tuple[str, Share]], tuple[int, int]]:
    """The operators that a line with noise can put on a group of qubits, and the largest probability for Stim."""
    source = line.source
    assert source
    if source.reports:  # these have no report
        return [(word, Share(rate)) for word, rate in source.words], (1, 1)
    if source.name == "E":
        return [(source.letters, Share(source.rates[0]))], (1, 1)
    if source.name.startswith("PAULI"):
        size = int(source.name[-1])
        return [*zip(words(size)[1:], map(Share, source.rates), strict=True)], (1, 1)
    if source.name.startswith("DEPOLARIZE"):
        size = int(source.name[-1])
        some = 4**size - 1
        rate = Share(source.rates[0], some)
        return [(w, rate) for w in words(size)[1:]], (some, some + 1)
    return [(source.name[0], Share(source.rates[0]))], (1, 1)


class Outcomes(Shown):
    """The detectors and observables of a circuit with the noise of a model.

    Args:
        of: The circuit with noise.
    """

    def __init__(self, of: NoisyCircuit) -> None:
        self.of = of
        self.why = of.why
        self.given: list[tuple[int, list[tuple[Line, list[str]]]]] = []
        if self.why:
            return
        try:
            for part in of.parts:
                self.given.append((part.times, [*self._lines(part.lines)]))
        except CannotSay as error:
            self.why = str(error)

    @staticmethod
    def _lines(lines: list[Line]) -> Iterator[tuple[Line, list[str]]]:
        for line in lines:
            says = given(line)
            if says or not line.note:
                yield line, says

    @property
    def spec(self) -> Text:
        """What is promised."""
        circuit, noise = self.of.without, self.of.noise.definition
        counts = {
            "report": self.of.reports,
            "detector": circuit.num_detectors,
            "observable": circuit.num_observables,
        }
        what = listed([many(k, name) for name, k in counts.items() if k]) or "no outputs"
        used = many(len(operands(circuit)), "qubit")
        rows = "a table" if self.why else many(len(self.rows), "row")
        return Text(f"{what} of a circuit on {used} ⊨ law = {rows} of {noise.signature}")

    @cached_property
    def rows(self) -> list[Fault]:
        """All sources of errors, in the order of the circuit. They are independent."""
        if self.why:
            return []
        return [*_rows(self)]

    @cached_property
    def random(self) -> tuple[str, ...]:
        """The outputs that are random without noise, such as ``D3``."""
        assert self.rows is not None  # the engine finds both
        return tuple(self._output(i) for i in self._random)

    _random: tuple[int, ...] = ()

    def _output(self, i: int) -> str:
        """The name of an output of the table."""
        reports, detectors = self.of.reports, self.of.without.num_detectors
        if i < reports:
            return f"R{i}"
        i -= reports
        return f"D{i}" if i < detectors else f"L{i - detectors}"

    @cached_property
    def proof(self) -> OutcomesProof:
        """The proof that this is what quantum mechanics predicts."""
        return OutcomesProof(self)

    @property
    def table(self) -> Text:
        """The rows. ``D0 D3 L0`` is a set of outputs that are flipped together. ``R2`` is a report.

        The numbers are those of the circuit without noise. ``R2`` is the third report. In `NoisyCircuit.circuit`, it is
        the third detector with the tag ``herald``.
        """

        def name(mask: int) -> str:
            on = [self._output(i) for i in range(mask.bit_length()) if mask >> i & 1]
            return " ".join(on) or "nothing"

        wide = max((len(r.place) for r in self.rows), default=0)
        out = []
        for r in self.rows:
            sums = Counter[tuple[int, str]]((v, str(p)) for v, p in r.sets)
            rates = dict.fromkeys(p for _, p in sums)
            parts = [
                f"{rate} each: "
                + ", ".join(
                    f"{name(v)}{f' (×{k})' * (k > 1)}" for (v, p), k in sums.items() if p == rate
                )
                if len(r.sets) > 1
                else f"{rate}: {name(r.sets[0][0])}"
                for rate in rates
            ]
            out.append(f"{r.place:{wide}}   {'; '.join(parts)}")
        return Text("\n".join(out))

    @property
    def review(self) -> Text:
        """What is proved, and what is not."""
        name, reports = self.of.noise.title, self.of.reports > 0
        together = "the reports, detectors and observables together" if reports else "them"
        out = [
            f"{self.spec}\n{self.proof.status}",
            "",
            "• Without noise, every detector and observable has one certain value"
            f"{', and there is no report' * reports}.",
            f"• With the noise {name}, quantum mechanics (Born's rule) gives {together} this law: every row picks at most one of "
            "its sets, with the probability that stands there, and no row knows of the others. An output differs from its "
            "value without noise if an odd number of the picked sets contain it.",
            f"• The rows follow from the rules of {name}: {self.of.proof.status}",
            f"• {name} itself: {self.of.noise.proof.status}",
            "",
            "That each detector and observable has a certain value without noise is proved. Which value it is, is taken from Stim.",
            *[
                "R0, R1, … are the reports, in the order of the circuit. In the circuit for Stim they are the detectors with the tag "
                "herald, in the same order. That Python writes them so is tested, and not proved."
            ]
            * reports,
            "All qubits start in the state 0. The definitions are in NoiseResults.lean: Model.Sees says what is proved.",
            "That a machine has this noise is an assumption. No proof is about that.",
        ]
        return Text("\n".join(out), prose=True)

    @property
    def text(self) -> str:
        """What is promised, and whether it is proved."""
        return f"{self.spec}\n{self.proof.status}"


def _rows(of: Outcomes) -> Iterator[Fault]:
    """The sources of errors, and what they flip, from the engine."""
    from .. import _engine

    lines = [line for times, some in of.given for _ in range(times) for line, _ in some]
    probe = stim.Circuit()

    def write(name: str, targets: str, tag: str = "") -> None:
        probe.append_from_stim_program_text(f"{name}{tag} {targets}")

    def ask(line: Line) -> None:
        """An error at every qubit of these groups, to see what it flips."""
        write("DEPOLARIZE1(0.1)", " ".join(str(q) for group in line.groups for q in group))

    for line in lines:
        if line.note:
            probe.append_from_stim_program_text(line.note)
        elif line.source:
            ask(line)
        elif line.inside:
            write(f"M{line.name[2:]}", line.targets)
            for inner in line.inside:
                ask(inner)
            write(line.name[1:], " ".join(str(q) for (q,) in line.groups))
        elif not line.name.startswith("at "):
            write(line.name, line.targets)
            if line.wrong and line.wrong.name == "uniform":
                ask(line)
    claims = _engine.sensitivities(str(probe))

    def masks(name: str) -> Iterator[int]:
        start, bits = claims[f"{name}_start"].tolist(), claims[f"{name}_bits"].tolist()
        for a, b in pairwise(start):
            yield sum(1 << i + reports for i in bits[a:b])

    reports = of.of.reports  # the first outputs
    report = count()
    x, z, results = masks("x"), masks("z"), masks("rec")
    of._random = tuple(sorted({i + reports for i in claims["coin_bits"].tolist()}))

    def faults(line: Line) -> Iterator[Fault]:
        found, most = channel(line)
        name = line.name
        for group in line.groups:
            single = [(next(x), next(z)) for _ in group]
            sets = [(flips(word, single), rate) for word, rate in found]
            if line.source and line.source.reports:
                own = 1 << next(report)
                rate = Share(line.source.rates[0], 4 ** len(group))
                sets = [(own ^ flips(word, single), rate) for word in words(len(group))] + sets
            letters = tuple(word for word, _ in found) if len(sets) == len(found) else ()
            yield Fault(tuple(sets), most, f"{name} {' '.join(map(str, group))}", letters)

    for line in lines:
        if line.source:
            yield from faults(line)
            continue
        if (
            line.note
            or line.name.startswith("at ")
            or not stim.gate_data(line.name).produces_measurements
        ):
            continue
        wrong = [next(results) for _ in line.groups]
        if line.wrong and line.wrong.name == "uniform":
            for group, own in zip(line.groups, wrong, strict=True):
                single = [(next(x), next(z)) for _ in group]
                rate = Share(line.wrong.rates[0], 2 * 4 ** len(group))
                right = [flips(word, single) for word in words(len(group))]
                sets = tuple((v, rate) for v in [*right, *(own ^ v for v in right)])
                yield Fault(sets, (1, 1), f"{line.name}[uniform] {' '.join(map(str, group))}")
            continue
        if line.wrong:
            products = line.targets.split() if line.name == "MPP" else [""] * len(wrong)
            for group, own, measured in zip(line.groups, wrong, products, strict=True):
                shown = measured.replace("!", "") or " ".join(map(str, group))
                yield Fault(
                    ((own, Share(line.wrong.rates[0])),), (1, 1), f"result of {line.name} {shown}"
                )
        for inner in line.inside:
            yield from faults(inner)


def flips(word: str, single: list[tuple[int, int]]) -> int:
    """What an operator flips, if an X and a Z on each of its qubits flip these sets."""
    parts = [(x * (p in "XY")) ^ (z * (p in "YZ")) for p, (x, z) in zip(word, single, strict=True)]
    return reduce(xor, parts, 0)


class OutcomesProof(Proved):
    """The proof that the outputs of a circuit have the law of a table."""

    theorems = 3

    def __init__(self, of: Outcomes) -> None:
        self.of = of

    @property
    def gap(self) -> str:
        """Why there is no proof, or ""."""
        if self.of.why:
            return f"Lean does not know yet what this means: {self.of.why}"
        if random := self.of.random:
            shown = random if len(random) < 5 else [*random[:3], f"{len(random) - 3} others"]
            return f"{listed(shown)} {'is' if len(random) == 1 else 'are'} random without noise"
        return self.of.of.proof.gap

    @cached_property
    def lean(self) -> Text:
        """What Lean checks: these lines, and nothing else."""
        own = self.of
        head, end = own.of.proof.with_notes([(n, [a for a, _ in x]) for n, x in own.given])
        write = own.of.proof.writer
        rates = dict.fromkeys(p for r in own.rows for _, p in r.sets)
        names = {rate: f"r{i}" for i, rate in enumerate(rates, 1)}

        def share(p: Share) -> str:
            of = write.rate(p.of)
            return of if p.parts == 1 else f".div {of} (.num {p.parts} 0)"

        rows = [f"⟨{row([f'({v}, {names[p]})' for v, p in r.sets])}, {r.most}⟩" for r in own.rows]
        tables = [("table", rows)]
        if len(rows) > _AT_ONCE:  # one list with all of them takes Lean too long
            tables = [
                (f"rows{k}", rows[i : i + _AT_ONCE])
                for k, i in enumerate(range(0, len(rows), _AT_ONCE))
            ]
        clean = [(n, [row(says) for line, says in x if not line.source]) for n, x in own.given]
        notes = ",\n  ".join(f"({times}, {row(says)})" for times, says in clean)
        n = own.of.without.num_qubits
        width = own.of.without.num_detectors + own.of.without.num_observables
        sizes = f"(w := {width}) (k := {own.of.reports})"
        parts = [
            "import LogicalQ.NoiseFast",
            head,
            "/-- For every line without the noise: detectors and observables, gates that results control, and the operators of products. -/",
            f"def given : List (List ScalerCore.Clifford.Op) := unrolled [\n  {notes}]",
            *(f"def {name} : Rate := {share(p)}" for p, name in names.items()),
            "/-- The sources of errors.  Each flips at most one of its sets of outputs. -/",
            *(
                f"def {name} : List Fault := [\n  {(',' + chr(10) + '  ').join(some)}]"
                for name, some in tables
            ),
            *(
                [f"def table : List Fault := {' ++ '.join(name for name, _ in tables)}"]
                * (len(tables) > 1)
            ),
            "",
            "/-- This is the table of the circuit. -/",
            f"theorem has_table : tableOf {n} given (unroll circuit) = some table := isTable_right {sizes} (by decide +kernel)",
            f"/-- Quantum mechanics gives the {'reports, ' * (own.of.reports > 0)}detectors and observables the law of this table. -/",
            f"theorem sees : model.Sees data resting {n} given (unroll circuit) table := fits.sees has_table",
            "",
            "#print axioms has_table",
            "#print axioms sees",
            end,
        ]
        return Text("\n".join(parts))

    @property
    def _numbers(self) -> str:
        return self.of.of.proof._numbers

    @property
    def text(self) -> str:
        """The table."""
        return f"{self.of}\n\n{self.of.table}".rstrip()


__all__ = ["Fault", "Outcomes", "OutcomesProof"]
