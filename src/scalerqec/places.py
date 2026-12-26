"""Where the faults of an experiment happen: every noise location of the circuit with its kind, its
qubits and its time.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import stim
from scipy import sparse

from . import _engine
from .QEC.layout import draw
from .rare.experiment import Experiment

SILENT = {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS", "MPAD"}


@dataclass(frozen=True)
class Fault:
    """An error at a place of the circuit, such as ZX on the qubits 3 and 12 after a CX gate in time
    step 17.
    """

    kind: str
    pauli: str  # empty if only the outcome of a measurement is wrong
    qubits: tuple[int, ...]
    tick: int
    round: int
    line: int  # of the circuit without loops, from 0
    text: str  # all this in words

    def __str__(self) -> str:
        return self.text


class Places:
    """The noise locations of a circuit.

    A fault that can happen there is an *origin*; faults with the same effect share a column of the
    fault table.

    Attributes:
        column, rate: The column of every origin, and how often it happens in a shot on average.
        kinds, kind: The names of all kinds of noise, and which of them every origin has.
        tick, round: When it happens.
        qubits: Where, as a matrix [origins, qubits] of ones.
        flips: What it flips, as a matrix [origins, detectors and then observables] of ones, also
            detectors that the decoder does not look at.
        unseen: How often every detector is flipped by faults that change nothing for the decoder,
            and have no column.
        coins: The detectors that are random in any case.
        roles: What every qubit does: "data", "X check", "Z check", "check", or "unused".
        steps: What happens in every time step, such as "CX".
        model: Whether this is no circuit but an error model. Then its detectors and observables
            take the place of qubits, and have the roles "detector" and "observable", and the kinds
            of noise are the tags of the errors, or how many detectors they flip.
    """

    def __init__(self, e: Experiment):
        self.circuit = circuit = stim.Circuit(e.text).flattened()
        text = str(circuit)
        whole, sites = _engine.compile_circuit(text, merge=False), _engine.sites(text)
        self.columns, self.number = len(e.rates), circuit.num_qubits
        of = _match(whole, e)
        chosen = np.flatnonzero(of >= 0)
        self.column, self.rate = of[chosen], whole.rate[chosen]
        if not np.allclose(
            np.bincount(self.column, self.rate, self.columns), e.rates, rtol=1e-4, atol=0
        ):
            raise RuntimeError(
                "the faults of the circuit do not add up to the fault table: this is a bug, please "
                "report it"
            )
        self.line, self.outcome, self.record = (
            np.asarray(sites[name])[chosen].astype(np.int64)
            for name in ("line", "outcome", "record")
        )
        self.line -= 1  # the engine counts from 1
        bits = whole.bits.astype(np.int64)
        flips = sparse.csr_array(
            (np.ones(len(bits), np.int64), bits, whole.start.astype(np.int64)),
            (len(of), whole.detectors + whole.observables),
        )
        self.flips = flips[chosen]
        self.unseen = (np.where(of < 0, whole.rate, 0.0) @ flips)[: whole.detectors]
        coins = np.unique(e.model.table.coin_bits.astype(np.int64))
        self.coins = coins[coins < whole.detectors]
        lines = sparse.csr_array(
            (
                np.ones(len(sites["qubit_bits"])),
                sites["qubit_bits"],
                sites["qubit_start"].astype(np.int64),
            ),
            (len(of), self.number),
        )
        self.qubits = lines[chosen]
        self.model = (
            not any(op.name not in SILENT | {"E", "M", "TICK"} for op in circuit)
            and circuit.num_measurements
            == circuit.num_qubits
            == circuit.num_detectors + circuit.num_observables
        )
        self._read()
        order = np.argsort(self.column, kind="stable")
        self._order, self._sums = order, np.cumsum(self.rate[order])
        self._begin = np.append(0.0, self._sums)[
            np.searchsorted(self.column[order], np.arange(self.columns))
        ]

    def _read(self) -> None:
        """The time, the roles of the qubits, and the kinds of noise.

        These follow from what happens to the same qubits in the same time step.
        """
        steps: list[list[tuple[int, stim.CircuitInstruction]]] = [[]]
        for number, op in enumerate(self.circuit):
            if op.name == "TICK":
                steps.append([])
            elif op.name not in SILENT:
                steps[-1].append((number, op))
        tick_of, kind_of = np.zeros(len(self.circuit), np.int64), {}
        measured, first, second = (Counter() for _ in range(3))
        # the qubits and the round of every measurement
        self.records: list[tuple[tuple[int, ...], int]] = []
        self.steps, rounds, now, early = [], [], 0, set()
        for tick, step in enumerate(steps):
            # what happens to every qubit
            busy: dict[int, list[tuple[int, str]]] = defaultdict(list)
            measures: list[tuple[int, ...]] = []
            for number, op in step:
                tick_of[number], data = tick, stim.gate_data(op.name)
                # perfect ends of an experiment are not part of the rounds
                if (
                    "ideal" in op.tag.split()
                    or data.is_noisy_gate
                    and not data.produces_measurements
                ):
                    self.records += [
                        (tuple(t.value for t in group), now) for group in op.target_groups()
                    ] * data.produces_measurements
                    continue
                name = (
                    op.name
                    if not data.produces_measurements and not data.is_reset
                    else "readout and reset"
                    if data.produces_measurements and data.is_reset
                    else "readout"
                    if data.produces_measurements
                    else "reset"
                )
                for group in op.target_groups():
                    on = tuple(
                        t.value
                        for t in group
                        if not (
                            t.is_combiner or t.is_measurement_record_target or t.is_sweep_bit_target
                        )
                    )
                    for i, q in enumerate(on):
                        busy[q].append((number, name))
                        if data.is_two_qubit_gate and not data.produces_measurements:
                            (second if i else first)[q] += 1
                    if data.produces_measurements:
                        measures.append(on)
            # a round begins when a qubit is used again after its readout
            now = max([now, *(measured[q] for q in busy)])
            for on in measures:
                self.records.append((on, now))
                if len(on) == 1:
                    measured[on[0]] += 1
                    early.add((on[0], tick))
            rounds.append(now)
            names = Counter(name for some in busy.values() for _, name in some)
            self.steps.append(
                " and ".join(name for name, _ in names.most_common(2)) if names else "idle"
            )
            readout = any("readout" in name for name in names)
            # then a noise model may have noise for all others on top of that of their gates, as
            # SI1000 does
            slow = readout or "reset" in names
            pairs: set[int] = set()  # qubits whose gate has had its two-qubit noise
            for number, op in step:
                data = stim.gate_data(op.name)
                if self.model and op.name == "E" and not op.tag:
                    seen = sum(t.value < self.circuit.num_detectors for t in op.targets_copy())
                    kind_of[number] = {None: f"{seen} detector{'s' * (seen != 1)}"}
                elif op.tag:
                    kind_of[number] = {None: op.tag}
                elif data.produces_measurements:
                    kind_of[number] = {None: "readout"}
                elif data.is_noisy_gate:
                    kinds, on = (
                        kind_of.setdefault(
                            number, {None: "idle during readout" if readout else "idle"}
                        ),
                        {t.value for t in op.targets_copy()},
                    )
                    # noise that also hits qubits without a gate is not the noise of a gate
                    waiting = slow and not data.is_two_qubit_gate and not on <= busy.keys()
                    for q in on & busy.keys():
                        before, after = (
                            [n for i, n in busy[q] if i < number],
                            [n for i, n in busy[q] if i > number],
                        )
                        name = (before or after)[-1 if before else 0]
                        if name in ("readout", "reset", "readout and reset") or not (
                            waiting or slow and not data.is_two_qubit_gate and q in pairs
                        ):
                            kinds[q] = {"readout and reset": "reset" if before else "readout"}.get(
                                name, name
                            )
                    if data.is_two_qubit_gate:
                        pairs |= on
        last = max((tick for _, tick in early), default=0)
        checks = {q for q, tick in early if tick < last or measured[q] > 1}
        used = {*np.flatnonzero(self.qubits.sum(axis=0)).tolist(), *measured, *first, *second}
        self.roles = [
            "unused"
            if q not in used
            else "data"
            if q not in checks
            else "X check"
            if first[q] and not second[q]
            else "Z check"
            if second[q] and not first[q]
            else "check"
            for q in range(self.number)
        ]
        if self.model:
            self.roles = ["detector"] * self.circuit.num_detectors + [
                "observable"
            ] * self.circuit.num_observables
        self.rounds = np.array(rounds)
        self.tick = tick_of[self.line]
        self.round = self.rounds[self.tick]
        ones = [
            self.qubits.indices[a] if b > a else -1
            for a, b in zip(self.qubits.indptr, self.qubits.indptr[1:])
        ]
        names = [kind_of[n].get(q, kind_of[n][None]) for n, q in zip(self.line.tolist(), ones)]
        self.kinds = sorted(set(names))
        index = {name: i for i, name in enumerate(self.kinds)}
        self.kind = np.array([index[name] for name in names], np.int64)

    def share(self, labels: np.ndarray, size: int) -> sparse.csr_array:
        """A matrix [columns, labels]: with which probability a fault of a column has this label, if
        the origins have the given ones.
        """
        return self._gather(self.rate, self.column, labels, size)

    @cached_property
    def by_qubit(self) -> sparse.csr_array:
        """The same for the qubits. Half of a fault on two qubits belongs to each of them."""
        return self.by_cell(np.zeros(len(self.rate), np.int64), 1)

    def by_cell(self, labels: np.ndarray, size: int) -> sparse.csr_array:
        """The same for pairs of a qubit and a label: the entry of (q, label) is q * size + label."""
        rows = np.repeat(np.arange(len(self.rate)), np.diff(self.qubits.indptr))
        each = self.rate[rows] / np.diff(self.qubits.indptr)[rows]
        return self._gather(
            each, self.column[rows], self.qubits.indices * size + labels[rows], self.number * size
        )

    def _gather(
        self, rate: np.ndarray, column: np.ndarray, label: np.ndarray, size: int
    ) -> sparse.csr_array:
        total = np.bincount(self.column, self.rate, self.columns)
        return sparse.csr_array(
            sparse.coo_array((rate / total[column], (column, label)), (self.columns, size))
        )

    def origin(self, events: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Where the faults have happened: the places with the same effect are equally good
        explanations, in proportion to their rates.
        """
        ends = np.append(self._begin[1:], self._sums[-1])
        at = self._begin[events] + rng.random(len(events)) * (ends - self._begin)[events]
        found = self._order[
            np.minimum(np.searchsorted(self._sums, at, side="right"), len(self._order) - 1)
        ]
        # rounding at the ends
        return np.where(
            self.column[found] == events,
            found,
            self._order[np.searchsorted(self.column[self._order], events)],
        )

    def undetected(self) -> tuple[tuple[Fault, ...], tuple[int, ...]] | None:
        """The smallest logical error that no detector notices: its faults, and the observables that
        it flips. Stim's search looks at all faults that flip at most two detectors. So for some
        codes a smaller one exists, and None means that this search finds nothing.
        """
        try:
            found = self.circuit.shortest_graphlike_error(ignore_ungraphlike_errors=True)
        # there is none, or the circuit has more observables than Stim can treat here
        except ValueError:
            return None
        faults, observables, size, detectors = (
            [],
            set[int](),
            np.diff(self.flips.indptr),
            len(self.unseen),
        )
        for error in found:
            flipped = [t.dem_target for t in error.dem_error_terms]
            observables ^= {t.val for t in flipped if t.is_logical_observable_id()}
            bits = [t.val + detectors * t.is_logical_observable_id() for t in flipped]
            same = np.flatnonzero(
                (size == len(bits)) & (self.flips[:, bits].sum(axis=1) == len(bits))
            )
            if not len(same):  # the post-selection or the decoder does not see this one
                return None
            likely = [
                self.fault(i)
                for i in same[np.argsort(-self.rate[same], kind="stable")][:50].tolist()
            ]
            # one error on one qubit is the clearest explanation
            faults.append(min(likely, key=lambda f: len(f.pauli.replace("I", ""))))
        return tuple(sorted(faults, key=lambda f: (f.tick, f.qubits))), tuple(sorted(observables))

    def fault(self, origin: int) -> Fault:
        """An origin in words."""
        qubits, outcome = (
            tuple(
                self.qubits.indices[
                    self.qubits.indptr[origin] : self.qubits.indptr[origin + 1]
                ].tolist()
            ),
            int(self.outcome[origin]),
        )
        op, pauli = self.circuit[int(self.line[origin])], ""
        if op.name in ("X_ERROR", "Y_ERROR", "Z_ERROR"):
            pauli = op.name[0]
        elif op.name in ("E", "ELSE_CORRELATED_ERROR"):
            qubits = tuple(t.value for t in op.targets_copy())
            pauli = "".join(t.pauli_type for t in op.targets_copy())
        elif op.name in ("DEPOLARIZE2", "PAULI_CHANNEL_2"):
            first = next(
                i for i, g in enumerate(op.target_groups()) if {t.value for t in g} == {*qubits}
            )
            qubits = tuple(t.value for t in op.target_groups()[first])
            pauli = "IXYZ"[outcome >> 2] + "IXYZ"[outcome & 3]
        elif self.record[origin] < 0 or op.name.startswith("HERALDED"):
            pauli = "IXYZ"[outcome & 3]
        kind, tick, time = (
            self.kinds[self.kind[origin]],
            int(self.tick[origin]),
            int(self.round[origin]),
        )
        text = (
            f"{kind} (round {time}, step {tick}): {pauli or 'wrong outcome'} on "
            f"qubit{'s' * (len(qubits) > 1)} {', '.join(map(str, qubits))}"
        )
        if self.model:
            text = "error on " + " ".join(
                f"D{q}" if q < self.circuit.num_detectors else f"L{q - self.circuit.num_detectors}"
                for q in qubits
            )
        return Fault(kind, pauli, qubits, tick, time, int(self.line[origin]), text)

    @cached_property
    def detectors(self) -> list[tuple[tuple[float, ...], tuple[int, ...], int]]:
        """The coordinates of every detector, the qubits whose readouts it compares, and the round
        of the last one.
        """
        given, found, done = self.circuit.get_detector_coordinates(), [], 0
        for op in self.circuit:
            if op.name == "DETECTOR":
                read = [
                    self.records[done + t.value]
                    for t in op.targets_copy()
                    if t.is_measurement_record_target
                ]
                found.append(
                    (
                        tuple(given[len(found)]),
                        tuple(sorted({q for on, _ in read for q in on})),
                        max((r for _, r in read), default=0),
                    )
                )
            else:
                done += op.num_measurements
        return found

    @cached_property
    def links(self) -> list[tuple[int, int]]:
        """The pairs of qubits between which there are gates."""
        gates = (
            op
            for op in self.circuit
            if (data := stim.gate_data(op.name)).is_two_qubit_gate and not data.is_noisy_gate
        )
        return sorted(
            {
                (min(a, b), max(a, b))
                for op in gates
                for a, b in (
                    [t.value for t in g]
                    for g in op.target_groups()
                    if all(t.is_qubit_target for t in g)
                )
            }
        )

    @cached_property
    def positions(self) -> np.ndarray:
        """Where to draw the qubits, [qubits, 2]: the coordinates in the circuit, or a drawing in
        which qubits that interact are close to each other. If only a few have no coordinates, they
        are in a row below the others.
        """
        given = {
            q: xy[:2]
            for q, xy in self.circuit.get_final_qubit_coordinates().items()
            if len(xy) >= 2
        }
        used = [q for q, role in enumerate(self.roles) if role != "unused"]
        lost = [q for q in used if q not in given]
        if 2 * len(lost) < len(used):
            left, below = min(x for x, _ in given.values()), max(y for _, y in given.values()) + 1
            given |= {q: [left + i, below] for i, q in enumerate(lost)}
            return np.array([given.get(q, (0.0, 0.0)) for q in range(self.number)], float)
        return draw(self.number, np.array(self.links, np.int64).reshape(-1, 2), used)


def _match(whole: _engine.FaultTable, e: Experiment) -> np.ndarray:
    """The column in the table of the experiment for every column of the unmerged one, or -1 if
    nobody sees this fault.
    """
    keep = np.append(e.sees, np.ones(e.model.num_observables, bool))
    known = {key: c for c, key in enumerate(_keys(e.table, keep))}
    return np.array([known.get(key, -1) for key in _keys(whole, keep)], np.int64)


def _keys(table: _engine.FaultTable, keep: np.ndarray) -> list[tuple[bytes, int]]:
    start, bits = table.start.astype(np.int64), table.bits.astype(np.uint32)
    seen = np.append(0, np.cumsum(keep[bits]))[start]
    text = bits[keep[bits]].tobytes()
    return [
        (text[4 * a : 4 * b], g)
        for a, b, g in zip(seen.tolist(), seen[1:].tolist(), table.group.tolist())
    ]
