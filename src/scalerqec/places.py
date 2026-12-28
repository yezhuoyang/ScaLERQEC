"""Where the faults of an experiment happen: every noise location of the circuit with its kind, its
qubits and its time.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache, cached_property
from typing import Any

import numpy as np
import stim
from scipy import sparse

from . import _engine
from .QEC.layout import draw, shelves
from .rare.experiment import Experiment

SILENT = {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS", "MPAD"}
REPORTED = {"HERALDED_ERASE": "erasure", "HERALDED_PAULI_CHANNEL_1": "reported error"}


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


def once(circuit: stim.Circuit) -> Iterator[stim.CircuitInstruction]:
    """The instructions of a circuit, those in a loop only once."""
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            yield from once(op.body_copy())
        else:
            yield op


def helper(circuit: stim.Circuit) -> int | None:
    """The qubit that a noise model has added for wrong outcomes, which no device has, or None.

    `EM3NoiseModel` writes a wrong outcome of a measurement of two qubits as an X error on one more
    qubit, the last one. Before each of these measurements it is reset, they contain it, and nothing
    else happens to it.
    """
    last, fresh, found = circuit.num_qubits - 1, False, False
    for op in once(circuit):
        targets = op.targets_copy()
        mine = [t for t in targets if t.value == last and not t.is_measurement_record_target]
        if not mine or op.name in SILENT - {"QUBIT_COORDS"}:
            continue
        if op.name == "R":  # Stim may have joined it with resets of other qubits
            fresh = True
        elif op.name == "MPP" and fresh and mine[0].is_z_target and len(op.target_groups()) == 1:
            fresh = False
        elif op.name == "E" and fresh and mine[0].is_x_target:
            found = True
        else:
            return None
    return last if found else None


def used_qubits(circuit: stim.Circuit) -> int:
    """How many qubits have a gate, a reset or a measurement: numbers that nothing uses, and the
    helper of a noise model, do not count.
    """
    found: set[int] = set()
    for op in once(circuit):
        data = stim.gate_data(op.name)
        if op.name not in SILENT | {"TICK"} and (
            data.produces_measurements or not data.is_noisy_gate
        ):
            found |= {
                t.value
                for t in op.targets_copy()
                if not (t.is_combiner or t.is_measurement_record_target or t.is_sweep_bit_target)
            }
    return len(found - {helper(circuit)})


def _checked(ops: list[stim.CircuitInstruction], checks: set[int]) -> dict[int, str]:
    """What each of these qubits measures: "X check" if it is a product of X operators of data qubits, "Z check", or "check".

    This walks from the last readout of a qubit back to where it was prepared, and keeps the operator that has this result. If
    no data qubit is in it, the readout before this one is tried, and one more.
    """
    now: dict[int, dict[int, str]] = {}  # for every qubit on the way: the letters of its operator
    at: dict[int, set[int]] = defaultdict(set)  # and the other way round
    found: dict[int, str] = {}
    tries: Counter[int] = Counter()

    def put(q: int, letters: dict[int, str]) -> None:
        for place, letter in letters.items():
            if letter == "_":
                now[q].pop(place, None)
                at[place].discard(q)
            else:
                now[q][place] = letter
                at[place].add(q)

    def done(q: int) -> None:
        some = {letter for place, letter in now[q].items() if place not in checks}
        tries[q] += 1
        if some or tries[q] == 3:
            found[q] = f"{min(some)} check" if some in ({"X"}, {"Z"}) else "check"
        put(q, dict.fromkeys([*now[q]], "_"))
        del now[q]

    for op in reversed(ops):
        if len(found) == len(checks):
            break
        data = stim.gate_data(op.name)
        if data.is_unitary:
            for group in op.target_groups():
                on = [t.value for t in group if t.is_qubit_target]
                for q in {*()}.union(*(at[place] for place in on)) if len(on) == len(group) else ():
                    letters = "".join(now[q].get(place, "_") for place in on)
                    put(q, dict(zip(on, _before(op.name, letters))))
        elif (data.produces_measurements or data.is_reset) and not data.is_two_qubit_gate:
            letter = op.name[-1] if op.name[-1] in "XY" else "Z"
            for t in reversed(op.targets_copy()) if op.name != "MPP" else ():
                if t.value in now:
                    done(t.value)
                elif data.is_reset:
                    for q in [*at[t.value]]:
                        put(q, {t.value: "_"})
                if data.produces_measurements and t.value in checks - found.keys():
                    now[t.value] = {}
                    put(t.value, {t.value: letter})
    for q in [*now]:
        done(q)
    return dict.fromkeys(checks, "check") | found


@cache
def _before(gate: str, letters: str) -> str:
    """The operator before a gate that is `letters` after it, without its sign."""
    circuit = stim.Circuit(f"{gate} {' '.join(map(str, range(len(letters))))}")
    return str(stim.PauliString(letters).before(circuit))[1:]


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
        circuit = stim.Circuit(e.text).flattened()
        whole, sites = _engine.compile_sites(str(circuit), shares=True)
        self.columns = len(e.rates)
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
        bits = whole.bits.astype(np.int64)
        flips = sparse.csr_array(
            (np.ones(len(bits), np.int64), bits, whole.start.astype(np.int64)),
            (len(of), whole.detectors + whole.observables),
        )
        self.flips = flips[chosen]
        self.unseen = (np.where(of < 0, whole.rate, 0.0) @ flips)[: whole.detectors]
        coins = np.unique(e.model.table.coin_bits.astype(np.int64))
        self.coins = coins[coins < whole.detectors]
        self._locate(circuit, sites, chosen)
        order = np.argsort(self.column, kind="stable")
        self._order, self._sums = order, np.cumsum(self.rate[order])
        self._begin = np.append(0.0, self._sums)[
            np.searchsorted(self.column[order], np.arange(self.columns))
        ]

    def _locate(self, circuit: stim.Circuit, sites: dict[str, np.ndarray], chosen: Any) -> None:
        """Finds the kind, the qubits and the time of the `chosen` ones of the sites."""
        self.circuit, self.number = circuit, circuit.num_qubits
        self.line, self.outcome, self.record = (
            np.asarray(sites[name])[chosen].astype(np.int64)
            for name in ("line", "outcome", "record")
        )
        self.line -= 1  # the engine counts from 1
        lines = sparse.csr_array(
            (
                np.ones(len(sites["qubit_bits"])),
                sites["qubit_bits"],
                sites["qubit_start"].astype(np.int64),
            ),
            (len(sites["line"]), self.number),
        )
        self.qubits = lines[chosen]
        self.model = (
            not any(op.name not in SILENT | {"E", "M", "TICK"} for op in circuit)
            and circuit.num_measurements
            == circuit.num_qubits
            == circuit.num_detectors + circuit.num_observables
        )
        self._without(helper(circuit))
        self._read()

    def _without(self, extra: int | None) -> None:
        """Gives the faults of measurements of two qubits, which a noise model has written with a
        helper, to these two qubits.

        `_pairs` has the two qubits for the lines with this noise.
        """
        self._extra, self._pairs, begin = extra, dict[int, tuple[int, ...]](), 0
        if extra is None:
            return
        for number, op in enumerate(self.circuit):
            on = [t.value for t in op.targets_copy() if not t.is_combiner]
            if op.name == "R" and extra in on:
                begin = number
            elif op.name == "MPP" and extra in on:
                pair = tuple(q for q in on if q != extra)
                self._pairs |= dict.fromkeys(range(begin + 1, number), pair)
        old = self.qubits
        where = [
            [*self._pairs.get(line, old.indices[a:b])]
            for line, a, b in zip(self.line.tolist(), old.indptr, old.indptr[1:])
        ]
        flat = np.array([q for some in where for q in some], np.int64)
        self.qubits = sparse.csr_array(
            (np.ones(len(flat)), flat, np.append(0, np.cumsum([*map(len, where)]))), old.shape
        )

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
        tick_of = np.zeros(len(self.circuit), np.int64)
        # for every line with noise: the kinds on single qubits, and that of all others (None)
        kind_of: dict[int, dict[int | None, str]] = {}
        measured: Counter[int] = Counter()  # how often
        joined: set[int] = set()  # the qubits of gates with two qubits
        # the qubits and the round of every measurement
        self.records: list[tuple[tuple[int, ...], int]] = []
        self.steps: list[str] = []
        rounds: list[int] = []
        read: dict[int, list[int]] = defaultdict(list)  # when a qubit is read out
        now = 0
        for tick, step in enumerate(steps):
            # what happens to every qubit
            busy: dict[int, list[tuple[int, str]]] = defaultdict(list)
            measures: list[tuple[tuple[int, ...], bool]] = []  # and whether it is a readout
            for number, op in step:
                tick_of[number], data = tick, stim.gate_data(op.name)
                # perfect ends of an experiment are not part of the rounds, and a report of an error is no readout
                if (
                    "ideal" in op.tag.split()
                    or op.name in REPORTED
                    or data.is_noisy_gate
                    and not data.produces_measurements
                ):
                    measures += [
                        (tuple(t.value for t in group), False) for group in op.target_groups()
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
                            t.is_combiner
                            or t.is_measurement_record_target
                            or t.is_sweep_bit_target
                            or t.value == self._extra
                        )
                    )
                    for q in on:
                        busy[q].append((number, name))
                    if data.is_two_qubit_gate and not data.produces_measurements:
                        joined |= {*on}
                    if data.produces_measurements:
                        measures.append((on, True))
                        # a product of one factor is a check of a data qubit, not a readout
                        if len(on) == 1 and op.name != "MPP":
                            read[on[0]].append(tick)
            # a round begins when a qubit is used again after its readout
            now = max([now, *(measured[q] for q in busy)])
            for on, readout in measures:
                self.records.append((on, now))
                if readout and len(on) == 1:
                    measured[on[0]] += 1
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
                    kind_of[number] = {None: f"noise on {seen or 'no'} detector{'s' * (seen > 1)}"}
                elif op.tag:
                    kind_of[number] = {None: op.tag}
                elif op.name in REPORTED:
                    kind_of[number] = {None: REPORTED[op.name]}
                elif data.produces_measurements or number in self._pairs:
                    kind_of[number] = {None: "readout"}
                elif data.is_noisy_gate:
                    kinds = kind_of.setdefault(
                        number, {None: "idle during readout" if readout else "idle"}
                    )
                    hit = {t.value for t in op.targets_copy()}
                    # noise that also hits qubits without a gate is not the noise of a gate
                    waiting = slow and not data.is_two_qubit_gate and not hit <= busy.keys()
                    for q in hit & busy.keys():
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
                        pairs |= hit
        last = max((max(ticks) for ticks in read.values()), default=0)
        checks = {q for q, ticks in read.items() if len(ticks) > 1 or ticks[0] < last}
        used = {*np.flatnonzero(self.qubits.sum(axis=0)).tolist(), *measured, *joined}
        types = _checked([op for step in steps for _, op in step], checks)
        self.roles = [
            "unused" if q not in used else types.get(q, "data") for q in range(self.number)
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
        kinds_of = [kind_of[n].get(q, kind_of[n][None]) for n, q in zip(self.line.tolist(), ones)]
        self.kinds = sorted(set(kinds_of))
        index = {name: i for i, name in enumerate(self.kinds)}
        self.kind = np.array([index[name] for name in kinds_of], np.int64)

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

    def fault(self, origin: int, when: str = "") -> Fault:
        """An origin in words. `when` says when it happens, instead of the round and the step."""
        qubits, outcome = (
            tuple(
                self.qubits.indices[
                    self.qubits.indptr[origin] : self.qubits.indptr[origin + 1]
                ].tolist()
            ),
            int(self.outcome[origin]),
        )
        op, pauli, wrong = self.circuit[int(self.line[origin])], "", False
        if op.name in ("X_ERROR", "Y_ERROR", "Z_ERROR"):
            pauli = op.name[0]
        elif int(self.line[origin]) in self._pairs:
            qubits = self._pairs[int(self.line[origin])]
            letters = {t.value: t.pauli_type for t in op.targets_copy()}
            wrong = letters.pop(self._extra, None) is not None
            pauli = "".join(letters.get(q, "I") for q in qubits) if letters else ""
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
            f"{kind} ({when or f'round {time}, step {tick}'}): {pauli or 'wrong outcome'}"
            f"{' and a wrong outcome' if pauli and wrong else ''} on qubit{'s' * (len(qubits) > 1)} {', '.join(map(str, qubits))}"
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
        found: list[tuple[tuple[float, ...], tuple[int, ...], int]] = []
        given, done = self.circuit.get_detector_coordinates(), 0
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
        """The pairs of qubits between which there are gates, or which are measured together."""
        found: set[tuple[int, int]] = set()
        for op in self.circuit:
            data = stim.gate_data(op.name)
            if (
                data.is_noisy_gate
                and not data.produces_measurements
                or not (
                    data.is_two_qubit_gate or op.name == "MPP" and "ideal" not in op.tag.split()
                )
            ):
                continue
            for group in op.target_groups():
                on = [t.value for t in group if not t.is_combiner and t.value != self._extra]
                if len(on) == 2 and not any(t.is_measurement_record_target for t in group):
                    found.add((min(on), max(on)))
        return sorted(found)

    @cached_property
    def pairs(self) -> tuple[list[tuple[int, int]], np.ndarray]:
        """The pairs of qubits that share noise, such as that of the gates between them, and the
        number of the pair of every origin, or the number of pairs if it is not on two qubits.
        """
        two = np.flatnonzero(np.diff(self.qubits.indptr) == 2)
        at = self.qubits.indptr[two]
        ends = np.sort(np.stack([self.qubits.indices[at], self.qubits.indices[at + 1]], 1), axis=1)
        found, which = np.unique(ends, axis=0, return_inverse=True)
        labels = np.full(len(self.rate), len(found))
        labels[two] = which.ravel()
        return [(a, b) for a, b in found.tolist()], labels

    @cached_property
    def positions(self) -> np.ndarray:
        """Where to draw the qubits, [qubits, 2]: the coordinates in the circuit, or a drawing in
        which qubits that interact are close to each other. If only a few have no coordinates, they
        are in a row below the others.

        Detectors of an error model that are at the same place at different times are drawn side by
        side, see `layers`.
        """
        given = self._placed[0]
        used = [q for q, role in enumerate(self.roles) if role != "unused"]
        lost = [q for q in used if q not in given]
        if 2 * len(lost) < len(used):
            left, below = min(x for x, _ in given.values()), max(y for _, y in given.values()) + 1
            given |= {q: (left + i, below) for i, q in enumerate(lost)}
            return np.array([given.get(q, (0.0, 0.0)) for q in range(self.number)], float)
        return draw(self.number, np.array(self.links, np.int64).reshape(-1, 2), used)

    @property
    def layers(self) -> list[tuple[str, list[int]]]:
        """The parts of the drawing of an error model, if some of its detectors have the same x and
        y: what the detectors of a part have as further coordinates, and their numbers.
        """
        return self._placed[1]

    @cached_property
    def _placed(self) -> tuple[dict[int, tuple[float, float]], list[tuple[str, list[int]]]]:
        """Where the coordinates in the circuit put the qubits, and the layers."""
        known = {
            q: xy for q, xy in self.circuit.get_final_qubit_coordinates().items() if len(xy) >= 2
        }
        plane = {q: (xy[0], xy[1]) for q, xy in known.items()}
        if not self.model or len(set(plane.values())) == len(plane):
            return plane, []
        parts: dict[tuple[float, ...], list[int]] = defaultdict(list)
        for q, xy in known.items():
            parts[tuple(xy[2:])].append(q)
        (left, top), (wide, tall) = (
            what([*plane.values()], axis=0).tolist() for what in (np.min, np.ptp)
        )
        corners = shelves([(wide, tall)] * len(parts), max(1.0, 0.25 * max(wide, tall)))
        layers = []
        for (x, y), (more, some) in zip(corners, sorted(parts.items())):
            layers.append((f"({', '.join(['x', 'y', *(f'{t:g}' for t in more)])})", some))
            plane |= {q: (plane[q][0] - left + x, plane[q][1] - top + y) for q in some}
        return plane, layers


def _match(whole: _engine.FaultTable, e: Experiment) -> np.ndarray:
    """The column in the table of the experiment for every share of one, or -1 if nobody sees this
    fault.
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
