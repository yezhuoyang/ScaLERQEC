"""Codes that are made of parity measurements: Floquet codes and subsystem codes.

::

    from scalerqec import EM3NoiseModel, codes, logical_error_rate

    code = codes.honeycomb_code(8, 12)                          # on a torus
    print(logical_error_rate(code.memory(24), noise=EM3NoiseModel(0.005), seconds=10))

Such a code has no fixed set of checks. It is a sequence of layers of small measurements, such as
X0*X1 and Z1*Z2, that is repeated. Measurements of different layers need not commute. Some products
of them are stabilizers that every layer respects, and comparing such a product with its earlier
value detects errors. The logical operators change with every layer.

A :class:`MeasurementCode` takes the layers and finds the rest: which sets of outcomes have a
certain sum, which operators are logical, and which outcomes belong to them. The method is the one
of Gottesman and Knill, with a list of outcomes for every operator that is known. A measurement
destroys the operators that anticommute with it. If its operator was known already, its outcome is
certain, and this is a detector. To get detectors that are local, this is done in small cells, one
by one. Stim counts the certain outcomes of every circuit, so nothing is overlooked.
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from functools import cached_property
from itertools import combinations, count
from numbers import Integral, Real
from typing import Any, NamedTuple

import stim

from .._drawn import Drawn
from ..sampling import clifford_circuit
from .tracking import BITS, Known, Span, clash, split

__all__ = ["MeasurementCode", "floquet_code", "honeycomb_code", "planar_honeycomb_code"]

Pauli = tuple[tuple[int, str], ...]  # ((0, "X"), (5, "Z")): the qubits in rising order
Extraction = str | Callable[[int, list[Pauli]], str]
LARGEST_CELL = 60  # qubits: cells that are found without help


class MeasurementCode(Drawn):
    """A code that is given by layers of measurements.

    Args:
        layers: The layers of one period, in their order. A layer is a list of Pauli products, each
            written like "X0*X1" or {0: "X", 1: "X"}. In one layer every qubit is measured at most
            once.
        cells: Sets of qubits. Detectors compare measurements inside one cell. By default, the cells
            are what the measurements of any two layers connect: in the honeycomb code, these are
            the hexagons. If they miss detectors, as in many subsystem codes, all qubits together
            are one more cell. For a large code of this kind it is faster to give the qubits of
            every stabilizer.
        coordinates: The positions of the qubits, with as many numbers for each. They only mark
            the qubits and detectors: a detector is in the middle of its cell.
        around: For a torus: the lengths after which the coordinates begin again. Then a cell that
            goes around the edge has its middle near the edge, too.

    Attributes:
        n, k: The numbers of data qubits and of logical qubits.
        stabilizers: The Pauli products inside the cells that all layers respect, written like
            "X0*X1*X3*X4".

    Raises:
        ValueError: If a layer is empty or measures a qubit twice, if a cell has a qubit that is
            never measured, or if an argument cannot be read.
    """

    def __init__(
        self,
        layers: Sequence[Iterable[Any]],
        cells: Iterable[Iterable[int]] | None = None,
        coordinates: Mapping[int, Sequence[float]] | None = None,
        *,
        around: Sequence[float] | None = None,
    ) -> None:
        if not _lists(layers):
            raise ValueError(
                'the layers are lists of Pauli products, such as [["X0*X1"], ["Z0*Z1"]], not '
                f"{layers!r}"
            )
        self.layers = [[_pauli(m) for m in layer] for layer in layers]
        if not self.layers or not all(self.layers):
            raise ValueError("a code needs at least one layer, and every layer a measurement")
        for number, layer in enumerate(self.layers):
            qubits = [q for m in layer for q, _ in m]
            if len(set(qubits)) < len(qubits):
                raise ValueError(f"layer {number} measures a qubit twice")
        self.qubits = sorted({q for layer in self.layers for m in layer for q, _ in m})
        self.coordinates = _positions(coordinates)
        size = len(next(iter(self.coordinates.values()), ()))
        self.around = None if around is None else next(iter(_positions({0: around}, size).values()))
        if cells is not None and not (
            _lists(cells) and all(isinstance(q, Integral) for cell in cells for q in cell)
        ):
            raise ValueError(
                f"the cells are lists of qubits, such as [[0, 1, 2, 3]], not {cells!r}"
            )
        self._place = {q: i for i, q in enumerate(self.qubits)}
        self.cells = (
            self._connected() if cells is None else [frozenset(int(q) for q in c) for c in cells]
        )
        extra = {q for cell in self.cells for q in cell} - {*self.qubits}
        if extra:
            raise ValueError(f"qubit {min(extra)} of a cell is never measured")
        for layer in self.layers:  # every measurement belongs to a cell
            for m in layer:
                mine = frozenset(q for q, _ in m)
                if not any(mine <= cell for cell in self.cells):
                    self.cells.append(mine)
        self._settle()

    @property
    def n(self) -> int:
        """The number of data qubits."""
        return len(self.qubits)

    @property
    def told(self) -> list[list[Pauli]]:
        """What the measurements tell after each layer, whatever the state was: a generating set of Pauli products.

        With them, the qubits are a stabilizer code until the next layer.
        """
        return [[self._from_bits(g) for g in span.basis()] for span in self._told]

    def __repr__(self) -> str:
        sizes = ", ".join(str(len(layer)) for layer in self.layers)
        return (
            f"<code with n = {self.n}, k = {self.k}, {len(self.layers)} layers of {sizes} "
            f"measurements, {len(self.stabilizers)} stabilizers>"
        )

    def memory(
        self,
        steps: int,
        basis: str | Mapping[int, str] | None = None,
        *,
        final: str | Mapping[int, str] | None = None,
        extraction: Extraction = "direct",
        ideal: str = "",
    ) -> stim.Circuit:
        """A memory experiment without noise.

        All data qubits are prepared, ``steps`` layers are measured, and all data qubits are
        measured. The observables are all logical operators whose value is known at the beginning
        and at the end.

        Args:
            steps: The number of layers. After the last one the first one follows again.
            basis: "X", "Y" or "Z", the state in which the data qubits begin, or a dictionary with
                the basis of every qubit. By default every qubit begins in the basis in which the
                last layer of a period measures it, as if this layer had been before. Another basis
                can work, but often lowers the distance.
            final: The basis of the last measurement. By default the one of the last layer that is
                measured, or, if this does not read all logical operators, the one of "X", "Y" and
                "Z" that reads the most.
            extraction: How a layer is measured. "direct" uses measurements of Pauli products, in
                one time step. "ancilla" uses an ancilla for each product: reset, one gate for each
                qubit, measurement. Or a function of the number of the layer (from 0) and of its
                measurements that returns the text of a Stim circuit without its last TICK. It may
                measure in any way, but in the order of the list.
            ideal: "start", "end" or "start end": the preparation or the last measurement gets no
                noise.
        """
        if not isinstance(steps, Integral) or isinstance(steps, bool) or steps < 1:
            raise ValueError(f"steps must be a positive integer, not {steps!r}")
        if not isinstance(ideal, str) or not {*ideal.split()} <= {"start", "end"}:
            raise ValueError(f'ideal must be "", "start", "end" or "start end", not {ideal!r}')
        if not callable(extraction) and extraction not in _EXTRACTIONS:
            raise ValueError(
                f'extraction must be "direct", "ancilla" or a function, not {extraction!r}'
            )
        measure = (
            extraction if callable(extraction) else _EXTRACTIONS[extraction](max(self.qubits) + 1)
        )
        start = self._bases(basis, -1)
        history = _History(self, int(steps), start, self._bases(final, steps - 1))
        observables = history.solution[1]
        if len(observables) < self.k and (final is None or not observables):
            for x in "XYZ":
                other = _History(self, int(steps), start, self._bases(x, 0))
                found = other.solution[1]
                if final is not None and found:
                    raise ValueError(
                        "no logical operator is known both at the beginning and at the end of "
                        f'these {steps} steps: final="{x}" works'
                    )
                if len(found) > len(observables):
                    history, observables = other, found
        if not observables:
            raise ValueError(
                "no logical operator is known both at the beginning and at the end of these "
                f"{steps} steps: choose another basis"
            )
        lines = [
            f"QUBIT_COORDS({', '.join(f'{x:g}' for x in self.coordinates[q])}) {q}"
            for q in self.qubits
            if q in self.coordinates
        ]
        lines += _single("R", history.events[0], "[ideal]" if "start" in ideal.split() else "") + [
            "TICK"
        ]
        detectors, observables = history.solution
        for t in range(1, history.end + 1):
            if t < history.end:
                text, outcomes = measure(t - 1, history.events[t]), len(history.events[t])
                if callable(extraction) and _outcomes(text) != outcomes:
                    raise ValueError(
                        "extraction must return the text of a circuit with one outcome for each of "
                        f"the {outcomes} measurements of the layer, not {text!r}"
                    )
                lines.append(text)
            else:
                lines += _single(
                    "M", history.events[t], "[ideal]" if "end" in ideal.split() else ""
                )
            done = history.first[t + 1]
            for cell, records, _ in detectors[t]:
                lines.append(
                    f"DETECTOR({self._where(cell, t)}) "
                    f"{' '.join(f'rec[{r - done}]' for r in sorted(records))}"
                )
            lines += ["TICK"] * (t < history.end)
        total = history.first[-1]
        for i, records in enumerate(observables):
            lines.append(
                f"OBSERVABLE_INCLUDE({i}) {' '.join(f'rec[{r - total}]' for r in sorted(records))}"
            )
        return clifford_circuit("\n".join(lines), "MeasurementCode.memory")

    def _bases(self, basis: str | Mapping[int, str] | None, layer: int) -> list[Pauli]:
        if basis is None:
            measured = {q: x for m in self.layers[layer % len(self.layers)] for q, x in m}
            basis = {q: measured.get(q, "Z") for q in self.qubits}
        chosen: list[Pauli] = []
        for q in self.qubits:
            x = basis.get(q) if isinstance(basis, Mapping) else basis
            if x is None or x not in BITS:
                raise ValueError(
                    f'the basis of a qubit must be "X", "Y" or "Z", not {x!r} (qubit {q})'
                )
            chosen.append(((q, x),))
        return chosen

    def _where(self, cell: Iterable[int], t: int) -> str:
        """The coordinates of a detector: the middle of its cell, and the time."""
        places = [self.coordinates[q] for q in sorted(cell) if q in self.coordinates]
        middle = [sum(x) / len(places) for x in zip(*places)] or [min(cell), 0]
        if self.around and places:
            # relative to the first qubit, on the shortest way around the torus
            steps = [
                [x - first - size * round((x - first) / size) for x in column]
                for column, first, size in zip(zip(*places), places[0], self.around)
            ]
            middle = [
                (first + sum(step) / len(step)) % size
                for step, first, size in zip(steps, places[0], self.around)
            ]
        return ", ".join(f"{x:g}" for x in middle) + f", {t}"

    def _bits(self, pauli: Pauli) -> int:
        """Two bits for every qubit."""
        return sum(BITS[x] << (2 * self._place[q]) for q, x in pauli)

    def _from_bits(self, bits: int) -> Pauli:
        names = {b: x for x, b in BITS.items()}
        found = []
        while bits:
            i = (bits.bit_length() - 1) // 2
            found.append((self.qubits[i], names[bits >> (2 * i)]))
            bits &= (1 << (2 * i)) - 1
        return tuple(reversed(found))

    def _connected(self) -> list[frozenset[int]]:
        """The qubits that the measurements of two layers connect."""
        kinds = list(dict.fromkeys(tuple(sorted(layer)) for layer in self.layers))
        cells: dict[frozenset[int], None] = {}
        for pair in combinations(kinds, 2) if len(kinds) > 1 else [kinds]:
            parent: dict[int, int] = {}

            def root(q: int, parent: dict[int, int] = parent) -> int:
                while parent.setdefault(q, q) != q:
                    q = parent[q]
                return q

            for layer in pair:
                for m in layer:
                    for q, _ in m:
                        parent[root(q)] = root(m[0][0])
            parts = defaultdict(set)
            for q in list(parent):
                parts[root(q)].add(q)
            cells.update(dict.fromkeys(map(frozenset, parts.values())))
        largest = max(map(len, cells))
        if largest > LARGEST_CELL:
            raise ValueError(
                f"two layers connect {largest} qubits: give the cells, such as the qubits of every "
                "stabilizer"
            )
        return list(cells)

    def _settle(self) -> None:
        """Follow the measurements from a state of which nothing is known, until a period adds
        nothing. This gives k, the stabilizers, and the operators that the measurements tell,
        whatever the state was. Anything else that is known comes from the preparation and says
        something about the logical qubits.
        """
        known: list[int] = []
        rank, self.settled, self._once, total = -1, 1, 0, 0
        measurements = [[self._bits(m) for m in layer] for layer in self.layers]
        while rank < len(known):
            rank, self.settled, told, certain = (
                len(known),
                self.settled + 1,
                [],
                [0] * len(self.layers),
            )
            for t, layer in enumerate(measurements):
                for m in layer:
                    broken = [i for i, g in enumerate(known) if clash(g, m)]
                    if broken:
                        first = known[broken[0]]
                        for i in broken[1:]:
                            known[i] ^= first
                        known[broken[0]] = m
                    elif Span(known).add(m):
                        known.append(m)
                    else:
                        certain[t] += 1
                told.append(Span(known))
            total += sum(certain)
        self.k = self.n - len(known)
        self._told = told  # after each layer, many periods later
        history = _History(self, self.settled * len(self.layers), [], [])
        found: dict[int, None] = {}
        for cell in self.cells:
            found.update(
                dict.fromkeys(
                    self._respected(
                        [x.operator for x in history.follow(cell, history.end - 1)[1]], measurements
                    )
                )
            )
        span = Span(found)
        found.update(dict.fromkeys(g for g in self._respected(known, measurements) if span.add(g)))
        self.stabilizers = [_text(self._from_bits(g)) for g in found]
        ranks = history.detectors()[1]
        # the cells miss detectors
        if sum(ranks[t] for t in range(history.end - len(self.layers), history.end)) < sum(certain):
            self.cells.append(frozenset(self.qubits))
            history.cells = self.cells
            ranks = history.detectors()[1]
        # How many sums are certain only once: the products of all faces of a closed surface. They
        # are no detectors, see `logicals`.
        self._once = total + sum(certain) - sum(ranks.values())

    @staticmethod
    def _respected(operators: list[int], measurements: list[list[int]]) -> list[int]:
        """The products of the operators that commute with all measurements."""
        everything = list(dict.fromkeys(m for layer in measurements for m in layer))
        span, out = Span(), []
        for number, g in enumerate(operators):
            syndrome = sum(
                1 << i
                for i, m in enumerate(everything)
                if g & (m << 1 | m >> 1 | m) and clash(g, m)
            )
            rest, used = span.reduce(syndrome)
            span.add(syndrome)
            if rest == 0:
                for i in range(number):
                    if used >> i & 1:
                        g ^= operators[i]
                out.append(g)
        return out


class _Certain(NamedTuple):
    """Outcomes inside a cell with a certain sum."""

    cell: frozenset[int]
    records: frozenset[int]
    age: int


class _History:
    """The layers of one experiment, with the preparation (0) and the last measurement (`end`) as
    layers of single qubits.
    """

    def __init__(
        self, code: MeasurementCode, steps: int, start: list[Pauli], final: list[Pauli]
    ) -> None:
        self.code, self.end, self.period, self.cells = (
            code,
            steps + 1,
            len(code.layers),
            list(code.cells),
        )
        self.events = [start, *(code.layers[t % self.period] for t in range(steps)), final]
        # the number of the first record of every layer: the preparation has none
        self.first = [0, 0]
        for layer in self.events[1:]:
            self.first.append(self.first[-1] + len(layer))
        self.whole = sum(map(len, code.layers))  # outcomes in a period
        # which measurements a qubit has in a layer
        self.touch: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(self.period)]
        for found, layer in zip(self.touch, code.layers):
            for i, m in enumerate(layer):
                for q, _ in m:
                    found[q].append(i)
        self.ends = [{m[0][0]: [i] for i, m in enumerate(layer)} for layer in (start, final)]
        self.helpers: dict[int, Any] = {}

    def near(self, t: int, qubits: Iterable[int]) -> list[int]:
        """The measurements of layer t on some of these qubits."""
        where = (
            self.ends[0]
            if t == 0
            else self.ends[1]
            if t == self.end
            else self.touch[(t - 1) % self.period]
        )
        return sorted({i for q in qubits for i in where.get(q, ())})

    def clashes(self, t: int, pauli: Pauli) -> list[int]:
        """The measurements of layer t that anticommute with an operator."""
        return [
            i for i in self.near(t, (q for q, _ in pauli)) if _anticommute(self.events[t][i], pauli)
        ]

    def follow(
        self, cell: frozenset[int], stop: int
    ) -> tuple[list[tuple[int, int, frozenset[int]]], list[Known]]:
        """What the measurements inside a cell tell, up to the layer `stop`: the sets of outcomes
        that have a certain sum, each with the layer that completes it and its age, and the
        operators that are known in the end.

        Old outcomes are given up first, so that a detector compares a measurement with the last one
        before it.
        """
        found: list[tuple[int, int, frozenset[int]]] = []
        known: list[Known] = []
        # a period ago: what was known, and what the last layers had told
        earlier: (
            tuple[list[tuple[int, frozenset[int], int]], list[tuple[int, int, frozenset[int]]]]
            | None
        ) = None
        t = 0
        while t <= stop:
            if t == self.end:
                known = self.ordinary(known, t - 1)
            for i in self.near(t, cell):
                m = self.events[t][i]
                bits = self.code._bits(m)
                inside = all(q in cell for q, _ in m)
                now = Known(bits, frozenset([self.first[t] + i] if t else []), t)
                broken = [n for n, x in enumerate(known) if clash(x.operator, bits)]
                if broken:
                    pivot = known[max(broken, key=lambda n: known[n].age)]
                    known = [
                        Known(x.operator ^ pivot.operator, x.records ^ pivot.records, x.age)
                        if n in broken
                        else x
                        for n, x in enumerate(known)
                        if x is not pivot
                    ]
                elif inside:
                    rest, used = Span(x.operator for x in known).reduce(bits)
                    # certain. From now on, this outcome replaces the oldest one that it depends on
                    if rest == 0:
                        parts = [n for n in range(len(known)) if used >> n & 1]
                        records = now.records
                        for n in parts:
                            records = records ^ known[n].records
                        oldest = min(parts, key=lambda n: known[n].age)
                        if records:
                            found.append((t, known[oldest].age, records))
                        known.pop(oldest)
                if inside:
                    known.append(now)
            t += 1
            # after whole periods: if nothing has changed but the time, the rest is a copy
            if t % self.period == 1 and t > 1:
                base = self.first[t]
                state = [
                    (x.operator, frozenset(r - base for r in x.records), x.age - t) for x in known
                ]
                new = [
                    (when - t, age - t, frozenset(r - base for r in records))
                    for when, age, records in found
                    if when >= t - self.period
                ]
                if earlier is not None and earlier == (state, new):
                    copies = (min(stop, self.end - 1) + 1 - t) // self.period
                    for n in range(1, copies + 1):
                        then, more = t + n * self.period, base + n * self.whole
                        found += [
                            (when + then, age + then, frozenset(r + more for r in records))
                            for when, age, records in new
                        ]
                    known = [
                        Known(
                            x.operator,
                            frozenset(r + copies * self.whole for r in x.records),
                            x.age + copies * self.period,
                        )
                        for x in known
                    ]
                    t += copies * self.period
                    earlier = None
                else:
                    earlier = state, new
        return found, known

    def ordinary(self, known: list[Known], t: int) -> list[Known]:
        """The products of operators that are known after layer t and say nothing about the logical
        qubits.

        Let T be what the measurements alone tell. An operator that commutes with T but is not in it
        is logical, and is left out. One that does not commute with T is known from the preparation,
        and the next layers would destroy it.
        """
        told = self.code._told[(t - 1) % len(self.code.layers)]
        if not any(told.reduce(x.operator)[0] for x in known):
            return known
        basis = told.basis()
        # old ones are multiplied by fresh ones, not the other way
        fresh = sorted(known, key=lambda x: -x.age)
        temporary, lasting = split(
            fresh, lambda x: sum(1 << i for i, g in enumerate(basis) if clash(g, x))
        )
        return temporary + split(lasting, lambda x: told.reduce(x)[0])[1]

    @cached_property
    def solution(self) -> tuple[dict[int, list[_Certain]], list[frozenset[int]]]:
        """The detectors of every layer, and the observables.

        Stim counts how many outcomes are certain. If the cells miss some at the beginning or at the
        end, the whole code is one more cell.
        """
        for more in [], [frozenset(self.code.qubits)]:
            self.cells += more
            detectors, ranks = self.detectors()
            observables = self.logicals()
            # in a short experiment they may still be products of local ones
            if self.end <= self.code.settled * self.period:
                span = Span(
                    sum(1 << r for r in x.records) for layer in detectors.values() for x in layer
                )
                observables = [x for x in observables if span.add(sum(1 << r for r in x))]
            missing = self._certain() - sum(ranks.values()) - len(observables) - self.code._once
            if missing <= 0:
                return detectors, observables
        warnings.warn(
            f"{missing} certain sums of outcomes are neither detectors nor observables of this "
            "circuit",
            RuntimeWarning,
            stacklevel=4,
        )
        return detectors, observables

    def _certain(self) -> int:
        """The number of independent sums of outcomes that are certain."""
        layers = [
            *_single("R", self.events[0], ""),
            *map(_direct(0), count(), self.events[1:-1]),
            *_single("M", self.events[-1], ""),
        ]
        return stim.Circuit("\n".join(layers)).count_determined_measurements()

    def detectors(self) -> tuple[dict[int, list[_Certain]], dict[int, int]]:
        """For every layer: outcomes in a cell that have a certain sum, and how many of these sets
        are independent.

        There is a choice, because the sum of two such sets is another one, and cells overlap.
        Matching needs every outcome in few sets. So a set is replaced by its sum with another one,
        as long as it gets smaller. The other one must not be older: the sum of all sets of one cell
        is small too, but it compares the end with the beginning. A set that is a sum of others is
        left out. But on a closed surface, a sum of more than two is kept: this is how its faces
        depend. A cell of all qubits is there only for what the others miss. So it comes last, and
        all sums are left out.
        """
        whole = frozenset(self.code.qubits)
        found: dict[int, dict[frozenset[int], tuple[int, frozenset[int]]]] = defaultdict(dict)
        for cell in self.cells:
            for t, age, records in self.follow(cell, self.end)[0]:
                if records not in found[t] or age > found[t][records][0]:
                    found[t][records] = age, cell
        out: dict[int, list[_Certain]] = defaultdict(list)
        at: dict[int, list[_Certain]] = defaultdict(list)  # by outcome
        ranks: dict[int, int] = {}
        repeats = 0
        for t in range(1, self.end + 1):
            base = self.first[t]
            now = {
                (age - t, cell, frozenset(r - base for r in records))
                for records, (age, cell) in found[t].items()
            }
            if t > self.period:
                before = self.first[t - self.period]
                same = now == {
                    (age - t + self.period, cell, frozenset(r - before for r in x))
                    for x, (age, cell) in found[t - self.period].items()
                }
                repeats = repeats + 1 if same and t < self.end else 0
            if repeats > 2 * self.period:  # so the choice is the one of a period ago
                kept = [
                    _Certain(
                        x.cell, frozenset(r + self.whole for r in x.records), x.age + self.period
                    )
                    for x in out[t - self.period]
                ]
                ranks[t] = ranks[t - self.period]
            else:
                order = sorted(
                    found[t],
                    key=lambda x: (found[t][x][1] == whole, -found[t][x][0], len(x), sorted(x)),
                )
                kept, ranks[t] = self._choose(
                    [_Certain(found[t][x][1], x, found[t][x][0]) for x in order], at, base
                )
            out[t] = sorted(kept, key=lambda x: (sorted(x.cell), sorted(x.records)))
            for x in kept:
                for r in x.records:
                    at[r].append(x)
        return out, ranks

    def _choose(
        self, new: list[_Certain], at: Mapping[int, list[_Certain]], base: int
    ) -> tuple[list[_Certain], int]:
        """Those of the new sets that are kept, and their rank.

        `base` is the first outcome of their layer.

        The sets of earlier layers say everything about older outcomes. So a set is a sum of others
        if its outcomes of this layer are.
        """

        def newest(records: Iterable[int]) -> int:
            return sum(1 << (r - base) for r in records if r >= base)

        kept: list[_Certain] = []
        span = Span()
        for cell, records, age in new:
            while records:
                others = [x for r in records for x in at.get(r, ())] + [
                    x for x in kept if x.records & records
                ]
                best = min(
                    (records ^ x.records for x in others if x.age >= age), key=len, default=records
                )
                if len(best) >= len(records):
                    break
                records = best
            if not records:
                continue
            rest, used = span.reduce(newest(records))
            if rest or (self.code._once and used.bit_count() > 2 and len(cell) < self.code.n):
                span.add(newest(records))
                kept.append(_Certain(cell, records, age))
        return kept, len(span.pivots)

    def logicals(self) -> list[frozenset[int]]:
        """The outcomes whose sum is a logical operator that is known at the beginning and at the
        end.

        For a set of measurements, let P_j be the product of its operators in the layers up to j. If
        P_j commutes with all measurements of layer j + 1, for every j, then the sum of the outcomes
        tells the last P_j. After `settled` periods, what is known by this rule but is not told by
        the measurements alone must be logical. The sets of measurements that tell it are found in a
        long experiment, cut or continued to the length of this one, and completed by the last
        measurement of the data qubits.

        On a closed surface, one more thing is certain: the product of all stabilizers, or of all of
        one kind, is the identity. No detector sees whether the outcomes obey this, and few faults
        can break it. A logical operator times such a product would be a bad observable. Every
        measurement matters for the product, but a logical operator can go around any single qubit.
        So the cells of one qubit are left out, if the same number of logical operators remains.
        """
        everywhere = self._logicals(None)
        around = self._logicals(self.code.qubits[0])
        return around if len(around) == len(everywhere) else everywhere

    def _logicals(self, avoid: int | None) -> list[frozenset[int]]:
        self.helpers.clear()
        code, begin = self.code, self.code.settled * self.period
        long = self if self.end > begin else _History(code, begin, self.events[0], self.events[-1])
        columns, chosen, offset = [], [], [0]
        for t in range(begin + 1):
            offset.append(offset[-1] + len(long.events[t]))
        for t in range(begin + 1):
            for i, m in enumerate(long.events[t]):
                if all(q != avoid for q, _ in m):
                    later = ((u, c) for u in range(t + 1, begin + 1) for c in long.clashes(u, m))
                    columns.append(sum(1 << (offset[u] + c) for u, c in later))
                    chosen.append((t, i))
        span, logicals, trivial = Span(), [], Span(code._told[-1].basis())
        for number, column in enumerate(columns):
            rest, used = span.reduce(column)
            span.add(column)
            if rest == 0:
                parts = [x for n, x in enumerate(chosen) if (used ^ (1 << number)) >> n & 1]
                if trivial.add(self._product(long.events[t][i] for t, i in parts)):
                    parts = [(t, i) for t, i in parts if t < self.end]
                    records = frozenset(self.first[t] + i for t, i in parts if t)
                    logicals.append(
                        Known(self._product(self.events[t][i] for t, i in parts), records, 0)
                    )
        for t in range(min(begin, self.end - 1) + 1, self.end + 1):
            logicals = self._advance(logicals, t, avoid)
        where = {m[0][0]: self.first[self.end] + i for i, m in enumerate(self.events[self.end])}
        return [x.records ^ {where[q] for q, _ in code._from_bits(x.operator)} for x in logicals]

    def _product(self, measurements: Iterable[Pauli]) -> int:
        operator = 0
        for m in measurements:
            operator ^= self.code._bits(m)
        return operator

    def _advance(self, logicals: list[Known], t: int, avoid: int | None) -> list[Known]:
        """Multiply the operators with others that are known, and with each other if needed, so that
        they commute with layer t. Those for which this is impossible are lost.
        """
        place = t % self.period if t < self.end else -1
        if place not in self.helpers:
            local = t < self.end and len(self.cells) == len(self.code.cells)
            mine = (
                self._undisturbed(t)
                if local
                else [
                    x
                    for cell in self.cells
                    if avoid not in cell
                    for x in self.ordinary(self.follow(cell, t - 1)[1], t - 1)
                ]
            )
            mine = [
                x
                for x in mine
                if avoid is None or all(q != avoid for q, _ in self.code._from_bits(x.operator))
            ]
            self.helpers[place] = (
                mine,
                Span(self._syndrome(x.operator, t) for x in mine),
                self.first[t],
            )
        helpers, span, then = self.helpers[place]
        left, out, broken = Span(), [], []
        for operator, records, _ in logicals:
            rest, used = span.reduce(self._syndrome(operator, t))
            for i, x in enumerate(helpers):
                if used >> i & 1:
                    operator ^= x.operator
                    records = records ^ {r + self.first[t] - then for r in x.records}
            if rest == 0:
                out.append(Known(operator, records, t))
                continue
            again, others = left.reduce(rest)
            left.add(rest)
            broken.append((operator, records))
            if again == 0:
                for n in range(len(broken) - 1):
                    if others >> n & 1:
                        operator, records = operator ^ broken[n][0], records ^ broken[n][1]
                out.append(Known(operator, records, t))
        return out

    def _syndrome(self, operator: int, t: int) -> int:
        return sum(1 << c for c in self.clashes(t, self.code._from_bits(operator)))

    def _undisturbed(self, t: int) -> list[Known]:
        """The measurements of the last period before layer t with an outcome that still holds."""
        return [
            Known(self.code._bits(m), frozenset([self.first[j] + i]), j)
            for j in range(t - 1, max(0, t - 1 - self.period), -1)
            for i, m in enumerate(self.events[j])
            if not any(self.clashes(later, m) for later in range(j + 1, t))
        ]


def _pauli(text: Any) -> Pauli:
    """Read "X0*Y5" or {0: "X", 5: "Y"}."""
    if isinstance(text, str):
        pairs = [(part[1:], part[:1]) for part in text.replace(" ", "").split("*")]
    else:
        pairs = [*text.items()] if isinstance(text, Mapping) else [*text] if _lists([text]) else []
    if _lists(pairs) and all(
        len(pair) == 2 and str(pair[0]).isdecimal() and str(pair[1]) in BITS for pair in pairs
    ):
        found = {int(q): str(x) for q, x in pairs}
        if len(found) == len(pairs) > 0:
            return tuple(sorted(found.items()))
    raise ValueError(f'a Pauli product looks like "X0*Z5", with every qubit once, not {text!r}')


def _lists(given: Any) -> bool:
    """Whether this is a list of lists, or of other collections."""
    return isinstance(given, Collection) and all(
        isinstance(some, Collection) and not isinstance(some, str) for some in given
    )


def _positions(given: Any, size: int | None = None) -> dict[int, tuple[float, ...]]:
    """The coordinates of the qubits as numbers, if each has as many."""
    if given is None:
        return {}
    if isinstance(given, Mapping) and _lists(given.values()):
        found = {q: tuple(place) for q, place in given.items()}
        sizes = {len(place) for place in found.values()} | ({size} if size is not None else set())
        if len(sizes) < 2 and all(isinstance(x, Real) for place in found.values() for x in place):
            return found
    raise ValueError(
        "coordinates are a dictionary with as many numbers for each qubit, such as {0: (0, 1)}, "
        f"and `around` has a length for each of these numbers, not {given!r}"
    )


def _outcomes(text: Any) -> int:
    return clifford_circuit(text, "extraction").num_measurements if isinstance(text, str) else -1


def _text(pauli: Pauli) -> str:
    return "*".join(f"{x}{q}" for q, x in pauli)


def _anticommute(a: Pauli, b: Pauli) -> bool:
    other = dict(b)
    return sum(other.get(q, x) != x for q, x in a) % 2 == 1


def _single(name: str, layer: list[Pauli], tag: str) -> list[str]:
    """Preparations or measurements of single qubits, one instruction for each run of equal bases,
    so that the order stays.
    """
    lines: list[str] = []
    last = ""
    for ((q, x),) in layer:
        if x != last:
            lines.append(f"{name}{x if x != 'Z' else ''}{tag}")
        lines[-1] += f" {q}"
        last = x
    return lines


def _direct(_: int) -> Callable[[int, list[Pauli]], str]:
    return lambda t, layer: "MPP " + " ".join(map(_text, layer))


def _with_ancillas(first: int) -> Callable[[int, list[Pauli]], str]:
    def measure(t: int, layer: list[Pauli]) -> str:
        ancillas = " ".join(str(first + i) for i in range(len(layer)))
        lines = [f"RX {ancillas}"]
        for step in range(max(map(len, layer))):
            lines.append("TICK")
            lines += [
                f"C{m[step][1]} {first + i} {m[step][0]}"
                for i, m in enumerate(layer)
                if step < len(m)
            ]
        return "\n".join([*lines, "TICK", f"MX {ancillas}"])

    return measure


_EXTRACTIONS = {"direct": _direct, "ancilla": _with_ancillas}


def floquet_code(
    faces: Sequence[Sequence[int]],
    colours: Sequence[int],
    coordinates: Mapping[int, Sequence[float]] | None = None,
    *,
    around: Sequence[float] | None = None,
) -> MeasurementCode:
    """The Floquet code of Hastings and Haah on any surface that is tiled by faces of three colours.

    The qubits are the corners. Three faces meet at each of them, one of every colour, and so do
    three edges. An edge has the colour of the two faces that it connects. Layer 0, 1 and 2 measures
    the pairs on the edges of colour 0, 1 and 2 as XX, YY and ZZ. The stabilizers are the faces.
    Hyperbolic tilings give codes with many logical qubits (arXiv:2308.03750).

    Args:
        faces: The corners of every face, in their order around it.
        colours: The colour 0, 1 or 2 of every face. Faces that share an edge have different ones.
        coordinates: As for :class:`MeasurementCode`.
        around: As for :class:`MeasurementCode`.

    Raises:
        ValueError: If the faces and their colours are no such tiling.
    """
    if not _lists(faces) or not all(isinstance(q, Integral) for face in faces for q in face):
        raise ValueError(f"the faces are lists of qubits, such as [[0, 1, 2, 3]], not {faces!r}")
    if (
        not isinstance(colours, Collection)
        or len(faces) != len(colours)
        or not all(isinstance(colour, Integral) and 0 <= colour <= 2 for colour in colours)
    ):
        raise ValueError("every face needs one of the colours 0, 1 and 2")
    beside: dict[tuple[int, int], list[int]] = defaultdict(list)
    at: dict[int, list[int]] = defaultdict(list)
    for face, colour in zip(faces, colours):
        for a, b in zip(face, [*face[1:], face[0]]):
            beside[min(a, b), max(a, b)].append(colour)
            at[a].append(colour)
    for q, found in at.items():
        if sorted(found) != [0, 1, 2]:
            raise ValueError(
                f"at corner {q} there must be one face of every colour, not {sorted(found)}"
            )
    layers: list[list[Pauli]] = [[], [], []]
    kind: dict[tuple[int, int], int] = {}
    for edge, found in beside.items():
        if len(found) != 2 or found[0] == found[1]:
            raise ValueError(f"the edge {edge} must be between two faces of different colours")
        kind[edge] = 3 - sum(found)
        layers[kind[edge]].append(tuple((q, "XYZ"[kind[edge]]) for q in edge))
    return MeasurementCode(layers, faces, coordinates, around=around)


def honeycomb_code(width: int, height: int) -> MeasurementCode:
    """The honeycomb code of Hastings and Haah on a torus (arXiv:2107.02194), as in
    arXiv:2108.10457.

    It has width x height data qubits and two logical ones. The width is even and at least 4, the
    height a multiple of 6.
    """
    if not isinstance(width, Integral) or width < 4 or width % 2:
        raise ValueError(f"width must be an even integer, at least 4, not {width!r}")
    if not isinstance(height, Integral) or height < 6 or height % 6:
        raise ValueError(f"height must be a multiple of 6, not {height!r}")

    def qubit(x: int, y: int) -> int:
        return (x % width) * height + y % height

    places = [(x, y) for x in range(width) for y in range(height) if (x + y) % 2 == 0]
    faces = [[qubit(x + dx, y + dy) for dx, dy in _HEXAGON] for x, y in places]
    return floquet_code(
        faces,
        [(2 - y) % 3 for _, y in places],
        {qubit(x, y): (x, y) for x in range(width) for y in range(height)},
        around=(width, height),
    )


# A brick wall: (x, y) is joined to (x, y + 1), and to (x + 1, y) if x + y is even. These are the
# corners of the face with the lower left corner (0, 0). A face at (x, y) has the neighbours (x, y
# +- 2) and (x +- 1, y +- 1), so y modulo 3 is a colouring.
_HEXAGON = (0, 0), (1, 0), (1, 1), (1, 2), (0, 2), (0, 1)


def planar_honeycomb_code(width: int, height: int) -> MeasurementCode:
    """A flat patch of the honeycomb code with one logical qubit (arXiv:2202.11845).

    It has width x height data qubits. The width is even and the height a multiple of 3, both at
    least 4. The layers are X, Y, Z, X, Z, Y; without this change of the order the boundary would
    measure the logical qubit. Where the patch cuts through a pair, the remaining qubit is measured
    alone. With direct measurements of pairs, the distance is the smaller of width / 2 and height /
    3.
    """
    for name, x, least, unit in ("width", width, 4, 2), ("height", height, 6, 3):
        if not isinstance(x, Integral) or isinstance(x, bool) or x < least or x % unit:
            raise ValueError(f"{name} must be a multiple of {unit}, at least {least}, not {x!r}")
    # The outer columns have only the qubits that a pair of the X layer joins to the inside, or to
    # each other.
    rows = {0: {0, 4, 5}, width: {1, 2, 3}}
    qubit: dict[tuple[int, int], int] = {}
    for x in range(width + 1):
        for y in range(height):
            if y % 6 in rows.get(x, range(6)):
                qubit[x, y] = len(qubit)
    layers: dict[str, list[Pauli]] = {"X": [], "Y": [], "Z": []}
    for x in range(-1, width + 1):
        for y in range(-1, height):
            pairs = [((x, y), (x, y + 1), "YXZ"[y % 3])] + [((x, y), (x + 1, y), "XZY"[y % 3])] * (
                (x + y) % 2 == 0
            )
            for a, b, kind in pairs:
                inside = [qubit[place] for place in (a, b) if place in qubit]
                if inside:
                    layers[kind].append(tuple((q, kind) for q in sorted(inside)))
    return MeasurementCode(
        [layers[kind] for kind in "XYZXZY"], None, {q: place for place, q in qubit.items()}
    )
