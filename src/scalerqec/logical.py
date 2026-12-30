"""Logical operations on blocks of a code: transversal gates, lattice surgery, and protocols that
are made of them.

.. code-block:: python

    from scalerqec import Program, SD6NoiseModel, codes, logical_error_rate

    p = Program()
    a, b = p.block(codes.surface_code(5)), p.block(codes.surface_code(5))
    p.idle(5)                                # five rounds of all checks
    p.cx(a, b)                               # a transversal gate
    p.idle(5)
    print(logical_error_rate(p, noise=SD6NoiseModel(0.001)))

A program is a sequence of codes. A round measures the checks that hold now, and everything else
only changes which checks these are: a gate maps them to others, a surgery joins two blocks to one,
and a measurement takes a block away. So detectors and observables need not be written down. They
are found by following what is known about every check (see `QEC.tracking`).

**What is tested.** A block that is prepared in the state "0" or "+" and measured in the end gives
observables for the outcomes that the program promises. A block without a state is an input: it is
entangled with perfect reference qubits, and the test covers all input states. A block that is not
measured is an output, which is compared by perfect measurements. So a program with nothing but
``p.cx(a, b)`` between two rounds is the test of a CNOT gate, with four observables: X_a -> X_a X_b,
X_b -> X_b, Z_a -> Z_a, Z_b -> Z_a Z_b.

**What is checked.** A gate is accepted only if it maps the checks of the code to products of its
checks, and acts on the logical qubits as its name says. `Program.circuit` compares the finished
circuit with `Program.logical`, the same program on perfect logical qubits: both must have the same
stabilizer flows, which decide what a circuit of Clifford gates and measurements does. The signs are
left out, so this holds up to Pauli operators. Stim, which shares no code with this file, has to
agree that all detectors and observables are certain.

Pauli corrections, such as those after a surgery or a teleportation, need no gates. The outcomes on
which they depend are in the observables.

**T states.** ``p.block(code, "T")`` brings in T|+>, ``p.check("T", a)`` measures the logical
operator whose value it has, and ``p.grow(a, code)`` goes on with a larger code: this is magic state
cultivation, see `scalerqec.cultivate`. The circuit has true T gates, as S gates with the tag T. All
rules above follow the circuit with S gates in their place. So here the comparison is another one,
too: the true circuit is simulated without noise, and all detectors and observables must be certain.
"""

from __future__ import annotations

import copy
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from itertools import accumulate, chain, count, groupby
from numbers import Integral
from typing import Any, Concatenate, NamedTuple, ParamSpec, TypeVar

import numpy as np
import stim

from ._drawn import Drawn
from .postselection import Discard, detectors_with, listed, resolved
from .QEC.gadgets import Cycle, Gadgets, Round
from .QEC.growth import carried, growth, halves, self_dual, undo
from .QEC.layout import beside, draw, shelves
from .QEC.ldpc import (
    CheckMatrices,
    Matrix,
    _array,
    _checked,
    _proven,
    _x_then_z,
    coordinates,
    css_code,
    is_permutation,
    logical_operators,
    proven_round,
)
from .QEC.surgery import by_region, injection, lightest, placed, quarter_turn, reflection
from .QEC.tracking import BITS, Certain, Known, Span, Tracker, clashes, operator_on, qubits
from .sampling import CircuitLike, circuit_text, clifford_circuit, for_stim
from .schemes import OnBlocks, named

__all__ = ["Block", "Cost", "LogicalQubit", "Program", "Step", "cost"]

Layer = tuple[str, Matrix]  # the name of a gate, and a row of qubits for each time that it is used
LETTER = {bits: letter for letter, bits in BITS.items()}
P = ParamSpec("P")
R = TypeVar("R")
INVERSE = {"H": "H", "S_DAG": "S", "S_DAG[T]": "S[T]", "S[T]": "S_DAG[T]"}


class LogicalQubit(NamedTuple):
    """The logical qubit number ``index`` of a block."""

    block: Block
    index: int  # type: ignore[assignment]  # it hides the method `index` of tuples


class Cost(NamedTuple):
    """What a circuit needs.

    A qubit counts from its reset to its last measurement before the next reset, so qubits that are
    reset can be used again by others.

    Attributes:
        qubits: So many are in use at the same time, at most.
        ticks: The time steps of the circuit.
        volume: Qubits times time steps, summed over all qubits that are in use.
    """

    qubits: int
    ticks: int
    volume: int

    def __str__(self) -> str:
        return (
            f"{self.qubits} qubits at the same time, {self.ticks} time steps, volume {self.volume}"
        )


def cost(circuit: CircuitLike) -> Cost:
    """What a circuit needs, see `Cost`. It is a stim.Circuit, a text or a path.

    Perfect measurements with the tag "ideal", which end a test, cost nothing.
    """
    if not isinstance(circuit, stim.Circuit):
        circuit = stim.Circuit(for_stim(circuit_text(circuit)))
    ends: dict[int, int] = {}
    begin: dict[int, int] = {}
    change: Counter[int] = Counter()

    def close(q: int) -> None:
        if q in begin:
            change[begin.pop(q)] += 1
            change[ends[q] + 1] -= 1

    tick = 0
    for op in circuit.flattened():
        tick += op.name == "TICK"
        data = stim.gate_data(op.name)
        if (
            "ideal" in op.tag.split()
            or data.is_noisy_gate
            and not data.produces_measurements
            or op.name in ("TICK", "QUBIT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS")
        ):
            continue
        for q in {
            t.value
            for t in op.targets_copy()
            if not (t.is_combiner or t.is_measurement_record_target or t.is_sweep_bit_target)
        }:
            if data.is_reset and not data.produces_measurements:
                close(q)
            begin.setdefault(q, tick)
            ends[q] = tick
    for q in [*begin]:
        close(q)
    if not change:
        return Cost(0, 0, 0)
    used = list(accumulate(change[t] for t in range(max(change) + 1)))
    return Cost(max(used), sum(u > 0 for u in used), sum(used))


class Block:
    """Logical qubits in a code, made by `Program.block`. ``block[i]`` is one of them.

    Attributes:
        name: Its name in `Program.flows`.
        code: The code that it has now. It changes when a gate exchanges X and Z checks.
        qubits: The number in the circuit of every data qubit.
        k: How many logical qubits it has.
    """

    def __init__(self, name: str, first: int, patch: _Patch) -> None:
        self.name, self.first, self._patch, self.open = name, first, patch, True
        # of a block in the state T: operators that are +1 and not only known
        self._sure: list[int] | None = None

    @property
    def code(self) -> CheckMatrices:
        """The code that it has now."""
        return self._patch.code

    @property
    def qubits(self) -> Matrix:
        """The number in the circuit of every data qubit."""
        return self._patch.data

    @property
    def k(self) -> int:
        """How many logical qubits it has."""
        return len(self._patch.pairs[0])

    @property
    def magic(self) -> bool:
        """Whether it began in the state "T", and is not measured yet."""
        return self._sure is not None and self.open

    def __getitem__(self, index: int) -> LogicalQubit:
        if not isinstance(index, Integral) or not 0 <= index < self.k:
            raise IndexError(f"{self.name} has the logical qubits 0 to {self.k - 1}, not {index!r}")
        return LogicalQubit(self, int(index))

    def __repr__(self) -> str:
        return f"<block {self.name}: {self.code}>"


class Held(NamedTuple):
    """What a block was after a step: its code, the number of its first logical qubit in
    `Program.logical`, and its data qubits in the circuit.
    """

    code: CheckMatrices
    first: int
    qubits: Matrix


class Joined(NamedTuple):
    """The code to which a surgery joins blocks, for one product of logical operators.

    Its first data qubits are those of the blocks, one block after the other.

    Attributes:
        kind: "X" or "Z".
        factors: The logical qubits whose product is measured.
        blocks: The names of the blocks.
        operators: For each block, the data qubits of the operator, as a row of 0 and 1.
        code: The joined code.
        qubits: The numbers in the circuit of its data qubits, and then those of its ancillas.
        places: Where its data qubits stand, if this is known.
    """

    kind: str
    factors: tuple[LogicalQubit, ...]
    blocks: tuple[str, ...]
    operators: tuple[Matrix, ...]
    code: CheckMatrices
    qubits: Matrix
    places: Matrix | None = None


@dataclass(frozen=True)
class Step:
    """One operation of a `Program`, as it was called.

    Attributes:
        name: The method, such as ``"cx"``.
        args, options: What it was called with.
        inside: The operations that it has called itself. A round of a scheme on blocks has some.
        logical: What it does to the logical qubits, as a circuit of Stim.
        before, after: The blocks that there were, by their names.
        joined: For a surgery: the code of each product.
        weight: For `Program.check`: on how many data qubits the measured product acts.
        tag: The tag of its detectors, see `Program.tagged`.
    """

    name: str
    args: tuple[Any, ...]
    options: dict[str, Any]
    inside: tuple[Step, ...] = ()
    logical: stim.Circuit = field(default_factory=stim.Circuit)
    before: dict[str, Held] = field(default_factory=dict)
    after: dict[str, Held] = field(default_factory=dict)
    joined: tuple[Joined, ...] = ()
    weight: int = 0
    tag: str = ""


def _step(
    method: Callable[Concatenate[Program, P], R],
) -> Callable[Concatenate[Program, P], R]:
    """The method, which is written down in `Program.steps` when it has done its work."""

    @wraps(method)
    def call(self: Program, *args: P.args, **options: P.kwargs) -> R:
        outside = self.steps, self.logical, self._joined, self._weight
        self.steps, self.logical, self._joined, self._weight = [], stim.Circuit(), [], 0
        before = self._held()
        try:
            answer = method(self, *args, **options)
            made = Step(
                method.__name__,
                args,
                options,
                tuple(self.steps),
                self.logical,
                before,
                self._held(),
                tuple(self._joined),
                self._weight,
                self._tag,
            )
            outside[0].append(made)
            return answer
        finally:
            done = self.logical
            self.steps, self.logical, self._joined, self._weight = outside
            for op in done:
                self.logical.append(op)

    return call


class _Patch:
    """Checks that are measured together, on their qubits in the circuit: those of a block, or of
    several blocks during a surgery.
    """

    def __init__(
        self,
        code: CheckMatrices,
        data: Matrix,
        ancillas: Matrix,
        more: _More,
        pairs: tuple[Matrix, Matrix] | None = None,
        before: _Patch | None = None,
    ) -> None:
        hx, hz = _checked(code.hx, code.hz)
        self.steps = _x_then_z(hx, hz) if code.schedule is None else _proven(hx, hz, code.schedule)
        self.code, self.data, self.ancillas, self.more = (
            code,
            np.asarray(data),
            np.asarray(ancillas),
            more,
        )
        # logical X and logical Z operators, as rows
        self.pairs = logical_operators(hx, hz) if pairs is None else pairs
        self.is_x = np.arange(len(self.steps)) < len(hx)
        self.operators = [self.operator("ZX"[int(x)], row) for x, row in zip(self.is_x, self.steps)]
        self.labels = [(int(a), int(not x)) for a, x in zip(self.ancillas, self.is_x)]
        self.logicals = [
            self.operator(kind, row) for kind, rows in zip("XZ", self.pairs) for row in rows
        ]
        self._rounds: dict[Any, Round] = {}
        self.before = before  # what it was before it became larger

    def operator(self, kind: str, row: Matrix) -> int:
        return operator_on(kind, self.data[np.flatnonzero(row)])

    def round(self, scheme: Gadgets, rows: tuple[int, ...]) -> Round:
        """A round of the checks with these numbers."""
        if (scheme, rows) not in self._rounds:
            steps = self.steps[list(rows)]
            steps = np.maximum(steps - steps[steps > 0].min() + 1, 0)
            self._rounds[scheme, rows] = proven_round(
                steps,
                self.is_x[list(rows)],
                scheme,
                self.data,
                self.ancillas[list(rows)],
                self.more,
            )
        return self._rounds[scheme, rows]

    def single(self, scheme: Gadgets, kind: str, places: Matrix, ancilla: int) -> Round:
        """The measurement of one product of data qubits (by their numbers in the circuit)."""
        key = scheme, kind, places.tobytes(), ancilla
        if key not in self._rounds:
            self._rounds[key] = proven_round(
                np.arange(1, len(places) + 1)[None],
                np.array([kind == "X"]),
                scheme,
                places,
                np.array([ancilla]),
                self.more,
            )
        return self._rounds[key]

    def rounds(self) -> Iterable[Round]:
        """All that were used."""
        return [*self._rounds.values(), *(self.before.rounds() if self.before else ())]


class _More:
    """More ancillas for a block, which all its rounds use again."""

    def __init__(self, new: Callable[[int], Matrix], qubits: Sequence[int] = ()) -> None:
        self.new, self.qubits = new, list(qubits)

    def __call__(self, number: int) -> Matrix:
        self.qubits += self.new(max(0, number - len(self.qubits))).tolist()
        return np.array(self.qubits[:number], int)


class Program(Drawn):
    """Logical operations, one after the other, as a circuit without noise.

    Give it to `logical_error_rate` with a noise model.

    Args:
        common_readout: When the ancillas are measured and reset, as for `codes.css_memory`.
        scheme: How checks are measured: "standard" with one ancilla for each, "flag", "shor",
            "superdense", "steane", "knill", or a scheme of your own, see `scalerqec.schemes`.

    Attributes:
        blocks: The blocks that exist now.
        logical: The same program on perfect logical qubits, as a circuit of Stim.
        steps: Its operations so far.
        postselected: What discards a shot, as `logical_error_rate` wants it: numbers of detectors,
            observables such as "L0", and conditions.
    """

    def __init__(self, *, common_readout: bool | str = False, scheme: Any = "standard") -> None:
        if common_readout not in (False, True, "two steps"):
            raise ValueError(
                f'common_readout must be False, True or "two steps", not {common_readout!r}'
            )
        self.common_readout, self.scheme = common_readout, named(scheme)
        self.blocks: list[Block] = []
        self.logical = stim.Circuit()
        self.steps: list[Step] = []
        self._joined: list[Joined] = []  # by the step that runs now
        self._weight = 0  # of the product that it checks
        self._known = Tracker()
        self._lines: list[str] = []
        # outcomes, qubits, logical qubits and detectors so far
        self._records = self._qubits = self._k = self._detectors = 0
        self.postselected: list[Any] = []
        # the qubits that have something to do in the time step that is being written. None: it is
        # full
        self._busy: set[int] | None = set()
        # data qubits that must be reset before the next round
        self._waiting: list[tuple[str, Matrix]] = []
        self._raw: list[str] = []  # blocks whose data qubits begin in states of their own
        # with a common readout: the ancillas that were measured last, the line, and the basis
        self._ready: dict[str, tuple[int, str]] = {}
        self._names: list[str] = []  # of all logical qubits, by their number in `logical`
        # reference qubits, and the logical qubits that they belong to
        self._inputs: dict[int, int] = {}
        self._cycles: dict[Any, tuple[Cycle, set[int]]] = {}
        # with the places of their data qubits, if they are known
        self._regions: dict[Any, tuple[_Patch, Matrix, Matrix | None]] = {}
        # the qubits of every block and every surgery, where they are in a picture of this part
        # alone, and its checks
        self._parts: dict[str, tuple[Matrix, Matrix, _Patch]] = {}
        self._tag = ""  # of the detectors that are written now
        self._detected = 0  # certain logical outcomes that are detectors
        # in a round of a scheme on blocks: what was measured in earlier ones, and is free
        self._stock: list[tuple[_Patch, int]] | None = None
        self._stocks: dict[OnBlocks, list[tuple[_Patch, int]]] = {}

    # Blocks

    @_step
    def block(
        self, code: CheckMatrices, state: str | None = None, name: str | None = None
    ) -> Block:
        """New logical qubits.

        Args:
            code: Any CSS code, for example ``codes.surface_code(5)``.
            state: "0" or "+": all its logical qubits begin in this state, which is prepared by a
                reset of all data qubits. "S": the state S|+>, which one physical qubit brings with
                all its errors (injection). "T": the same with T|+>, see `check`. A text with one
                letter X, Y or Z for every data qubit: each begins in the state +1 of this operator,
                and the logical state is what the checks make of it. None: the block is an input of
                the program, in an unknown state.
            name: By default q0, q1, ...

        Raises:
            ValueError: If the state is unknown or does not fit to the code, if the code has no
                logical qubit, or if there is a block with this name.
            TypeError: If the code is no CSS code.
        """
        css_code(code, "a block")
        if not (
            state in (None, "0", "+", "S", "T")
            or isinstance(state, str)
            and len(state) == code.n
            and {*state} <= {*"XYZ"}
        ):
            raise ValueError(
                'the state of a block must be "0", "+", "S", "T", None for an unknown one, or a '
                f"letter X, Y or Z for each of the {code.n} data qubits, not {state!r}"
            )
        name = (
            f"q{next(i for i in count(len(self.blocks)) if all(b.name != f'q{i}' for b in self.blocks))}"
            if name is None
            else str(name)
        )
        if any(b.name == name for b in self.blocks):
            raise ValueError(f"there is a block with the name {name} already")
        letters = injection(code) if state in ("S", "T") else state
        patch, first = self._place(code, letters if state == "T" else None)
        k = len(patch.pairs[0])
        if not k:
            raise ValueError("this code has no logical qubit")
        self._draw(name, np.concatenate([patch.data, patch.ancillas]), patch, code.positions)
        block, known = Block(name, first, patch), self._known
        self._k = max(self._k, first + k)
        self._names[first : first + k] = [name + (f"[{i}]" if k > 1 else "") for i in range(k)]
        if letters is None:
            refs = self._new(k)
            self._inputs |= {int(r): block.first + i for i, r in enumerate(refs)}
            known.references |= sum(3 << 2 * int(r) for r in refs)
            pairs = [
                x | BITS[kind] << 2 * int(refs[i % k])
                for i, (x, kind) in enumerate(zip(patch.logicals, "X" * k + "Z" * k))
            ]
            first = self._perfect([*pairs, *patch.operators])
            known.logic += [Known(x, frozenset([first + i])) for i, x in enumerate(pairs)]
            known.learn(
                (x, frozenset([first + 2 * k + i]), label)
                for i, (x, label) in enumerate(zip(patch.operators, patch.labels))
            )
            self.logical.append("I", range(block.first, block.first + k))
        elif state not in ("0", "+"):
            self._prepare(block, letters, state == "T")
        else:
            kind = "XZ".index("Z" if state == "0" else "X")
            self._waiting.append(("RX" if state == "+" else "R", patch.data))
            known.logic += [Known(x, frozenset()) for x in patch.logicals[kind * k : kind * k + k]]
            known.learn(
                (x, frozenset() if label[1] == kind else None, label)
                for x, label in zip(patch.operators, patch.labels)
            )
            self.logical.append("RX" if state == "+" else "R", range(block.first, block.first + k))
        self.blocks.append(block)
        return block

    def _prepare(self, block: Block, letters: str, magic: bool = False) -> None:
        """Every data qubit in a state of its own.

        The checks leave a logical state, which is found as in the circuit.
        """
        self._raw.append(block.name)
        patch, bases = block._patch, np.array(list(letters))
        if magic:
            block._sure = [
                BITS[x] << 2 * q for q, x in zip(patch.data.tolist(), letters) if x != "Y"
            ]
            self._waiting += [
                ("RX", patch.data[bases != "Z"]),
                ("R", patch.data[bases == "Z"]),
                ("S[T]", patch.data[bases == "Y"]),
            ]
        else:
            self._waiting += [
                ("R" + letter * (letter != "Z"), patch.data[bases == letter])
                for letter in "XYZ"
                if letter in letters
            ]
        single = {
            BITS[letter] << 2 * q: (q, "XZY".index(letter))
            for q, letter in zip(patch.data.tolist(), letters)
        }
        meaning, k = clashes(patch.logicals), block.k
        # clashing with X_i is Z_i
        swapped = [
            meaning(x)
            for x in self._known.prepare(single, patch.operators, patch.labels, patch.logicals)
        ]
        paulis = [_pauli(bits >> k | (bits & (1 << k) - 1) << k, k) for bits in swapped]
        letter = "_XYZ"[paulis[0][0]]
        self.logical.append(
            "R" + letter.strip("Z") if k == 1 else "R", range(block.first, block.first + k)
        )
        for op in stim.Tableau.from_stabilizers(paulis).to_circuit() if k > 1 else ():
            self.logical.append(op.name, [block.first + t.value for t in op.targets_copy()])

    def _draw(
        self, name: str, mine: Matrix, patch: _Patch, positions: Matrix | None = None
    ) -> None:
        """Remember these qubits as a part of the program with this name, and find places for them.

        A block of a scheme can use those of an earlier one.
        """
        if any(patch is other for *_, other in self._parts.values()):
            return
        if positions is None:
            number, (check, qubit) = (
                {q: i for i, q in enumerate(mine.tolist())},
                np.nonzero(patch.steps),
            )
            links = [
                (number[a], number[q])
                for a, q in zip(patch.ancillas[check].tolist(), patch.data[qubit].tolist())
                if a in number and q in number
            ]
            positions = draw(
                len(mine), np.array(links, np.int64).reshape(-1, 2), [*range(len(mine))]
            )
        self._parts[_free(name, self._parts)] = mine, np.asarray(positions, float), patch

    @property
    def parts(self) -> dict[str, list[int]]:
        """The qubits in the circuit of every block and of every surgery, with those that measure
        the checks.
        """
        there = _named(stim.Circuit("\n".join(self._lines)))
        there |= {q for *_, patch in self._parts.values() for q in patch.data.tolist()}
        return {
            name: [q for q in mine.tolist() if q in there]
            for name, (mine, _) in self._drawn().items()
        }

    def _drawn(self) -> dict[str, tuple[Matrix, Matrix]]:
        """The same with the positions, and now with all other ancillas of the scheme, each near the
        qubits that it has gates with.
        """
        found, placed = {}, {int(q) for mine, *_ in self._parts.values() for q in mine}
        for name, (mine, where, patch) in self._parts.items():
            more = [q for q in patch.more.qubits if q not in placed]
            placed.update(more)
            if more:
                mine = np.append(mine, more)
                number = {q: i for i, q in enumerate(mine.tolist())}
                pairs = [
                    [number.get(q, -1) for q in pair]
                    for round_ in patch.rounds()
                    for pair in round_.targets.tolist()
                ]
                where = beside(where, np.array(pairs), len(mine))
            found[name] = mine, where - np.min(where, axis=0, initial=np.inf)
        return found

    def _held(self) -> dict[str, Held]:
        return {b.name: Held(b.code, b.first, b.qubits) for b in self.blocks}

    def _place(self, code: CheckMatrices, letters: str | None = None) -> tuple[_Patch, int]:
        """Data qubits and ancillas for a code, and the number of its first logical qubit: new ones,
        or those of a block that was measured in an earlier round of the same scheme. With the
        letters of a T state, its logical operators are X and Z of the qubit in this state, times
        operators of the others that are +1.
        """
        pairs = None
        if letters:
            if not self_dual(code):
                raise ValueError(
                    "a T state needs a code whose X checks are its Z checks and that has one "
                    "logical qubit, such as color_code(3)"
                )
            single, bases = np.eye(code.n, dtype=np.uint8), np.array(list(letters))
            x, z = (
                carried(single[bases == "Y"], single[bases == kind], h)
                for kind, h in (("X", code.hz), ("Z", code.hx))
            )
            assert x is not None and z is not None  # `injection` has chosen the letters for this
            pairs = x, z
        stock = self._stock or []
        if free := [i for i, (patch, _) in enumerate(stock) if patch.code is code]:
            return stock.pop(min(free, key=lambda i: stock[i][0].data.min()))
        return _Patch(
            code, self._new(code.n), self._new(len(code.hx) + len(code.hz)), _More(self._new), pairs
        ), self._k

    def _new(self, number: int) -> Matrix:
        self._qubits += number
        return np.arange(self._qubits - number, self._qubits)

    def _mine(self, *blocks: Any) -> None:
        for block in blocks:
            if not isinstance(block, Block):
                raise TypeError(
                    f"expected a block, which p.block(code) makes, not {type(block).__name__}"
                )
            if not any(block is b for b in self.blocks):
                raise ValueError(
                    f"the block {block.name} was measured before"
                    if not block.open
                    else f"the block {block.name} belongs to another program"
                )
        if len({id(block) for block in blocks}) < len(blocks):
            raise ValueError(f"the block {blocks[0].name} is there twice")

    # The circuit

    def _add(self, name: str, targets: Iterable[int]) -> None:
        """An instruction, in the current time step if its qubits are free."""
        targets = [int(q) for q in targets]
        if targets:
            busy = self._busy
            if busy is None or not busy.isdisjoint(targets):
                busy = self._tick()
            busy.update(targets)
            self._lines.append(f"{name} {' '.join(map(str, targets))}")

    def _tick(self) -> set[int]:
        """Begin a time step. Returns the qubits that have something to do in it, none so far."""
        self._lines.append("TICK")
        self._busy = busy = set[int]()
        return busy

    def _perfect(self, operators: Sequence[int]) -> int:
        """Measure operators without noise. Returns the number of the first outcome."""
        self._lines.append(
            "MPP[ideal] "
            + " ".join(
                "*".join(f"{LETTER[x >> 2 * q & 3]}{q}" for q in qubits(x)) for x in operators
            )
        )
        self._records += len(operators)
        return self._records - len(operators)

    def _detect(self, found: Iterable[Certain], tag: str = "") -> None:
        tag = " ".join(filter(None, [tag, self._tag]))
        for records, label in found:
            place = f"({', '.join(map(str, (label[0], 0, *label[1:])))})" if label else ""
            self._lines.append(
                f"DETECTOR{f'[{tag}]' * bool(tag)}{place} "
                + " ".join(f"rec[{r - self._records}]" for r in sorted(records))
            )
            self._detectors += 1

    @contextmanager
    def tagged(self, tag: str) -> Iterator[None]:
        """All detectors that are made in this block of code get a tag: ``with p.tagged("verify"):
        ...``. Then ``p.postselect("verify")`` finds them.
        """
        if not isinstance(tag, str) or not re.fullmatch(r"[\w-]+", tag):
            raise ValueError(f"a tag is one word, not {tag!r}")
        before, self._tag = self._tag, " ".join(filter(None, [self._tag, tag]))
        try:
            yield
        finally:
            self._tag = before

    def _reset(self) -> None:
        for name, targets in self._waiting:
            self._add(name, targets)
        self._waiting.clear()

    @_step
    def idle(self, rounds: int = 1, *blocks: Block, checks: str = "XZ", scheme: Any = None) -> None:
        """Measure checks ``rounds`` times: those of all blocks, or only of these, while nothing
        happens to the others.

        Args:
            checks: "XZ" for all checks, or "X" or "Z" for one type. "unknown": those whose value
                nobody knows before the first round, such as the X checks of a block that has just
                begun in the state 0. A block in which there are none waits.
            scheme: How they are measured, if not as in the rest of the program, see
                `scalerqec.schemes`.
        """
        self._mine(*blocks)
        scheme = self.scheme if scheme is None else named(scheme)
        if checks not in ("XZ", "X", "Z", "unknown"):
            raise ValueError(f'checks must be "XZ", "X", "Z" or "unknown", not {checks!r}')
        if not isinstance(scheme, OnBlocks):
            patches = [block._patch for block in blocks or self.blocks]
            return self._rounds(
                patches, rounds, bool(blocks) and len(blocks) < len(self.blocks), checks, scheme
            )
        if checks != "XZ":
            raise ValueError(f"{scheme.name} works on whole blocks, and measures all checks")
        before = list(self.blocks)
        self._possible(rounds, before)
        for _ in range(rounds):
            outside, self.scheme, self._stock = (
                (self.scheme, self._stock),
                scheme.gadgets,
                self._stocks.setdefault(scheme, []),
            )
            try:
                scheme.round(self, blocks or tuple(before))
            finally:
                self.scheme, self._stock = outside
            if gone := [b for b in before if not b.open]:
                raise ValueError(
                    f"{scheme.name} has measured the block {gone[0].name}, but the blocks stay: "
                    "`Program.swap` gives a block the qubits of another one"
                )
            if new := [b for b in self.blocks if b not in before]:
                raise ValueError(
                    f"{scheme.name} has left the block {new[0].name} behind: a round has to "
                    "measure all blocks that it makes"
                )

    @staticmethod
    def _possible(rounds: int, blocks: Sequence[Any]) -> None:
        if not isinstance(rounds, Integral) or isinstance(rounds, bool) or rounds < 1:
            raise ValueError(f"rounds must be a positive integer, not {rounds!r}")
        if not blocks:
            raise ValueError("there is no block")

    def _rounds(
        self,
        patches: list[_Patch],
        rounds: int,
        partly: bool = False,
        checks: str = "XZ",
        scheme: Any = None,
    ) -> None:
        self._possible(rounds, patches)
        scheme = scheme or (
            self.scheme.gadgets if isinstance(self.scheme, OnBlocks) else self.scheme
        )
        known, lines = self._known, self._lines
        if checks == "unknown":
            unknown = {*known.unknown([x for p in patches for x in p.operators])}
            rows = [[i for i, x in enumerate(p.operators) if x in unknown] for p in patches]
        else:
            rows = [[i for i, (_, z) in enumerate(p.labels) if "XZ"[z] in checks] for p in patches]
        logicals = [
            x for p in ([b._patch for b in self.blocks] if partly else patches) for x in p.logicals
        ]
        partly = partly or any(len(some) < len(p.operators) for p, some in zip(patches, rows))
        if not any(rows):
            return
        measured = [(p, tuple(some)) for p, some in zip(patches, rows) if some]
        operators, labels = (
            [p.operators[i] for p, some in measured for i in some],
            [p.labels[i] for p, some in measured for i in some],
        )
        key = scheme, *measured
        if key not in self._cycles:
            parts = [p.round(scheme, some) for p, some in measured]
            self._cycles[key] = (
                Cycle(parts, self.common_readout),
                {int(q) for part in parts for q in part.ancillas},
            )
        cycle, ancillas = self._cycles[key]
        self._open(cycle, ancillas)

        def outcomes(places: Iterable[int]) -> frozenset[int]:
            return frozenset(self._records + i for i in places)

        def write(steps: list[str], times: int = 1) -> None:
            """Rounds with the same steps and the same detectors."""
            before = self._detectors
            lines.extend(steps)
            for i in range(times):
                self._records += cycle.size
                if i in (0, times - 1):
                    found = known.measure(
                        operators, map(outcomes, cycle.reads), labels, logicals, partly
                    )
                if i == 0:
                    self._detect(found)
                    self._detect(
                        (
                            Certain(outcomes(places), (*labels[check], number))
                            for check, number, places in cycle.flags
                        ),
                        "flag",
                    )
                for place, operator in cycle.frames:
                    known.hit(operator, outcomes([place]))
            lines.append("SHIFT_COORDS(0, 1, 0)")
            self._detectors += (times - 1) * (self._detectors - before)

        if rounds > 1:
            write(cycle.again())
        if rounds > 2:  # each check is compared with the round before
            lines.append(f"REPEAT {rounds - 2} {{")
            write(cycle.again(), rounds - 2)
            lines.append("}")
        before = len(lines)
        write(cycle.end())
        self._busy = set(ancillas)
        if self.common_readout is True:
            before += max((i for i, line in enumerate(lines[before:]) if line == "TICK"), default=0)
            self._ready = {
                q: (i, lines[i].split()[0][1:])
                for i in range(before, len(lines))
                if lines[i][0] == "M"
                for q in lines[i].split()[1:]
            }

    def _open(self, cycle: Cycle, ancillas: set[int]) -> None:
        """What comes before the first round."""
        resets = cycle.step(0)
        start = self._start(resets)
        if start and (self._busy is None or not self._busy.isdisjoint(ancillas)):
            self._tick()
        self._reset()
        self._lines += [*start, *cycle.begin()[len(resets) :]]

    def _start(self, resets: list[str]) -> list[str]:
        """The resets before the first round.

        With a common readout, ancillas that were measured last are reset by the same instruction if
        they are needed in the same basis. The others are left.
        """
        left = []
        for line in resets:
            name, *targets = line.split()
            done = {q for q in targets if self._ready.get(q, (0, None))[1] == name[1:]}
            for i in {self._ready[q][0] for q in done}:
                instruction, *measured = self._lines[i].split()
                runs = [
                    " ".join([instruction.replace("M", "MR", 1) if again else instruction, *some])
                    for again, some in groupby(measured, done.__contains__)
                ]
                self._lines[i] = "\n".join(runs)  # the outcomes stay in their order
            if targets := [q for q in targets if q not in done]:
                left.append(" ".join([name, *targets]))
        self._ready = {}
        return left

    # Transversal gates

    @_step
    def cx(self, control: Block, target: Block, *more: Block) -> None:
        """A CNOT between all pairs of logical qubits with the same number, by one between all pairs
        of data qubits with the same number. Other pairs of blocks can follow, whose gates happen in
        the same time step: ``p.cx(a, b, c, d)``.
        """
        self._pairs("CX", control, target, *more)

    @_step
    def cz(self, a: Block, b: Block, *more: Block) -> None:
        """The same with CZ gates. It needs a code whose X checks are its Z checks, too."""
        self._pairs("CZ", a, b, *more)

    def _pairs(self, name: str, *blocks: Block) -> None:
        self._mine(*blocks)
        if len(blocks) % 2:
            raise ValueError(f"{name} is between pairs of blocks, but there are {len(blocks)}")
        pairs, rows, claim, k = list(zip(blocks[::2], blocks[1::2])), [], [], 0
        for a, b in pairs:
            if len(a.qubits) != len(b.qubits) or a.k != b.k:
                raise ValueError(
                    f"{a.name} and {b.name} have {len(a.qubits)} and {len(b.qubits)} data qubits: "
                    "a transversal gate needs the same number"
                )
            rows.append(np.array([a.qubits, b.qubits]).T)
            claim += [(name, k + i, k + a.k + i) for i in range(a.k)]
            k += 2 * a.k
        self._gate([(name, np.concatenate(rows))], list(blocks), claim)

    @_step
    def swap(self, a: Block, b: Block) -> None:
        """Exchange the states of two blocks without a gate: `a` is the name of the qubits of `b`
        from here on, and `b` that of the qubits of `a`.
        """
        self._mine(a, b)
        if a.k != b.k:
            raise ValueError(f"{a.name} and {b.name} have {a.k} and {b.k} logical qubits")
        a._patch, b._patch = b._patch, a._patch
        self.logical.append("SWAP", [x for i in range(a.k) for x in (a.first + i, b.first + i)])

    @_step
    def h(self, block: Block) -> None:
        """Hadamard gates on all data qubits: the logical gate on all logical qubits of the block.

        If X and Z checks act on the same qubits, as in a color code, the code stays the same. In
        all others they change places. A surface code with d x d qubits is turned by 90 degrees
        then; `turn` brings it back.
        """
        self._mine(block)
        old = block._patch
        code, new = old.code, None
        if not np.array_equal(code.hx, code.hz):
            code = CheckMatrices(
                code.hz, code.hx, None if code.schedule is None else code.schedule[::-1]
            )
            new = {
                block: _Patch(
                    code,
                    old.data,
                    np.concatenate([old.ancillas[~old.is_x], old.ancillas[old.is_x]]),
                    old.more,
                    old.pairs[::-1],
                )
            }
        self._gate([("H", old.data[:, None])], [block], [("H", i) for i in range(block.k)], new)

    @_step
    def s(self, block: Block, fold: Sequence[int] | None = None) -> None:
        """The logical gate S (or its inverse) on all logical qubits of a block.

        Args:
            fold: None: S gates on all data qubits, for codes whose X checks are their Z checks,
                too, such as `color_code`. For other codes a permutation of the data qubits that
                exchanges X and Z checks, as a list: the gates are CZ between q and fold[q], and S
                where fold[q] = q. For `planar_code(d)` it is found.
        """
        self._mine(block)
        code, data = block.code, block.qubits
        if fold is not None:
            pairs = _array(fold)
        else:
            pairs = np.arange(code.n) if np.array_equal(code.hx, code.hz) else reflection(code)
        if not is_permutation(pairs, code.n) or (pairs[pairs] != np.arange(code.n)).any():
            raise ValueError(
                "fold must exchange pairs of data qubits: a list with fold[fold[q]] = q"
            )
        q = np.arange(code.n)
        layers = [
            ("S", data[q[pairs == q], None]),
            ("CZ", np.array([data[q[pairs > q]], data[pairs[pairs > q]]]).T),
        ]
        self._gate(
            [layer for layer in layers if len(layer[1])],
            [block],
            [("S", i) for i in range(block.k)],
        )

    @_step
    def apply(self, gates: str, *blocks: Block) -> None:
        r"""Any gates of Stim on data qubits, for example ``p.apply("H 0 1\nCZ 0 7", a, b)``.

        The qubits are numbered through the blocks: first those of the first block, and so on. The
        gates must map the checks to products of checks. What they do to the logical qubits is
        found, and is in `logical`.
        """
        self._mine(*blocks)
        if not blocks:
            raise ValueError("say on which blocks the gates act")
        data = np.concatenate([b.qubits for b in blocks])
        layers = []
        advice = 'T states come with p.block(code, "T"), and p.check("T", a) has T gates'
        for op in clifford_circuit(gates, "Program.apply", advice):
            gate = None if op.name == "REPEAT" else stim.gate_data(op.name)
            if not (
                gate
                and gate.is_unitary
                and (gate.is_single_qubit_gate or gate.is_two_qubit_gate)
                and all(t.is_qubit_target for t in op.targets_copy())
            ):
                raise ValueError(f"only gates on one or two qubits can act on blocks, not {op}")
            rows: list[list[int]] = []
            for group in op.target_groups():
                row = [t.value for t in group]
                if max(row) >= len(data):
                    raise ValueError(
                        f"there is no qubit {max(row)}: the blocks have {len(data)} data qubits"
                    )
                if any(q in earlier for q in row for earlier in rows):  # the next time step
                    layers.append((op.name, data[rows]))
                    rows = []
                rows.append(row)
            if rows:
                layers.append((op.name, data[rows]))
        self._gate(layers, list(blocks), None)

    @_step
    def turn(self, block: Block, order: Sequence[int] | None = None) -> None:
        """Give the data qubits other places in the code: number i of the code becomes the one that
        was number order[i]. Nothing happens to the qubits, so this is for machines that can move
        them, or for free choice of the next partners.

        Args:
            order: None: a surface code with d x d data qubits is turned by 90 degrees, and
                `planar_code` is mirrored, so that `h` and then `turn` is a Hadamard gate that
                leaves the code as it was.
        """
        self._mine(block)
        old = block._patch
        code, places = quarter_turn(old.code) if order is None else (old.code, _array(order))
        if not is_permutation(places, code.n):
            raise ValueError("order must have the number of every data qubit once")
        self._gate(
            [], [block], None, {block: _Patch(code, old.data[places], old.ancillas, old.more)}
        )

    def _gate(
        self,
        layers: list[Layer],
        blocks: list[Block],
        claim: list[tuple[Any, ...]] | None,
        new: dict[Block, _Patch] | None = None,
    ) -> None:
        """Gates on data qubits.

        The blocks have new codes after them if `new` says so. The claim is what they do to the
        logical qubits of the blocks, which are numbered through.
        """
        after = [(new or {}).get(b, b._patch) for b in blocks]
        image = _conjugation(layers)
        targets = [x for p in after for x in (*p.logicals, *p.operators)]
        meaning = clashes(targets)
        name = (
            " and ".join(dict.fromkeys(layer[0] for layer in layers)) + " on the data qubits"
            if layers
            else "this order of the data qubits"
        )
        for b in blocks:
            for x, (_, z) in zip(b._patch.operators, b._patch.labels):
                if meaning(image(x)):
                    raise ValueError(
                        f"{name}: this is no logical operation, because it maps the {'XZ'[z]} "
                        f"check on the qubits {[*qubits(x)]} to something that is no product of "
                        "checks"
                    )
        # Bit i of a pattern says that X_i is in the product, bit k + i that Z_i is. They clash with
        # Z_i and X_i.
        k = sum(b.k for b in blocks)
        places, at, first = [], 0, 0
        for p in after:
            size = len(p.logicals) // 2
            places += [(at + i, 1 << (first + i + k)) for i in range(size)] + [
                (at + size + i, 1 << (first + i)) for i in range(size)
            ]
            at, first = at + len(p.logicals) + len(p.operators), first + size
        found = []
        for x in (
            x
            for half in (0, 1)
            for b in blocks
            for x in b._patch.logicals[half * b.k : (half + 1) * b.k]
        ):
            bits = meaning(image(x))
            found.append(sum(bit for i, bit in places if bits >> i & 1))
        if claim is not None:
            circuit = stim.Circuit("\n".join(" ".join(map(str, line)) for line in claim))
            if found != _patterns(circuit, k):
                raise ValueError(
                    f"{name}: this is a logical operation, but not {claim[0][0]} on every logical "
                    "qubit. Program.apply takes it, whatever it does"
                )
        else:
            circuit = _clifford(found, k)
        numbers = [b.first + i for b in blocks for i in range(b.k)]
        for op in circuit:
            self.logical.append(op.name, [numbers[t.value] for t in op.targets_copy()])
        if layers:
            self._reset()
            if self._busy or self._busy is None:
                self._tick()
            for gate, rows in layers:
                self._add(gate, rows.ravel())
            self._busy = None
            self._known.gate(image)
        for b, p in zip(blocks, after):
            b._patch = p

    @_step
    def grow(self, block: Block, code: CheckMatrices, places: Sequence[int] | None = None) -> None:
        """Go on with a larger code, whose data qubits are those of the block and new ones.

        The next round of `idle` measures its checks.

        The new data qubits begin in Bell pairs, if X and Z checks act on the same qubits in both
        codes, as in color codes, and in the states 0 and + in all others. They are chosen so that
        the logical qubits survive, which is proved, and that many of the new checks have a certain
        outcome in the first round.

        Args:
            code: The larger code, with as many logical qubits.
            places: The number in the new code of every data qubit of the old one. It is known for
                two color codes and for two surface codes: they have a corner in common.
        """
        self._mine(block)
        css_code(code, "Program.grow")
        if block.magic:  # the signs of the old checks cannot be repaired in the larger code
            self._correct(block)
        old, found = block._patch, growth(block.code, code, places, block._patch.pairs)
        data = np.full(code.n, -1)
        data[found.places] = old.data
        data[data < 0] = self._new(code.n - old.code.n)
        inside = {q: i for i, q in enumerate(found.places.tolist())}
        free = list(range(len(old.labels)))
        kept: list[int] = []
        # an old check that grows keeps its ancilla
        for kind, rows in enumerate((code.hx, code.hz)):
            for row in rows:
                mine = {inside[q] for q in np.flatnonzero(row).tolist() if q in inside}
                same = [
                    i
                    for i in free
                    if old.labels[i][1] == kind and {*np.flatnonzero(old.steps[i]).tolist()} <= mine
                ]
                kept.append(int(old.ancillas[same[0]]) if same else -1)
                free = [i for i in free if i not in same[:1]]
        ancillas = np.array(kept)
        ancillas[ancillas < 0] = self._new(int((ancillas < 0).sum()))
        block._patch = patch = _Patch(
            code, data, ancillas, _More(self._new, old.more.qubits), found.logicals, old
        )
        x, z, pairs = data[found.x], data[found.z], data[found.pairs]
        self._waiting += [
            ("RX", np.append(x, pairs[:, 0])),
            ("R", np.append(z, pairs[:, 1])),
            ("CX", pairs.ravel()),
        ]
        singles = [
            (operator_on(letter, some), (int(some[0]), "XZ".index(letter)))
            for letter, sets in (("X", x[:, None]), ("Z", z[:, None]), ("X", pairs), ("Z", pairs))
            for some in sets
        ]
        self._known.learn((operator, frozenset(), label) for operator, label in singles)
        if block._sure is not None:
            block._sure += [operator for operator, _ in singles]
        name = next((name for name, (*_, other) in self._parts.items() if other is old), block.name)
        self._parts.pop(name, None)
        self._draw(name, np.concatenate([data, ancillas]), patch, code.positions)

    # Measurements

    @_step
    def surgery(
        self,
        product: Any,
        *factors: Any,
        rounds: int,
        width: int | None = None,
        region: CheckMatrices | None = None,
        places: Sequence[int] | None = None,
    ) -> None:
        """Measure a product of logical operators, such as ``p.surgery("ZZ", a, b, rounds=5)``, and
        keep the logical qubits.

        The blocks are joined to one code for this number of rounds, and cut apart again. All other
        blocks idle. The outcome is the product of many checks, each of which is random. Several
        surgeries at the same time are a list of tuples: ``p.surgery(("ZZ", a, b), ("XX", c, d),
        rounds=5)``.

        Args:
            product: A letter for each factor: only X, or only Z.
            factors: Blocks with one logical qubit, or logical qubits such as ``a[3]``.
            rounds: The more rounds, the less likely is a wrong outcome.
            width: For surface codes: how many columns of new qubits are between the blocks. By
                default 1 or 2 for two of them, and 2 d - 1 for more blocks of distance d. A chain
                of errors across this strip is a logical error, and a fault on an ancilla can be two
                of its links. So a strip of width d is smaller, but the distance of the circuit is
                only about d / 2 then.
            region: The joined code, if you want another one than the package finds, for example a
                bridge around other patches. It is refused unless it measures the product and
                nothing else.
            places: The number in the region of every data qubit of the blocks. By default these are
                its first qubits, block after block, and the others are new.
        """
        products = [(product, *factors)] if isinstance(product, str) else [product, *factors]
        if not all(isinstance(one, (tuple, list)) and len(one) for one in products):
            raise TypeError(
                'write p.surgery("ZZ", a, b, rounds=5) for one product, and tuples such as '
                '("ZZ", a, b) for several'
            )
        if width is not None and (
            not isinstance(width, Integral) or isinstance(width, bool) or width < 1
        ):
            raise ValueError(f"width must be a positive number of columns, or None, not {width!r}")
        if region is not None:
            css_code(region, "region=")
        regions: list[tuple[str, list[LogicalQubit]]] = []
        blocks: list[Block] = []
        for kind, *given in products:
            some = _logical_qubits(given)
            if (
                not isinstance(kind, str)
                or len(kind) != len(some)
                or kind not in ("X" * len(some), "Z" * len(some))
                or not some
            ):
                raise ValueError(
                    'a product has one letter for each factor, all X or all Z, such as "ZZ" for '
                    f"two of them, not {kind!r} for {len(some)}"
                )
            blocks += dict.fromkeys(x.block for x in some)
            if len(set(some)) < len(some):
                raise ValueError("a logical qubit is there twice")
            regions.append((kind[0], some))
        self._mine(*blocks)
        if (
            region is None
            and places is not None
            or region is not None
            and (width is not None or len(regions) > 1)
        ):
            raise ValueError(
                "a region is for one product, and has no width. places belong to a region"
            )
        patches = [b._patch for b in self.blocks if not any(b is x for x in blocks)]
        new: dict[int, str] = {}
        for kind, some in regions:
            patch, extra = self._join(kind, some, width, region, places)
            patches.append(patch)
            new |= dict.fromkeys(extra.tolist(), "X" if kind == "Z" else "Z")
        for letter in "XZ":
            if mine := [q for q, x in new.items() if x == letter]:
                self._waiting.append(("RX" if letter == "X" else "R", np.array(mine)))
        self._known.learn(
            (BITS[x] << 2 * q, frozenset(), (q, "XZ".index(x))) for q, x in new.items()
        )
        self._rounds(patches, rounds)
        self._readout(new)
        for kind, some in regions:
            self.logical.append(
                "MPP",
                stim.target_combined_paulis(
                    [stim.target_pauli(x.block.first + x.index, kind) for x in some]
                ),
            )

    @_step
    def check(
        self, product: str, *factors: Any, times: int = 1, scheme: Any = "shor", detect: bool = True
    ) -> None:
        """Measure a product of logical operators with ancillas that are coupled to all its data
        qubits: ``p.check("X", a)``, ``p.check("ZZ", a, b)``. The blocks keep their codes, and all
        others wait. Nothing protects the outcome, so measure it several times, or discard the shot
        if it is wrong.

        This is how a magic state is verified. ``p.check("Y", a)`` measures an S state, and
        ``p.check("T", a)`` a T state: the logical operator (X + Y) / sqrt(2), whose value is +1 for
        T|+>. For both, the block needs a code whose X checks are its Z checks, such as
        `color_code`, and the measurement acts on all its data qubits, between S gates and their
        inverses for Y, and between T gates and their inverses for T.

        With T gates the signs of the checks matter. So before the first check of a T state, Pauli
        gates that depend on the outcomes set them all to +1, as in a laboratory. These gates need
        no time and have no noise.

        Args:
            product: A letter X, Y or Z for each factor, or "T" alone.
            factors: Blocks with one logical qubit, or logical qubits such as ``a[3]``.
            times: So often the product is measured, before the gates are undone.
            scheme: How, see `scalerqec.schemes`: "shor" with a cat state that is verified, "flag",
                ``shor(2)``, or your own. "standard" with a single ancilla is cheap, but one fault
                on it can change many data qubits.
            detect: An outcome that is certain becomes a detector with the tag "check". Otherwise it
                is an observable.
        """
        some = _logical_qubits(factors)
        if (
            not isinstance(product, str)
            or len(product) != len(some)
            or not some
            or product != "T"
            and {*product} - {*"XYZ"}
        ):
            raise ValueError(
                'a product has one letter X, Y or Z for each factor, or it is "T" for one block, '
                f"not {product!r} for {len(some)}"
            )
        if len(set(some)) < len(some):
            raise ValueError("a logical qubit is there twice")
        if not isinstance(times, Integral) or isinstance(times, bool) or times < 1:
            raise ValueError(f"times must be a positive integer, not {times!r}")
        if isinstance(scheme := named(scheme), OnBlocks):
            raise ValueError(f"{scheme.name} measures all checks of a code, and not one product")
        blocks = list(dict.fromkeys(x.block for x in some))
        self._mine(*blocks)
        if product == "T":
            if blocks[0]._sure is None:
                raise ValueError('only a block that began in the state "T" can be checked for it')
            self._correct(blocks[0])
        x_part = np.zeros(self._qubits, bool)
        z_part = x_part.copy()
        for letter, (block, i) in zip(product, some):
            for kind, part in ("X", x_part), ("Z", z_part):
                if letter in (kind, "Y", "T"):
                    code = block.code
                    row = (
                        np.ones(code.n, int)
                        if letter in "YT" and self_dual(code)
                        else lightest(code, kind, block._patch.pairs["XZ".index(kind)][i])
                    )
                    part[block.qubits[np.flatnonzero(row)]] ^= True
        kind = "X" if x_part.any() else "Z"
        self._weight = int((x_part | z_part).sum())
        both, only_z = np.flatnonzero(x_part & z_part), np.flatnonzero(z_part & ~x_part)
        there: list[Layer] = [("S_DAG", both[:, None])] if len(both) else []
        if product == "T":
            block, inverse = blocks[0], halves(blocks[0].code)
            there = [
                ("S_DAG[T]", block.qubits[~inverse, None]),
                ("S[T]", block.qubits[inverse, None]),
            ]
        if kind == "X" and len(only_z):
            there.append(("H", only_z[:, None]))
        self._single(
            blocks,
            kind,
            np.flatnonzero(x_part | z_part),
            scheme,
            times,
            [layer for layer in there if len(layer[1])],
            detect,
        )
        for _ in range(times):
            self.logical.append(
                "MPP",
                stim.target_combined_paulis(
                    [
                        stim.target_pauli(x.block.first + x.index, "Y" if letter == "T" else letter)
                        for letter, x in zip(product, some)
                    ]
                ),
            )

    def _single(
        self,
        blocks: list[Block],
        kind: str,
        places: Matrix,
        scheme: Gadgets,
        times: int,
        there: list[Layer],
        detect: bool,
    ) -> None:
        """Gates, the measurement of the product of these qubits, and the inverse gates."""
        known, patch = self._known, blocks[0]._patch
        round_ = patch.single(scheme, kind, places, int(patch.ancillas[0]))
        cycle, ancillas = Cycle([round_], False), {int(q) for q in round_.ancillas}
        if cycle.frames and any("[T]" in name for name, _ in there):
            raise ValueError(
                f"{scheme.name} leaves Pauli errors that its outcomes tell, and between T gates "
                "these are no Pauli errors"
            )
        self._reset()
        if there:
            if self._busy or self._busy is None:
                self._tick()
            for gate, rows in there:
                self._add(gate, rows.ravel())
            known.gate(_conjugation(there))
        operator, label = operator_on(kind, places), (int(patch.ancillas[0]), 0)
        self._open(cycle, ancillas)
        for i in range(times):
            self._lines += cycle.end() if i == times - 1 else cycle.again()
            self._records += cycle.size
            outcome = frozenset(self._records + r for r in cycle.reads[0])
            if (certain := known.ask(operator, outcome)) is not None:
                if detect:
                    self._detect([Certain(certain, label)], "check")
                    self._detected += 1
                else:
                    known.observables.append(certain)
            self._detect(
                (
                    Certain(frozenset(self._records + r for r in some), (*label, number))
                    for _, number, some in cycle.flags
                ),
                "flag",
            )
            for place, hit in cycle.frames:
                known.hit(hit, [self._records + place])
            self._lines.append("SHIFT_COORDS(0, 1, 0)")
        self._busy = set(ancillas)
        if there:
            back = [(INVERSE[gate], rows) for gate, rows in there]
            for gate, rows in back:
                self._add(gate, rows.ravel())
            known.gate(_conjugation(back))
            self._busy = None

    def _correct(self, block: Block) -> None:
        """Pauli gates that set all checks of a block in the state T to +1, where the preparation
        has not done this.
        """
        patch, sure = block._patch, Span(block._sure or ())
        told = {x: c.records for x, c in self._known.checks.items() if c.records is not None}
        lines: list[str] = []
        corrected: list[tuple[int, frozenset[int]]] = []
        if any(x not in told for x in patch.operators):
            raise ValueError(
                f"measure the checks of {block.name} first, with p.idle(1): with T gates their "
                "signs matter"
            )
        random = [i for i, x in enumerate(patch.operators) if sure.add(x)]
        numbers = {
            i: n
            for z in (0, 1)
            for n, i in enumerate(i for i, (_, kind) in enumerate(patch.labels) if kind == z)
        }
        for z, kind in enumerate("XZ"):
            mine = [i for i in random if patch.labels[i][1] == z]
            for i, row in zip(
                mine, undo(patch.code, patch.pairs, kind, [numbers[i] for i in mine])
            ):
                outcomes, places = (
                    told[patch.operators[i]],
                    patch.data[np.flatnonzero(row)].tolist(),
                )
                lines += [
                    f"C{'ZX'[z]} " + " ".join(f"rec[{r - self._records}] {q}" for q in places)
                    for r in sorted(outcomes)
                ]
                corrected.append((operator_on("ZX"[z], places), outcomes))
        if lines:
            self._tick()
            self._lines += lines
        for operator, outcomes in corrected:
            self._known.hit(operator, outcomes)
        block._sure = list(patch.operators)

    def _ideal(self, block: Block) -> frozenset[int]:
        """The last test of a T state: the same measurement as in `check`, but perfect.

        Returns the outcomes with a certain sum.
        """
        sure, inverse, certain = block._sure, halves(block.code), None
        self._correct(block)
        block._sure = sure  # the program can go on after this
        for names in ("S_DAG[T ideal]", "S[T ideal]"), ("S[T ideal]", "S_DAG[T ideal]"):
            layers: list[Layer] = [
                (name, block.qubits[some, None])
                for name, some in zip(names, (~inverse, inverse))
                if some.any()
            ]
            self._lines += [
                f"{name} {' '.join(map(str, rows.ravel().tolist()))}" for name, rows in layers
            ]
            self._known.gate(_conjugation(layers))
            if names[0] == "S_DAG[T ideal]":
                operator = operator_on("X", block.qubits)
                certain = self._known.ask(operator, frozenset([self._perfect([operator])]))
        if certain is None:
            raise ValueError(
                f"{block.name} began as a T state, but it is none any more. A program can keep, "
                "grow and check it, and measure it"
            )
        return certain

    def _join(
        self,
        kind: str,
        some: list[LogicalQubit],
        width: int | None,
        region: CheckMatrices | None,
        places: Sequence[int] | None,
    ) -> tuple[_Patch, Matrix]:
        """One patch for all these blocks, and its new data qubits."""
        blocks = list(dict.fromkeys(x.block for x in some))
        operators = [
            b._patch.pairs["XZ".index(kind)][[x.index for x in some if x.block is b]].sum(
                axis=0, dtype=np.uint8
            )
            % 2
            for b in blocks
        ]
        given = (
            None
            if region is None
            else (
                region.hx.tobytes(),
                region.hz.tobytes(),
                None if places is None else tuple(places),
            )
        )
        key = (
            kind,
            width,
            given,
            tuple((b._patch, row.tobytes()) for b, row in zip(blocks, operators)),
        )
        if key not in self._regions:
            codes = [b.code for b in blocks]
            (code, extra, old), stand = (
                placed(kind, codes, operators, width)
                if region is None
                else (by_region(kind, codes, operators, region, places), None)
            )
            new = self._new(extra)
            data = np.concatenate([*(b.qubits for b in blocks), new])
            ancillas = np.array([blocks[i]._patch.ancillas[j] if i >= 0 else -1 for i, j in old])
            missing = ancillas < 0
            ancillas[missing] = more = self._new(int(missing.sum()))
            self._regions[key] = patch, *_ = (
                _Patch(
                    code,
                    data,
                    ancillas,
                    _More(self._new, [q for b in blocks for q in b._patch.more.qubits]),
                ),
                new,
                stand,
            )
            where = (
                None
                if code.positions is None
                else np.asarray(code.positions)[
                    [*range(code.n - extra, code.n), *(code.n + np.flatnonzero(missing))]
                ]
            )
            self._draw(
                f"surgery {kind * len(blocks)} of {', '.join(b.name for b in blocks)}",
                np.concatenate([new, more]),
                patch,
                where,
            )
        patch, extra_, stand = self._regions[key]
        self._joined.append(
            Joined(
                kind,
                tuple(some),
                tuple(b.name for b in blocks),
                tuple(operators),
                patch.code,
                np.concatenate([patch.data, patch.ancillas]),
                stand,
            )
        )
        return patch, extra_

    @_step
    def measure(self, block: Block, basis: str, detect: bool = False) -> None:
        """Measure all data qubits of a block in the basis "X" or "Z", and with them its logical
        qubits. After that the block is gone.

        Args:
            detect: Logical outcomes that are certain become detectors, and not observables. This is
                for blocks that help, such as one that verifies another one: a wrong outcome is no
                failure of the program then, but tells about the errors.
        """
        self._mine(block)
        if basis not in ("X", "Z"):
            raise ValueError(f'basis must be "X" or "Z", not {basis!r}')
        self._reset()
        self.blocks = [b for b in self.blocks if b is not block]
        block.open = False
        observables = self._known.observables
        before = len(observables)
        self._readout(dict.fromkeys(block.qubits.tolist(), basis))
        if detect:
            self._detected += len(observables) - before
            self._detect(Certain(records, None) for records in observables[before:])
            del observables[before:]
        self.logical.append(
            "MX" if basis == "X" else "M", range(block.first, block.first + block.k)
        )
        if self._stock is not None:
            self._stock.append((block._patch, block.first))

    def _readout(self, bases: dict[int, str]) -> None:
        outcomes: dict[int, tuple[int, int]] = {}
        for basis in "XZ":
            mine = [q for q, x in bases.items() if x == basis]
            self._add("MX" if basis == "X" else "M", mine)
            outcomes |= {q: (BITS[basis], self._records + i) for i, q in enumerate(mine)}
            self._records += len(mine)
        patches = [b._patch for b in self.blocks]
        self._detect(
            self._known.read(
                outcomes,
                [x for p in patches for x in p.operators],
                [x for p in patches for x in p.logicals],
            )
        )

    @_step
    def postselect(self, *what: Any) -> None:
        """Discard a shot if something in the program so far goes wrong: "detectors", if any of them
        fires, and "outcomes", if one of the logical outcomes that are certain is wrong after the
        correction, as in a distillation. Without a word: both. Other words are tags of detectors:
        "flag" for those of flags, "check" for those of `check`, "verify" for those that verify the
        ancilla blocks of a scheme, or your own of `tagged`. "end" is for the detectors of the
        perfect measurement of all checks that ends the test of an output, whatever comes before it.
        A condition, such as `scalerqec.postselection.gap_below` or a function of your own, sees the
        whole program, whenever it is given. The logical error rate is that of the other shots, and
        `kept` in the answer says how many these are.
        """
        text = "\n".join(self._lines)
        new: Sequence[int | str | Discard]
        for word in what or ("detectors", "outcomes"):
            if not isinstance(word, str):
                new = listed([word])
            elif word == "detectors":
                new = detectors_with(text, word)
            elif word == "end":
                new = ["end"]
            elif word == "outcomes":
                new = [f"L{i}" for i in range(len(self._known.observables))]
            elif not (new := detectors_with(text, word)):
                raise ValueError(
                    'post-selection is on "detectors", "outcomes" or on detectors with a tag, but '
                    f"none has the tag {word!r} so far"
                )
            self.postselected = list(dict.fromkeys([*self.postselected, *new]))

    def selected(
        self, circuit: stim.Circuit, postselect: Iterable[Any] = ()
    ) -> tuple[int | str | Discard, ...]:
        """All that discards a shot of the finished circuit: what the program says, and these
        entries. Detectors have their numbers in place of their tags.
        """
        chosen = resolved(dict.fromkeys([*self.postselected, *postselect]), str(circuit))
        if (magic := [block.name for block in self.blocks if block.magic]) and sum(
            isinstance(x, int) for x in chosen
        ) < len(detectors_with(circuit, "detectors")):
            raise ValueError(
                f"{magic[0]} is a T state, and a correction that a decoder finds would have to be "
                "applied before the last measurement of the state, which is not done here. So "
                "discard a shot "
                'if any detector fires, with p.postselect("detectors", "end") after all other '
                'operations, or begin with "S" instead of "T": then a decoder can correct errors'
            )
        return chosen

    # The result

    def cost(self) -> Cost:
        """How many qubits the program needs at the same time, and for how long."""
        return cost(self.circuit())

    def circuit(self) -> stim.Circuit:
        """The circuit, with detectors and observables.

        The outputs are measured perfectly; the program can go on after this. What discards a shot
        is not in the circuit: `logical_error_rate` takes the program itself, and so do `sweep` and
        `threshold` with ``noise=``.
        """
        return self._finished()[0]

    def flows(self) -> list[str]:
        """What every observable tests, such as "X_a -> X_a*X_b": the operator X_a of the input has
        become X_a*X_b, up to a sign that the outcomes tell. "Z_a*Z_b -> 1" is an operator whose
        value was measured, and "1 -> 1" are outcomes that depend on each other. "1 -> (X+Y)_a" is
        a T state: the operator is (X + Y) / sqrt(2).
        """
        return [
            f"{self._text(before)} -> {self._text(after)}" for before, after in self._finished()[1]
        ]

    def _text(self, pattern: int) -> str:
        letters = [
            LETTER.get((pattern >> i & 1) + 2 * (pattern >> (self._k + i) & 1), "")
            for i in range(self._k)
        ]
        for block in self.blocks:
            if block.magic and letters[block.first] == "Y":
                letters[block.first] = "(X+Y)"
        return "*".join(f"{x}_{name}" for x, name in zip(letters, self._names) if x) or "1"

    def _finished(self) -> tuple[stim.Circuit, list[tuple[int, int]]]:
        """The circuit, and for every observable the operators of the logical qubits at the
        beginning and at the end that it compares.
        """
        p = copy.copy(self)
        p._lines, p._known, p._waiting, p._busy = (
            list(self._lines),
            self._known.copy(),
            list(self._waiting),
            None if self._busy is None else set(self._busy),
        )
        p._reset()
        known, found = p._known, []
        observables = [(records, 0, 0) for records in known.observables]
        if p.blocks:
            patches = [b._patch for b in p.blocks]
            p._lines.append("TICK")
            operators, labels = (
                [x for q in patches for x in q.operators],
                [x for q in patches for x in q.labels],
            )
            logicals = [x for q in patches for x in q.logicals]
            first = p._perfect(operators)
            p._detect(
                known.measure(operators, [[r] for r in range(first, p._records)], labels, logicals),
                "end" * ("end" in p.postselected),
            )
        meaning = clashes([x for b in p.blocks for x in b._patch.logicals])
        for b in p.blocks:
            if b._sure is not None:
                observables.append((p._ideal(b), 0, 1 << b.first | 1 << (p._k + b.first)))
        # first the X operators of the inputs
        ends = sorted([*known.told, *known.logic], key=lambda x: self._before(x.operator))
        if any(after for *_, after in observables):  # nothing twice
            tested = Span(after << 2 * p._k for *_, after in observables)
            ends = [
                x
                for x in ends
                if tested.add(
                    self._before(x.operator)
                    | self._after(meaning(x.operator & ~known.references)) << 2 * p._k
                )
            ]
        if ends:
            first = p._perfect([x.operator for x in ends])
            for i, x in enumerate(ends):
                observables.append(
                    (
                        x.records | {first + i},
                        self._before(x.operator),
                        self._after(meaning(x.operator & ~known.references)),
                    )
                )
        for i, (records, before, after) in enumerate(observables):
            p._lines.append(
                f"OBSERVABLE_INCLUDE({i}) "
                + " ".join(f"rec[{r - p._records}]" for r in sorted(records))
            )
            found.append((before, after))
        parts = list(self._drawn().values())
        corners = shelves(
            [tuple(np.ptp(where, axis=0)) if len(where) else (0.0, 0.0) for _, where in parts]
        )
        body = stim.Circuit("\n".join(p._lines))
        there = [*_named(body)]  # an ancilla that no round has used has no place
        used = [
            (corner, np.isin(mine, there), mine, at) for corner, (mine, at) in zip(corners, parts)
        ]
        circuit = (
            stim.Circuit(
                "\n".join(
                    line
                    for corner, some, mine, at in used
                    for line in coordinates(mine[some].tolist(), at[some] + corner)
                )
            )
            + body
        )
        self._prove(circuit, found)
        return circuit, found

    def _before(self, operator: int) -> int:
        """The logical operator at the beginning, from the reference qubits: bit i for X_i, and bit
        k + i for Z_i, if there are k logical qubits.
        """
        pattern = 0
        for q in qubits(operator & self._known.references):
            letter, i = operator >> 2 * q & 3, self._inputs[q]
            pattern |= (letter & 1) << i | (letter >> 1) << (self._k + i)
        return pattern

    def _after(self, bits: int) -> int:
        """The logical operator at the end, from the logical operators of all blocks with which it
        clashes.
        """
        pattern, at = 0, 0
        for b in self.blocks:
            for i in range(b.k):
                pattern |= (bits >> (at + b.k + i) & 1) << (b.first + i) | (
                    bits >> (at + i) & 1
                ) << (self._k + b.first + i)
            at += 2 * b.k
        return pattern

    def _prove(self, circuit: stim.Circuit, found: list[tuple[int, int]]) -> None:
        """Compare the circuit with the program on perfect logical qubits."""
        try:
            circuit.detector_error_model()
        except ValueError as error:
            raise RuntimeError(
                "Stim says that some detectors or observables are not certain. This is a bug, "
                f"please report it: {error}"
            ) from None
        # a measured qubit has no output
        kept = sum(
            (1 << i | 1 << (self._k + i))
            for b in self.blocks
            for i in range(b.first, b.first + b.k)
        )
        ideal, ours = Span(), Span()
        for flow in self.logical.flow_generators():
            ideal.add(
                _pattern(flow.input_copy(), self._k)
                | (_pattern(flow.output_copy(), self._k) & kept) << 2 * self._k
            )
        links = [(before, after) for before, after in found if before or after]
        for before, after in links:
            ours.add(before | after << 2 * self._k)
        bell = stim.Circuit(
            "\n".join(f"H {self._k + i}\nCX {self._k + i} {i}" for i in self._inputs.values())
        )
        # sums of the outcomes of the logical measurements
        certain = (bell + self.logical).count_determined_measurements()
        same = len(links) == len(ours.pivots) == len(ideal.pivots) and not any(
            ideal.reduce(x)[0] for x in ours.basis()
        )
        if not same or len(found) - len(links) + self._detected != certain:
            if self._raw:
                raise ValueError(
                    "the circuit does not do what the program says. The data qubits of "
                    f"{' and '.join(self._raw)} begin in states of their own, and only a round of "
                    "checks makes a state of the code of them: is there one, such as p.idle(1), "
                    "before the block is used or measured? If so, this is a bug, please report it"
                )
            raise RuntimeError(
                "the circuit does not do what the program says. This is a bug, please report it"
            )
        # Stim has taken T gates for S gates. A simulator for T gates has the last word
        if "[T" in (text := str(circuit)):
            from .leakage import model

            try:
                random = any(flips.any() for flips in model(text).sample(256, seed=0))
            except ValueError as error:
                random = "random" in str(error)
                if not random:
                    raise
            if random:
                raise ValueError(
                    "with T gates, some detectors or observables are random even without noise. A "
                    "program can keep, grow, check and measure a T state, but most gates "
                    "and surgeries need corrections by S gates that depend on outcomes. Use the "
                    "state S in place of T for them"
                )


def _named(circuit: stim.Circuit) -> set[int]:
    """The qubits with an instruction."""
    found: set[int] = set()
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            found |= _named(op.body_copy())
        elif op.name not in ("DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS", "TICK"):
            found |= {t.value for t in op.targets_copy() if t.qubit_value is not None}
    return found


def _logical_qubits(factors: Iterable[Any]) -> list[LogicalQubit]:
    """The factors of a product. A block with one logical qubit stands for this qubit."""
    found = [x[0] if isinstance(x, Block) and x.k == 1 else x for x in factors]
    for x in found:
        if not isinstance(x, LogicalQubit):
            raise TypeError(
                f"{x!r} is no logical qubit: a block with several needs a number, as in a[0]"
            )
    return found


def _free(name: str, taken: Iterable[str]) -> str:
    """This name, or with a number if there is one like it already."""
    return next(
        some for some in chain([name], (f"{name} ({i})" for i in count(2))) if some not in taken
    )


# Logical operators as patterns: bit i for X_i and bit k + i for Z_i


def _pattern(pauli: stim.PauliString, k: int) -> int:
    return sum(
        1 << i | (0 if p == 1 else 1 << (k + i)) if p in (1, 2) else 1 << (k + i)
        for i, p in enumerate(pauli)
        if p
    )


def _patterns(circuit: stim.Circuit, k: int) -> list[int]:
    """What the gates make of X_0, X_1, ... and Z_0, Z_1, ..."""
    tableau = (circuit + stim.Circuit(f"I {k - 1}")).to_tableau()
    return [
        _pattern(output(i), k) for output in (tableau.x_output, tableau.z_output) for i in range(k)
    ]


def _pauli(pattern: int, k: int) -> stim.PauliString:
    return stim.PauliString(
        "".join("_XZY"[(pattern >> i & 1) + 2 * (pattern >> (k + i) & 1)] for i in range(k))
    )


def _clifford(patterns: list[int], k: int) -> stim.Circuit:
    """Gates that do this."""
    paulis = [_pauli(p, k) for p in patterns]
    tableau = stim.Tableau.from_conjugated_generators(xs=paulis[:k], zs=paulis[k:])
    # Stim writes H H for doing nothing
    return stim.Circuit() if tableau == stim.Tableau(k) else tableau.to_circuit()


def _conjugation(layers: list[Layer]) -> Callable[[int], int]:
    """The function P -> U P U^-1."""
    steps = []
    for name, rows in layers:
        tableau = stim.gate_data(name.split("[")[0]).tableau
        # For X and for Z on every place of the gate: the letters that they become, on their places
        images = [
            [
                [(i, BITS["IXYZ"[p]]) for i, p in enumerate(output(j)) if p]
                for output in (tableau.x_output, tableau.z_output)
            ]
            for j in range(len(tableau))
        ]
        steps.append(({q: (row, j) for row in rows.tolist() for j, q in enumerate(row)}, images))

    def image(operator: int) -> int:
        for where, images in steps:
            before = operator
            for q in qubits(before):
                if q in where:
                    row, j = where[q]
                    letter = before >> 2 * q & 3
                    operator ^= letter << 2 * q
                    for bit, image in enumerate(images[j]):
                        if letter >> bit & 1:
                            for i, new in image:
                                operator ^= new << 2 * row[i]
        return operator

    return image
