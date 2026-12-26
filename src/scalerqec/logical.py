"""Logical operations on blocks of a code: transversal gates, lattice surgery, and protocols that are made of them.

.. code-block:: python

    from scalerqec import Program, SD6NoiseModel, codes, logical_error_rate

    p = Program()
    a, b = p.block(codes.surface_code(5)), p.block(codes.surface_code(5))
    p.idle(5)                                # five rounds of all checks
    p.cx(a, b)                               # a transversal gate
    p.idle(5)
    print(logical_error_rate(p, noise=SD6NoiseModel(0.001)))

A program is a sequence of codes. A round measures the checks that hold now, and everything else only changes which checks these
are: a gate maps them to others, a surgery joins two blocks to one, and a measurement takes a block away. So detectors and
observables need not be written down. They are found by following what is known about every check (see `QEC.tracking`).

**What is tested.** A block that is prepared in the state "0" or "+" and measured in the end gives observables for the outcomes that
the program promises. A block without a state is an input: it is entangled with perfect reference qubits, and the test covers all
input states. A block that is not measured is an output, which is compared by perfect measurements. So a program with nothing but
``p.cx(a, b)`` between two rounds is the test of a CNOT gate, with four observables: X_a -> X_a X_b, X_b -> X_b, Z_a -> Z_a, Z_b -> Z_a Z_b.

**What is checked.** A gate is accepted only if it maps the checks of the code to products of its checks, and acts on the logical
qubits as its name says. `Program.circuit` compares the finished circuit with `Program.logical`, the same program on perfect
logical qubits: both must have the same stabilizer flows, which decide what a circuit of Clifford gates and measurements
does. Stim, which shares no code with this file, has to agree that all detectors and observables are certain.

Pauli corrections, such as those after a surgery or a teleportation, need no gates. The outcomes on which they depend are in the
observables.
"""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from functools import cache
from itertools import count, groupby
from numbers import Integral
from typing import Any, NamedTuple

import numpy as np
import stim

from .QEC.families import surface_code
from .QEC.ldpc import CheckMatrices, Cycle, Matrix, _checked, _proven, _x_then_z, logical_operators
from .QEC.tracking import BITS, Certain, Known, Span, Tracker, clashes, qubits

__all__ = ["Block", "LogicalQubit", "Program"]

Layer = tuple[str, Matrix]  # the name of a gate, and a row of qubits for each time that it is used
LETTER = {bits: letter for letter, bits in BITS.items()}


class LogicalQubit(NamedTuple):
    """The logical qubit number ``index`` of a block."""

    block: Block
    index: int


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

    @property
    def code(self) -> CheckMatrices:
        return self._patch.code

    @property
    def qubits(self) -> Matrix:
        return self._patch.data

    @property
    def k(self) -> int:
        return len(self._patch.pairs[0])

    def __getitem__(self, index: int) -> LogicalQubit:
        if not isinstance(index, Integral) or not 0 <= index < self.k:
            raise IndexError(f"{self.name} has the logical qubits 0 to {self.k - 1}, not {index!r}")
        return LogicalQubit(self, int(index))

    def __repr__(self) -> str:
        return f"<block {self.name}: {self.code}>"


class _Patch:
    """Checks that are measured together, on their qubits in the circuit: those of a block, or of several blocks during a surgery."""

    def __init__(self, code: CheckMatrices, data: Matrix, ancillas: Matrix, pairs: tuple[Matrix, Matrix] | None = None) -> None:
        hx, hz = _checked(code.hx, code.hz)
        steps = _x_then_z(hx, hz) if code.schedule is None else _proven(hx, hz, code.schedule)
        self.code, self.data, self.ancillas = code, np.asarray(data), np.asarray(ancillas)
        self.pairs = logical_operators(hx, hz) if pairs is None else pairs  # logical X and logical Z operators, as rows
        self.is_x = np.arange(len(steps)) < len(hx)
        check, qubit = np.nonzero(steps)
        self.gates = check, self.data[qubit], steps[check, qubit]
        self.operators = [self.operator("ZX"[int(x)], row) for x, row in zip(self.is_x, steps)]
        self.labels = [(int(a), int(not x)) for a, x in zip(self.ancillas, self.is_x)]
        self.logicals = [self.operator(kind, row) for kind, rows in zip("XZ", self.pairs) for row in rows]

    def operator(self, kind: str, row: Matrix) -> int:
        return sum(BITS[kind] << 2 * q for q in self.data[np.flatnonzero(row)].tolist())


class Program:
    """Logical operations, one after the other, as a circuit without noise. Give it to `logical_error_rate` with a noise model.

    Args:
        common_readout: When the ancillas are measured and reset, as for `codes.css_memory`.

    Attributes:
        blocks: The blocks that exist now.
        logical: The same program on perfect logical qubits, as a circuit of Stim.
    """

    def __init__(self, *, common_readout: bool | str = False) -> None:
        if common_readout not in (False, True, "two steps"):
            raise ValueError(f'common_readout must be False, True or "two steps", not {common_readout!r}')
        self.common_readout = common_readout
        self.blocks: list[Block] = []
        self.logical = stim.Circuit()
        self._known = Tracker()
        self._lines: list[str] = []
        self._records = self._qubits = self._k = 0  # outcomes, qubits and logical qubits so far
        self._busy: set[int] | None = set()  # the qubits that have something to do in the time step that is being written. None: it is full
        self._waiting: list[tuple[str, Matrix]] = []  # data qubits that must be reset before the next round
        self._ready: dict[str, tuple[int, str]] = {}  # with a common readout: the ancillas that were measured last, the line, and the basis
        self._names: list[str] = []  # of all logical qubits, by their number in `logical`
        self._inputs: dict[int, int] = {}  # reference qubits, and the logical qubits that they belong to
        self._cycles: dict[tuple[_Patch, ...], Cycle] = {}
        self._regions: dict[Any, tuple[_Patch, Matrix]] = {}

    # Blocks

    def block(self, code: CheckMatrices, state: str | None = None, name: str | None = None) -> Block:
        """New logical qubits.

        Args:
            code: Any CSS code, for example ``codes.surface_code(5)``.
            state: "0" or "+": all its logical qubits begin in this state, which is prepared by a reset of all data qubits. None: the block is
                an input of the program, in an unknown state.
            name: By default q0, q1, ...
        """
        if state not in (None, "0", "+"):
            raise ValueError(f'the state of a block must be "0", "+" or None for an unknown one, not {state!r}')
        name = f"q{next(i for i in count(len(self.blocks)) if all(b.name != f'q{i}' for b in self.blocks))}" if name is None else str(name)
        if any(b.name == name for b in self.blocks):
            raise ValueError(f"there is a block with the name {name} already")
        checks = len(code.hx) + len(code.hz)
        patch = _Patch(code, self._new(code.n), self._new(checks))
        k = len(patch.pairs[0])
        if not k:
            raise ValueError("this code has no logical qubit")
        block, known = Block(name, self._k, patch), self._known
        self._k += k
        self._names += [name + (f"[{i}]" if k > 1 else "") for i in range(k)]
        if state is None:
            refs = self._new(k)
            self._inputs |= {int(r): block.first + i for i, r in enumerate(refs)}
            known.references |= sum(3 << 2 * int(r) for r in refs)
            pairs = [x | BITS[kind] << 2 * int(refs[i % k]) for i, (x, kind) in enumerate(zip(patch.logicals, "X" * k + "Z" * k))]
            first = self._perfect([*pairs, *patch.operators])
            known.logic += [Known(x, frozenset([first + i])) for i, x in enumerate(pairs)]
            known.checks |= {x: Certain(frozenset([first + 2 * k + i]), label) for i, (x, label) in enumerate(zip(patch.operators, patch.labels))}
            self.logical.append("I", range(block.first, block.first + k))
        else:
            kind = "XZ".index("Z" if state == "0" else "X")
            self._waiting.append(("RX" if state == "+" else "R", patch.data))
            known.logic += [Known(x, frozenset()) for x in patch.logicals[kind * k : kind * k + k]]
            known.checks |= {x: Certain(frozenset() if label[1] == kind else None, label) for x, label in zip(patch.operators, patch.labels)}
            self.logical.append("RX" if state == "+" else "R", range(block.first, block.first + k))
        self.blocks.append(block)
        return block

    def _new(self, number: int) -> Matrix:
        self._qubits += number
        return np.arange(self._qubits - number, self._qubits)

    def _mine(self, *blocks: Any) -> None:
        for block in blocks:
            if not isinstance(block, Block):
                raise TypeError(f"expected a block, which p.block(code) makes, not {type(block).__name__}")
            if not any(block is b for b in self.blocks):
                raise ValueError(f"the block {block.name} was measured before" if not block.open else f"the block {block.name} belongs to another program")
        if len({id(block) for block in blocks}) < len(blocks):
            raise ValueError(f"the block {blocks[0].name} is there twice")

    # The circuit

    def _add(self, name: str, targets: Iterable[int]) -> None:
        """An instruction, in the current time step if its qubits are free."""
        targets = [int(q) for q in targets]
        if targets:
            if self._busy is None or not self._busy.isdisjoint(targets):
                self._tick()
            self._busy.update(targets)
            self._lines.append(f"{name} {' '.join(map(str, targets))}")

    def _tick(self) -> None:
        self._lines.append("TICK")
        self._busy = set()

    def _perfect(self, operators: Sequence[int]) -> int:
        """Measure operators without noise. Returns the number of the first outcome."""
        self._lines.append("MPP[ideal] " + " ".join("*".join(f"{LETTER[x >> 2 * q & 3]}{q}" for q in qubits(x)) for x in operators))
        self._records += len(operators)
        return self._records - len(operators)

    def _detect(self, found: Iterable[Certain]) -> None:
        for records, label in found:
            place = f"({label[0]}, 0, {label[1]})" if label else ""
            self._lines.append(f"DETECTOR{place} " + " ".join(f"rec[{r - self._records}]" for r in sorted(records)))

    def _reset(self) -> None:
        for name, targets in self._waiting:
            self._add(name, targets)
        self._waiting.clear()

    def idle(self, rounds: int = 1) -> None:
        """Measure all checks of all blocks ``rounds`` times."""
        self._rounds([block._patch for block in self.blocks], rounds)

    def _rounds(self, patches: list[_Patch], rounds: int) -> None:
        if not isinstance(rounds, Integral) or isinstance(rounds, bool) or rounds < 1:
            raise ValueError(f"rounds must be a positive integer, not {rounds!r}")
        if not patches:
            raise ValueError("there is no block")
        cycle, lines = self._cycle(patches), self._lines
        ancillas = {int(q) for p in patches for q in p.ancillas}
        start = self._start(cycle.step(0))
        if start and (self._busy is None or not self._busy.isdisjoint(ancillas)):
            self._tick()
        self._reset()
        lines += [*start, "TICK", *cycle.step(1), "TICK"]
        operators = [x for p in patches for x in p.operators]
        labels = [label for p in patches for label in p.labels]
        logicals = [x for p in patches for x in p.logicals]
        now, checks = cycle.back.tolist(), len(operators)

        def one(steps: list[str]) -> None:
            lines.extend(steps)
            self._records += checks
            self._detect(self._known.measure(operators, [self._records + r for r in now], labels, logicals))
            lines.append("SHIFT_COORDS(0, 1, 0)")

        if rounds > 1:
            one(cycle.again())
        if rounds > 2:  # each check is compared with the round before
            again = [f"DETECTOR({a}, 0, {kind}) rec[{r}] rec[{r - checks}]" for (a, kind), r in zip(labels, now)]
            lines += [f"REPEAT {rounds - 2} {{", *cycle.again(), *again, "SHIFT_COORDS(0, 1, 0)", "}"]
            self._records += (rounds - 2) * checks
            self._known.checks = {x: Certain(frozenset([self._records + r]), label) for x, r, label in zip(operators, now, labels)}
        before = len(lines)
        one(cycle.end())
        self._busy = set(ancillas)
        if self.common_readout is True:
            self._ready = {q: (i, lines[i].split()[0][1:]) for i in range(before, len(lines)) if lines[i][0] == "M" for q in lines[i].split()[1:]}

    def _cycle(self, patches: list[_Patch]) -> Cycle:
        key = tuple(patches)
        if key not in self._cycles:
            offsets = np.cumsum([0, *(len(p.ancillas) for p in patches)])
            gates = tuple(np.concatenate([p.gates[i] + (offset if i == 0 else 0) for p, offset in zip(patches, offsets)]) for i in range(3))
            self._cycles[key] = Cycle(gates, np.concatenate([p.is_x for p in patches]), np.arange(self._qubits), np.concatenate([p.ancillas for p in patches]), self.common_readout)
        return self._cycles[key]

    def _start(self, resets: list[str]) -> list[str]:
        """The resets before the first round. With a common readout, ancillas that were measured last are reset by the same instruction if they are needed
        in the same basis. The others are left."""
        left = []
        for line in resets:
            name, *targets = line.split()
            done = {q for q in targets if self._ready.get(q, (0, None))[1] == name[1:]}
            for i in {self._ready[q][0] for q in done}:
                instruction, *measured = self._lines[i].split()
                runs = [" ".join([instruction.replace("M", "MR", 1) if again else instruction, *some]) for again, some in groupby(measured, done.__contains__)]
                self._lines[i] = "\n".join(runs)  # the outcomes stay in their order
            if targets := [q for q in targets if q not in done]:
                left.append(" ".join([name, *targets]))
        self._ready = {}
        return left

    # Transversal gates

    def cx(self, control: Block, target: Block) -> None:
        """A CNOT between all pairs of logical qubits with the same number, by one between all pairs of data qubits with the same number."""
        self._pairs("CX", control, target)

    def cz(self, a: Block, b: Block) -> None:
        """The same with CZ gates. It needs a code whose X checks are its Z checks, too."""
        self._pairs("CZ", a, b)

    def _pairs(self, name: str, a: Block, b: Block) -> None:
        self._mine(a, b)
        if len(a.qubits) != len(b.qubits) or a.k != b.k:
            raise ValueError(f"{a.name} and {b.name} have {len(a.qubits)} and {len(b.qubits)} data qubits: a transversal gate needs the same number")
        self._gate([(name, np.array([a.qubits, b.qubits]).T)], [a, b], [(name, i, a.k + i) for i in range(a.k)])

    def h(self, block: Block) -> None:
        """Hadamard gates on all data qubits: the logical gate on all logical qubits of the block.

        If X and Z checks act on the same qubits, as in a color code, the code stays the same. In all others they change places. A surface code
        with d x d qubits is turned by 90 degrees then; `turn` brings it back.
        """
        self._mine(block)
        old = block._patch
        code, new = old.code, None
        if not np.array_equal(code.hx, code.hz):
            code = CheckMatrices(code.hz, code.hx, None if code.schedule is None else code.schedule[::-1])
            new = {block: _Patch(code, old.data, np.concatenate([old.ancillas[~old.is_x], old.ancillas[old.is_x]]), old.pairs[::-1])}
        self._gate([("H", old.data[:, None])], [block], [("H", i) for i in range(block.k)], new)

    def s(self, block: Block, fold: Sequence[int] | None = None) -> None:
        """The logical gate S (or its inverse) on all logical qubits of a block.

        Args:
            fold: None: S gates on all data qubits, for codes whose X checks are their Z checks, too, such as `color_code`. For other codes a
                permutation of the data qubits that exchanges X and Z checks, as a list: the gates are CZ between q and fold[q], and S where
                fold[q] = q. For `planar_code(d)` it is found.
        """
        self._mine(block)
        code, data = block.code, block.qubits
        if fold is None:
            fold = np.arange(code.n) if np.array_equal(code.hx, code.hz) else _reflection(code)
        fold = np.asarray(fold)
        if fold.shape != (code.n,) or not np.array_equal(fold[fold], np.arange(code.n)):
            raise ValueError("fold must exchange pairs of data qubits: a list with fold[fold[q]] = q")
        q = np.arange(code.n)
        layers = [("S", data[q[fold == q], None]), ("CZ", np.array([data[q[fold > q]], data[fold[fold > q]]]).T)]
        self._gate([layer for layer in layers if len(layer[1])], [block], [("S", i) for i in range(block.k)])

    def apply(self, gates: str, *blocks: Block) -> None:
        """Any gates of Stim on data qubits, for example ``p.apply("H 0 1\\nCZ 0 7", a, b)``.

        The qubits are numbered through the blocks: first those of the first block, and so on. The gates must map the checks to products of
        checks. What they do to the logical qubits is found, and is in `logical`.
        """
        self._mine(*blocks)
        if not blocks:
            raise ValueError("say on which blocks the gates act")
        data = np.concatenate([b.qubits for b in blocks])
        layers = []
        for op in stim.Circuit(gates):
            if isinstance(op, stim.CircuitRepeatBlock) or not stim.gate_data(op.name).is_unitary:
                raise ValueError(f"only gates can act on blocks, not {op.name}")
            size = 2 if stim.gate_data(op.name).is_two_qubit_gate else 1
            targets = np.array([t.value for t in op.targets_copy()]).reshape(-1, size)
            if targets.max(initial=0) >= len(data):
                raise ValueError(f"there is no qubit {targets.max()}: the blocks have {len(data)} data qubits")
            layers.append((op.name, data[targets]))
        self._gate(layers, list(blocks), None)

    def turn(self, block: Block, order: Sequence[int] | None = None) -> None:
        """Give the data qubits other places in the code: number i of the code becomes the one that was number order[i]. Nothing happens to the qubits,
        so this is for machines that can move them, or for free choice of the next partners.

        Args:
            order: None: a surface code with d x d data qubits is turned by 90 degrees, so that `h` and then `turn` is a Hadamard gate that
                leaves the code as it was.
        """
        self._mine(block)
        old = block._patch
        if order is None:
            code, order = _quarter_turn(old.code)
        else:
            code, order = old.code, np.asarray(order)
        if order.shape != (code.n,) or not np.array_equal(np.sort(order), np.arange(code.n)):
            raise ValueError("order must have the number of every data qubit once")
        self._gate([], [block], None, {block: _Patch(code, old.data[order], old.ancillas)})

    def _gate(self, layers: list[Layer], blocks: list[Block], claim: list[tuple[Any, ...]] | None, new: dict[Block, _Patch] | None = None) -> None:
        """Gates on data qubits. The blocks have new codes after them if `new` says so. The claim is what they do to the logical qubits of the
        blocks, which are numbered through."""
        after = [(new or {}).get(b, b._patch) for b in blocks]
        image = _conjugation(layers)
        targets = [x for p in after for x in (*p.logicals, *p.operators)]
        meaning = clashes(targets)
        name = " and ".join(dict.fromkeys(layer[0] for layer in layers)) + " on the data qubits" if layers else "this order of the data qubits"
        for b in blocks:
            for x, (_, z) in zip(b._patch.operators, b._patch.labels):
                if meaning(image(x)):
                    raise ValueError(f"{name}: this is no logical operation, because it maps the {'XZ'[z]} check on the qubits {[*qubits(x)]} to something that is no product of checks")
        # Bit i of a pattern says that X_i is in the product, bit k + i that Z_i is. They clash with Z_i and X_i.
        k = sum(b.k for b in blocks)
        places, at, first = [], 0, 0
        for p in after:
            size = len(p.logicals) // 2
            places += [(at + i, 1 << (first + i + k)) for i in range(size)] + [(at + size + i, 1 << (first + i)) for i in range(size)]
            at, first = at + len(p.logicals) + len(p.operators), first + size
        found = []
        for x in (x for half in (0, 1) for b in blocks for x in b._patch.logicals[half * b.k : (half + 1) * b.k]):
            bits = meaning(image(x))
            found.append(sum(bit for i, bit in places if bits >> i & 1))
        if claim is not None:
            circuit = stim.Circuit("\n".join(" ".join(map(str, line)) for line in claim))
            if found != _patterns(circuit, k):
                raise ValueError(f"{name}: this is a logical operation, but not {claim[0][0]} on every logical qubit. Program.apply takes it, whatever it does")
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

    # Measurements

    def surgery(self, product: Any, *factors: Any, rounds: int, width: int | None = None) -> None:
        """Measure a product of logical operators, such as ``p.surgery("ZZ", a, b, rounds=5)``, and keep the logical qubits.

        The blocks are joined to one code for this number of rounds, and cut apart again. All other blocks idle. The outcome is the
        product of many checks, each of which is random. Several surgeries at the same time are a list of tuples:
        ``p.surgery(("ZZ", a, b), ("XX", c, d), rounds=5)``.

        Args:
            product: A letter for each factor: only X, or only Z.
            factors: Blocks with one logical qubit, or logical qubits such as ``a[3]``.
            rounds: The more rounds, the less likely is a wrong outcome.
            width: For surface codes: how many columns of new qubits are between the blocks. By default 1 or 2 for two of them, and 2 d - 1 for more
                blocks of distance d. A chain of errors across this strip is a logical error, and a fault on an ancilla can be two of its
                links. So a strip of width d is smaller, but the distance of the circuit is only about d / 2 then.
        """
        products = [(product, *factors)] if isinstance(product, str) else [product, *factors]
        joined, blocks = [], []
        for kind, *some in products:
            some = [x if isinstance(x, LogicalQubit) else x[0] if isinstance(x, Block) and x.k == 1 else x for x in some]
            for x in some:
                if not isinstance(x, LogicalQubit):
                    raise TypeError(f"{x!r} is no logical qubit: a block with several needs a number, as in a[0]")
            if not isinstance(kind, str) or len(kind) != len(some) or kind not in ("X" * len(some), "Z" * len(some)) or not some:
                raise ValueError(f'a product has one letter for each factor, all X or all Z, such as "ZZ" for two of them, not {kind!r} for {len(some)}')
            blocks += [x.block for x in some]
            joined.append((kind[0], some))
        self._mine(*blocks)
        patches = [b._patch for b in self.blocks if not any(b is x for x in blocks)]
        region: dict[int, str] = {}
        for kind, some in joined:
            patch, extra = self._join(kind, some, width)
            patches.append(patch)
            region |= dict.fromkeys(extra.tolist(), "X" if kind == "Z" else "Z")
        for letter in "XZ":
            if mine := [q for q, x in region.items() if x == letter]:
                self._waiting.append(("RX" if letter == "X" else "R", np.array(mine)))
        self._known.checks |= {BITS[x] << 2 * q: Certain(frozenset(), (q, "XZ".index(x))) for q, x in region.items()}
        self._rounds(patches, rounds)
        self._readout(region, [x for b in self.blocks for x in b._patch.logicals])
        for kind, some in joined:
            self.logical.append("MPP", stim.target_combined_paulis([stim.target_pauli(x.block.first + x.index, kind) for x in some]))

    def _join(self, kind: str, some: list[LogicalQubit], width: int | None) -> tuple[_Patch, Matrix]:
        """One patch for all these blocks, and its new data qubits."""
        blocks = [x.block for x in some]
        key = kind, width, tuple(b._patch for b in blocks)
        if key not in self._regions:
            pieces = [_grid(b.code, kind) for b in blocks]
            if None in pieces:
                raise ValueError("a surgery needs surface codes, for now")
            code, extra, old = _merged(kind, [b.code for b in blocks], pieces, width)
            new = self._new(extra)
            data = np.concatenate([*(b.qubits for b in blocks), new])
            ancillas = np.array([blocks[i]._patch.ancillas[j] if i >= 0 else -1 for i, j in old])
            ancillas[ancillas < 0] = self._new(int((ancillas < 0).sum()))
            self._regions[key] = _Patch(code, data, ancillas), new
        return self._regions[key]

    def measure(self, block: Block, basis: str) -> None:
        """Measure all data qubits of a block in the basis "X" or "Z", and with them its logical qubits. After that the block is gone."""
        self._mine(block)
        if basis not in ("X", "Z"):
            raise ValueError(f'basis must be "X" or "Z", not {basis!r}')
        self._reset()
        self.blocks = [b for b in self.blocks if b is not block]
        block.open = False
        self._readout(dict.fromkeys(block.qubits.tolist(), basis), [x for b in self.blocks for x in b._patch.logicals])
        self.logical.append("MX" if basis == "X" else "M", range(block.first, block.first + block.k))

    def _readout(self, bases: dict[int, str], logicals: list[int]) -> None:
        outcomes = {}
        for basis in "XZ":
            mine = [q for q, x in bases.items() if x == basis]
            self._add("MX" if basis == "X" else "M", mine)
            outcomes |= {q: (BITS[basis], self._records + i) for i, q in enumerate(mine)}
            self._records += len(mine)
        self._detect(self._known.read(outcomes, logicals))

    # The result

    def circuit(self) -> stim.Circuit:
        """The circuit, with detectors and observables. The outputs are measured perfectly; the program can go on after this."""
        return self._finished()[0]

    def flows(self) -> list[str]:
        """What every observable tests, such as "X_a -> X_a*X_b": the operator X_a of the input has become X_a*X_b, up to a sign that the outcomes
        tell. "Z_a*Z_b -> 1" is an operator whose value was measured, and "1 -> 1" are outcomes that depend on each other."""
        return [f"{self._text(before)} -> {self._text(after)}" for before, after in self._finished()[1]]

    def _text(self, pattern: int) -> str:
        letters = ((pattern >> i & 1) + 2 * (pattern >> (self._k + i) & 1) for i in range(self._k))
        return "*".join(f"{LETTER[x]}_{name}" for x, name in zip(letters, self._names) if x) or "1"

    def _finished(self) -> tuple[stim.Circuit, list[tuple[int, int]]]:
        """The circuit, and for every observable the operators of the logical qubits at the beginning and at the end that it compares."""
        p = copy.copy(self)
        p._lines, p._known, p._waiting, p._busy = list(self._lines), self._known.copy(), list(self._waiting), None if self._busy is None else set(self._busy)
        p._reset()
        known, found = p._known, []
        observables = [(records, 0, 0) for records in known.observables]
        if p.blocks:
            patches = [b._patch for b in p.blocks]
            p._lines.append("TICK")
            operators, labels = [x for q in patches for x in q.operators], [x for q in patches for x in q.labels]
            logicals = [x for q in patches for x in q.logicals]
            first = p._perfect(operators)
            p._detect(known.measure(operators, range(first, p._records), labels, logicals))
        if ends := [*known.told, *known.logic]:
            meaning = clashes([x for b in p.blocks for x in b._patch.logicals])
            first = p._perfect([x.operator for x in ends])
            for i, x in enumerate(ends):
                observables.append((x.records | {first + i}, self._before(x.operator), self._after(meaning(x.operator & ~known.references))))
        for i, (records, before, after) in enumerate(observables):
            p._lines.append(f"OBSERVABLE_INCLUDE({i}) " + " ".join(f"rec[{r - p._records}]" for r in sorted(records)))
            found.append((before, after))
        circuit = stim.Circuit("\n".join(p._lines))
        self._prove(circuit, found)
        return circuit, found

    def _before(self, operator: int) -> int:
        """The logical operator at the beginning, from the reference qubits: bit i for X_i, and bit k + i for Z_i, if there are k logical qubits."""
        pattern = 0
        for q in qubits(operator & self._known.references):
            letter, i = operator >> 2 * q & 3, self._inputs[q]
            pattern |= (letter & 1) << i | (letter >> 1) << (self._k + i)
        return pattern

    def _after(self, bits: int) -> int:
        """The logical operator at the end, from the logical operators of all blocks with which it clashes."""
        pattern, at = 0, 0
        for b in self.blocks:
            for i in range(b.k):
                pattern |= (bits >> (at + b.k + i) & 1) << (b.first + i) | (bits >> (at + i) & 1) << (self._k + b.first + i)
            at += 2 * b.k
        return pattern

    def _prove(self, circuit: stim.Circuit, found: list[tuple[int, int]]) -> None:
        """Compare the circuit with the program on perfect logical qubits."""
        try:
            circuit.detector_error_model()
        except ValueError as error:
            raise RuntimeError(f"Stim says that some detectors or observables are not certain. This is a bug, please report it: {error}") from None
        kept = sum((1 << i | 1 << (self._k + i)) for b in self.blocks for i in range(b.first, b.first + b.k))  # a measured qubit has no output
        ideal, ours = Span(), Span()
        for flow in self.logical.flow_generators():
            ideal.add(_pattern(flow.input_copy(), self._k) | (_pattern(flow.output_copy(), self._k) & kept) << 2 * self._k)
        links = [(before, after) for before, after in found if before or after]
        for before, after in links:
            ours.add(before | after << 2 * self._k)
        bell = stim.Circuit("\n".join(f"H {self._k + i}\nCX {self._k + i} {i}" for i in self._inputs.values()))
        certain = (bell + self.logical).count_determined_measurements()  # sums of the outcomes of the logical measurements
        same = len(links) == len(ours.pivots) == len(ideal.pivots) and not any(ideal.reduce(x)[0] for x in ours.basis())
        if not same or len(found) - len(links) != certain:
            raise RuntimeError("the circuit does not do what the program says. This is a bug, please report it")


# Logical operators as patterns: bit i for X_i and bit k + i for Z_i


def _pattern(pauli: stim.PauliString, k: int) -> int:
    return sum(1 << i | (0 if p == 1 else 1 << (k + i)) if p in (1, 2) else 1 << (k + i) for i, p in enumerate(pauli) if p)


def _patterns(circuit: stim.Circuit, k: int) -> list[int]:
    """What the gates make of X_0, X_1, ... and Z_0, Z_1, ..."""
    tableau = (circuit + stim.Circuit(f"I {k - 1}")).to_tableau()
    return [_pattern(output(i), k) for output in (tableau.x_output, tableau.z_output) for i in range(k)]


def _clifford(patterns: list[int], k: int) -> stim.Circuit:
    """Gates that do this."""
    paulis = [stim.PauliString("".join("_XZY"[(p >> i & 1) + 2 * (p >> (k + i) & 1)] for i in range(k))) for p in patterns]
    return stim.Tableau.from_conjugated_generators(xs=paulis[:k], zs=paulis[k:]).to_circuit()


def _conjugation(layers: list[Layer]) -> Callable[[int], int]:
    """The function P -> U P U^-1."""
    steps = []
    for name, rows in layers:
        tableau = stim.gate_data(name).tableau
        # For X and for Z on every place of the gate: the letters that they become, on their places
        images = [[[(i, BITS["IXYZ"[p]]) for i, p in enumerate(output(j)) if p] for output in (tableau.x_output, tableau.z_output)] for j in range(len(tableau))]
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


# Surface codes


@cache
def _rectangle(n: int, height: int) -> CheckMatrices:
    return surface_code(height, n // height)


def _shape(code: CheckMatrices) -> tuple[int, int, bool] | None:
    """Height and width of a surface code, and whether its X and Z checks are exchanged."""
    for height in range(2, code.n // 2 + 1):
        if code.n % height == 0:
            other = _rectangle(code.n, height)
            for swapped in False, True:
                if all(np.array_equal(ours, theirs) for ours, theirs in zip((code.hx, code.hz), other[:2][:: -1 if swapped else 1])):
                    return height, code.n // height, swapped
    return None


def _quarter_turn(code: CheckMatrices) -> tuple[CheckMatrices, Matrix]:
    """The surface code with the checks of this one after a turn by 90 degrees, and the order of its data qubits."""
    shape = _shape(code)
    if shape is None:
        raise ValueError("only a surface code can be turned by itself: give the order of the data qubits")
    height, width, swapped = shape
    code = _rectangle(code.n, width)
    return CheckMatrices(code.hx, code.hz, code.schedule) if swapped else CheckMatrices(code.hz, code.hx, code.schedule[::-1]), np.rot90(np.arange(code.n).reshape(height, width)).ravel()


def _reflection(code: CheckMatrices) -> Matrix:
    """The exchange of rows and columns in a product of one classical code with itself, such as the surface code that is not rotated."""
    for m in range(2, code.n):
        r = round((code.n - m * m) ** 0.5) if code.n >= m * m else -1
        if r >= 0 and m * m + r * r == code.n:
            fold = np.concatenate([np.arange(m * m).reshape(m, m).T.ravel(), m * m + np.arange(r * r).reshape(r, r).T.ravel()])
            if {tuple(row) for row in code.hx[:, fold].tolist()} == {tuple(row) for row in code.hz.tolist()}:
                return fold
    raise ValueError("no way to fold this code is known: give the permutation of its data qubits that exchanges X and Z checks")


# The corners of a face at the steps 1 to 4, as in `surface_code`, if the measured operator is a column
MEASURED, OTHER = ((1, 1), (1, 0), (0, 1), (0, 0)), ((1, 1), (0, 1), (1, 0), (0, 0))


def _grid(code: CheckMatrices, kind: str) -> tuple[Matrix, int] | None:
    """The data qubits of a surface code in rows and columns, so that the logical operator of this kind is a column, and whether the checks of this
    kind are the faces (r, c) with r + c even (0) or odd (1)."""
    shape = _shape(code)
    if shape is None:
        return None
    height, width, swapped = shape
    grid = np.arange(code.n).reshape(height, width)
    return (grid, 0) if (kind == "Z") != swapped else (grid.T, 1)


def _merged(kind: str, codes: list[CheckMatrices], pieces: list[tuple[Matrix, int]], width: int | None) -> tuple[CheckMatrices, int, list[tuple[int, int]]]:
    """Surface codes that are joined by a strip of new qubits, for the product of their logical operators of this kind.

    The blocks lie on the left and on the right of the strip, in turns. The new checks of this kind are all faces with qubits of the strip. A qubit of the
    strip is in two of them, and one at the edge of a block in one. So their product is that of the operators at these edges.

    Returns the code, whose qubits are those of the blocks, one after the other, and the new ones, their number, and for each check the block and the number of
    the check that it continues, or (-1, 0).
    """
    if width is None:
        least = 2 * max(len(grid) for grid, _ in pieces) - 1 if len(pieces) > 2 else 1
        for some in least, least + 1:  # one of them fits to the pattern of the faces
            try:
                return _merged(kind, codes, pieces, some)
            except ValueError:
                pass
    at: dict[tuple[int, int], int] = {}  # place -> data qubit
    ends, offset, first, edges = [0, 0], 0, [], set()
    for i, (grid, parity) in enumerate(pieces):
        side = i % 2
        column = width if side else -grid.shape[1]
        row = ends[side] + (ends[side] + column + parity) % 2
        ends[side] = row + len(grid) + 1
        first.append(row)
        edges |= {offset + int(q) for q in grid[:, 0 if side else -1]}
        at |= {(row + r, column + c): offset + int(q) for (r, c), q in np.ndenumerate(grid)}
        offset += grid.size
    rows = [r for r, _ in at]
    strip = [(r, c) for r in range(min(rows), max(rows) + 1) for c in range(width)]
    new = {place: offset + i for i, place in enumerate(strip)}

    def face(r: int, c: int, corners: tuple[tuple[int, int], ...]) -> dict[int, int]:
        """The qubits of a face, and when it has its gates with them."""
        return {place[q]: step for step, (down, right) in enumerate(corners, 1) if (q := (r + down, c + right)) in place}

    place = at | new
    lonely = [q for q in strip if any(len(face(q[0] - a, q[1] - b, MEASURED)) == 1 for a, b in MEASURED if (q[0] - a + q[1] - b) % 2 == 0)]
    for q in lonely:  # corners of the strip that would be measured alone
        del new[q]
    new = {q: offset + i for i, q in enumerate(new)}
    place = at | new
    faces = sorted({(r - a, c - b) for r, c in new for a, b in MEASURED})
    measured = [face(r, c, MEASURED) for r, c in faces if (r + c) % 2 == 0]
    times = Counter(q for check in measured for q in check)
    if len(pieces) == 2 and first[0] != first[1] or times != Counter([*edges, *new.values(), *new.values()]):
        raise ValueError(f"a strip of {width} columns does not fit between these blocks")
    starts = np.cumsum([0, *(code.n for code in codes)])
    which = "XZ".index(kind)
    old: list[list[tuple[dict[int, int], tuple[int, int]]]] = [[], []]  # checks of the kind, and the others
    for i, code in enumerate(codes):
        for z, steps in enumerate(code.schedule):
            for j, row in enumerate(steps):
                old[z != which].append(({int(starts[i]) + int(q): int(row[q]) for q in np.flatnonzero(row)}, (i, j + z * len(code.hx))))
    others = {frozenset(check): (check, origin) for check, origin in old[1]}
    for r, c in faces:
        if (r + c) % 2:
            check = face(r, c, OTHER)
            before = frozenset(q for q in check if q < offset)
            if len(check) > 1 and all(len(check.keys() & m.keys()) % 2 == 0 for m in measured):
                others[before or frozenset(check)] = check, others[before][1] if before in others else (-1, 0)
    kinds = [[*old[0], *((m, (-1, 0)) for m in measured)], [*others.values()]]
    matrices = []
    for checks in kinds:
        matrix = np.zeros((len(checks), offset + len(new)), np.int32)
        for row, (check, _) in zip(matrix, checks):
            row[list(check)] = list(check.values())
        matrices.append(matrix)
    order = (0, 1) if kind == "X" else (1, 0)
    hx, hz = (matrices[i] for i in order)
    return CheckMatrices((hx > 0).astype(np.uint8), (hz > 0).astype(np.uint8), (hx, hz)), len(new), [origin for i in order for _, origin in kinds[i]]
