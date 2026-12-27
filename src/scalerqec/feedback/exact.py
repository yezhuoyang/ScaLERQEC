"""The exact logical error rate of a small program: the referee for all other methods.

On every path the qubits are in a stabilizer state. Its generators without their signs depend neither
on errors nor on random results. So a `State` has these generators, and the probabilities of all
values that their signs, the observables and the classical bits can have *together*. An error flips
the signs of the generators that anticommute with it, a measurement makes a bit of the signs or of a
coin, and a question cuts the probabilities in two. The sum has all faults, all their combinations
and all results. All its terms are positive, so it is right to about 1e-13 of its value, however
small this is. The time grows as 2^(qubits + bits), and linearly with the faults and the nodes.

States that meet at a node with the same generators become one. This is how paths join.

Nothing here comes from the fast engine: gates and errors act in the order of time.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from functools import reduce
from heapq import heappop, heappush
from itertools import count
from operator import xor
from typing import Any

import numpy as np
import stim

from ..QEC.tracking import Span
from ..rare.strata import TooLittleTime
from .inside import Judges, inside
from .program import FEEDBACK, Decodes, Dynamic, looked_up, numbers
from .reading import FOR_DECODERS, Activation, Node, Piece, Reading
from .single import check, right_values

LARGEST = 1 << 22  # different values: 64 MB
ONE = ("X", "Y", "Z")
TWO = [a + b for a in "IXYZ" for b in "IXYZ"][1:]
OPPOSITE = {"X": "Z", "Y": "X", "Z": "X"}  # a Pauli that anticommutes

Name = tuple[Any, ...]
Form = tuple[frozenset[Name], bool]  # the parity of some values, and whether it is inverted


class State:
    """Generators, and the probabilities of all values that their signs and other bits can have.

    The names of the bits are ("sign", i) for generator i, ("observable", k), ("bit", i) for a bit of
    the program that runs, and ("caller", depth, i) for one of a program that waits for it.

    The probabilities are those of some hidden coins, and every bit is a parity of coins: bit k + 1 of
    `sums[name]` says that coin k is in it, and bit 0 that it is inverted. So gates, resets and Paulis
    that depend on results change only `sums`. `p[i]` is the probability that the coins are the bits
    of `coins[i]`. Values that are not in this sorted array do not happen.
    """

    def __init__(self) -> None:
        self.generators: list[stim.PauliString] = []  # all with a plus
        self.sums: dict[Name, int] = {}
        self.number = 0  # of coins
        self.coins, self.p = np.zeros(1, np.int64), np.ones(1)  # never changed in place
        self.seen: frozenset[int] = frozenset()  # observables that the paths until here have

    @property
    def mass(self) -> float:
        """The probability that a shot is here."""
        return float(self.p.sum())

    # Values

    def sum(self, form: Form) -> int:
        """A sum of bits as a sum of coins."""
        return reduce(xor, (self.sums[name] for name in form[0]), int(form[1]))

    def values(self, form: Form) -> np.ndarray:
        """The value of a sum for all values of the coins."""
        total = self.sum(form)
        return np.bitwise_count(self.coins & total >> 1) & 1 != total & 1

    def add(self) -> int:
        """One more coin, as a sum. It is always 0 until something happens to it."""
        self.number += 1
        if self.number > 62 or len(self.p) > LARGEST:
            raise ValueError(
                "the exact sum is for small programs, and this one has too many different values of its "
                "qubits and classical bits. Variables that still have old results count too"
            )
        return 1 << self.number

    def moved(self, shift: int) -> np.ndarray:
        """The probabilities after these coins have changed, if all the values are in `coins`."""
        if len(self.p) == 1 << self.number:
            return self.p[self.coins ^ shift]
        return self.p[np.searchsorted(self.coins, self.coins ^ shift)]

    def reach(self, shifts: list[int]) -> None:
        """Adds what can come from these changes to `coins`."""
        if len(self.p) == 1 << self.number:
            return
        coins = self.coins
        for shift in shifts:
            coins = np.union1d(coins, coins ^ shift)
        p = np.zeros(len(coins))
        p[np.searchsorted(coins, self.coins)] = self.p
        self.coins, self.p = coins, p

    def change(self, names: Iterable[Name], form: Form) -> None:
        """Changes these bits where a sum is 1. They can be a part of it."""
        total = self.sum(form)
        for name in names:
            self.sums[name] ^= total

    def shift(self, names: frozenset[Name]) -> int:
        """The coins that change these bits and no others. Adds one if there are none such."""
        rows: list[tuple[int, int]] = []  # (top bit, sum of coins << 1 | whether it must change)
        for name, total in self.sums.items():
            row = total & ~1 | (name in names)
            for top, other in rows:
                row ^= other * (row >> top & 1)
            if row == 1:  # it cannot change alone
                new = self.add()
                for n in names:
                    self.sums[n] ^= new
                return new >> 1
            if row:
                rows.append((row.bit_length() - 1, row))
        out = 0
        for top, row in reversed(rows):
            if ((out << 1 | 1) & row).bit_count() & 1:
                out |= 1 << top - 1
        return out

    def mix(self, chances: Iterable[tuple[float, frozenset[Name]]]) -> None:
        """At most one of these things happens, and changes these bits."""
        total: dict[frozenset[Name], float] = defaultdict(float)
        for chance, names in chances:
            if chance and names:
                total[names] += chance
        shifts = [self.shift(names) for names in total]
        self.reach(shifts)
        out = max(1 - sum(total.values()), 0.0) * self.p
        for chance, shift in zip(total.values(), shifts):
            out = out + chance * self.moved(shift)
        self.p = out

    def where(self, form: Form, value: bool) -> State:
        """The part in which a sum has this value."""
        part = State()
        part.generators, part.sums, part.seen = list(self.generators), dict(self.sums), self.seen
        here = self.values(form) == value
        part.number, part.coins, part.p = self.number, self.coins[here], self.p[here]
        total = self.sum(form) ^ value
        if total > 1:  # now it is 0: so each sum can do without the highest coin in it
            top = total.bit_length() - 1
            part.sums = {n: s ^ total * (s >> top & 1) for n, s in part.sums.items()}
        return part

    def keep(self, forms: list[Form], names: dict[Name, Name]) -> None:
        """These sums become the bits 0, 1..., these bits get new names, and other bits go."""
        new = {("bit", i): self.sum(form) for i, form in enumerate(forms)}
        for name, total in self.sums.items():
            if name in names:
                new[names[name]] = total
            elif name[0] != "bit":
                new[name] = total
        self.sums = new
        gather([self])

    # Qubits

    def grow(self, qubits: int) -> None:
        """Adds qubits in the state 0."""
        have = len(self.generators)
        if qubits > have:
            self.generators = [g + stim.PauliString(qubits - have) for g in self.generators]
            for q in range(have, qubits):
                self.generators.append(pauli("Z", [q], qubits))
                self.sums["sign", q] = 0

    def hit(self, error: stim.PauliString) -> frozenset[Name]:
        """The signs that an error changes."""
        clash = (i for i, g in enumerate(self.generators) if not g.commutes(error))
        return frozenset(("sign", i) for i in clash)

    def put(self, i: int, g: stim.PauliString) -> None:
        """Another generator in the place of one."""
        self.sums["sign", i] ^= g.sign == -1
        self.generators[i] = g * g.sign

    def gate(self, op: stim.CircuitInstruction) -> None:
        """A gate without noise."""
        for i, g in enumerate(self.generators):
            self.put(i, g.after(op))

    def measure(self, what: stim.PauliString) -> Form:
        """The result, as a sum of signs after it."""
        minus, what = what.sign == -1, what * what.sign
        clash = [i for i, g in enumerate(self.generators) if not g.commutes(what)]
        if clash:
            first, *others = clash
            for i in others:
                self.sums["sign", i] ^= self.sums["sign", first]
                self.put(i, self.generators[i] * self.generators[first])
            self.generators[first], self.sums["sign", first] = what, 0
            gather([self])  # without the coins that only the old sign had
            coin = self.sums["sign", first] = self.add()
            self.coins = np.concatenate([self.coins, self.coins | coin >> 1])
            self.p = np.concatenate([self.p, self.p]) / 2
            return frozenset([("sign", first)]), minus
        used: frozenset[int] = frozenset()
        for g, those, q, kinds in self.rows():
            if what[q] in kinds:
                what, used = what * g, used ^ those
        assert what.weight == 0
        return frozenset(("sign", i) for i in used), minus ^ (what.sign == -1)

    def rows(self) -> list[tuple[stim.PauliString, frozenset[int], int, tuple[int, int]]]:
        """Products of generators, in the only form in which each has a place where all others have
        nothing: the product, the numbers of the generators in it, the qubit, and what it has there (1
        is X, 2 is Y, 3 is Z).
        """
        rest = [(g, frozenset([i])) for i, g in enumerate(self.generators)]
        found: list[tuple[int, tuple[int, int]]] = []
        for kinds in ((1, 2), (2, 3)):  # with an X in them, then with a Z
            for q in range(len(rest)):
                done = len(found)
                lead = next((i for i in range(done, len(rest)) if rest[i][0][q] in kinds), None)
                if lead is None:
                    continue
                rest[done], rest[lead] = rest[lead], rest[done]
                g, those = rest[done]
                for i, (other, others) in enumerate(rest):
                    if i != done and other[q] in kinds:
                        rest[i] = other * g, others ^ those
                found.append((q, kinds))
        return [(*row, *place) for row, place in zip(rest, found)]

    def key(self) -> tuple[str, ...]:
        """Gives the generators the form that depends on the state only, and returns it."""
        rows = self.rows()
        signs = [
            self.sum((frozenset(("sign", i) for i in those), g.sign == -1)) for g, those, *_ in rows
        ]
        for i, total in enumerate(signs):
            self.sums["sign", i] = total
        self.generators = [g * g.sign for g, *_ in rows]
        return tuple(map(str, self.generators))


def gather(states: list[State]) -> None:
    """Adds states with the same generators and observables into the first one, with as few coins as possible."""
    first = states[0]
    names = list(dict.fromkeys(name for s in states for name in s.sums))
    span, basis, moved = Span(), list[int](), []
    start = [sum((s.sums.get(n, 0) & 1) << i for i, n in enumerate(names)) for s in states]

    def number(change: int) -> int:
        """A change of the bits (one bit for each name) as a sum of new coins."""
        rest, used = span.reduce(change)
        if rest:
            used = 1 << len(basis)
            span.add(change)
            basis.append(change)
        return used

    for s, ones in zip(states, start):
        new = np.full(len(s.p), number(ones ^ start[0]), np.int64)
        for k in range(s.number):
            coin = number(sum((s.sums.get(n, 0) >> k + 1 & 1) << i for i, n in enumerate(names)))
            new ^= (s.coins >> k & 1) * coin
        moved.append(new)
    p = np.concatenate([s.p for s in states])
    first.coins, where = np.unique(np.concatenate(moved), return_inverse=True)
    first.p, first.number = np.bincount(where, p), len(basis)
    first.sums = {
        name: (start[0] >> i & 1) | sum((b >> i & 1) << k + 1 for k, b in enumerate(basis))
        for i, name in enumerate(names)
    }


def pauli(kinds: Iterable[str], qubits: Iterable[int], size: int) -> stim.PauliString:
    """The product of these Paulis, in this order."""
    out = stim.PauliString(size)
    for kind, q in zip(kinds, qubits):
        one = stim.PauliString(size)
        one[q] = kind
        out *= one
    return out


def bits(form: int, flip: bool = False) -> Form:
    """A sum of variables of a node, with their names in a `State`."""
    return frozenset(("bit", i) for i in numbers(form)), flip


def joined(states: list[State]) -> list[State]:
    """One state for all with the same generators and the same observables."""
    if len(states) == 1:
        return states
    found: dict[Any, list[State]] = defaultdict(list)
    size = max(len(s.generators) for s in states)
    for s in states:
        s.grow(size)
        found[s.key(), s.seen].append(s)
    for same in found.values():
        gather(same)
    return [same[0] for same in found.values()]


def channel(op: stim.CircuitInstruction) -> list[tuple[float, str]] | None:
    """What can happen to every target group, of which one thing does at most. None: it is no such
    channel.
    """
    args = op.gate_args_copy()
    match op.name:
        case "X_ERROR" | "Y_ERROR" | "Z_ERROR":
            return [(args[0], op.name[0])]
        case "DEPOLARIZE1":
            return [(args[0] / 3, e) for e in ONE]
        case "DEPOLARIZE2":
            return [(args[0] / 15, e) for e in TWO]
        case "PAULI_CHANNEL_1":
            return list(zip(args, ONE))
        case "PAULI_CHANNEL_2":
            return list(zip(args, TWO))
        case "I_ERROR" | "II_ERROR" | "TICK":
            return []
    return None


class Walk:
    """Takes all shots together through a program, and adds up how they end.

    Attributes:
        values: The probabilities of all values of the observables in the end.
        failed, discarded: Of the shots that `c.fail()` and `c.discard()` or a loop have ended.
        limit: Of those among them that a loop has ended, because it wanted to go on for too long.
        counts: The means of what `c.count` counts, over all shots.
        lost: The probability of the paths that were left out, because each has less than `least`.
        visited: The nodes where shots have been.
    """

    def __init__(
        self,
        reading: Reading,
        *,
        ideal: bool = False,
        least: float = 1e-40,
        clock: Callable[[], None] = lambda: None,
    ):
        """Without all noise if it is `ideal`. The `clock` is called again and again, and can stop it."""
        self.reading, self.ideal, self.least, self.clock = reading, ideal, least, clock
        self.failed = self.discarded = self.limit = self.lost = 0.0
        self.counts: dict[str, float] = defaultdict(float)
        self.visited: set[Node] = set()
        self.numbers = count()
        self.values: list[tuple[dict[int, int], float]] = []
        for states in self._walk(reading.start.activation, [State()], 0).values():
            for state in states:
                state.sums = {name: s for name, s in state.sums.items() if name[0] == "observable"}
                gather([state])
                columns = {
                    k: state.values((frozenset([("observable", k)]), False))
                    for k in sorted(state.seen)
                }
                for i in np.flatnonzero(state.p).tolist():
                    self.values.append(
                        ({k: int(c[i]) for k, c in columns.items()}, float(state.p[i]))
                    )

    def _walk(
        self, activation: Activation, states: list[State], depth: int
    ) -> dict[Any, list[State]]:
        """From the start of a program to its ends: the states for every value that it returns."""
        # in the order of time, so that all paths to a node have come before it is treated
        order, arrived = [((), 0, activation.start)], {activation.start: states}
        returned: dict[Any, list[State]] = defaultdict(list)
        while order:
            _, _, node = heappop(order)
            piece, states = self.reading.expand(node), joined(arrived.pop(node))
            self.visited.add(node)
            for state in states:
                self._play(state, node, piece)
            for key, parts in self._end(node, piece, states, depth, returned).items():
                parts = [s for s in parts if self._matters(s)]
                if parts:
                    child = node.after(key)
                    self.reading.expand(child)
                    if piece.kind != "join":
                        for state in parts:
                            state.keep([bits(form) for form in child.kept], {})
                    if child not in arrived:
                        arrived[child] = []
                        heappush(order, (child.when, next(self.numbers), child))
                    arrived[child] += parts
        return returned

    def _end(
        self, node: Node, piece: Piece, states: list[State], depth: int, returned: dict
    ) -> dict[Any, list[State]]:
        """What the end of a node makes of the states, for every way to go on."""
        forms = [bits(*form) for form in piece.forms]
        match piece.kind:
            case "stop":
                how, limit = piece.what
                mass = sum(state.mass for state in states)
                self.failed += mass * (how == "fail")
                self.discarded += mass * (how == "discard")
                self.limit += mass * limit
            case "return":
                for state in states:
                    state.keep(forms, {})
                returned[piece.what] += states
            case "join":
                for state in states:
                    state.keep(forms, {})
                return {None: states}
            case "ask":
                return {v: [s.where(forms[0], v) for s in states] for v in (False, True)}
            case "compute":
                for state in states:
                    self._compute(state, node, piece, forms)
                return {None: states}
            case "call":
                own: dict[Name, Name] = {
                    ("bit", i): ("caller", depth, i) for i in numbers(node.alive)
                }
                for state in states:
                    state.keep(forms, own)
                after = self._walk(piece.what, states, depth + 1)
                for (_, outputs, _), parts in after.items():
                    names: dict[Name, Name] = {new: old for old, new in own.items()}
                    names |= {("bit", i): ("bit", node.size + i) for i in range(outputs)}
                    for state in parts:
                        state.keep([], names)
                return after
        return {}

    def _matters(self, state: State) -> bool:
        mass = state.mass
        if mass < self.least:
            self.lost += mass
        return mass >= self.least

    def _compute(self, state: State, node: Node, piece: Piece, forms: list[Form]) -> None:
        there = state.p > 0  # the function may refuse what never happens
        state.coins, state.p = state.coins[there], state.p[there]
        values = np.array([state.values(form) for form in forms]).T
        out = looked_up(self.reading.keys.value(piece.what), values)
        for j in range(piece.outputs):
            coin = state.sums["bit", node.size + j] = state.add()
            state.coins = state.coins | out[:, j] * np.int64(coin >> 1)
        order = np.argsort(state.coins)
        state.coins, state.p = state.coins[order], state.p[order]

    def _play(self, state: State, node: Node, piece: Piece) -> None:
        """What happens in the node."""
        needed, first = node.alive, node.slots
        for used, _ in [
            *piece.forms,
            *(s[2:] for s in piece.steps if s.kind not in ("detect", "report")),
        ]:
            needed |= used
        for step in piece.steps:
            what, form = step.what, bits(step.form, step.flip)
            match step.kind:
                case "text":
                    circuit = what.circuit.without_noise() if self.ideal else what.circuit
                    run(state, circuit, first, needed, self.clock)
                    first += what.results
                case "flip":
                    state.grow(what[1] + 1)
                    state.change(state.hit(pauli(what[0], what[1:], len(state.generators))), form)
                case "observe":
                    state.sums.setdefault(("observable", what), 0)
                    state.change([("observable", what)], form)
                    state.seen |= {what}
                case "count":
                    self.counts[what[0]] += what[1] * state.mass


def run(
    state: State, circuit: stim.Circuit, first: int, needed: int, clock: Callable[[], None]
) -> None:
    """Runs a piece of a circuit. Its results are the bits from number `first` on, if needed."""
    state.grow(circuit.num_qubits)
    n, number, ops = len(state.generators), first, list(circuit)
    for op in ops:
        for t in op.targets_copy():
            if t.is_measurement_record_target:
                needed |= 1 << number + t.value
        number += op.num_measurements
    number = first

    def result(form: Form, wrong: float) -> None:
        nonlocal number
        if needed >> number & 1:
            state.sums["bit", number] = state.sum(form)
            state.mix([(wrong, frozenset([("bit", number)]))])
        number += 1

    while ops:
        clock()
        op = ops.pop(0)
        name, args = op.name, op.gate_args_copy()
        wrong = args[0] if args else 0.0
        if (chances := channel(op)) is not None:
            for group in op.target_groups() if chances else ():
                where = [t.value for t in group]
                state.mix([(p, state.hit(pauli(e, where, n))) for p, e in chances])
        elif name == "ELSE_CORRELATED_ERROR":
            raise ValueError("ELSE_CORRELATED_ERROR must come right after an E or another one")
        elif name == "E":
            chain, rest = [], 1.0
            while True:
                kinds = [t.pauli_type for t in op.targets_copy()]
                error = pauli(kinds, [t.value for t in op.targets_copy()], n)
                (p,) = op.gate_args_copy()
                chain.append((rest * p, state.hit(error)))
                rest *= 1 - p
                if not ops or ops[0].name != "ELSE_CORRELATED_ERROR":
                    break
                op = ops.pop(0)
            state.mix(chain)
        elif name in ("HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1"):
            for t in op.targets_copy():
                state.sums[bit := ("bit", number)] = 0
                each = args if len(args) == 4 else [args[0] / 4] * 4
                state.mix(
                    (p, state.hit(pauli(e, [t.value], n)) | {bit}) for p, e in zip(each, "IXYZ")
                )
                number += 1
        elif name == "MPAD":
            for t in op.targets_copy():
                result((frozenset(), bool(t.value)), wrong)
        elif stim.gate_data(name).is_unitary:
            fed = [t.is_measurement_record_target for t in op.targets_copy()]
            if not any(fed):
                state.gate(op)
                continue
            for a, b in op.target_groups():
                rec, q = (a, b) if a.is_measurement_record_target else (b, a)
                if not rec.is_measurement_record_target:
                    state.gate(stim.CircuitInstruction(name, [a, b]))
                elif not q.is_measurement_record_target:
                    error = pauli(FEEDBACK[name], [q.value], n)
                    state.change(state.hit(error), bits(1 << number + rec.value))
        else:
            measure(state, op, wrong, result)


def measure(
    state: State, op: stim.CircuitInstruction, wrong: float, result: Callable[[Form, float], None]
) -> None:
    """Measurements of all kinds, resets, and both together."""
    n, name = len(state.generators), op.name
    basis = name[-1] if name[-1] in "XY" else "Z"
    for group in op.target_groups():
        kinds = [t.pauli_type if name == "MPP" else basis for t in group]
        names, minus = state.measure(pauli(kinds, [t.value for t in group], n))
        if name[0] == "M":
            inverted = sum(t.is_inverted_result_target for t in group) % 2 == 1
            result((names, minus ^ inverted), wrong)
        if name in ("R", "RX", "RY", "MR", "MRX", "MRY"):
            error = pauli(OPPOSITE[basis], [group[0].value], n)
            state.change(state.hit(error), (names, minus))


class PathSum:
    """The exact logical error rate of a small program.

    Attributes:
        ler: Failures for every shot that is not discarded.
        failed: The probability to end with `c.fail()`, or in a loop that wants to go on for too long.
        wrong: That an observable is wrong in the end.
        discarded: That the shot is discarded.
        limit: That a loop wants to go on for too long.
        counts: The means of what `c.count` counts, over all shots.
        lost: The probability of the paths that were left out, because each has less than `least`.
        nodes: The number of places in the program where shots have been.
        right: The values of the observables without faults.
    """

    def __init__(
        self,
        reading: Reading | Dynamic,
        noise: Any = None,
        decoder: Any = None,
        *,
        least: float = 1e-40,
        seconds: float = np.inf,
    ):
        """`reading` is a program, or what is known about it from before.

        Raises:
            TooLittleTime: If this takes longer than so many `seconds`.
        """
        start = time.perf_counter()

        def clock() -> None:
            if (spent := time.perf_counter() - start) > seconds:
                raise TooLittleTime("the exact sum", 4 * spent, "`auto`")

        self.reading = reading if isinstance(reading, Reading) else Reading(reading, noise)
        options: dict[str, Any] = {"least": least, "clock": clock}
        self.judges: Judges | None = None  # the decoders
        try:
            self.right = self._ideal(self.reading, options)
            real = Walk(self.reading, **options)
            decodes = any(
                step.kind in FOR_DECODERS
                for node in real.visited
                if node.piece
                for step in node.piece.steps
            )
        except Decodes:
            decodes = True
        if decodes:
            noise = self.reading.noise
            clean = inside(self.reading, Judges(noise, decoder, clean=True))
            self.right = self._ideal(clean, options)
            self.right = self.right and dict.fromkeys(self.right, 0)  # the others are wrong
            self.judges = Judges(noise, decoder)
            self.reading = inside(self.reading, self.judges)
            real = Walk(self.reading, **options)
        self.failed, self.discarded, self.limit = real.failed, real.discarded, real.limit
        self.counts, self.lost, self.nodes = dict(real.counts), real.lost, len(real.visited)
        self.wrong = sum(p for values, p in real.values if check(values, self.right))
        kept = sum(p for _, p in real.values) + self.failed
        self.ler = (self.failed + self.wrong) / kept if kept else float("nan")

    def _ideal(self, reading: Reading, options: dict[str, Any]) -> dict[int, int] | None:
        """The values of the observables without faults."""
        return right_values(values for values, _ in Walk(reading, ideal=True, **options).values)
