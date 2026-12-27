"""Many shots: some millions in a second for a small program.

`_engine.PathSampler` plays the shots, and this file tells it what the nodes of a program do. A shot
there is a row of bits: the signs of the generators that the state of the qubits has, and the bits
that the program still holds. In a node these change by a linear map, by coins (results that are
random) and by faults. The engine finds all three in one pass from the end of a circuit to its start,
as it does for ordinary circuits: `Sampler._define` writes this circuit. It begins with a fault for
every bit that a shot brings with it, makes the state out of these, runs the node, and "measures" the
generators at the end.

The generators without their signs depend on the path. So a *piece* of the engine is a node together
with these generators, and the sampler gets to know a piece when the first shot comes to it.
"""

from __future__ import annotations

import time
import warnings
from collections import Counter
from collections.abc import Iterable, Iterator
from functools import reduce
from operator import xor
from typing import Any, NamedTuple

import numpy as np
import stim

from .. import _engine
from ..sampling import unpack
from .inside import Judges, inside
from .paths import Judge, replayed
from .program import Decodes, Dynamic, looked_up, numbers
from .reading import FOR_DECODERS, Node, Reading
from .single import Shots, check, right_values

FIRST, MOST = 256, 1 << 20  # shots at a time: few until the usual ways are known
MOST_KEPT = 1 << 17  # with their results, for a decoder
KEPT = 1000  # decoders
# How a shot has ended: the last three stand for a shot that says itself that it failed, or that it
# does not count. LIMIT is added if a loop wanted to go on for too long.
GOOD, WRONG, FAILED, DISCARDED, LIMIT = 0, 1, 2, 3, 4
CODES = np.zeros(len(_engine.ENDS), np.uint8)  # of the ends in the engine
CODES[[_engine.ENDS.index(end) for end in ("fail", "discard")]] = FAILED, DISCARDED
CODES[[_engine.ENDS.index(f"{end} at limit") for end in ("fail", "discard")]] = (
    FAILED + LIMIT,
    DISCARDED + LIMIT,
)
MANY = 3000  # paths with a decoder: more of them in one run are worth a warning
PIECES = 5000  # the same for the pieces of a program
IDEAL = 2048  # shots without noise that tell the right values of the observables


class Written(NamedTuple):
    """The circuit that tells the engine what a piece does."""

    text: str
    begins: tuple[int, ...]  # how many lines are before each step of the node
    given: int  # bits that come from the node before, without the signs
    after: State  # the generators at the end
    carried: int  # bits that go on, with the signs
    key: int  # bits that are asked for
    observables: tuple[int, ...]
    recorded: int
    constant: list[int]


class State(NamedTuple):
    """What the generators of a state are, without their signs."""

    number: int
    qubits: int
    circuit: str  # makes the state out of |00...0>: Z on qubit i becomes generator i


def words(bits: int) -> int:
    """How many of 64 bits are needed."""
    return (bits + 63) // 64


def packed(rows: np.ndarray) -> np.ndarray:
    """Rows of bools as rows of words."""
    wide = np.zeros((len(rows), 64 * words(rows.shape[1])), bool)
    wide[:, : rows.shape[1]] = rows
    return np.packbits(wide, axis=1, bitorder="little").view(np.uint64)


def carried(node: Node) -> list[int]:
    """The variables that a shot takes to the next node, without what is new there."""
    piece = node.piece
    assert piece is not None
    asked = reduce(xor, (f for f, _ in piece.forms)) if piece.kind == "ask" else 0
    return numbers(node.alive | asked)


def brought(node: Node) -> tuple[int, list[int]]:
    """How many bits come from the node before, and which of them each slot is the sum of."""
    before = node.before
    if before is None or before.piece is None or before.piece.kind == "join":
        return node.slots, [1 << i for i in range(node.slots)]
    outputs = node.key[1] if before.piece.kind == "call" else before.piece.outputs
    variables = [*carried(before), *range(before.size, before.size + outputs)]
    where = {v: 1 << i for i, v in enumerate(variables)}
    return len(variables), [sum(where[v] for v in numbers(form)) for form in node.kept]


class Sampler:
    """Runs a program for many shots."""

    def __init__(self, reading: Reading, *, ideal: bool = False, keep: bool = False):
        """Without all noise if it is `ideal`. With `keep`, the shots know their paths and all their
        results in the end.
        """
        self.reading, self.ideal, self.keep = reading, ideal, keep
        self.engine = _engine.PathSampler(keep)
        self.pieces: list[tuple[Node, State]] = []
        self.numbers: dict[tuple[Node, int], int] = {}
        self.states: dict[tuple[str, ...], State] = {}
        self.returned: dict[tuple[Any, int], int] = {}  # numbers of what called programs return
        self.returns: list[tuple[Any, State]] = []
        self.texts: dict[int, str] = {}
        # the same round of checks can be on very many paths
        self.known: dict[tuple[Any, ...], Written] = {}
        self.first: dict[int, int] = {}  # the first piece that does each of them
        self.number(reading.start, self.state([]))
        self.played = 0  # shots until now
        self.warned = False
        self.marked = False  # whether the program has named something for a decoder

    def state(self, generators: Iterable[stim.PauliString]) -> State:
        """The state with these generators, which are independent and commute."""
        names = tuple(str(g)[1:] for g in generators)
        if names not in self.states:
            signless = [stim.PauliString(g) for g in names]
            circuit = stim.Tableau.from_stabilizers(signless).to_circuit()
            self.states[names] = State(len(self.states), len(names), str(circuit))
        return self.states[names]

    def number(self, node: Node, state: State) -> int:
        """The number of a piece in the engine."""
        key = node, state.number
        if key not in self.numbers:
            self.numbers[key] = self.engine.add()
            self.pieces.append((node, state))
        return self.numbers[key]

    def play(self, run: _engine.PathRun, threads: int = 0) -> _engine.PathRun:
        """Plays all shots of a run."""
        while True:
            run.go_on(self.engine, threads)
            if not (questions := run.questions(self.engine)):
                return run
            keys: dict[int, list[np.ndarray]] = {}
            for number, row in questions:
                node, _ = self.pieces[number]
                if not len(row):
                    self._define(number)
                elif node.piece and node.piece.kind == "compute":
                    keys.setdefault(number, []).append(row)
                else:
                    end, state = self.returns[int(row[0])]
                    self.engine.link(number, int(row[0]), self.number(node.after(end), state))
            for number, rows in keys.items():
                self._learn(number, np.array(rows))
            if len(self.pieces) > PIECES and not self.warned:
                self.warned = True
                warnings.warn(
                    f"the paths of this program are at more than {PIECES} different places, and for each "
                    "of them its function runs once. Paths join where all variables are the same. So "
                    "keep in lists only what the program still needs",
                    stacklevel=2,
                )

    def batches(
        self, seed: int, first: int, shots: int, threads: int = 0, scale: float = 1.0
    ) -> Iterator[_engine.PathRun]:
        """Plays these shots of the stream `seed`, in parts. Each depends on nothing but this and its
        number. All rates of the noise are multiplied by `scale`.
        """
        end = first + shots
        while first < end:
            # while the usual ways are not known, nearly all shots have to wait
            size = min(end - first, max(FIRST, 8 * self.played), MOST_KEPT if self.keep else MOST)
            yield self.play(_engine.PathRun(seed, first, size, scale), threads)
            first, self.played = first + size, self.played + size

    def counts(self, visits: np.ndarray) -> dict[str, float]:
        """The sums of what `c.count` counts."""
        total: dict[str, float] = {}
        for (node, _), often in zip(self.pieces, visits.tolist()):
            for step in node.piece.steps if node.piece else ():
                if step.kind == "count" and often:
                    name, amount = step.what
                    total[name] = total.get(name, 0) + amount * often
        return total

    def _learn(self, number: int, rows: np.ndarray) -> None:
        """Asks a function of the program for the values that shots need."""
        piece = self.pieces[number][0].piece
        assert piece is not None
        bits = np.unpackbits(rows.view(np.uint8), axis=1, bitorder="little")
        values = bits[:, : len(piece.forms)].astype(bool)
        out = packed(looked_up(self.reading.keys.value(piece.what), values))
        for key, row in zip(rows, out):
            self.engine.learn(number, key, row)

    def _text(self, circuit: stim.Circuit) -> str:
        if id(circuit) not in self.texts:
            self.texts[id(circuit)] = str(circuit.without_noise() if self.ideal else circuit)
        return self.texts[id(circuit)]

    def written(self, number: int) -> Written:
        """What a node does with a state, as a circuit."""
        node, state = self.pieces[number]
        piece = self.reading.expand(node)
        given, slots = brought(node)

        def results(form: int) -> int:
            """The sum of variables as one of the measurement results in the circuit below."""
            low = (slots[v] for v in numbers(form & (1 << node.slots) - 1))
            return reduce(xor, low, form >> node.slots << given)

        # every bit that a shot brings with it is a fault here
        lines, done = [state.circuit], given
        if state.qubits:
            lines.insert(0, "X_ERROR(0.25) " + " ".join(map(str, range(state.qubits))))
        if given:
            lines.insert(0, "MPAD(0.25)" + " 0" * given)
        observables: dict[int, tuple[int, bool]] = {}
        begins: list[int] = []
        counted = height = 0  # the lines of the first `counted` parts
        for step in piece.steps:
            height += sum(part.count("\n") + 1 for part in lines[counted:])
            begins, counted = [*begins, height], len(lines)
            self.marked |= step.kind in FOR_DECODERS
            what, form = step.what, results(step.form)
            if step.kind == "text":
                lines.append(self._text(what.circuit))
                done += what.results
            elif step.kind == "flip":
                lines += [f"C{what[0]} rec[{r - done}] {what[1]}" for r in numbers(form)]
                lines += [f"{what[0]} {what[1]}"] * step.flip
            elif step.kind == "observe":
                old, flip = observables.get(what, (0, False))
                observables[what] = old ^ form, flip ^ step.flip

        # the bits at the end: those that the shot takes along, and those that are asked for
        held = [(1 << v, False) for v in carried(node)]
        rows = {"join": (piece.forms, []), "return": (piece.forms, []), "call": (piece.forms, held)}
        bits, key = rows.get(piece.kind, (held, piece.forms))
        if piece.kind == "stop":
            bits = key = []
        outputs = tuple(tuple((results(f), flip) for f, flip in part) for part in (bits, key))
        about: Any = tuple(begins), given, done, *outputs, tuple(observables.items())
        what = state.number, "\n".join(lines), about
        if what not in self.known:
            self.known[what] = self._finished(state, what[1], *about)
        return self.known[what]

    def _finished(
        self,
        state: State,
        text: str,
        begins: tuple[int, ...],
        given: int,
        done: int,
        bits: tuple[tuple[int, bool], ...],
        key: tuple[tuple[int, bool], ...],
        observables: tuple[tuple[int, tuple[int, bool]], ...],
    ) -> Written:
        """With the generators that the state has at the end, and with the sums of results that make
        the row of a shot.
        """
        simulator = stim.TableauSimulator(seed=0)
        simulator.do(stim.Circuit(text).without_noise())
        simulator.set_num_qubits(max(simulator.num_qubits, state.qubits))
        generators = simulator.canonical_stabilizers()
        record = sum(1 << i for i, r in enumerate(simulator.current_measurement_record()) if r)
        after = self.state(generators)

        size = after.qubits + len(bits)
        key_at = 64 * words(size)
        table_at = key_at + 64 * words(len(key))
        outputs = [(after.qubits + i, f, flip) for i, (f, flip) in enumerate(bits)]
        outputs += [(key_at + i, f, flip) for i, (f, flip) in enumerate(key)]
        outputs += [(table_at + k, f, flip) for k, (f, flip) in observables]
        record_at, kept = table_at + 64 * bool(observables), (done - given) * self.keep
        outputs += [(record_at + r, 1 << given + r, False) for r in range(kept)]
        constant = [bit for bit, f, flip in outputs if (f & record).bit_count() & 1 != flip]
        lines = [text]
        for i, g in enumerate(generators):
            paulis = " ".join("IXYZ"[g[q]] + str(q) for q in g.pauli_indices())
            lines.append(f"OBSERVABLE_INCLUDE({i}) {paulis}")
            constant += [i] * (g.sign == -1)
        for bit, f, _ in outputs:
            if f:
                targets = " ".join(f"rec[{r - done}]" for r in numbers(f))
                lines.append(f"OBSERVABLE_INCLUDE({bit}) {targets}")
        ends = after, size, len(key), tuple(k for k, _ in observables), kept, constant
        return Written("\n".join(lines), begins, given, *ends)

    def _define(self, number: int) -> None:
        """Tells the engine what a node does with a state."""
        (node, state), w = self.pieces[number], self.written(number)
        given, end = w.given, self._end(node, w.after)
        first = self.first.setdefault(id(w), number)
        if first != number:
            self.engine.repeat(number, first, **end)
            return
        table, sites = _engine.compile_sites(w.text)
        inputs = np.full(state.qubits + given, 0xFFFFFFFF, np.uint32)
        atom, measured = sites["atom"], sites["record"]
        for column in np.flatnonzero((0 <= atom) & (atom < state.qubits)).tolist():
            inputs[atom[column]] = column
        for column in np.flatnonzero((atom < 0) & (measured < given)).tolist():
            inputs[state.qubits + measured[column]] = column
        self.engine.define(
            number,
            table,
            inputs,
            np.array(w.constant, np.uint32),
            signs=w.after.qubits,
            carried=w.carried,
            key=w.key,
            observables=sum(1 << k for k in w.observables),
            recorded=w.recorded,
            loud=len(table.constant) > 0,
            **end,
        )

    def _end(self, node: Node, state: State) -> dict[str, Any]:
        """How the engine goes on after a node."""
        piece = node.piece
        assert piece is not None
        if piece.kind == "stop":
            how, limit = piece.what
            return {"end": how + " at limit" * limit}
        if piece.kind == "return":
            key = piece.what, state.number
            if key not in self.returned:
                self.returned[key] = len(self.returns)
                self.returns.append((piece.what, state))
            return {"end": "return", "value": self.returned[key]}
        if piece.kind == "ask":
            ways = [self.number(node.after(answer), state) for answer in (False, True)]
            return {"end": "ask", "next": ways}
        after = piece.what.start if piece.kind == "call" else node.after(None)
        kind = "next" if piece.kind == "join" else piece.kind
        return {"end": kind, "next": [self.number(after, state)] * 2, "outputs": piece.outputs}


class Counting:
    """A program whose shots fail or not, by plain Monte Carlo.

    If the program names no syndrome and no detectors, it corrects itself: its observables count as
    they are. Otherwise every path gets a decoder of its own, see `paths`. If the program asks a
    decoder itself, this is a part of it, see `inside`.
    """

    def __init__(self, reading: Reading | Dynamic, noise: Any = None, decoder: Any = None):
        """`reading` is a program, or what is known about it from before."""
        self.reading = reading if isinstance(reading, Reading) else Reading(reading, noise)
        if hasattr(decoder, "decode_batch") and not isinstance(decoder, type):
            raise ValueError(
                f"{type(decoder).__name__} is made for one circuit, but every path has its own. Pass "
                "a function that builds the decoder from a stim.DetectorErrorModel, or a name"
            )
        self.decoder = decoder
        self.remember: bool | None = (
            None  # whether decoders keep what they have said, see `Decoder`
        )
        self.judges: dict[bytes, Judge] = {}  # those used last
        self.counts: Counter[str] = Counter()  # of all decoders, see `Decoder.counts`
        self.paths: dict[bytes, tuple[int, int]] = {}  # the shots and detectors of each path
        self.seconds = 0.0  # for making decoders
        self.inside: Judges | None = None  # the decoders, if the program asks them itself
        self.quiet: Counter[str] = Counter()  # how the IDEAL shots end, in which no fault happens
        asks = False
        try:
            self.right, self.decodes = self._ideal(self.reading)
        except Decodes:
            asks = True
        if asks:
            self._put_inside()
        else:
            self.sampler = Sampler(self.reading, keep=self.decodes)
            if self.decodes and self.right == {}:
                raise ValueError("there is nothing to decode: the program has no observable")
        if decoder is not None and not (self.decodes or self.inside):
            raise ValueError(
                "what may the decoder see? Name the results of checks with c.syndrome(...). A program "
                "without them corrects its errors itself, and needs no decoder"
            )

    def _ideal(self, reading: Reading) -> tuple[dict[int, int] | None, bool]:
        """The values of the observables in shots without faults, and whether anything is named for a
        decoder.
        """
        sampler = Sampler(reading, ideal=True)
        ends = [end for run in sampler.batches(0, 0, IDEAL) for end in run.outcomes]
        self.quiet = Counter()
        for how, *_, number in ends:
            self.quiet[how.partition(" at ")[0]] += number
        right = right_values(
            values(there, ones) for how, _, there, ones, _ in ends if how == "return"
        )
        return right, sampler.marked

    def _put_inside(self) -> None:
        """Makes the decoder a part of the program."""
        noise = self.reading.noise
        right, _ = self._ideal(inside(self.reading, Judges(noise, self.decoder, clean=True)))
        self.right = right and dict.fromkeys(right, 0)  # the others are wrong
        self.counts.clear()  # the shots begin again
        self.inside, self.decodes = Judges(noise, self.decoder, counts=self.counts), False
        self.sampler = Sampler(inside(self.reading, self.inside))

    def run(
        self, shots: int, seed: int = 0, first: int = 0, threads: int = 0, scale: float = 1.0
    ) -> Shots:
        """Shots number `first` and the following ones of the stream `seed`, with all rates of the
        noise multiplied by `scale`. The decoders stay those for the scale 1.
        """
        try:
            return self._run(shots, seed, first, threads, scale)
        except Decodes:  # on a rare path
            self._put_inside()
            return self._run(shots, seed, first, threads, scale)

    def _run(self, shots: int, seed: int, first: int, threads: int, scale: float) -> Shots:
        visits, ends, warned = np.zeros(0, np.uint64), Counter[str](), False
        for run in self.sampler.batches(seed, first, shots, threads, scale):
            visits = run.visits + np.pad(visits, (0, len(run.visits) - len(visits)))
            for how, clean, there, ones, number in run.outcomes:
                if how == "return":
                    how = "wrong" if self._wrong(clean, there, ones) else "good"
                how, _, limit = how.partition(" at ")
                ends[how] += number
                ends["limit"] += number * bool(limit)
            if self.decodes:
                missed = (wrong for _, wrong in self._decoded(run, may_guess=True))
                ends["wrong"] = ends["missed"] = ends["missed"] + sum(int(x.sum()) for x in missed)
                warned = warned or self._warned(shots - int(visits[0]))
            self._sure()
        means = {k: v / max(shots, 1) for k, v in self.sampler.counts(visits).items()}
        return Shots(shots, ends["fail"], ends["wrong"], ends["discard"], ends["limit"], means)

    def ends(self, run: _engine.PathRun, threads: int = 0) -> np.ndarray:
        """How each shot of a run with given faults ends: GOOD, WRONG, ..."""
        ends, clean, there, ones = self.sampler.play(run, threads).each
        code, back = CODES[ends], ends == _engine.ENDS.index("return")
        good_there, good_ones = (
            sum(1 << k for k, v in (self.right or {}).items() if v or here)
            for here in (True, False)
        )
        wrong = back & (ones != good_ones)
        # for these, the slow way has something to say
        odd = (there != good_there) | wrong & clean | (self.right is None)
        for i in np.flatnonzero(back & odd)[:1]:
            self._wrong(bool(clean[i]), int(there[i]), int(ones[i]))
        code[wrong] = WRONG
        for numbers_, missed in self._decoded(run) if self.decodes else ():
            code[numbers_] = np.where(missed, WRONG, GOOD)
        self._sure()
        return code

    def _wrong(self, clean: bool, there: int, ones: int) -> bool:
        """Whether these observables are wrong as they are."""
        found = values(there, ones)
        wrong = check(found, self.right)
        if wrong and clean:
            right_values([self.right or {}, found])
        return wrong

    def _sure(self) -> None:
        if self.sampler.marked and not (self.decodes or self.inside):
            raise ValueError(
                "the program names a syndrome or a detector on a rare path, and nothing on the "
                "usual ones, so shall a decoder correct the shots or not?"
            )

    def _warned(self, rest: int) -> bool:
        """Warns if this run will need very many decoders."""
        seen = [n for n, _ in self.paths.values()]
        once = seen.count(1)
        # a new shot takes a new path about as often as a path has only one shot (Good and Turing)
        new = max(once - 3 * once**0.5, 0) / max(sum(seen), 1) * rest
        if len(seen) + new < MANY:
            return False
        minutes = self.seconds / max(len(seen), 1) * new / 60
        warnings.warn(
            f"{sum(seen)} shots have taken {len(seen)} different paths, and this run will take about "
            f"{new:.0f} more. Each needs a decoder of its own: {minutes:.1f} minutes for all of them",
            stacklevel=2,
        )
        return True

    def judge(self, answers: bytes | Iterable[bool]) -> Judge:
        """The decoder for the path with these answers."""
        path = answers if isinstance(answers, bytes) else bytes(answers)
        judge = self.judges.pop(path, None)
        if judge is None:
            start = time.perf_counter()
            judge = Judge(
                replayed(self.reading, map(bool, path)),
                self.decoder,
                remember=self.remember,
                counts=self.counts,
            )
            self.seconds += time.perf_counter() - start
            if len(self.judges) == KEPT:
                del self.judges[next(iter(self.judges))]
        self.judges[path] = judge
        return judge

    def _decoded(
        self, run: _engine.PathRun, *, may_guess: bool = False
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """For every path the numbers of its shots, and in which of them an observable is wrong after
        decoding.
        """
        for answers, _, numbers_, _, clean, records in run.paths:
            judge = self.judge(path := bytes(answers))
            before, _ = self.paths.get(path, (0, 0))
            self.paths[path] = before + len(records), len(judge.detectors)
            size = judge.circuit.num_measurements
            bits = unpack(np.ascontiguousarray(records).view(np.uint8), size)
            wrong = judge.wrong(bits, clean.astype(bool), may_guess=may_guess)
            yield numbers_, wrong.any(axis=1)

    @property
    def decoding(self) -> str:
        """What was done with the shots until now, for the report."""
        parts, shots = [], ""
        if self.inside:
            ends = [v for v in self.inside.found.values() if not v.middle]
            detectors = [len(v.judge.detectors) for v in ends]
            parts.append(f"{_many(len(self.inside.found) - len(ends), 'decoder')} in the program")
        elif self.decodes:
            detectors = [n for _, n in self.paths.values()]
            shots = f" ({_many(sum(shots for shots, n in self.paths.values() if not n), 'shot')})"
        else:
            return "no decoder: the program corrects itself"
        found = sorted(n for n in detectors if n)
        if found:
            least = f"{found[0]} to " if found[0] < found[-1] else ""
            each = f"a decoder of its own for each of {len(found)} paths"
            parts.append(
                f"{each if len(found) > 1 else 'one decoder'}, with {least}{_many(found[-1], 'detector')}"
            )
        if alone := len(detectors) - len(found):
            parts.append(
                f"{_many(alone, 'path')}{shots} without detectors, where an observable counts as it is"
            )
        return "; ".join(parts)


def _many(number: int, what: str) -> str:
    return f"{number} {what}{'s' * (number != 1)}"


def values(there: int, ones: int) -> dict[int, int]:
    """The observables in these bits."""
    return {k: ones >> k & 1 for k in numbers(there)}
