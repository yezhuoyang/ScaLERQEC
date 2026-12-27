"""A decoder for every path.

A decoder needs a circuit with detectors, and every path has its own. A `Trail` is what happens on a
path, `Certain` finds the detectors in it, and `Judge` makes the decoder and says which shots it gets
wrong. `replayed` finds the path from the answers that its shots have got.

**What a decoder may see** the program has to say. The logical observable is as certain without
faults as a detector is, and nothing in a circuit tells them apart. So `c.syndrome` names the results
that belong to the checks of a code, and `c.detector` a whole detector. Besides, the decoder knows
all that the program has done: the answers that lead to its path, and the corrections (`knows`).

**Detectors** are sums of these results that are certain without faults. They are found from the
coins that decide the random results: a sum is certain if every coin is in an even number of its
results. When a result is certain given older ones, it completes a detector together with these. Of
several ways to foretell it the one with the newest results is taken, so detectors do not reach back
further than they must. (This is a greedy basis of a matroid in which newer results weigh more.) They
have no more results than their sum with a neighbour. So the checks of a round are compared with
those of the round before, as in circuits that are written by hand.

**What `compute` gave** is known to the decoder, but it is no linear function of the results. In the
circuit of a path it is the result of a new qubit that is random. So it is never foretold, and it can
foretell others: if a table says how to correct a random syndrome, then the next syndrome is the sum
of the last one and of what the correction changes.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from functools import reduce
from itertools import pairwise
from operator import xor
from typing import Any, NamedTuple

import numpy as np
import stim

from .. import _engine
from ..decoding import Decoder
from ..QEC.tracking import Span
from ..sampling import unpack
from .anchor import anchored
from .program import Text, numbers
from .reading import Node, Reading

NEAR = 1000  # so many detectors before a new one are compared with it

# A sum of the results of a path is an integer: bit r + 1 stands for result r, and bit 0 says whether
# the sum is inverted.


class Mark(NamedTuple):
    """A detector that the program names itself."""

    sum: int
    coordinates: tuple[float, ...]
    tag: str
    where: str


class Certain:
    """Which sums of results have a certain value if there is no noise."""

    def __init__(self, circuit: stim.Circuit):
        count = circuit.num_measurements
        lines = [f"OBSERVABLE_INCLUDE({r}) rec[{r - count}]" for r in range(count)]
        table = _engine.compile_circuit("\n".join([str(circuit), *lines]))
        # the coins that decide each result, and the faults that flip it, one bit for each
        self.coins = transposed(table.coin_start, table.coin_bits, count)
        self.faults = transposed(table.start, table.bits, count)
        sample = circuit.without_noise().reference_sample() if count else []
        self.sample = sum(1 << r + 1 for r, value in enumerate(sample) if value)

    def coin(self, s: int) -> int:
        """The coins that decide a sum of results."""
        return reduce(xor, (self.coins[r - 1] for r in numbers(s & ~1)), 0)

    def even(self, s: int) -> int:
        """This certain sum with the sign with which it is 0."""
        return s & ~1 | (s & self.sample).bit_count() & 1

    def among(self, parts: Sequence[int]) -> list[int]:
        """All certain sums of these sums of results, which have the order of time."""
        newest = Newest()
        found: list[int] = []
        # Each row is a sum of results: the faults that flip it, and behind them the results.
        words = max(map(int.bit_length, self.faults), default=0) // 64 + 1
        cost = np.array([1 << 32] * words + [1] * (len(self.faults) // 64 + 1))
        rows, count = np.zeros((4 * len(parts), len(cost)), np.uint64), 0
        for i, s in enumerate(parts):
            if (older := newest.add(i, self.coin(s))) is None:
                continue
            whole = reduce(xor, (parts[k] for k in numbers(older)), s)
            faults = reduce(xor, (self.faults[r - 1] for r in numbers(whole)), 0)
            both = faults | whole << 64 * words
            new = np.frombuffer(both.to_bytes(8 * len(cost), "little"), np.uint64)
            # With an earlier one it may be the same check at two times, and fewer faults flip it. The
            # newest one is the best among equals.
            others = rows[max(count - NEAR, 0) : count][::-1]
            while True:
                if count == len(rows):
                    rows = np.concatenate([rows, np.zeros_like(rows)])
                rows[count], count = new, count + 1
                costs = (np.bitwise_count(others ^ new) * cost).sum(axis=1)
                best = costs.argmin() if len(costs) else 0
                if not len(costs) or costs[best] >= (np.bitwise_count(new) * cost).sum():
                    break
                new = others[best] ^ new
            found.append(int.from_bytes(new[words:].tobytes(), "little"))
        return found

    def rest(self, asked: Iterable[int]) -> dict[int, int | None]:
        """What makes these sums certain: a sum of older results that has always the same value, up
        to its sign, or None for a random one. (Older than the newest one in it.)
        """
        waiting: dict[int, list[int]] = defaultdict(list)
        for s in asked:
            waiting[(s & ~1).bit_length()].append(s)
        rest: dict[int, int | None] = dict.fromkeys(waiting.pop(0, []), 0)
        newest = Newest()
        for r, coins in enumerate(self.coins):
            for s in waiting.get(r + 2, ()):
                left, used = newest.explain(self.coin(s))
                rest[s] = None if left else used << 1
            newest.add(r, coins)
        return rest


class Newest:
    """A basis of sums of coins that is made of the newest parts."""

    def __init__(self) -> None:
        self.rows: dict[int, tuple[int, int]] = {}  # top bit -> the sum, and the parts that have it

    def explain(self, coins: int) -> tuple[int, int]:
        """What is left of a sum of coins, and the parts whose sum has the others."""
        used = 0
        while coins and (row := self.rows.get(coins.bit_length())):
            coins, used = coins ^ row[0], used ^ row[1]
        return coins, used

    def add(self, number: int, coins: int) -> int | None:
        """Adds the newest part. Returns the older parts that foretell it, or None if it is random."""
        left, used = self.explain(coins)
        if left:
            self.rows[left.bit_length()] = left, used | 1 << number
            return None
        if used:  # the oldest one goes, because the others foretell it
            oldest = used & -used
            for top, (v, others) in self.rows.items():
                if others & oldest:
                    self.rows[top] = v, others ^ used ^ 1 << number
        return used


def transposed(start: np.ndarray, bits: np.ndarray, rows: int) -> list[int]:
    """The columns that have each of these rows, as integers with one bit for each column."""
    columns = np.searchsorted(start, np.arange(len(bits)), side="right") - 1
    order = np.argsort(bits, kind="stable")
    ends = np.searchsorted(bits[order], np.arange(rows + 1))
    out = []
    for a, b in pairwise(ends.tolist()):
        there = np.zeros(len(start), bool)
        there[columns[order[a:b]]] = True
        out.append(int.from_bytes(np.packbits(there, bitorder="little").tobytes(), "little"))
    return out


class Trail:
    """What happens on one path of a program.

    Attributes:
        marks: The detectors that the program names.
        observables: The sum of results that each of them is.
        syndrome: The sums that the decoder may see.
        asked: The sums that `if` and `while` ask for. They are 0 on this path.
        used: The sums that have decided about corrections.
        tables: What `compute` gets, and what it gives.
        count: The number of results, with these bits.
    """

    def __init__(self) -> None:
        self.marks: list[Mark] = []
        self.observables: dict[int, int] = {}
        self.syndrome: list[int] = []
        self.asked: list[int] = []
        self.used: list[int] = []
        self.lines: list[str] = []
        self.tables: list[tuple[list[int], list[int]]] = []
        self.count = self.qubits = 0

    def run(self, text: Text) -> list[int]:
        """A piece of a circuit. Returns its results as sums."""
        self.lines.append(str(text.circuit))
        self.qubits = max(self.qubits, text.circuit.num_qubits)
        new = self._results(text.results)
        self.used += [new[r] for r in text.controls]
        return new

    def table(self, given: list[int], outputs: int) -> list[int]:
        """What `compute` gives for these sums."""
        self.lines += [""] * outputs
        self.tables.append((given, self._results(outputs)))
        return self.tables[-1][1]

    def _results(self, number: int) -> list[int]:
        self.count += number
        return [1 << self.count - number + 1 + i for i in range(number)]

    def flip(self, pauli: str, qubit: int, s: int) -> None:
        """A correction that depends on a sum."""
        self.used.append(s)
        self.lines += [f"C{pauli} rec[{r - 1 - self.count}] {qubit}" for r in numbers(s & ~1)]
        self.lines += [f"{pauli} {qubit}"] * (s & 1)
        self.qubits = max(self.qubits, qubit + 1)

    def observe(self, number: int, s: int) -> None:
        """Adds results to an observable."""
        self.observables[number] = self.observables.get(number, 0) ^ s

    @property
    def text(self) -> str:
        """The circuit, with noise and without detectors and observables. What a table gives is the
        result of a random qubit there.
        """
        new = self.qubits
        return "\n".join(line or f"RX {new}\nM {new}" for line in self.lines)


def replayed(reading: Reading, answers: Iterable[bool]) -> Trail:
    """The path of a program with these answers to the questions of `if` and `while`."""
    answers, trail = iter(answers), Trail()
    node, bits = reading.start, list[int]()
    stack: list[tuple[Node, list[int]]] = []
    while True:
        piece = node.piece
        assert piece is not None
        for step in piece.steps:
            value = total(bits, step.form, step.flip)
            match step.kind:
                case "text":
                    bits += trail.run(step.what)
                case "flip":
                    pauli, qubit = step.what
                    trail.flip(pauli, qubit, value)
                case "observe":
                    trail.observe(step.what, value)
                case "detect" | "report":
                    trail.marks.append(Mark(value, *step.what))
                case "syndrome":
                    trail.syndrome.append(value)
        forms = [total(bits, *form) for form in piece.forms]
        if piece.kind == "join":
            node, bits = node.after(None), forms
            continue
        if piece.kind == "call":
            stack.append((node, bits))
            node, bits = piece.what.start, forms
            continue
        key = None
        if piece.kind == "ask":
            key = next(answers)
            trail.asked.append(forms[0] ^ key)
        elif piece.kind == "compute":
            bits += trail.table(forms, piece.outputs)
        elif piece.kind == "return" and stack:
            (node, bits), key = stack.pop(), piece.what
            bits += forms
        else:
            return trail
        node = node.after(key)
        bits = [total(bits, form) for form in node.kept]


def total(bits: Sequence[int], form: int, flip: bool = False) -> int:
    """The sum of these variables of a node as a sum of results of the path."""
    return reduce(xor, (bits[v] for v in numbers(form)), int(flip))


class Judge:
    """The decoder of one path.

    It sees the detectors that the program names, and all certain sums of what it `knows`.
    """

    def __init__(
        self,
        trail: Trail,
        decoder: Any,
        *,
        middle: bool = False,
        remember: bool | None = None,
        counts: Counter[str] | None = None,
    ):
        """In the `middle` of a program an observable can still be random: there it is only the
        question whether faults have flipped it. `counts` is for all decoders of a program, see
        `Decoder.counts`.
        """
        circuit = stim.Circuit(trail.text)
        certain = Certain(circuit)
        self.detectors: list[int] = []
        # sums that never change in shots without faults if the detectors with these names are right
        self.doubts: list[tuple[int, str]] = []
        self.observables: dict[int, int] = {}
        lines: list[tuple[str, int, Any, str]] = []  # what comes behind the circuit
        seen = Span()

        asked = Known(certain, trail.asked)
        marks = [(mark, *asked.rest(mark.sum)) for mark in trail.marks]
        rest = certain.rest(s for _, s, _ in marks)
        for mark, s, sure in marks:
            # what `compute` gives is not as random as it looks here
            if (older := rest[s]) is None or not (sure or trail.tables):
                raise ValueError(f"the detector in {mark.where} is random. {CERTAIN}")
            if not sure:
                self.doubts.append((older, mark.where))
            if whole := (s ^ older) & ~1:
                seen.add(whole)
                self.detectors.append(certain.even(whole))
                lines.append(("DETECTOR", whole, mark.coordinates or None, mark.tag))
        parts = knows(trail)
        for s in certain.among(sorted(parts, key=int.bit_length)):
            if seen.add(s):
                self.detectors.append(certain.even(s))
                lines.append(("DETECTOR", s, None, ""))
        known = Known(certain, parts)
        self.told: int | None = None  # a sum that the decoder sees, if this is the question
        for k, s in sorted(trail.observables.items()):
            # in the middle not compared with an older result, because this can be wrong, too
            whole, sure = (s & ~1, not certain.coin(s)) if middle else known.rest(s & ~1)
            if middle and not sure:
                circuit = anchored(circuit, k, whole)
            elif not sure:
                raise ValueError(
                    f"observable {k} is random on a path, or random for a decoder that sees only what "
                    "c.syndrome names. So no value of it is right"
                )
            elif whole and not seen.add(whole):
                if not middle:
                    raise ValueError(
                        f"the decoder would see observable {k} itself, because this is a sum of "
                        "results in detectors, in the syndrome and in decisions"
                    )
                self.told = certain.even(whole)
            self.observables[k] = certain.even(whole)
            lines.append(("OBSERVABLE_INCLUDE", whole, k, ""))
        for name, s, arguments, tag in lines:
            targets = [stim.target_rec(r - 1 - trail.count) for r in numbers(s)]
            circuit.append(name, targets, arguments, tag=tag)
        self.circuit = circuit
        # without one of them there is nothing to decode
        some = self.detectors and self.observables and self.told is None
        self.decoder = Decoder(circuit, decoder, remember=remember) if some else None
        if self.decoder and counts is not None:
            self.decoder.counts = counts

    @property
    def steady(self) -> bool:
        """Whether the decoder certainly gives the same answer to the same question."""
        return self.decoder is None or self.decoder._steady

    def fired(self, bits: np.ndarray) -> np.ndarray:
        """The detectors that fire in each shot, bit-packed. `bits` are its results."""
        found = np.array([parity(bits, s) for s in self.detectors], bool).reshape(-1, len(bits))
        return np.packbits(found.T, axis=1, bitorder="little")

    def flipped(self, bits: np.ndarray) -> np.ndarray:
        """Which observables the faults have flipped, if the decoder is right, as rows of bools: none, if it
        has no answer.
        """
        size = 1 + max(self.observables)
        if self.told is not None:
            return np.repeat(parity(bits, self.told)[:, None], size, axis=1).astype(bool)
        if not self.decoder:
            return np.zeros((len(bits), size), bool)
        said = self.decoder(det := self.fired(bits))
        self.decoder.counts["asked"] += len(det)
        self.decoder.counts["nothing"] += int(self.decoder.silent(det).sum())
        return unpack(said, size)

    def wrong(self, bits: np.ndarray, clean: np.ndarray, *, may_guess: bool = False) -> np.ndarray:
        """Which observables are wrong after decoding, as rows of bools. `clean` says for each shot
        whether it had no faults.
        """
        for s, where in self.doubts:
            if clean.any() and np.ptp(parity(bits, s)[clean]):
                raise ValueError(f"the detector in {where} is random. {CERTAIN}")
        det = self.fired(bits)
        out = np.zeros((len(bits), 1 + max(self.observables, default=0)), bool)
        for k, s in self.observables.items():
            out[:, k] = parity(bits, s)
        if det[clean].any() or out[clean].any():
            raise RuntimeError("a detector fires without faults: this is a bug, please report it")
        if self.decoder:
            obs = np.packbits(out, axis=1, bitorder="little")
            out = unpack(self.decoder.mistakes(det, obs, may_guess=may_guess), out.shape[1])
        return out


class Known:
    """Sums that are known, and what they say about others."""

    def __init__(self, certain: Certain, sums: Sequence[int]):
        self.certain, self.sums = certain, sums
        self.span = Span(certain.coin(s) for s in sums)

    def rest(self, s: int) -> tuple[int, bool]:
        """A sum together with the known ones that it needs to be certain, and whether it is then."""
        left, used = self.span.reduce(self.certain.coin(s))
        return reduce(xor, (self.sums[i] for i in numbers(used)), s), not left


def knows(trail: Trail) -> list[int]:
    """What a decoder knows on a path, as independent sums of results.

    These are the syndrome, all that the program has used, in answers and in corrections, and what
    `compute` has made of nothing but these.
    """
    span, found = Span(), []

    def add(s: int) -> None:
        if span.add(s & ~1):
            found.append(s & ~1)

    for s in (*trail.syndrome, *trail.asked, *trail.used):
        add(s)
    for given, outputs in trail.tables:
        if not any(span.reduce(s & ~1)[0] for s in given):
            for s in outputs:
                add(s)
    return found


CERTAIN = (
    "A detector is a sum of results that is always the same on its path if there are no faults"
)


def parity(bits: np.ndarray, s: int) -> np.ndarray:
    """The value of a sum of results for every shot."""
    where = [r - 1 for r in numbers(s & ~1)]
    return bits[:, where].sum(axis=1) + (s & 1) & 1
