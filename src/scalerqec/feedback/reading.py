"""Finds out what a program does on all of its paths, without any shot.

A path is a row of answers to the questions that `if` and `while` ask. `Recorder` runs the function
with given answers until it asks for one more. What happens between two questions is a `Node`: a piece
of an ordinary circuit. So the program becomes a graph of nodes, which grows only where shots go.

**Bits.** In a node a bit is the parity of some variables, which are the bits that came from the node
before, then the results of this node, then what `compute` or a called program gave at its end. The
next node needs only the bits that Python still holds. So its first variables are independent
parities of these (`Node.kept`). After the answer to a question, the parity that was asked for is
known, and with it all bits that follow from it: `if a ^ b:` and then `if a == b:` asks only once.

**Joining.** After an `if`, and at the start of each turn of a loop, the program goes on in the same
way on all paths on which its variables are the same (see `source` and `keys`). There these paths have
one next node, `Activation.places`. Results in the variables are bits of this node, so they do not
make paths different. This is what keeps 100 rounds with a decision in each at some hundreds of nodes
and not at 2^100 paths.

**Calls.** A @dynamic function that is called by another one has a graph of its own (`Activation`),
and the same one for all calls with the same arguments. Its paths end with a return value, and the
caller goes on from there once for each different value.

**Trust.** All this is right only if the function does the same whenever it gets the same answers. So
every run compares all that it does with what is known from the runs before, the first run is done
twice, and what the function can see outside of itself must be the same before and after.
"""

from __future__ import annotations

import random
import weakref
from collections import deque
from collections.abc import Iterable
from contextlib import suppress
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np

from ..postselection import REPORT
from ..QEC.tracking import Span
from .keys import Hidden, Keys, contents
from .program import DEFAULTS, Bit, Dynamic, Machine, Stop, Text, Used, Where, where

LOST = -1  # the form of a bit that no run before this one still had
OUTSIDE = ("print", "input", "open")
ONCE = (
    "A @dynamic function runs once for each path and not once for each shot, so it may only run pieces "
    'of a circuit and return results. c.count("name") counts something in every shot'
)


FOR_DECODERS = {"detect", "syndrome"}  # kinds of steps


class Pause(BaseException):
    """The answers are used up."""


class Step(NamedTuple):
    """One thing that a node does, perhaps with the parity of some variables."""

    kind: str
    what: Any  # "text": the Text. "flip": (Pauli, qubit). "observe": the number of the observable.
    # "detect": (coordinates, tag, line of the program). "report": the same. "count": (name, amount)
    form: int = 0
    flip: bool = False


class Piece(NamedTuple):
    """What a node does, and how it ends."""

    steps: list[Step]
    kind: str  # "ask", "compute", "call", "join", "return" or "stop"
    forms: tuple[tuple[int, bool], ...]  # the bits that it asks for or gives to what comes next
    what: Any  # "compute": the key of the function. "call": the Activation. "stop": (how, limit).
    # "join" and "return": what makes the next node, with the key of the variables or of the value
    outputs: int  # new bits that come from `compute`; those of a call depend on the value


class Node:
    """A place in a program between two questions."""

    def __init__(self, activation: Activation, before: Node | None, key: Any, slots: int = 0):
        self.activation, self.key = activation, key
        self.before = before  # the first one from which a path came here
        self.when: tuple = ()  # grows with the time in the program
        self.slots = slots  # the bits that come from the node before
        self.kept: list[int] = []  # their forms there
        self.begun = False  # whether anything has happened here
        self.piece: Piece | None = None  # None until the function has been here
        self.results = 0
        self.alive = 0  # the variables that are needed after it, as a sum of 1 << number
        self.next: dict[Any, Node] = {}
        self.lines: list[Where] = []  # where the texts come from, and then how it ends

    @property
    def size(self) -> int:
        """The number of variables without the outputs."""
        return self.slots + self.results

    def after(self, key: Any) -> Node:
        """The next node for this answer or value."""
        if key not in self.next:
            self.next[key] = Node(self.activation, self, key)
        return self.next[key]

    def path(self) -> list[Any]:
        """The answers and values that lead here."""
        found, node = [], self
        while node.before:
            if node.key is not None:
                found.append(node.key)
            node = node.before
        return found[::-1]


class Activation:
    """A program with its arguments."""

    def __init__(self, function: Dynamic, shape: bytes, bits: int, used: Used, settings: tuple):
        self.function, self.shape, self.used, self.settings = function, shape, used, settings
        self.start = Node(self, None, None, bits)
        self.places: dict[Any, Node] = {}  # where paths join


class Recorder(Machine):
    """Runs a program with given answers, and writes down what is new."""

    def __init__(self, reading: Reading, activation: Activation, answers: Iterable[Any]):
        super().__init__(reading.noise, reading.texts)
        self.reading, self.used, self._settings = reading, activation.used, activation.settings
        self.node, self.answers = activation.start, deque(answers)
        self.steps: list[Step] = []
        self.lines: list[Where] = []
        self.size, self.results = 0, 0  # variables until now, and results among them
        self.living: list[weakref.ref[Bit]] = []
        self.asked: tuple[int, bool] | None = None  # a parity whose value has just become known
        self.fresh = self.over = False
        self.split = False  # paths have parted since they could join
        self.when: tuple = ()

    def _new(self, form: int, flip: bool) -> Bit:
        bit = Bit(self, form, flip)
        if form:
            self.living.append(weakref.ref(bit))
        return bit

    def _outputs(self, number: int) -> list[Bit]:
        return [self._new(1 << self.size + i, False) for i in range(number)]

    def _arguments(self) -> list[Bit]:
        bits = self._outputs(self.node.slots)
        self.size = len(bits)
        return bits

    def _begin(self) -> None:
        """Before anything happens in a node: gives the living bits their forms in it."""
        if self.over:
            raise Pause
        if not self.fresh:
            return
        self.fresh, node = False, self.node
        alive = [b for ref in self.living if (b := ref()) is not None and b.form > 0]
        self.living = [weakref.ref(b) for b in alive]
        if self.asked:
            form, value = self.asked
            top = form.bit_length() - 1
            for b in alive:
                if b.form >> top & 1:
                    b.form, b.flip = b.form ^ form, b.flip ^ value
        first, node.begun = not node.begun, True
        span = Span() if first else self.reading.span(node)
        for b in alive:
            rest, used = span.reduce(b.form)
            if rest and first:
                used = 1 << span.count
                span.add(b.form)
                node.kept.append(b.form)
            b.form = used if first or not rest else LOST
        node.slots = self.size = span.count
        self.results = 0

    def _end_node(
        self,
        kind: str,
        bits: Iterable[Bit],
        what: Any = None,
        outputs: int = 0,
        at: Where | None = None,
    ) -> None:
        """The node is complete. `at` says where this is, if it is not where the machine is called."""
        self._begin()
        forms = tuple((b.form, b.flip) for b in bits)
        piece, node = Piece(self.steps, kind, forms, what, outputs), self.node
        if node.piece is None:
            node.piece, node.results = piece, self.results
            node.lines = [*self.lines, at or where()]
            for ref in self.living:
                if (b := ref()) is not None and b.form > 0:
                    node.alive |= b.form
        elif node.piece != piece:
            raise ValueError(
                f"{node.activation.function.__name__} has not done the same as before with the same "
                "results. It may depend on nothing but its arguments and the results, and on no "
                "random numbers"
            )
        self.steps, self.lines = [], []

    def _answer(self) -> Any:
        """What the last question or call has given."""
        self.split = True
        if not self.answers:
            self.over = True
            raise Pause
        return self.answers.popleft()

    def _go(self, node: Node) -> None:
        if not node.begun and not node.when:
            node.when = self.when
        self.node, self.fresh = node, True

    def _run(self, text: Text) -> list[Bit]:
        self._begin()
        self.steps.append(Step("text", text))
        if self.node.piece is None:
            self.lines.append(where())
        bits = self._outputs(text.results)
        self.size, self.results = self.size + text.results, self.results + text.results
        return bits

    def _flip(self, pauli: str, qubit: int, bit: Bit) -> None:
        self._begin()
        if bit.form or bit.flip:
            self.steps.append(Step("flip", (pauli, qubit), bit.form, bit.flip))

    def _observe(self, number: int, bit: Bit) -> None:
        self._begin()
        self.steps.append(Step("observe", number, bit.form, bit.flip))

    def _detect(self, bit: Bit, coordinates: tuple[float, ...], tag: str, where: str) -> None:
        self._begin()
        self.steps.append(Step("detect", (coordinates, tag, where), bit.form, bit.flip))

    def _report(self, bit: Bit, where: str) -> None:
        self._begin()
        self.steps.append(Step("report", ((), REPORT, where), bit.form, bit.flip))

    def _syndrome(self, bit: Bit) -> None:
        self._begin()
        self.steps.append(Step("syndrome", None, bit.form, bit.flip))

    def _count(self, name: str, amount: int) -> None:
        self._begin()
        self.steps.append(Step("count", (name, amount)))

    def _value(self, bit: Bit) -> bool:
        self._begin()  # it may make the bit known
        if not bit.form:
            return bit.flip
        self._end_node("ask", [bit])
        form, flip = bit.form, bit.flip
        answer = self._answer()
        self.asked = form, flip ^ answer
        self._go(self.node.after(answer))
        return answer

    def _calculate(self, function: Any, bits: list[Bit], size: int) -> list[Bit]:
        self._end_node("compute", bits, self.reading.keys.key(function, how="taken"), size)
        self.asked = None
        self._go(self.node.after(None))
        return self._outputs(size)

    def _call(self, function: Dynamic, args: tuple, options: dict[str, Any]) -> Any:
        if not self.reading.join:
            return super()._call(function, args, options)
        bits: list[Bit] = []
        try:
            shape = self.reading.keys.key((args, options), bits, "call")
        except Hidden as error:
            raise TypeError(
                f"an argument of {function.__name__} cannot be compared with that in another run "
                f"({error}). Define it outside of the program"
            ) from error
        for b in bits:
            self._mine(b)
        callee = self.reading.activation(
            function, shape, len(bits), self.used, function.settings(*self._settings)
        )
        self._end_node("call", bits, callee)
        end = self._answer()
        self.asked = None
        self._go(self.node.after(end))
        value, number, self.used = end
        return self.reading.keys.value(value, self._outputs(number))

    def _join(self, when: tuple, variables: Any, items: list[Any]) -> None:
        self.when = when
        if not self.split or not self.reading.join or None in items or self.over:
            return
        self.split = False
        bits: list[Bit] = []
        try:
            key = when, self.reading.keys.key((variables, items), bits, "join"), self.used
        except Hidden:
            return  # each path goes on alone
        for b in bits:
            self._mine(b)
        self._end_node("join", bits, key)
        places = self.node.activation.places
        if key not in places:
            places[key] = Node(self.node.activation, self.node, None, len(bits))
            places[key].when = when
        before, self.node = self.node, places[key]
        before.next[None] = self.node
        if self.node.before is not before:  # what comes now is seen in runs on another path
            self.over = True
            raise Pause
        for ref in self.living:
            if (old := ref()) is not None:
                old.form = LOST
        self.living, self.size, self.results = [], len(bits), 0
        for i, bit in enumerate(bits):
            bit.form, bit.flip = 1 << i, False
            self.living.append(weakref.ref(bit))


class Reading:
    """All that is known about a program."""

    def __init__(self, program: Dynamic, noise: Any = None, *, join: bool = True):
        """Without `join`, paths never join, and called programs are treated as a part of their
        caller. This has the same meaning, and is there to test that.
        """
        if not isinstance(program, Dynamic):
            raise TypeError(f"expected a @dynamic program, not {program!r}")
        self.program, self.noise, self.join, self.keys = program, noise, join, Keys()
        self.texts: dict[Any, Text] = {}
        self.activations: dict[Any, Activation] = {}
        self.runs = 0
        # for elimination; to keep all of them would need more memory than everything else
        self.span = lru_cache(256)(lambda node: Span(node.kept))
        shape = self.keys.key(((), {}))
        self.start = self.activation(program, shape, 0, Used(), program.settings(*DEFAULTS)).start

    def activation(
        self, function: Dynamic, shape: bytes, bits: int, used: Used, settings: tuple
    ) -> Activation:
        """The program with these arguments; a new one if there was none."""
        number = self.keys.function(function)
        key = number, shape, used, settings
        if key not in self.activations:
            code = getattr(function.function, "__code__", None)
            for name in OUTSIDE:
                if code and name in code.co_names and name not in function.function.__globals__:
                    raise ValueError(f"{function.__name__} uses {name}. {ONCE}")
            copy = self.keys.functions[number]
            self.activations[key] = Activation(copy, shape, bits, used, settings)
        return self.activations[key]

    def expand(self, node: Node) -> Piece:
        """What happens at this node. Runs the function if this is not known yet."""
        if node.piece is None:
            self._run(node)
            if node.before is None:  # there was nothing to compare with
                self._run(node)
        assert node.piece is not None
        return node.piece

    def _run(self, node: Node) -> None:
        self.runs += 1
        activation, name = node.activation, node.activation.function.__name__
        first = node.before is None
        before = self._outside(activation, first)
        m = Recorder(self, activation, node.path())
        args, options = self.keys.value(activation.shape, m._arguments())
        try:
            value = activation.function.inside(m, args, options)
            if m.over:
                raise ValueError(
                    f"{name} catches BaseException. Catch Exception instead: a program is stopped "
                    "with another one when it asks for a result that is not known yet"
                )
            bits: list[Bit] = []
            try:
                shape = self.keys.key(value, bits)
            except Hidden as error:
                raise TypeError(
                    f"{name} returns something that cannot be compared with that on other paths: "
                    f"{error}"
                ) from error
            for b in bits:
                m._mine(b)
            m._end_node("return", bits, (shape, len(bits), m.used))
        except Pause:
            pass
        except Stop as stop:
            m._end_node("stop", (), (stop.how, stop.limit), at=where(stop))
        if self.keys.key((args, options), [], "call") != activation.shape:
            raise ValueError(f"{name} changes one of its arguments. Return the new value instead")
        after = self._outside(activation, first)
        for (what, number), old in before.items():
            if old != after.get((what, number)):
                raise ValueError(f"{name} changes {what}. {ONCE}")

    def _outside(self, activation: Activation, inside: bool) -> dict[tuple[str, int], Any]:
        """What the function can see outside of itself; also what is `inside` of objects."""
        first = activation.function.function
        found: dict[tuple[str, int], Any] = {}
        todo, done = [first], set()
        while todo:
            function = todo.pop()
            if id(function) in done or not (code := getattr(function, "__code__", None)):
                continue
            done.add(id(function))
            names = function.__globals__
            seen = {n: names[n] for n in code.co_names if n in names}
            for n, cell in zip(code.co_freevars, function.__closure__ or ()):
                seen[n] = contents(cell)
            seen["a default value"] = function.__defaults__
            for name, value in seen.items():
                found[name, id(function)] = self._look(value, inside)
                value = value[0] if isinstance(value, list) and len(value) == 1 else value
                value = getattr(value, "function", value)
                if getattr(value, "__globals__", None) is first.__globals__:
                    todo.append(value)  # another function of the same file
        kind, keys, *more = np.random.get_state()  # noqa: NPY002
        found["the state of random", 0] = random.getstate()
        found["the state of numpy.random", 0] = kind, keys.tobytes(), *more
        return found

    def _look(self, value: Any, inside: bool) -> tuple[bytes, bytes]:
        found = b""
        if inside:
            with suppress(Hidden):
                found = self.keys.key(value, how="inside")
        return self.keys.key(value, how="outside"), found
