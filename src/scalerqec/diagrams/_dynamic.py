"""Diagrams of `@dynamic` programs: Python functions whose circuit depends on results.

A `Recorder` runs the function and writes down what it does. It has no qubits: each result is only a name, and when the function asks for the value
of one, the recorder answers. It runs the function again with other answers until it has seen both sides of every decision, but not every
combination of them. The source says which steps belong to which ``if`` and to which turn of a loop. All this becomes lines for
`scalerqec.diagrams._text`, so these programs look like those that are written as a text.
"""

from __future__ import annotations

import ast
import inspect
import sys
from collections import Counter, deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import FrameType
from typing import Any

from ..feedback.program import Bit, Dynamic, Machine, Stop, Text, _both, numbers
from ..feedback.source import Items, Places, placed, written
from ..language import clifford as c
from ._text import Asked, Flip, Inside, Leave, Seen, Turns, walk

RUNS = 64
"""So often a function runs at most."""
TURNS = 3
"""So many turns of a loop stand beside each other if they differ."""


@dataclass
class Event:
    """Something that a function does.

    Attributes:
        node: The line for the diagram, or None for a decision.
        path: Where it happens: for each block around it the statement, which part of it, and which turn, and then the statement itself.
        line: The line in the source.
        asked: For a decision: the results, and the answer.
        made: The numbers of the results that it makes. They get their names later.
        said: For a text, how the program has it, without the noise of a model.
    """

    node: Any
    path: tuple[tuple[int, str, int], ...]
    line: int
    asked: tuple[tuple[int, ...], bool] | None = None
    made: tuple[int, ...] = ()
    reads: tuple[int, ...] = ()
    more: Any = None
    said: str = ""


class _Seen(Places):
    """Knows the turns of the loops, and what a ``for`` runs over."""

    def __init__(self) -> None:
        super().__init__(lambda how: Stop(how, limit=True))
        self.values: list[dict[int, Any]] = []

    def each(self, loop: int, items: Iterable[Any]) -> Any:
        return self._noted(loop, super().each(loop, items))

    def _noted(self, loop: int, items: Items) -> Iterator[Any]:
        for x in items:
            self.calls[-1].items[-loop] = x
            yield x


class Source:
    """A function, with the places of its statements."""

    def __init__(self, of: Dynamic) -> None:
        self.of = of
        self.places: Places = _Seen()
        self.inner = None if of.text else written(of.function)
        run = placed(of.function, self.places, self.inner) if self.inner else None
        if run is None:  # a text, or a function whose source Python cannot find
            run, self.places = of._placed, of._places
        self.run = run
        self.code = getattr(self.run, "__code__", None)
        self.loops = dict[int, int]()  # the number of each loop, by its statement
        self.tests = dict[int, ast.expr]()
        self.rows = dict[int, int]()
        self.lines: list[str] = of.source.splitlines()
        if self.inner:
            for x in ast.walk(self.inner):
                if isinstance(x, ast.While) and isinstance(x.test, ast.BoolOp):
                    first: Any = x.body[0]
                    self.loops[id(x)] = first.value.args[0].value
                    self.tests[id(x)] = x.test.values[1]
                elif isinstance(x, ast.For) and isinstance(x.iter, ast.Call):
                    number: Any = x.iter.args[0]
                    self.loops[id(x)], self.tests[id(x)] = number.value, x.iter.args[1]
                elif isinstance(x, ast.If):
                    self.tests[id(x)] = x.test
            try:
                first_line = inspect.getsourcelines(of.function)[1]
            except (OSError, TypeError):
                first_line = self.inner.lineno
            self.rows = {first_line + i: i + 1 for i in range(len(self.lines))}

    def path(self, frame: FrameType) -> tuple[tuple[int, str, int], ...]:
        """The statements around the place where this frame is."""
        if not self.inner:
            return ()
        line, column = _position(frame)
        out, body = list[tuple[int, str, int]](), self.inner.body
        while True:
            s = next((x for x in body if _has(x, line, column) and not _ours(x)), None)
            if s is None:
                return tuple(out)
            test = self.tests.get(id(s))
            parts = [(name, getattr(s, name, None)) for name in ("body", "orelse", "finalbody")]
            for h in getattr(s, "handlers", ()):
                parts.append(("body", h.body))
            for h in getattr(s, "cases", ()):
                parts.append(("body", h.body))
            inside = next(
                (
                    (n, b)
                    for n, b in parts
                    if isinstance(b, list)
                    and any(_has(x, line, column) and not _ours(x) for x in b)
                ),
                None,
            )
            if (
                inside is None
                or test is not None
                and _has(test, line, column)
                and not isinstance(s, ast.For)
            ):
                out.append((id(s), "", 0))
                return tuple(out)
            turn = (
                self.places.calls[-1].turns.get(self.loops[id(s)], 0)
                if id(s) in self.loops and inside[0] == "body"
                else 0
            )
            out.append((id(s), inside[0], turn))
            body = inside[1]


def _ours(x: ast.stmt) -> bool:
    """Whether it is one of the calls that count the turns."""
    return isinstance(x, ast.Expr) and x.lineno == x.end_lineno and x.col_offset == x.end_col_offset


def _position(frame: FrameType) -> tuple[int, int]:
    code = frame.f_code
    if hasattr(code, "co_positions"):  # Python 3.11
        from itertools import islice

        line, _, column, _ = next(islice(code.co_positions(), frame.f_lasti // 2, None))
        if line is not None:
            return line, -1 if column is None else column
    return frame.f_lineno, -1


def _has(x: Any, line: int, column: int) -> bool:
    if not x.lineno <= line <= x.end_lineno:
        return False
    if column < 0:
        return True
    return (x.lineno, x.col_offset) <= (line, column) and (line, column) < (
        x.end_lineno,
        x.end_col_offset,
    )


class Recorder(Machine):
    """Runs a program once, with these answers, and then with False."""

    def __init__(
        self, answers: Sequence[bool], sources: dict[int, Source], noise: Any = None
    ) -> None:
        super().__init__(noise)
        self.answers, self.sources = answers, sources
        self.given: list[tuple[tuple[Any, ...], bool]] = []  # each decision: where, and the answer
        self.times = Counter[Any]()
        self._made = 0
        self.events: list[Event] = []
        self.inputs: dict[int, tuple[int, ...]] = {}  # what stands in a | b, by its number
        self.now: list[Source] = []
        self.calls: dict[str, list[tuple[Source, list[Event], dict[int, str], Any]]] = {}

    # Where

    def _where(self) -> tuple[tuple[tuple[int, str, int], ...], int]:
        source, frame = self.now[-1], sys._getframe(1)
        while frame is not None and frame.f_code is not source.code:
            frame = frame.f_back  # type: ignore[assignment]
        return (source.path(frame), frame.f_lineno) if frame is not None else ((), 0)

    def _add(
        self, node: Any, made: Iterable[Bit] = (), reads: Iterable[Bit] = (), more: Any = None
    ) -> None:
        path, line = self._where()
        self.events.append(
            Event(
                node,
                path,
                line,
                None,
                tuple(numbers(b.form)[0] for b in made),
                self._all(reads),
                more,
            )
        )

    def _all(self, bits: Iterable[Bit]) -> tuple[int, ...]:
        """The results in these bits."""
        found = [i for b in bits for i in numbers(b.form)]
        return tuple(dict.fromkeys(j for i in found for j in self.inputs.get(i, (i,))))

    def _bits(self, n: int) -> list[Bit]:
        self._made += n
        return [self._new(1 << i, False) for i in range(self._made - n, self._made)]

    # What a machine does

    def __call__(self, text: Any) -> Any:
        self.said = text
        return super().__call__(text)

    def _run(self, text: Text) -> list[Bit]:
        bits = self._bits(text.results)
        self._add(("text", str(text.circuit if self.noise else self.said)), bits, (), text.reports)
        self.events[-1].said = f"{self.said}"
        return bits

    def _value(self, bit: Bit) -> bool:
        path, line = self._where()
        place = (id(self.now[-1]), tuple((s, part) for s, part, _ in path), line)
        self.times[place] += 1
        i = len(self.given)
        answer = self.answers[i] if i < len(self.answers) else self.times[place] > TURNS
        self.given.append(((place, path), answer))
        self.events.append(Event(None, path, line, (self._all([bit]), answer)))
        return answer

    def _flip(self, pauli: str, qubit: int, bit: Bit) -> None:
        if bit.form or bit.flip:
            self._add(("flip", pauli, qubit), (), [bit])

    def _calculate(self, function: Any, bits: list[Bit], size: int) -> list[Bit]:
        made = self._bits(size)
        if function is _both:  # a & b and a | b are no steps
            self.inputs[numbers(made[0].form)[0]] = self._all(bits)
            return made
        self._add(("compute", getattr(function, "__name__", "table")), made, bits)
        return made

    def _report(self, bit: Bit, where: str) -> None:
        """The decoder sees it. It has a wire already."""

    def _observe(self, number: int, bit: Bit) -> None:
        self._add(("sum", f"L{number}"), (), [bit])

    def _detect(self, bit: Bit, coordinates: tuple[float, ...], tag: str, where: str) -> None:
        self._add(("detector",), (), [bit])

    def _syndrome(self, bit: Bit) -> None:
        last = self.events[-1] if self.events else None
        path, line = self._where()
        if last and last.node == ("syndrome",) and last.path == path:
            last.reads += self._all([bit])
        else:
            self.events.append(Event(("syndrome",), path, line, None, (), self._all([bit])))

    def _decode(self, bit: Bit, decoder: Any) -> Bit:
        (made,) = self._bits(1)
        self._add(
            (
                "decode",
                getattr(decoder, "name", "")
                or (decoder if isinstance(decoder, str) else "decoder"),
            ),
            [made],
            [bit],
        )
        return made

    def _count(self, name: str, amount: int) -> None:
        self._add(("count", name))

    def _end(self, how: str, when: Any) -> None:
        bit = self._bit(when)
        if not bit.form:
            if bit.flip:
                self._add(("end", how))
                raise Stop(how)
            return
        self._add(("end", how), (), [bit])

    def _call(self, function: Dynamic, args: tuple, options: dict[str, Any]) -> Any:
        if not self.now:
            return self._enter(function, args, options)[0]
        path, line = self._where()
        outside, self.events = self.events, []
        given = [b for b in _flat([args, options]) if isinstance(b, Bit)]
        event = Event(("call", function.__name__), path, line, None, (), self._all(given))
        outside.append(event)
        try:
            back, _source, _names = self._enter(function, args, options)
            event.made = tuple(
                numbers(b.form)[0] for b in _flat([back]) if isinstance(b, Bit) and b.form
            )
        finally:
            inside, self.events = self.events, outside
            event.more = tuple(sorted(_qubits(inside)))
            self.calls.setdefault(function.__name__, []).append(
                (self._source(function), inside, _named(function, args, options), None)
            )
        return back

    def _source(self, function: Dynamic) -> Source:
        if id(function) not in self.sources:
            self.sources[id(function)] = Source(function)
        return self.sources[id(function)]

    def _enter(
        self, function: Dynamic, args: tuple, options: dict[str, Any]
    ) -> tuple[Any, Source, Any]:
        from ..feedback.source import Call

        source, before = self._source(function), self._settings
        self._settings = most, then, _ = function.settings(*before)
        source.places.calls.append(Call(self, most, then))
        self.now.append(source)
        try:
            return source.run(self, *args, **options), source, None
        finally:
            self.now.pop()
            source.places.calls.pop()
            self._settings = before


def _flat(x: Any) -> Iterator[Any]:
    if isinstance(x, (list, tuple)):
        for y in x:
            yield from _flat(y)
    elif isinstance(x, dict):
        yield from _flat([*x.values()])
    else:
        yield x


def _qubits(events: Iterable[Event]) -> set[int]:
    out = set[int]()
    for e in events:
        if e.node and e.node[0] == "text":
            for x, _ in walk(c.parse(e.node[1]).lines):
                if isinstance(x, c.Operation):
                    out |= {t.number for t in x.targets if isinstance(t, c.Qubit)}  # type: ignore[misc]
        elif e.node and e.node[0] == "flip":
            out.add(e.node[2])
        elif e.node and e.node[0] == "call":
            out |= {*e.more}
    return out


def _named(function: Dynamic, args: tuple, options: dict[str, Any]) -> dict[int, str]:
    """The names of the bits that a program is given: those of its parameters."""
    try:
        given = inspect.signature(function.function).bind(None, *args, **options).arguments
    except (TypeError, ValueError):
        return {}
    out = dict[int, str]()
    for name, value in given.items():
        bits = [b for b in _flat([value]) if isinstance(b, Bit) and b.form]
        for i, b in enumerate(bits):
            out.setdefault(numbers(b.form)[0], name if isinstance(value, Bit) else f"{name}[{i}]")
    return out


# From events to lines


@dataclass
class Builder:
    """Puts what several runs have done into the blocks of the source."""

    source: Source
    free: dict[tuple[int, int], str] = field(
        default_factory=dict
    )  # names for results without one, by the statement
    detectors: int = 0

    def lines(self, runs: Sequence[tuple[Sequence[Event], Mapping[int, str]]]) -> tuple[Any, ...]:
        self.runs = [(events, dict(names)) for events, names in runs]
        self.known = {id(events): names for events, names in self.runs}
        some = [(events, names) for events, names in self.runs]
        if not self.source.inner:
            return tuple(self.sequence([(e, n) for e, n in some], None))
        return tuple(self.block(self.source.inner.body, some, 0))

    def block(
        self, body: Sequence[Any], runs: Any, depth: int, asked: tuple[str, ...] = ()
    ) -> Iterator[Any]:
        for s in body:
            if _ours(s):
                continue
            here = [
                ([e for e in events if len(e.path) > depth and e.path[depth][0] == id(s)], names)
                for events, names in runs
            ]
            reached = [x for x in here if x[0]]
            if isinstance(s, ast.If):
                yield from self.choice(s, reached, depth)
            elif isinstance(s, ast.While | ast.For):
                yield from self.loop(s, reached, depth)
            elif isinstance(s, ast.With | ast.Try | ast.Match):
                for name, part in self._blocks(s):
                    yield from self.block(part, self._in(reached, depth, name), depth + 1, asked)
            elif isinstance(s, ast.Return | ast.Break | ast.Continue):
                yield from self.sequence(reached, s)
                if asked:
                    says = {
                        ast.Return: "return",
                        ast.Break: "leave the loop",
                        ast.Continue: "next turn",
                    }[type(s)]
                    yield Leave(says, asked, place=_place(self.source, s.lineno))
            else:
                yield from self.sequence(reached, s)

    def _blocks(self, s: Any) -> Iterator[tuple[str, Any]]:
        for name in ("body", "orelse", "finalbody"):
            if part := getattr(s, name, None):
                yield name, part
        for h in (*getattr(s, "handlers", ()), *getattr(s, "cases", ())):
            yield "body", h.body

    def _in(self, runs: Any, depth: int, part: str, turn: int | None = None) -> Any:
        found = [
            (
                [
                    e
                    for e in events
                    if e.path[depth][1] == part and (turn is None or e.path[depth][2] == turn)
                ],
                names,
            )
            for events, names in runs
        ]
        return [x for x in found if x[0]]

    def choice(self, s: ast.If, runs: Any, depth: int) -> Iterator[Any]:
        test = self._in(runs, depth, "")
        bits = [(e, names) for events, names in test for e in events if e.asked]
        yield from self.sequence(
            [([e for e in events if not e.asked], names) for events, names in test], s
        )
        if not bits:  # the function knows the answer
            yield from self.block(s.body, self._in(runs, depth, "body"), depth + 1)
            yield from self.block(s.orelse, self._in(runs, depth, "orelse"), depth + 1)
            return
        reads = self._reads(bits)
        condition = Asked(_short(s.test), reads)
        then = tuple(self.block(s.body, self._in(runs, depth, "body"), depth + 1, reads))
        other = tuple(self.block(s.orelse, self._in(runs, depth, "orelse"), depth + 1, reads))
        if then or other:
            yield c.If(((condition, then),), other or None, place=_place(self.source, s.lineno))

    def _reads(self, bits: Any) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(names.get(i, f"m[{i}]") for e, names in bits for i in e.asked[0])
        )

    def loop(self, s: Any, runs: Any, depth: int) -> Iterator[Any]:
        place = _place(self.source, s.lineno)
        test = self.source.tests.get(id(s), getattr(s, "test", None))
        first = self._in(runs, depth, "")
        bits = [(e, names) for events, names in first for e in events if e.asked]
        turns = sorted(
            {e.path[depth][2] for events, _ in runs for e in events if e.path[depth][1] == "body"}
        )
        bodies = [
            tuple(self.block(s.body, self._in(runs, depth, "body", t), depth + 1)) for t in turns
        ]
        bodies = [b for b in bodies if b]
        reads = self._reads(bits)  # after the body, which names them
        if isinstance(s, ast.While):
            most = self.source.of.most or 100
            after = {"discard": ", then discard", "go on": ", then go on"}.get(
                self.source.of.then or "", ""
            )
            head = f"while {_short(test)}, at most {most} times{after}"  # type: ignore[arg-type]
            if bodies:
                yield Turns(head, reads, max(bodies, key=_size), place=place)
        elif bodies:
            head = f"for {ast.unparse(s.target)} in {_short(test)}"  # type: ignore[arg-type]
            if all(str(b) == str(bodies[0]) for b in bodies):
                yield Turns(head, (), bodies[0], place=place)
            else:
                for i, b in enumerate(bodies[:TURNS]):
                    yield Turns(
                        f"{head}: turn {i + 1}" if i == 0 else f"turn {i + 1}", (), b, place=place
                    )
                if len(bodies) > TURNS:
                    more = len(bodies) - TURNS
                    yield Turns(f"… {more} more turn{'s' * (more > 1)}", (), (), place=place)
        yield from self.block(s.orelse, self._in(runs, depth, "orelse"), depth + 1)

    # One statement

    def sequence(self, runs: Any, s: Any) -> Iterator[Any]:
        """What one statement does. If it asks for a result, each answer has a frame."""
        runs = [x for x in runs if x[0]]
        if not runs:
            return
        for events, names in runs:
            for e in events:
                if e.node and e.node[0] == "text":
                    for r in e.more or ():  # results that the noise model has added
                        names.setdefault(
                            e.made[r],
                            f"report[{sum(x.startswith('report[') for x in names.values())}]",
                        )
            self.name([i for e in events for i in e.made], names, s, [e for e in events if e.made])
        yield from self._from(runs)

    def _from(self, runs: Any) -> Iterator[Any]:
        events, names = max(
            runs, key=lambda x: next((i for i, e in enumerate(x[0]) if e.asked), len(x[0]))
        )
        for i, e in enumerate(events):
            if e.asked:
                yes, no = (
                    [
                        (ev[i + 1 :], n)
                        for ev, n in runs
                        if len(ev) > i and ev[i].asked and ev[i].asked[1] is a
                    ]
                    for a in (True, False)
                )
                reads = self._reads([(e, names)])
                then, other = (
                    tuple(self._from([x for x in some if x[0]])) if any(x[0] for x in some) else ()
                    for some in (yes, no)
                )
                if then or other:
                    place = _place(self.source, e.line)
                    yield c.If(
                        ((Asked(" ^ ".join(reads), reads), then),), other or None, place=place
                    )
                return
            yield from self.line(e, names)

    def name(
        self, made: Sequence[int], names: dict[int, str], s: Any, events: Sequence[Event]
    ) -> None:
        """Gives names to the results of a statement, from what they are assigned to."""
        new = [i for i in made if i not in names]
        targets = (
            [t for t in getattr(s, "targets", [getattr(s, "target", None)]) if t is not None]
            if isinstance(s, ast.Assign | ast.AnnAssign | ast.AugAssign)
            else []
        )
        found = _targets(targets[0], len(new)) if targets and new else []
        if len(found) != len(new):
            base = targets[0].id if targets and isinstance(targets[0], ast.Name) and new else ""
            found = [f"{base}[{k}]" for k in range(len(new))] if base else []
        for k, i in enumerate(new):
            names[i] = (
                found[k] if found else self.free.setdefault((id(s), k), f"m[{len(self.free)}]")
            )

    def line(self, e: Event, names: Mapping[int, str]) -> Iterator[Any]:
        kind, *more = e.node
        place = _place(self.source, e.line)
        reads = tuple(names.get(i, f"m[{i}]") for i in e.reads)
        made = tuple(names.get(i, f"m[{i}]") for i in e.made)
        if kind == "text":
            yield from _with_names(c.parse(more[0]).lines, iter(made), place)
        elif kind == "flip":
            yield Flip(more[0], more[1], reads, place=place)
        elif kind == "compute":
            yield c.Call(made, more[0], tuple(map(c.Variable, reads)), place=place)
        elif kind == "decode":
            yield c.Decode(made, tuple(map(c.Variable, reads)), more[0], place=place)
        elif kind == "sum":
            yield Seen(more[0], reads, place=place)
        elif kind == "detector":
            self.detectors += 1
            yield Seen(f"D{self.detectors - 1}", reads, place=place)
        elif kind == "syndrome":
            yield c.Syndrome(tuple(map(c.Variable, reads)), place=place)
        elif kind == "count":
            yield c.Count(more[0], place=place)
        elif kind == "end":
            yield c.Stop(more[0].upper(), Asked(" ^ ".join(reads) or "1", reads), place=place)
        elif kind == "call":
            yield Inside(more[0], e.more, reads, made, place=place)


def _size(x: Any) -> int:
    return len(str(x))


def _short(x: ast.AST) -> str:
    text = ast.unparse(x)
    return text if len(text) <= 44 else text[:42] + " …"


def _place(source: Source, line: int) -> Any:
    from ..language.source import Place

    return Place(source.rows.get(line, line), 1)


def _targets(t: Any, n: int) -> list[str]:
    """The names for n results that are assigned to this: ``*checks, z`` for 3 are ``checks[0]``, ``checks[1]`` and ``z``."""
    if isinstance(t, ast.Name):
        return [t.id] if n == 1 else [f"{t.id}[{i}]" for i in range(n)]
    if isinstance(t, ast.Subscript | ast.Attribute):
        return [ast.unparse(t)] if n == 1 else []
    if isinstance(t, ast.Tuple | ast.List):
        out, stars = list[str](), sum(isinstance(x, ast.Starred) for x in t.elts)
        for x in t.elts:
            if isinstance(x, ast.Starred):
                many = n - len(t.elts) + 1
                out += [f"{ast.unparse(x.value)}[{i}]" for i in range(many)]
            else:
                out += _targets(x, 1)
        return out if stars <= 1 and len(out) == n else []
    return []


def _with_names(lines: Iterable[Any], names: Iterator[str], place: Any) -> Iterator[Any]:
    """The lines of a text, with names for its results, and with its place in the program."""
    from dataclasses import replace

    from ._text import results_of

    for x in lines:
        if isinstance(x, c.Operation):
            n = results_of(x)
            yield replace(x, results=tuple(next(names, "") for _ in range(n)), place=place)
        elif isinstance(x, c.Repeat):  # a name for each result of all turns: the first ones
            yield replace(x, body=tuple(_with_names(x.body, names, place)), place=place)
        else:
            yield replace(x, place=place)


# The whole


def explore(
    of: Dynamic, args: Sequence[Any] = (), noise: Any = None
) -> tuple[list[Recorder], dict[int, Source]]:
    """Runs the program until both answers of each decision have been seen, or `RUNS` times."""
    sources = dict[int, Source]()
    waiting, seen, done = deque[tuple[bool, ...]]([()]), set[Any](), list[Recorder]()
    later = deque[tuple[bool, ...]]()
    while waiting and len(done) < RUNS:
        answers = waiting.popleft()
        machine = Recorder(answers, sources, noise)
        try:
            machine._call(of, tuple(args), {})
        except Stop:
            pass
        except Exception:  # such as a table without an entry for these answers
            if not answers:
                raise
            waiting.extend([later.popleft()] if later and not waiting else [])
            continue
        done.append(machine)
        seen |= {(x, answer) for where, answer in machine.given for x in where}
        for i in range(len(answers), len(machine.given)):
            (place, path), answer = machine.given[i]
            other = (*(a for _, a in machine.given[:i]), not answer)
            if (place, not answer) not in seen:
                seen |= {(place, not answer), (path, not answer)}
                waiting.append(other)
            elif (path, not answer) not in seen:  # only in another turn of a loop
                seen.add((path, not answer))
                later.append(other)
        if not waiting and later:
            waiting.append(later.popleft())
    return done, sources


def rows(of: Dynamic) -> dict[int, int]:
    """In which row of the text a line of the program stands. A program that was given as a tree can come from another text."""
    both = zip(walk(of.tree.lines), walk(c.parse(of.text).lines), strict=True)
    return {a.place.line: b.place.line for (a, _), (b, _) in both}


def lines_of(
    of: Dynamic, args: Sequence[Any] = (), noise: Any = None
) -> tuple[dict[str, tuple[Source | None, tuple[Any, ...]]], list[str]]:
    """The lines of a program, and of all programs that it calls, by their names, and notes about them."""
    if of.text and noise is None:
        return {of.__name__: (None, of.tree.lines)}, []
    done, sources = explore(of, args, noise)
    if of.text:
        from ._noisy import Noisy

        noisy = Noisy(of, done)
        return {of.__name__: (None, tuple(noisy.lines(of.tree.lines)))}, noisy.notes
    source = sources[id(of)]
    out: dict[str, tuple[Source | None, tuple[Any, ...]]] = {
        of.__name__: (source, Builder(source).lines([(m.events, {}) for m in done]))
    }
    calls = dict[str, list[Any]]()
    for m in done:
        for name, some in m.calls.items():
            calls.setdefault(name, []).extend(some)
    for name, some in calls.items():
        own = some[0][0]
        runs = [(events, given) for source, events, given, _ in some if source is own]
        out.setdefault(name, (own, Builder(own).lines(runs)))
    return out, []


__all__ = ["explore", "lines_of"]
