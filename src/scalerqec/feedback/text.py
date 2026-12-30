"""Programs of the Clifford layer (`scalerqec.language.clifford`) as dynamic circuits.

`from_text` writes a Python function out of the tree of a program, and `Dynamic` treats this one as
those that users write. So decisions, loops, the joining of paths, and messages with the line come
from there. What needs an idea:

* Consecutive instructions become one text for the machine, as long as they look back only to results
  in it. An instruction with an older result, or with a bit that was calculated, is a method of the
  machine: ``CX a 3`` is ``c.x(3, when=a)``.
* ``IF``, ``WHILE``, ``DECODE`` and such a method end the text before them, and with it the time step.
  All other lines about bits wait until the text ends for another reason.
* Every result that ``rec[-k]`` may mean is a variable. After an ``IF`` whose ways have the same number
  of results, and between the turns of a ``REPEAT``, the results get common variables. Only variables
  that something reads are written: the others would keep paths apart that can join.
"""

from __future__ import annotations

import ast
import itertools
import linecache
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any

import stim

from ..language import clifford as layer
from ..language.rules import _results, check
from ..language.source import LanguageError, Node, Place
from ..language.tables import Table
from ..places import SILENT
from .program import FEEDBACK, Dynamic, Stop
from .source import LAST, last_lines

DECODERS = {name: name for name in ("pymatching", "correlated", "correlated_by_basis", "bposd")}
ENDS = {"FAIL": "fail", "DISCARD": "discard"}
UNLIMITED = 10**18  # every WHILE has its own maximum
FILES: Counter[str] = Counter()  # the names of texts, and how many programs have them


def from_text(
    program: str | layer.Program,
    functions: Mapping[str, Any] | None = None,
    *,
    wait: int | None = None,
    name: str = "program",
) -> Dynamic:
    """The dynamic circuit that a program of the Clifford layer describes.

    Args:
        program: The text, or its tree without ``FOR`` and ``$``.
        functions: What the names after ``CALL`` and ``DECODE`` mean: a `Table` of
            `scalerqec.language.tables`, or anything else that `Machine.compute` takes, and decoders as for `logical_error_rate`. The decoders "pymatching",
            "correlated", "correlated_by_basis" and "bposd" are known.
        wait: The time steps that every ``IF`` and ``WHILE`` takes, as in `dynamic`.
        name: The name of the program in messages.

    Raises:
        LanguageError: If the text is wrong, or has something that dynamic circuits do not have.
    """
    tree = layer.parse(program) if isinstance(program, str) else program
    functions = functions or {}
    used = {
        n.function: functions.get(n.function) for n in _nodes(tree) if isinstance(n, layer.Call)
    }
    tables = {name: f for name, f in used.items() if isinstance(f, Table)}
    check(tree, tables if len(tables) == len(used) else None)
    writer = _Writer(tree, functions)
    source = writer.source()
    try:
        module = ast.parse(source)
        for node in ast.walk(module):
            if isinstance(node, (ast.stmt, ast.expr)):  # it stands where the user has written it
                node.lineno, node.end_lineno = writer.places[node.lineno - 1]
                node.col_offset = node.end_col_offset = 0
        file = _file(name, program)
        LAST[file] = last_lines(module)
        exec(compile(module, file, "exec"), writer.values)
    except (SyntaxError, RecursionError) as error:
        raise LanguageError(f"too many blocks are inside of each other: {error.args[0]}") from None
    function, inner = writer.values["program"], module.body[0]
    assert isinstance(inner, ast.FunctionDef)
    made = Dynamic(function, UNLIMITED, None, wait, inner=inner, name=name)
    made.text = str(program).rstrip()
    made.tree, made.pieces, made.flips = tree, tuple(writer.pieces), writer.flips
    FILES[file] += 1
    weakref.finalize(made, _forget, file)
    return made


def used_qubits(program: str) -> int:
    """How many qubits have a gate, a reset or a measurement somewhere in a program."""
    found: set[int] = set()
    for n in _nodes(layer.parse(program)):
        if isinstance(n, layer.Operation) and n.name not in SILENT | {"TICK"}:
            data = stim.gate_data(n.name)
            if data.produces_measurements or not data.is_noisy_gate:
                found |= {
                    t.number
                    for t in n.targets
                    if isinstance(t, layer.Qubit) and isinstance(t.number, int)
                }
    return len(found)


def _file(name: str, program: str | layer.Program) -> str:
    """A name for the text, by which Python finds its lines, for example in a traceback."""
    if not isinstance(program, str):
        return f"<{name}>"
    lines = [line + "\n" for line in program.splitlines()]
    for number in itertools.count(1):
        file = f"<{name}{f' {number}' if number > 1 else ''}>"
        if not FILES[file] or linecache.getlines(file) == lines:
            linecache.cache[file] = len(program), None, lines, file
            return file
    raise AssertionError


def _forget(file: str) -> None:
    """A program with this text is gone."""
    FILES[file] -= 1
    if not FILES[file]:
        linecache.cache.pop(file, None)
        LAST.pop(file, None)


@dataclass
class Piece:
    """Some lines of a program that are one text for the machine.

    Attributes:
        begin: The row of the first one.
        text: What the machine gets.
        lines: The lines, as they are in the tree.
    """

    begin: int
    text: str
    lines: list[layer.Line]


class _Result:
    """A result, as a variable of the function. It gets a value only if something reads it."""

    def __init__(self, name: str):
        self.name, self.read = name, False
        self.sources: list[_Result] = []  # what it can be a copy of

    def use(self) -> str:
        """The name, for something that reads it."""
        todo = [self]
        while todo:
            v = todo.pop()
            if not v.read:
                v.read = True
                todo += v.sources
        return self.name

    def copy(self, old: _Result) -> Callable[[], str]:
        """The line that gives it the value of another one."""
        self.sources.append(old)
        if self.read:
            old.use()
        return lambda: f"{self.name} = {old.name}" if self.read and self is not old else ""


# the first and the last line of the user, the indentation, the text
Written = tuple[int, int, int, str | Callable[[], str]]


class _Writer:
    def __init__(self, tree: layer.Program, functions: Mapping[str, Any]):
        self.tree, self.functions = tree, functions
        # the global variables of the function
        self.values: dict[str, Any] = {f.__name__: f for f in (Stop, moved, named, shifted)}
        # their names there: the user can have written anything, such as s[1]
        self.names: dict[str, str] = {}
        self.lines: list[Written] = []
        self.places: list[tuple[int, int]] = []
        self.depth, self.line, self.numbers = 1, 1, itertools.count(1)
        self.last: list[_Result] = []  # what rec looks back to
        # the text that has not ended
        self.text: list[str] = []
        self.begin = self.end = 1  # its first and its last line
        self.size = 0  # how many results it has
        self.fresh: dict[int, _Result] = {}  # by their numbers in it
        self.local: dict[str, list[int]] = {}  # names that are sums of its results
        self.waiting: list[Written] = []  # what comes after it
        self.now: layer.Line | None = None  # the line of the tree that is written
        self.own: list[layer.Line] = []  # those in the text
        self.pieces: list[Piece] = []
        self.flips: dict[int, list[layer.Operation]] = {}  # what has to end the text, by the line
        nodes = list(_nodes(tree))
        self.furthest = max((n.back for n in nodes if isinstance(n, layer.Record)), default=0)
        self.moves = any(isinstance(n, layer.Operation) and n.name == "SHIFT_COORDS" for n in nodes)

    def source(self) -> str:
        """The function. After this, `places` has the lines of the user for every line of it."""
        if self.moves:
            self.write("at = ()")
        self.body(self.tree.lines)
        self.finish()
        out, self.places = ["def program(c):"], [(1, 1)]
        for first, last, depth, text in [*self.lines, (self.line, self.line, 1, "pass")]:
            if written := text if isinstance(text, str) else text():
                out.append("    " * depth + written)
                self.places.append((first, last))
        return "\n".join(out)

    def write(self, text: str | Callable[[], str]) -> None:
        self.lines.append((self.line, self.line, self.depth, text))

    def later(self, text: str) -> None:
        """Writes a line about bits, which needs no time: after the text that has not ended."""
        lines = self.waiting if self.text else self.lines
        lines.append((self.line, self.line, self.depth, text))

    def finish(self) -> None:
        """The text ends."""
        if self.text:
            text, size, fresh = "\n".join(self.text), self.size, self.fresh
            self.pieces.append(Piece(self.begin, text, self.own))
            shifted = self.moves and any("DETECTOR" in x for x in self.text)
            call = f"c(shifted({text!r}, at))" if shifted else f"c({text!r})"

            def read() -> dict[int, str]:
                return {i: v.name for i, v in sorted(fresh.items()) if v.read}

            def run() -> str:
                """All results get a variable of their own, or none does."""
                if len(names := read()) == size > 0:
                    return f"{', '.join(names.values())} = {call}"
                return f"got = {call}" if names else call

            def pick() -> str:
                if not 0 < len(names := read()) < size:
                    return ""
                return f"{', '.join(names.values())} = {', '.join(f'got[{i}]' for i in names)}"

            lines = self.begin, self.end, self.depth
            self.lines += [(*lines, run), (*lines, pick)]
        self.lines += self.waiting
        self.text, self.size, self.fresh, self.local, self.waiting = [], 0, {}, {}, []
        self.own = []

    def instruction(self, line: layer.Line) -> str:
        """Adds a line of Stim to the text as it is."""
        self.begin, self.end = self.begin if self.text else self.line, self.line
        self.text.append(str(layer.Program((line,))))
        if self.now is not None and (not self.own or self.own[-1] is not self.now):
            self.own.append(self.now)
        return self.text[-1]

    def name(self, name: str) -> str:
        """The variable for a name of the user."""
        return self.names.setdefault(name, f"v{len(self.names)}")

    def results(self, number: int) -> None:
        """The text gets more results. Only those have a variable to which something can look back."""
        for i in range(self.size + max(number - self.furthest, 0), self.size + number):
            self.fresh[i] = _Result(f"r{next(self.numbers)}")
            self.last.append(self.fresh[i])
        self.size += number

    # Lines of the program

    def body(self, lines: Iterable[layer.Line]) -> int | None:
        """Writes some lines. Returns the number of their results, or None if this depends on what is
        decided.
        """
        total: int | None = 0
        for line in lines:
            number = self.one(line)
            total = None if total is None or number is None else total + number
        return total

    def one(self, line: layer.Line) -> int | None:
        """The same for one line."""
        self.line, self.now = max(line.place.line, 1), line
        match line:
            case layer.Operation():
                return self.operation(line)
            case layer.Repeat():
                return self.repeat(line)
            case layer.If():
                return self.decision(line)
            case layer.While():
                self.loop(line)
                return None
            case layer.Let():
                self.later(f"{self.name(line.name)} = {self.bit(line.value)}")
                self.know(line.name, self.sum(line.value))
            case layer.Stop():
                self.later(f"c.{ENDS[line.how]}({self.bit(line.condition)})")
            case layer.Count():
                self.later(f"c.count({line.name!r})")
            case layer.Syndrome():
                self.later(f"c.syndrome({self.bits(line.checks)})")
            case layer.Call():
                function = self.outside(line.function, line.place, {})
                call = f"c.compute({', '.join([function, *map(self.bit, line.bits)])})"
                names = "".join(f"{self.name(x)}, " for x in line.results)
                number = f"{len(line.results)}, {line.function!r}, {tuple(line.place)}"
                self.later(f"{names}= named({call}, {number})")
                for name in line.results:
                    self.know(name, None)
            case layer.Decode():
                named = line.decoder and self.outside(line.decoder, line.place, DECODERS)
                decoder = f", decoder={named}" if named else ""
                asked = f"c.decode({self.bits(line.bits)}{decoder})"
                self.finish()  # the decoder sees nothing that comes later
                self.write(f"{self.name(line.results[0])} = {asked}")
        return 0

    def know(self, name: str, results: list[int] | None) -> None:
        """A name gets a value: a sum of results of the text that has not ended, or another one."""
        self.local.pop(name, None)
        if results is not None and self.text:
            self.local[name] = results

    def outside(self, name: str, place: Place, known: Mapping[str, Any]) -> str:
        """The variable for something that is no part of the program."""
        every = {**known, **self.functions}
        if name not in every:
            there = f"known are {', '.join(every)}" if every else "none are given"
            raise LanguageError(
                f"no function or decoder has the name {name}: {there} (functions={{...}})", place
            )
        variable = f"f{len(self.values)}"
        self.values[variable] = every[name]
        return variable

    # Bits

    def bit(self, bit: layer.Condition | layer.Target) -> str:
        """A condition in Python."""
        match bit:
            case layer.Bit():
                return str(bool(bit.value))
            case layer.Variable():
                return self.name(bit.name)
            case layer.Record():
                return self.last[-bit.back].use()
            case layer.Not():
                return f"({self.bit(bit.of)} ^ True)"  # ~True is -2
            case layer.Combined():
                return f"({f' {bit.sign} '.join(map(self.bit, bit.parts))})"
            case layer.Sweep():
                raise LanguageError("a program with decisions cannot have sweep bits", bit.place)
        assert isinstance(bit, layer.Qubit)
        raise LanguageError(
            f"in a program with decisions an observable consists of results, not of {bit}",
            bit.place,
        )

    def bits(self, bits: Iterable[layer.Target]) -> str:
        return ", ".join(map(self.bit, bits))

    def sum(self, bit: layer.Condition | layer.Target) -> list[int] | None:
        """The results of the text that has not ended whose sum this is, or None if there is more."""
        match bit:
            case layer.Variable():
                return self.local.get(bit.name)
            case layer.Record():
                return [self.size - bit.back] if bit.back <= self.size else None
            case layer.Combined(sign="^"):
                parts = [self.sum(p) for p in bit.parts]
                return None if None in parts else [i for p in parts if p for i in p]
        return None

    # Instructions

    def operation(self, line: layer.Operation) -> int:
        """Writes an instruction of Stim."""
        targets: Iterable[layer.Target] | None = line.targets
        match line.name:
            case "SHIFT_COORDS":
                if self.text:
                    self.instruction(line)
                self.later(f"at = moved(at, {line.arguments})")
                return 0
            case "DETECTOR":
                if (targets := self.inside(line)) is None:
                    plain = stim.Circuit(str(replace(line, targets=())))[0]
                    at = tuple(plain.gate_args_copy())
                    where = f"moved({at}, at, {len(at)})" if self.moves else f"{at}"
                    options = f"coordinates={where}, tag={plain.tag!r}"
                    self.later(f"c.detector({self.bits(line.targets)}, {options})")
                    return 0
            case "OBSERVABLE_INCLUDE":
                targets = self.inside(line)
                k = int(line.arguments[0])  # type: ignore[arg-type]
                if targets is None:
                    self.later(f"c.observable({k}, {self.bits(line.targets)})")
                    return 0
            case name if name in FEEDBACK and any(map(_classical, line.targets)):
                for pair in zip(line.targets[::2], line.targets[1::2]):
                    self.feedback(replace(line, targets=pair))
                return 0
        assert targets is not None
        text = self.instruction(replace(line, targets=tuple(targets), results=()))
        before, number = self.size, _results(text)
        assert isinstance(number, int)
        self.results(number)
        for i, name in enumerate(line.results, before):
            if i not in self.fresh:
                self.fresh[i] = _Result(f"r{next(self.numbers)}")
            self.later(f"{self.name(name)} = {self.fresh[i].use()}")
            self.know(name, [i])
        return number

    def inside(self, line: layer.Operation) -> list[layer.Target] | None:
        """The results of a sum, as those of the text that has not ended. None if there are others."""
        if other := next((t for t in line.targets if not _result(t)), None):
            self.bit(other)  # says what is wrong
        sums = [self.sum(t) for t in line.targets]
        if None in sums:
            return None
        return [layer.Record(self.size - i) for s in sums if s for i in s]

    def feedback(self, line: layer.Operation) -> None:
        """A Pauli operator that a bit controls, or the same gate between two qubits."""
        a, b = line.targets
        if not _classical(a) and not _classical(b):
            self.instruction(line)
        elif not _classical(a) or not _classical(b):
            bit, qubit = (a, b) if _classical(a) else (b, a)
            assert isinstance(qubit, layer.Qubit)
            if (found := self.sum(bit)) is not None:
                for i in found:
                    now = layer.Record(self.size - i)
                    pair = (now, qubit) if bit is a else (qubit, now)
                    self.instruction(replace(line, targets=pair))
            else:
                flip = f"c.{FEEDBACK[line.name].lower()}({qubit.number!r}, when={self.bit(bit)})"
                self.finish()
                self.write(flip)
                self.flips.setdefault(id(self.now), []).append(line)

    # Lines with other lines in them

    def block(self, lines: Iterable[layer.Line]) -> int | None:
        """The body of a decision or a loop."""
        self.depth += 1
        number = self.body(lines)
        self.finish()
        self.write("pass")
        self.depth -= 1
        return number

    def decision(self, line: layer.If) -> int | None:
        self.finish()
        before, ways = self.last, []
        for i, (condition, body) in enumerate([*line.branches, (None, line.otherwise or ())]):
            self.last = list(before)
            if condition is None:
                self.write("else:")
            else:
                self.write(f"{'elif' if i else 'if'} {self.bit(condition)}:")
            number = self.block(body)
            ways.append((number, self.last, len(self.lines)))
        if number is None or any(other != number for other, _, _ in ways):
            self.last = []  # nothing looks back across it
            return None
        common = [_Result(f"r{next(self.numbers)}") for _ in range(min(number, self.furthest))]
        for _, last, end in reversed(ways):
            pairs = zip(reversed(common), reversed(last))
            place = self.line, self.line, self.depth + 1
            self.lines[end:end] = [(*place, new.copy(old)) for new, old in pairs]
        self.last = before + common
        return number

    def loop(self, line: layer.While) -> None:
        self.finish()
        self.last = []  # rec cannot look into it or out of it
        turns = f"turns{next(self.numbers)}"
        self.write(f"{turns} = 0")
        go_on = line.then == "GO ON"
        self.write(f"while {f'{turns} < {line.most} and ' * go_on}{self.bit(line.condition)}:")
        self.depth += 1
        if not go_on:
            self.write(f"if {turns} == {line.most}: raise Stop({ENDS[line.then]!r}, True)")
        self.write(f"{turns} += 1")
        self.depth -= 1
        self.block(line.body)
        self.last = []

    def repeat(self, line: layer.Repeat) -> int | None:
        assert isinstance(line.times, int)
        if (number := self.plain(line.body, self.size)) is not None:
            self.instruction(line)
            self.results(number * line.times)
            if self.moves:
                self.later(f"at = moved(at, {_shift((line,))})")
            return number * line.times
        self.finish()
        # the results before a turn, from the last one on
        common = [_Result(f"r{next(self.numbers)}") for _ in range(self.furthest)]
        nothing = _Result("False")
        before = itertools.chain(reversed(self.last), itertools.repeat(nothing))
        for new, old in zip(common, before):
            self.write(new.copy(old))
        self.last = common[::-1]
        self.write(f"for turn in range({line.times}):")
        number = self.block(line.body)
        self.depth += 1
        for new, old in reversed(list(zip(common, reversed(self.last)))):
            self.write(new.copy(old))  # it was the source of the one before
        self.depth -= 1
        self.last = common[::-1]
        return None if number is None else number * line.times

    def plain(self, lines: Iterable[layer.Line], have: int) -> int | None:
        """The number of results of some lines, if they can be a part of the text as they are, after so
        many results of it.
        """
        total = 0
        for line in lines:
            if isinstance(line, layer.Repeat):
                assert isinstance(line.times, int)
                if (number := self.plain(line.body, have + total)) is None:
                    return None
                total += number * line.times
                continue
            if not isinstance(line, layer.Operation) or line.results:
                return None
            sums = line.name == "OBSERVABLE_INCLUDE"
            if sums and not all(map(_result, line.targets)):
                return None
            for t in line.targets:
                if isinstance(t, (layer.Variable, layer.Sweep)):
                    return None
                if isinstance(t, layer.Record) and t.back > have + total:
                    return None
            found = _results(str(line))
            assert isinstance(found, int)
            total += found
        return total


def _nodes(part: Any) -> Iterator[Node]:
    """All parts of a tree."""
    if isinstance(part, tuple):
        for p in part:
            yield from _nodes(p)
    elif isinstance(part, Node):
        yield part
        yield from _nodes(tuple(vars(part).values()))


def _classical(target: layer.Target) -> bool:
    return isinstance(target, (layer.Record, layer.Variable, layer.Sweep))


def _result(target: layer.Target) -> bool:
    return isinstance(target, (layer.Record, layer.Variable))


def _shift(lines: Iterable[layer.Line]) -> tuple[float, ...]:
    """How far some plain lines move the coordinates."""
    total: tuple[float, ...] = ()
    for line in lines:
        if isinstance(line, layer.Repeat):
            total = moved(total, tuple(x * line.times for x in _shift(line.body)))  # type: ignore[operator]
        elif isinstance(line, layer.Operation) and line.name == "SHIFT_COORDS":
            total = moved(total, line.arguments)  # type: ignore[arg-type]
    return total


# What the functions call


def moved(at: Iterable[float], by: Iterable[float], size: int | None = None) -> tuple[float, ...]:
    """The sum of two rows of coordinates, or only its first ones."""
    return tuple(map(sum, itertools.zip_longest(at, by, fillvalue=0.0)))[:size]


def shifted(text: str, at: tuple[float, ...]) -> str:
    """The same text at other coordinates."""
    return f"SHIFT_COORDS({', '.join(map(str, at))})\n{text}" if at else text


def named(found: Any, number: int, name: str, place: tuple[int, int]) -> tuple[Any, ...]:
    """The bits that a function has given, one for each name."""
    bits = found if isinstance(found, tuple) else (found,)
    if len(bits) != number:
        raise LanguageError(
            f"{name} gives {len(bits)} bits, but there are {number} names", Place(*place)
        )
    return bits
