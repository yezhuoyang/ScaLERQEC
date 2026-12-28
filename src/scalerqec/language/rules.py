"""What must hold for a program of the Clifford layer before it runs.

`check` refuses a program unless

* every operation is one that Stim or this package knows, with targets and numbers that fit to it,
* a bit in a gate is the control: ``CX a 1`` and ``XCZ 1 a``, not ``CX 1 a``,
* a measurement gives as many results as there are names for them,
* a name that is read has a value on every way that leads there,
* ``rec[-k]`` does not depend on how many results a decision has: it does not look back across an
  ``IF`` whose ways have different numbers of results, nor into or out of a ``WHILE``. In ``REPEAT`` it
  means what it means in Stim,
* ``REPEAT`` and ``MAX`` have a number that is at least 1,
* ``CALL`` names a function that is given, with as many bits as it takes and names as it gives; this
  only if `functions` are given.

What is **not** checked here: whether the decoders exist, whether detectors are certain without noise,
and what the program does.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import NamedTuple

import stim

from ..sampling import for_stim
from .clifford import (
    Call,
    Combined,
    Condition,
    Count,
    Decode,
    For,
    If,
    Let,
    Line,
    Not,
    Operation,
    Program,
    Qubit,
    Record,
    Repeat,
    Splice,
    Stop,
    Syndrome,
    Variable,
    While,
    Whole,
)
from .source import LanguageError, Place
from .tables import Table

MOST_TIMES = 10**18
# where a bit can stand in a pair of targets. In CZ: on both sides
CONTROL = {"CX": 0, "CY": 0, "XCZ": 1, "YCZ": 1}


class _Now(NamedTuple):
    """What is known at some moment: the names with a value on every way that leads here, how far
    ``rec`` can look back, and why not further. And the functions for ``CALL``, if they are known.
    """

    names: frozenset[str]
    back: int
    why: str
    functions: Mapping[str, Table] | None


def check(program: Program, functions: Mapping[str, Table] | None = None) -> None:
    """Refuses a program that breaks one of the rules above.

    Args:
        program: Without ``FOR`` and ``$``, see `clifford.unrolled`.
        functions: All functions that ``CALL`` can name. None: they are not checked.

    Raises:
        LanguageError: With the place, and what is wrong there.
    """
    why = "there are not so many results before it"
    _body(program.lines, _Now(frozenset(), 0, why, functions))


def _body(lines: Iterable[Line], now: _Now) -> tuple[_Now, int | None]:
    """What is known after these lines, and how many results they have: None if this depends on what
    is decided.
    """
    total: int | None = 0
    for line in lines:
        now, number = _line(line, now)
        total = None if total is None or number is None else total + number
    return now, total


def _line(line: Line, now: _Now) -> tuple[_Now, int | None]:
    match line:
        case Operation():
            return _operation(line, now)
        case Let():
            _read(line.value, now)
            _different((line.name,), line.place)
            return now._replace(names=now.names | {line.name}), 0
        case Decode():
            for result in line.bits:
                _read(result, now)
            if len(line.results) != 1:
                raise LanguageError("DECODE gives one bit, so it needs one name", line.place)
            _different(line.results, line.place)
            return now._replace(names=now.names | {*line.results}), 0
        case Call():
            for bit in line.bits:
                _read(bit, now)
            _different(line.results, line.place)
            if now.functions is not None:
                _called(line, now.functions)
            return now._replace(names=now.names | {*line.results}), 0
        case Stop():
            _read(line.condition, now)
            return now, 0
        case Count():
            return now, 0
        case Syndrome():
            for result in line.checks:
                _read(result, now)
            return now, 0
        case Repeat():
            return _repeat(line, now)
        case While():
            return _while(line, now)
        case If():
            return _if(line, now)
        case For():
            raise LanguageError("FOR has to be unrolled first", line.place)


def _operation(line: Operation, now: _Now) -> tuple[_Now, int]:
    words: list[str] = []
    bits: dict[str, int] = {}
    for target in line.targets:
        if isinstance(target, (Record, Variable)):
            _read(target, now)
            words.append(f"rec[-{bits.setdefault(str(target), len(bits) + 1)}]")
        elif isinstance(target, Qubit) and isinstance(target.number, Splice):
            raise LanguageError(f"{target} has no value yet", target.place)
        else:
            words.append(str(target))
    for argument in line.arguments:
        if isinstance(argument, Splice):
            raise LanguageError(f"{argument} has no value yet", argument.place)
    text = str(Operation(line.name, arguments=line.arguments, tag=line.tag))
    number = _results(f"{text} {' '.join(words).replace(' * ', '*')}")
    if isinstance(number, str):
        raise LanguageError(f"'{line}' is not possible: {number}", line.place)
    if line.name in CONTROL:
        for target in line.targets[1 - CONTROL[line.name] :: 2]:
            if not isinstance(target, Qubit):
                order = ("a 1", "1 a")[CONTROL[line.name]]
                raise LanguageError(
                    f"{line.name} would change the bit {target}: a bit can only control a gate, as in "
                    f"{line.name} {order}",
                    target.place,
                )
    if line.results and len(line.results) != number:
        raise LanguageError(
            f"{line.name} gives {_so_many(number, 'result')} here, but there "
            f"{'is' if len(line.results) == 1 else 'are'} {_so_many(len(line.results), 'name')}",
            line.place,
        )
    _different(line.results, line.place)
    return now._replace(names=now.names | {*line.results}, back=now.back + number), number


@lru_cache(maxsize=10_000)
def _results(text: str) -> int | str:
    """How many results an instruction has, or why it is none."""
    try:
        return stim.Circuit(for_stim(text)).num_measurements
    except ValueError as error:
        reason = str(error)
    from .. import _engine  # it knows leakage, which Stim does not

    try:
        return int(_engine.circuit_info(text)["measurements"])
    except ValueError:
        return reason.partition("\n")[0].rstrip(". ")


def _repeat(line: Repeat, now: _Now) -> tuple[_Now, int | None]:
    times = _whole(line.times, 1, "the number of times", line.place)
    after, number = _body(line.body, now)
    if number is None:  # there is a decision inside, and the second turn cannot look back across it
        if times > 1:
            _body(line.body, after)
        return after, None
    return after._replace(back=now.back + number * times), number * times


def _while(line: While, now: _Now) -> tuple[_Now, None]:
    _whole(line.most, 1, "the largest number of turns", line.place)
    edge = now._replace(back=0, why="rec cannot look into or out of a WHILE")
    _read(line.condition, edge)
    _body(line.body, edge)
    return edge, None  # it may be that the body never runs, so its names have no sure value


def _if(line: If, now: _Now) -> tuple[_Now, int | None]:
    for condition, _ in line.branches:
        _read(condition, now)
    ways = [_body(body, now) for body in [*(b for _, b in line.branches), line.otherwise or ()]]
    names = frozenset.intersection(*(after.names for after, _ in ways))
    after, number = ways[0]
    if number is not None and all(other == number for _, other in ways):
        return after._replace(names=names), number
    why = "the ways of the IF before it have different numbers of results"
    return now._replace(names=names, back=0, why=why), None


def _called(line: Call, functions: Mapping[str, Table]) -> None:
    table = functions.get(line.function)
    if table is None:
        there = ", ".join(functions) or "none"
        raise LanguageError(
            f"no function has the name {line.function}: there is {there}", line.place
        )
    for number, wanted, what in (
        (len(line.bits), table.inputs, "takes"),
        (len(line.results), table.outputs, "gives"),
    ):
        if number != wanted:
            raise LanguageError(
                f"{line.function} {what} {_so_many(wanted, 'bit')}, but here "
                f"{'is' if number == 1 else 'are'} {number}",
                line.place,
            )


def _read(condition: Condition, now: _Now) -> None:
    match condition:
        case Variable():
            _known(condition.name, condition.place)
            if condition.name not in now.names:
                raise LanguageError(
                    f"{condition.name} has no value on every way that leads here", condition.place
                )
        case Record():
            if condition.back > now.back:
                raise LanguageError(
                    f"{condition} is not possible here: {now.why}. Give the result a name, as in "
                    "name = M 0",
                    condition.place,
                )
        case Not():
            _read(condition.of, now)
        case Combined():
            for part in condition.parts:
                _read(part, now)
        case Splice():
            raise LanguageError(f"{condition} has no value yet", condition.place)


def _whole(number: Whole, least: int, what: str, place: Place) -> int:
    if isinstance(number, Splice):
        raise LanguageError(f"{number} has no value yet", number.place)
    if not least <= number <= MOST_TIMES:
        raise LanguageError(
            f"{what} is {number}, but it must be from {least} to {MOST_TIMES}", place
        )
    return number


def _known(name: str, place: Place) -> None:
    if "$" in name:
        raise LanguageError(f"{name} has no value yet", place)


def _different(results: tuple[str, ...], place: Place) -> None:
    for name in results:
        _known(name, place)
    if twice := next((name for name in results if results.count(name) > 1), None):
        raise LanguageError(f"two results have the name {twice}", place)


def _so_many(number: int, what: str) -> str:
    return f"{number} {what}{'s' * (number != 1)}"
