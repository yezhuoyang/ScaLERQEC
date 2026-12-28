"""The programs of a theorem, one after the other: what goes in, what comes out, and which operations have noise.

One program is taken as it is. Several are joined by the names in the text, as if they stood in one program: what one returns, the next
one can take. Every loop is written out.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from ..language.expressions import Expression, Index, Name, Range
from ..language.shown import listed, many
from ..language.source import LanguageError
from ..logicalq import Program as Specified
from ..logicalq._meaning import (
    Bits,
    Block,
    Command,
    Lost,
    Meaning,
    Qubits,
    Value,
    _Builder,
    commands,
    is_bit,
    look,
    size,
    span,
)
from ..logicalq._syntax import Bind, Def
from .assertion import Assertion, Loop, Run, Runs


class NoRule(ValueError):
    """Something that the text can say, but for which there is no rule yet."""


@dataclass(frozen=True)
class Once:
    """A program that runs once.

    Attributes:
        commands: What it does.
        data: The qubits that go in. ``at round`` is on them, before the first command.
        noise: The noise, or None for ``nothing``.
    """

    commands: tuple[Command, ...]
    data: tuple[int, ...]
    noise: Expression | None


@dataclass(frozen=True)
class Course:
    """All programs of a theorem, with numbers for the qubits and for the results.

    Attributes:
        qubits: A name for every qubit.
        inputs: What the names at the beginning stand for, if they go into a program.
        outputs: What the names at the end stand for.
        every: Each program each time that it runs, in this order.
    """

    qubits: tuple[str, ...]
    inputs: Mapping[str, Value]
    outputs: Mapping[str, Value]
    every: tuple[Once, ...]

    @property
    def size(self) -> int:
        """How many results there are."""
        return sum(size(once.commands) for once in self.every)

    def read(self, of: Expression) -> Bits | None:
        """The bits with this name at the end, such as ``d``, ``a[0]``, or ``a`` for all of them."""
        if not isinstance(of, (Name, Index)):
            return None
        try:
            found = look(of, self.outputs)
        except LanguageError:
            return None
        return Bits([found]) if is_bit(found) else found if isinstance(found, Bits) else None


def course(tree: Assertion, programs: Mapping[str, Specified]) -> Course:
    """What the programs of a theorem do.

    Raises:
        LanguageError: If a name is not there, or is something else.
        NoRule: If there is no rule for something in it.
    """
    if tree.only:
        return _one(tree, tree.only, programs[str(tree.only.program.head)])
    return _several(tree, programs)


def _data(values: Sequence[Value]) -> tuple[int, ...]:
    return tuple(q for v in values if isinstance(v, Qubits) for q in v)


def _one(tree: Assertion, run: Run, program: Specified) -> Course:
    """One program. Its qubits keep the names that they have there."""
    made: Meaning = program.cases[0]
    goes_in = {n: v for n, v in made.inputs.items() if isinstance(v, (Qubits, Bits))}
    named = [str(a) for a in run.program.arguments]
    for what, has, names in (
        ("takes", [*goes_in], named),
        ("returns", [*made.outputs], run.results),
    ):
        if len(has) != len(names):
            raise LanguageError(
                f"{run.program.head} {what} {listed(has)}, and here {'is' if len(names) == 1 else 'are'} {many(len(names), 'name')}",
                run.program.place,
            )
    inputs = dict(zip(named, goes_in.values()))
    _types(tree, inputs)
    if made.known:
        raise NoRule(f"{program.title} does more than to measure operators")
    once = Once(commands(made.own), _data([*made.inputs.values()]), run.noise)
    outputs = dict(zip(map(str, run.results), made.outputs.values()))
    return Course(tuple(made.qubits), inputs, outputs, (once,))


def _types(tree: Assertion, inputs: Mapping[str, Value]) -> None:
    """Whether the assertion says of each input what the program says."""
    types = {n: typed for typed in tree.inputs for n in typed.names}
    for name, value in inputs.items():
        if name not in types:
            raise LanguageError(f"{{ … }} has to say what {name} is", tree.place)
        if isinstance(value, Bits) or isinstance(value, Block) and value.signs:
            raise NoRule(f"{name} brings bits into the program")
        kind = value.code.name if isinstance(value, Block) else "𝒬"
        if types[name].type.name != kind or types[name].type.signs:
            raise LanguageError(
                f"{name} is {kind} in the program, not {types[name].type}", types[name].place
            )


def _several(tree: Assertion, programs: Mapping[str, Specified]) -> Course:
    """Several programs. The names are those of the theorem."""
    library = dict[str, object]()
    for program in programs.values():
        for name, thing in program.library.items():
            if (old := library.setdefault(name, thing)) is not thing and old != thing:
                raise LanguageError(f"two programs mean different things by {name}", tree.place)
    into = {str(a) for run in tree.every for a in run.program.arguments}
    given = tuple(typed for typed in tree.inputs if into.intersection(typed.names))
    if signs := next((typed for typed in given if typed.type.signs), None):
        raise NoRule(f"{signs}: the checks have other values than 1 at the beginning")
    builder = _Builder(library)
    names = builder.parameters(Def(tree.name, given, (), (), (), place=tree.place), {})
    if builder.made.known:
        raise NoRule(f"{listed(given)}: bits at the beginning")
    inputs = dict(names)
    every, first = list[Once](), 0
    for run in _unrolled(tree.runs, names):
        data = [look(a, names) for a in run.program.arguments if isinstance(a, (Name, Index))]
        rows = builder.body([Bind(run.results, run.program, place=run.place)], names, first, "")
        once = Once(commands(rows), _data(data), run.noise)
        for part in run.results:
            if isinstance(part, Index) and isinstance(look(part, names), Qubits):
                raise LanguageError(f"{part} has qubits: only bits can have a number", part.place)
        every.append(once)
        first += size(once.commands)
    outputs = {n: v for n, v in names.items() if not isinstance(v, (int, Lost))}
    return Course(tuple(builder.made.qubits), inputs, outputs, tuple(every))


def _unrolled(runs: Sequence[Runs], names: dict[str, Value]) -> Iterator[Run]:
    """Each run, one after the other. `names` has the numbers of its loops."""
    for one in runs:
        if isinstance(one, Loop):
            yield from _loop(one.over, one.body, names)
        else:
            yield one


def _loop(over: Sequence[Range], body: Sequence[Runs], names: dict[str, Value]) -> Iterator[Run]:
    if not over:
        yield from _unrolled(body, names)
        return
    for i in span(over[0], names):
        names[over[0].name] = i
        yield from _loop(over[1:], body, names)
    names.pop(over[0].name, None)


__all__ = ["Course", "NoRule", "Once", "course"]
