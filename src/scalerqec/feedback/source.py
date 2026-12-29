"""Reads the source of a program, to count its loops and to find the places where paths can join.

Python does not tell a function how often its `while` has run, nor which of its variables it still
needs. So `Source` compiles a copy of the function with calls of `Places` in it: before every loop, at
the start of its body, and after every statement that contains others, such as `if`. The copy has the
same lines, so that messages of Python and debuggers show the right ones.

At such a place, all that the function will do depends on the place, on the turn of the loops around
it, and on the variables that it may still read. If these are the same on two paths, all that comes
after it is the same too. `Live` finds these variables. It may name too many of them, which only
costs time, and never too few.
"""

from __future__ import annotations

import ast
import inspect
import itertools
import linecache
import operator
import textwrap
import types
from collections.abc import Callable, Iterable, Iterator
from functools import reduce, update_wrapper
from typing import Any, NamedTuple

BLOCKS: tuple[type, ...] = (ast.If, ast.For, ast.While, ast.Try, ast.With, ast.Match)
if hasattr(ast, "TryStar"):  # Python 3.11
    BLOCKS = (*BLOCKS, ast.TryStar)
LOOKS = {"locals", "vars", "eval", "exec", "dir", "globals"}  # these can read any variable
POOLS = (  # these have read all that they need before the loop begins
    itertools.product,
    itertools.permutations,
    itertools.combinations,
    itertools.combinations_with_replacement,
)
PLAIN = (range, list, tuple, str, bytes, dict, set, frozenset)
Names = frozenset[str]
LAST: dict[str, dict[int, int]] = {}  # what `last_line` knows, by the name of the file


class Place(NamedTuple):
    """A place where paths can join."""

    number: int  # places and loops have numbers in the order of the source
    loops: tuple[int, ...]  # around it
    live: Names  # the variables that may still be read


class Call:
    """A run of a program that has not ended."""

    def __init__(self, machine: Any, most: int, then: str):
        self.machine, self.most, self.then = machine, most, then
        self.turns: dict[int, int] = {}  # of every loop since the program came to it
        self.items: dict[int, Any] = {}  # what a `for` runs over; None if this is not known


class Places:
    """What the copy of a function calls."""

    def __init__(self, stop: Callable[[str], BaseException]):
        self.stop = stop
        self.calls: list[Call] = []  # the last one is running
        self.known: dict[int, Place] = {}

    def enter(self, loop: int) -> None:
        """The program comes to a `while`."""
        self.calls[-1].turns[loop] = 0

    def more(self, loop: int) -> bool:
        """Whether a `while` may ask for its condition. After the last turn, a program that goes on does not ask."""
        call = self.calls[-1]
        return call.then != "go on" or call.turns[loop] < call.most

    def turn(self, loop: int) -> None:
        """The body of a `while` begins."""
        call = self.calls[-1]
        call.turns[loop] += 1
        if call.turns[loop] > call.most:
            raise self.stop(call.then)

    def each(self, loop: int, items: Iterable) -> Items:
        """What a `for` runs over."""
        return Items(self.calls[-1], loop, items)

    def join(self, number: int, variables: dict[str, Any]) -> None:
        """The program is at a place where paths can join."""
        call, place = self.calls[-1], self.known[number]
        when = *((k, call.turns[k]) for k in place.loops), (number, 0)
        items = [call.items.get(k, ()) for k in place.loops]
        live = [(name, variables[name]) for name in sorted(place.live) if name in variables]
        variables.clear()  # before Python 3.13 the frame keeps it, with old results
        call.machine._join(when, live, items)


class Items:
    """Runs over the same as a `for`, and tells how far it is."""

    def __init__(self, call: Call, loop: int, items: Iterable):
        if isinstance(items, POOLS):
            items = tuple(items)
        self.call, self.loop, self.rest = call, loop, iter(items)
        call.turns[loop], call.items[loop] = 0, contents(items)

    def __iter__(self) -> Items:
        return self

    def __next__(self) -> Any:
        item = next(self.rest)
        self.call.turns[self.loop] += 1
        return item


def contents(items: Any) -> Any:
    """The objects that decide what an iterable gives. None if it is of an unknown type."""
    if type(items) in PLAIN:
        return items
    if type(items) in (enumerate, zip) or type(items).__name__.endswith("iterator"):
        try:
            kind, inside, *more = items.__reduce__()
        except TypeError:
            return None
        found = [contents(x) if hasattr(x, "__iter__") else x for x in inside]
        return None if any(x is None for x in found) else [kind.__name__, found, more]
    if isinstance(items, (type({}.keys()), type({}.values()), type({}.items()))):
        return [type(items).__name__, items.mapping.copy()]
    return None


class Live:
    """The variables that may still be read before each statement of a function (`before`), and at the
    end of each block (`after`), by the id of the statement or list.
    """

    def __init__(self, body: list[ast.stmt], always: Names):
        self.always = always
        self.before: dict[int, Names] = {}
        self.after: dict[int, Names] = {}
        self.block(body, Names(), Names(), Names())

    def block(self, body: list[ast.stmt], after: Names, leave: Names, again: Names) -> Names:
        """The names that are live before a block, from those that are live after it, after the loop
        around it, and before the next turn of this.
        """
        self.after[id(body)] = live = after | self.always
        for statement in reversed(body):
            live = self.statement(statement, live, leave, again) | self.always
            self.before[id(statement)] = live
        return live

    def statement(self, s: ast.stmt, after: Names, leave: Names, again: Names) -> Names:
        """The same for a statement."""
        match s:
            case ast.Return() | ast.Raise():
                return reads(s)
            case ast.Break():
                return leave
            case ast.Continue():
                return again
            case ast.Assign():
                return after - names(s.targets, (ast.Store,)) | reads(s)
            case ast.If():
                blocks = (self.block(b, after, leave, again) for b in (s.body, s.orelse))
                return reads(s.test).union(*blocks)
            case ast.While() | ast.For():
                head = after | self.block(s.orelse, after, leave, again)
                if isinstance(s, ast.While):
                    head |= reads(s.test)
                while True:
                    found = self.block(s.body, head, after, head)
                    if isinstance(s, ast.For):
                        found -= names([s.target], (ast.Store,))
                    if found <= head:
                        break
                    head |= found
                return head | (reads(s.iter) if isinstance(s, ast.For) else Names())
            case ast.Match():
                blocks = (self.block(c.body, after, leave, again) for c in s.cases)
                return after.union(reads(s), *blocks)
        if not isinstance(s, BLOCKS):
            return after | reads(s)
        # in a `try`, any statement can be the last one before an `except`
        every = after | leave | again | reads(s)
        for part in ast.walk(s):
            for body in blocks_of(part):
                self.after[id(body)] = every
                self.before |= {id(inner): every for inner in body}
        return every


def last_line(file: str, line: int) -> int:
    """Where an expression ends that begins in this line. Before Python 3.11 the code does not say it.

    If several ones begin there, it is the shortest call, or else the longest of the others.
    """
    if file not in LAST:
        try:
            tree = ast.parse("".join(linecache.getlines(file)))
        except (SyntaxError, ValueError):
            tree = ast.Module([], [])
        LAST[file] = last_lines(tree)
    return LAST[file].get(line, line)


def last_lines(tree: ast.AST) -> dict[int, int]:
    """The same for all lines in which an expression begins."""
    calls: dict[int, int] = {}
    others: dict[int, int] = {}
    for part in ast.walk(tree):
        if isinstance(part, ast.expr):
            line, last = part.lineno, part.end_lineno or part.lineno
            if isinstance(part, ast.Call):
                calls[line] = min(calls.get(line, last), last)
            else:
                others[line] = max(others.get(line, last), last)
    return others | calls


def names(parts: Iterable[ast.AST], kinds: tuple[type, ...]) -> Names:
    """The names that are read or written in some parts of the source."""
    found = (n for part in parts for n in ast.walk(part) if isinstance(n, ast.Name))
    return Names(n.id for n in found if isinstance(n.ctx, kinds))


def reads(part: ast.AST) -> Names:
    """The names that a part of the source may read, also later, in functions that it defines."""
    changed = (n.target for n in ast.walk(part) if isinstance(n, ast.AugAssign))
    return names([part], (ast.Load, ast.Del)) | names(changed, (ast.Store,))


def blocks_of(part: ast.AST) -> Iterator[list[ast.stmt]]:
    """The lists of statements in a statement."""
    if isinstance(part, (*BLOCKS, ast.ExceptHandler, ast.match_case)):
        for name in ("body", "orelse", "finalbody"):
            if body := getattr(part, name, None):
                yield body


class Source:
    """Puts the calls of `Places` into the source of a function."""

    def __init__(self, places: Places, name: str, live: Live | None, outside: Iterable[str]):
        """Without `live`, only loops are counted. The variables from `outside` do not change."""
        self.places, self.name, self.live, self.outside = places, name, live, Names(outside)
        self.number = 0
        self.loops: list[int] = []

    def call(self, at: ast.stmt, method: str, *args: ast.expr) -> ast.Expr:
        """A call of a method, in the line of a statement."""
        function = ast.Attribute(ast.Name(self.name, ast.Load()), method, ast.Load())
        new = ast.copy_location(ast.Expr(ast.Call(function, list(args), [])), at)
        # Python would show a line in the middle of the statement
        new.end_lineno, new.end_col_offset = new.lineno, new.col_offset
        return new

    def join(self, at: ast.stmt, live: Names, hidden: bool) -> list[ast.stmt]:
        """A place where paths can join, if nothing here is hidden from `Places`."""
        self.number += 1
        if self.live is None or hidden:
            return []
        self.places.known[self.number] = Place(self.number, tuple(self.loops), live - self.outside)
        variables = ast.Call(ast.Name("locals", ast.Load()), [], [])
        return [self.call(at, "join", ast.Constant(self.number), variables)]

    def block(self, body: list[ast.stmt], hidden: bool = False, loop: bool = False) -> None:
        """Rewrites a list of statements in its place. `loop`: it is the body of one."""
        old, live = list(body), self.live
        after = live.after[id(body)] if live else Names()
        before = [live.before[id(s)] if live else Names() for s in old] + [after]
        body.clear()
        if loop:
            body += self.join(old[0], before[0], hidden)
        for s, then in zip(old, before[1:]):
            if isinstance(s, ast.FunctionDef):  # only its loops are counted
                live, self.live = self.live, None
                self.block(s.body)
                self.live = live
            if not isinstance(s, BLOCKS):
                body.append(s)
                continue
            body += self.statement(s, hidden)
            if s is not old[-1] or self.loops or then:
                body += self.join(s, then, hidden)

    def statement(self, s: Any, hidden: bool) -> list[ast.stmt]:
        """Rewrites a statement that contains others."""
        out: list[ast.stmt] = [s]
        # the object of a `with` is in no variable, so it could make paths different
        hidden = hidden or isinstance(s, ast.With)
        if not isinstance(s, (ast.For, ast.While)):
            for part in (s, *getattr(s, "handlers", ()), *getattr(s, "cases", ())):
                for body in blocks_of(part):
                    self.block(body, hidden)
            return out
        self.number += 1
        number = ast.Constant(self.number)
        self.loops.append(self.number)
        self.block(s.body, hidden, loop=True)
        self.loops.pop()
        if s.orelse:
            self.block(s.orelse, hidden)
        if isinstance(s, ast.While):
            s.body.insert(0, self.call(s, "turn", number))
            more = self.call(s, "more", number).value
            s.test = ast.copy_location(ast.BoolOp(ast.And(), [more, s.test]), s.test)
            return [self.call(s, "enter", number), s]
        s.iter = self.call(s, "each", number, s.iter).value
        return out


def written(function: Callable) -> ast.FunctionDef | None:
    """The source of a function.

    None if it is not known, or is not that of the function because the file has changed.
    """
    try:
        lines, first = inspect.getsourcelines(function)
        tree = ast.parse(textwrap.dedent("".join(lines)))
    except (OSError, SyntaxError, TypeError):
        return None
    inner, old = tree.body[0], function.__code__
    if not isinstance(inner, ast.FunctionDef):
        return None
    ast.increment_lineno(tree, max(first, 1) - 1)
    inner.decorator_list = []
    same = compiled(inner, old, old.co_freevars)
    if any(getattr(same, x) != getattr(old, x) for x in ("co_code", "co_names", "co_varnames")):
        return None
    return inner


def placed(
    function: Callable, places: Places, inner: ast.FunctionDef | None = None
) -> Callable | None:
    """The copy of a function that calls `places`, from its source. None if this is not known."""
    old = getattr(function, "__code__", None)
    if old is None or (inner := inner or written(function)) is None:
        return None
    name = "_places"
    while name in old.co_names + old.co_varnames + old.co_freevars + old.co_cellvars:
        name += "_"
    live = None if LOOKS & set(old.co_names) else Live(inner.body, Names(old.co_cellvars))
    Source(places, name, live, old.co_freevars).block(inner.body)
    code = compiled(ast.fix_missing_locations(inner), old, (*old.co_freevars, name))
    cells = dict(zip(old.co_freevars, function.__closure__ or ()))
    cells[name] = types.CellType(places)
    new = types.FunctionType(
        code,
        function.__globals__,
        function.__name__,
        function.__defaults__,
        tuple(cells[v] for v in code.co_freevars),
    )
    return update_wrapper(new, function)


def compiled(inner: ast.FunctionDef, old: types.CodeType, free: Iterable[str]) -> types.CodeType:
    """The code of a function with these variables of functions around it."""
    import __future__

    outer = ast.parse(f"def outer({', '.join(free)}): pass")
    outer.body[0].body = [inner]  # type: ignore[attr-defined]
    every = (getattr(__future__, name).compiler_flag for name in __future__.all_feature_names)
    flags = old.co_flags & reduce(operator.or_, every)
    module = compile(outer, old.co_filename, "exec", dont_inherit=True, flags=flags)
    code = next(c for c in module.co_consts if isinstance(c, types.CodeType))
    return next(
        c for c in code.co_consts if isinstance(c, types.CodeType) and c.co_name == old.co_name
    )
