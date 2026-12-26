r"""Codes, logical programs and noise models as short texts, for the command line and for AI agents.

::

    read("surface_code(5)")
    read("surface_code(3).memory(3, basis='X')")
    read("x, = cyclic(31).generators\ntwo_block_code(1 + x + x**3, 1 + x**5 + x**7)")
    read("p = Program()\na, b = p.block(surface_code(3)), p.block(surface_code(3))\np.idle(3)\np.cx(a, b)\np.idle(3)")
    read("p = Program()\ncultivate(p, (3, 5))")
    read_noise("NoiseModel(p, p_idle=p/10)", 0.001)

The texts look like Python, and mean the same as in Python, but they are never run as Python. They
are taken apart, and only what is on a list is done: assignments, numbers, texts, lists, arithmetic,
the functions of `scalerqec.codes`, `cultivate`, `distill`, `gap_below` and `more_than`, and the
methods of a `Program` and of a code. Everything else is refused. So a text from anywhere cannot
open a file or start a program. A line such as ``from scalerqec import Program, codes`` is allowed
and does nothing, and ``codes.surface_code(3)`` is the same as ``surface_code(3)``. So a file with a
program can be for Python, too.
"""

from __future__ import annotations

import ast
import inspect
import math
import operator
import re
from collections.abc import Callable, Mapping
from numbers import Real
from typing import Any, TypeGuard

import numpy as np
import stim

from . import codes
from .factories import cultivate, distill
from .logical import Block, Program
from .postselection import gap_below, more_than
from .QEC import noisemodel
from .QEC.floquet import MeasurementCode
from .QEC.groups import Group, Sum
from .QEC.ldpc import CheckMatrices

__all__ = [
    "NOISE",
    "CompleteError",
    "functions",
    "is_expression",
    "methods",
    "read",
    "read_circuit",
    "read_noise",
    "signature",
]

NOISE = {
    "SD6": noisemodel.SD6NoiseModel,
    "SI1000": noisemodel.SI1000NoiseModel,
    "EM3": noisemodel.EM3NoiseModel,
    "SID": noisemodel.SIDNoiseModel,
}
MODELS = {
    **NOISE,
    **{
        model.__name__: model
        for model in (*NOISE.values(), noisemodel.NoiseModel, noisemodel.CustomNoiseModel)
    },
}

ORDER = 1000  # of a group: its table is checked, which takes seconds then
# numbers for these functions, so that the order is not larger
LARGEST = {"cyclic": ORDER, "dihedral": ORDER // 2, "symmetric": 6, "alternating": 6}
SIZE = 100  # the same for all others: a surface code of this distance has 20,000 qubits
ROUNDS = 1_000_000  # numbers for the methods of codes and programs
LETTERS = 10_000  # of a text inside of an expression
ITEMS = 1_000_000  # of a list, with all lists in it
WHOLE = 10**18  # the largest number
POWER = 10_000  # the largest number that may be a part of a power
SCHEDULE = (
    "a schedule is a pair of matrices like hx and hz, with the time step of every gate instead of "
    "the ones"
)
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
}


class CompleteError(ValueError):
    """A number of rounds or a basis was given for a circuit that has its own."""


def functions() -> dict[str, Callable[..., Any]]:
    """The functions of `scalerqec.codes` that a text may use, and `Program` with what belongs to
    it.
    """
    found = {
        name: getattr(codes, name)
        for name in codes.__all__
        if name not in ("Sum", "all_words", "logical_operators")
    }
    return {
        **found,
        "Program": Program,
        "cultivate": cultivate,
        "distill": distill,
        "gap_below": gap_below,
        "more_than": more_than,
    }


def methods(kind: type) -> list[str]:
    """The methods of a `Program`, a code or a group that a text may use."""
    if kind is Program:
        return [
            name
            for name, what in vars(Program).items()
            if not name.startswith("_") and inspect.isfunction(what)
        ]
    return {
        CheckMatrices: ["memory", "stability", "phenomenological", "code_capacity"],
        MeasurementCode: ["memory"],
        Group: ["element"],
    }.get(kind, [])


def is_expression(text: str) -> bool:
    """Whether a text is meant as a code or a program, and not as a circuit or as the name of a
    file.
    """
    try:
        return any(isinstance(node, ast.Call) for node in ast.walk(ast.parse(text.strip())))
    # a circuit, or an expression with a mistake
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return re.search(rf"\b({'|'.join(functions())})\s*\(", text) is not None


def read(text: str, **names: float) -> Any:
    """What the text describes: a code, a circuit, or a `Program`.

    `names` are variables, such as d=5.

    It is the value of the last line. If this is no code or circuit, as ``p.idle(3)``, it is the
    program.
    """
    return _read(text, functions(), names)[0]


def read_circuit(
    text: str,
    rounds: int | None = None,
    basis: str | None = None,
    common_readout: bool = False,
    **names: float,
) -> tuple[stim.Circuit, int | None, Any]:
    """The circuit that the text describes, without noise unless it brings its own, its number of
    rounds if the text or the arguments tell it, and what `read` returns.

    A code becomes a memory experiment with these `rounds` in this `basis`. With `common_readout`
    its ancillas are measured together, in a time step in which no other qubit has a gate.
    """
    source, found = _read(text, functions(), names)
    if isinstance(source, (stim.Circuit, Program)):
        if rounds is not None or basis is not None or common_readout:
            inside = (
                "Program(common_readout=True)"
                if isinstance(source, Program)
                else "surface_code(5).memory(5, common_readout=True)"
            )
            raise CompleteError(
                f"rounds, basis and common_readout are for a code, and {_shown(text)} is a "
                "complete circuit already"
                + f": write common_readout into the expression, as in {inside}"
                * common_readout
            )
        return (source.circuit() if isinstance(source, Program) else source), found, source
    if isinstance(source, MeasurementCode):
        raise ValueError(
            "this code is a sequence of layers of measurements: say how many of them, as in "
            "planar_honeycomb_code(6, 9).memory(steps=30)"
        )
    if not isinstance(source, CheckMatrices):
        raise ValueError(f"{_shown(text)} is no code, circuit or program, but {source!r}")
    if rounds is None:
        raise ValueError("a code needs a number of rounds, usually its distance, such as rounds=5")
    circuit = source.memory(rounds, basis or "Z", common_readout=common_readout)
    return circuit, rounds, source


def read_noise(text: str, p: float) -> Any:
    """A noise model: a name such as "SD6", or an expression in which p is the strength, such as
    "SI1000(p, p_meas=p)".
    """
    short = {
        name.lower(): model
        for name, model in [*NOISE.items(), *((m.__name__, m) for m in NOISE.values())]
    }
    if model := short.get(text.strip().lower()):
        return model(p)
    if "(" not in text:
        raise ValueError(
            f"unknown noise {text!r}: the names are {', '.join(NOISE)}, or write a model such as "
            "SI1000(p, p_meas=p), NoiseModel(p, p_idle=p/10) or CustomNoiseModel(after=..., "
            "before=..., idle=...)"
        )
    model = _read(text, MODELS, {"p": p})[0]
    if not hasattr(model, "apply"):
        raise ValueError(f"{text!r} is no noise model")
    return model


def _read(
    text: str, known: Mapping[str, Callable[..., Any]], names: Mapping[str, Any]
) -> tuple[Any, int | None]:
    """The value of the text, and the number of rounds if it calls `memory` once."""
    reader, value = _Reader(known, names), None
    try:
        for line in ast.parse(text.strip()).body:
            value = reader.line(line)
    except SyntaxError as error:
        raise ValueError(f"cannot read {_shown(text)}: {error.msg}") from None
    except (RecursionError, MemoryError):
        raise ValueError(f"cannot read {_shown(text)}: it is too large or too deep") from None
    if not isinstance(value, (Program, CheckMatrices, stim.Circuit)):
        value = next((x for x in reader.names.values() if isinstance(x, Program)), value)
    if value is None:
        raise ValueError(
            f"{_shown(text)} describes nothing: the last line must be a code, a circuit or a "
            "program"
        )
    return value, reader.rounds[0] if len(reader.rounds) == 1 else None


def _shown(text: str) -> str:
    text = " ".join(text.split())
    return repr(text if len(text) <= 80 else text[:77] + "...")


class _Reader:
    """Does what a text says, one node of its syntax tree after the other."""

    def __init__(self, known: Mapping[str, Callable[..., Any]], names: Mapping[str, Any]) -> None:
        self.known, self.names = known, dict(names)
        self.rounds: list[int] = []  # of the calls of `memory` so far

    def line(self, line: ast.stmt) -> Any:
        if isinstance(line, ast.Expr):
            return self.value(line.value)
        if (
            isinstance(line, ast.ImportFrom)
            and line.module in ("scalerqec", "scalerqec.codes")
            and not any(x.asname for x in line.names)
        ):
            return None  # all that may be used is there anyway
        if not isinstance(line, ast.Assign) or len(line.targets) != 1:
            raise ValueError(
                f"cannot use {_shown(ast.unparse(line))}: a line is an expression, or an "
                "assignment such as a = p.block(surface_code(3))"
            )
        (target,), value = line.targets, self.value(line.value)
        if isinstance(target, (ast.Tuple, ast.List)):
            targets, values = target.elts, [*value] if type(value) in (tuple, list) else [value]
            if len(targets) != len(values):
                raise ValueError(
                    f"cannot use {_shown(ast.unparse(line))}: there are {len(targets)} names for "
                    f"{len(values)} values"
                )
        else:
            targets, values = [target], [value]
        for one, x in zip(targets, values):
            if not isinstance(one, ast.Name) or one.id in self.known or one.id.startswith("_"):
                raise ValueError(f"cannot use {ast.unparse(one)} as the name of a variable")
            self.names[one.id] = x
        return value

    def value(self, node: ast.expr) -> Any:
        if isinstance(node, ast.Constant) and isinstance(
            node.value, (int, float, str, bool, type(None))
        ):
            return node.value
        if isinstance(node, (ast.List, ast.Tuple)) and not any(
            isinstance(x, ast.Starred) for x in node.elts
        ):
            whole = (list if isinstance(node, ast.List) else tuple)(map(self.value, node.elts))
            if _items(whole) > ITEMS:
                raise ValueError(f"a list can have {ITEMS} numbers here, and this one has more")
            return whole
        if isinstance(node, ast.Dict) and None not in node.keys:
            return {
                self.value(key): self.value(x)
                for key, x in zip(node.keys, node.values)
                if key is not None
            }
        if isinstance(node, ast.JoinedStr):
            return self.text(node)
        if isinstance(node, ast.Name):
            if node.id not in self.names:
                raise ValueError(
                    f"{node.id} is a function: call it, as in {node.id}(...)"
                    if node.id in self.known
                    else f"unknown name {node.id!r}"
                )
            return self.names[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return self.arithmetic(
                ast.Sub if isinstance(node.op, ast.USub) else ast.Add, 0, self.value(node.operand)
            )
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return self.arithmetic(type(node.op), self.value(node.left), self.value(node.right))
        if isinstance(node, ast.Subscript):
            return self.part(self.value(node.value), self.value(node.slice))
        if isinstance(node, ast.Attribute):
            return self.attribute(self.value(node.value), node.attr)
        if isinstance(node, ast.Call):
            return self.call(node)
        raise ValueError(
            f"cannot use {_shown(ast.unparse(node))}: there are only numbers, texts, lists, "
            "arithmetic, and calls of known functions"
        )

    def text(self, node: ast.JoinedStr) -> str:
        """A text with values in it, such as f'X_ERROR({p})'."""
        parts = []
        for x in node.values:
            if isinstance(x, ast.FormattedValue) and (x.format_spec or x.conversion != -1):
                raise ValueError(
                    f"cannot use {_shown(ast.unparse(node))}: write only a value in the braces, "
                    "without a format"
                )
            value = self.value(x.value if isinstance(x, ast.FormattedValue) else x)
            if not isinstance(value, (Real, str)):
                raise ValueError(
                    f"cannot use {_shown(ast.unparse(node))}: only numbers and texts can be in "
                    "the braces"
                )
            parts.append(str(value))
        if sum(map(len, parts)) > LETTERS:
            raise ValueError(f"a text can have {LETTERS} characters here, and this one has more")
        return "".join(parts)

    def arithmetic(self, kind: type[ast.operator], a: Any, b: Any) -> Any:
        if not all(isinstance(x, (Real, Sum)) for x in (a, b)):
            raise ValueError("arithmetic is for numbers and for elements of a group")
        if kind is ast.Pow and (
            any(_is_number(x) and abs(x) > POWER for x in (a, b))
            or _is_number(a)
            and _is_number(b)
            and b > 64
        ):
            raise ValueError("this power is too large")
        try:
            result = OPERATORS[kind](a, b)
        except (TypeError, ArithmeticError) as error:
            raise ValueError(f"cannot calculate {a} {kind.__name__} {b}: {error}") from None
        if isinstance(result, (int, float)) and not abs(result) <= WHOLE:
            raise ValueError(f"numbers go up to {WHOLE:.0e} here")
        return result

    def part(self, whole: Any, index: Any) -> Any:
        if type(whole) not in (Block, list, tuple) or not isinstance(index, int):
            raise ValueError("only a block, as in a[0], or a list has parts with numbers")
        try:
            return whole[index]
        except IndexError as error:
            raise ValueError(str(error)) from None

    def attribute(self, owner: Any, name: str) -> Any:
        if not isinstance(owner, Group) or name not in ("generators", "one"):
            raise ValueError(
                f"cannot use .{name} here: only a group has parts with names, generators and one"
            )
        return getattr(owner, name)

    def call(self, node: ast.Call) -> Any:
        if any(isinstance(x, ast.Starred) for x in node.args) or any(
            k.arg is None for k in node.keywords
        ):
            raise ValueError("write all arguments out, without * and **")
        owner, called = None, node.func
        if (
            isinstance(called, ast.Attribute)
            and isinstance(called.value, ast.Name)
            and called.value.id == "codes"
            and called.value.id not in self.names
        ):
            called = ast.Name(called.attr)
        if isinstance(called, ast.Attribute):
            owner, name = self.value(called.value), called.attr
            if name not in (allowed := methods(type(owner))):
                raise ValueError(
                    f"cannot call .{name}() here"
                    + (f": there are {', '.join(allowed)}" if allowed else "")
                )
            function = getattr(owner, name)
        elif isinstance(called, ast.Name) and called.id in self.known:
            name = called.id
            function = _with_matrices(self.known[name])
        # G("1 + x^3")
        elif isinstance(called, ast.Name) and isinstance(self.names.get(called.id), Group):
            name, function = called.id, self.names[called.id]
        else:
            raise ValueError(
                f"unknown function {_shown(ast.unparse(called))}: there are "
                f"{', '.join(sorted(self.known))}"
            )
        arguments, options = (
            [self.value(x) for x in node.args],
            {k.arg: self.value(k.value) for k in node.keywords if k.arg is not None},
        )
        if options.get("schedule") is not None:
            options["schedule"] = _matrices(options["schedule"], SCHEDULE)
        if self.known is not MODELS:
            given = [*arguments, *(x for key, x in options.items() if key != "seed")]
            most = LARGEST.get(name, SIZE) if owner is None else ROUNDS
            if any(_is_number(x) and abs(x) > most for x in given):
                raise ValueError(
                    f"numbers for {name} go up to {most} here: make larger circuits in Python, and "
                    "save them with circuit.to_file"
                )
            order = math.prod(x.order for x in given if isinstance(x, Group))
            if name == "permutation_group":
                order = _generated(given[0]) if given else 0
            if order > ORDER:
                raise ValueError(f"a group can have {ORDER} elements here, and this one has more")
        try:
            result = function(*arguments, **options)
        except (TypeError, AttributeError, IndexError) as error:
            raise ValueError(
                f"{name}{signature(function)} cannot be used like this: {error}"
            ) from None
        if name == "memory" and isinstance(owner, CheckMatrices):
            self.rounds.append(
                inspect.signature(function).bind(*arguments, **options).arguments["rounds"]
            )
        return result


def _is_number(x: Any) -> TypeGuard[float]:
    """Whether this is a real number of Python or of numpy."""
    return isinstance(x, Real)


def _items(x: Any) -> int:
    """How many values a list has, with those in all lists in it."""
    return sum(map(_items, x)) if isinstance(x, (list, tuple)) else 1


def _generated(permutations: Any) -> int:
    """The order of the group that these permutations generate, or 0 if they are none."""
    from sympy.combinatorics import Permutation, PermutationGroup

    try:
        return int(PermutationGroup([Permutation(p) for p in permutations.values()]).order())
    except (AttributeError, TypeError, ValueError):  # the function itself will say what is wrong
        return 0


def _with_matrices(function: Callable[..., Any]) -> Callable[..., Any]:
    """`CheckMatrices` takes lists, too."""
    if function is not CheckMatrices:
        return function

    def from_lists(hx: Any, hz: Any, schedule: Any = None) -> CheckMatrices:
        return CheckMatrices(
            *_matrices(
                (hx, hz), "hx and hz must be lists of rows of the same length, with zeros and ones"
            ),
            None if schedule is None else _matrices(schedule, SCHEDULE),
        )

    return from_lists


def _matrices(pair: Any, else_: str) -> tuple[np.ndarray, np.ndarray]:
    """Two matrices that are given as lists of rows."""
    try:
        a, b = (np.array(rows, np.int64).reshape(len(rows), -1) for rows in pair)
    except (ValueError, TypeError):
        raise ValueError(else_) from None
    return a, b


def signature(function: Callable[..., Any]) -> str:
    """The arguments of a function with their defaults, such as (rounds, basis='Z')."""
    said = inspect.signature(function)
    return str(
        said.replace(
            parameters=[x.replace(annotation=x.empty) for x in said.parameters.values()],
            return_annotation=said.empty,
        )
    )
