"""Programs with names: what is between the text of a decoder and DecoderIR.

The text speaks of variables, arrays and the graph. Here each of them still has a name of its own, which
is a number, and every place in an array has a check in front of it. A :class:`Plan` says where the data
is, in registers and in the memory, and :func:`code` replaces every name by its place.

``written/lean/DecoderProof/Named.lean`` has the same programs with their meaning, and ``Placed.lean`` has the
same :func:`code`. ``Simulated.lean`` proves that both programs do the same. :func:`lean` writes a program
with its plan for Lean, which compares the code with the program that runs.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any

import stim

from . import decoder_ir as ir
from .bp_osd import by_detectors
from .language.reader import RAISED
from .language.source import NOWHERE, LanguageError, Place

SYNDROME = 0
"""The number of the syndrome among the arrays."""
ANSWER = 0
"""The number of the variable with the answer."""
_REGISTERS = [x for x in range(20) if x != ir.ANSWER]


# ---------------------------------------------------------------- graphs


def parts_of(error: stim.DemInstruction) -> list[tuple[tuple[int, ...], int]]:
    """The parts of an error, each with the detectors that it flips and its observables as bits."""
    out = []
    for part in error.target_groups():
        ends = [t.val for t in part if t.is_relative_detector_id()]
        flips = 0
        for target in part:
            if target.is_logical_observable_id():
                flips ^= 1 << target.val
        out.append((tuple(sorted(d for d in {*ends} if ends.count(d) % 2)), flips))
    return out


SCALE = 64
"""How much an edge weighs for each unit of ``ln((1 - p)/p)``, if nothing else is said."""


def weight_of(p: float, scale: int = SCALE) -> int:
    """The weight of an edge with this probability: ``scale`` times the logarithm of the odds against it,
    rounded, and at least 1.
    """
    return max(1, round(scale * math.log((1 - p) / p))) if p < 1 else 1


def chance_of(p: float) -> int:
    """This probability in units of 2^-32, rounded, and below 2^32."""
    return min(round(p * 2**32), 2**32 - 1)


@dataclass(frozen=True)
class Graph:
    """What a decoder knows about the errors of a circuit.

    Attributes:
        detectors: The number of detectors.
        observables: The number of observables.
        edges: For each edge the detectors that it flips, its observables as bits, and its weight
            (`weight_of`), or its chance (`chance_of`) if the text of the decoder has ``g.chance``.
    """

    detectors: int
    observables: int
    edges: list[tuple[tuple[int, ...], int, int]]

    @classmethod
    def of(cls, model: stim.DetectorErrorModel, scale: int = SCALE) -> Graph:
        """The graph of a detector error model. Errors that flip the same become one edge. If Stim
        has decomposed an error, each of its parts is an edge. ``scale`` is the one of `weight_of`.
        """
        found: dict[tuple[tuple[int, ...], int], float] = {}
        for error in model.flattened():
            if error.type != "error":
                continue
            q = error.args_copy()[0]
            for key in parts_of(error):
                p = found.get(key, 0.0)
                found[key] = p * (1 - q) + q * (1 - p)
        edges = [
            (ends, flips, weight_of(p, scale))
            for (ends, flips), p in sorted(found.items())
            if p > 0 and ends
        ]
        return cls(model.num_detectors, model.num_observables, edges)

    @classmethod
    def whole(
        cls,
        model: stim.DetectorErrorModel,
        weigh: Callable[[float], int] = weight_of,
        in_order: bool = False,
    ) -> Graph:
        """The same, but each error is one edge, with all detectors that it flips, also if Stim has decomposed it.
        ``weigh`` makes a number of the probability of an edge. The edges are sorted by their detectors, or they have the order
        of the errors in the model, ``in_order``.
        """
        edges = [
            (ends, sum(1 << k for k in flips), weigh(p))
            for ends, patterns in by_detectors(model).items()
            for flips, p in patterns.items()
            if p > 0 and ends
        ]
        return cls(model.num_detectors, model.num_observables, edges if in_order else sorted(edges))

    @cached_property
    def near(self) -> list[list[int]]:
        """The edges at each detector."""
        out: list[list[int]] = [[] for _ in range(self.detectors)]
        for number, (ends, _, _) in enumerate(self.edges):
            for d in ends:
                out[d].append(number)
        return out

    def lists(self, name: str) -> list[list[int]]:
        """``ends`` or ``near``."""
        return self.near if name == "near" else [list(ends) for ends, _, _ in self.edges]


@dataclass(frozen=True)
class Size:
    """A number that depends only on the graph: ``number`` itself, a property of the graph with this
    ``name``, or an operation on ``parts``.
    """

    number: int = 0
    name: str = ""
    parts: tuple[Size, ...] = ()

    def __call__(self, g: Graph) -> int:
        """The number for a graph.

        Raises:
            ValueError: if it is negative. No word can be: they would start again at 2^32.
        """
        if not self.name:
            return self.number
        if not self.parts:
            if self.name in ("ends", "near"):  # the longest list
                return max(map(len, g.lists(self.name)), default=0)
            return len(g.edges) if self.name == "edges" else getattr(g, self.name)
        a, b = (part(g) for part in self.parts)
        if self.name == "−" and a < b:
            raise ValueError(f"{self} is {a} − {b} for this graph, and there are no negative sizes")
        return {
            "+": lambda: a + b,
            "−": lambda: a - b,
            "over": lambda: max(a - b, 0),
            "·": lambda: a * b,
            "^": lambda: a**b,
        }[self.name]()

    def __str__(self) -> str:
        if not self.parts:
            return f"g.{self.name}" if self.name else str(self.number)
        a, b = (
            f"({part})" if part.parts and (self.name == "^" or part.name != "^") else str(part)
            for part in self.parts
        )
        if self.name == "^":
            return a + (f"^{b}" if self.parts[1].name else b.translate(RAISED))
        return f"{a}·{b}" if self.name == "·" else f"{a} {self.name} {b}"

    def then(self, name: str, other: Size) -> Size:
        """An operation on two sizes."""
        joined = Size(0, name, (self, other))
        return joined if self.name or other.name else Size(joined(Graph(0, 0, [])))


ZERO, ONE = Size(0), Size(1)
BOUNDS = {"ends": Size(name="detectors"), "near": Size(name="edges")}
"""What the numbers in the lists are below."""


# ---------------------------------------------------------------- programs


@dataclass(frozen=True)
class Num:
    """A constant."""

    value: int


@dataclass(frozen=True)
class Var:
    """A variable."""

    number: int


@dataclass(frozen=True)
class Known:
    """A number that depends only on the graph."""

    size: Size


@dataclass(frozen=True)
class Column:
    """``g.weight[at]`` or ``g.flips[at]``."""

    name: str
    at: Exp


@dataclass(frozen=True)
class Entry:
    """An entry of an array of words, or of ``bits``."""

    array: int
    at: Exp
    bits: bool


@dataclass(frozen=True)
class Op:
    """An operation of :data:`scalerqec.decoder_ir.OPERATIONS` on two words."""

    name: str
    left: Exp
    right: Exp


Exp = Num | Var | Known | Column | Entry | Op


@dataclass(frozen=True)
class Set:
    """Give a variable a value."""

    variable: int
    value: Exp
    where: Place = field(default=NOWHERE, compare=False)


@dataclass(frozen=True)
class Put:
    """Write into an array of words."""

    array: int
    at: Exp
    value: Exp
    where: Place = field(default=NOWHERE, compare=False)


@dataclass(frozen=True)
class PutBit:
    """Write into an array of bits. DecoderIR needs two variables for this: ``address`` for the address,
    and ``old`` for the word there.
    """

    address: int
    old: int
    array: int
    at: Exp
    value: Exp
    where: Place = field(default=NOWHERE, compare=False)


@dataclass(frozen=True)
class If:
    """The first block if the condition is not zero, otherwise the second one."""

    condition: Exp
    then: Block
    other: Block = ()
    where: Place = field(default=NOWHERE, compare=False)


@dataclass(frozen=True)
class Fact:
    """A formula about a program, or a term in it: a constructor of ``Formula`` or ``Term`` in
    ``Formula.lean``, and what it is given.
    """

    name: str
    parts: tuple[int | bool | Size | Exp | Fact | None, ...] = ()

    def put(self, old: Fact, new: Fact) -> Fact:
        """The same with another term in the place of one."""
        inside = tuple(p.put(old, new) if isinstance(p, Fact) else p for p in self.parts)
        return new if self == old else Fact(self.name, inside)


@dataclass(frozen=True)
class Loop:
    """The body again and again, as long as the condition is not zero. The invariants hold before each
    turn and at the end. ``left`` is the variable that counts the turns that are left, if an invariant
    speaks of it.
    """

    condition: Exp
    body: Block
    invariants: tuple[Fact, ...] = ()
    where: Place = field(default=NOWHERE, compare=False)
    left: int | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Each:
    """The body for each number in the list ``table[at]`` of the graph. DecoderIR needs two more variables:
    ``place`` for the place in the list, and ``last`` for its end.
    """

    place: int
    last: int
    variable: int
    table: str
    at: Exp
    body: Block
    invariants: tuple[Fact, ...] = ()
    where: Place = field(default=NOWHERE, compare=False)


@dataclass(frozen=True)
class Check:
    """End the program without an answer if the condition is zero. If it is ``known`` that it is not zero,
    nothing of this is in the code. If a ``ghost`` needs it, this is where it stands, and it has to be known.
    """

    condition: Exp
    known: bool = False
    ghost: Place | None = None
    where: Place = field(default=NOWHERE, compare=False)


@dataclass(frozen=True)
class Ghost:
    """A statement that is only for the proof. Nothing of it is in the code."""

    of: Set | Put | PutBit
    where: Place = field(default=NOWHERE, compare=False)


Stmt = Set | Put | PutBit | If | Loop | Each | Check | Ghost
Block = tuple[Stmt, ...]


# ---------------------------------------------------------------- checks that are not needed


def _assigned(p: Block) -> set[int]:
    """The variables that a program changes."""
    out: set[int] = set()
    for s in p:
        if isinstance(s, Set):
            out.add(s.variable)
        elif isinstance(s, If):
            out |= _assigned(s.then) | _assigned(s.other)
        elif isinstance(s, Loop):
            out |= _assigned(s.body)
        elif isinstance(s, Each):
            out |= _assigned(s.body) | {s.variable}
    return out


def _small(condition: Exp) -> set[Exp]:
    """The parts of a condition that say that a variable is below a number that never changes."""
    if isinstance(condition, Op) and condition.name == "and":
        return _small(condition.left) | _small(condition.right)
    if isinstance(condition, Op) and condition.name == "ltu" and isinstance(condition.left, Var):
        return {condition} if isinstance(condition.right, (Num, Known)) else set()
    return set()


def without_repetition(p: Block, sure: frozenset[Exp] = frozenset()) -> Block:
    """The program with a mark on each check whose outcome is known, because it is in ``sure`` or was
    checked before.
    """

    def after(change: set[int]) -> frozenset[Exp]:
        return frozenset(e for e in sure if e.left.number not in change)  # type: ignore[union-attr]

    out: list[Stmt] = []
    for s in p:
        if isinstance(s, Check):
            s = replace(s, known=s.condition in sure)
            if s.ghost and not s.known:
                raise LanguageError(
                    "write a 'require' before this: a ghost needs to know that its place exists",
                    s.ghost,
                )
            sure |= _small(s.condition)
        elif isinstance(s, Set):
            sure = after({s.variable})
        elif isinstance(s, If):
            then = without_repetition(s.then, sure | _small(s.condition))
            s = replace(s, then=then, other=without_repetition(s.other, sure))
            sure = after(_assigned((s,)))
        elif isinstance(s, (Loop, Each)):
            sure = after(_assigned((s,)))
            inside = sure | _small(s.condition) if isinstance(s, Loop) else sure
            s = replace(s, body=without_repetition(s.body, inside))
        out.append(s)
    return tuple(out)


# ---------------------------------------------------------------- registers and memory


@dataclass(frozen=True)
class Plan:
    """Where the data of a program is.

    Attributes:
        keys: What each cell at the start of the memory is for: ``("turns",)`` and ``("high",)`` for the number of turns in
            two words, ``("total",)`` for the size of the memory, ``("size", size)``, ``("variable", number)`` for a variable without a
            register, and the address of ``("syndrome",)``, ``("array", number)`` or ``("table", name)``.
        arrays: For each array whether it has bits, and how many. The first one is the syndrome.
        places: For each variable its register or its cell.
    """

    keys: tuple[tuple, ...]
    arrays: tuple[tuple[bool, Size], ...]
    places: tuple[ir.Var | ir.At, ...]


def _key(array: int) -> tuple:
    return ("syndrome",) if array == SYNDROME else ("array", array)


def code(p: Block, place: Callable[[int], ir.Exp], cell: Callable[[tuple], int]) -> ir.Block:
    """The program in DecoderIR, if ``place`` is where each variable is, and ``cell`` the address of the
    cell with this key.

    Raises:
        LanguageError: if a value needs more registers than there are.
    """

    def begin(key: tuple, at: ir.Exp) -> ir.Exp:
        return ir.Op("add", ir.At(ir.Num(cell(key))), at)

    def exp(e: Exp) -> ir.Exp:
        if isinstance(e, Num):
            return ir.Num(e.value)
        if isinstance(e, Var):
            return place(e.number)
        if isinstance(e, Known):
            return ir.At(ir.Num(cell(("size", e.size))))
        if isinstance(e, Column):
            return ir.At(begin(("table", e.name), exp(e.at)))
        if isinstance(e, Op):
            return ir.Op(e.name, exp(e.left), exp(e.right))
        at = exp(e.at)
        if not e.bits:
            return ir.At(begin(_key(e.array), at))
        word = ir.At(begin(_key(e.array), ir.Op("srl", at, ir.Num(5))))
        return ir.Op("and", ir.Op("srl", word, at), ir.Num(1))

    def give(variable: int, value: ir.Exp) -> list[ir.Stmt]:
        """There is nothing to do if the value is there already."""
        target = place(variable)
        if value == target:
            return []
        if isinstance(target, ir.At):
            return [ir.Store(target.address, value)]
        assert isinstance(target, ir.Var)
        return [ir.Set(target.number, value)]

    def one(s: Stmt) -> list[ir.Stmt]:
        if isinstance(s, Set):
            return give(s.variable, exp(s.value))
        if isinstance(s, Put):
            return [ir.Store(begin(_key(s.array), exp(s.at)), exp(s.value))]
        if isinstance(s, PutBit):
            at, address, old = exp(s.at), place(s.address), place(s.old)
            change = ir.Op("and", ir.Op("xor", ir.Op("srl", old, at), exp(s.value)), ir.Num(1))
            return [
                *give(s.address, begin(_key(s.array), ir.Op("srl", at, ir.Num(5)))),
                *give(s.old, ir.At(address)),
                ir.Store(address, ir.Op("xor", old, ir.Op("sll", change, at))),
            ]
        if isinstance(s, If):
            return [ir.If(exp(s.condition), block(s.then), block(s.other))]
        if isinstance(s, Loop):
            return [ir.Loop(exp(s.condition), block(s.body))]
        if isinstance(s, Each):
            row, at, last = begin(("table", s.table), exp(s.at)), place(s.place), place(s.last)
            body = (
                *give(s.variable, ir.At(at)),
                *block(s.body),
                *give(s.place, ir.Op("add", at, ir.Num(1))),
            )
            return [
                *give(s.place, ir.At(row)),
                *give(s.last, ir.At(ir.Op("add", row, ir.Num(1)))),
                ir.Loop(ir.Op("ltu", at, last), body),
            ]
        return [] if isinstance(s, Ghost) or s.known else [ir.Check(exp(s.condition))]

    def block(p: Block) -> ir.Block:
        out: list[ir.Stmt] = []
        for s in p:
            out += (made := one(s))
            if any(map(ir.too_deep, made)):
                raise LanguageError(ir.TOO_DEEP, s.where)
        return tuple(out)

    return block(p)


def allocate(p: Block, arrays: tuple[tuple[bool, Size], ...]) -> tuple[ir.Block, Plan]:
    """The program in DecoderIR, and a plan: registers for the variables, and addresses for the cells.

    Two variables can share a register if one is not needed any more when the other begins. If the
    registers do not suffice, the variables that are used the least go to the memory.
    """
    keys: list[tuple] = [("turns",), ("high",), ("total",)]

    def cell(key: tuple) -> int:
        """A constant that stands for the address, before it is known which cells are used."""
        if key not in keys:
            keys.append(key)
        return ir.SIZE + keys.index(key)

    first: dict[int, int] = {}
    last: dict[int, int] = {}
    use: dict[int, float] = {}
    clock = 0

    def seen(v: int, weight: float) -> None:
        first.setdefault(v, clock)
        last[v], use[v] = clock, use.get(v, 0.0) + weight

    def read(e: ir.Exp, weight: float) -> None:
        if isinstance(e, ir.Var):
            seen(e.number, weight)
        elif isinstance(e, ir.At):
            read(e.address, weight)
        elif isinstance(e, ir.Op):
            read(e.left, weight)
            read(e.right, weight)

    def walk(q: ir.Block, weight: float) -> None:
        nonlocal clock
        for s in q:
            clock += 1
            start = clock
            if isinstance(s, ir.Set):
                read(s.value, weight)
                clock += 1
                seen(s.variable, weight)
            elif isinstance(s, ir.Store):
                read(s.address, weight)
                read(s.value, weight)
            elif isinstance(s, ir.Loop):
                read(s.condition, 10 * weight)
                walk(s.body, 10 * weight)
                clock += 1
                for v, begin in first.items():  # what comes from outside is needed until the end
                    if begin < start <= last[v]:
                        last[v] = clock
            else:
                read(s.condition, weight)
                if isinstance(s, ir.If):
                    walk(s.then, weight)
                    walk(s.other, weight)

    walk(code(p, ir.Var, cell), 1.0)
    place: dict[int, ir.Var | ir.At] = {ANSWER: ir.Var(ir.ANSWER)}
    free = _REGISTERS[::-1]
    busy: list[int] = []
    for v in sorted((v for v in first if v != ANSWER), key=first.__getitem__):
        for w in [w for w in busy if last[w] < first[v]]:
            busy.remove(w)
            free.append(place[w].number)  # type: ignore[union-attr]
        if not free:
            least = min([*busy, v], key=lambda w: use[w] / (1 + last[w] - first[w]))
            if least != v:
                free.append(place[least].number)  # type: ignore[union-attr]
                busy.remove(least)
            place[least] = ir.At(ir.Num(cell(("variable", least))))
            if least == v:
                continue
        place[v] = ir.Var(free.pop())
        busy.append(v)
    made, used = _addresses(code(p, place.__getitem__, cell), keys)
    places = tuple(
        ir.At(ir.Num(used.index(("variable", v)))) if isinstance(e, ir.At) else e
        for v, e in ((v, place.get(v, ir.Var(0))) for v in range(max(place) + 1))
    )
    return made, Plan(tuple(used), arrays, places)


def _addresses(p: ir.Block, keys: list[tuple]) -> tuple[ir.Block, list[tuple]]:
    """The program with addresses instead of the constants for the cells, and the keys of the cells that
    it uses, in the order of their addresses.
    """
    used = keys[:3]

    def exp(e: ir.Exp) -> ir.Exp:
        if isinstance(e, ir.Num) and e.value >= ir.SIZE:
            key = keys[e.value - ir.SIZE]
            if key not in used:
                used.append(key)
            return ir.Num(used.index(key))
        if isinstance(e, ir.At):
            return ir.At(exp(e.address))
        return ir.Op(e.name, exp(e.left), exp(e.right)) if isinstance(e, ir.Op) else e

    def one(s: ir.Stmt) -> ir.Stmt:
        if isinstance(s, ir.Set):
            return ir.Set(s.variable, exp(s.value))
        if isinstance(s, ir.Store):
            if isinstance(s.address, ir.Num):  # a variable without a register gets a value
                value = exp(s.value)
                return ir.Store(exp(s.address), value)
            return ir.Store(exp(s.address), exp(s.value))
        if isinstance(s, ir.If):
            return ir.If(exp(s.condition), block(s.then), block(s.other))
        if isinstance(s, ir.Loop):
            return ir.Loop(exp(s.condition), block(s.body))
        return ir.Check(exp(s.condition))

    def block(q: ir.Block) -> ir.Block:
        return tuple(map(one, q))

    return block(p), used


# ---------------------------------------------------------------- for Lean


def lean_size(e: Size) -> str:
    """The number as a term of the type ``Named.Size``."""
    if e.parts:
        name = {"+": "add", "−": "sub", "·": "mul", "^": "pow"}.get(e.name, e.name)
        return f"(.{name} {' '.join(map(lean_size, e.parts))})"
    if e.name in BOUNDS:
        return f"(.longest {_near(e.name)})"
    return f".{e.name}" if e.name else f"(.num {e.number})"


def _near(table: str) -> str:
    return "true" if table == "near" else "false"


def lean_exp(e: Exp) -> str:
    """The value as a term of the type ``Named.Val``."""
    if isinstance(e, Num):
        return f"(.num {e.value})"
    if isinstance(e, Var):
        return f"(.var {e.number})"
    if isinstance(e, Known):
        return f"(.size {lean_size(e.size)})"
    if isinstance(e, Column):
        return f"(.{e.name} {lean_exp(e.at)})"
    if isinstance(e, Entry):
        return f"(.{'bit' if e.bits else 'word'} {e.array} {lean_exp(e.at)})"
    name = f"«{e.name}»" if e.name in ("and", "or", "xor") else e.name
    return f"(.op .{name} {lean_exp(e.left)} {lean_exp(e.right)})"


def lean_fact(f: Fact) -> str:
    """The formula or the term as a term of the type ``Named.Formula`` or ``Named.Term``."""

    def part(x: int | bool | Size | Exp | Fact | None) -> str:
        if x is None:
            return "none"
        if isinstance(x, bool):
            return f"(some {str(x).lower()})"
        if isinstance(x, int):
            return str(x)
        return (
            lean_fact(x)
            if isinstance(x, Fact)
            else lean_size(x)
            if isinstance(x, Size)
            else lean_exp(x)
        )

    name = f"«{f.name}»" if f.name in ("and", "or", "xor", "not") else f.name
    return f"(.{name} {' '.join(map(part, f.parts))})"


def lean(p: Block) -> str:
    """The program as a term of the type ``Named.Cmd``."""
    exp = lean_exp

    def one(s: Stmt) -> str:
        if isinstance(s, Set):
            return f"(.set {s.variable} {exp(s.value)})"
        if isinstance(s, Put):
            return f"(.word {s.array} {exp(s.at)} {exp(s.value)})"
        if isinstance(s, PutBit):
            return f"(.bit {s.address} {s.old} {s.array} {exp(s.at)} {exp(s.value)})"
        if isinstance(s, If):
            return f"(.ite {exp(s.condition)} {lean(s.then)} {lean(s.other)})"
        if isinstance(s, Loop):
            return f"(.loop {exp(s.condition)} {lean(s.body)})"
        if isinstance(s, Each):
            numbers = f"{s.place} {s.last} {s.variable} {_near(s.table)}"
            return f"(.each {numbers} {exp(s.at)} {lean(s.body)})"
        if isinstance(s, Ghost):
            return f"(.ghost {one(s.of)})"
        return f"(.{'known' if s.known else 'check'} {exp(s.condition)})"

    if not p:
        return ".skip"
    return "".join(f"(.seq {one(s)}\n" for s in p[:-1]) + one(p[-1]) + ")" * (len(p) - 1)


def lean_edges(g: Graph) -> list[str]:
    """The edges as terms of the type ``Edge``."""
    return [
        f"⟨{weight}, {list(ends)}, {[k for k in range(g.observables) if flips >> k & 1]}⟩"
        for ends, flips, weight in g.edges
    ]


def lean_plan(plan: Plan) -> str:
    """The plan as a term of the type ``Named.Plan``."""

    def key(kind: str, *what: Any) -> str:
        if kind == "size":
            return f".size {lean_size(what[0])}"
        if kind == "table":
            return f".{what[0]}" if what[0] not in BOUNDS else f".list {_near(what[0])}"
        if kind == "array":
            return f".array {what[0] - 1}"  # the syndrome has a key of its own
        return f".{kind}" + "".join(f" {x}" for x in what)

    keys = ", ".join(key(*k) for k in plan.keys)
    arrays = ", ".join(f"({str(bits).lower()}, {lean_size(n)})" for bits, n in plan.arrays)
    places = ", ".join(
        f".var {e.number}" if isinstance(e, ir.Var) else f".at (.num {e.address.value})"  # type: ignore[union-attr]
        for e in plan.places
    )
    return f"⟨[{keys}],\n  [{arrays}],\n  [{places}]⟩"
