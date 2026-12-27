"""What Lean has to prove about a program: its circuit with the names of the first line, and its specification.

Nothing is calculated here. Every part of the specification becomes the same part in Lean, so a mistake in the search for
a proof cannot turn a wrong specification into a right one. Lean prints all of it again and compares it with what people
get (``Text.lean``). What it means is in ``Spec.lean``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from functools import reduce
from itertools import pairwise
from typing import TYPE_CHECKING

from ..language.expressions import Apply, Binary, Expression, Index, Name, Number, Unary
from . import _algebra as algebra
from . import _compiled
from ._algebra import Condition, Not, Sum, Word
from ._meaning import (
    COMPARED,
    Abort,
    Again,
    Bits,
    Block,
    Command,
    Decide,
    Gate,
    Line,
    Meaning,
    Measure,
    Pauli,
    Prepare,
    Qubits,
    Row,
    Value,
    commands,
    settled,
    size,
)
from ._syntax import Flow

if TYPE_CHECKING:
    from ._code import Sheet

BARS = {"X̄": "xbar", "Ȳ": "ybar", "Z̄": "zbar"}
JOINED = {"·": "mul", "∧": "and", "∨": "or", "⊕": "xor", "=": "eq", "≠": "ne"}


def quoted(text: str) -> str:
    assert not set(text) & set('"\\\n')
    return f'"{text}"'


# The circuit


def word(p: Word, qubits: int) -> str:
    return f"⟨{p.a}, 0x{p.x:x}#{qubits}, 0x{p.z:x}#{qubits}⟩"


def condition(e: Condition, first: int | None) -> str:
    """A condition where `first` results are there. Results are counted from the last one, or, if `first` is
    None, from the first one.
    """
    if isinstance(e, Sum) and first is None:
        return f"(.sum 0b{e.of:b})"
    if isinstance(e, Sum):
        assert first is not None
        bits = [f"(.back {first - 1 - i})" for i in range(e.of.bit_length()) if e.of >> i & 1]
        text = bits[-1] if bits else "(.sum 0b0)"
        for b in reversed(bits[:-1]):
            text = f"(.xor {b} {text})"
        return text
    if isinstance(e, Not):
        return f"(.not {condition(e.of, first)})"
    name = {"∧": "and", "∨": "or", "⊕": "xor"}[e.sign]
    return f"(.{name} {condition(e.left, first)} {condition(e.right, first)})"


def command(c: Command, first: int, n: int) -> str:
    if isinstance(c, Gate):
        return " ".join([c.name, *map(str, c.qubits)])
    if isinstance(c, Pauli):
        if c.condition == algebra.TRUE:
            return f"pauli {word(c.word, n)}"
        return f"fix {condition(c.condition, first)} {word(c.word, n)}"
    if isinstance(c, Prepare):
        return f"prepare {c.qubit}"
    if isinstance(c, Measure):
        return f".meas {word(c.word, n)}"
    if isinstance(c, Decide):
        return f".ite {condition(c.condition, first)} ({body(c.yes, first, n)}) ({body(c.no, first, n)})"
    if isinstance(c, Again):
        raise TypeError("a recursion has its own form")
    assert isinstance(c, Abort)
    return ".abort"


def body(of: Iterable[Command], first: int, n: int) -> str:
    parts = []
    for c in of:
        parts.append(command(c, first, n))
        first += c.size
    # with this end, no two commands together look like another one
    return " ;; ".join([*parts, ".skip"]) if len(parts) != 1 else parts[0]


def circuit(rows: Sequence[Row], first: int, n: int) -> str:
    """The circuit of some lines, in the form that `Derivation.circuit` gives."""
    parts = []
    for row in rows:
        if isinstance(row, Line):
            text = body(row.commands, first, n)
            parts.append(f"({text})" if " ;; " in text else text)
        else:
            yes, no = circuit(row.yes, first, n), circuit(row.no, first, n)
            parts.append(f".ite {condition(row.condition, first)} ({yes}) ({no})")
        first += size(commands([row]))
    return " ;;\n  ".join([*parts, ".skip"])


def column(texts: Iterable[str]) -> str:
    """A list with one thing in each line."""
    rows = ",\n  ".join(texts)
    return f"[\n  {rows}]" if rows else "[]"


def members(proofs: Sequence[str]) -> str:
    """A proof for every member of a list, one by one."""
    rows = "".join(f"List.forall_mem_cons.2 ⟨{p},\n    " for p in proofs)
    return f"{rows}List.forall_mem_nil _{'⟩' * len(proofs)}"


# What is written


def written(e: Expression, names: Mapping[str, Value]) -> Expression:
    """The expression with numbers in the place of their names, and with all ranges written out."""
    return _flat(settled(e, names))


def _flat(e: Expression) -> Expression:
    """Without parentheses that change nothing: ``(a ∧ b) ∧ c`` is ``a ∧ b ∧ c``. And ``a = b = c`` is ``a = b ∧ b = c``."""
    if isinstance(e, Unary):
        return Unary(e.sign, _flat(e.of))
    if not isinstance(e, Binary):
        return e
    parts = [_flat(p) for p in e.parts]
    if e.sign in COMPARED and len(parts) > 2:
        return Binary("∧", tuple(Binary(e.sign, two) for two in pairwise(parts)))
    if isinstance(first := parts[0], Binary) and first.sign == e.sign and e.sign not in COMPARED:
        parts[:1] = first.parts
    return Binary(e.sign, tuple(parts))


# The same in Lean


class _Tree:
    """The parts of an expression as parts in Lean. `side` has the names of one side of the first line."""

    def __init__(self, side: Mapping[str, Value]) -> None:
        self.side, self.names = side, list(side)

    def place(self, e: Expression) -> str:
        if isinstance(e, Index):
            assert isinstance(e.at, Number)
            i, of = e.at.value, self.side.get(e.of.text)
            if isinstance(e.then, Number):  # row after row
                i = i * (of.columns if isinstance(of, Bits) else 0) + e.then.value
            return f".part {self.names.index(e.of.text)} {i}"
        assert isinstance(e, Name)
        return f".all {self.names.index(e.text)}"

    def bit(self, e: Expression) -> str:
        if isinstance(e, Number):
            return f"(.const {'true' if e.value else 'false'})"
        if isinstance(e, Unary):
            return f"(.not {self.bit(e.of)})"
        if isinstance(e, Binary):
            return _joined(e.sign, map(self.bit, e.parts))
        return f"(.is ({self.place(e)}))"

    def term(self, e: Expression) -> str:
        if isinstance(e, Number):
            return ".one"
        if isinstance(e, Unary):
            return f"(.neg {self.term(e.of)})"
        if isinstance(e, Binary) and e.sign == "^":
            return f"(.sign {self.bit(e.parts[1])})"
        if isinstance(e, Binary):
            return _joined(e.sign, map(self.term, e.parts))
        assert isinstance(e, Apply)
        head, number = (
            (e.head, "none") if isinstance(e.head, Name) else (e.head.of, f"(some {e.head.at})")
        )
        if head.text in BARS or number != "none":
            (block,) = e.arguments
            where = self.names.index(str(block))
            if head.text == "S":
                return f"(.check {number[6:-1]} {where})"
            return f"(.{BARS[head.text]} {number} {where})"
        letters, places = (f".{p}" for p in head.text), map(self.place, e.arguments)
        return f"(.on [{', '.join(letters)}] [{', '.join(places)}])"


def _joined(sign: str, parts: Sequence[str] | map[str]) -> str:
    return reduce(lambda a, b: f"(.{JOINED[sign]} {a} {b})", parts)


def _registers(names: Mapping[str, Value]) -> dict[str, Qubits | Bits]:
    """The names without the numbers."""
    return {n: v for n, v in names.items() if isinstance(v, (Qubits, Bits))}


def _ports(names: Mapping[str, Value], codes: Sequence[Sheet]) -> str:
    """The names of one side, with their qubits or bits."""
    out = []
    for name, value in _registers(names).items():
        if isinstance(value, Bits):
            parts = f"bits := [{', '.join(condition(b, None) for b in value)}]"
            parts += f", columns := {value.columns}" * bool(value.columns)
        else:
            parts = f"qubits := [{', '.join(map(str, value))}]"
        if isinstance(value, Block):
            (k,) = [k for k, c in enumerate(codes, 1) if c is value.code]
            parts += f", code := some code{k}"
        if isinstance(value, Block) and value.signs:
            bits = f".bits {[*_registers(names)].index(value.signs)}" if value.bits else ".any"
            parts += f", signs := {bits}"
        out.append(f"{{ name := {quoted(name)}, {parts} }}")
    return ",\n    ".join(out)


def signs(made: Meaning) -> list[str]:
    """What the types say about checks that have a sign: ``(−1)^s[i]·S[i](q)`` for all of them."""
    names = [*_registers(made.outputs)]
    return [
        f"(.mul (.sign (.is (.part {names.index(b.signs)} {i}))) (.check {i} {p}))"
        for p, b in enumerate(_registers(made.outputs).values())
        if isinstance(b, Block)
        for i in range(len(b.bits))
    ]


def named(made: Meaning) -> tuple[list[str], list[str]]:
    """The names of both sides as people get them with the circuit: ``q : Five[s] = 0, 1, 2, 3, 4``."""
    got = _compiled.compiled("", made, "")

    def side(names: Mapping[str, Value], own: Mapping[str, Sequence[object]]) -> list[str]:
        rows = []
        for name, value in _registers(names).items():
            kind = ""
            if isinstance(value, Block):
                kind = f" : {value.code.name}" + f"[{value.signs}]" * bool(value.signs)
            elif isinstance(value, Bits) and value.columns:
                kind = f" ({value.columns} columns)"
            rows.append(f"{name}{kind} = {', '.join(map(str, own[name]))}")
        return rows

    ins, outs = {**got.inputs, **got.told}, {**got.qubits, **got.bits}
    return side(made.inputs, ins), side(made.outputs, outs)


def words(row: Iterable[Word], n: int) -> str:
    return f"[{f',{chr(10)}    '.join(word(p, n) for p in row)}]"


def rows(code: Sheet) -> str:
    """The operators of a code, multiplied out. This is the same text in the proof of the code and in the proof of a
    program that uses it. In the first one, Lean compares it with what is written.
    """
    some = {"S": code.checks, "X": code.X, "Z": code.Z}
    parts = [f"  {key} := {words(row, code.n)}" for key, row in some.items()]
    return "\n".join(["Rows where", f"  name := {quoted(code.name)}", f"  k := {code.n}", *parts])


def codes(made: Meaning) -> list[str]:
    """The operators of the codes that a program uses."""
    out = []
    for k, (name, code) in enumerate(made.codes.items(), 1):
        out += ["", f"/-- {name} -/", f"def code{k} : {rows(code.sheet)}"]
    return out


SAME = "rows.right (by decide +kernel)"
"""Two lists of operators are the same: Lean compares numbers."""


class _Numbered(_Tree):
    """In a code, qubits have only numbers: ``XZZXI`` or ``X[3]``."""

    def __init__(self) -> None:
        super().__init__({"": Qubits()})

    def term(self, e: Expression) -> str:
        if isinstance(e, (Name, Index)):
            letters, at = (
                (e.of.text, f".part 0 {e.at}") if isinstance(e, Index) else (e.text, ".all 0")
            )
            return f"(.on [{', '.join(f'.{p}' for p in letters)}] [{at}])"
        return super().term(e)


def _multiplied(c: Sheet, what: str, given: str, why: str) -> list[str]:
    """The operators of a code once more, multiplied out, and the code itself."""
    return [
        "",
        f"/-- {what} multiplied out, for programs that use the code. -/",
        f"def rows : {rows(c)}",
        f"theorem rows_right : {given} = rows.words := {why}",
        "",
        "/-- The code with these operators -/",
        f"def code : Code {c.n} {c.k} := (Sheet.of ({given}) {c.k} {list(c.free)}).code",
    ]


def inside(c: Sheet, title: str) -> list[str]:
    """A code that is made of two others, ``Outer`` and ``Inner``, which stand before it."""
    what = f"The checks, X̄ and Z̄ of {title},"
    return _multiplied(c, what, "Outer.rows.over Inner.rows", SAME)


def code(c: Sheet, values: tuple[str, str] | None = None) -> list[str]:
    """A code as it is written.

    If its checks are the rows of the matrices ``rowsX`` and ``rowsZ``, then `values` are the theorems with the values of
    these two.
    """
    out, numbered = (
        [
            "",
            "/-- The operators, part by part as they are written. -/",
            "def listed : Listed where",
        ],
        _Numbered(),
    )
    as_written = c.written if values is None else ((), *c.written[1:])
    for key, row in zip("SXZ", as_written):
        out.append(f"  {key} := [{f',{chr(10)}    '.join(map(numbered.term, row))}]")
    texts = ",\n  ".join(f"[{', '.join(quoted(str(e)) for e in row)}]" for row in as_written)
    given, why = f"listed.words {c.n}", SAME
    if values:
        given = f"listed.withRows rowsX rowsZ {c.n}"
        why = f"Listed.withRows_eq {' '.join(values)} ({SAME})"
    return [
        *out,
        "",
        "-- Lean prints them.",
        f"#guard listed.says {c.n} = [\n  {texts}]",
        *_multiplied(c, "The same", given, why),
    ]


def statement(made: Meaning, flows: Sequence[Flow], every: bool = False) -> list[str]:
    """The program and its specification. With `every` there is a circuit for every number k."""
    sheets = [c.sheet for c in made.codes.values()]
    results, bits = _compiled.names(made), f" {made.known}" * bool(made.known)
    sides = made.inputs, made.outputs
    trees = [_Tree(_registers(side)) for side in sides]
    rows = [(written(f.before, sides[0]), written(f.after, sides[1])) for f in flows]
    given, applied = (" (k : ℕ)", "circuit k") if every else ("", "circuit")
    out = [
        "",
        "/-- The circuit, and what its names are. -/",
        f"def program{given} : Program {len(made.qubits)} where",
        f"  circuit := {applied}",
        f"  inputs := [{_ports(sides[0], sheets)}]",
        f"  outputs := [{_ports(sides[1], sheets)}]",
        *[f"  known := {made.known}"] * bool(made.known),
        "",
        "-- The specification, part by part as it is written.",
    ]
    for k, (before, after) in enumerate(rows, 1):
        first, last = trees[0].term(before), trees[1].term(after)
        out.append(f"def line{k} : Term × Term := ({first}, {last})")
    ins, outs = (f"[{', '.join(map(quoted, side))}]" for side in named(made))
    lines = ", ".join(f"line{k}" for k in range(1, len(rows) + 1))
    every_name = ", ".join(f"({i}, {quoted(name)})" for i, name in results.items())
    some = "(program 0)" if every else "program"
    out += [
        f"def spec : List (Term × Term) := [{lines}]",
        "",
        "-- Lean prints them. These are the names that people get, and the specification that they read.",
        f"#guard {some}.names [{every_name}] {ins} {outs}{bits}",
        f"#guard {some}.says spec = {column(quoted(str(Flow(*row))) for row in rows)}",
    ]
    return out
