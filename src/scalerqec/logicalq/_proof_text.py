"""Reads the text of a proof that Lean checks: ``proof.lean``.

This is the only way from the text for Lean to what people see. Each class here is one thing that can stand in such a
text, and `file` describes how it is written, sign by sign. Everything else is refused, and what was read gives the same
text again. Nothing here knows how the text was made, and nothing is checked here: this is `scalerqec.logicalq._check`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cache, partial
from typing import Any, TypeAlias

from ..language.forms import Form, Unread, form, leaf, many, one_of, row, with_same

PIECE = 100
"""A circuit with so many lines, or more, comes in pieces of this length."""
GROUP = 64
"""So many lines of a specification go through a circuit together."""
KERNEL = "(by decide +kernel)"


# What is in a text


@dataclass(frozen=True)
class Op:
    """``⟨a, x, z⟩``: i^a, X on the qubits in x, and Z on those in z."""

    a: int
    x: int
    z: int


@dataclass(frozen=True)
class Sum:
    """The sum of these results. The digit i is for the result i, counted from the first one."""

    of: int


@dataclass(frozen=True)
class Back:
    """One result, counted from the last one."""

    k: int


@dataclass(frozen=True)
class Negated:
    of: Cond


@dataclass(frozen=True)
class And:
    a: Cond
    b: Cond


@dataclass(frozen=True)
class Or:
    a: Cond
    b: Cond


@dataclass(frozen=True)
class Xor:
    a: Cond
    b: Cond


Cond: TypeAlias = Sum | Back | Negated | And | Or | Xor


@dataclass(frozen=True)
class Anything:
    """Nothing has to hold."""


@dataclass(frozen=True)
class Is:
    """The operator, with the sum of these results as its sign."""

    op: Op
    sign: int


@dataclass(frozen=True)
class Cases:
    """`yes` if the sum is 1, else `no`."""

    of: int
    yes: Assertion
    no: Assertion


@dataclass(frozen=True)
class Fail:
    """Nothing can hold here. No right proof has it."""


Assertion: TypeAlias = Anything | Fail | Is | Cases


# Commands


@dataclass(frozen=True)
class Gate:
    name: str
    qubits: tuple[int, ...]


@dataclass(frozen=True)
class Init:
    q: int


@dataclass(frozen=True)
class Meas:
    op: Op


@dataclass(frozen=True)
class Pauli:
    op: Op


@dataclass(frozen=True)
class Fix:
    """The operator, if the condition is true."""

    on: Cond
    op: Op


@dataclass(frozen=True)
class Either:
    """A decision in one line."""

    on: Cond
    yes: tuple[Command, ...]
    no: tuple[Command, ...]


@dataclass(frozen=True)
class Abort:
    pass


Command: TypeAlias = Gate | Init | Meas | Pauli | Fix | Either | Abort


@dataclass(frozen=True)
class Fork:
    """A decision whose branches have lines of their own."""

    on: Cond
    yes: tuple[Item, ...]
    no: tuple[Item, ...]


Item: TypeAlias = tuple[Command, ...] | Fork


# Lines of a derivation


@dataclass(frozen=True)
class HInit:
    before: Assertion
    q: int


@dataclass(frozen=True)
class HMeas:
    before: Assertion
    op: Op


@dataclass(frozen=True)
class HPauli:
    before: Assertion
    on: Cond
    op: Op


@dataclass(frozen=True)
class HGate:
    before: Assertion
    gates: tuple[Command, ...]


@dataclass(frozen=True)
class HAbort:
    before: Assertion


@dataclass(frozen=True)
class HSkip:
    """A line without commands."""

    before: Assertion


@dataclass(frozen=True)
class HSeq:
    """Several commands in one line."""

    before: Assertion
    commands: tuple[Command, ...]


@dataclass(frozen=True)
class HIf:
    before: Assertion
    on: Cond
    yes: tuple[Step, ...]
    no: tuple[Step, ...]


Rule: TypeAlias = HInit | HMeas | HPauli | HGate | HAbort | HSkip | HSeq | HIf


@dataclass(frozen=True)
class Step:
    """One line. `note` is the comment above it: the assertion and the command, as people read them."""

    note: str
    rule: Rule


@dataclass(frozen=True)
class Lines:
    """A derivation with a name."""

    name: str
    steps: tuple[Step, ...]


# Proofs of a flow


@dataclass(frozen=True)
class HLines:
    """H-weaken: `start` is A times the checks `used` of the input. From there, the lines with this name lead to B."""

    name: str
    start: Op
    used: int


@dataclass(frozen=True)
class HShort:
    """The same without lines: Lean goes through the circuit by itself."""

    start: Op
    used: int


@dataclass(frozen=True)
class HNever:
    """These results never happen, by a theorem from before."""

    by: str


@dataclass(frozen=True)
class HCases:
    """One proof if the sum is 1, and one if it is 0."""

    of: int
    yes: Tree
    no: Tree


Tree: TypeAlias = HLines | HShort | HNever | HCases


@dataclass(frozen=True)
class Certain:
    """This sum of results always has this value, if all sums in `when` have theirs."""

    about: str
    name: str
    when: tuple[Known, ...]
    value: bool
    of: int
    proof: Tree


@dataclass(frozen=True)
class Known:
    of: int
    value: bool


@dataclass(frozen=True)
class Line:
    """The two sides of a line of the specification."""

    before: int
    after: int


@dataclass(frozen=True)
class Check:
    """A check of a block that is returned: 1 ↦ this."""

    after: Assertion


@dataclass(frozen=True)
class Signed:
    """A check of a block such as ``q : Five[s]``: 1 ↦ this, which is ``(−1)^s[i]·S[i](q)``."""

    after: Term


@dataclass(frozen=True)
class Flow:
    says: str
    name: str
    ends: Line | Check | Signed
    proof: Tree


# The program and its specification


@dataclass(frozen=True)
class Part:
    """One qubit or bit: the port `of`, and the number in it."""

    of: int
    at: int


@dataclass(frozen=True)
class All:
    of: int


Place: TypeAlias = Part | All


@dataclass(frozen=True)
class Const:
    value: bool


@dataclass(frozen=True)
class Bit:
    of: Place


@dataclass(frozen=True)
class Two:
    """Two parts with a sign between them, such as ``mul`` or ``xor``."""

    sign: str
    a: Term
    b: Term


@dataclass(frozen=True)
class No:
    of: Term


@dataclass(frozen=True)
class One:
    pass


@dataclass(frozen=True)
class Minus:
    of: Term


@dataclass(frozen=True)
class Sign:
    """−1 if the condition is true, else 1."""

    on: Term


@dataclass(frozen=True)
class Letters:
    letters: tuple[str, ...]
    places: tuple[Place, ...]


@dataclass(frozen=True)
class Bar:
    """``X̄ⱼ(port)``. `number` is None if there is only one logical qubit."""

    letter: str
    number: int | None
    port: int


@dataclass(frozen=True)
class CheckOf:
    number: int
    port: int


Term: TypeAlias = (
    Const | Bit | Two | No | One | Minus | Sign | Letters | Bar | CheckOf
)  # conditions and operators


@dataclass(frozen=True)
class Qubits:
    """A name of the first line, with its qubits. `code` is the number of its code, or None. `signs` says what the values of
    the checks are: "" if they are 1, ``any`` if nothing is said, or the port of the bits.
    """

    name: str
    qubits: tuple[int, ...]
    code: int | None
    signs: int | str = ""


@dataclass(frozen=True)
class Bits:
    """Some bits. In a table with so many `columns`, row after row stands here."""

    name: str
    bits: tuple[Cond, ...]
    columns: int = 0


Port: TypeAlias = Qubits | Bits


@dataclass(frozen=True)
class CodeRows:
    """The operators of a code that the program uses."""

    about: str
    number: int
    name: str
    k: int
    S: tuple[Op, ...]
    X: tuple[Op, ...]
    Z: tuple[Op, ...]


@dataclass(frozen=True)
class SpecLine:
    number: int
    before: Term
    after: Term


@dataclass(frozen=True)
class Result:
    """The name of a result."""

    number: int
    name: str


@dataclass(frozen=True)
class Statement:
    """The program and its specification. `known` is the number of bits that go in."""

    title: str
    codes: tuple[CodeRows, ...]
    results: tuple[Result, ...]
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]
    lines: tuple[SpecLine, ...]
    spec: tuple[str, ...]
    ins: tuple[str, ...]
    outs: tuple[str, ...]
    says: tuple[str, ...]
    wanted: tuple[Op, ...]
    products: tuple[int, ...]
    known: int = field(default=0, kw_only=True)


@dataclass(frozen=True)
class CircuitProof(Statement):
    """What stands in every text for a program with given numbers. If bits go in, then `start` are the checks with a sign,
    which are measured before the circuit. `free` is the number of all other bits.
    """

    circuit: tuple[Item, ...]
    reads: tuple[str, ...]
    given: tuple[Op, ...]
    start: tuple[Op, ...] = field(default=(), kw_only=True)
    free: int = field(default=0, kw_only=True)


@dataclass(frozen=True)
class ProgramProof(CircuitProof):
    """The whole text, if every line of the specification has a theorem of its own."""

    theorems: tuple[Lines | Certain | Flow, ...]
    checks: tuple[str, ...]
    signs: tuple[str, ...]
    flows: tuple[str, ...]


@dataclass(frozen=True)
class SharedLine:
    """What is before the circuit, what is after it, and the sum of results for its sign."""

    before: Op
    after: Op
    sign: int


@dataclass(frozen=True)
class SharedProof(CircuitProof):
    """The whole text, if many lines go through the circuit together. `plan` is the circuit again, and `first` and `last` are
    the first qubits of the blocks. `rows` are first the checks of the result, and then the lines of the specification, and
    `used` are the checks of the input for each of them.
    """

    plan: tuple[Item, ...]
    first: tuple[int | None, ...]
    last: tuple[int | None, ...]
    rows: tuple[SharedLine, ...]
    used: tuple[int, ...]


@dataclass(frozen=True)
class Turn:
    """H-rec: the proof of the flow number `k`. `base` are the lines for 0, and the others are one turn: `first`, and then a
    decision with `more` and the program itself on one side, and `rest` on the other one.
    """

    k: int
    base: tuple[Step, ...]
    first: tuple[Step, ...]
    note: str
    middle: Assertion
    on: Cond
    more: tuple[Step, ...]
    rest: tuple[Step, ...]
    says: str
    before: Op
    after: Assertion


@dataclass(frozen=True)
class RecursiveProof(Statement):
    """The whole text for a program that calls itself. It is about every number."""

    zero: tuple[Item, ...]
    first: tuple[Item, ...]
    on: Cond
    more: tuple[Item, ...]
    rest: tuple[Item, ...]
    theorems: tuple[Turn, ...]
    checks: tuple[int, ...]
    flows: tuple[int, ...]


Proof: TypeAlias = ProgramProof | SharedProof | RecursiveProof


def size(c: Command | Item | tuple[Item, ...]) -> int:
    """How many results it has."""
    if isinstance(c, tuple):
        return sum(map(size, c))
    if isinstance(c, (Either, Fork)):
        return max(size(c.yes), size(c.no))
    return int(isinstance(c, (Init, Meas)))


# How it is written

number = leaf("0|[1-9][0-9]*", int, str)
hexadecimal = leaf("0x[0-9a-f]+", lambda t: int(t, 16), hex)
_bits = leaf("0b[01]+", lambda t: int(t, 2), bin)
_bool = leaf("true|false", lambda t: t == "true", lambda v: str(v).lower())
_name = leaf("[a-z]+[0-9]+(?:_[a-z0-9]+)*", str, str)
quoted = leaf('"[^"\\\\\n]*"', lambda t: t[1:-1], lambda v: f'"{v}"')
_line = leaf("[^\n]*", str, str)
note = leaf("(?:(?! -/)[^\n])*", str, str)
_title = leaf("(?s:(?:(?! -/).)*)", str, str)
_letter = leaf("[.][XYZI]", lambda t: t[1:], lambda v: f".{v}")


def _parts(kinds: dict[type, tuple[str, dict[str, Form]]]) -> dict[type, Form]:
    return {kind: form(kind, template, **parts) for kind, (template, parts) in kinds.items()}


condition: Form = one_of(
    lambda: _parts(
        {
            Sum: ("(.sum ‹of›)", {"of": _bits}),
            Back: ("(.back ‹k›)", {"k": number}),
            Negated: ("(.not ‹of›)", {"of": condition}),
            And: ("(.and ‹a› ‹b›)", {"a": condition, "b": condition}),
            Or: ("(.or ‹a› ‹b›)", {"a": condition, "b": condition}),
            Xor: ("(.xor ‹a› ‹b›)", {"a": condition, "b": condition}),
        }
    )
)
_place = one_of(
    _parts(
        {
            Part: (".part ‹of› ‹at›", {"of": number, "at": number}),
            All: (".all ‹of›", {"of": number}),
        }
    )
)
operator: Form = one_of(
    lambda: _parts(
        {
            One: (".one", {}),
            Const: ("(.const ‹value›)", {"value": _bool}),
            Bit: ("(.is (‹of›))", {"of": _place}),
            No: ("(.not ‹of›)", {"of": operator}),
            Minus: ("(.neg ‹of›)", {"of": operator}),
            Sign: ("(.sign ‹on›)", {"on": operator}),
            Letters: (
                "(.on ‹letters› ‹places›)",
                {"letters": row(_letter), "places": row(_place)},
            ),
            Bar: (
                "(.‹letter›bar ‹number› ‹port›)",
                {"letter": _bar, "number": _some, "port": number},
            ),
            CheckOf: ("(.check ‹number› ‹port›)", {"number": number, "port": number}),
            Two: (
                "(.‹sign› ‹a› ‹b›)",
                {"sign": leaf("mul|and|or|xor|eq|ne", str, str), "a": operator, "b": operator},
            ),
        }
    )
)
_bar: Form = leaf("[xyz]", str, str)
_some: Form = leaf(
    "none|[(]some [0-9]+[)]",
    lambda t: None if t == "none" else int(t[6:-1]),
    lambda v: "none" if v is None else f"(some {v})",
)


def _gate(text: str) -> Gate:
    name, *qubits = text.split(" ")
    return Gate(name, tuple(map(int, qubits)))


def _body(command: Form, sign: str = ";;") -> Form:
    """Several commands in one line. With this end, no two of them look like a third one."""
    between = f" {sign} "

    def start(text: str, at: int) -> tuple[tuple[Command, ...], int]:
        found: list[Command] = []
        while not text.startswith(".skip", at):
            one, at = command.start(text, at)
            found.append(one)
            if not text.startswith(between, at):
                return tuple(found), at
            at += len(between)
        return tuple(found), at + 5

    def write(value: tuple[Command, ...]) -> str:
        if len(value) == 1:
            return command.write(value[0])
        return between.join([*map(command.write, value), ".skip"])

    return Form(start, write)


def _together(body: Form, sign: str = ";;") -> Form:
    """The same as one line of a circuit."""

    def start(text: str, at: int) -> tuple[Any, int]:
        if not text.startswith("(", at):
            return body.start(text, at)
        found, at = body.start(text, at + 1)
        if not text.startswith(")", at):
            raise Unread(at, ")")
        return found, at + 1

    def write(value: Any) -> str:
        text = body.write(value)
        return f"({text})" if f" {sign} " in text else text

    return Form(start, write)


def _pieces(name: str, kind: str, item: Form, sign: str) -> Form:
    """The definition of a circuit, behind its name. If it is long, then each piece of it is a function of what follows."""
    between, head = f" {sign}\n  ", f" (rest : {kind}) : {kind} :=\n  "
    whole = form(None, f" : {kind} :=\n  ‹of›", of=many(item, between, ".skip"))
    piece = form(None, f"{head}‹of›\ndef {name}", of=many(item, between, "rest"))

    def end(parts: int) -> str:
        return f" : {kind} := {' <| '.join(f'{name}{i}' for i in range(parts))} .skip"

    def start(text: str, at: int) -> tuple[tuple[Any, ...], int]:
        if text.startswith(" ", at):
            return whole.start(text, at)
        found, parts = [], 0
        while not text.startswith(" ", at):
            _, at = number.start(text, at)
            some, at = piece.start(text, at)
            found += some
            parts += 1
        _, at = form(None, "‹of›", of=leaf(re.escape(end(parts)), str, str)).start(text, at)
        return tuple(found), at

    def write(value: tuple[Any, ...]) -> str:
        if len(value) < PIECE:
            return whole.write(value)
        parts = [piece.write(value[i : i + PIECE]) for i in range(0, len(value), PIECE)]
        return "".join(f"{i}{part}" for i, part in enumerate(parts)) + end(len(parts))

    return Form(start, write)


def _split(tree: Form) -> Form:
    """``H_cases``, with its two proofs below it."""
    head = form(None, "H_cases ‹of›", of=_bits)
    space = leaf("\n *", str, str)

    def start(text: str, at: int) -> tuple[HCases, int]:
        of, at = head.start(text, at)
        both = []
        for _ in range(2):
            _, at = space.start(text, at)
            one, at = form(None, "(‹of›)", of=tree).start(text, at)
            both.append(one)
        return HCases(of, *both), at

    def write(value: HCases) -> str:
        yes, no = (tree.write(t).replace("\n", "\n  ") for t in (value.yes, value.no))
        return f"{head.write(value.of)}\n    ({yes})\n    ({no})"

    return Form(start, write, head.first)


@dataclass(frozen=True)
class Forms:
    """What depends on the number of qubits."""

    word: Form
    assertion: Form
    item: Form
    circuit: Form
    steps: Form
    tree: Form


@cache
def forms(n: int) -> Forms:
    word = form(
        Op, f"⟨‹a›, ‹x›#{n}, ‹z›#{n}⟩", a=leaf("[0-3]", int, str), x=hexadecimal, z=hexadecimal
    )
    assertion: Form = one_of(
        lambda: _parts(
            {
                Is: ("(.is ‹op› ‹sign›)", {"op": word, "sign": _bits}),
                Cases: (
                    "(.cases ‹of› ‹yes› ‹no›)",
                    {"of": _bits, "yes": assertion, "no": assertion},
                ),
                Anything: (".any", {}),
                Fail: (".fail", {}),
            }
        )
    )
    command: Form = one_of(
        lambda: {
            Gate: leaf(
                "[A-Z][A-Z_]*(?: [0-9]+)+", _gate, lambda g: " ".join([g.name, *map(str, g.qubits)])
            ),
            **_parts(
                {
                    Init: ("prepare ‹q›", {"q": number}),
                    Meas: (".meas ‹op›", {"op": word}),
                    Pauli: ("pauli ‹op›", {"op": word}),
                    Fix: ("fix ‹on› ‹op›", {"on": condition, "op": word}),
                    Either: (
                        ".ite ‹on› (‹yes›) (‹no›)",
                        {"on": condition, "yes": body, "no": body},
                    ),
                    Abort: (".abort", {}),
                }
            ),
        }
    )
    body = _body(command)
    item: Form = one_of(
        lambda: {
            Fork: form(Fork, ".ite ‹on› (‹yes›) (‹no›)", on=condition, yes=circuit, no=circuit),
            tuple: _together(body),
        }
    )
    circuit = many(item, " ;;\n  ", ".skip")
    A = {"before": assertion}
    rule: Form = one_of(
        lambda: _parts(
            {
                HInit: ("H_init ‹before› ‹q›", {**A, "q": number}),
                HMeas: ("H_meas ‹before› ‹op›", {**A, "op": word}),
                HPauli: ("H_pauli ‹before› ‹on› ‹op›", {**A, "on": condition, "op": word}),
                HGate: ("H_gate ‹before› (‹gates›)", {**A, "gates": body}),
                HAbort: ("H_abort ‹before›", A),
                HSkip: ("H_skip ‹before›", A),
                HSeq: ("H_seq ‹before› (‹commands›)", {**A, "commands": body}),
                HIf: (
                    "H_if ‹before› ‹on› (\n‹yes›) (\n‹no›)",
                    {**A, "on": condition, "yes": steps, "no": steps},
                ),
            }
        )
    )
    steps = many(form(Step, "  -- ‹note›\n  ‹rule› <|\n", note=_line, rule=rule), "", "  .done")
    tail = f"(A' := ‹start›) ‹used› {KERNEL} {KERNEL}"
    own = {"start": word, "used": _bits}
    tree: Form = one_of(
        lambda: {
            HCases: _split(tree),
            **_parts(
                {
                    HLines: (f"H_lines ‹name› {tail}", {"name": _name, **own}),
                    HShort: (f"H_short {tail}", own),
                    HNever: (f"H_never ‹by› {KERNEL} {KERNEL} {KERNEL}", {"by": _name}),
                }
            ),
        }
    )
    return Forms(word, assertion, item, circuit, steps, tree)


def members(name: Form) -> Form:
    """A proof for every member of a list."""
    between = "List.forall_mem_cons.2 ⟨"

    def start(text: str, at: int) -> tuple[tuple[Any, ...], int]:
        found = []
        while text.startswith(between, at):
            one, at = form(None, f"{between}‹of›,\n    ", of=name).start(text, at)
            found.append(one)
        _, at = form(None, "‹of›", of=leaf("List.forall_mem_nil _⟩*", str, str)).start(text, at)
        return tuple(found), at

    def write(value: tuple[Any, ...]) -> str:
        rows = "".join(f"{between}{name.write(v)},\n    " for v in value)
        return f"{rows}List.forall_mem_nil _{'⟩' * len(value)}"

    return Form(start, write)


def _ports() -> Form:
    code = leaf(
        "(?:, code := some code[0-9]+)?",
        lambda t: int(t.rpartition("code")[2]) if t else None,
        lambda v: "" if v is None else f", code := some code{v}",
    )
    signs = leaf(
        "(?:, signs := [.](?:any|bits [0-9]+))?",
        lambda t: "" if not t else "any" if t.endswith("any") else int(t.split()[-1]),
        lambda v: "" if v == "" else f", signs := .{'any' if v == 'any' else f'bits {v}'}",
    )
    columns = leaf(
        "(?:, columns := [1-9][0-9]*)?",
        lambda t: int(t.split()[-1]) if t else 0,
        lambda v: f", columns := {v}" if v else "",
    )
    return row(
        one_of(
            _parts(
                {
                    Qubits: (
                        "{ name := ‹name›, qubits := ‹qubits›‹code›‹signs› }",
                        {"name": quoted, "qubits": row(number), "code": code, "signs": signs},
                    ),
                    Bits: (
                        "{ name := ‹name›, bits := ‹bits›‹columns› }",
                        {"name": quoted, "bits": row(condition), "columns": columns},
                    ),
                }
            )
        ),
        ",\n    ",
    )


def _code() -> Form:
    """The operators of a code. It has its own number of qubits."""

    @cache
    def of(k: int) -> Form:
        ops = row(forms(k).word, ",\n    ")
        return form(
            CodeRows,
            "\n/-- ‹about› -/\ndef code‹number› : Rows where\n  name := ‹name›\n  k := ‹k›\n"
            "  S := ‹S›\n  X := ‹X›\n  Z := ‹Z›",
            about=note, number=number, name=quoted, k=number, S=ops, X=ops, Z=ops,
        )  # fmt: skip

    def start(text: str, at: int) -> tuple[Any, int]:
        found = re.compile("\n  k := ([0-9]+)\n").search(text, at)
        return of(int(found[1]) if found else 0).start(text, at)

    return Form(start, lambda value: of(value.k).write(value))


def _column(of: Form) -> Form:
    """A list with one thing in each line."""
    inside = many(of, ",\n  ")

    def start(text: str, at: int) -> tuple[tuple[Any, ...], int]:
        if text.startswith("[]", at):
            return (), at + 2
        return form(None, "[\n  ‹of›]", of=inside).start(text, at)

    return Form(start, lambda v: f"[\n  {inside.write(v)}]" if v else "[]", "[")


_STATEMENT = """\
/-- The circuit, and what its names are. -/
def program#k : Program #n where
  circuit := #circuit
  inputs := ‹inputs›
  outputs := ‹outputs›#field

-- The specification, part by part as it is written.
‹lines› : List (Term × Term) := ‹spec›

-- Lean prints them. These are the names that people get, and the specification that they read.
#guard #program.names ‹results› ‹ins› ‹outs›#bits
#guard #program.says spec = ‹says›
"""
_PROGRAM = f"""\
/-! ‹title› -/
‹codes›‹circuit›

-- This circuit is the one that people get.
#guard circuit.reads ‹results› ‹reads›#bits

{_STATEMENT}
/-- Checks of the blocks at the beginning. All others are products of these. -/
def given : List (Word #n) := ‹given›
"""
_ONE_BY_ONE = f"""\
import LogicalQ.Block
import LogicalQ.Text
set_option maxRecDepth 100000
namespace LogicalQ.Checked
open Circuit
{_PROGRAM}#start\
‹theorems› All others are products of these. -/
def wanted : List (Word #n) := ‹wanted›

/-- **The program meets its specification.** -/
theorem meets : program.Meets spec :=
  Program.#meets(S := given) (W := wanted) (products := ‹products›) #right(by decide +kernel) (by decide +kernel)
    (‹checks›)
    (‹flows›)
    (‹signs›)

#print axioms meets
end LogicalQ.Checked
"""
_START = """
/-- The checks at the beginning that have a sign -/
def start : List (Word #n) := ‹start›
/-- These are measured first. For what goes in, this changes nothing. -/
def whole : Circuit #n := measured start circuit
theorem whole_right : program.whole = whole := congrArg (measured · circuit) (by decide +kernel)
"""
_SHARED = f"""\
import LogicalQ.Many
import LogicalQ.Text
set_option maxRecDepth 100000
namespace LogicalQ.Checked
open Circuit
open scoped LogicalQ.Many
{_PROGRAM}
/-- Checks of the blocks at the end. All others are products of these. -/
def wanted : List (Word #n) := ‹wanted›

/-- The circuit again, with a list of qubits beside every operator -/
def plan‹plan›

/-- The first qubit of each block that goes in, if the others follow it, and the same for those that come out -/
def first : List (Option ℕ) := ‹first›
def last : List (Option ℕ) := ‹last›
/-- What is before the circuit, what is after it, and the results that change the sign: first the checks of the blocks at the
end, and then the specification -/
def lines : List (Many.Line #n) := ‹rows›
/-- Which checks of the input are used for each line -/
def used : List ℕ := ‹used›
/-- Every check of the blocks at the end, as a product of those in `wanted` -/
def products : List ℕ := ‹products›

theorem same : Many.same_as plan.circuit program.whole = true := by decide +kernel
"""
_GOALS = "(program.inputs.zip first) (program.outputs.zip last) given wanted spec"
_RECURSIVE = f"""\
import LogicalQ.Loop
import LogicalQ.Block
import LogicalQ.Text
set_option maxRecDepth 100000
namespace LogicalQ.Checked
open Circuit
/-! ‹title› -/
‹codes› : ℕ → Circuit #n
  | 0 => ‹zero›
  | k + 1 => (‹first›) ;;
  .ite ‹on› ((‹more›) ;; circuit k) (‹rest›)

{_STATEMENT}
def given : List (Word #n) := []
‹theorems› All others are products of these. -/
def wanted : List (Word #n) := ‹wanted›

/-- **The program meets its specification.** -/
theorem meets (k : ℕ) : (program k).Meets spec :=
  Program.meets (S := given) (W := wanted) (products := ‹products›) (List.nil_sublist _) (by decide +kernel : unsigned (program 0).outputs = _)
    (‹checks›)
    (‹flows›)
    (List.forall_mem_nil _)

#print axioms meets
end LogicalQ.Checked
"""
_TURN = """
def base‹k› : Derivation #n :=
‹base›
def turn‹k› : Turn #n where
  first :=
‹first›
  -- ‹note›
  middle := ‹middle›
  e := ‹on›
  more :=
‹more›
  rest :=
‹rest›
theorem same‹k› : ∀ k, circuit k = Turn.again base‹k›.circuit turn‹k› k
  | 0 => rfl
  | k + 1 => by rw [circuit, same‹k› k]; rfl
/-- ‹says› -/
theorem flow‹k› (k : ℕ) : Meets (circuit k) ‹before› ‹after› := by
  rw [same‹k›]
  exact H_rec _ _ _ _ rfl (by decide +kernel) (by decide +kernel) (by decide +kernel) k
"""
_EVERY = """\
(flow‹k› k).every (p := program k) (f := line‹k›) (by decide +kernel : (program 0).before line‹k› = _)
      (by decide +kernel : (line‹k›.2.cond (program 0).outputs).own 0 = true) (by decide +kernel :
        (line‹k›.2.word (program 0).outputs).sg ((line‹k›.2.cond (program 0).outputs).at []) = _)"""


def _statement(n: int, every: bool = False, bits: int | None = None) -> dict[str, str]:
    """What stands in the places with a number sign. With `every`, it is about all numbers k. If bits go in, then `bits` of them
    are the sign of no check.
    """
    few = {"#k": " (k : ℕ)", "#circuit": "circuit k", "#program": "(program 0)"}
    one = {"#k": "", "#circuit": "circuit", "#program": "program"}
    none = {"#field": "", "#bits": "", "#start": "", "#meets": "meets ", "#right": "", "#free": ""}
    some = {
        "#field": "\n  known := ‹known›",
        "#bits": " ‹known›",
        "#start": _START,
        "#meets": f"meets_whole (k := {bits}) ",
        "#right": f"whole_right {KERNEL} {KERNEL} ",
        "#free": f" {bits}" * bool(bits),
    }
    return {**(few if every else one), **(none if bits is None else some), "#n": str(n)}


def _filled(template: str, some: dict[str, str]) -> str:
    for sign, text in some.items():
        template = template.replace(sign, text)
    return template


def _specification() -> dict[str, Form]:
    """The parts of `_STATEMENT`."""
    line = "def line‹number› : Term × Term := (‹before›, ‹after›)"
    result = form(Result, "(‹number›, ‹name›)", number=number, name=quoted)
    return {
        "title": _title,
        "codes": many(_code(), "\n", "\ndef circuit"),
        "inputs": _ports(),
        "outputs": _ports(),
        "lines": many(
            form(SpecLine, line, number=number, before=operator, after=operator), "\n", "def spec"
        ),
        "spec": row(_name),
        "results": row(result),
        "ins": row(quoted),
        "outs": row(quoted),
        "says": _column(quoted),
        "products": row(number),
    }


_LAST = "\n/-- Checks of the blocks at the end."


@cache
def every(n: int) -> Form:
    """The form of the text for a program on n qubits that calls itself: one proof for every number."""
    f = forms(n)
    each, lines = (
        _column(f.word),
        {"base": f.steps, "first": f.steps, "more": f.steps, "rest": f.steps},
    )
    turn = form(
        Turn, _TURN.replace("#n", str(n)), k=number, note=_line, middle=f.assertion, on=condition,
        says=note, before=f.word, after=f.assertion, **lines,
    )  # fmt: skip
    checks = form(None, "(flow‹k› k).free", k=number)
    return form(
        RecursiveProof,
        _filled(_RECURSIVE, _statement(n, every=True)),
        **_specification(),
        zero=f.circuit,
        first=f.circuit,
        on=condition,
        more=f.circuit,
        rest=f.circuit,
        theorems=many(turn, "", _LAST),
        wanted=each,
        checks=members(checks),
        flows=members(form(None, _EVERY, k=number)),
    )


def _circuit(n: int) -> dict[str, Form]:
    """The parts of `_PROGRAM`."""
    return {
        **_specification(),
        "known": leaf("[1-9][0-9]*", int, str),
        "start": _column(forms(n).word),
        "circuit": _pieces("circuit", f"Circuit {n}", forms(n).item, ";;"),
        "reads": _column(quoted),
        "given": _column(forms(n).word),
    }


@cache
def file(n: int, bits: int | None = None) -> Form:
    """The form of the text for a program on n qubits, if every line of the specification has a theorem of its own. If bits
    go in, then `bits` of them are the sign of no check.
    """
    f, own = forms(n), _statement(n, bits=bits)
    circuit, free = "circuit" if bits is None else "whole", own["#free"]
    each = _column(f.word)
    sides = "(program.before line‹before›) (program.after line‹after›)"
    ends = one_of(
        _parts(
            {
                Line: (sides, {"before": number, "after": number}),
                Signed: (".one (program.after (.one, ‹after›))", {"after": operator}),
                Check: (".one ‹after›", {"after": f.assertion}),
            }
        )
    )
    known = form(Known, "(‹of›, ‹value›)", of=_bits, value=_bool)
    of = {"name": _name, "proof": f.tree}
    theorems = one_of(
        _parts(
            {
                Lines: (
                    f"\ndef ‹name› : Derivation {n} :=\n‹steps›\n",
                    {"name": _name, "steps": f.steps},
                ),
                Certain: (
                    "\n/-- Certain: ‹about› -/\ntheorem ‹name› :\n"
                    f"    OnIf given {circuit} ‹when› (Word.one.sg ‹value›) (.is .one ‹of›){free} :=\n  ‹proof›\n",
                    {"about": note, "when": row(known), "value": _bool, "of": _bits, **of},
                ),
                Flow: (
                    f"\n/-- ‹says› -/\ntheorem ‹name› : On given {circuit} ‹ends›{free} :=\n  .all <| ‹proof›\n",
                    {"says": note, "ends": ends, **of},
                ),
            }
        )
    )
    names = members(_name)
    return form(
        partial(ProgramProof, free=bits or 0),
        _filled(_ONE_BY_ONE, own),
        **_circuit(n),
        wanted=each,
        theorems=many(theorems, "", _LAST),
        checks=names,
        signs=names,
        flows=names,
    )


def _plan(n: int) -> Form:
    """A circuit as `Many.lean` needs it: beside every operator stand its qubits."""

    def places(p: Op) -> str:
        signs = (str(bool(p.a & k)).lower() for k in (1, 2))
        qubits = ([q for q in range(v.bit_length()) if v >> q & 1] for v in (p.x, p.z))
        return f" ⟨{', '.join([*signs, *map(str, qubits)])}⟩"

    op = with_same(forms(n).word, places)
    gate = leaf(
        "[.]one [.][A-Z_]+ [0-9]+|[.]two [.][A-Z_]+ [0-9]+ [0-9]+",
        lambda t: _gate(t[6:]),
        lambda g: " ".join([f".{'two' if g.qubits[1:] else 'one'} .{g.name}", *map(str, g.qubits)]),
    )
    command = one_of(
        {
            Gate: form(None, ".step (‹of›)", of=gate),
            **_parts(
                {
                    Init: (".step (.prepare ‹q›)", {"q": number}),
                    Meas: (".step (.meas ‹op›)", {"op": op}),
                    Pauli: (".step (.pauli ‹op›)", {"op": op}),
                    Fix: (".step (.fix ‹on› ‹op›)", {"on": condition, "op": op}),
                }
            ),
        }
    )
    shots = form(lambda on: Fork(on, ((Abort(),),), ()), ".step (.discard ‹on›)", on=condition)
    item = one_of({Fork: shots, tuple: _together(_body(command, ";>"), ";>")})
    return _pieces("plan", f"Many.Plan {n}", item, ";>")


@cache
def shared(n: int, bits: int | None = None) -> Form:
    """The form of the text for a program on n qubits, if many lines go through the circuit together."""
    word = forms(n).word
    line = form(
        SharedLine, "⟨‹before›, ‹after›, ‹sign›⟩", before=word, after=word, sign=hexadecimal
    )
    place = leaf("none|some [0-9]+", lambda t: None if t == "none" else int(t[5:]),
                 lambda v: "none" if v is None else f"some {v}")  # fmt: skip

    def last(p: SharedProof) -> str:
        """The theorems, which say nothing new."""
        few, begin = n.bit_length(), bits or 0
        results, free = begin + size(p.plan), f" {begin}" * bool(begin)
        out, all_ = [], "Many.none_yet"
        for k in range(-(-len(p.rows) // GROUP)):
            some = f"{GROUP * k + 1} to {min(GROUP * (k + 1), len(p.rows))}"
            out += [f"/-- The lines {some} go backwards through the circuit, all at once. -/"]
            out += [
                f"theorem part{k} : Many.check plan {results} (Many.part {k} lines){free} = true := by decide +kernel"
            ]
            all_ = f"(Many.one_more {all_} part{k})"
        return "\n".join(
            [
                f"theorem agree : Many.agree (Many.goals {few} program {_GOALS}) used lines = true := by",
                "  decide +kernel",
                *out,
                "",
                "/-- **The program meets its specification.** -/",
                "theorem meets : program.Meets spec :=",
                f"  Many.program (S := given) (W := wanted) (products := products) {few} rfl",
                "    first last (Nat.le_of_ble_eq_true rfl) (Nat.le_of_ble_eq_true rfl)",
                f"    {' '.join([KERNEL] * 4)} same agree {results} {len(out) // 2} {KERNEL} {all_}",
                "",
                "#print axioms meets",
                "end LogicalQ.Checked",
                "",
            ]
        )

    parts = {**_circuit(n), "products": row(hexadecimal)}
    said = form(
        partial(SharedProof, free=bits or 0), _filled(_SHARED, _statement(n, bits=bits)), **parts, wanted=_column(word), plan=_plan(n),
        first=row(place), last=row(place), rows=_column(line), used=row(hexadecimal),
    )  # fmt: skip
    return with_same(said, last)


def read(text: str) -> Proof:
    """What a text for Lean says about a program.

    Raises:
        Unread: If there is anything else in it.
    """
    return form_of(text).read(text)


def form_of(text: str) -> Form:
    """The form that this text has to have."""
    found = re.search(r"^def circuit : (ℕ → )?Circuit ([0-9]+)( :=.*)?$", text, re.MULTILINE)
    if not found:
        raise Unread(0, "def circuit")
    n, together = int(found[2]), text.startswith(_SHARED.partition("\n")[0])
    if found[1]:
        return every(n)
    bits = None
    if re.search(r"^  known := [0-9]+$", text, re.MULTILINE):
        where = (
            r"lines\) ([0-9]+) = true" if together else r"Program\.meets_whole \(k := ([0-9]+)\)"
        )
        bits = int(m[1]) if (m := re.search(where, text)) else 0
    return (shared if together else file)(n, bits)


__all__ = [
    "ProgramProof",
    "Proof",
    "RecursiveProof",
    "SharedProof",
    "form_of",
    "forms",
    "read",
    "size",
]
