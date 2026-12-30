"""Many lines of a specification at once: the text with which Lean goes through a circuit with 64 of them together.

What Lean does is in ``Many.lean``. It needs the circuit a second time, as a plan: beside every Pauli operator stand its qubits, because
Lean cannot find them quickly in a long number. The plan is no claim: Lean compares its circuit with the one of the program.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence

from . import _algebra as algebra
from ._algebra import Assertion, Is, Word
from ._meaning import (
    Abort,
    Bits,
    Block,
    Command,
    Fork,
    Gate,
    Line,
    Meaning,
    Measure,
    Pauli,
    Prepare,
    Qubits,
    Row,
    Tools,
    Value,
    backwards,
    commands,
    size,
)
from ._statement import condition, word

GROUP = 64
"""So many lines go through the circuit together."""
MANY_STEPS = 1000
"""If the derivations of all lines have more steps than this together, then the lines go through the circuit together. A derivation
for each line can be read, but it would be far too long."""
MOST_ROWS = 100
"""So many steps of a program at most stand in one definition."""


def operator(p: Word) -> str:
    """The same operator with a list of its qubits, first those with X and then those with Z."""
    signs = (str(bool(v)).lower() for v in (p.a & 1, p.a & 2))
    places = (f"[{', '.join(map(str, _digits(v)))}]" for v in (p.x, p.z))
    return f"⟨{', '.join([*signs, *places])}⟩"


def _digits(v: int) -> Iterator[int]:
    while v:
        yield (v & -v).bit_length() - 1
        v &= v - 1


def _step(c: Command, first: int, n: int) -> str:
    if isinstance(c, Gate):
        kind = "one" if len(c.qubits) == 1 else "two"
        return f".{kind} .{c.name} {' '.join(map(str, c.qubits))}"
    if isinstance(c, Prepare):
        return f".prepare {c.qubit}"
    if isinstance(c, Measure):
        return f".meas {word(c.word, n)} {operator(c.word)}"
    assert isinstance(c, Pauli)
    if c.condition == algebra.TRUE:
        return f".pauli {word(c.word, n)} {operator(c.word)}"
    return f".fix {condition(c.condition, first)} {word(c.word, n)} {operator(c.word)}"


def _body(of: Iterable[Command], first: int, n: int) -> str:
    parts = []
    for c in of:
        parts.append(f".step ({_step(c, first, n)})")
        first += c.size
    return " ;> ".join([*parts, ".skip"]) if len(parts) != 1 else parts[0]


def plan(rows: Sequence[Row], first: int, n: int) -> str:
    """The circuit of these lines, with the same parentheses as in `scalerqec.logicalq._statement.circuit`."""
    parts = []
    for row in rows:
        if isinstance(row, Line):
            text = _body(row.commands, first, n)
            parts.append(f"({text})" if " ;> " in text else text)
        else:
            parts.append(f".step (.discard {condition(row.condition, first)})")
        first += size(commands([row]))
    return " ;>\n  ".join([*parts, ".skip"])


def together(
    made: Meaning, lines: Iterable[tuple[Word, Assertion]]
) -> list[tuple[Word, int, Is]] | None:
    """What each line needs before the circuit, by which checks of the input it differs from what is written, and what it is
    after the circuit. None, if the lines cannot go through the circuit together.

    Nothing is known here about shots that are discarded. If a line needs this, it has to have a derivation of its own.
    """
    body = [c for row in made.rows for c in (row.commands if isinstance(row, Line) else ())]
    easy = all(isinstance(c, (Gate, Pauli, Prepare, Measure)) for c in body)
    if not easy or not all(isinstance(row, Line) or _discards(row) for row in made.rows):
        return None
    found, tools = [], Tools(made.words)
    for wanted, last in lines:
        first = backwards(body, made.free, last, tools)
        if not isinstance(last, Is) or not isinstance(first, Is) or first.sign:
            return None
        used = made.group.find(wanted * first.word)
        if used is None:
            return None
        found.append((first.word, used, last))
    return found


def _discards(row: Fork) -> bool:
    return commands(row.yes) == (Abort(),) and not row.no


def _rows(text: str, between: str) -> list[str]:
    """The lines of a circuit. What stands in brackets is a part of its line, such as the two ways of a decision."""
    rows, depth = list[str](), 0
    for row in text.split(between):
        if depth:
            rows[-1] += between + row
        else:
            rows.append(row)
        depth += row.count("(") - row.count(")")
    return rows


def pieces(name: str, kind: str, text: str, sign: str) -> list[str]:
    """The definition of a circuit. A long one comes in pieces, and each piece is a function of what follows, because Lean
    has a limit for how deep a text may be.
    """
    rows = _rows(text, f" {sign}\n  ")
    if len(rows) <= MOST_ROWS:
        return [f"def {name} : {kind} :=\n  {text}"]
    *rows, end = rows
    parts = [rows[i : i + MOST_ROWS] for i in range(0, len(rows), MOST_ROWS)]
    out = [
        f"def {name}{i} (rest : {kind}) : {kind} :=\n  " + f" {sign}\n  ".join([*part, "rest"])
        for i, part in enumerate(parts)
    ]
    names = " <| ".join(f"{name}{i}" for i in range(len(parts)))
    return [*out, f"def {name} : {kind} := {names} {end}"]


def _first(names: Mapping[str, Value]) -> str:
    """The first qubit of every block whose other qubits follow it."""
    out = []
    for v in names.values():
        if isinstance(v, (Qubits, Bits)):
            run = isinstance(v, Block) and tuple(v) == tuple(range(v[0], v[0] + len(v)))
            out.append(f"some {v[0]}" if run else "none")
    return f"[{', '.join(out)}]"


def proof(
    made: Meaning, found: Sequence[tuple[Word, int, Is]], products: Sequence[int]
) -> list[str]:
    """The theorem `meets`, after the program and its specification.

    Args:
        made: The program.
        found: What `together` says about the lines: first about the checks of the result, and then about the specification.
        products: For every check of the result, of which ones in `made.wanted` it is the product.
    """
    n, own = len(made.qubits), "(by decide +kernel)"
    results, begin = made.free + size(commands(made.rows)), f" {made.free}" * bool(made.free)
    ins, outs = "(program.inputs.zip first)", "(program.outputs.zip last)"
    lines = ",\n  ".join(f"⟨{word(a, n)}, {word(b.word, n)}, 0x{b.sign:x}⟩" for a, _, b in found)
    out = [
        "",
        "/-- The circuit again, with a list of qubits beside every operator -/",
        *pieces("plan", f"Many.Plan {n}", plan(made.rows, made.free, n), ";>"),
        "",
        "/-- The first qubit of each block that goes in, if the others follow it, and the same for those that come out -/",
        f"def first : List (Option ℕ) := {_first(made.inputs)}",
        f"def last : List (Option ℕ) := {_first(made.outputs)}",
        "/-- What is before the circuit, what is after it, and the results that change the sign: first the checks of the blocks at the",
        "end, and then the specification -/",
        f"def lines : List (Many.Line {n}) := [\n  {lines}]",
        "/-- Which checks of the input are used for each line -/",
        f"def used : List ℕ := [{', '.join(hex(used) for _, used, _ in found)}]",
        "/-- Every check of the blocks at the end, as a product of those in `wanted` -/",
        f"def products : List ℕ := [{', '.join(map(hex, products))}]",
        "",
        "theorem same : Many.same_as plan.circuit program.whole = true := by decide +kernel",
        f"theorem agree : Many.agree (Many.goals {n.bit_length()} program {ins} {outs} given wanted spec) used lines = true := by",
        "  decide +kernel",
    ]
    parts, groups = "Many.none_yet", -(-len(found) // GROUP)
    for k in range(groups):
        some = f"{GROUP * k + 1} to {min(GROUP * (k + 1), len(found))}"
        out += [
            f"/-- The lines {some} go backwards through the circuit, all at once. -/",
            f"theorem part{k} : Many.check plan {results} (Many.part {k} lines){begin} = true := by decide +kernel",
        ]
        parts = f"(Many.one_more {parts} part{k})"
    return [
        *out,
        "",
        "/-- **The program meets its specification.** -/",
        "theorem meets : program.Meets spec :=",
        f"  Many.program (S := given) (W := wanted) (products := products) {n.bit_length()} rfl",
        "    first last (Nat.le_of_ble_eq_true rfl) (Nat.le_of_ble_eq_true rfl)",
        f"    {own} {own} {own} {own} same agree {results} {groups} {own} {parts}",
        "",
        "#print axioms meets",
        "end LogicalQ.Checked",
        "",
    ]
