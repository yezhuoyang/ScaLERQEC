"""What the noise of a circuit can do: for each channel its errors and how likely each one is, as small tables with colors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

from ._links import esc, marked

LEVELS = ("0", "1", "L₀", "L₁", "lost")
"""The levels of a matrix for ``LEVEL_TRANSITION``: leaked from 0, leaked from 1, and lost."""


@dataclass(frozen=True)
class Channel:
    """One kind of noise in a circuit.

    Attributes:
        name: As the circuit has it: ``DEPOLARIZE2(0.001)``.
        says: What it does, in a few words.
        rows: What stands to the left of each row of the table, and `columns` above it. Both are empty if there is no table.
        chances: The probability of each cell, or None where nothing is.
        rule: The rule of a noise model that has put it there.
    """

    name: str
    says: str
    rows: tuple[str, ...] = ()
    columns: tuple[str, ...] = ()
    chances: tuple[tuple[Any, ...], ...] = ()
    rule: str = ""


def channel(
    name: str, arguments: Sequence[Any], tag: str = "", rule: str = "", matrix: Any = None
) -> Channel:
    """The table of one instruction. Its `arguments` are numbers, or expressions of a noise model."""
    head = (
        name
        + (f"[{tag}]" if tag else "")
        + (f"({', '.join(_number(x) for x in arguments)})" if arguments else "")
    )
    p = [*arguments]
    row = lambda says, columns, chances: Channel(
        head, says, ("",), tuple(columns), (tuple(chances),), rule
    )
    if name in ("X_ERROR", "Y_ERROR", "Z_ERROR"):
        return row(f"{name[0]} on each qubit, one independent of the other", name[0], p)
    if name == "DEPOLARIZE1":
        return row("one of X, Y and Z, each equally likely", "XYZ", [_part(p[0], 3)] * 3)
    if name == "PAULI_CHANNEL_1":
        return row("X, Y or Z, each with its own probability", "XYZ", p)
    if name in ("DEPOLARIZE2", "PAULI_CHANNEL_2"):
        each = [_part(p[0], 15)] * 15 if name == "DEPOLARIZE2" else p
        cells = dict(zip([a + b for a, b in product("IXYZ", repeat=2)][1:], each, strict=False))
        table = tuple(tuple(cells.get(a + b) for b in "IXYZ") for a in "IXYZ")
        said = "correlated: one of 15 pairs of errors on both qubits" + ", each equally likely" * (
            name == "DEPOLARIZE2"
        )
        return Channel(head, said, tuple("IXYZ"), tuple("IXYZ"), table, rule)
    if name == "uniform":
        return Channel(
            head,
            "the pair and its result become random: I, X, Y and Z on both qubits, each with a flipped result and without, all equally likely",
            rule=rule,
        )
    if name == "HERALDED_ERASE":
        return row(
            "the qubit is lost and replaced by a random one, and a result says so",
            "IXYZ",
            [_part(x, 4) for x in p * 4],
        )
    if name == "HERALDED_PAULI_CHANNEL_1":
        return row("one of I, X, Y and Z, and a result says that it has happened", "IXYZ", p)
    if name.split(" ", maxsplit=1)[0] in ("E", "CORRELATED_ERROR"):
        return Channel(head, "correlated: all of these operators, or none", rule=rule)
    if name == "ELSE_CORRELATED_ERROR":
        return Channel(
            head,
            "correlated: all of these operators, if none of the errors before it has happened",
            rule=rule,
        )
    if name == "LEAKAGE":
        return Channel(
            head,
            "the qubit leaves 0 and 1: it leaks, and its gates do nothing until something brings it back",
            ("0", "1"),
            ("L",),
            ((p[0],), (p[0],)),
            rule,
        )
    if name == "LEAKAGE_INTERACTION":
        return Channel(
            head,
            "if the first qubit has leaked: X, Y or Z on its partner, and L: the partner leaks, too",
            ("a in L",),
            tuple("XYZL"),
            (tuple(p),),
            rule,
        )
    if name == "LEVEL_TRANSITION":
        if matrix is None:
            return Channel(
                head,
                "a jump between the levels 0, 1 and leaked, such as a pulse that brings a leaked qubit back",
                rule=rule,
            )
        there = [i for i in range(5) if any(matrix[i]) or any(matrix[j][i] for j in range(5))]
        table = tuple(tuple(matrix[i][j] or None for i in there) for j in there)
        return Channel(
            head,
            "a jump between levels: from the row to the column",
            tuple(LEVELS[j] for j in there),
            tuple(LEVELS[i] for i in there),
            table,
            rule,
        )
    if arguments and (name.startswith("M") or name == "flip_result"):
        return row("the result is flipped. The qubit is not", ("flip",), p[:1])
    return Channel(head, "", rule=rule)


def erased(
    name: str, arguments: Sequence[Any], words: Sequence[tuple[str, Any]], size: int, rule: str = ""
) -> Channel:
    """The table of an erasure with a report: what happens to the qubits if there is one."""
    head = f"{name}({', '.join(map(_number, arguments))})"
    said = (
        "the qubit is lost, and a result says so. Then these errors happen"
        if size == 1
        else "both qubits are lost, and a result says so. Then these errors happen"
    )
    if size == 1:
        chances = dict(words)
        return Channel(
            head, said, ("",), tuple("IXYZ"), (tuple(chances.get(x) for x in "IXYZ"),), rule
        )
    chances = dict(words)
    table = tuple(tuple(chances.get(a + b) for b in "IXYZ") for a in "IXYZ")
    return Channel(head, said, tuple("IXYZ"), tuple("IXYZ"), table, rule)


def _number(x: Any) -> str:
    return f"{x:.4g}" if isinstance(x, float) else str(x)


def _part(p: Any, n: int) -> Any:
    if isinstance(p, int | float):
        return p / n
    if " " in str(p):
        return f"({p})/{n}"
    whole, by, below = str(p).partition("/")
    return f"{whole}/{int(below) * n}" if by and below.isdigit() else f"{p}/{n}"


def cards(some: Sequence[Channel]) -> str:
    """The tables, as HTML."""
    return '<div class="channels">' + "".join(map(_card, some)) + "</div>"


def _card(of: Channel) -> str:
    if not any(x for row in of.chances for x in row):
        of = Channel(of.name, of.says, rule=of.rule)
    known = [x for row in of.chances for x in row if isinstance(x, int | float)]
    most = max(known, default=0) or 1
    head = (
        f"<tr><th></th>{''.join(f'<th>{_letter(x)}</th>' for x in of.columns)}</tr>"
        if of.columns
        else ""
    )
    rows = "".join(
        f"<tr><th>{_letter(name)}</th>{''.join(_cell(x, most, c) for x, c in zip(row, of.columns, strict=True))}</tr>"
        for name, row in zip(of.rows, of.chances, strict=True)
    )
    rule = f'<div class="from">{esc(of.rule)}</div>' if of.rule else ""
    table = f"<table>{head}{rows}</table>" if of.columns else ""
    return f'<div class="channel"{marked([f"noise {of.name}"], [f"rule {of.rule}"] if of.rule else [])}>{rule}<b>✹ {esc(of.name)}</b><p>{esc(of.says)}</p>{table}</div>'


def _letter(x: str) -> str:
    return f'<span class="{x}">{x}</span>' if x in ("X", "Y", "Z", "L") else esc(x)


def _cell(x: Any, most: float, column: str) -> str:
    if x is None or x == 0:
        return '<td class="no">·</td>'
    share = (
        f' style="--share:{x / most:.2f}"' if isinstance(x, int | float) else ' style="--share:.6"'
    )
    return f'<td class="{column if column in ("X", "Y", "Z", "L") else "all"}"{share}>{esc(f"{x:.2g}" if isinstance(x, float) else str(x))}</td>'


__all__ = ["Channel", "cards", "channel", "erased"]
