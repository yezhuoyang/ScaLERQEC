"""Matrices of a code as small tables: the two matrices of a product, the shifts of a block, or a point for each entry of the checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ._places import Places
from ._svg import _esc, width

UP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


@dataclass(frozen=True)
class Table:
    """A matrix.

    Attributes:
        name: Such as ``a``.
        cells: The text of each entry, "" for 0. Only "1" is drawn as a point.
        color: The name of its color.
        says: A line below.
    """

    name: str
    cells: tuple[tuple[str, ...], ...]
    color: str = "gate"
    says: str = ""


def power(letter: str, n: int) -> str:
    return "" if n == 0 else letter if n == 1 else letter + str(n).translate(UP)


def term(row: int, column: int, rows: int) -> str:
    """A shift by so many rows and columns: ``x²·y`` for blocks with rows, and ``x²`` for a cycle."""
    if rows == 1:
        return power("x", column) or "1"
    return power("x", row) + power("y", column) or "1"


def _steps(
    checks: Sequence[Mapping[int, str]], at: Places, i: int, back: bool = False
) -> dict[int, list[tuple[int, int]]]:
    """How far the qubits of check i are moved in each block, from the place of the check in its own block."""
    _, a, b = at.shift
    (down, across), out = at.turns[i], dict[int, list[tuple[int, int]]]()
    for q in checks[i]:
        block, row, column = at.cells[q]
        row, column = row - down, column - across
        out.setdefault(block, []).append(
            ((-row if back else row) % a, (-column if back else column) % b)
        )
    return {k: sorted(v) for k, v in out.items()}


def sums(checks: Sequence[Mapping[int, str]], at: Places, i: int) -> list[str]:
    """For a code with one or two blocks: what check i has in each of them, such as ``x³ + y + y²``."""
    found, rows = _steps(checks, at, i), at.shift[1]
    names = ("left", "right") if at.shift[0] == 2 else ("",) * at.shift[0]
    return [
        f"{names[k]}: ".lstrip(": ") + " + ".join(term(*s, rows) for s in found[k])
        for k in sorted(found)
    ]


def of_product(checks: Sequence[Mapping[int, str]], at: Places) -> list[Table]:
    """The matrices a and b of a product: a stands behind the qubits of the first part, b in front of them."""
    assert at.parts
    r1, c1, r2, c2, g = at.parts
    kinds = [next(iter(c.values()), "") for c in checks]
    first = [i for i, k in enumerate(kinds) if k == kinds[0]]
    second = [i for i, k in enumerate(kinds) if k != kinds[0]]
    ordered = g > 1 and at.shift[1] * at.shift[2] == g

    def cell(i: int, block: int, back: bool) -> str:
        if ordered:
            return "+".join(
                term(*s, at.shift[1]) for s in _steps(checks, at, i, back).get(block, [])
            )
        many = sum(q // g == block for q in checks[i])
        return "" if not many else "1" if g == 1 else str(many)

    a = tuple(
        tuple(cell(first[row * c2 * g], j * c2, True) for j in range(c1)) for row in range(r1)
    )
    b = tuple(tuple(cell(second[row * g], j, False) for j in range(c2)) for row in range(r2))
    said = (
        "xᵗ moves the qubits of a block by t"
        if ordered
        else f"so many ones in each row of a block of {g}"
        if g > 1
        else "a point is a 1"
    )
    return [
        Table("a", a, says=f"{r1} × {c1}, along the columns"),
        Table("b", b, says=f"{r2} × {c2}, along the rows; {said}"),
    ]


def of_blocks(checks: Sequence[Mapping[int, str]], at: Places) -> list[Table]:
    """One row for each shape of checks, one column for each block."""
    out, rows = list[Table](), at.shift[1]
    for letter in dict.fromkeys(
        next(iter(c.values()), "") if len({*c.values()}) == 1 else "" for c in checks
    ):
        shapes: dict[int, int] = {}
        for i, c in enumerate(checks):
            if (next(iter(c.values()), "") if len({*c.values()}) == 1 else "") == letter:
                shapes.setdefault(at.same[i], i)
        cells = []
        for i in shapes.values():
            found = _steps(checks, at, i)
            cells.append(
                tuple(
                    "+".join(term(*s, rows) for s in found.get(k, [])) for k in range(at.shift[0])
                )
            )
        if len(cells) <= 24:
            out.append(
                Table(
                    f"checks of {letter}" if letter else "checks",
                    tuple(cells),
                    (letter or "gate").lower(),
                    says="a row for each shape, a column for each block",
                )
            )
    return out


def of_checks(checks: Sequence[Mapping[int, str]], n: int) -> list[Table]:
    """A point for each entry of the check matrices."""
    out = []
    for letter in "XYZ":
        some = [c for c in checks if letter in c.values()]
        if some:
            cells = tuple(tuple("1" if c.get(q) == letter else "" for q in range(n)) for c in some)
            out.append(
                Table(
                    f"checks with {letter}",
                    cells,
                    letter.lower(),
                    says=f"{len(some)} rows, {n} qubits",
                )
            )
    return out


def draw(of: Table, most: float = 330) -> tuple[str, float, float]:
    """The drawing of a table, and how wide and high it is."""
    rows, columns = len(of.cells), max(map(len, of.cells), default=0)
    points = all(c in ("", "1") for row in of.cells for c in row)
    if points:
        w = h = min(16.0, most / max(columns, rows, 1))
    else:
        w = max(22.0, max(width(c, 11) for row in of.cells for c in row) + 8)
        h = 20.0
        if w * columns > 1.6 * most:
            w = 1.6 * most / columns
    out = [
        f'<text x="0" y="14"><tspan style="font-style:italic;font-weight:600">{_esc(of.name)}</tspan></text>'
    ]
    wide, high = w * columns, h * rows
    color = f"var(--{of.color})"
    out.append(
        f'<g transform="translate(6 24)"><rect width="{wide:.1f}" height="{high:.1f}" style="fill:{color};fill-opacity:.06"/>'
    )
    if points:
        line = "".join(
            f"M{(j + 0.5) * w:.1f} {(i + 0.5) * h:.1f}h0"
            for i, row in enumerate(of.cells)
            for j, c in enumerate(row)
            if c
        )
        cap = "round" if w > 5 else "square"
        out.append(
            f'<path d="{line}" style="stroke:{color};stroke-width:{max(0.68 * w, 0.6):.2f};stroke-linecap:{cap}"/>'
        )
    else:
        for i, row in enumerate(of.cells):
            for j, c in enumerate(row):
                if c:
                    small = f"font-size:{min(11.0, 11 * (w - 3) / width(c, 11)):.1f}px"
                    out.append(
                        f'<rect x="{j * w + 1:.1f}" y="{i * h + 1:.1f}" width="{w - 2:.1f}" height="{h - 2:.1f}" rx="2" style="fill:{color};fill-opacity:.16"/>'
                        f'<text x="{(j + 0.5) * w:.1f}" y="{(i + 0.5) * h + 4:.1f}" text-anchor="middle" style="{small}">{_esc(c)}</text>'
                    )
    for x, turn in ((-3.0, 1), (wide + 3, -1)):  # the brackets
        out.append(
            f'<path d="M{x + 5 * turn:.1f} -3H{x:.1f}V{high + 3:.1f}H{x + 5 * turn:.1f}" style="fill:none;stroke:var(--soft);stroke-width:1.2"/>'
        )
    out.append("</g>")
    below = high + 24
    if of.says:
        below += 18
        out.append(f'<text class="cap" x="0" y="{below:.1f}">{_esc(of.says)}</text>')
    return "".join(out), max(wide + 14, 0.88 * width(of.says, 11)), below + 8
