"""The figures of papers/13_product_codes.ipynb."""

import itertools

import numpy as np
from matplotlib.patches import Rectangle
from style import (
    GREEN,
    GREY,
    INK,
    LINE,
    NUMBER,
    ORANGE,
    PALE,
    SOFT,
    X,
    Z,
    arrow,
    box,
    canvas,
    check,
    qubit,
    save,
)

H = np.array([[1, 1, 0], [0, 1, 1]])  # the repetition code of three bits
MIXED = "#d9b8ee"  # qubits that an X check and a Z check share


def edge(ax, a, b, color, lw=3.2):
    ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, zorder=2, solid_capstyle="round")


def product():
    """Two repetition codes, their product as a grid of blocks, and the same with bits and checks in
    turn.
    """
    fig, ax = canvas(10, 5.6, (-2.3, 17.7), (-9.0, 2.2))

    def draw(x0, columns, rows, title):
        """`columns` and `rows` say where the bits "0", "1", "2" and the checks "a", "b" are."""
        ax.text(x0 + 2.75, 1.85, title, ha="center", fontsize=12, weight="bold")
        for places, up in ((columns, True), (rows, False)):  # the two classical codes
            for c, row in zip("ab", H):
                for bit in np.flatnonzero(row):
                    p, q = places[c], places[str(bit)]
                    bend = 0.0 if abs(p - q) < 1.2 else 0.3
                    start, end = (
                        ((x0 + p, 0.9), (x0 + q, 0.9)) if up else ((x0 - 1.15, -p), (x0 - 1.15, -q))
                    )
                    arrow(
                        ax,
                        start,
                        end,
                        style="-",
                        color=GREY,
                        lw=1.2,
                        bend=bend if (p > q) == up else -bend,
                    )
            for name, p in places.items():
                x, y = (x0 + p, 0.9) if up else (x0 - 1.15, -p)
                if name in "ab":
                    ax.add_patch(
                        Rectangle((x - 0.2, y - 0.2), 0.4, 0.4, fc=GREY, ec="none", zorder=5)
                    )
                else:
                    ax.plot([x], [y], "o", ms=12, mfc="white", mec=GREY, mew=1.6, zorder=5)
                ax.text(
                    x,
                    y - 0.02,
                    name,
                    color="white" if name in "ab" else GREY,
                    ha="center",
                    va="center",
                    fontsize=9,
                    zorder=6,
                )
        at = lambda row, column: (x0 + columns[column], -rows[row])
        # the qubits of the X check (a, 1) and of the Z check (1, a)
        in_x, in_z = {1, 4, 9, 10}, {3, 4, 9, 11}
        data = [(i, j, 3 * int(i) + int(j)) for i in "012" for j in "012"] + [
            (a, b, 9 + 2 * i + j) for i, a in enumerate("ab") for j, b in enumerate("ab")
        ]
        for row, column, number in data:
            fill = (
                MIXED
                if number in in_x & in_z
                else "#f4b9bd"
                if number in in_x
                else "#b5d3f8"
                if number in in_z
                else "white"
            )
            qubit(ax, *at(row, column), number, r=0.24, fill=fill, side=(0, -0.01), size=10)
        for a in "ab":
            for j in "012":
                check(ax, *at(a, j), "X", s=0.4)
                check(ax, *at(j, a), "Z", s=0.4)
        for place in (at("a", "1"), at("1", "a")):
            ax.add_patch(
                Rectangle(
                    (place[0] - 0.3, place[1] - 0.3), 0.6, 0.6, fc="none", ec=INK, lw=1.8, zorder=6
                )
            )
        return at

    blocks = {"0": 0.0, "1": 1.1, "2": 2.2, "a": 4.0, "b": 5.1}
    for x, y, w, h, color in (
        (-0.55, -2.75, 3.3, 3.3, GREY),
        (3.45, -5.65, 2.2, 2.2, GREY),
        (-0.55, -5.65, 3.3, 2.2, X),
        (3.45, -2.75, 2.2, 3.3, Z),
    ):
        ax.add_patch(Rectangle((x, y), w, h, fc=SOFT[color], ec=color, lw=1, zorder=0))
    draw(0.0, blocks, blocks, "grid of blocks")
    for x, y, text in (
        (1.1, 0.0, "bits × bits"),
        (1.1, -5.95, "checks × bits"),
        (4.55, -5.95, "checks × checks"),
        (6.95, -1.1, "bits ×\nchecks"),
    ):
        if y:
            ax.text(x, y, text, ha="center", va="center", fontsize=9.5, color=GREY)
    ax.text(1.1, -3.1, "bits × bits", ha="center", va="center", fontsize=9.5, color=GREY)
    turn = {"0": 0.0, "a": 1.35, "1": 2.7, "b": 4.05, "2": 5.4}
    at = draw(10.6, turn, turn, "the same, bits and checks in turn")
    for r in turn:
        for c in turn:
            if (r in "ab") != (c in "ab"):  # the edges of all checks
                for s in turn:
                    if (s in "ab") != (r in "ab") and H[
                        "ab".index(r if r in "ab" else s), int(s if r in "ab" else r)
                    ]:
                        edge(ax, at(r, c), at(s, c), LINE, 1.2)
                    if (s in "ab") != (c in "ab") and H[
                        "ab".index(c if c in "ab" else s), int(s if c in "ab" else c)
                    ]:
                        edge(ax, at(r, c), at(r, s), LINE, 1.2)
    ax.text(
        13.3,
        -6.0,
        "every check acts on its neighbours:\nthis is the surface code",
        ha="center",
        va="top",
        fontsize=9.5,
        color=GREY,
    )
    ax.text(
        7.7,
        -7.75,
        "The marked X check has row a and column 1, and acts on the red and purple qubits 1, 4, "
        "9, 10.",
        ha="center",
        fontsize=10.5,
    )
    ax.text(
        7.7,
        -8.35,
        "The marked Z check has row 1 and column a, and acts on the blue and purple qubits 3, 4, "
        "9, 11.",
        ha="center",
        fontsize=10.5,
    )
    save(fig, "papers_13_product")


CELLS = ("#e1edfb", "#fdeadf", "#dcf5ef", "#fbe3e5", "#f3f3f3")


def lift():
    """A torus of 25 cells, folded onto five."""
    fig, ax = canvas(10, 4.4, (-0.6, 16.1), (-6.3, 1.05))

    def cell(x, y, i, j, size=1.0):
        n = (2 * j - i) % 5
        ax.add_patch(Rectangle((x, y), size, size, fc=CELLS[n], ec=INK, lw=1, zorder=1))
        ax.text(
            x + size / 2,
            y + size / 2,
            f"{n}",
            ha="center",
            va="center",
            fontsize=12,
            color=NUMBER,
            zorder=3,
        )

    for i in range(5):
        for j in range(5):
            cell(j, -i - 1, i, j)
    # two cells down, one to the right: 0 -> 4 -> 3 -> 0
    path = [(0.72, -0.28), (0.72, -2.28), (1.72, -2.28)]
    for a, b in itertools.pairwise(path):
        arrow(ax, a, b, color=ORANGE, lw=2.6)
    ax.text(2.5, 0.5, "product of two rings of 5 bits", ha="center", fontsize=12, weight="bold")
    ax.text(
        2.5,
        -5.55,
        "25 cells with 2 qubits each: [[50, 2, 5]]\nopposite sides are glued together",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
    )
    arrow(
        ax,
        (5.7, -2.5),
        (8.0, -2.5),
        "cells with the same\nnumber become one",
        GREY,
        shift=(0, 0.75),
        size=10,
    )
    # one cell and its four neighbours
    for i, j in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        cell(9.9 + j, -3.0 - i, i, j)
    ax.text(10.4, 0.5, "lifted product, $x^5 = 1$", ha="center", fontsize=12, weight="bold")
    ax.text(
        10.4,
        -5.55,
        "5 cells with 2 qubits each: [[10, 2, 3]]",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
    )
    ax.text(
        12.0,
        -1.45,
        "one step down:\n    1 less, $x^{-1}$\none step to the right:\n    2 more, $x^{2}$",
        va="center",
        fontsize=10.5,
    )
    ax.text(
        12.0,
        -3.9,
        "2 down and 1 to the right:\nback at the start after 3\nsteps, so the distance is 3",
        va="center",
        fontsize=10.5,
        color=ORANGE,
    )
    save(fig, "papers_13_lift")


def translation():
    """The grid of logical qubits of [[117,9,4]], and what a shift of the qubits does."""
    fig, ax = canvas(10, 4.9, (-1.6, 24.4), (-11.0, 1.74))
    # of the classical code
    words = np.array(
        [[1, 0, 0, 0, 0, 1, 1, 0, 1], [0, 1, 0, 1, 0, 0, 1, 1, 0], [0, 0, 1, 0, 1, 0, 0, 1, 1]]
    )
    for x0, row, title in (
        (0.0, 0, "logical qubit (0, 1)"),
        (14.0, 1, "after the shift: logical qubit (1, 1)"),
    ):
        ax.add_patch(Rectangle((x0 - 0.5, -2.5), 3, 3, fc=SOFT[GREEN], ec="none", zorder=0))
        for edge_ in range(0, 10, 3):
            ax.plot([x0 - 0.5, x0 + 8.5], [0.5 - edge_] * 2, color=GREY, lw=1.1, zorder=1)
            ax.plot([x0 - 0.5 + edge_] * 2, [0.5, -8.5], color=GREY, lw=1.1, zorder=1)
        for i in range(9):
            for j in range(9):
                in_x, in_z = i == row and words[1, j], j == 1 and words[row, i]
                fill = (
                    MIXED
                    if in_x and in_z
                    else "#f4b9bd"
                    if in_x
                    else "#b5d3f8"
                    if in_z
                    else "white"
                )
                qubit(ax, x0 + j, -i, r=0.3, fill=fill)
        ax.text(x0 + 4, 1.0, title, ha="center", fontsize=12, weight="bold")
    arrow(ax, (9.2, -4), (12.8, -4), color=GREEN, lw=2)
    ax.text(
        11,
        -2.75,
        "every row moves down\nby one, in each block\nof three rows",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREEN,
    )
    ax.text(
        11.4,
        -9.55,
        "9 × 9 qubits of [[117, 9, 4]] (the other 36 are not shown). Green corner: one place for "
        "each of the 3 × 3 logical qubits.",
        ha="center",
        fontsize=10.2,
    )
    ax.text(
        11.4,
        -10.55,
        "Red and purple: logical X, a code word in a row.  Blue and purple: logical Z, a code "
        "word in a column.",
        ha="center",
        fontsize=10.2,
    )
    save(fig, "papers_13_translation")


def schedule():
    """The order of the gates of the product coloration circuit."""
    fig, ax = canvas(10, 4.3, (0, 20), (-1.0, 7.6))
    for x, y, w, h, color, name in (
        (0.6, 3.6, 3.6, 3.0, GREY, "data\nbits × bits"),
        (5.6, 0.2, 2.6, 2.2, GREY, "data\nchecks × checks"),
        (0.6, 0.2, 3.6, 2.2, X, "ancillas\nof X checks"),
        (5.6, 3.6, 2.6, 3.0, Z, "ancillas\nof Z checks"),
    ):
        box(ax, x + w / 2, y + h / 2, w, h, name, color, size=10)
    for start, end, text, color, shift in (
        ((2.4, 2.4), (2.4, 3.6), "1–4", X, (0.65, 0)),
        ((4.2, 1.3), (5.6, 1.3), "5–8", X, (0, 0.35)),
        ((6.9, 3.6), (6.9, 2.4), "9–12", Z, (0.75, 0)),
        ((5.6, 5.1), (4.2, 5.1), "13–16", Z, (0, 0.35)),
    ):
        arrow(ax, start, end, text, color, style="<|-|>", lw=2, shift=shift, size=11)
    x0, w = 10.2, 0.56
    for y, title, parts in (
        (
            4.9,
            '"coloration": 16 steps with gates, as in the paper',
            (
                (0, 4, X, "X, vertical"),
                (4, 4, X, "X, horizontal"),
                (8, 4, Z, "Z, vertical"),
                (12, 4, Z, "Z, horizontal"),
            ),
        ),
        (
            1.3,
            '"cardinal": 8 steps, X and Z checks at the same time',
            ((0, 2, X, "X, hor."), (2, 4, X, "X, vertical"), (6, 2, X, "X, hor.")),
        ),
    ):
        ax.text(x0, y + 1.45, title, fontsize=11, weight="bold")
        for begin, length, color, name in parts:
            for k in range(length):
                ax.add_patch(
                    Rectangle((x0 + (begin + k) * w, y), w, 0.7, fc=SOFT[color], ec=color, lw=1)
                )
                ax.text(
                    x0 + (begin + k + 0.5) * w,
                    y + 0.34,
                    str(begin + k + 1),
                    ha="center",
                    va="center",
                    fontsize=8.5,
                )
            ax.text(
                x0 + (begin + length / 2) * w,
                y + 0.98,
                name,
                ha="center",
                va="center",
                fontsize=8.5,
                color=color,
            )
    for begin, length, name in ((0, 2, "Z, hor."), (2, 4, "Z, vertical"), (6, 2, "Z, hor.")):
        for k in range(length):
            ax.add_patch(Rectangle((x0 + (begin + k) * w, 0.6), w, 0.7, fc=SOFT[Z], ec=Z, lw=1))
            ax.text(
                x0 + (begin + k + 0.5) * w,
                0.94,
                str(begin + k + 1),
                ha="center",
                va="center",
                fontsize=8.5,
            )
        ax.text(
            x0 + (begin + length / 2) * w,
            0.3,
            name,
            ha="center",
            va="center",
            fontsize=8.5,
            color=Z,
        )
    ax.text(
        10,
        -0.65,
        "Vertical gates: a whole row of ancillas moves to a row of data qubits. Horizontal gates: "
        "the same with columns.",
        ha="center",
        fontsize=10.5,
        color=INK,
    )
    save(fig, "papers_13_schedule")


def windows():
    """Decoding every three cycles."""
    fig, ax = canvas(10, 3.0, (0, 20), (0, 6))
    for k in range(4):
        x = 0.6 + 4.0 * k
        for c in range(3):
            ax.add_patch(Rectangle((x + 1.1 * c, 4.1), 1.1, 0.9, fc=SOFT[Z], ec=Z, lw=1))
            ax.text(
                x + 1.1 * c + 0.55, 4.52, str(3 * k + c + 1), ha="center", va="center", fontsize=10
            )
        arrow(ax, (x + 1.65, 4.05), (x + 1.65, 3.15))
        box(ax, x + 1.65, 2.5, 3.1, 1.2, "belief propagation,\n125 iterations", GREEN, size=9.5)
        arrow(ax, (x + 3.2, 2.5), (x + 4.1, 2.5), color=ORANGE, lw=2)
    ax.add_patch(Rectangle((17.0, 4.1), 1.9, 0.9, fc=PALE, ec=GREY, lw=1))
    ax.text(17.95, 4.52, "perfect", ha="center", va="center", fontsize=9.5)
    arrow(ax, (17.95, 4.05), (17.95, 3.15))
    box(ax, 17.95, 2.5, 2.4, 1.2, "BP+OSD for\ndata errors", GREEN, size=9.5)
    ax.text(0.6, 5.35, "cycles of the Z checks  →", fontsize=10.5, color=Z)
    ax.text(
        9.2,
        1.0,
        "orange: the errors that the guess leaves behind. The next window sees them as data "
        "errors before its first cycle.",
        ha="center",
        fontsize=10.5,
        color=ORANGE,
    )
    save(fig, "papers_13_windows")


if __name__ == "__main__":
    product()
    lift()
    translation()
    schedule()
    windows()
