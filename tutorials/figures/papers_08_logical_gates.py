"""The figures of papers/08_logical_gates.ipynb."""

import numpy as np
from matplotlib.patches import Polygon
from style import GREY, INK, NUMBER, ORANGE, SOFT, X, Z, arrow, canvas, plt, qubit, save

from scalerqec import codes

COLOR = {"X": X, "Z": Z}


def patch(ax, x0, y0, d, *, kinds="XZ", fires=(), flipped=(), hidden=(), first=0):
    """codes.surface_code(d), row 0 on top.

    `fires` are the numbers of Z checks that fire, and `hidden` are errors that no check sees.
    """
    code = codes.surface_code(d)
    at = lambda q: (x0 + q % d, y0 - q // d)
    for kind, matrix in (("X", code.hx), ("Z", code.hz)):
        for i, row in enumerate(np.asarray(matrix) if kind in kinds else ()):
            corners = [at(int(q)) for q in np.flatnonzero(row)]
            if len(corners) == 2:
                (ax_, ay), (bx, by) = corners
                out = (
                    (0, 0.55 if ay == y0 else -0.55)
                    if ay == by
                    else (-0.55 if ax_ == x0 else 0.55, 0)
                )
                corners += [((ax_ + bx) / 2 + out[0], (ay + by) / 2 + out[1])]
            middle = np.mean(corners, axis=0)
            corners.sort(key=lambda c: np.arctan2(c[1] - middle[1], c[0] - middle[0]))
            on = kind == "Z" and i in fires
            ax.add_patch(
                Polygon(corners, fc=COLOR[kind], alpha=0.75 if on else 0.16, ec="none", zorder=0)
            )
    for q in range(d * d):
        qubit(
            ax,
            *at(q),
            r=0.2,
            fill=ORANGE if q in flipped else SOFT[ORANGE] if q in hidden else "white",
        )
        ax.text(
            at(q)[0],
            at(q)[1] - 0.015,
            first + q,
            ha="center",
            va="center",
            fontsize=8.5,
            color="white" if q in flipped else NUMBER,
            zorder=7,
        )
    return at


def line(ax, at, qubits, color):
    ax.plot(
        *zip(*(at(q) for q in qubits)),
        color=color,
        lw=7,
        alpha=0.5,
        zorder=2,
        solid_capstyle="round",
    )


def operators():
    """Logical X, Z and Y, and the errors that flip them."""
    fig, ax = canvas(10, 3.3, (-0.9, 15.3), (-3.75, 1.6))
    at = patch(ax, 0, 0, 3)
    line(ax, at, (0, 1, 2), X)
    line(ax, at, (0, 3, 6), Z)
    ax.text(2.75, 0, "logical X", color=X, va="center", fontsize=10.5)
    ax.text(0, -2.6, "logical Z", color=Z, ha="center", fontsize=10.5)
    ax.text(
        1.3,
        -3.3,
        "logical Y: both lines, with Y on qubit 0",
        color=GREY,
        ha="center",
        va="center",
        fontsize=9.5,
    )
    at = patch(ax, 6.2, 0, 3, flipped=(3, 4, 5))
    line(ax, at, (0, 3, 6), Z)
    line(ax, at, (0, 1, 2), X)
    ax.text(7.2, 1.15, "a chain of X errors", ha="center", fontsize=11, weight="bold")
    ax.text(
        7.2,
        -3.15,
        "no check sees it. It crosses logical Z once:\nZ and Y are flipped, X is not",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    at = patch(ax, 12.0, 0, 3, flipped=(1, 4, 7))
    line(ax, at, (0, 3, 6), Z)
    line(ax, at, (0, 1, 2), X)
    ax.text(13.0, 1.15, "a chain of Z errors", ha="center", fontsize=11, weight="bold")
    ax.text(
        13.0,
        -3.15,
        "it crosses logical X once:\nX and Y are flipped, Z is not",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    save(fig, "papers_08_operators")


CORNERS = (1, 1), (1, -1), (-1, -1), (-1, 1)


def rectangle(first, last, sides, swapped=False, missing=()):
    """The patches of the Hadamard gate for d = 3.

    Data qubits have odd coordinates, faces even ones.
    """
    d = 3
    data = {(x, y) for x in range(1, 2 * d, 2) for y in range(first, last + 1, 2)} - {*missing}
    faces = []
    for x in range(0, 2 * d + 1, 2):
        for y in range(first - 1, last + 2, 2):
            kind = "XZ"[(x + y) // 2 % 2]
            corners = [(x + a, y + b) for a, b in CORNERS if (x + a, y + b) in data]
            side = (
                (0 if y <= 2 * d else 1) if x == 0 else 2 if x == 2 * d else 3 if y < first else 4
            )
            if len(corners) > 2 or len(corners) == 2 and kind == sides[side]:
                faces.append(("ZX"["XZ".index(kind)] if swapped else kind, (x, y), corners))
    return data, faces


def hadamard():
    """The film of the gate: seven patches, and the two logical operators."""
    row, column = [(1, 7), (3, 7), (5, 7)], [(1, 7), (1, 9), (1, 11)]
    low, left = [(1, 5), (3, 5), (5, 5)], lambda a, b: [(1, y) for y in range(a, b + 1, 2)]
    film = [  # title, rounds, patch, purple operator and its kind, orange operator and its kind
        ("start", "1 round", rectangle(7, 11, "ZZZXX", swapped=True), row, "X", column, "Z"),
        ("grow", "d rounds", rectangle(1, 11, "XZZZX", missing=[(5, 1)]), row, "Z", column, "X"),
        ("move a corner", "d rounds", rectangle(1, 11, "XZXZX"), left(1, 7), "Z", low, "X"),
        ("shrink", "1 round", rectangle(1, 5, "XXXZZ"), left(1, 5), "Z", low, "X"),
        ("grow", "d rounds", rectangle(1, 9, "XXXZZ"), left(1, 9), "Z", low, "X"),
        ("shrink", "1 round", rectangle(5, 9, "XXXZZ"), left(5, 9), "Z", low, "X"),
        ("step up", "2 rounds", rectangle(7, 11, "ZZZXX", swapped=True), column, "Z", row, "X"),
    ]
    fig, ax = canvas(11, 4.1, (-2.0, 62.6), (-4.9, 19.2))
    for i, (title, rounds, (data, faces), purple, purple_kind, orange, orange_kind) in enumerate(
        film
    ):
        x0 = 9.0 * i
        for kind, (fx, fy), corners in faces:
            shape = [(x0 + a, b) for a, b in corners]
            if len(shape) == 2:
                shape.append((x0 + fx, fy))
            ax.add_patch(Polygon(shape, fc=COLOR[kind], alpha=0.22, ec="none", zorder=0))
        for points, color, name in (purple, NUMBER, purple_kind), (orange, ORANGE, orange_kind):
            ax.plot(
                *zip(*((x0 + a, b) for a, b in points)),
                color=color,
                lw=6,
                alpha=0.55,
                zorder=2,
                solid_capstyle="round",
            )
            across = points[0][1] == points[-1][1]
            a, b = (
                (points[-1][0] + 1.25, points[-1][1])
                if across
                else (-1.0, (points[0][1] + points[-1][1]) / 2)
            )
            ax.text(
                x0 + a,
                b,
                name,
                color=color,
                ha="center",
                va="center",
                fontsize=12.5,
                weight="bold",
                zorder=8,
            )
        for a, b in data:
            ax.plot(x0 + a, b, "o", ms=6.5, color="white", mec=INK, mew=1.2, zorder=5)
        ax.text(x0 + 3, 17.6, title, ha="center", va="center", fontsize=11, weight="bold")
        ax.text(x0 + 3, 15.6, rounds, ha="center", va="center", fontsize=10, color=GREY)
    arrow(ax, (0.6, 13.9), (59.6, 13.9), lw=1.2, color=GREY)
    ax.text(60.8, 13.9, "time", ha="center", va="center", fontsize=10, color=GREY)
    arrow(ax, (5.6, 3.6), (8.2, 3.6), lw=1.6)
    ax.text(
        3.2,
        3.6,
        "H on every\nqubit",
        ha="center",
        va="center",
        fontsize=9,
        color=INK,
        linespacing=1.15,
    )
    ax.text(
        30.3,
        -3.0,
        "Faces: X checks red, Z checks blue. White circles: data qubits.\n"
        "Purple: the operator that is logical X at the start and logical Z at the end. Orange: "
        "from Z to X",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
    )
    save(fig, "papers_08_hadamard")


def cnot():
    """An error that is copied, and the product of two checks that does not see the copy."""
    fig, ax = canvas(10, 5.9, (-2.7, 14.6), (-8.45, 1.95))
    columns = (
        (0.0, "before the gate", (8,), (), (), ()),
        (5.4, "after the gate", (4, 8), (), (1, 2), (1,)),
        (10.8, "products of checks", (8,), (4,), (1, 2), (2,)),
    )
    for x0, title, two, hidden, fires_one, fires_two in columns:
        patch(ax, x0, 0, 3, kinds="Z", flipped=(4,), fires=fires_one)
        patch(ax, x0, -4.2, 3, kinds="Z", flipped=two, hidden=hidden, fires=fires_two, first=9)
        ax.text(x0 + 1, 1.45, title, ha="center", va="center", fontsize=11.5, weight="bold")
    ax.text(-0.75, -1, "block 1\n(control)", ha="right", va="center", fontsize=10.5)
    ax.text(-0.75, -5.2, "block 2\n(target)", ha="right", va="center", fontsize=10.5)
    arrow(ax, (2.8, -2.95), (4.5, -2.95))
    ax.text(3.65, -2.55, "CNOT", ha="center", fontsize=10, color=INK)
    ax.text(
        1.0, -7.55, "one X error in each block", ha="center", va="center", fontsize=9.5, color=GREY
    )
    ax.text(
        6.4,
        -7.55,
        "the error on 4 is copied to 13.\nIn block 2 only one check fires",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    ax.text(
        11.8,
        -7.55,
        "check of block 2 times the same check\nof block 1: the copy on 13 cancels",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    save(fig, "papers_08_cnot")


if __name__ == "__main__":
    code = codes.surface_code(3)
    assert [set(np.flatnonzero(r)) for r in code.hz][1:3] == [{0, 1, 3, 4}, {4, 5, 7, 8}]
    assert [set(np.flatnonzero(r[0])) for r in code.logicals] == [{0, 1, 2}, {0, 3, 6}]
    for draw in (operators, hadamard, cnot):
        draw()
    plt.close("all")
