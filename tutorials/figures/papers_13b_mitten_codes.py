"""The figures of papers/13b_mitten_codes.ipynb."""

import numpy as np
from matplotlib.patches import Polygon, Rectangle
from style import (
    GREEN,
    GREY,
    INK,
    LINE,
    NUMBER,
    ORANGE,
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

from scalerqec import codes

MIXED = "#d9b8ee"  # qubits that an X check and a Z check share
RED, BLUE = "#f4b9bd", "#b5d3f8"


def triangle():
    """r after s is not s after r."""
    fig, ax = canvas(10, 4.6, (-1.5, 19.1), (-4.7, 4.8))
    # top, left, right
    corners = [np.array([np.cos(a), np.sin(a)]) * 1.15 for a in np.radians([90, 210, 330])]
    turn = {0: 1, 1: 2, 2: 0}  # r: a rotation, the corner at the top goes to the left
    mirror = {0: 0, 1: 2, 2: 1}  # s: left and right are exchanged
    colors = (X, GREEN, Z)

    def draw(x, y, at):
        """at[k] is the place of corner k."""
        ax.add_patch(
            Polygon([c + (x, y) for c in corners], closed=True, fc="#f6f6f6", ec=INK, lw=1.4)
        )
        for k in range(3):
            px, py = corners[at[k]] * 0.98 + (x, y)
            ax.plot([px], [py], "o", ms=17, color=colors[k], zorder=5)
            ax.text(
                px,
                py - 0.02,
                str(k + 1),
                color="white",
                ha="center",
                va="center",
                fontsize=10,
                weight="bold",
                zorder=6,
            )

    for y, steps, title in (
        (2.3, (("s: mirror", mirror), ("r: rotate", turn)), "r s"),
        (-2.0, (("r: rotate", turn), ("s: mirror", mirror)), "s r"),
    ):
        at = [0, 1, 2]
        draw(0.2, y, at)
        for i, (name, move) in enumerate(steps):
            at = [move[a] for a in at]
            arrow(
                ax, (1.75 + 4.6 * i, y), (3.35 + 4.6 * i, y), name, GREY, shift=(0, 0.4), size=10.5
            )
            draw(4.8 + 4.6 * i, y, at)
        ax.text(11.0, y, f"= {title}", fontsize=14, va="center")
    ax.text(
        4.9,
        -4.3,
        "The factor at the right acts first. The two results differ: r s and s r are not the same.",
        ha="center",
        fontsize=10.5,
    )
    # left and right multiplication
    spots = {"k": (14.3, 1.9), "g k": (18.0, 1.9), "k h": (14.3, -1.7), "g k h": (18.0, -1.7)}
    for name, (x, y) in spots.items():
        box(ax, x, y, 1.5, 0.95, name, GREY, size=11.5)
    for a, b, color in (("k", "g k", X), ("k h", "g k h", X), ("k", "k h", Z), ("g k", "g k h", Z)):
        (x0, y0), (x1, y1) = spots[a], spots[b]
        side = np.sign([x1 - x0, y1 - y0])
        arrow(
            ax,
            (x0 + 0.78 * side[0], y0 + 0.5 * side[1]),
            (x1 - 0.8 * side[0], y1 - 0.52 * side[1]),
            color=color,
            lw=2,
        )
    ax.text(16.15, 3.0, "g from the left", color=X, ha="center", fontsize=10.5)
    ax.text(16.15, 0.1, "h from\nthe right", color=Z, ha="center", va="center", fontsize=10.5)
    ax.text(16.15, -3.0, "both ways lead to g k h", ha="center", fontsize=10.5)
    save(fig, "papers_13b_triangle")


def blocks():
    """The five blocks of qubits and the four blocks of checks, for the example with 30 qubits."""
    r, s = codes.dihedral(3).generators
    A = [[1 + r**2 + s, 1 + r + s]]
    code = codes.lifted_product(A, A)
    names = [str(r.group.element(i)).replace(" ", "").replace("^2", "²") for i in range(6)]
    order = [names.index(name) for name in ("1", "r", "r²", "s", "rs", "r²s")]
    fig, ax = canvas(10, 7.0, (-0.6, 19.4), (-2.6, 11.4))
    # lower left corner of each block of qubits
    place = {0: (0.0, 8.0), 1: (4.4, 8.0), 2: (0.0, 4.4), 3: (4.4, 4.4), 4: (9.4, 0.6)}
    in_x, in_z = set(code.hx[0].nonzero()[0].tolist()), set(code.hz[0].nonzero()[0].tolist())
    for b, (x, y) in place.items():
        ax.add_patch(Rectangle((x, y), 3.8, 2.8, fc="#f7f7f7", ec=GREY, lw=1.1, zorder=0))
        ax.text(x + 0.12, y + 2.42, f"D{b + 1}", fontsize=10.5, weight="bold", color=GREY)
        for n, g in enumerate(order):
            q = 6 * b + g
            fill = (
                MIXED if q in in_x & in_z else RED if q in in_x else BLUE if q in in_z else "white"
            )
            px, py = x + 0.75 + 1.15 * (n % 3), y + 1.65 - 1.05 * (n // 3)
            qubit(ax, px, py, r=0.42, fill=fill)
            ax.text(
                px,
                py - 0.02,
                names[g],
                ha="center",
                va="center",
                fontsize=9,
                color=NUMBER,
                zorder=7,
            )
    for (x, y), kind, name, marked in (
        ((0.0, 1.2), "X", "X0", 1),
        ((4.4, 1.2), "X", "X1", 0),
        ((9.4, 8.6), "Z", "Z0", 1),
        ((9.4, 5.0), "Z", "Z1", 0),
    ):
        color = {"X": X, "Z": Z}[kind]
        ax.add_patch(Rectangle((x, y), 3.8, 1.6, fc=SOFT[color], ec=color, lw=1.1, zorder=0))
        ax.text(x + 0.12, y + 1.2, name, fontsize=10.5, weight="bold", color=color)
        for n in range(6):
            check(ax, x + 0.72 + 0.47 * n, y + 0.6, kind, s=0.36, label="")
        if marked:
            ax.add_patch(
                Rectangle((x + 0.72 - 0.3, y + 0.3), 0.6, 0.6, fc="none", ec=INK, lw=1.8, zorder=7)
            )
    for a, b, text, color, shift in (
        ((1.9, 2.85), (1.9, 4.35), "$a_0, a_1$", X, (0.75, 0)),
        ((6.3, 2.85), (6.3, 4.35), "$a_0, a_1$", X, (0.75, 0)),
        ((8.25, 9.4), (9.35, 9.4), "$b_0, b_1$", Z, (0, 0.38)),
        ((8.25, 5.8), (9.35, 5.8), "$b_0, b_1$", Z, (0, 0.38)),
        ((8.25, 1.9), (9.35, 1.9), "$b_0^*, b_1^*$", X, (0, 0.42)),
        ((11.3, 4.95), (11.3, 3.45), "$a_0^*, a_1^*$", Z, (0.85, 0)),
    ):
        arrow(ax, a, b, text, color, style="<|-|>", lw=1.8, shift=shift, size=11)
    ax.text(
        16.4,
        9.9,
        "D1 to D4: four fingers\nD5: the thumb",
        ha="center",
        va="center",
        fontsize=12,
        weight="bold",
    )
    ax.text(
        16.4,
        7.9,
        "one qubit for every element\nof the group in every block",
        ha="center",
        va="center",
        fontsize=10.5,
        color=GREY,
    )
    ax.text(
        16.4,
        4.4,
        "The first X check of X0 acts\non the red and purple qubits.\n\nThe first Z check of Z0 "
        "acts\non the blue and purple qubits.\n\nThey share four: an even\nnumber, so they "
        "commute.",
        ha="center",
        va="center",
        fontsize=10.5,
    )
    ax.text(
        9.4,
        -0.6,
        "X0 acts on the blocks of its column, D1 and D3, and X1 on D2 and D4.  Z0 acts on the "
        "blocks of its row, D1 and D2, and Z1 on D3 and D4.",
        ha="center",
        fontsize=10.2,
    )
    ax.text(9.4, -1.5, "All of them act on the thumb.", ha="center", fontsize=10.2)
    save(fig, "papers_13b_blocks")


def schedule():
    fig, ax = canvas(10, 2.1, (0, 20), (0, 4.2))
    w = 0.79
    for begin, color, name in (
        (0, X, "X checks, fingers"),
        (6, X, "X checks, thumb"),
        (12, Z, "Z checks, fingers"),
        (18, Z, "Z checks, thumb"),
    ):
        for k in range(6):
            ax.add_patch(
                Rectangle((0.5 + (begin + k) * w, 1.7), w, 1.0, fc=SOFT[color], ec=color, lw=1)
            )
            ax.text(
                0.5 + (begin + k + 0.5) * w,
                2.17,
                str(begin + k + 1),
                ha="center",
                va="center",
                fontsize=10,
            )
        ax.text(0.5 + (begin + 3) * w, 3.1, name, ha="center", fontsize=11, color=color)
    ax.text(
        10,
        0.7,
        "In each step a whole block of 30 ancillas has its gates with a block of 30 data qubits: "
        "one term of a polynomial.",
        ha="center",
        fontsize=10.5,
    )
    save(fig, "papers_13b_schedule")


def gari():
    """A Y error makes short loops in the graph of errors and detectors, and how a sum of errors
    removes them.
    """
    fig, ax = canvas(10, 4.4, (0, 20), (-1.1, 7.7))

    def node(x, y, name, color):
        ax.plot([x], [y], "o", ms=25, mfc="white", mec=color, mew=2, zorder=5)
        ax.text(x, y - 0.02, name, ha="center", va="center", fontsize=11, color=color, zorder=6)

    def detector(x, y, color, name=""):
        ax.add_patch(Rectangle((x - 0.3, y - 0.3), 0.6, 0.6, fc=color, ec="none", zorder=5))
        ax.text(
            x,
            y - 0.03,
            name,
            color="white",
            ha="center",
            va="center",
            fontsize=12,
            weight="bold",
            zorder=6,
        )

    def line(a, b, color=LINE, lw=1.6):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, zorder=2)

    ax.text(4.0, 7.2, "the error model", ha="center", fontsize=12, weight="bold")
    errors = {"X": (1.6, 5.2), "Y": (4.0, 5.2), "Z": (6.4, 5.2)}
    seen = {"X": (0, 1), "Y": (0, 1, 2, 3), "Z": (2, 3)}
    spots = [(1.0, 1.6), (3.0, 1.6), (5.0, 1.6), (7.0, 1.6)]
    for name, detectors in seen.items():
        for d in detectors:
            line(
                errors[name],
                spots[d],
                ORANGE if d < 2 and name != "Z" else LINE,
                2.6 if d < 2 and name != "Z" else 1.6,
            )
        node(*errors[name], name, INK)
    for i, spot in enumerate(spots):
        detector(*spot, Z if i < 2 else X)
    ax.text(2.0, 0.7, "Z checks", ha="center", fontsize=10, color=Z)
    ax.text(6.0, 0.7, "X checks", ha="center", fontsize=10, color=X)
    ax.text(4.0, -0.5, "orange: a loop of four lines", ha="center", fontsize=10.5, color=ORANGE)
    arrow(ax, (8.4, 3.6), (10.6, 3.6), color=GREY, lw=2)
    ax.text(15.2, 7.2, "the same with two sums", ha="center", fontsize=12, weight="bold")
    errors = {"X": (12.8, 6.0), "Y": (15.2, 6.0), "Z": (17.6, 6.0)}
    plus, sums = {"u": (14.0, 4.6), "v": (16.4, 4.6)}, {"u": (13.2, 3.2), "v": (17.2, 3.2)}
    for name, parts in (("X", "u"), ("Y", "uv"), ("Z", "v")):
        for part in parts:
            line(errors[name], plus[part])
        node(*errors[name], name, INK)
    spots = [(12.2, 1.6), (14.2, 1.6), (16.2, 1.6), (18.2, 1.6)]
    for part, detectors in (("u", (0, 1)), ("v", (2, 3))):
        line(plus[part], sums[part])
        detector(*plus[part], GREEN, "+")
        for d in detectors:
            line(sums[part], spots[d])
        node(*sums[part], part, GREEN)
    for i, spot in enumerate(spots):
        detector(*spot, Z if i < 2 else X)
    ax.text(13.2, 0.7, "Z checks", ha="center", fontsize=10, color=Z)
    ax.text(17.2, 0.7, "X checks", ha="center", fontsize=10, color=X)
    ax.text(
        15.2,
        -0.5,
        "the new detectors + say:  u = X + Y  and  v = Y + Z",
        ha="center",
        fontsize=10.5,
        color=GREEN,
    )
    save(fig, "papers_13b_gari")


if __name__ == "__main__":
    triangle()
    blocks()
    schedule()
    gari()
