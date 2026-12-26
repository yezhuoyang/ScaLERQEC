"""The figures of papers/11_bicycle_codes.ipynb.

Neighbours and time steps are read from the codes of the package.
"""

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from style import GREEN, GREY, INK, LINE, ORANGE, PALE, SOFT, X, Z, arrow, box, canvas, check, save

from scalerqec import codes

CODE = codes.bicycle_code("[[72,12,6]]")
L, M = 6, 6
HALF = L * M
# Where the six data qubits of an X check are: x^3 + y + y^2 for the left ones, y^3 + x + x^2 for
# the right ones.
TERMS = {
    ("left", 3, 0): ("x", 3),
    ("left", 0, 1): ("y", 1),
    ("left", 0, 2): ("y", 2),
    ("right", 0, 3): ("y", 3),
    ("right", 1, 0): ("x", 1),
    ("right", 2, 0): ("x", 2),
}


def cell(q):
    """The cell (i, j) of a check or of a qubit in its half."""
    return divmod(q % HALF, M)


def place(kind, i, j):
    """Where the things of cell (i, j) are if four of the six neighbours shall be next to a check."""
    x, y = {
        "X": (2 * i, 2 * j),
        "left": (2 * i, 2 * j - 3),
        "right": (2 * i - 3, 2 * j),
        "Z": (2 * i - 3, 2 * j - 3),
    }[kind]
    return x % (2 * L), y % (2 * M)


def neighbours(kind, i, j):
    row = {"X": CODE.hx, "Z": CODE.hz}[kind][i * M + j]
    return [("left" if q < HALF else "right", *cell(q)) for q in np.flatnonzero(row)]


def code():
    """The rule with its six terms, and the same code laid out on a torus."""
    fig, ax = canvas(10, 5.28, (-1.3, 29.9), (-3.0, 13.47))
    # Left: cells, one X check and its six data qubits.
    s, x0, y0 = 1.95, 0.0, 0.0
    for i in range(L):
        for j in range(M):
            ax.add_patch(
                Rectangle((x0 + s * i, y0 + s * j), s, s, fc="white", ec=LINE, lw=1.1, zorder=0)
            )
    middle = lambda i, j: (x0 + s * (i + 0.5), y0 + s * (j + 0.5))
    at = 1, 1
    names = {
        where: f"${a}$" if power == 1 else f"${a}^{power}$" for where, (a, power) in TERMS.items()
    }
    found = {(side, (i - at[0]) % L, (j - at[1]) % M) for side, i, j in neighbours("X", *at)}
    assert found == set(names)
    for (side, di, dj), name in names.items():
        px, py = middle(at[0] + di, at[1] + dj)
        ax.add_patch(
            Circle(
                (px, py),
                0.62,
                fc=SOFT[GREEN] if side == "left" else SOFT[ORANGE],
                ec=GREEN if side == "left" else ORANGE,
                lw=1.7,
                zorder=3,
            )
        )
        ax.text(px, py, name, ha="center", va="center", fontsize=12.5, zorder=4)
    check(ax, *middle(*at), "X", s=1.05, size=13)
    ax.text(
        x0 + 3 * s, 12.55, "the rule, from one X check", ha="center", fontsize=12, weight="bold"
    )
    for i in range(L):
        ax.text(x0 + s * (i + 0.5), -0.45, str(i), ha="center", va="center", fontsize=9, color=GREY)
        ax.text(
            x0 - 0.33, y0 + s * (i + 0.5), str(i), ha="center", va="center", fontsize=9, color=GREY
        )
    ax.text(
        x0 + 3 * s,
        -1.75,
        "36 cells. Each has a left qubit, a right qubit, an X and a Z check.\n"
        "Green: left qubits, in the cells $x^3 + y + y^2$ further.\nOrange: right qubits, in the "
        "cells $y^3 + x + x^2$ further",
        ha="center",
        va="center",
        fontsize=9.6,
        color=GREY,
    )
    # Right: the torus.
    x0, y0, s = 15.4, 0.55, 1.0
    ax.add_patch(
        Rectangle(
            (x0 - 0.5, y0 - 0.5), 12, 12, fc="none", ec=LINE, lw=1.2, ls=(0, (4, 3)), zorder=0
        )
    )
    for k in range(12):
        ax.plot([x0 - 0.5, x0 + 11.5], [y0 + k] * 2, color="#e2e2e2", lw=1.0, zorder=0)
        ax.plot([x0 + k] * 2, [y0 - 0.5, y0 + 11.5], color="#e2e2e2", lw=1.0, zorder=0)
    taken = set()
    for i in range(L):
        for j in range(M):
            for kind in ("X", "Z", "left", "right"):
                a, b = place(kind, i, j)
                taken.add((a, b))
                if kind in "XZ":
                    check(ax, x0 + a, y0 + b, kind, s=0.42, label="")
                else:
                    ax.add_patch(
                        Circle((x0 + a, y0 + b), 0.19, fc="white", ec=INK, lw=1.1, zorder=5)
                    )
    assert len(taken) == 4 * HALF
    ends = {}
    for kind, spot in ("X", (4, 4)), ("Z", (7, 7)):
        (i, j), color = (
            next((i, j) for i in range(L) for j in range(M) if place(kind, i, j) == spot),
            {"X": X, "Z": Z}[kind],
        )
        near = far = 0
        for side, a, b in neighbours(kind, i, j):
            qx, qy = place(side, a, b)
            if abs(qx - spot[0]) + abs(qy - spot[1]) == 1:
                ax.plot(
                    [x0 + spot[0], x0 + qx],
                    [y0 + spot[1], y0 + qy],
                    color=color,
                    lw=4,
                    zorder=2,
                    solid_capstyle="round",
                )
                near += 1
            else:
                bend = 0.18 if (kind == "X") == (qx > spot[0]) else -0.18
                arrow(
                    ax,
                    (x0 + spot[0], y0 + spot[1]),
                    (x0 + qx, y0 + qy),
                    color=color,
                    style="-",
                    bend=bend,
                    lw=2.6,
                )
                ends.setdefault((qx, qy), set()).add(kind)
                far += 1
        assert (near, far) == (4, 2)
        check(ax, x0 + spot[0], y0 + spot[1], kind, s=0.72, size=11)
    assert all(kinds == {"X", "Z"} for kinds in ends.values()) and len(ends) == 2
    for a, b in ends:
        ax.add_patch(Circle((x0 + a, y0 + b), 0.3, fc="#ffe98a", ec=INK, lw=1.8, zorder=6))
    ax.text(
        x0 + 5.5,
        12.55,
        "the same code, laid out on a torus",
        ha="center",
        fontsize=12,
        weight="bold",
    )
    ax.text(
        x0 + 5.5,
        -1.75,
        "Circles: data qubits. Red and blue squares: X and Z checks.\nEvery check has four "
        "neighbours and two long edges.\n"
        "These two checks share the two yellow qubits, so they commute",
        ha="center",
        va="center",
        fontsize=9.6,
        color=GREY,
    )
    save(fig, "papers_11_code")


def cycle():
    """What the ancillas and the data qubits do in the eight steps of a cycle."""
    steps_x, steps_z = CODE.schedule
    fig, ax = canvas(10, 3.5, (-4.3, 16.4), (-1.5, 5.75))
    w, h = 2.0, 0.92

    def cell_box(t, row, text, face, edge, color=INK, size=10):
        ax.add_patch(
            FancyBboxPatch(
                (w * (t - 1) + 0.07, row - h / 2 + 0.07),
                w - 0.14,
                h - 0.14,
                boxstyle="round,pad=0,rounding_size=0.12",
                fc=face,
                ec=edge,
                lw=1.2,
                zorder=3,
            )
        )
        ax.text(
            w * (t - 0.5), row, text, ha="center", va="center", fontsize=size, color=color, zorder=4
        )

    for t in range(1, 9):
        ax.text(w * (t - 0.5), 5.15, f"step {t}", ha="center", fontsize=10, color=GREY)
    for row, steps, color, first, last in ((4.2, steps_x[0], X, 1, 8), (3.2, steps_z[0], Z, 8, 7)):
        cell_box(first, row, "reset", "white", color, color)
        cell_box(last, row, "measure", "white", color, color)
        for q in np.flatnonzero(steps):
            i, j = cell(q)
            side = "left" if q < HALF else "right"
            # The Z checks have the transposed matrices: the terms of the other side, backwards.
            a, power = (
                TERMS[side, i, j]
                if color == X
                else TERMS["right" if side == "left" else "left", -i % L, -j % M]
            )
            power = power if color == X else -power
            name = f"${a}$" if power == 1 else f"${a}^{{{power}}}$"
            cell_box(steps[q], row, f"{side} {name}", SOFT[color], color)
    for row, q in ((1.75, 0), (0.75, HALF)):
        busy = {
            int(steps[c, q]): color
            for steps, color in ((steps_x, X), (steps_z, Z))
            for c in np.flatnonzero(steps[:, q])
        }
        assert len(busy) == 6
        for t in range(1, 9):
            if t in busy:
                cell_box(t, row, "X check" if busy[t] == X else "Z check", SOFT[busy[t]], busy[t])
            else:
                cell_box(t, row, "idle", PALE, LINE, GREY)
    for row, text, color in (
        (4.2, "ancilla of an X check", X),
        (3.2, "ancilla of a Z check", Z),
        (1.75, "a left qubit", INK),
        (0.75, "a right qubit", INK),
    ):
        ax.text(-0.25, row, text, ha="right", va="center", fontsize=10.5, color=color)
    ax.text(
        6.0,
        -0.75,
        "The gates of an ancilla carry the terms of the polynomials: the qubit is so many cells "
        "away. All checks do this at the same time.\n"
        "Every data qubit waits twice in a cycle, and has an idle error each time",
        ha="center",
        va="center",
        fontsize=9.6,
        color=GREY,
    )
    save(fig, "papers_11_cycle")


def experiment():
    """Perfect reference qubits show X and Z failures in the same shot."""
    fig, ax = canvas(10, 3.3, (0, 20), (-0.2, 6.4))
    for y, text, color in (
        (5.0, "12 reference qubits\n(no noise, ever)", GREEN),
        (3.0, "72 data qubits", INK),
        (1.7, "72 ancillas", GREY),
    ):
        ax.plot([3.6, 19.4], [y, y], color=color, lw=2.2 if color != GREY else 1.4, zorder=0)
        ax.text(3.35, y, text, ha="right", va="center", fontsize=10.5, color=color)
    for x in (5.6, 17.4):
        ax.add_patch(
            FancyBboxPatch(
                (x - 1.55, 1.2),
                3.1,
                4.5,
                boxstyle="round,pad=0,rounding_size=0.15",
                fc=SOFT[GREEN],
                ec=GREEN,
                lw=1.5,
                zorder=2,
            )
        )
        ax.text(
            x,
            4.35,
            "perfect\nmeasurements",
            ha="center",
            va="center",
            fontsize=10.5,
            weight="bold",
            color=GREEN,
            zorder=4,
        )
        ax.text(
            x,
            2.55,
            "$X_i \\otimes X_{\\mathrm{ref}\\,i}$\n$Z_i \\otimes Z_{\\mathrm{ref}\\,i}$\nand all "
            "72 checks",
            ha="center",
            va="center",
            fontsize=10.5,
            zorder=4,
            linespacing=1.5,
        )
    for k in range(6):
        x = 8.3 + 1.3 * k
        box(ax, x, 2.35, 1.1, 2.2, f"cycle\n{k + 1}", ORANGE, size=9.5)
    ax.text(11.55, 4.0, "six noisy cycles", ha="center", fontsize=10.5, color=ORANGE)
    arrow(ax, (5.6, 1.05), (17.4, 1.05), style="<|-|>", color=INK, bend=0.13)
    ax.text(
        11.5,
        -0.02,
        "compare: 12 logical X and 12 logical Z operators. The shot fails if any of the 24 is "
        "predicted wrongly",
        ha="center",
        va="center",
        fontsize=10,
    )
    save(fig, "papers_11_experiment")


def decoders():
    """Belief propagation, and what OSD and LSD do with what it leaves."""
    fig, ax = canvas(10, 3.6, (-0.4, 21.4), (-1.3, 6.55))
    rng = np.random.default_rng(4)
    belief = 0.6 * rng.random((9, 9)) ** 4
    fired = [(1.5, 6.5), (2.5, 5.5), (6.5, 2.5), (7.5, 1.5)]
    for a, b in fired:
        for i in range(9):
            for j in range(9):
                far = max(abs(i - a), abs(j - b))
                if far < 1:
                    belief[i, j] = max(belief[i, j], 0.75)
    for x0, title in (
        (0.6, "belief propagation (BP)"),
        (7.75, "ordered statistics (OSD)"),
        (14.9, "localized statistics (LSD)"),
    ):
        ax.text(x0 + 2.4, 6.05, title, ha="center", fontsize=11.5, weight="bold")
        for i in range(9):
            for j in range(9):
                grey = 1 - 0.85 * belief[i, j]
                ax.add_patch(
                    Circle(
                        (x0 + 0.6 * i, 0.6 * j + 0.35),
                        0.19,
                        fc=str(grey),
                        ec=GREY,
                        lw=0.7,
                        zorder=3,
                    )
                )
        for a, b in fired:
            ax.add_patch(
                Rectangle(
                    (x0 + 0.6 * a - 0.14, 0.6 * b + 0.35 - 0.14),
                    0.28,
                    0.28,
                    fc=X,
                    ec="white",
                    lw=0.6,
                    zorder=5,
                )
            )
    ax.add_patch(
        FancyBboxPatch(
            (7.75 - 0.4, 0.35 - 0.4),
            5.6,
            5.6,
            boxstyle="round,pad=0,rounding_size=0.2",
            fc=SOFT[ORANGE],
            ec=ORANGE,
            lw=2,
            zorder=1,
        )
    )
    for (a, b), (c, d) in ((fired[0], fired[1]), (fired[2], fired[3])):
        x1, x2, y1, y2 = min(a, c) - 1.0, max(a, c) + 1.0, min(b, d) - 1.0, max(b, d) + 1.0
        ax.add_patch(
            FancyBboxPatch(
                (14.9 + 0.6 * x1, 0.6 * y1 + 0.35),
                0.6 * (x2 - x1),
                0.6 * (y2 - y1),
                boxstyle="round,pad=0,rounding_size=0.2",
                fc=SOFT[GREEN],
                ec=GREEN,
                lw=2,
                zorder=1,
            )
        )
    for x, text in (
        (
            3.0,
            "every possible error (circle) gets a belief:\ndark means likely. Red: detectors that "
            "fired\nand are not explained yet",
        ),
        (10.15, "sorts all errors by belief and solves\none system of equations with all of them"),
        (
            17.3,
            "grows a cluster around each detector\nuntil it explains it: small systems,\nwhich "
            "can be solved at the same time",
        ),
    ):
        ax.text(x, -0.75, text, ha="center", va="center", fontsize=9.6, color=GREY)
    save(fig, "papers_11_decoders")


if __name__ == "__main__":
    code()
    cycle()
    experiment()
    decoders()
