"""The figures of papers/07_color_codes.ipynb. The lattices are those of the notebook."""

import math

from matplotlib.patches import Polygon, Rectangle
from style import GREEN, GREY, INK, LINE, NUMBER, ORANGE, X, Z, arrow, canvas, plt, qubit, save

COLORS, NAMES = (X, GREEN, Z), ("red", "green", "blue")
STEP = {(1, 0): 1, (0, 1): 2, (-1, 1): 3, (1, -1): 4, (0, -1): 5, (-1, 0): 6}


def lattice(d):
    side = 3 * (d - 1) // 2
    points = [(x, y) for y in range(side + 1) for x in range(side + 1 - y)]
    return [(x, y) for x, y in points if (x - y) % 3 == 1], [
        (x, y) for x, y in points if (x - y) % 3 != 1
    ]


def place(x, y):
    return x + y / 2, y * math.sqrt(3) / 2


def around(points, middle):
    return sorted(points, key=lambda p: math.atan2(p[1] - middle[1], p[0] - middle[0]))


FACES, QUBITS = lattice(5)


def patch(ax, x0, *, fires=(), left_out=None, flipped=()):
    """The color code with d = 5. Faces that fire are strong, and flipped qubits orange."""
    at = lambda p: (x0 + place(*p)[0], place(*p)[1])
    for i, (x, y) in enumerate(FACES):
        middle = at((x, y))
        corners = around([at((x + a, y + b)) for a, b in STEP if (x + a, y + b) in QUBITS], middle)
        out = y % 3 == left_out
        ax.add_patch(
            Polygon(
                corners,
                fc="white" if out else COLORS[y % 3],
                alpha=1 if out else 0.7 if i in fires else 0.14,
                ec="none",
                zorder=0,
            )
        )
        ax.add_patch(Polygon(corners, fc="none", ec=LINE, lw=1.3, zorder=1))
        center = [sum(c[k] for c in corners) / len(corners) for k in (0, 1)]
        ax.text(
            *center,
            f"{i}",
            ha="center",
            va="center",
            fontsize=11,
            weight="bold",
            color=LINE if out else "white" if i in fires else COLORS[y % 3],
            zorder=2,
        )
    for q, p in enumerate(QUBITS):
        qubit(ax, *at(p), r=0.2, fill=ORANGE if q in flipped else "white")
        ax.text(
            at(p)[0],
            at(p)[1] - 0.01,
            q,
            ha="center",
            va="center",
            fontsize=8.5,
            color="white" if q in flipped else NUMBER,
            zorder=7,
        )
    return at


def code():
    """The code, and two errors with the checks that see them."""
    fig, ax = canvas(10, 4.1, (-0.9, 17.1), (-1.6, 5.8))
    patch(ax, 0)
    ax.text(
        3,
        -0.95,
        "white circles: data qubits. Every face is\nan X check and a Z check on its corners",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    patch(ax, 9.6, fires=(1, 2, 5, 8), flipped=(7, 18))
    ax.text(
        12.6,
        -0.95,
        "X errors on the qubits 7 and 18.\nQubit 7 is on three faces, so three checks fire",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    save(fig, "papers_07_code")


def decoder():
    """The two matchings when red is left out."""
    fig, ax = canvas(10, 4.1, (-0.9, 17.1), (-1.6, 5.8))
    at = patch(ax, 0, fires=(2, 5, 8), left_out=0)
    for a, b in ((7, 10), (15, 18)):
        ax.plot(
            *zip(at(QUBITS[a]), at(QUBITS[b])), color=ORANGE, lw=7, zorder=3, solid_capstyle="round"
        )
    ax.text(0.2, 5.2, "matching 1", ha="center", fontsize=12, weight="bold")
    ax.text(
        3,
        -0.95,
        "without red. Green 2 and blue 5 share an edge: one of the\nqubits 7 and 10 is flipped. "
        "Blue 8 is alone: 15 or 18",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    at = patch(ax, 9.6, fires=(1,), flipped=(7, 18))
    for a, b in ((7, 10), (15, 18)):
        ax.plot(
            *zip(at(QUBITS[a]), at(QUBITS[b])),
            color=ORANGE,
            lw=7,
            alpha=0.35,
            zorder=3,
            solid_capstyle="round",
        )
    ax.text(9.8, 5.2, "matching 2", ha="center", fontsize=12, weight="bold")
    ax.text(
        12.6,
        -0.95,
        "only red, and the two edges as new checks. Red 1 fires\nand red 6 does not: it must be "
        "7, and it must be 18",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    arrow(ax, (6.9, 2.5), (8.7, 2.5))
    save(fig, "papers_07_decoder")


def torus():
    """The hexagons on the torus with d = 6.

    Some checks are left out, and each logical qubit has an X and a Z line.
    """
    fig, ax = canvas(10, 5.0, (-1.4, 18.2), (-2.35, 7.45))
    at = lambda x, y, x0: (x0 + 0.95 * x, 1.1 * (1.5 * (y // 2) + (0.5 if y % 2 else -0.5)))
    d, height = 6, 8
    for x0, kind, out in ((0, "X", 0), (10.2, "Z", 2)):
        sites = set()
        for y in range(0, height, 2):
            for x in range(y // 2 % 2, d, 2):
                corners = [
                    at(x + a, y + b, x0)
                    for a, b in ((0, -1), (1, 0), (1, 1), (0, 2), (-1, 1), (-1, 0))
                ]
                kept = x % 3 != out
                ax.add_patch(
                    Polygon(
                        corners,
                        fc=COLORS[x % 3] if kept else "white",
                        alpha=0.22 if kept else 1,
                        ec="none",
                        zorder=0,
                    )
                )
                ax.add_patch(Polygon(corners, fc="none", ec=LINE, lw=1.2, zorder=1))
                cx, cy = at(x, y, x0)
                ax.text(
                    cx,
                    cy + 0.55,
                    kind if kept else "–",
                    ha="center",
                    va="center",
                    fontsize=11,
                    weight="bold",
                    color=COLORS[x % 3] if kept else LINE,
                    zorder=2,
                )
                sites |= {
                    ((x + a), (y + b))
                    for a, b in ((0, -1), (1, 0), (1, 1), (0, 2), (-1, 1), (-1, 0))
                }
        first = (lambda x, y: x == 0) if kind == "X" else (lambda x, y: y in (1, 2) and x % 3 != 2)
        second = (lambda x, y: y in (3, 4) and x % 3 != 0) if kind == "X" else (lambda x, y: x == 2)
        for x, y in sorted(sites):
            inside = 0 <= x < d and 0 <= y < height
            fill = (
                "white"
                if not inside
                else NUMBER
                if first(x, y)
                else ORANGE
                if second(x, y)
                else "white"
            )
            ax.plot(
                *at(x, y, x0),
                "o",
                ms=8.5,
                color=fill,
                mec=INK if inside else LINE,
                mew=1.3,
                zorder=5,
            )
        ax.text(
            x0 + 2.2,
            6.95,
            f"the {kind} checks, without {NAMES[out]}",
            ha="center",
            fontsize=11.5,
            weight="bold",
        )
    ax.text(
        8.4,
        -1.75,
        "purple: the logical X (left) and the logical Z (right) of one logical qubit, orange: "
        "those of a second one.\n"
        "Pale circles: the same qubits again. Left is glued to right, and bottom to top",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    save(fig, "papers_07_torus")


def schedule():
    """The steps of the CNOT gates of one face."""
    fig, ax = canvas(10, 3.7, (-2.6, 17.4), (-0.95, 6.45))
    middle = (0.55, 3.0)
    corners = {
        step: (middle[0] + 1.75 * place(*p)[0], middle[1] + 1.75 * place(*p)[1])
        for p, step in STEP.items()
    }
    ax.add_patch(
        Polygon(around(corners.values(), middle), fc=GREEN, alpha=0.13, ec="none", zorder=0)
    )
    ax.add_patch(Polygon(around(corners.values(), middle), fc="none", ec=LINE, lw=1.4, zorder=1))
    for step, (x, y) in corners.items():
        qubit(ax, x, y, r=0.24)
        dx, dy = x - middle[0], y - middle[1]
        ax.text(
            middle[0] + 1.42 * dx,
            middle[1] + 1.32 * dy,
            f"{step}",
            ha="right",
            va="center",
            fontsize=13,
            weight="bold",
            color=Z,
        )
        ax.text(
            middle[0] + 1.42 * dx + 0.14,
            middle[1] + 1.32 * dy,
            f"{step + 1}",
            ha="left",
            va="center",
            fontsize=13,
            weight="bold",
            color=X,
        )
    for dx, kind, color in ((-0.42, "Z", Z), (0.42, "X", X)):
        ax.add_patch(
            Rectangle(
                (middle[0] + dx - 0.29, middle[1] - 0.29), 0.58, 0.58, fc=color, ec="none", zorder=5
            )
        )
        ax.text(
            middle[0] + dx,
            middle[1] - 0.02,
            kind,
            ha="center",
            va="center",
            fontsize=12,
            color="white",
            weight="bold",
            zorder=6,
        )
    for row, (kind, color, shift) in enumerate((("Z", Z, 0), ("X", X, 1))):
        y = 4.0 - 1.35 * row
        ax.text(5.9, y, f"{kind} ancilla", ha="right", va="center", fontsize=10.5, color=color)
        ax.plot([6.2, 16.9], [y, y], color=LINE, lw=1.2, zorder=0)
        for step in range(1, 7):
            x = 6.4 + 1.28 * (step + shift - 1)
            ax.add_patch(Rectangle((x, y - 0.46), 1.06, 0.92, fc=color, ec=color, lw=1.5, zorder=3))
            ax.text(
                x + 0.53,
                y - 0.02,
                step,
                ha="center",
                va="center",
                fontsize=11.5,
                color="white",
                weight="bold",
                zorder=4,
            )
        ax.add_patch(
            Rectangle(
                (6.4 + 1.28 * 7, y - 0.46), 1.06, 0.92, fc="white", ec=color, lw=1.5, zorder=3
            )
        )
        ax.text(
            6.93 + 1.28 * 7,
            y - 0.02,
            "M R",
            ha="center",
            va="center",
            fontsize=10.5,
            color=color,
            weight="bold",
            zorder=4,
        )
    for step in range(1, 9):
        ax.text(
            6.93 + 1.28 * (step - 1), 5.0, step, ha="center", va="center", fontsize=9.5, color=GREY
        )
    ax.text(5.9, 5.0, "time step", ha="right", va="center", fontsize=9.5, color=GREY)
    ax.text(
        11.5,
        1.0,
        "1 to 6: a CNOT gate with the first to the sixth qubit of the face, in the same order for "
        "both.\nM R: measure and reset, while the data qubits wait. Then the next round begins",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    ax.text(
        middle[0],
        -0.6,
        "time steps of the Z ancilla and of the X ancilla",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    save(fig, "papers_07_schedule")


if __name__ == "__main__":
    for draw in (code, torus, decoder, schedule):
        draw()
    plt.close("all")
