"""The figures of papers/09_error_models_as_a_tool.ipynb."""

import itertools

import numpy as np
from matplotlib.patches import Circle, Rectangle
from style import GREY, INK, LINE, ORANGE, SOFT, Z, arrow, box, canvas, plt, save

from scalerqec import codes


def chain():
    """One check that is read three times, once or twice in every round, and the detectors between
    the readouts.
    """
    fig, ax = canvas(10, 3.75, (-3.6, 16.4), (-1.35, 6.15))
    for y, copies, name in ((4.2, 1, "one ancilla"), (1.1, 2, "two ancillas")):
        ax.text(-3.4, y, name, fontsize=11.5, weight="bold", va="center")
        width = 5.0
        places = [
            width * t + (1.0 + 2.5 * c if copies == 2 else 2.25)
            for t in range(3)
            for c in range(copies)
        ]
        for t in range(3):
            ax.add_patch(
                Rectangle(
                    (width * t + 0.05, y - 1.15),
                    width - 0.1,
                    2.05,
                    fc="#f7f7f7",
                    ec=LINE,
                    lw=1,
                    zorder=0,
                )
            )
            if y > 3:
                ax.text(
                    width * t + 2.5, 5.55, f"round {t + 1}", ha="center", fontsize=10.5, color=GREY
                )
        ax.plot([places[0] - 0.95, places[-1] + 0.95], [y, y], color=ORANGE, lw=2.2, zorder=1)
        for i, x in enumerate(places):
            box(ax, x, y, 1.05, 0.7, f"$m_{i + 1}$", ORANGE, size=12)
        for a, b in itertools.pairwise(places):
            ax.add_patch(Circle(((a + b) / 2, y), 0.2, fc=Z, ec="none", zorder=5))
        for x in (places[0] - 0.95, places[-1] + 0.95):
            ax.plot([x, x], [y - 0.28, y + 0.28], color=ORANGE, lw=2.2)
    ax.text(
        6.4,
        -0.75,
        "orange boxes: the results of the readouts, each of them wrong with some probability.   "
        "Blue: detectors, which compare neighbors.\n"
        "A wrong result fires the detectors on both sides. If ALL results are wrong, no detector "
        "fires",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    save(fig, "papers_09_chain")


def slab(ax, x0, width, height, title):
    """A patch in space (horizontal) and time (vertical)."""
    ax.add_patch(Rectangle((x0, 0), width, height, fc="#f7f7f7", ec=LINE, lw=1.4, zorder=0))
    for i in range(1, 6):
        ax.plot([x0 + width * i / 6] * 2, [0, height], color=LINE, lw=0.8, zorder=1)
        ax.plot([x0, x0 + width], [height * i / 6] * 2, color=LINE, lw=0.8, zorder=1)
    ax.text(x0 + width / 2, height + 0.45, title, ha="center", fontsize=12, weight="bold")


def spacetime():
    """Which chains make a memory and a stability experiment fail."""
    fig, ax = canvas(10, 3.6, (-1.9, 18.1), (-1.6, 5.6))
    slab(ax, 0, 4.5, 4.5, "memory")
    slab(ax, 9.6, 4.5, 4.5, "stability")
    path = [
        (0, 2.25),
        (0.75, 2.25),
        (1.5, 2.25),
        (1.5, 3.0),
        (2.25, 3.0),
        (3.0, 3.0),
        (3.75, 3.0),
        (4.5, 3.0),
    ]
    ax.plot(*zip(*path), color=ORANGE, lw=5, zorder=3, solid_capstyle="round")
    path = [
        (12.6, 0),
        (12.6, 0.75),
        (12.6, 1.5),
        (11.85, 1.5),
        (11.85, 2.25),
        (11.85, 3.0),
        (11.85, 3.75),
        (11.85, 4.5),
    ]
    ax.plot(*zip(*path), color=ORANGE, lw=5, zorder=3, solid_capstyle="round")
    arrow(ax, (-0.55, 0.2), (-0.55, 4.3), color=GREY)
    ax.text(-0.95, 2.25, "time", rotation=90, ha="center", va="center", fontsize=10, color=GREY)
    ax.text(2.25, -0.45, "space", ha="center", va="center", fontsize=10, color=GREY)
    ax.text(11.85, -0.45, "space", ha="center", va="center", fontsize=10, color=GREY)
    ax.text(
        4.9,
        2.25,
        "a chain from side to side\nflips a logical operator.\nMost of its steps are errors\nof "
        "data qubits (horizontal)",
        ha="left",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    ax.text(
        14.5,
        2.25,
        "a chain from the start\nto the end flips the\nproduct of all checks.\nMost of its steps "
        "are\nwrong readouts (vertical)",
        ha="left",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    ax.text(
        7.2,
        -1.2,
        "with a second ancilla, a vertical step needs two wrong readouts. The horizontal steps do "
        "not change",
        ha="center",
        va="center",
        fontsize=10.5,
        color=INK,
    )
    save(fig, "papers_09_spacetime")


def circuit():
    """One round of a Z check with two ancillas."""
    code = codes.surface_code(3)
    check = next(i for i, row in enumerate(code.hz) if set(np.flatnonzero(row)) == {0, 1, 3, 4})
    step = {q: int(code.schedule[1][check][q]) for q in (0, 1, 3, 4)}
    fig, ax = canvas(10, 3.9, (-2.9, 17.1), (-1.55, 6.25))
    rows = {0: 5.0, 1: 4.2, 3: 3.4, 4: 2.6, "a": 1.4, "b": 0.4}
    names = {
        0: "upper left",
        1: "upper right",
        3: "lower left",
        4: "lower right",
        "a": "first ancilla",
        "b": "second ancilla",
    }
    x = lambda t: 0.9 + 1.75 * t
    for name, y in rows.items():
        ax.plot([-0.1, 16.2], [y, y], color=INK if name in ("a", "b") else GREY, lw=1.2, zorder=1)
        ax.text(
            -0.3,
            y,
            names[name],
            ha="right",
            va="center",
            fontsize=10,
            color=Z if name in ("a", "b") else GREY,
        )

    def cnot(t, control, target):
        ax.plot([x(t)] * 2, [rows[control], rows[target] - 0.2], color=INK, lw=1.4, zorder=4)
        ax.add_patch(Circle((x(t), rows[control]), 0.1, fc=INK, ec="none", zorder=4))
        ax.add_patch(Circle((x(t), rows[target]), 0.2, fc="white", ec=INK, lw=1.4, zorder=3))
        ax.plot([x(t) - 0.2, x(t) + 0.2], [rows[target]] * 2, color=INK, lw=1.4, zorder=4)

    for name in "ab":
        for t, text in ((0, "R"), (8, "M")):
            ax.add_patch(
                Rectangle(
                    (x(t) - 0.32, rows[name] - 0.32), 0.64, 0.64, fc=SOFT[Z], ec=Z, lw=1.4, zorder=5
                )
            )
            ax.text(
                x(t),
                rows[name] - 0.02,
                text,
                ha="center",
                va="center",
                fontsize=11,
                weight="bold",
                color=Z,
                zorder=6,
            )
    for q, s in step.items():
        cnot(s + 1, q, "a")
    cnot(6, "a", "b")
    ax.add_patch(
        Rectangle((x(6) - 0.75, -0.1), 1.5, 2.05, fc=SOFT[ORANGE], ec=ORANGE, lw=1.2, zorder=0)
    )
    ax.text(x(6), 2.18, "the new gate", ha="center", va="center", fontsize=9.5, color=ORANGE)
    for t, title in enumerate(
        ("reset", "empty", "gate 1", "gate 2", "gate 3", "gate 4", "copy", "empty", "readout")
    ):
        ax.text(x(t), 5.75, title, ha="center", va="center", fontsize=9.5, color=GREY)
    ax.text(
        6.9,
        -0.95,
        "one round of a Z check. For an X check all CNOT gates point the other way, and the "
        "ancillas begin and end in the X basis.\n"
        "The empty steps are for the H gates of the X ancillas",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    save(fig, "papers_09_circuit")


if __name__ == "__main__":
    for draw in (chain, spacetime, circuit):
        draw()
    plt.close("all")
