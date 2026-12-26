"""The figures of papers/06_magic_state_cultivation.ipynb. The circuit is read from the notebook."""

import json

from matplotlib.patches import Circle, Polygon, Rectangle
from style import (
    GREEN,
    GREY,
    HERE,
    INK,
    LINE,
    NUMBER,
    ORANGE,
    X,
    Z,
    arrow,
    box,
    canvas,
    plt,
    qubit,
    save,
)

DATA = [0, 3, 7, 9, 10, 12, 13]
FACES = [(0, 3, 7, 10), (3, 9, 12, 7), (10, 7, 12, 13)]
PLACES = {
    0: (0, 0),
    3: (1.5, 0.0),
    9: (3.0, 0.0),
    10: (0.75, 1.3),
    12: (2.25, 1.3),
    13: (1.5, 2.6),
    7: (1.5, 0.87),
}


def stages():
    space = {}
    for cell in json.loads(
        (HERE.parent / "papers" / "06_magic_state_cultivation.ipynb").read_text(encoding="utf-8")
    )["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith(
            ("INJECTION = ", "CHECKS = ", "DOUBLE_CHECK = ")
        ):
            exec(source.split('"""')[0] + '"""' + source.split('"""')[1] + '"""', space)
    return [
        list(space[name].strip().splitlines()) for name in ("INJECTION", "CHECKS", "DOUBLE_CHECK")
    ]


def idea():
    """Test the state again and again, and throw it away at the first alarm."""
    fig, ax = canvas(10, 3.15, (-0.2, 20.6), (-1.35, 5.1))
    names = (
        ("inject", "one T gate makes the\nstate, in a code of\n7 qubits", ORANGE),
        ("measure the checks", "6 checks of the\ncolor code", Z),
        ("double check", "is it really T|+⟩?\n14 T gates, 1 result,\n6 more tests", GREEN),
        ("escape", "grow into a large\nsurface code\n(not in this notebook)", GREY),
    )
    for i, (name, text, color) in enumerate(names):
        x = 2.4 + 5.2 * i
        box(ax, x, 3.3, 4.1, 2.9, "", color)
        ax.text(
            x,
            4.25,
            name,
            ha="center",
            va="center",
            fontsize=11,
            weight="bold",
            color=color,
            zorder=6,
        )
        ax.text(
            x,
            2.95,
            text,
            ha="center",
            va="center",
            fontsize=9.8,
            color=INK,
            zorder=6,
            linespacing=1.4,
        )
        if i < 3:
            arrow(ax, (x + 2.1, 3.3), (x + 3.1, 3.3))
            arrow(ax, (x, 1.8), (x, 0.35), color=X, lw=1.4)
            ax.text(x + 0.25, 1.05, "alarm", va="center", fontsize=9.5, color=X)
    ax.plot([0.6, 14.6], [0.1, 0.1], color=X, lw=2.2)
    ax.text(
        7.6,
        -0.7,
        "any alarm: throw the state away and start again",
        ha="center",
        va="center",
        fontsize=11,
        color=X,
    )
    save(fig, "papers_06_idea")


def code():
    """The color code of distance 3, and why the logical measurement works."""
    fig, ax = canvas(10, 3.5, (-1.1, 13.4), (-1.0, 4.08))
    s = 1.18
    for corners, color in zip(FACES, (X, GREEN, Z)):
        ax.add_patch(
            Polygon(
                [(s * PLACES[q][0], s * PLACES[q][1]) for q in corners],
                fc=color,
                alpha=0.2,
                ec=INK,
                lw=1.2,
                zorder=1,
            )
        )
    for q, (x, y) in PLACES.items():
        qubit(ax, s * x, s * y, q, r=0.25, side=(0, -0.01), size=9.5)
    ax.text(1.77, -0.75, "7 data qubits, distance 3", ha="center", fontsize=10.5, color=GREY)
    ax.text(
        5.0,
        3.55,
        "Each color is an X check and a Z check on its four qubits.",
        fontsize=11,
        va="center",
    )
    ax.text(5.0, 2.85, "The logical X is X on all seven qubits.", fontsize=11, va="center")
    for i, (text, color) in enumerate(
        (
            ("T† on\neach qubit", GREEN),
            ("parity of X\non all seven", X),
            ("T on\neach qubit", GREEN),
        )
    ):
        box(ax, 6.1 + 2.7 * i, 1.55, 1.95, 1.15, text, color, size=10.5)
        if i < 2:
            arrow(ax, (7.1 + 2.7 * i, 1.55), (7.8 + 2.7 * i, 1.55))
    ax.text(
        5.0,
        0.3,
        r"together: the parity of $TXT^\dagger = (X+Y)/\sqrt{2}$ on all seven qubits.",
        fontsize=11,
        va="center",
    )
    ax.text(
        5.0,
        -0.4,
        r"The state $T|+\rangle$ gives $+1$, without being disturbed",
        fontsize=11,
        va="center",
    )
    save(fig, "papers_06_code")


def circuit():
    """All gates of the circuit in the notebook."""
    parts = stages()
    qubits = DATA + [1, 2, 4, 5, 6, 8, 11, 14]
    row = {q: 14.6 - k - (0.8 if k > 6 else 0) for k, q in enumerate(qubits)}
    steps = sum(map(len, parts))
    fig, ax = canvas(10, 4.9, (-3.7, steps + 0.6), (-3.4, 17.2))
    for q, y in row.items():
        ax.plot([-0.4, steps - 0.3], [y, y], color=LINE, lw=0.8, zorder=0)
        ax.text(-0.8, y, q, ha="right", va="center", fontsize=8.5, color=NUMBER)
    ax.text(-2.5, 11.6, "data", rotation=90, ha="center", va="center", fontsize=10.5, color=GREY)
    ax.text(-2.5, 3.3, "ancillas", rotation=90, ha="center", va="center", fontsize=10.5, color=GREY)
    t = 0
    for lines, name, color in zip(
        parts, ("inject", "measure the checks", "double check"), (ORANGE, Z, GREEN)
    ):
        ax.add_patch(
            Rectangle(
                (t - 0.45, -0.95),
                len(lines) - 0.1,
                16.3,
                fc=color,
                alpha=0.07,
                ec="none",
                zorder=-1,
            )
        )
        ax.text(
            t + len(lines) / 2 - 0.5,
            16.1,
            name,
            ha="center",
            va="center",
            fontsize=11.5,
            weight="bold",
            color=color,
        )
        for line in lines:
            for operation in line.split("; "):
                gate, *targets = operation.split()
                targets = [int(q) for q in targets]
                if gate == "CX":
                    for a, b in zip(targets[::2], targets[1::2]):
                        ax.plot([t, t], [row[a], row[b]], color=INK, lw=1, zorder=2, alpha=0.75)
                        ax.add_patch(Circle((t, row[a]), 0.17, fc=INK, ec="none", zorder=4))
                        ax.add_patch(Circle((t, row[b]), 0.27, fc="white", ec=INK, lw=1, zorder=4))
                        ax.plot([t - 0.27, t + 0.27], [row[b]] * 2, color=INK, lw=0.8, zorder=5)
                        ax.plot([t, t], [row[b] - 0.27, row[b] + 0.27], color=INK, lw=0.8, zorder=5)
                else:
                    face = GREEN if gate[0] == "S" else GREY if gate[0] == "R" else X
                    for q in targets:
                        ax.add_patch(
                            Rectangle(
                                (t - 0.36, row[q] - 0.36),
                                0.72,
                                0.72,
                                fc=face if gate[0] != "R" else "white",
                                ec=face,
                                lw=1.1,
                                zorder=4,
                            )
                        )
            t += 1
    for x, color, text in (
        (0, GREY, "reset"),
        (6.0, X, "measurement"),
        (14.5, GREEN, "S gate, in the real circuit a T gate"),
    ):
        ax.add_patch(
            Rectangle(
                (x, -2.5), 0.72, 0.72, fc="white" if color == GREY else color, ec=color, lw=1.1
            )
        )
        ax.text(x + 1.1, -2.16, text, va="center", fontsize=10, color=INK)
    ax.text(30.2, -2.16, "time →", va="center", fontsize=10, color=GREY)
    save(fig, "papers_06_circuit")


if __name__ == "__main__":
    for draw in (idea, code, circuit):
        draw()
    plt.close("all")
