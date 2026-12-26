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


def side_by_side(gates, row):
    """A lane for every CNOT of one time step, so that no line covers another one."""
    lanes = []
    for a, b in gates:
        low, high = sorted((row[a], row[b]))
        free = (k for k, lane in enumerate(lanes) if all(high < u or v < low for u, v in lane))
        k = next(free, len(lanes))
        if k == len(lanes):
            lanes.append([])
        lanes[k].append((low, high))
        yield k, a, b


def circuit():
    """All gates of the circuit in the notebook."""
    qubits = DATA + [1, 2, 4, 5, 6, 8, 11, 14]
    row = {q: 1.45 * (14 - k) + (0 if k > 6 else 1.2) for k, q in enumerate(qubits)}
    parts, x = [], 0
    for lines in stages():
        start, steps = x, []
        for line in lines:
            gates, others = [], []
            for operation in line.split("; "):
                name, *targets = operation.split()
                targets = [int(q) for q in targets]
                if name == "CX":
                    gates += zip(targets[::2], targets[1::2])
                else:
                    others += [(name, q) for q in targets]
            placed = list(side_by_side(gates, row))
            steps.append((x, placed, others))
            x += 1.25 + 0.62 * max((k for k, _, _ in placed), default=0)
        parts.append((start, x, steps))
    top = row[0] + 0.8
    fig, ax = canvas(10, 10 * (top + 6.3) / (x + 4.0), (-3.6, x + 0.4), (-4.1, top + 2.2))
    for q, y in row.items():
        ax.plot([-0.4, x - 0.3], [y, y], color=LINE, lw=0.8, zorder=0)
        ax.text(-0.8, y, q, ha="right", va="center", fontsize=8.5, color=NUMBER)
    for y, name in ((row[9], "data"), (row[6], "ancillas")):
        ax.text(-2.8, y, name, rotation=90, ha="center", va="center", fontsize=10.5, color=GREY)
    for (start, end, steps), name, color in zip(
        parts, ("inject", "measure the checks", "double check"), (ORANGE, Z, GREEN)
    ):
        ax.add_patch(
            Rectangle(
                (start - 0.55, -0.9), end - start - 0.1, top + 0.9, fc=color, alpha=0.07, zorder=-1
            )
        )
        ax.text(
            (start + end) / 2 - 0.6,
            top + 1.0,
            name,
            ha="center",
            va="center",
            fontsize=11.5,
            weight="bold",
            color=color,
        )
        for at, gates, others in steps:
            for lane, a, b in gates:
                u = at + 0.62 * lane
                ax.plot([u, u], [row[a], row[b]], color=INK, lw=1, zorder=2)
                ax.add_patch(Circle((u, row[a]), 0.19, fc=INK, ec="none", zorder=4))
                ax.add_patch(Circle((u, row[b]), 0.3, fc="white", ec=INK, lw=1, zorder=4))
                ax.plot([u - 0.3, u + 0.3], [row[b]] * 2, color=INK, lw=0.8, zorder=5)
                ax.plot([u, u], [row[b] - 0.3, row[b] + 0.3], color=INK, lw=0.8, zorder=5)
            for gate, q in others:
                color_ = GREEN if gate[0] == "S" else GREY if gate[0] == "R" else X
                ax.add_patch(
                    Rectangle(
                        (at - 0.42, row[q] - 0.42),
                        0.84,
                        0.84,
                        fc="white" if gate[0] == "R" else color_,
                        ec=color_,
                        lw=1.1,
                        zorder=4,
                    )
                )
    for u, color, text in (
        (0, GREY, "reset"),
        (8.0, X, "measurement"),
        (20.0, GREEN, "S gate, in the real circuit a T gate"),
    ):
        fill = "white" if color == GREY else color
        ax.add_patch(Rectangle((u, -3.0), 0.84, 0.84, fc=fill, ec=color, lw=1.1))
        ax.text(u + 1.3, -2.58, text, va="center", fontsize=10, color=INK)
    ax.text(x - 5, -2.58, "time →", va="center", fontsize=10, color=GREY)
    save(fig, "papers_06_circuit")


if __name__ == "__main__":
    for draw in (idea, code, circuit):
        draw()
    plt.close("all")
