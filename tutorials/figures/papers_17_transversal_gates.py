"""The figures of papers/17_transversal_gates.ipynb."""

import numpy as np
from matplotlib.patches import Polygon, Rectangle
from style import GREY, LINE, ORANGE, X, Z, arrow, box, canvas, plt, qubit, save

from scalerqec import Program, SD6NoiseModel, codes

COLOR = {"X": X, "Z": Z, "Y": "#8e24d0"}
D = 3


def place(q):
    """Where data qubit q of codes.planar_code(3) is: a 3 x 3 grid, and a 2 x 2 grid between its
    points.
    """
    return (
        (q % D, -(q // D))
        if q < D * D
        else ((q - D * D) % (D - 1) + 0.5, -((q - D * D) // (D - 1)) - 0.5)
    )


def timeline():
    """d rounds between two gates, or one."""
    fig, ax = canvas(10, 2.9, (-3.1, 17.4), (-2.05, 3.9))
    ax.text(-0.35, 2.5, "a memory after\nevery gate", ha="right", va="center", fontsize=10.5)
    ax.text(-0.35, -0.2, "this paper", ha="right", va="center", fontsize=10.5)
    x = 0.0
    for part in "RRRGRRRGRRR":
        width = 1.25 if part == "R" else 0.85
        box(
            ax,
            x + width / 2,
            2.5,
            width - 0.1,
            1.0,
            "round" if part == "R" else "gate",
            Z if part == "R" else ORANGE,
            size=9,
        )
        x += width
    ax.text(x + 0.25, 2.5, "...", va="center", fontsize=14)
    ax.annotate(
        "", (1.25 * 3, 3.35), (0, 3.35), arrowprops=dict(arrowstyle="<->", color=GREY, lw=1.2)
    )
    ax.text(1.25 * 1.5, 3.6, "d rounds", ha="center", va="center", fontsize=9.5, color=GREY)
    x = 0.0
    for _i, part in enumerate("PRGRGRGRGRM"):
        width = {"P": 1.35, "R": 1.25, "G": 0.85, "M": 1.35}[part]
        text, color = {
            "P": ("prepare", GREY),
            "R": ("round", Z),
            "G": ("gate", ORANGE),
            "M": ("measure", GREY),
        }[part]
        box(ax, x + width / 2, -0.2, width - 0.1, 1.0, text, color, size=9)
        x += width
    ax.text(
        x / 2,
        -1.45,
        "d = 3: four gates, and one round of checks after each of them",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
    )
    save(fig, "papers_17_timeline")


def patch(ax, x0, y0, marks=(), dots=()):
    """codes.planar_code(3); marks are (kind, qubits) of checks to be filled, dots are qubits with a
    letter.
    """
    at = lambda q: (x0 + place(q)[0], y0 + place(q)[1])
    outline = [
        (x0 - 0.42, y0 + 0.42),
        (x0 + D - 0.58, y0 + 0.42),
        (x0 + D - 0.58, y0 - D + 0.58),
        (x0 - 0.42, y0 - D + 0.58),
    ]
    ax.add_patch(Polygon(outline, closed=True, fc="#fafafa", ec=LINE, lw=1, zorder=0))
    for kind, qubits in marks:
        corners = [at(q) for q in qubits]
        middle = np.mean(corners, axis=0)
        corners.sort(key=lambda c: np.arctan2(c[1] - middle[1], c[0] - middle[0]))
        ax.add_patch(
            Polygon(
                corners, closed=True, fc=COLOR[kind], ec=COLOR[kind], alpha=0.35, lw=1.5, zorder=1
            )
        )
    for q in range(13):
        qubit(ax, *at(q), r=0.11)
    for q, letter in dots:
        qubit(ax, *at(q), r=0.17, fill=COLOR[letter])
        ax.text(
            *at(q),
            letter,
            color="white",
            fontsize=8.5,
            ha="center",
            va="center",
            zorder=8,
            weight="bold",
        )


def gates():
    """What a check becomes after H, S and CNOT."""
    code = codes.planar_code(D)
    fig, ax = canvas(10, 4.75, (-0.7, 21.4), (-8.35, 2.15))
    row = [int(q) for q in next(np.flatnonzero(r) for r in code.hx if r.sum() == 4)]
    fold = mirror(code)
    twin = sorted(int(fold[q]) for q in row)
    assert any(set(np.flatnonzero(r)) == set(twin) for r in code.hz)
    x_check, z_check = [("X", row)], [("Z", twin)]
    red = [(q, "X") for q in row]
    both = [(q, "Y" if q in row and q in twin else "X" if q in row else "Z") for q in {*row, *twin}]
    texts = (
        "An X check becomes\na Z check on the same qubits",
        "An X check becomes itself times\na Z check on the mirrored qubits",
        "An X check of the control becomes\nitself times its copy on the target",
    )
    for x0, title, text in zip((0.0, 7.3, 14.6), ("H", "S", "CNOT"), texts):
        ax.text(x0 + 2.75, 1.45, title, ha="center", va="center", fontsize=13, weight="bold")
        two = title == "CNOT"
        ax.text(
            x0 + 2.75,
            -3.5 - 3.8 * two,
            text,
            ha="center",
            va="center",
            fontsize=10,
            color=GREY,
            linespacing=1.4,
        )
        middle = -1 - 1.9 * two
        arrow(ax, (x0 + 2.5, middle), (x0 + 3.05, middle))
        patch(ax, x0, 0, x_check, red)
        patch(
            ax,
            x0 + 3.55,
            0,
            [("Z", row)] if title == "H" else x_check + z_check * (title == "S"),
            [(q, "Z") for q in row] if title == "H" else both if title == "S" else red,
        )
        if two:
            patch(ax, x0, -3.8)
            patch(ax, x0 + 3.55, -3.8, x_check, red)
    save(fig, "papers_17_gates")


def mirror(code):
    """The reflection that Program.s uses, read from its gates."""
    program = Program()
    block = program.block(code, "+")
    program.s(block)
    order = np.arange(code.n)
    for op in program.circuit():
        if op.name == "CZ":
            for a, b in op.target_groups():
                order[a.value], order[b.value] = b.value, a.value
    return order


def near():
    """The checks that are near the observable, for d = 3, computed by the rule of the decoder."""
    fig, ax = canvas(10, 3.75, (-2.4, 17.0), (-3.35, 3.9))
    columns = {"H": 0.0, "S": 5.6, "CNOT": 11.2}
    for gate, x0 in columns.items():
        groups = regions(gate)
        blocks = 2 if gate == "CNOT" else 1
        ax.text(
            x0 + 2.4,
            3.3,
            {
                "H": "H gates, state 0",
                "S": "S gates, state +",
                "CNOT": "CNOT gates, states 0 and 0",
            }[gate],
            ha="center",
            fontsize=11,
            weight="bold",
        )
        rows = [(b, k) for b in range(blocks) for k in (0, 1)]
        for i, (b, k) in enumerate(rows):
            y = 2.0 - i * 0.95
            if x0 == 0 or blocks == 2:
                ax.text(
                    x0 - 0.15,
                    y + 0.35,
                    f"{'XZ'[k]}{b + 1}" if blocks == 2 else f"{'XZ'[k]} checks",
                    ha="right",
                    va="center",
                    fontsize=9.5,
                )
            for t in range(D + 3):
                on = (b, k, t) in groups
                ax.add_patch(
                    Rectangle(
                        (x0 + 0.82 * t, y),
                        0.7,
                        0.7,
                        fc=COLOR["XZ"[k]] if on else "white",
                        alpha=0.75 if on else 1,
                        ec=COLOR["XZ"[k]] if on else LINE,
                        lw=1.2,
                        zorder=3,
                    )
                )
        bottom = 2.0 - (len(rows) - 1) * 0.95
        for t in range(D + 3):
            ax.text(
                x0 + 0.82 * t + 0.35,
                bottom - 0.3,
                t,
                ha="center",
                va="center",
                fontsize=9,
                color=GREY,
            )
        ax.text(x0 + 2.4, bottom - 0.8, "round", ha="center", va="center", fontsize=9.5, color=GREY)
    ax.text(
        7.3,
        -2.75,
        "Filled: the checks of this round are near the observable, and the decoder uses them. "
        "White: it does not look at them.\nd = 3. For CNOT, the observable is logical Z of the "
        "first block at the end.",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
        linespacing=1.4,
    )
    save(fig, "papers_17_near")


def regions(gate):
    """(block, kind, round) of all checks that fire alone after an error that flips observable 0."""
    code = codes.planar_code(D)
    program = Program(common_readout="two steps")
    blocks = [
        program.block(code, "+" if gate == "S" else "0") for _ in range(2 if gate == "CNOT" else 1)
    ]
    size = code.n + len(code.hx) + len(code.hz)
    program.idle(1)
    for step in range(D + 1):
        if gate == "H":
            program.h(blocks[0])
        elif gate == "S":
            program.s(blocks[0])
        else:
            program.cx(*(blocks[::-1] if step % 2 else blocks))
        program.idle(1)
    for block in blocks:
        program.measure(block, "X" if gate == "S" else "Z")
    model = SD6NoiseModel(1e-3).apply(program.circuit()).detector_error_model()
    at = model.get_detector_coordinates()
    found = set()
    for e in model.flattened():
        if e.type == "error":
            fires = [t.val for t in e.targets_copy() if t.is_relative_detector_id()]
            if len(fires) == 1 and any(
                t.is_logical_observable_id() and t.val == 0 for t in e.targets_copy()
            ):
                a, t, kind = at[fires[0]]
                found.add((int(a) // size, int(kind), int(t)))
    return found


if __name__ == "__main__":
    for draw in (timeline, gates, near):
        draw()
    plt.close("all")
