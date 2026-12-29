"""The figures of the chapters in tutorials/basics."""

from collections import Counter

import numpy as np
import stim
from style import (
    GREEN,
    GREY,
    INK,
    LINE,
    NUMBER,
    ORANGE,
    PALE,
    SOFT,
    Rectangle,
    X,
    Z,
    arrow,
    box,
    canvas,
    check,
    error,
    face,
    plt,
    qubit,
    save,
)

from scalerqec import SD6NoiseModel, SI1000NoiseModel, SIDNoiseModel
from scalerqec.summary import check_mark


def course():
    """The way through the chapters."""
    fig, ax = canvas(10, 6.1, (0, 20), (0, 12.2))
    first = [
        ("0", "One example,\ntop to bottom"),
        ("1", "Three qubits\nfrom scratch"),
        ("2", "One call for\nthe LER"),
        ("3", "Codes and\ntheir circuits"),
        ("4", "Noise"),
        ("5", "Decoders"),
    ]
    second = [
        ("6", "Rare failures"),
        ("7", "Curves and\nthresholds"),
        ("8", "Is it the right\nexperiment?"),
        ("9", "Leakage, T gates,\npost-selection"),
        ("10", "Exact and\ncertified results"),
    ]
    third = [
        ("11", "Logical\noperations"),
        ("12", "Measuring checks,\ndiscarding shots"),
        ("13", "Why does it fail?"),
        ("14", "Ask your own\nAI agent"),
        ("15", "Circuits that\ndecide"),
        ("16", "Programs\nwith proofs"),
    ]
    for names, y, color in ((first, 10.4, Z), (second, 7.4, GREEN), (third, 4.4, X)):
        for i, (number, name) in enumerate(names):
            x = 1.8 + 3.28 * i
            box(ax, x, y, 2.8, 1.6, name, color, size=9)
            ax.text(x - 1.3, y + 1.05, number, color=color, fontsize=12, weight="bold")
            if i:
                arrow(ax, (x - 1.88, y), (x - 1.4, y))
        if y > 5:
            arrow(ax, (x, y - 0.85), (x, y - 1.4), style="-")
            arrow(ax, (x, y - 1.4), (1.8, y - 1.4), style="-")
            arrow(ax, (1.8, y - 1.4), (1.8, y - 2.15))
    arrow(ax, (10, 3.55), (10, 2.5))
    box(
        ax,
        10,
        1.6,
        19.2,
        1.6,
        "Published results, step by step: toric code, honeycomb code, color codes, bicycle codes, "
        "lifted products, mitten codes,\nlattice surgery, transversal gates, magic state "
        "factories, cultivation, rare events  (folder papers)",
        ORANGE,
        size=10,
    )
    save(fig, "course")


def pipeline():
    """From a code to its logical error rate."""
    fig, ax = canvas(10, 2.5, (0, 20), (0, 5))
    names = [
        ("Code", "which checks?", Z),
        ("Circuit", "how are they\nmeasured?", Z),
        ("Noise", "what goes\nwrong?", ORANGE),
        ("Detectors", "what does the\ndecoder see?", GREY),
        ("Decoder", "which error\nwas it?", GREEN),
        ("Failure?", "was the logical\nvalue predicted?", X),
    ]
    for i, (name, question, color) in enumerate(names):
        x = 1.75 + 3.3 * i
        box(ax, x, 3.3, 2.5, 1.2, name, color, weight="bold")
        ax.text(x, 1.75, question, ha="center", va="center", fontsize=9.5, color=GREY)
        if i:
            arrow(ax, (x - 2.0, 3.3), (x - 1.3, 3.3))
    ax.text(10, 0.5, "logical error rate = failures / shots", ha="center", fontsize=12)
    save(fig, "pipeline")


def choice():
    """What logical_error_rate does."""
    fig, ax = canvas(9.2, 4.0, (0, 18.4), (0, 8))
    box(ax, 2.0, 5.6, 3.2, 1.5, "a circuit\nwith noise", Z)
    box(ax, 6.6, 5.6, 3.4, 1.5, "pilot run:\nhow often does it fail?", GREY, size=10)
    box(ax, 11.7, 5.6, 3.9, 1.5, "Is counting failures\nprecise enough in time?", ORANGE, size=10)
    box(ax, 16.4, 5.6, 2.9, 1.5, "Monte Carlo", GREEN)
    box(ax, 11.7, 2.9, 3.9, 1.5, "the method with the\nsmallest predicted error", GREEN, size=10)
    box(ax, 6.6, 2.9, 3.4, 1.5, "a second method\nchecks the result", GREY, size=10)
    box(ax, 2.0, 2.9, 3.2, 1.5, "LER, interval,\nreason, checks", Z, size=10)
    arrow(ax, (3.6, 5.6), (4.9, 5.6))
    arrow(ax, (8.3, 5.6), (9.75, 5.6))
    arrow(ax, (13.65, 5.6), (14.95, 5.6), "yes", GREEN, shift=(0, 0.32), size=10.5)
    arrow(ax, (11.7, 4.85), (11.7, 3.65), "no", X, shift=(0.42, 0), size=10.5)
    arrow(ax, (9.75, 2.9), (8.3, 2.9))
    arrow(ax, (4.9, 2.9), (3.6, 2.9))
    arrow(ax, (16.4, 4.85), (16.4, 0.95), style="-")
    arrow(ax, (16.4, 0.95), (2.0, 0.95), style="-")
    arrow(ax, (2.0, 0.95), (2.0, 2.15))
    ax.text(
        11.7,
        1.55,
        "stratified · ladder · splitting · min_weight · exact",
        ha="center",
        fontsize=9,
        color=GREY,
    )
    save(fig, "choice")


def rotated(ax, d, x0=0.0, y0=0.0, numbers=True, squares=True):
    """The rotated surface code with the numbers of `codes.surface_code(d)`: data qubit d r + c in
    row r and column c.
    """
    for r in range(-1, d):
        for c in range(-1, d):
            kind = "ZX"[(r + c) % 2]
            top, side = r in (-1, d - 1), c in (-1, d - 1)
            if (top and (kind == "X" or side)) or (side and kind != "X"):
                continue
            corners = [
                (x0 + c + b, y0 - r - a)
                for a, b in ((0, 0), (0, 1), (1, 1), (1, 0))
                if 0 <= r + a < d and 0 <= c + b < d
            ]
            middle = (x0 + c + 0.5, y0 - r - 0.5)
            if len(corners) == 2:  # a check of two qubits at the side
                (ax_, ay), (bx, by) = corners
                outward = (middle[0] - (ax_ + bx) / 2, middle[1] - (ay + by) / 2)
                corners = [
                    corners[0],
                    ((ax_ + bx) / 2 + outward[0] * 1.0, (ay + by) / 2 + outward[1] * 1.0),
                    corners[1],
                ]
                middle = ((ax_ + bx) / 2 + outward[0] * 0.55, (ay + by) / 2 + outward[1] * 0.55)
            face(ax, corners, kind, 0.22)
            if squares:
                check(ax, *middle, kind, s=0.3)
    for r in range(d):
        for c in range(d):
            qubit(
                ax, x0 + c, y0 - r, d * r + c if numbers else None, r=0.17, side=(0, -0.01), size=9
            )


def syndrome():
    """How an ancilla measures an X check and a Z check of the surface code."""
    fig, ax = canvas(10, 4.0, (-0.7, 19.3), (-5.6, 2.4))
    code = ax.inset_axes((-0.6, -4.9, 5.4, 5.4), transform=ax.transData)
    code.set(xlim=(-0.8, 2.8), ylim=(-2.8, 0.8), aspect="equal")
    code.axis("off")
    rotated(code, 3)
    for x, y, color in ((1.5, -0.5, X), (0.5, -0.5, Z)):
        code.add_patch(Rectangle((x - 0.2, y - 0.2), 0.4, 0.4, fc="none", ec=color, lw=1.6))
    ax.text(2.1, 1.5, "the code", ha="center", fontsize=12, weight="bold")
    for x0, kind, members, color, title in (
        (6.6, "X", (1, 2, 4, 5), X, "measure an X check"),
        (13.6, "Z", (0, 1, 3, 4), Z, "measure a Z check"),
    ):
        ancilla = -4.2
        ax.text(x0 + 2.7, 1.5, title, ha="center", fontsize=12, weight="bold", color=color)
        for row, number in enumerate(members):
            y = -0.9 * row
            ax.plot([x0, x0 + 5.4], [y, y], color=INK, lw=1.3, zorder=1)
            ax.text(x0 - 0.3, y, str(number), color=NUMBER, ha="right", va="center")
            at = x0 + 1.75 + 0.62 * row
            top, bottom = (y, ancilla) if kind == "X" else (ancilla, y)  # target, control
            ax.plot([at, at], [y, ancilla], color=color, lw=1.6, zorder=2)
            ax.plot(at, bottom, "o", color=color, ms=6, zorder=4)
            ax.plot(at, top, "o", color="white", mec=color, ms=12, mew=1.5, zorder=3)
            ax.plot(at, top, "+", color=color, ms=10.5, mew=1.5, zorder=4)
        ax.plot([x0, x0 + 5.4], [ancilla, ancilla], color=INK, lw=1.3, zorder=1)
        gates = [(0.25, "R"), (5.1, "M")] + [(1.0, "H"), (4.35, "H")] * (kind == "X")
        for x, letter in gates:
            ax.text(
                x0 + x,
                ancilla,
                letter,
                ha="center",
                va="center",
                fontsize=11,
                zorder=5,
                bbox={
                    "fc": SOFT[color] if letter == "H" else "white",
                    "ec": color if letter == "H" else INK,
                    "boxstyle": "square,pad=0.3",
                },
            )
    save(fig, "syndrome")


def rep3():
    """The repetition code of three qubits, the circuit of its first check, and what the checks say."""
    fig, ax = canvas(10, 3.1, (-0.6, 19.4), (-4.1, 2.1))
    # the code
    for i in range(3):
        qubit(ax, 2 * i + 0.4, 0, i, r=0.27, side=(0, 0.62), size=12)
    for i in range(2):
        ax.plot([2 * i + 0.4, 2 * i + 2.4], [0, 0], color=Z, lw=9, alpha=0.25, zorder=1)
        check(ax, 2 * i + 1.4, 0, "Z", s=0.95, label=f"$S_{i}$", size=12)
    ax.text(2.4, 1.6, "the code Rep3", ha="center", fontsize=12, weight="bold")
    for y, text in (
        (-1.2, "$S_0 = ZZI$,  $S_1 = IZZ$"),
        (-2.05, r"$\bar{X} = XXX$,  $\bar{Z} = ZII$"),
    ):
        ax.text(2.4, y, text, ha="center", va="center", fontsize=13)
    # the circuit of S0
    x0 = 7.2
    ax.text(x0 + 2.3, 1.6, "measure $S_0$", ha="center", fontsize=12, weight="bold", color=Z)
    for y, name in ((0.4, "0"), (-0.6, "1"), (-1.6, "2"), (-2.8, "a")):
        ax.plot([x0, x0 + 4.7], [y, y], color=INK, lw=1.3, zorder=1)
        ax.text(x0 - 0.3, y, name, color=NUMBER, ha="right", va="center", fontsize=12)
    for x, y in ((x0 + 1.6, 0.4), (x0 + 2.7, -0.6)):
        ax.plot([x, x], [y, -2.8], color=Z, lw=1.6, zorder=2)
        ax.plot(x, y, "o", color=Z, ms=6, zorder=4)
        ax.plot(x, -2.8, "o", color="white", mec=Z, ms=12, mew=1.5, zorder=3)
        ax.plot(x, -2.8, "+", color=Z, ms=10.5, mew=1.5, zorder=4)
    for x, text in ((0.45, "|0⟩"), (4.2, "M")):
        style = {"fc": "white", "ec": INK, "boxstyle": "square,pad=0.3"}
        ax.text(x0 + x, -2.8, text, ha="center", va="center", fontsize=11, zorder=5, bbox=style)
    ax.text(x0 + 5.0, -2.8, "$s_0$", va="center", fontsize=13)
    # what the results say
    x0 = 14.6
    ax.text(x0 + 2.2, 1.6, "one flip", ha="center", fontsize=12, weight="bold", color=GREEN)
    rows = [
        ("$s_0\\,s_1$", "flipped"),
        ("0 0", "none"),
        ("1 0", "qubit 0"),
        ("1 1", "qubit 1"),
        ("0 1", "qubit 2"),
    ]
    for i, (left, right) in enumerate(rows):
        y = 0.5 - 0.8 * i
        color = GREY if i == 0 else INK
        ax.text(x0 + 1.0, y, left, ha="center", va="center", fontsize=12, color=color)
        ax.text(x0 + 3.3, y, right, ha="center", va="center", fontsize=11.5, color=color)
        if i < len(rows) - 1:
            ax.plot([x0, x0 + 4.5], [y - 0.4, y - 0.4], color=GREY if i == 0 else LINE, lw=1)
    save(fig, "rep3")


def layouts():
    """Three ways to write the same thing down: surface, toric and color code."""
    fig, ax = canvas(10, 3.74, (-1.4, 13.0), (-3.55, 1.84))
    rotated(ax, 3)
    # toric code, 3 x 3 cells
    x0, step = 4.6, 0.95
    for i in range(3):
        for j in range(3):
            x, y = x0 + i * step, -j * step + 0.35
            ax.plot([x, x + step], [y, y], color=LINE, lw=1.6, zorder=0)
            ax.plot([x, x], [y, y - step], color=LINE, lw=1.6, zorder=0)
            qubit(ax, x + step / 2, y, r=0.1)
            qubit(ax, x, y - step / 2, r=0.1)
            check(ax, x, y, "X", s=0.24, size=8.5)
            check(ax, x + step / 2, y - step / 2, "Z", s=0.24, size=8.5)
    for a, b in (
        ((x0 - 0.35, 0.8), (x0 + 3 * step + 0.05, 0.8)),
        ((x0 - 0.35, 0.8 - 3 * step - 0.35), (x0 + 3 * step + 0.05, 0.8 - 3 * step - 0.35)),
    ):
        arrow(ax, a, b, color=GREEN, lw=1.8)
    for a in (x0 - 0.45, x0 + 3 * step + 0.15):
        arrow(ax, (a, 0.7 - 3 * step - 0.2), (a, 0.72), color=GREEN, lw=1.8)
    # triangular color code, d = 5
    m, x1, s, shades = 6, 9.0, 0.6, (X, GREEN, Z)
    place = {
        (x, y): (x1 + s * (x + y / 2), -2.45 + s * y * np.sqrt(3) / 2)
        for y in range(m + 1)
        for x in range(m + 1 - y)
    }
    data = [p for p in place if (p[0] - p[1]) % 3 != 1]
    for x, y in place:
        if (x - y) % 3 == 1:
            around = [
                (x + a, y + b)
                for a, b in ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))
                if (x + a, y + b) in data
            ]
            corners = [place[q] for q in around]
            face(ax, corners, shades[y % 3], 0.35)
    for p in data:
        qubit(ax, *place[p], r=0.1)
    for x, title in ((1.0, "surface_code(3)"), (5.95, "toric_code(3)"), (10.8, "color_code(5)")):
        ax.text(x, 1.55, title, ha="center", fontsize=11.5, family="monospace")
    for x, text in (
        (1.0, "red faces: X checks, blue faces: Z checks"),
        (5.95, "opposite sides are glued together"),
        (10.8, "every face has an X and a Z check"),
    ):
        ax.text(x, -3.2, text, ha="center", fontsize=9.5, color=GREY)
    save(fig, "layouts")


def memory():
    """A memory experiment and where its detectors come from."""
    fig, ax = canvas(9.6, 3.7, (0, 19.2), (0, 7.4))
    box(ax, 1.7, 4.3, 2.5, 3.0, "prepare\nall data\nqubits in\n|0⟩", GREY, size=10)
    for i, x in enumerate((5.1, 8.5, 11.9)):
        box(ax, x, 4.3, 2.3, 3.0, f"round {i + 1}\n\nmeasure\nall checks", Z, size=10)
    box(ax, 15.3, 4.3, 2.5, 3.0, "measure\nall data\nqubits", GREY, size=10)
    for a, b in ((2.95, 3.95), (6.25, 7.35), (9.65, 10.75), (13.05, 14.05)):
        arrow(ax, (a, 4.3), (b, 4.3))
    for a, b in ((1.7, 5.1), (5.1, 8.5), (8.5, 11.9), (11.9, 15.3)):
        ax.plot(
            [a + 0.15, a + 0.15, b - 0.15, b - 0.15], [2.7, 2.1, 2.1, 2.7], color=ORANGE, lw=1.6
        )
        ax.text((a + b) / 2, 1.55, "same value?", ha="center", fontsize=9.5, color=ORANGE)
    ax.text(
        8.5,
        0.65,
        "detectors: each compares two measurements of one check",
        ha="center",
        fontsize=11,
        color=ORANGE,
    )
    arrow(ax, (16.55, 4.3), (17.3, 4.3), color=X)
    ax.text(
        18.1, 4.3, "logical\nvalue\n$\\bar{Z}$", ha="center", va="center", fontsize=10.5, color=X
    )
    ax.text(18.1, 2.55, "observable", ha="center", fontsize=10.5, color=X)
    ax.text(8.5, 6.6, "time  →", ha="center", fontsize=10.5, color=GREY)
    save(fig, "memory")


def hooks():
    """The order of the gates decides where a fault on the ancilla goes."""
    fig, ax = canvas(9.2, 3.7, (-0.9, 10.6), (-3.2, 1.42))
    for x0, title, order, bad in (
        (0, "good order", (4, 2, 3, 1), False),
        (6.2, "bad order", (4, 3, 2, 1), True),
    ):
        ax.plot([x0 - 0.35, x0 + 2.55], [0, 0], color=GREY, lw=2, ls=":", zorder=1)
        ax.text(x0 + 2.65, 0, "logical $\\bar{X}$", va="center", fontsize=10.5, color=GREY)
        for r in range(3):
            for c in range(3):
                qubit(ax, x0 + c * 1.1, -r * 1.1)
        cx, cy = x0 + 1.65, -0.55
        corners = [(x0 + 1.1, 0), (x0 + 2.2, 0), (x0 + 1.1, -1.1), (x0 + 2.2, -1.1)]
        face(ax, [corners[i] for i in (0, 1, 3, 2)], "X", 0.25)
        check(ax, cx, cy, "X")
        for (qx, qy), step in zip(corners, order):
            ax.plot([cx, qx], [cy, qy], color=INK, lw=1.3, zorder=2)
            ax.text(
                (cx + 1.35 * qx) / 2.35 + 0.11,
                (cy + 1.35 * qy) / 2.35,
                str(step),
                fontsize=11,
                weight="bold",
                ha="center",
                va="center",
                zorder=9,
                bbox={"fc": "white", "ec": "none", "pad": 0.6, "alpha": 0.85},
            )
            if step > 2:  # the ancilla fails after its second gate
                error(ax, qx, qy)
        ax.text(
            x0 + 1.1, 1.0, title, ha="center", fontsize=12, weight="bold", color=X if bad else GREEN
        )
        ax.text(
            x0 + 1.1,
            -2.85,
            "the two errors lie along the logical operator:\none more completes it, distance 2"
            if bad
            else "the two errors lie across the logical operator:\nthe distance stays 3",
            ha="center",
            va="center",
            fontsize=9.5,
            color=GREY,
        )
    save(fig, "hooks")


def noise():
    """Where three noise models put their errors.

    The stars are read from the noisy circuits, so the picture shows what the package does.
    """
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    fig.subplots_adjust(0.01, 0.02, 0.99, 0.84, wspace=0.06)
    ideal = stim.Circuit("R 0\nTICK\nCX 0 1\nTICK\nCX 0 2\nTICK\nM 0")
    models = {
        SIDNoiseModel: "depolarizing, before every gate\nand every measurement",
        SD6NoiseModel: "after every gate and on\nevery qubit that waits",
        SI1000NoiseModel: "readout and reset are worse than gates.\nA short wait costs little, a wait\n"
        "for a reset or a readout 2p more",
    }
    at, wires = (0.7, 2.2, 3.8, 5.4), (2.4, 1.4, 0.4)
    for ax, (model, text) in zip(axes, models.items()):
        ax.set(xlim=(0, 6.4), ylim=(-1.35, 3.5))
        ax.axis("off")
        ax.set_title(f"{model.__name__}(p)", family="monospace", fontsize=11)
        for y in wires:
            ax.plot([0.2, 6.2], [y, y], color=INK, lw=1.2, zorder=1)
        for x, letter in ((at[0], "R"), (at[3], "M")):
            ax.text(
                x,
                wires[0],
                letter,
                ha="center",
                va="center",
                fontsize=11,
                zorder=5,
                bbox={"fc": "white", "ec": INK, "boxstyle": "square,pad=0.3"},
            )
        for x, target in ((at[1], wires[1]), (at[2], wires[2])):
            ax.plot([x, x], [wires[0], target], color=INK, lw=1.4)
            ax.plot(x, wires[0], "o", color=INK, ms=7)
            ax.plot(x, target, "o", color="white", mec=INK, ms=13, mew=1.4, zorder=3)
            ax.plot(x, target, "+", color=INK, ms=11, mew=1.4, zorder=4)
        stars, step, busy = Counter(), 0, set()
        circuit = list(model(0.001).apply(ideal))
        for i, op in enumerate(circuit):
            qubits = {q.value for q in op.targets_copy()}
            if op.name == "TICK":
                step, busy = step + 1, set()
            elif op.name in ("R", "CX", "M"):
                busy = qubits
            else:
                soon = {q.value for q in circuit[i + 1].targets_copy()} if not busy else set()
                for q in qubits:  # after its gate, before its gate, or while it waits
                    shift = (
                        0.6 * (q in busy) - 0.6 * (q in soon)
                        if step in (0, 3)
                        else (0.45 * (q in busy) - 0.45 * (q in soon))
                    )
                    stars[at[step] + shift, wires[q]] += op.gate_args_copy()[0]
        for (x, y), rate in stars.items():
            size = max(7, 12 * (rate / 0.001) ** 0.35)  # the smallest are still visible
            ax.plot(x, y, marker=(8, 1, 0), ms=size, color=ORANGE, zorder=6, mec="white", mew=0.6)
        ax.text(3.2, -0.75, text, ha="center", va="center", fontsize=9.5, color=GREY)
    save(fig, "noise")


def matching():
    """Errors as edges between detectors, and errors that no edge can show."""
    fig, ax = canvas(9.6, 3.3, (-1.3, 13.8), (-0.95, 4.2))
    # left: a matching graph
    for x in range(5):
        for y in range(3):
            if x < 4:
                ax.plot([x, x + 1], [y, y], color=LINE, lw=1.6, zorder=0)
            if y < 2:
                ax.plot([x, x], [y, y + 1], color=LINE, lw=1.6, zorder=0)
            if x < 4 and y < 2:
                ax.plot([x, x + 1], [y, y + 1], color=LINE, lw=1.1, zorder=0)
    ax.plot([1, 2, 3], [2, 2, 2], color=ORANGE, lw=4.5, zorder=1, solid_capstyle="round")
    ax.plot([3, 4], [0, 0], color=ORANGE, lw=4.5, zorder=1, solid_capstyle="round")
    for x in range(5):
        for y in range(3):
            fired = (x, y) in ((1, 2), (3, 2), (3, 0), (4, 0))
            ax.plot(
                x,
                y,
                "o",
                ms=12,
                color=X if fired else "white",
                mec=X if fired else INK,
                mew=1.5,
                zorder=3,
            )
    ax.text(2, 3.75, "matching: every error is a line", ha="center", fontsize=11.5, weight="bold")
    ax.text(2, 3.2, "surface, toric and repetition codes", ha="center", fontsize=9.5, color=GREY)
    ax.text(
        2,
        -0.65,
        "red: detectors that fired. PyMatching joins them in pairs,\nwith the likeliest set of "
        "errors (orange)",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    # right: a hypergraph
    points = {
        0: (8.2, 2.0),
        1: (9.7, 2.6),
        2: (11.2, 2.1),
        3: (12.7, 2.6),
        4: (8.7, 0.5),
        5: (10.4, 0.7),
        6: (12.1, 0.4),
    }
    for members, color in (((0, 1, 4), Z), ((1, 2, 5), GREEN), ((2, 3, 6, 5), ORANGE)):
        middle = np.mean([points[i] for i in members], axis=0)
        for i in members:
            ax.plot(*zip(middle, points[i]), color=color, lw=2.4, zorder=1)
        ax.plot(*middle, "s", ms=11, color=color, zorder=3)
    for x, y in points.values():
        ax.plot(x, y, "o", ms=12, color="white", mec=INK, mew=1.5, zorder=3)
    ax.text(
        10.4,
        3.75,
        "BP+OSD: an error flips any number of detectors",
        ha="center",
        fontsize=11.5,
        weight="bold",
    )
    ax.text(
        10.4,
        3.2,
        "color codes, bicycle codes, all qLDPC codes",
        ha="center",
        fontsize=9.5,
        color=GREY,
    )
    ax.text(
        10.4,
        -0.65,
        "squares: errors, circles: detectors. Messages along the lines\nfind the likely errors, "
        "and a linear solver finishes the job",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    save(fig, "matching")


def bounds():
    """The five-qubit code: the exact rate between the two ends of the theorem."""
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    fig.subplots_adjust(0.09, 0.16, 0.8, 0.97)
    p = np.linspace(0, 0.2, 101)
    lower, upper = 10 * p**2 * (1 - p) ** 3, 10 * p**2
    exact = 10 * p**2 - 200 / 9 * p**3 + 160 / 9 * p**4 - 128 / 27 * p**5
    ax.fill_between(p, lower, upper, color=SOFT[Z], lw=0)
    ax.plot(p, exact, color=Z, lw=2)
    ax.plot(p, upper, color=GREY, lw=1)
    ax.plot(p, lower, color=GREY, lw=1)
    for curve, text in ((upper, "10·p²"), (exact, "exact rate"), (lower, "10·p²·(1 − p)³")):
        ax.text(0.2055, curve[-1], text, va="center", fontsize=11)
    for curve in (lower, upper):  # Lean has checked both ends, for every p
        check_mark(ax, p[[50, 75, 100]], curve[[50, 75, 100]], 10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(xlim=(0, 0.2), ylim=(0, 0.42), xlabel="p", ylabel="probability that X̄ or Z̄ differs")
    ax.set(xticks=[0, 0.05, 0.1, 0.15, 0.2], yticks=[0, 0.1, 0.2, 0.3, 0.4])
    ax.tick_params(colors=GREY, labelsize=10)
    save(fig, "bounds")


def strata():
    """The logical error rate as a sum over the number of faults."""
    from math import lgamma

    n = np.arange(0, 41)
    f = (
        0.5
        / (1 + np.exp(-(n - 21) / 3.2))
        * (n >= 3)
        * (1 - np.exp(-(((n - 2.0).clip(0) / 6) ** 2)))
    )
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
    fig.subplots_adjust(0.05, 0.19, 0.985, 0.84, wspace=0.24)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set(xlabel="number of faults n", yticks=[], xlim=(-1, 40))
    for mean, color, name in ((14, ORANGE, "strong noise"), (4, Z, "weak noise")):
        weight = np.exp([-mean + k * np.log(mean) - lgamma(k + 1) for k in n])
        axes[0].plot(n, weight / weight.max(), "o-", color=color, ms=3.5, lw=1.4, label=name)
        product = weight * f
        axes[2].fill_between(n, product / product.max(), color=color, alpha=0.35, lw=0)
        axes[2].plot(n, product / product.max(), "o-", color=color, ms=3.5, lw=1.4)
    axes[1].plot(n, f, "o-", color=INK, ms=3.5, lw=1.4)
    axes[1].axhline(0.5, color=LINE, lw=1, ls="--")
    axes[1].text(1, 0.47, "½: the decoder guesses", fontsize=9, color=GREY)
    axes[1].annotate(
        "no failure",
        (1.5, 0.004),
        (5, 0.13),
        fontsize=9,
        color=GREY,
        ha="center",
        arrowprops={"arrowstyle": "-", "color": GREY},
    )
    axes[0].set_title("P(n): how often are there n faults?", fontsize=10.5)
    axes[1].set_title("f(n): how often do n faults fail?", fontsize=10.5)
    axes[2].set_title("P(n) · f(n): what makes up the LER", fontsize=10.5)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.text(0.336, 0.5, "×", fontsize=18, ha="center", va="center")
    fig.text(0.662, 0.5, "=", fontsize=18, ha="center", va="center")
    save(fig, "strata")


def rare():
    """Four ways to failures that are too rare to wait for."""
    fig, ax = canvas(10, 3.5, (0, 20), (0, 7))
    names = [
        ("ladder", "take a shot that fails,\nremove faults one by one,\ncount how many still fail"),
        ("splitting", "follow failing shots\nfrom strong noise to\nweak noise, step by step"),
        ("importance", "make the dangerous\nfaults more likely, and\ncorrect with weights"),
        ("min_weight", "find the smallest sets\nof faults that fail, and\nbuild shots around them"),
    ]
    for i, (name, text) in enumerate(names):
        x = 2.5 + 5 * i
        ax.text(x, 6.45, name, ha="center", fontsize=12, family="monospace", weight="bold")
        ax.text(x, 0.95, text, ha="center", va="center", fontsize=9.5, color=GREY, linespacing=1.4)
        if i:
            ax.plot([x - 2.5, x - 2.5], [0.3, 6.6], color=PALE, lw=1.5)
    for i, (count, fails) in enumerate(((6, True), (5, True), (4, True), (3, False))):  # ladder
        y = 5.6 - 0.95 * i
        for k in range(count):
            ax.plot(0.75 + 0.42 * k, y, marker=(8, 1, 0), ms=9, color=ORANGE)
        ax.text(
            4.1,
            y,
            "fails" if fails else "corrected",
            ha="center",
            va="center",
            fontsize=9,
            color=X if fails else GREEN,
        )
        if i < 3:
            arrow(ax, (3.3, y - 0.15), (3.3, y - 0.75), lw=1.1)
    for width, height, color in (
        (4.0, 3.5, "#fdeadf"),
        (2.9, 2.5, "#fbd0b4"),
        (1.8, 1.5, "#f8ad7c"),
        (0.8, 0.65, ORANGE),
    ):
        ax.add_patch(
            plt.matplotlib.patches.Ellipse(
                (7.5, 4.05), width, height, fc=color, ec="white", lw=1.2, zorder=1
            )
        )
    for a, b in (
        ((9.0, 5.2), (8.5, 4.75)),
        ((8.45, 4.72), (8.05, 4.4)),
        ((8.0, 4.36), (7.65, 4.12)),
    ):
        arrow(ax, a, b, lw=1.4)
    ax.text(9.1, 5.65, "p = 0.01", fontsize=9, ha="center", color=GREY)
    ax.text(7.5, 2.1, "p = 0.0001 in the middle", fontsize=9, ha="center", color=GREY)
    heights = np.array([0.5, 0.35, 0.6, 0.45, 0.5, 0.4])  # importance: bars
    for k, h in enumerate(heights):
        hot = k in (2, 3)
        ax.bar(10.6 + 0.62 * k, h, 0.24, 2.9, color=LINE, zorder=2)
        ax.bar(
            10.86 + 0.62 * k,
            h * (4.4 if hot else 1),
            0.24,
            2.9,
            color=ORANGE if hot else LINE,
            alpha=1 if hot else 0.55,
            zorder=2,
        )
    ax.plot([10.3, 14.2], [2.9, 2.9], color=INK, lw=1)
    ax.text(12.2, 2.42, "rates of single faults", ha="center", fontsize=9, color=GREY)
    for r in range(5):  # min_weight: a chain across a lattice
        for c in range(5):
            on = r == 2 and c in (1, 2, 4)
            ax.plot(
                16 + 0.75 * c,
                5.55 - 0.72 * r,
                marker=(8, 1, 0) if on else "o",
                ms=13 if on else 5,
                color=ORANGE if on else LINE,
                zorder=3,
            )
    ax.plot([15.5, 19.5], [5.55 - 1.44] * 2, color=X, lw=1.4, ls=":", zorder=1)
    save(fig, "rare")


def curves():
    """What one run, several sizes and a line through them can tell."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    fig.subplots_adjust(0.05, 0.17, 0.985, 0.86, wspace=0.2)
    p, threshold, colors = np.geomspace(1e-4, 3e-2, 60), 7e-3, (Z, ORANGE, GREEN)

    def rate(d, p):  # rises with p to the power (d + 1) / 2, and ends at one half
        x = 0.13 * (p / threshold) ** ((d + 1) / 2)
        return x / (1 + 2 * x)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set(xticks=[], yticks=[])
    left, middle, right = axes
    left.plot(p, rate(5, p), color=Z, lw=1.8)
    left.plot(6e-3, rate(5, 6e-3), "o", ms=9, color=ORANGE, zorder=3)
    left.annotate(
        "one run here",
        (6e-3, rate(5, 6e-3)),
        (2.4e-3, 0.25),
        ha="right",
        va="center",
        fontsize=10,
        color=ORANGE,
        arrowprops={"arrowstyle": "-", "color": ORANGE, "shrinkB": 6},
    )
    left.text(1.1e-3, 3e-6, "gives the\nwhole curve", fontsize=10, color=Z)
    for d, color in zip((3, 5, 7), colors):
        middle.plot(p, rate(d, p), color=color, lw=1.8, label=f"d = {d}")
    middle.axvline(threshold, color=GREY, lw=1, ls="--")
    middle.text(6.2e-3, 2.5e-7, "threshold", rotation=90, ha="right", fontsize=10, color=GREY)
    middle.legend(frameon=False, fontsize=9.5, loc="upper left", handlelength=1.3)
    for ax in (left, middle):
        ax.set(xscale="log", xlabel="strength of the noise p", ylabel="logical error rate")
        ax.minorticks_off()
        ax.set(xticks=[], yticks=[], ylim=(1e-7, 1))
    sizes, target = np.arange(3, 21), 1e-12
    line = 10.0 ** (-2 - 0.625 * (sizes - 3))
    right.plot(sizes[sizes <= 9], line[sizes <= 9], color=Z, lw=1.8)
    right.plot(sizes[sizes >= 9], line[sizes >= 9], color=Z, lw=1.5, ls="--")
    right.plot([3, 5, 7, 9], line[[0, 2, 4, 6]], "o", color=Z, ms=7)
    right.axhline(target, color=X, lw=1.2)
    right.text(3, 2e-13, "the target", fontsize=10, color=X, va="top")
    right.plot([19, 19], [target, 1e-14], color=GREEN, lw=1.5)
    right.plot(19, target, "o", color=GREEN, ms=9)
    right.text(18.6, 1e-13, "19", fontsize=11, color=GREEN, ha="right", va="top", weight="bold")
    right.text(9.6, line[5], "measured", fontsize=10, color=Z)
    right.text(14.6, line[10], "extrapolated", fontsize=10, color=Z)
    right.set(xlabel="size of the code d", ylim=(1e-14, 0.1), xlim=(2, 21))
    for ax, title in zip(
        axes, ("One run, all strengths", "Where larger codes help", "How large must the code be?")
    ):
        ax.set_title(title, fontsize=11.5, weight="bold")
    save(fig, "curves")


def patterns():
    """The exact logical error rate: every pattern of the detectors, with what the decoder says."""
    fig, ax = canvas(10, 3.9, (0, 20), (0, 7.8))
    rows = (  # does each detector fire, probability without and with a flipped observable
        ((0, 0), 6.2, 0.35),
        ((0, 1), 2.6, 0.7),
        ((1, 0), 0.5, 2.2),
        ((1, 1), 1.3, 0.8),
    )
    for x, title in (
        (1.5, "detectors"),
        (6.6, "exact probability"),
        (12.0, "decoder says"),
    ):
        ax.text(x, 7.1, title, ha="center", fontsize=11.5, weight="bold")
    for i, (fired, same, flipped) in enumerate(rows):
        y = 5.9 - 1.15 * i
        for k, on in enumerate(fired):
            ax.plot(1.1 + 0.8 * k, y, "o", ms=13, color=X if on else "white", mec=X if on else INK)
        wrong = min(same, flipped)
        for start, length, color in ((3.4, same, Z), (3.4 + same, flipped, ORANGE)):
            ax.add_patch(Rectangle((start, y - 0.3), length, 0.6, fc=color, ec="white", zorder=2))
            if length == wrong:
                ax.add_patch(
                    Rectangle((start, y - 0.42), length, 0.84, fc="none", ec=X, lw=2.2, zorder=4)
                )
        says, color = ("flipped", ORANGE) if flipped > same else ("not flipped", Z)
        ax.text(12.0, y, says, ha="center", va="center", fontsize=11, color=color)
    ax.add_patch(Rectangle((3.4, 0.95), 0.45, 0.45, fc=Z, ec="none"))
    ax.text(4.0, 1.17, "observable not flipped", va="center", fontsize=10, color=GREY)
    ax.add_patch(Rectangle((8.4, 0.95), 0.45, 0.45, fc=ORANGE, ec="none"))
    ax.text(9.0, 1.17, "observable flipped", va="center", fontsize=10, color=GREY)
    ax.text(6.9, 0.3, "in a red frame: the decoder is wrong", ha="center", fontsize=10, color=X)
    arrow(ax, (13.7, 4.2), (14.7, 4.2), color=X)
    box(ax, 17.2, 4.2, 4.6, 1.3, "LER = sum of the\nparts in red frames", X, size=10.5)
    arrow(ax, (17.2, 4.95), (17.2, 5.75))
    box(ax, 17.2, 6.4, 4.6, 1.2, "p = 0.001:\na number", GREY, size=10.5)
    arrow(ax, (17.2, 3.45), (17.2, 2.65))
    box(ax, 17.2, 2.0, 4.6, 1.2, "p stays a letter:\na polynomial", GREY, size=10.5)
    save(fig, "patterns")


def leakage():
    """The third level, and what a leaked qubit does to its partner."""
    fig, ax = canvas(9.2, 3.0, (0, 18.4), (0, 6))
    for y, name, color in ((1.2, "|0⟩", INK), (2.6, "|1⟩", INK), (4.6, "leaked", ORANGE)):
        ax.plot([1.2, 4.2], [y, y], color=color, lw=2.6)
        ax.text(4.5, y, name, va="center", fontsize=12, color=color)
    arrow(ax, (2.1, 1.3), (2.1, 4.45), color=ORANGE)
    arrow(ax, (2.7, 2.7), (2.7, 4.45), color=ORANGE)
    arrow(ax, (3.4, 4.45), (3.4, 2.7), color=GREEN)
    ax.text(0.9, 3.5, "leakage", rotation=90, ha="center", va="center", fontsize=10, color=ORANGE)
    ax.text(3.65, 3.6, "seepage", rotation=90, ha="center", va="center", fontsize=10, color=GREEN)
    for y, name in ((4.2, "leaked qubit"), (2.0, "its partner")):
        ax.plot([9.6, 17.2], [y, y], color=INK, lw=1.3)
        ax.text(9.4, y, name, ha="right", va="center", fontsize=10.5)
    ax.plot([9.6, 17.2], [4.2, 4.2], color=ORANGE, lw=3.2)
    for x in (11.2, 13.4, 15.6):
        ax.plot([x, x], [4.2, 2.0], color=LINE, lw=1.6, ls="--")
        ax.plot(x, 4.2, "o", color=ORANGE, ms=8)
        ax.plot(x, 2.0, "o", color="white", mec=LINE, ms=15, mew=1.6)
        ax.plot(x, 2.0, "+", color=LINE, ms=12, mew=1.6)
    ax.text(
        13.4,
        0.85,
        "the gates do nothing until the qubit is reset",
        ha="center",
        fontsize=10,
        color=GREY,
    )
    ax.text(13.4, 5.2, "one fault, several rounds of errors", ha="center", fontsize=11)
    save(fig, "leakage")


def postselection():
    """Which shots count."""
    fig, ax = canvas(9.2, 2.3, (0, 18.4), (0, 4.6))
    box(ax, 1.9, 2.6, 3.0, 1.5, "all shots", GREY)
    box(ax, 7.0, 2.6, 4.0, 1.5, "did a detector of the\nlist `postselect` fire?", ORANGE, size=10)
    box(ax, 12.2, 2.6, 2.9, 1.5, "accepted", Z)
    box(ax, 16.6, 2.6, 2.9, 1.5, "decode:\nfailure?", X, size=10)
    arrow(ax, (3.4, 2.6), (5.0, 2.6))
    arrow(ax, (9.0, 2.6), (10.75, 2.6), "no", GREEN, shift=(0, 0.33), size=10.5)
    arrow(ax, (13.65, 2.6), (15.15, 2.6))
    arrow(ax, (7.0, 1.85), (7.0, 0.95), "yes", X, shift=(0.5, 0), size=10.5)
    ax.text(7.0, 0.55, "discarded", ha="center", fontsize=10.5, color=GREY)
    ax.text(14.4, 0.8, "LER = failures / accepted shots", ha="center", fontsize=11)
    save(fig, "postselection")


def factory():
    """The 15-to-1 factory: many noisy T gates, one good T state, or none."""
    fig, ax = canvas(10, 3.5, (0, 20), (-0.6, 6.4))
    ys = [5.0, 4.2, 3.4, 2.6, 1.0]
    for y in ys:
        ax.plot([1.2, 15.0], [y, y], color=INK, lw=1.4, zorder=0)
    ax.text(0.95, ys[0], "0", ha="right", va="center", color=NUMBER)
    ax.text(0.95, ys[1], "1", ha="right", va="center", color=NUMBER)
    ax.text(0.95, ys[2], "2", ha="right", va="center", color=NUMBER)
    ax.text(0.95, ys[3], "3", ha="right", va="center", color=NUMBER)
    ax.text(0.95, ys[4], "14", ha="right", va="center", color=NUMBER)
    ax.text(0.8, 1.8, "⋮", ha="center", va="center")
    box(
        ax,
        3.6,
        3.0,
        2.6,
        5.0,
        "prepare the\nlogical |+⟩\nof a code with\n15 qubits",
        GREY,
        size=9.5,
    )
    box(ax, 10.7, 3.0, 2.6, 5.0, "undo the\npreparation", GREY, size=9.5)
    for y in ys:
        ax.add_patch(
            Rectangle((6.15, y - 0.3), 0.6, 0.6, fc=SOFT[GREEN], ec=GREEN, lw=1.3, zorder=4)
        )
        ax.text(6.45, y, "T", ha="center", va="center", fontsize=10.5, zorder=5)
        error(ax, 7.6, y)
    ax.text(6.95, 5.95, "15 T gates, each with an error p", ha="center", fontsize=10, color=ORANGE)
    for y in ys[1:]:
        ax.add_patch(Rectangle((14.7, y - 0.3), 0.6, 0.6, fc="white", ec=INK, lw=1.3, zorder=4))
        ax.text(15.0, y, "M", ha="center", va="center", fontsize=10, zorder=5)
    arrow(ax, (15.0, ys[0]), (16.1, ys[0]), color=GREEN)
    ax.text(
        16.3,
        ys[0],
        "a T state with\nan error of 35 p³",
        ha="left",
        va="center",
        fontsize=10.5,
        color=GREEN,
    )
    ax.text(
        15.6,
        2.6,
        "is any of them 1?\nthen throw it away",
        ha="left",
        va="center",
        fontsize=10.5,
        color=X,
    )
    save(fig, "factory")


def dynamic():
    """A circuit with a decision, and the paths of its shots."""
    fig, ax = canvas(10, 3.3, (0, 20), (0, 6.6))
    box(ax, 2.3, 4.2, 3.6, 1.7, "make the state,\nmeasure a check", Z)
    box(ax, 7.3, 4.2, 2.8, 1.7, "is the\nresult 1?", ORANGE)
    box(ax, 7.3, 1.2, 2.8, 1.3, "use the state", GREEN)
    arrow(ax, (4.1, 4.2), (5.9, 4.2))
    arrow(ax, (7.3, 3.35), (7.3, 1.85), "no", GREEN, shift=(0.45, 0), size=10.5)
    arrow(ax, (7.3, 5.05), (7.3, 5.9), style="-", color=X)
    arrow(ax, (7.3, 5.9), (2.3, 5.9), "yes: again", X, style="-", shift=(0, 0.16), size=10.5)
    arrow(ax, (2.3, 5.9), (2.3, 5.05), color=X)
    ax.text(10.6, 5.9, "path", fontsize=10.5, color=GREY)
    ax.text(18.9, 5.9, "shots", fontsize=10.5, color=GREY, ha="center")
    for i, (answers, share) in enumerate((("0", "98.6 %"), ("10", "1.4 %"), ("110", "0.02 %"))):
        y = 4.7 - 1.6 * i
        for k, answer in enumerate(answers):
            x = 11.3 + 2.4 * k
            box(ax, x, y, 1.0, 0.9, "", Z)
            color = {"0": GREEN, "1": X}[answer]
            box(ax, x + 1.05, y, 0.7, 0.7, answer, color, weight="bold")
            if k:
                arrow(ax, (x - 0.98, y), (x - 0.52, y))
        ax.text(18.9, y, share, ha="center", va="center", fontsize=11)
    save(fig, "dynamic")


if __name__ == "__main__":
    for draw in (
        course,
        pipeline,
        choice,
        syndrome,
        rep3,
        layouts,
        memory,
        hooks,
        noise,
        matching,
        bounds,
        strata,
        rare,
        curves,
        leakage,
        postselection,
        factory,
        patterns,
        dynamic,
    ):
        draw()
