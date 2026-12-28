"""Draws the figures of chapters 11 to 13: programs of logical operations, ways to measure a check,
and the diagnosis.
"""

import numpy as np
from matplotlib.patches import Circle, Rectangle
from style import (
    GREEN,
    GREY,
    INK,
    LINE,
    ORANGE,
    SOFT,
    X,
    Z,
    arrow,
    box,
    canvas,
    check,
    error,
    face,
    qubit,
    save,
)

from scalerqec import codes


def program():
    """A program as a sequence of codes: two blocks, rounds, a gate, and what it does to the
    operators.
    """
    fig, ax = canvas(10, 3.9, (0, 20), (0, 7.8))
    for y, name in ((5.6, "a"), (2.6, "b")):
        ax.plot([1.4, 18.6], [y, y], color=LINE, lw=22, solid_capstyle="round", zorder=1)
        ax.text(0.7, y, name, fontsize=15, weight="bold", ha="center", va="center")
        for x in (3.0, 4.6, 6.2, 11.4, 13.0, 14.6):
            ax.add_patch(
                Rectangle((x - 0.55, y - 0.5), 1.1, 1.0, fc="white", ec=GREY, lw=1.2, zorder=3)
            )
            check(ax, x - 0.22, y, "X", s=0.36, size=8)
            check(ax, x + 0.22, y, "Z", s=0.36, size=8)
    ax.plot([8.8, 8.8], [2.6, 5.6], color=ORANGE, lw=3, zorder=4)
    ax.plot([8.8], [5.6], "o", color=ORANGE, ms=13, zorder=5)
    ax.plot([8.8], [2.6], marker="o", mfc="white", mec=ORANGE, mew=2.5, ms=22, zorder=5)
    ax.plot([8.8], [2.6], marker="+", color=ORANGE, mew=2.5, ms=20, zorder=6)
    ax.text(4.6, 7.0, "p.idle(3)", ha="center", fontsize=11.5, family="monospace")
    ax.text(8.8, 7.0, "p.cx(a, b)", ha="center", fontsize=11.5, family="monospace", color=ORANGE)
    ax.text(13.0, 7.0, "p.idle(3)", ha="center", fontsize=11.5, family="monospace")
    ax.text(17.2, 5.6, "output", ha="center", va="center", fontsize=10.5, color=GREY)
    ax.text(17.2, 2.6, "output", ha="center", va="center", fontsize=10.5, color=GREY)
    ax.text(
        4.6,
        0.9,
        "each round measures the checks\nof the codes that there are now",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
    )
    ax.text(
        8.8,
        0.9,
        "a gate only changes\nwhich checks these are",
        ha="center",
        va="center",
        fontsize=10,
        color=ORANGE,
    )
    ax.text(
        13.0,
        0.9,
        "so the package knows which\noutcomes must be equal",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
    )
    save(fig, "program")


def patch(ax, x0, y0, rows, columns, step=0.62):
    """The surface code of the package, with its checks as coloured faces.

    Data qubit (row r, column c) has the number r * columns + c.
    """
    code = codes.surface_code(rows, columns)
    middle = np.array([columns - 1, rows - 1]) / 2
    for kind, matrix in (("X", code.hx), ("Z", code.hz)):
        for row in matrix:
            corners = sorted((int(q) % columns, int(q) // columns) for q in np.flatnonzero(row))
            if len(corners) == 2:  # at the border: half a face
                (c1, r1), (c2, r2) = corners
                out = (
                    (0.4 * np.sign(c1 - middle[0]), 0)
                    if c1 == c2
                    else (0, 0.4 * np.sign(r1 - middle[1]))
                )
                corners = [
                    (c1, r1),
                    (c1 + out[0], r1 + out[1]),
                    (c2 + out[0], r2 + out[1]),
                    (c2, r2),
                ]
            else:
                corners = [corners[i] for i in (0, 1, 3, 2)]
            face(ax, [(x0 + step * c, y0 - step * r) for c, r in corners], kind, alpha=0.45)
    for q in range(code.n):
        qubit(ax, x0 + step * (q % columns), y0 - step * (q // columns), r=0.09)


def surgery():
    """Two patches, joined for some rounds by a column of new qubits, and apart again."""
    fig, ax = canvas(10, 3.9, (0, 20), (0, 7.8))
    y = 5.2
    patch(ax, 1.1, y, 3, 3)
    patch(ax, 3.9, y, 3, 3)
    patch(ax, 7.9, y, 3, 7)
    ax.add_patch(
        Rectangle((9.44, 3.55), 0.64, 2.05, fc="none", ec=ORANGE, lw=1.8, ls="--", zorder=6)
    )
    patch(ax, 14.4, y, 3, 3)
    patch(ax, 17.2, y, 3, 3)
    arrow(ax, (5.75, 4.6), (7.2, 4.6))
    arrow(ax, (12.4, 4.6), (13.8, 4.6))
    ax.text(3.1, 6.7, "two codes", ha="center", fontsize=12, weight="bold")
    ax.text(9.75, 6.7, "one code, for d rounds", ha="center", fontsize=12, weight="bold")
    ax.text(16.4, 6.7, "two codes", ha="center", fontsize=12, weight="bold")
    ax.text(
        9.75,
        2.7,
        "new data qubits, and new checks across them.\nThe product of some new checks is "
        "the\nproduct of the two logical operators",
        ha="center",
        va="center",
        fontsize=10,
        color=ORANGE,
    )
    ax.text(
        3.1,
        2.7,
        "the logical operators are\nmeasured by nobody",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
    )
    ax.text(
        16.4,
        2.7,
        "the new qubits are measured.\nOnly the product is known now",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
    )
    ax.text(
        10,
        0.9,
        'p.surgery("ZZ", a, b, rounds=d)',
        ha="center",
        va="center",
        fontsize=12,
        family="monospace",
    )
    save(fig, "surgery")


def guarantees():
    """The layers between a program and its number, and what holds each of them."""
    fig, ax = canvas(10, 4.7, (0, 20), (0, 9.4))
    rows = (
        ("your program", "p.cx(a, b)", "", GREY),
        (
            "codes that change",
            "checks before and after",
            "each gate and surgery: linear algebra, or it is refused",
            GREEN,
        ),
        (
            "circuit",
            "gates, detectors, observables",
            "the same stabilizer flows as on perfect logical qubits: proved, and Stim must agree",
            GREEN,
        ),
        (
            "noise",
            "every fault with its probability",
            "the kernel of the sampler is proved in Lean, the rest is tested against Stim",
            GREEN,
        ),
        (
            "logical error rate",
            "a number and its interval",
            "measured, and checked by a second method that works in another way",
            Z,
        ),
    )
    for i, (name, content, why, color) in enumerate(rows):
        y = 8.5 - 1.85 * i
        box(ax, 3.4, y, 6.2, 1.15, f"{name}\n{content}", color, size=10)
        if i:
            arrow(ax, (3.4, y + 1.25), (3.4, y + 0.62))
            ax.text(7.2, y, why, va="center", fontsize=10.5, color=INK)
    save(fig, "guarantees")


def wires(ax, x0, x1, ys, names=None):
    for i, y in enumerate(ys):
        ax.plot([x0, x1], [y, y], color=LINE, lw=1.3, zorder=1)
        if names:
            ax.text(x0 - 0.12, y, names[i], ha="right", va="center", fontsize=8.5, color=GREY)


def cx(ax, x, control, target, color=INK):
    ax.plot([x, x], [control, target], color=color, lw=1.5, zorder=3)
    ax.plot([x], [control], "o", color=color, ms=5.5, zorder=4)
    ax.plot([x], [target], "o", mfc="white", mec=color, mew=1.5, ms=9, zorder=4)
    ax.plot([x], [target], "+", color=color, mew=1.5, ms=8, zorder=5)


def gadgets():
    """Four ways to measure the same X check on four qubits.

    The orange fault is the same everywhere.
    """
    fig, ax = canvas(10, 4.9, (0, 20), (0, 9.8))
    data = [8.0, 7.3, 6.6, 5.9]
    titles = ("standard", "flag", "cat state (shor)", "whole block (steane)")
    for i, title in enumerate(titles):
        ax.text(2.6 + 4.95 * i, 9.1, title, ha="center", fontsize=12, weight="bold")
    # one ancilla
    x0 = 0.8
    wires(ax, x0, x0 + 3.6, data + [4.6], ["1", "2", "3", "4", "ancilla"][:4] + [""])
    ax.text(x0 + 0.05, 4.13, "ancilla +", fontsize=8.5, color=GREY)
    for j, y in enumerate(data):
        cx(ax, x0 + 0.6 + 0.75 * j, 4.6, y, ORANGE if j > 1 else INK)
    error(ax, x0 + 1.72, 4.6)
    # a flag
    x0 = 5.75
    wires(ax, x0, x0 + 3.9, data + [4.6, 3.7])
    ax.text(x0 + 1.05, 4.13, "ancilla +", fontsize=8.5, color=GREY)
    ax.text(x0 + 0.05, 3.15, "flag 0", fontsize=8.5, color=GREEN)
    for x, y in zip((0.35, 1.45, 2.05, 3.15), data):
        cx(ax, x0 + x, 4.6, y, ORANGE if x > 1.8 else INK)
    cx(ax, x0 + 0.9, 4.6, 3.7, GREEN)
    cx(ax, x0 + 2.6, 4.6, 3.7, ORANGE)
    error(ax, x0 + 1.75, 4.6)
    ax.add_patch(Rectangle((x0 + 3.45, 3.45), 0.5, 0.5, fc=SOFT[ORANGE], ec=ORANGE, zorder=5))
    ax.text(x0 + 3.7, 3.7, "1", ha="center", va="center", fontsize=9, color=ORANGE, zorder=6)
    # a cat state
    x0, cat = 10.7, [4.9, 4.4, 3.9, 3.4]
    wires(ax, x0, x0 + 3.7, data + cat)
    ax.add_patch(Rectangle((x0 - 0.15, 3.15), 0.75, 2.0, fc=SOFT[GREEN], ec=GREEN, zorder=2))
    ax.text(
        x0 + 0.22, 4.15, "cat\nstate", ha="center", va="center", fontsize=8.5, color=GREEN, zorder=3
    )
    for j, (y, c) in enumerate(zip(data, cat)):
        cx(ax, x0 + 1.15 + 0.62 * j, c, y, ORANGE if j == 2 else INK)
    error(ax, x0 + 2.08, 3.9)
    # an encoded block
    x0 = 15.65
    wires(ax, x0, x0 + 3.7, data + cat)
    ax.add_patch(Rectangle((x0 - 0.15, 3.15), 0.95, 2.0, fc=SOFT[Z], ec=Z, zorder=2))
    ax.text(
        x0 + 0.32, 4.15, "code\nstate", ha="center", va="center", fontsize=8.5, color=Z, zorder=3
    )
    for j, (y, c) in enumerate(zip(data, cat)):
        cx(ax, x0 + 1.35 + 0.55 * j, c, y, ORANGE if j == 2 else INK)
    error(ax, x0 + 2.2, 3.9)
    notes = (
        "one fault on the ancilla\nreaches two data qubits",
        "the same, but\nthe flag sees it",
        "no ancilla touches two\ndata qubits: one fault,\none error",
        "the same, and one readout\nof the block gives all\nchecks at once",
    )
    for i, note in enumerate(notes):
        ax.text(2.6 + 4.95 * i, 1.7, note, ha="center", va="center", fontsize=10, color=INK)
    save(fig, "gadgets")


def sorting():
    """What becomes of the shots with post-selection, and what the two numbers are."""
    fig, ax = canvas(10, 3.3, (0, 20), (0, 6.6))
    box(ax, 2.6, 3.3, 4.2, 1.5, "all shots", GREY, size=12)
    box(ax, 9.6, 5.0, 4.8, 1.5, "kept", GREEN, size=12)
    box(ax, 9.6, 1.6, 4.8, 1.5, "discarded", GREY, size=12)
    box(ax, 17.0, 5.75, 4.6, 1.1, "right", GREEN, size=11)
    box(ax, 17.0, 4.1, 4.6, 1.1, "wrong", X, size=11)
    arrow(ax, (4.75, 3.7), (7.1, 4.8))
    arrow(ax, (4.75, 2.9), (7.1, 1.8))
    arrow(ax, (12.05, 5.2), (14.6, 5.7))
    arrow(ax, (12.05, 4.8), (14.6, 4.2))
    ax.text(5.5, 5.35, "nothing suspicious", fontsize=10, ha="center", color=GREEN)
    ax.text(5.5, 1.35, "postselect=...", fontsize=10, ha="center", family="monospace", color=GREY)
    ax.text(
        17.0,
        2.6,
        "answer.ler = wrong / kept\nanswer.kept = kept / all shots",
        fontsize=11,
        ha="center",
        va="center",
        family="monospace",
        linespacing=1.7,
    )
    save(fig, "sorting")


def core():
    """A failing shot, and what is left of it if every fault without influence is taken away."""
    fig, ax = canvas(10, 3.6, (0, 20), (0, 7.2))
    faults = {(0, 2), (2, 2), (3, 2)}  # along logical X: with two the decoder would be right
    bystanders = {(0, 0), (4, 4), (0, 4)}
    for panel, x0 in ((0, 1.3), (1, 8.1), (2, 14.9)):
        for r in range(5):
            for c in range(5):
                qubit(ax, x0 + 0.95 * c, 1.6 + 0.95 * r, r=0.11)
        shown = faults | (
            bystanders if panel == 0 else bystanders - {(0, 4)} if panel == 1 else set()
        )
        for c, r in shown:
            error(ax, x0 + 0.95 * c, 1.6 + 0.95 * r, color=X if (c, r) in faults else ORANGE)
        if panel == 1:  # the one that was taken away
            ax.add_patch(
                Circle((x0, 1.6 + 0.95 * 4), 0.34, fc="none", ec=ORANGE, lw=1.6, ls="--", zorder=6)
            )
        if panel == 2:
            ax.plot([x0, x0 + 3.8], [1.6 + 1.9] * 2, color=X, lw=7, alpha=0.25, zorder=2)
    ax.text(3.2, 6.4, "a shot that fails", ha="center", fontsize=12, weight="bold")
    ax.text(
        10.0,
        6.4,
        "take one fault away: does it still fail?",
        ha="center",
        fontsize=12,
        weight="bold",
    )
    ax.text(16.8, 6.4, "the core", ha="center", fontsize=12, weight="bold")
    arrow(ax, (5.9, 3.5), (7.4, 3.5))
    arrow(ax, (12.7, 3.5), (14.2, 3.5))
    ax.text(3.2, 0.7, "six faults", ha="center", fontsize=10.5, color=GREY)
    ax.text(
        10.0,
        0.7,
        "yes: it was a bystander. Take the next one",
        ha="center",
        fontsize=10.5,
        color=GREY,
    )
    ax.text(16.8, 0.7, "take away one: the decoder is right", ha="center", fontsize=10.5, color=X)
    save(fig, "core")


def loop():
    """Measure, read, change, compare."""
    fig, ax = canvas(10, 2.3, (0, 20), (0, 4.6))
    steps = (
        ("check", "is it the right\nexperiment?", GREY),
        ("diagnose", "why does it fail?", Z),
        ("change", "one thing that the\ndiagnosis points to", ORANGE),
        ("compare", "is it better, or\nis it chance?", GREEN),
    )
    for i, (name, text, color) in enumerate(steps):
        x = 2.5 + 5.0 * i
        box(ax, x, 2.7, 3.9, 1.9, f"{name}\n{text}", color, size=10.5)
        if i:
            arrow(ax, (x - 3.0, 2.7), (x - 2.05, 2.7))
    arrow(ax, (17.5, 1.7), (17.5, 0.8), style="-")
    arrow(ax, (17.5, 0.8), (7.5, 0.8), style="-")
    arrow(ax, (7.5, 0.8), (7.5, 1.65))
    save(fig, "loop")


if __name__ == "__main__":
    for draw in (program, surgery, guarantees, gadgets, sorting, core, loop):
        draw()
