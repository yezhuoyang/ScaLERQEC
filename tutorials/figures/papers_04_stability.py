"""The figures of papers/04_stability.ipynb."""

import math

from matplotlib.patches import Polygon, Rectangle
from style import GREEN, GREY, INK, LINE, NUMBER, ORANGE, X, Z, arrow, box, canvas, plt, qubit, save

from scalerqec import codes

NEUTRAL = "#eef2f7"


def spacetime():
    """Space and time exchange their roles."""
    fig, ax = canvas(10, 4.6, (-1.3, 21.2), (-2.35, 8.0))
    arrow(ax, (-0.8, 0.0), (-0.8, 5.6), lw=1.3)
    ax.text(-1.12, 2.8, "time", rotation=90, va="center", ha="center", fontsize=10.5, color=GREY)
    # memory
    ax.add_patch(Rectangle((0.6, 0), 3.4, 5.6, fc=NEUTRAL, ec="none"))
    for x in (0.6, 4.0):
        ax.plot([x, x], [0, 5.6], color=Z, lw=4)
    ax.plot([0.6, 4.0], [2.9, 2.9], color=ORANGE, lw=5, zorder=4)
    ax.text(2.3, 3.4, "d faults", ha="center", fontsize=10.5, color=ORANGE)
    ax.text(2.3, 7.0, "memory", ha="center", fontsize=13, weight="bold")
    ax.text(2.3, 6.2, "one patch waits", ha="center", fontsize=10, color=GREY)
    ax.text(
        2.3,
        -1.2,
        "a chain of errors runs\nfrom side to side",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
    )
    # lattice surgery: two patches are joined for a while
    x0 = 6.2
    for a in (x0, x0 + 5.0):
        ax.add_patch(Rectangle((a, 0), 2.2, 5.6, fc=NEUTRAL, ec="none"))
    ax.add_patch(Rectangle((x0 + 2.2, 1.5), 2.8, 2.6, fc=NEUTRAL, ec="none"))
    for a, low, high in (
        (x0, 0, 5.6),
        (x0 + 7.2, 0, 5.6),
        (x0 + 2.2, 0, 1.5),
        (x0 + 2.2, 4.1, 5.6),
        (x0 + 5.0, 0, 1.5),
        (x0 + 5.0, 4.1, 5.6),
    ):
        ax.plot([a, a], [low, high], color=Z, lw=4)
    ax.plot([x0 + 3.6] * 2, [1.5, 4.1], color=ORANGE, lw=5, zorder=4)
    ax.add_patch(
        Rectangle(
            (x0 + 2.45, 1.32), 2.3, 2.96, fc="none", ec=NUMBER, lw=1.5, ls=(0, (4, 2)), zorder=5
        )
    )
    ax.text(x0 + 3.6, 7.0, "lattice surgery", ha="center", fontsize=13, weight="bold")
    ax.text(
        x0 + 3.6,
        6.2,
        "two patches are joined for some rounds",
        ha="center",
        fontsize=10,
        color=GREY,
    )
    ax.text(
        x0 + 3.6,
        -1.2,
        "the product of the new checks is the result,\nand errors can run through time",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
    )
    # stability
    x0 = 15.9
    ax.add_patch(Rectangle((x0, 0.8), 4.6, 3.9, fc=NEUTRAL, ec=NUMBER, lw=1.5, ls=(0, (4, 2))))
    ax.plot([x0 + 1.2] * 2, [0.8, 4.7], color=ORANGE, lw=5, zorder=4)
    ax.text(x0 + 1.55, 2.75, "one fault\nin each round", va="center", fontsize=10.5, color=ORANGE)
    ax.text(x0 + 2.3, 7.0, "stability", ha="center", fontsize=13, weight="bold")
    ax.text(x0 + 2.3, 6.2, "only the middle of it", ha="center", fontsize=10, color=GREY)
    ax.text(
        x0 + 2.3,
        -1.2,
        "a chain of errors runs\nfrom the start to the end",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
    )
    arrow(ax, (13.75, 2.8), (15.55, 2.8), color=NUMBER)
    save(fig, "papers_04_spacetime")


def patch():
    """stability_patch(4): every data qubit is in two Z checks."""
    code = codes.stability_patch(4)
    fig, ax = canvas(9, 4.0, (-1.2, 13.2), (4.35, -1.35))
    at = {q: (q % 4, q // 4) for q in range(16)}
    for matrix, color in (code.hx, X), (code.hz, Z):
        for row in matrix:
            corners = [at[q] for q in row.nonzero()[0].tolist()]
            x, y = (sum(c[k] for c in corners) / len(corners) for k in (0, 1))
            if len(corners) == 2:
                out = (
                    (x + (x == 3) * 0.62 - (x == 0) * 0.62, y)
                    if corners[0][0] == corners[1][0]
                    else (x, y + (y == 3) * 0.62 - (y == 0) * 0.62)
                )
                corners.append(out)
            corners.sort(key=lambda p: math.atan2(p[1] - y, p[0] - x))
            both = 5 in row.nonzero()[0] and color == Z
            ax.add_patch(
                Polygon(corners, fc=color, alpha=0.42 if both else 0.16, ec="none", zorder=1)
            )
    for q, (x, y) in at.items():
        qubit(ax, x, y, q, r=0.21, side=(0, 0.01), size=8.5, fill="#fdd9c5" if q == 5 else "white")
    n_x, n_z = len(code.hx), len(code.hz)
    ax.text(5.6, -0.6, "stability_patch(4)", fontsize=12, family="monospace", va="center")
    ax.text(
        5.6,
        0.35,
        f"16 data qubits, {n_x} X checks (red), {n_z} Z checks (blue)",
        fontsize=11,
        color=GREY,
        va="center",
    )
    ax.text(
        5.6,
        1.5,
        "qubit 5 lies in two Z checks, and so does every qubit.\nIn the product of all Z checks "
        "each Z appears twice:",
        fontsize=11,
        color=INK,
        va="center",
    )
    ax.text(6.4, 2.65, r"$\prod$ (all Z checks) $= +1$", fontsize=15, color=Z, va="center")
    ax.text(
        5.6,
        3.6,
        f"{n_x} + {n_z} − 1 = 16 independent checks: no logical qubit is left",
        fontsize=11,
        color=GREY,
        va="center",
    )
    assert n_x + n_z - 1 == 16 and all(code.hz.sum(0) == 2)
    save(fig, "papers_04_patch")


def reset():
    """What one wrong result does with and without a reset of the ancilla."""
    fig, ax = canvas(10, 4.35, (-3.3, 18.6), (-1.0, 8.55))
    rounds, wrong = range(1, 6), 2
    for x0, title, keeps, distance in ((0, "with reset", 0, 1), (10.2, "without reset", 1, 2)):
        ax.text(x0 + 3.4, 8.0, title, ha="center", fontsize=13, weight="bold")
        for t in rounds:
            x = x0 + 1.7 * (t - 1)
            ax.text(x, 7.0, f"{t}", ha="center", va="center", fontsize=10, color=GREY)
            values = {
                5.8: t == wrong,
                3.6: t == wrong or (keeps and t == wrong + 1),
                1.2: t in (wrong, wrong + distance),
            }
            for y, bad in values.items():
                if y == 1.2:
                    ax.plot(
                        x,
                        y,
                        "o",
                        ms=17,
                        color=X if bad else "white",
                        mec=X if bad else LINE,
                        mew=1.5,
                        zorder=4,
                    )
                else:
                    box(
                        ax, x, y, 1.05, 0.9, "wrong" if bad else "", ORANGE if bad else GREY, size=9
                    )
            arrow(ax, (x, 5.3), (x, 4.1), lw=1.1, color=GREY)
            arrow(ax, (x, 3.1), (x, 1.75), lw=1.1, color=GREY)
            if t < 5:
                if keeps:
                    arrow(ax, (x + 0.35, 5.3), (x + 1.4, 4.1), lw=1.1, color=GREY)
                arrow(ax, (x + 0.35, 3.1), (x + 1.4, 1.7), lw=1.1, color=GREY)
        ax.text(
            x0 + 3.4,
            -0.35,
            ("the two detectors are neighbours in time", "the two detectors are two rounds apart")[
                keeps
            ],
            ha="center",
            va="center",
            fontsize=10.5,
            color=X,
        )
    for y, text in (
        (7.0, "round"),
        (5.8, "result of\nthe ancilla"),
        (3.6, "value of\nthe check"),
        (1.2, "detector"),
    ):
        ax.text(-1.0, y, text, ha="right", va="center", fontsize=10.5, color=INK)
    save(fig, "papers_04_reset")
    assert GREEN


if __name__ == "__main__":
    for draw in (spacetime, patch, reset):
        draw()
    plt.close("all")
