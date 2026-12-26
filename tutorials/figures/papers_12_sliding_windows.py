"""The figures of papers/12_sliding_windows.ipynb.

The matrix is the one of the circuit in the notebook.
"""

import itertools

import numpy as np
from matplotlib.patches import Circle, Rectangle
from style import GREEN, GREY, INK, LINE, ORANGE, PALE, SOFT, X, arrow, box, canvas, plt, save

from scalerqec import CustomNoiseModel, codes
from scalerqec.bp_osd import by_detectors


def stream():
    """When the answers come: all rounds at once, and in windows of three rounds of which one is
    kept.
    """
    fig, ax = canvas(10, 4.15, (-5.6, 14.4), (-0.75, 7.55))
    rounds, h = 9, 0.5
    for t in range(rounds):
        ax.add_patch(Rectangle((t + 0.04, 6.35), 0.92, 0.6, fc=PALE, ec=LINE, lw=1.0))
        ax.text(t + 0.5, 6.65, str(t), ha="center", va="center", fontsize=10, color=INK)
    ax.text(-0.3, 6.65, "rounds of checks", ha="right", va="center", fontsize=10.5)
    arrow(ax, (0, 7.25), (13.9, 7.25), color=GREY)
    ax.text(13.9, 6.9, "time", ha="right", va="center", fontsize=10, color=GREY)
    ax.text(-0.3, 5.45, "all rounds at once", ha="right", va="center", fontsize=10.5)
    ax.plot([0, rounds], [5.45] * 2, color=LINE, lw=1.6, ls=(0, (3, 2)))
    ax.text(
        rounds / 2,
        5.45,
        "wait",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
        bbox={"fc": "white", "ec": "none", "pad": 3},
    )
    ax.add_patch(
        Rectangle((rounds + 0.04, 5.45 - 0.35), 3.4, 0.7, fc=SOFT[GREEN], ec=GREEN, lw=1.4)
    )
    ax.text(rounds + 1.74, 5.45, "one large problem", ha="center", va="center", fontsize=9.5)
    ax.text(
        -0.3,
        2.35,
        "windows of three rounds,\nof which one is kept",
        ha="right",
        va="center",
        fontsize=10.5,
        linespacing=1.4,
    )
    for start in range(rounds - 2):
        y = 4.45 - 0.62 * start
        last = start == rounds - 3
        for t in range(start, start + 3):
            keep = t == start or last
            ax.add_patch(
                Rectangle(
                    (t + 0.04, y - h / 2),
                    0.92,
                    h,
                    fc=SOFT[GREEN] if keep else SOFT[ORANGE],
                    ec=GREEN if keep else ORANGE,
                    lw=1.4,
                )
            )
            ax.text(
                t + 0.5,
                y - 0.01,
                "keep" if keep else "look",
                ha="center",
                va="center",
                fontsize=8.5,
                color=GREEN if keep else ORANGE,
            )
        text = "rounds 6, 7 and 8 are decided" if last else f"round {start} is decided"
        ax.text(start + 3.2, y, text, ha="left", va="center", fontsize=9, color=GREY)
    ax.text(4.4, -0.3, "", ha="center")
    save(fig, "papers_12_stream")


def matrix():
    """Which detectors each error flips, sorted by time, with two windows."""
    p = 0.003
    noise = CustomNoiseModel(
        after={"two-qubit gate": f"DEPOLARIZE2({p})", "reset": f"FLIP({p})"},
        before={"measurement": f"FLIP({p})"},
        idle={"two-qubit gate": f"DEPOLARIZE1({p})", "any": ""},
    )
    model = noise.apply(
        codes.bicycle_code("[[72,12,6]]").memory(6, "Z", detectors="Z", ideal="end")
    ).detector_error_model()
    place = model.get_detector_coordinates()
    rounds = np.array([place[d][1] for d in range(model.num_detectors)], int)
    order = np.argsort(rounds, kind="stable")
    row = np.empty_like(order)
    row[order] = np.arange(len(order))
    columns = [list(detectors) for detectors in by_detectors(model)]
    assert all(np.ptp(rounds[c]) <= 1 for c in columns)
    columns.sort(key=lambda c: (rounds[c].min(), rounds[c].max(), sorted(row[c])))
    begin = np.array([rounds[c].min() for c in columns])
    size, per = len(columns), 36
    print(f"{model.num_detectors} detectors, {size} errors, per round {np.bincount(begin)}")
    image = np.zeros((model.num_detectors, size))
    for k, c in enumerate(columns):
        image[row[c], k] = 1
    # Several columns share a pixel.
    group = 4
    image = np.pad(image, ((0, 0), (0, -size % group))).reshape(len(image), -1, group).max(2)
    fig = plt.figure(figsize=(10, 4.3))
    ax = fig.add_axes((0.105, 0.15, 0.875, 0.75))
    ax.imshow(
        np.where(image[..., None] > 0, 0.1, 1.0) * np.ones(3),
        extent=(0, size, model.num_detectors, 0),
        aspect="auto",
        interpolation="nearest",
        zorder=1,
    )
    edges = np.concatenate([[0], np.cumsum(np.bincount(begin, minlength=7))])
    for start, _dy in (0, 0), (1, 0):
        left, middle, right = edges[start], edges[start + 1], edges[start + 3]
        top, bottom = per * start, per * (start + 3)
        solid = start == 0
        if solid:
            ax.add_patch(
                Rectangle(
                    (left, top),
                    middle - left,
                    bottom - top,
                    fc=GREEN,
                    alpha=0.20,
                    ec="none",
                    zorder=2,
                )
            )
            ax.add_patch(
                Rectangle(
                    (middle, top),
                    right - middle,
                    bottom - top,
                    fc=ORANGE,
                    alpha=0.16,
                    ec="none",
                    zorder=2,
                )
            )
        ax.add_patch(
            Rectangle(
                (left, top),
                right - left,
                bottom - top,
                fc="none",
                ec=INK,
                lw=2.0,
                ls="-" if solid else (0, (4, 2)),
                zorder=3,
            )
        )
    for t in range(1, 7):
        ax.axhline(per * t, color=LINE, lw=0.7, zorder=0.5)
    ax.text(
        edges[3] + 25,
        12,
        "window 0. Green: errors that begin in round 0 and are kept",
        fontsize=10.5,
        va="center",
    )
    ax.text(
        edges[4] + 25, per + 14, "window 1 (dashed), one round later", fontsize=10.5, va="center"
    )
    ax.set(
        xlim=(-4, size + 4),
        ylim=(model.num_detectors + 1, -1),
        xticks=[(a + b) / 2 for a, b in itertools.pairwise(edges) if b > a],
    )
    ax.set_xticklabels([f"{b - a}" for a, b in itertools.pairwise(edges) if b > a], fontsize=10)
    ax.set_yticks([per * (t + 0.5) for t in range(7)])
    ax.set_yticklabels([f"round {t}" for t in range(7)], fontsize=10)
    ax.tick_params(length=0)
    ax.set_xlabel(
        "errors, sorted by the round in which they begin, and how many there are", fontsize=10.5
    )
    ax.set_title("36 detectors for each round. A dot: this error flips this detector", fontsize=11)
    save(fig, "papers_12_matrix")


def lookahead():
    """Two errors in a chain of five qubits that a decoder without overlap gets wrong."""
    fig, ax = canvas(10, 4.75, (-1.55, 21.35), (-3.55, 7.3))
    checks, layers = 4, 6

    def panel(x0, title, note, seen):
        ax.text(x0 + 2, 6.75, title, ha="center", fontsize=11.5, weight="bold")
        ax.text(
            x0 + 2,
            -2.35,
            note,
            ha="center",
            va="center",
            fontsize=9.5,
            color=GREY,
            linespacing=1.45,
        )
        for t in range(layers):
            ax.plot([x0 - 0.5, x0 + 4.5], [t, t], color=LINE, lw=1.2, zorder=0)
        for c in range(checks):
            ax.plot([x0 + c + 0.5] * 2, [0, layers - 1 + 0.35], color=LINE, lw=1.2, zorder=0)
        for low, high, color in seen:
            ax.add_patch(
                Rectangle(
                    (x0 - 0.62, low - 0.42),
                    5.24,
                    high - low + 0.84,
                    fc=SOFT[color],
                    ec=color,
                    lw=1.3,
                    zorder=-1,
                )
            )
        for q in range(5):
            ax.text(x0 + q, -0.85, str(q), ha="center", va="center", fontsize=9.5, color="#8e24d0")

    def dots(x0, lit, pale=()):
        for t in range(layers):
            for c in range(checks):
                fc = X if (c, t) in lit else "white"
                ax.add_patch(
                    Circle(
                        (x0 + c + 0.5, t),
                        0.17,
                        fc=fc,
                        ec=GREY if fc == "white" else X,
                        lw=1.1,
                        zorder=5,
                        alpha=0.35 if (c, t) in pale else 1,
                    )
                )

    def flip(x0, q, t, color, shift=0.0):
        ax.plot(
            [x0 + q - 0.5, x0 + q + 0.5],
            [t + shift] * 2,
            color=color,
            lw=5,
            zorder=3,
            solid_capstyle="butt",
        )

    lit = {(1, 2), (1, 3), (2, 2), (3, 2)}
    panel(
        0,
        "what happened",
        "Orange: check 1 is read wrongly in round 2,\nand qubit 3 is flipped in the same "
        "round.\nRed: the detectors that fire",
        [],
    )
    dots(0, lit)
    flip(0, 3, 2, ORANGE)
    ax.plot([1.5, 1.5], [2, 3], color=ORANGE, lw=5, zorder=3, solid_capstyle="butt")
    panel(
        7.7,
        "no overlap: rounds 0 to 2, then 3 to 5",
        "The first window flips back qubits 2 and 4, the\nsecond one 0 and 1. With the flip of "
        "qubit 3\nall five are flipped: a logical error",
        [(0, 2, GREEN), (3, 5, GREEN)],
    )
    dots(7.7, lit)
    for q, t in (2, 2), (4, 2), (0, 3), (1, 3):
        flip(7.7, q, t, GREEN)
    panel(
        15.4,
        "overlap: rounds 2 to 4",
        "Round 2 is decided when round 3 is known.\nNow the wrong reading is the "
        "cheaper\nexplanation, and it is the right one",
        [(3, 4, ORANGE), (2, 2, GREEN)],
    )
    dots(15.4, lit)
    flip(15.4, 3, 2, GREEN)
    ax.plot([16.9, 16.9], [2, 3], color=GREEN, lw=5, zorder=3, solid_capstyle="butt")
    for t in range(layers):
        ax.text(-0.85, t, str(t), ha="center", va="center", fontsize=9.5, color=GREY)
    ax.text(-1.33, 2.5, "round", rotation=90, ha="center", va="center", fontsize=10, color=GREY)
    ax.text(-0.72, -0.85, "qubit", ha="right", va="center", fontsize=10, color="#8e24d0")
    save(fig, "papers_12_lookahead")


def handover():
    """What one window does with the detectors of its rounds."""
    fig, ax = canvas(10, 2.75, (0, 20), (-0.1, 5.4))
    box(ax, 2.35, 2.9, 4.1, 1.9, "1. Look\nat the detectors of\nthree rounds", GREY, size=10.5)
    box(
        ax,
        7.45,
        2.9,
        4.1,
        1.9,
        "2. Decode\nwith the errors that\nbegin in these rounds",
        GREY,
        size=10.5,
    )
    box(ax, 12.55, 2.9, 4.1, 1.9, "3. Keep\nonly what begins\nin the first round", GREEN, size=10.5)
    box(
        ax,
        17.65,
        2.9,
        4.1,
        1.9,
        "4. Flip\nall detectors that these\nerrors explain",
        ORANGE,
        size=10.5,
    )
    for x in (4.4, 9.5, 14.6):
        arrow(ax, (x + 0.05, 2.9), (x + 0.95, 2.9))
    ax.plot([17.65, 17.65, 2.35], [1.9, 0.75, 0.75], color=INK, lw=1.5)
    arrow(ax, (2.35, 0.75), (2.35, 1.9))
    ax.text(10, 0.32, "one round later", ha="center", va="center", fontsize=10.5, color=GREY)
    ax.text(
        10,
        4.75,
        "The next window finds a history in which the kept errors never happened",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
    )
    save(fig, "papers_12_handover")


if __name__ == "__main__":
    stream()
    matrix()
    lookahead()
    handover()
