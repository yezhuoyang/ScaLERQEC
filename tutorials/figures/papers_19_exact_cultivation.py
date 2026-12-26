"""The figures of papers/19_exact_cultivation.ipynb."""

from matplotlib.patches import Circle, Polygon, Rectangle
from style import (
    GREEN,
    GREY,
    INK,
    LINE,
    NUMBER,
    ORANGE,
    SOFT,
    X,
    Z,
    arrow,
    box,
    canvas,
    error,
    plt,
    qubit,
    save,
)

PLACES = {  # the qubits as in the circuit; both coordinates are those of a triangular lattice
    0: (0, 0),
    3: (1, 1),
    7: (2, 1),
    9: (2, 3),
    11: (3, 0),
    13: (3, 2),
    15: (3, 4),
    17: (4, 0),
    19: (4, 2),
    21: (4, 4),
    23: (4, 6),
    25: (5, 1),
    27: (5, 3),
    29: (5, 5),
    32: (6, 1),
    34: (6, 3),
    36: (7, 0),
    38: (7, 2),
    40: (8, 0),
    1: (0, 1),
    2: (1, 0),
    6: (2, 0),
    8: (2, 2),
    12: (3, 1),
    18: (4, 1),
}
SMALL = [0, 3, 7, 9, 11, 13, 17]
LARGE = [*SMALL, 15, 19, 21, 23, 25, 27, 29, 32, 34, 36, 38, 40]
FACES = {
    (0, 3, 7, 11): Z,
    (3, 9, 13, 7): X,
    (7, 13, 19, 25, 17, 11): GREEN,
    (9, 15, 21, 27, 19, 13): Z,
    (15, 23, 29, 21): X,
    (17, 25, 32, 36): Z,
    (19, 27, 34, 38, 32, 25): X,
    (21, 29, 34, 27): GREEN,
    (32, 38, 40, 36): GREEN,
}
SMALL_FACES = {(0, 3, 7, 11): Z, (3, 9, 13, 7): X, (7, 13, 17, 11): GREEN}
PAIRS = [(15, 23), (19, 25), (21, 29), (32, 38), (27, 34), (36, 40)]


def place(q, s=1.0, x0=0.0, y0=0.0):
    x, y = PLACES[q]
    return x0 + s * x, y0 + s * 0.8 * y


def patch(ax, x0, y0, s, large, alpha=0.2, dots=True, lw=1.0):
    """The triangle of distance 3 or 5."""
    faces = FACES if large else SMALL_FACES
    for f in faces:
        ax.add_patch(
            Polygon([place(q, s, x0, y0) for q in f], fc=faces[f], alpha=alpha, ec="none", zorder=2)
        )
        ax.add_patch(Polygon([place(q, s, x0, y0) for q in f], fc="none", ec=INK, lw=lw, zorder=3))
    if dots:
        for q in LARGE if large else SMALL:
            ax.add_patch(
                Circle(
                    place(q, s, x0, y0),
                    0.09 if s < 0.6 else 0.13,
                    fc="white",
                    ec=INK,
                    lw=1,
                    zorder=5,
                )
            )


def stages():
    """Injection, check, growth, check, escape: the code grows, and every alarm ends the attempt."""
    fig, ax = canvas(10, 4.3, (-0.2, 20.6), (-1.5, 7.35))
    names = (
        ("inject", "one T gate makes\nthe state in a code\nof 7 qubits", ORANGE),
        ("check", "is it really T|+⟩?\nask twice, with\n6 helper qubits", GREEN),
        ("grow", "to 19 qubits, then\nmeasure all checks\nthree times", Z),
        ("check again", "the same question\nto the larger code", GREEN),
        ("escape", "into a large surface\ncode, before the\nnext error comes", GREY),
    )
    for i, (name, text, color) in enumerate(names):
        x = 2.0 + 4.1 * i
        box(ax, x, 3.95, 3.5, 5.9, "", color)
        ax.text(
            x,
            3.05,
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
            1.95,
            text,
            ha="center",
            va="center",
            fontsize=9.2,
            color=INK,
            zorder=6,
            linespacing=1.4,
        )
        if i < 4:
            arrow(ax, (x + 1.77, 5.2), (x + 2.33, 5.2))
            arrow(ax, (x, 0.98), (x, -0.1), color=X, lw=1.4)
            ax.text(x + 0.2, 0.45, "alarm", va="center", fontsize=9, color=X)
    s = 0.36
    patch(ax, 2.0 - 2 * s, 4.3, s, False)
    ax.plot(
        *place(3, s, 2.0 - 2 * s, 4.3),
        marker=(5, 1, 0),
        ms=17,
        color=ORANGE,
        mec="white",
        mew=0.8,
        zorder=7,
    )
    patch(ax, 6.1 - 2 * s, 4.3, s, False)
    ax.text(6.1, 6.2, "T|+⟩ ?", ha="center", fontsize=11, color=GREEN, weight="bold", zorder=6)
    patch(ax, 10.2 - 4 * s, 4.3, s, True, alpha=0.1)
    ax.add_patch(
        Polygon(
            [place(q, s, 10.2 - 4 * s, 4.3) for q in (0, 9, 17)],
            fc=ORANGE,
            alpha=0.55,
            ec="none",
            zorder=4,
        )
    )
    patch(ax, 14.3 - 4 * s, 4.3, s, True)
    ax.text(15.35, 6.2, "T|+⟩ ?", ha="center", fontsize=11, color=GREEN, weight="bold", zorder=6)
    ax.add_patch(Rectangle((17.2, 3.95), 2.4, 2.4, fc="white", ec=INK, lw=1.2, zorder=4))
    for k in range(1, 12):
        ax.plot([17.2 + 0.2 * k] * 2, [3.95, 6.35], color=LINE, lw=0.6, zorder=4)
        ax.plot([17.2, 19.6], [3.95 + 0.2 * k] * 2, color=LINE, lw=0.6, zorder=4)
    ax.add_patch(
        Polygon(
            [(17.2, 3.95), (18.0, 3.95), (17.6, 4.6)],
            fc=ORANGE,
            alpha=0.75,
            ec=INK,
            lw=0.8,
            zorder=6,
        )
    )
    ax.plot([0.6, 15.9], [-0.35, -0.35], color=X, lw=2.2)
    ax.text(
        8.3,
        -1.0,
        "any alarm: throw the state away and start again",
        ha="center",
        va="center",
        fontsize=11,
        color=X,
    )
    ax.text(
        18.4,
        0.45,
        "not sure enough?\nThrow away, too.",
        ha="center",
        va="center",
        fontsize=9.2,
        color=X,
        linespacing=1.4,
    )
    save(fig, "papers_19_stages")


def codes():
    """The two color codes, one inside the other, with the numbers of the qubits, and the Bell pairs
    that make the larger one.
    """
    fig, ax = canvas(10, 4.6, (-0.7, 16.6), (-0.75, 7.2))
    s, y = 1.25, 0.15
    patch(ax, 0, y, s, True, alpha=0.16, dots=False)
    ax.add_patch(
        Polygon(
            [place(q, s, 0, y) for q in (0, 3, 9, 13, 17, 11)],
            fc="none",
            ec=ORANGE,
            lw=4,
            zorder=4,
            joinstyle="round",
        )
    )
    for a, b in PAIRS:
        (xa, ya), (xb, yb) = place(a, s, 0, y), place(b, s, 0, y)
        ax.plot(
            [xa, xb], [ya, yb], color=NUMBER, lw=9, alpha=0.28, solid_capstyle="round", zorder=4
        )
    for q in LARGE:
        qubit(ax, *place(q, s, 0, y), q, r=0.27, side=(0, -0.01), size=9)
    ax.text(5.0, -0.5, "side of 5 qubits: distance 5", ha="center", fontsize=10, color=GREY)
    x = 10.9
    ax.text(
        x,
        6.3,
        "Each colored face is an X check and\na Z check on its corners.",
        fontsize=10.5,
        va="center",
        linespacing=1.4,
    )
    ax.plot([x, x + 0.75], [4.95, 4.95], color=ORANGE, lw=4)
    ax.text(
        x + 1.05,
        4.95,
        "the first code: 7 qubits,\n3 faces, distance 3",
        fontsize=10.5,
        va="center",
        linespacing=1.4,
    )
    ax.plot(
        [x + 0.1, x + 0.65], [3.55, 3.55], color=NUMBER, lw=9, alpha=0.28, solid_capstyle="round"
    )
    ax.text(
        x + 1.05,
        3.55,
        "12 more qubits, prepared\nas 6 Bell pairs",
        fontsize=10.5,
        va="center",
        linespacing=1.4,
    )
    ax.text(
        x,
        1.55,
        "together: 19 qubits, 9 faces,\ndistance 5. The logical state\nstays the same.",
        fontsize=10.5,
        va="center",
        linespacing=1.4,
    )
    save(fig, "papers_19_codes")


def check():
    """How the parity of seven qubits is collected in one, and that everything is run backwards
    after that.
    """
    fig, ax = canvas(10, 3.8, (-0.6, 18.75), (-1.05, 6.2))
    s, y = 1.55, 0.35
    patch(ax, 0, y, s, False, alpha=0.1, dots=False, lw=0.7)
    for q in (*SMALL, 1, 2, 6, 8, 12, 18):
        helper = q not in SMALL
        px, py = place(q, s, 0, y)
        qubit(
            ax,
            px,
            py,
            q,
            r=0.24 if helper else 0.29,
            fill="#e9e9e9" if helper else "white",
            side=(0, -0.01),
            size=8.5,
        )
        if q == 7:  # here the parity is collected
            ax.add_patch(Circle((px, py), 0.36, fc="none", ec=GREEN, lw=2.6, zorder=5))
    for k, pairs in enumerate(
        (
            ((0, 1), (3, 2), (7, 6), (9, 8), (11, 12), (17, 18)),
            ((1, 3), (8, 7), (18, 12)),
            ((3, 7), (13, 12)),
            ((12, 7),),
        )
    ):
        for a, b in pairs:
            (xa, ya), (xb, yb) = place(a, s, 0, y), place(b, s, 0, y)
            d = ((xb - xa) ** 2 + (yb - ya) ** 2) ** 0.5
            u, v = (xb - xa) / d, (yb - ya) / d
            arrow(
                ax,
                (xa + 0.3 * u, ya + 0.3 * v),
                (xb - 0.3 * u, yb - 0.3 * v),
                color=(ORANGE, Z, X, GREEN)[k],
                lw=2,
            )
    ax.text(
        3.1,
        -0.75,
        "white: data qubits, grey: helpers, ring: the centre",
        ha="center",
        fontsize=10,
        color=GREY,
    )
    for k, (color, name) in enumerate(
        ((ORANGE, "step 1"), (Z, "step 2"), (X, "step 3"), (GREEN, "step 4"))
    ):
        ax.plot([5.6, 6.1], [5.75 - 0.55 * k] * 2, color=color, lw=2.4)
        ax.text(6.25, 5.75 - 0.55 * k, name, va="center", fontsize=9.5)
    x0 = 7.6
    steps = (
        ("T†", 0.9, GREEN, 0.9),
        ("collect\nthe parity", 1.9, Z, 1.6),
        ("measure\nqubit 7", 1.7, X, 1.6),
        ("the same\nbackwards", 1.9, Z, 1.6),
        ("T", 0.9, GREEN, 0.9),
        ("measure\nthe helpers", 2.0, X, 1.6),
    )
    x = x0
    for _i, (text, w, color, h) in enumerate(steps):
        box(ax, x + w / 2, 3.3, w, h, text, color, size=9.3)
        x += w + 0.22
    ax.text(x0, 5.4, "The whole double check, from left to right:", fontsize=10.5, va="center")
    arrow(ax, (12.1, 1.35), (12.1, 2.4), color=X, lw=1.3)
    ax.text(12.1, 0.95, "first answer", ha="center", fontsize=9.8, color=X, va="center")
    arrow(ax, (16.9, 1.35), (16.9, 2.4), color=X, lw=1.3)
    ax.text(16.6, 0.95, "all 0: second answer", ha="center", fontsize=9.8, color=X, va="center")
    save(fig, "papers_19_check")


def exact():
    """Detectors are open for a while only, and a closed one halves the table."""
    fig, ax = canvas(10, 3.55, (-1.5, 19.1), (-1.0, 6.3))
    bars = [
        (0.3, 2.4),
        (0.9, 3.4),
        (1.6, 5.2),
        (2.8, 5.9),
        (3.9, 7.4),
        (4.6, 8.1),
        (6.3, 9.0),
        (7.8, 9.6),
    ]
    now = 5.55
    for i, (a, b) in enumerate(bars):
        y = 5.2 - 0.62 * i
        opened = a < now < b
        ax.plot([a, b], [y, y], color=Z if opened else LINE, lw=7, solid_capstyle="round", zorder=3)
        ax.text(
            -0.25, y, f"D{i}", ha="right", va="center", fontsize=10, color=INK if opened else GREY
        )
    ax.plot([now, now], [0.35, 5.6], color=ORANGE, lw=2, zorder=5)
    ax.text(now, 5.95, "now", ha="center", va="center", fontsize=10.5, color=ORANGE)
    arrow(ax, (0.2, 0.05), (9.6, 0.05), color=GREY, lw=1.2)
    ax.text(
        4.9,
        -0.45,
        "the faults of the circuit, one after the other",
        ha="center",
        fontsize=10,
        color=GREY,
    )
    rows = [(a, b, c) for a in "01" for b in "01" for c in "01"]
    for k, row in enumerate(rows):
        y = 5.0 - 0.52 * k
        gone = row[0] == "1"
        for j, bit in enumerate(row):
            ax.text(
                11.5 + 0.55 * j,
                y,
                bit,
                ha="center",
                va="center",
                fontsize=10.5,
                color=LINE if gone else INK,
            )
        ax.add_patch(
            Rectangle(
                (13.2, y - 0.16),
                (1.5, 0.5, 0.42, 0.15, 0.6, 0.3, 0.2, 0.1)[k],
                0.32,
                fc=SOFT[Z] if gone else Z,
                ec="none",
            )
        )
        if gone:
            ax.plot([11.2, 14.0], [y, y], color=X, lw=1.1)
    for j, name in enumerate(("D3", "D4", "D5")):
        ax.text(11.5 + 0.55 * j, 5.65, name, ha="center", va="center", fontsize=9.5, color=Z)
    ax.text(14.0, 5.65, "probability", ha="center", va="center", fontsize=9.5, color=Z)
    ax.text(
        15.35,
        3.3,
        "3 detectors are open:\na table of 2³ rows.",
        fontsize=10,
        va="center",
        linespacing=1.4,
    )
    ax.text(
        15.35,
        1.75,
        "D3 closes: only the\nrows with D3 = 0\ncan still be kept.",
        fontsize=10,
        va="center",
        color=X,
        linespacing=1.4,
    )
    save(fig, "papers_19_exact")


def two_faults():
    """An X error behind an S gate and behind a T gate, and two faults that a check with T gates can
    miss.
    """
    fig, ax = canvas(10, 3.6, (-0.4, 18.0), (-0.9, 5.75))
    for y, gate, after, text, color in (
        (3.9, "S", "Y", "one Pauli error. A check\nsees it, or it does not.", Z),
        (1.4, "T", "(X+Y)/√2", "X and Y at once. A check\nsees it in half of the shots.", ORANGE),
    ):
        ax.plot([0, 4.6], [y, y], color=INK, lw=1.3, zorder=1)
        error(ax, 0.8, y, "X", shift=(0, 0.55), color=X)
        box(ax, 2.1, y, 0.95, 0.95, gate, GREEN, size=12, weight="bold")
        error(ax, 3.5, y, after, shift=(0, 0.55), color=X)
        ax.text(5.0, y, text, va="center", fontsize=10, color=color, linespacing=1.4)
    s, x0, y0 = 1.15, 11.4, 0.35
    patch(ax, x0, y0, s, False, alpha=0.14, dots=False)
    for q in SMALL:
        qubit(ax, *place(q, s, x0, y0), q, r=0.26, side=(0, -0.01), size=8.5)
    for q, name, dx in ((0, "X", -0.62), (3, "X", -0.62), (9, "Y", -0.62)):
        px, py = place(q, s, x0, y0)
        error(ax, px + dx, py, color=X)
        ax.text(
            px + dx - 0.42, py, name, color=X, ha="center", va="center", fontsize=11, weight="bold"
        )
    ax.text(
        13.6,
        4.9,
        "X X Y on one side, just before\nthe last layer of the check",
        ha="center",
        va="center",
        fontsize=10,
        linespacing=1.4,
    )
    ax.text(
        13.7,
        -0.55,
        "S: always an alarm.   T: no alarm in 1 of 4 shots,\nand then the state is always wrong.",
        ha="center",
        va="center",
        fontsize=10,
        linespacing=1.4,
    )
    save(fig, "papers_19_two_faults")


if __name__ == "__main__":
    for draw in (stages, codes, check, exact, two_faults):
        draw()
    plt.close("all")
