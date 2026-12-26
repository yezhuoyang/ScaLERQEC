"""The figures of papers/14_rare_events.ipynb."""

from style import GREEN, GREY, INK, LINE, ORANGE, SOFT, Circle, Rectangle, X, Z, arrow, canvas, save


def grid(ax, x0, y0, width, height, hole=None):
    """Sites with the edges between them; without those inside the hole (first column, first row,
    size).
    """
    inside = lambda x, y: (
        hole and hole[0] < x < hole[0] + hole[2] and hole[1] < y < hole[1] + hole[2]
    )
    for x in range(width):
        for y in range(height):
            for a, b in ((x + 1, y), (x, y + 1)):
                if a < width and b < height and not inside(x, y) and not inside(a, b):
                    ax.plot([x0 + x, x0 + a], [y0 + y, y0 + b], color=LINE, lw=1.3, zorder=0)
            if not inside(x, y):
                ax.plot(x0 + x, y0 + y, "o", ms=2.6, color=LINE, zorder=1)


def chain(ax, x0, y0, points, color, ls="-", lw=4.4):
    ax.plot(
        [x0 + a for a, _ in points],
        [y0 + b for _, b in points],
        color=color,
        lw=lw,
        ls=ls,
        zorder=2,
        solid_capstyle="round",
        dash_capstyle="butt",
    )


def hole():
    """A hole with r = 2: an error of four qubits on one side, and two corrections of the same
    length.
    """
    fig, ax = canvas(10, 3.77, (-1.1, 20.6), (-1.75, 6.45))
    for x0, title, correction, text in (
        (
            0,
            "the error",
            None,
            "four phase flips (orange). The checks on the\nsites see only the two ends (red)",
        ),
        (
            7,
            "corrected",
            [(2, 3), (2, 2), (4, 2), (4, 3)],
            "the correction (green) takes the same way:\nnothing is left",
        ),
        (
            14,
            "a failure",
            [(2, 3), (2, 4), (4, 4), (4, 3)],
            "the other way is just as short. Together they form\na loop around the hole, which no "
            "check sees",
        ),
    ):
        grid(ax, x0, 0, 6, 6, hole=(2, 2, 2))
        ax.add_patch(Rectangle((x0 + 2.12, 2.12), 1.76, 1.76, fc="#ececec", ec="none", zorder=0))
        ax.text(x0 + 3, 3, "hole", ha="center", va="center", fontsize=10, color=GREY)
        chain(ax, x0, 0, [(2, 3), (2, 2), (4, 2), (4, 3)], ORANGE)
        if correction:
            chain(ax, x0, 0, correction, GREEN, ls=(0, (1.1, 0.7)), lw=2.8)
        for a, b in ((2, 3), (4, 3)):
            ax.plot(x0 + a, b, "o", ms=10, color=X, zorder=3)
        ax.plot([x0 - 0.35, x0 + 2.35], [2.5, 2.5], color=Z, lw=1.6, ls=(0, (3, 2)), zorder=4)
        ax.text(x0 + 2.5, 5.75, title, ha="center", fontsize=11.5, weight="bold", color=INK)
        ax.text(x0 + 2.5, -0.95, text, ha="center", va="center", fontsize=9.5, color=GREY)
    ax.text(0.55, 2.78, "cut", ha="center", fontsize=9.5, color=Z)
    save(fig, "papers_14_hole")


def splitting():
    """From strong to weak noise in steps in which about half of the failures stay typical."""
    fig, ax = canvas(10, 3.9, (0, 20), (0, 7.8))
    steps = [("p₁ = 0.08", 7), ("p₂ = 0.06", 6), ("p₃ = 0.045", 5), ("…", 0), ("p = 0.002", 4)]
    for k, (name, faults) in enumerate(steps):
        x = 2.2 + 3.9 * k
        if not faults:
            ax.text(x, 4.3, "…", ha="center", va="center", fontsize=20, color=GREY)
            continue
        ax.add_patch(Circle((x, 4.3), 1.32, fc=SOFT[ORANGE], ec=ORANGE, lw=1.4, zorder=1))
        for row in range(3):  # three failing lists of errors in every population
            count = max(4, faults + (1, 0, -1)[row]) if k < 4 else 4
            for i in range(count):
                ax.plot(
                    x + 0.23 * (i - (count - 1) / 2),
                    4.95 - 0.65 * row,
                    "o",
                    ms=4.6,
                    color=ORANGE,
                    zorder=2,
                )
        ax.text(x, 6.15, name, ha="center", fontsize=11.5, weight="bold", color=INK)
    for k, text in enumerate(("× P(p₂)/P(p₁)", "× P(p₃)/P(p₂)", "× …", "× …")):
        x = 2.2 + 3.9 * k
        arrow(ax, (x + 1.45, 4.3), (x + 2.45, 4.3))
        if k < 2:
            ax.text(x + 1.95, 2.55, text, ha="center", fontsize=10, color=INK)
    ax.text(2.2, 7.15, "count failures here", ha="center", fontsize=10, color=GREEN)
    ax.text(17.8, 7.15, "wanted", ha="center", fontsize=10, color=GREEN)
    ax.text(
        10,
        1.1,
        "Every row of dots is a set of errors that the decoder gets wrong. A step to weaker noise "
        "keeps some of them, and random changes make new ones.\n"
        "How much rarer the sets become on average is the ratio of the two failure rates.",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
        linespacing=1.5,
    )
    save(fig, "papers_14_splitting")


def halves():
    """The smallest sets that fail in a toric code with d = 6."""
    fig, ax = canvas(9.6, 3.55, (-0.6, 17.4), (-1.6, 6.0))
    for x0, title, on, text in (
        (
            0,
            "three errors in a row of six",
            (0, 1, 3),
            "the other three are as likely an explanation:\nthe decoder has to guess",
        ),
        (
            9.6,
            "two errors in a row of six",
            (0, 3),
            "the correction has two, the wrong one four:\nalways corrected",
        ),
    ):
        for i in range(6):
            ax.plot([x0, x0 + 6], [i * 0.8 + 0.4] * 2, color=LINE, lw=1.2, zorder=0)
            ax.plot([x0 + i + 0.0, x0 + i + 0.0], [0, 4.8], color=LINE, lw=1.2, zorder=0)
        y = 2 * 0.8 + 0.4
        for i in range(6):
            ax.plot(
                [x0 + i + 0.06, x0 + i + 0.94],
                [y, y],
                color=ORANGE if i in on else GREEN,
                lw=5,
                ls="-" if i in on else (0, (0.9, 0.5)),
                zorder=2,
                solid_capstyle="round",
            )
        ax.text(x0 + 3, 5.25, title, ha="center", fontsize=11.5, weight="bold", color=INK)
        ax.text(x0 + 3, -0.85, text, ha="center", va="center", fontsize=9.5, color=GREY)
    ax.text(
        7.8,
        2.45,
        "orange: errors\ngreen: the rest\nof the row",
        ha="center",
        va="center",
        fontsize=9.5,
        color=INK,
    )
    save(fig, "papers_14_halves")


if __name__ == "__main__":
    hole()
    splitting()
    halves()
