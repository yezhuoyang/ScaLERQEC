"""The figures of papers/05_yoked_codes.ipynb."""

from matplotlib.patches import FancyBboxPatch, Rectangle
from style import GREEN, GREY, INK, LINE, NUMBER, ORANGE, SOFT, X, Z, arrow, box, canvas, plt, save

NEUTRAL = "#eef2f7"


def patch(ax, x, y, s=1.0, text=""):
    """A patch of the surface code: a small checkerboard."""
    ax.add_patch(Rectangle((x, y), s, s, fc=NEUTRAL, ec=INK, lw=1.3, zorder=2))
    for i in range(4):
        for j in range(4):
            ax.add_patch(
                Rectangle(
                    (x + i * s / 4, y + j * s / 4),
                    s / 4,
                    s / 4,
                    fc=X if (i + j) % 2 else Z,
                    alpha=0.16,
                    ec="none",
                    zorder=3,
                )
            )
    if text:
        ax.text(
            x + s / 2,
            y + s / 2,
            text,
            ha="center",
            va="center",
            fontsize=11,
            weight="bold",
            zorder=6,
        )


def yokes():
    """Four logical qubits without a yoke, with one, and with two."""
    fig, ax = canvas(10, 3.7, (-6.2, 9.6), (-0.95, 4.95))
    rows = (
        (3.6, 4, "no yoke", (), "4 patches"),
        (1.85, 5, "one yoke", (("Y", GREEN),), "5 patches"),
        (0.0, 6, "two yokes", (("X", X), ("Z", Z)), "6 patches"),
    )
    for y, n, name, bars, count in rows:
        for i in range(n):
            patch(ax, 1.3 * i, y)
        for k, (kind, color) in enumerate(bars):
            low = y + (0.5 if len(bars) == 1 else 0.72 - 0.44 * k)
            ax.add_patch(
                FancyBboxPatch(
                    (-0.25, low - 0.09),
                    1.3 * n + 0.2,
                    0.18,
                    boxstyle="round,pad=0,rounding_size=0.09",
                    fc=color,
                    ec="none",
                    alpha=0.85,
                    zorder=5,
                )
            )
            ax.text(
                1.3 * n + 0.15,
                low,
                f"{kind}·{kind}·…·{kind}",
                va="center",
                fontsize=11,
                color=color,
                weight="bold",
            )
        ax.text(-0.6, y + 0.66, name, ha="right", va="center", fontsize=12.5, weight="bold")
        ax.text(
            -0.6,
            y + 0.22,
            f"{count}, 4 logical qubits",
            ha="right",
            va="center",
            fontsize=10,
            color=GREY,
        )
    ax.text(
        2.6,
        -0.6,
        "each square: a surface code patch with one logical qubit.  each bar: a known product of "
        "their logical operators",
        ha="center",
        fontsize=9.8,
        color=GREY,
    )
    save(fig, "papers_05_yokes")


def reference():
    """X X and Z Z with a perfect qubit can be compared at the same time."""
    fig, ax = canvas(10, 3.3, (-3.6, 17.0), (-2.05, 4.75))
    ax.text(-0.5, 2.85, "surface code patch", ha="right", va="center", fontsize=11)
    ax.text(-0.5, 0.3, "reference qubit", ha="right", va="center", fontsize=11)
    ax.plot([0, 16.4], [2.85, 2.85], color=INK, lw=6, zorder=1, solid_capstyle="butt")
    ax.plot([0, 16.4], [0.3, 0.3], color=INK, lw=1.8, zorder=1)
    for x0 in (1.0, 13.0):
        for k, (kind, color) in enumerate((("X", X), ("Z", Z))):
            x = x0 + 1.15 * k
            ax.plot([x, x], [0.3, 2.85], color=color, lw=2.6, zorder=2)
            for y in (0.3, 2.85):
                ax.add_patch(
                    Rectangle((x - 0.38, y - 0.38), 0.76, 0.76, fc=color, ec="none", zorder=4)
                )
                ax.text(
                    x,
                    y - 0.02,
                    kind if y < 1 else rf"$\bar{{{kind}}}$",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=12,
                    weight="bold",
                    zorder=5,
                )
        ax.text(x0 + 0.58, -0.75, "perfect", ha="center", fontsize=10, color=GREY)
    for i in range(6):
        box(ax, 4.3 + 1.42 * i, 2.85, 1.15, 0.95, "round", ORANGE, size=9.5)
    ax.text(7.85, 4.15, "noisy rounds", ha="center", fontsize=11, color=ORANGE, weight="bold")
    ax.text(
        7.85,
        1.25,
        "the reference qubit has no noise and no gates",
        ha="center",
        fontsize=10,
        color=GREY,
    )
    ax.text(
        6.8,
        -1.65,
        r"$\bar X$ and $\bar Z$ anticommute, but $\bar X X$ and $\bar Z Z$ commute: both values are known at the start, and both are compared at the end",
        ha="center",
        fontsize=10.3,
        color=INK,
    )
    save(fig, "papers_05_reference")


def bridge():
    """The yoke in the matching graph: a node that all patches share."""
    fig, ax = canvas(10, 4.5, (-0.9, 20.6), (-1.75, 7.9))
    chains = (
        ("no yoke", "one chain across a patch:\na failure that nobody sees", 0, [2]),
        ("with a yoke", "the chain ends at the yoke.\nIts detector fires", 7.1, [2]),
        (
            "with a yoke",
            "two chains meet at the yoke:\nthe shortest failure, 2d faults",
            14.2,
            [1, 2],
        ),
    )
    for number, (title, text, x0, wrong) in enumerate(chains):
        ax.text(x0 + 2.6, 7.25, title, ha="center", fontsize=12.5, weight="bold")
        for row in range(4):
            y = 5.6 - 1.6 * row
            ax.add_patch(Rectangle((x0, y - 0.5), 3.6, 1.0, fc=NEUTRAL, ec=LINE, lw=1, zorder=0))
            ax.plot([x0, x0], [y - 0.5, y + 0.5], color=Z, lw=4, zorder=2)
            ax.plot([x0 + 3.6] * 2, [y - 0.5, y + 0.5], color=Z, lw=4, zorder=2)
            for i in range(4):
                ax.plot(
                    x0 + 0.72 * (i + 1), y, "o", ms=6, color="white", mec=GREY, mew=1.2, zorder=4
                )
            ax.plot([x0, x0 + 3.6], [y, y], color=LINE, lw=1.2, zorder=1)
            if number:
                ax.plot([x0 + 3.6, x0 + 5.1], [y, 3.2], color=LINE, lw=1.4, zorder=1)
            if row in wrong:
                ax.plot(
                    [x0, x0 + 3.6], [y, y], color=ORANGE, lw=5, zorder=3, solid_capstyle="round"
                )
                if number:
                    ax.plot(
                        [x0 + 3.6, x0 + 5.1],
                        [y, 3.2],
                        color=ORANGE,
                        lw=2.4,
                        ls=(0, (2, 1.4)),
                        zorder=3,
                    )
        if number:
            fires = number == 1
            ax.plot(
                x0 + 5.1,
                3.2,
                "o",
                ms=20,
                color=X if fires else "white",
                mec=X if fires else INK,
                mew=1.6,
                zorder=6,
            )
            ax.text(x0 + 5.1, 4.05, "yoke", ha="center", fontsize=10.5, color=INK)
        ax.text(x0 + 2.5, -1.1, text, ha="center", va="center", fontsize=10.3, color=GREY)
    save(fig, "papers_05_bridge")
    assert arrow and SOFT and NUMBER


if __name__ == "__main__":
    for draw in (yokes, reference, bridge):
        draw()
    plt.close("all")
