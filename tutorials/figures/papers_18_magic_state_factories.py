"""The figures of papers/18_magic_state_factories.ipynb."""

from matplotlib.patches import Rectangle
from style import GREEN, GREY, INK, LINE, NUMBER, ORANGE, X, Z, canvas, plt, save

PRODUCTS = [
    "1Z111",
    "11Z11",
    "111Z1",
    "1111Z",
    "1ZZZ1",
    "1ZZ1Z",
    "1Z1ZZ",
    "11ZZZ",
    "ZZZ11",
    "ZZ1Z1",
    "ZZ11Z",
    "Z1ZZ1",
    "Z1Z1Z",
    "Z11ZZ",
    "ZZZZZ",
]
NAMES = "output", "check 1", "check 2", "check 3", "check 4"


def protocol():
    """The 15 products, and what two or three bad states do."""
    fig, ax = canvas(10, 6.1, (-3.4, 20.4), (-9.6, 4.9))
    for top, bad, _title in (
        (3.0, (), None),
        (-3.95, ("1Z111", "11Z11", "ZZZ11"), "three bad states"),
    ):
        for row in range(5):
            y = top - row * 0.95
            ax.plot([-0.75, 15.0], [y, y], color=GREEN if row == 0 else LINE, lw=1.6, zorder=1)
            if top > 0:
                ax.text(
                    -1.0,
                    y,
                    NAMES[row],
                    ha="right",
                    va="center",
                    fontsize=10.5,
                    color=GREEN if row == 0 else INK,
                )
            else:
                ax.text(
                    -1.0,
                    y,
                    NAMES[row],
                    ha="right",
                    va="center",
                    fontsize=10.5,
                    color=GREEN if row == 0 else INK,
                )
        for column, product in enumerate(PRODUCTS):
            color = X if product in bad else Z
            pale = bool(bad) and product not in bad
            rows = [i for i, letter in enumerate(product) if letter == "Z"]
            if len(rows) > 1:
                ax.plot(
                    [column] * 2,
                    [top - rows[0] * 0.95, top - rows[-1] * 0.95],
                    color=color,
                    lw=2,
                    zorder=2,
                    alpha=0.2 if pale else 1,
                )
            for row in rows:
                ax.add_patch(
                    Rectangle(
                        (column - 0.3, top - row * 0.95 - 0.3),
                        0.6,
                        0.6,
                        fc="white",
                        ec="none",
                        zorder=3,
                    )
                )
                ax.add_patch(
                    Rectangle(
                        (column - 0.3, top - row * 0.95 - 0.3),
                        0.6,
                        0.6,
                        fc=color,
                        ec="none",
                        zorder=4,
                        alpha=0.2 if pale else 1,
                    )
                )
                ax.text(
                    column,
                    top - row * 0.95 - 0.02,
                    "Z",
                    color="white",
                    fontsize=10,
                    weight="bold",
                    ha="center",
                    va="center",
                    zorder=5,
                )
            ax.text(
                column,
                top + 0.75,
                column + 1,
                color=NUMBER,
                ha="center",
                va="center",
                fontsize=10,
                alpha=0.3 if pale else 1,
            )
        for row in range(5):
            y = top - row * 0.95
            flips = sum(product[row] == "Z" for product in bad)
            if not bad:
                text, color = (
                    ("a good T state" if row == 0 else "must be +"),
                    (GREEN if row == 0 else GREY),
                )
            else:
                text, color = (
                    f"{flips} error{'s' * (flips != 1)}: " + ("Z" if flips % 2 else "nothing"),
                    X if flips % 2 else GREY,
                )
            ax.text(15.5, y, text, ha="left", va="center", fontsize=10, color=color)
    ax.text(
        7,
        4.55,
        "15 noisy T states, one for each product",
        ha="center",
        va="center",
        fontsize=11.5,
        weight="bold",
    )
    ax.text(
        7,
        -2.35,
        "three bad states: 1, 2 and 9",
        ha="center",
        va="center",
        fontsize=11.5,
        weight="bold",
    )
    ax.text(
        7,
        -9.2,
        "Every check sees an even number of errors. The output has a Z error that nobody has seen.",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
    )
    save(fig, "papers_18_protocol")


def patches():
    """The layout of the factory (9, 3, 3), drawn to scale."""
    dx, dz = 9, 3
    fig, ax = canvas(10, 4.5, (-9.5, 46), (-7.5, 34.5))
    ax.add_patch(Rectangle((0, 2 * dx), dx + 4 * dz, dx, fc="#fdeadf", ec=ORANGE, lw=1.6))
    ax.add_patch(Rectangle((0, 0), dx + 4 * dz, dx, fc="#fdeadf", ec=ORANGE, lw=1.6))
    ax.add_patch(Rectangle((0, dx), dx, dx, fc="#dcf5ef", ec=GREEN, lw=1.8, zorder=3))
    ax.text(dx / 2, 1.5 * dx, "output", ha="center", va="center", fontsize=10.5, zorder=4)
    for i in range(4):
        ax.add_patch(Rectangle((dx + i * dz, dx), dz, dx, fc="#e1edfb", ec=Z, lw=1.8, zorder=3))
        ax.text(
            dx + (i + 0.5) * dz,
            1.5 * dx,
            f"check {i + 1}",
            ha="center",
            va="center",
            fontsize=9.5,
            rotation=90,
            zorder=4,
        )
    for y, text in (
        (2.5 * dx, "ancilla patch for one product"),
        (0.5 * dx, "the same for a second product"),
    ):
        ax.text((dx + 4 * dz) / 2, y, text, ha="center", va="center", fontsize=10)
    for y in (2.5 * dx, 0.5 * dx):
        ax.add_patch(
            Rectangle((dx + 4 * dz + 1.2, y - 1.5), 3, 3, fc="#fbe3e5", ec=X, lw=1.6, zorder=3)
        )
    ax.text(
        dx + 4 * dz + 5.4,
        2.5 * dx,
        "a noisy T state, which is\nmeasured together with\nthe ancilla patch",
        ha="left",
        va="center",
        fontsize=10,
        color=X,
        linespacing=1.35,
    )

    def size(start, end, text, shift):
        ax.annotate("", start, end, arrowprops=dict(arrowstyle="<->", color=GREY, lw=1.2))
        ax.text(
            (start[0] + end[0]) / 2 + shift[0],
            (start[1] + end[1]) / 2 + shift[1],
            text,
            ha="center",
            va="center",
            fontsize=10.5,
            color=GREY,
        )

    size((-1.3, dx), (-1.3, 2 * dx), "$d_X$", (-2.0, 0))
    size((0, -1.4), (dx, -1.4), "$d_X$", (0, -2.0))
    size((dx + 3 * dz, -1.4), (dx + 4 * dz, -1.4), "$d_Z$", (0, -2.0))
    lines = [
        ("$d_X$ protects against logical X errors of the checked", INK),
        ("qubits, and the output against everything: large", INK),
        ("$d_Z$ is against Z errors of the checked qubits. The", INK),
        ("checks at the end see them: small", INK),
        ("$d_m$ is the number of rounds of each surgery. A wrong", INK),
        ("outcome is like a bad T state: small", INK),
    ]
    for i, (text, color) in enumerate(lines):
        ax.text(
            26.4,
            17.2 - i * 2.5 - (i // 2) * 0.9,
            text,
            ha="left",
            va="center",
            fontsize=9.6,
            color=color,
        )
    ax.text(
        (dx + 4 * dz) / 2,
        31.2,
        "$(15\\!\\!-\\!\\!to\\!\\!-\\!\\!1)$ with $d_X = 9,\\ d_Z = 3,\\ d_m = 3$".replace(
            "(15\\!\\!-\\!\\!to\\!\\!-\\!\\!1)", "15{\\rm -to-}1"
        ),
        ha="center",
        va="center",
        fontsize=11.5,
    )
    save(fig, "papers_18_patches")


if __name__ == "__main__":
    for draw in (protocol, patches):
        draw()
    plt.close("all")
