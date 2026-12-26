"""The figures of papers/01_toric_code.ipynb."""

from style import GREEN, GREY, INK, LINE, ORANGE, X, canvas, plt, save

L = 5


def torus(ax, x0, y0):
    for i in range(L):
        ax.plot([x0, x0 + L], [y0 + i, y0 + i], color=LINE, lw=1.3, zorder=0)
        ax.plot([x0 + i, x0 + i], [y0, y0 + L], color=LINE, lw=1.3, zorder=0)


def path(ax, points, color, x0, y0, ls="-", lw=4.2):
    ax.plot(
        [x0 + a for a, _ in points],
        [y0 + b for _, b in points],
        color=color,
        lw=lw,
        ls=ls,
        zorder=2,
        solid_capstyle="round",
    )


def chains():
    """An error, a correction that closes it, and one that winds around the torus."""
    fig, ax = canvas(10, 3.75, (-0.5, 19.2), (-1.55, 5.85))
    error, defects = [(1, 3), (2, 3), (3, 3), (3, 2)], [(1, 3), (3, 2)]
    for x0, title, corrections in (
        (0, "errors, and what the checks see", []),
        (7, "a good correction", [[(1, 3), (1, 2), (3, 2)]]),
        (
            14,
            "a failure",
            [[(1, 3), (0, 3)], [(0, 3 - 1), (0, 2)], [(3, 2), (5, 2)], [(0, 2), (0, 3)]],
        ),
    ):
        torus(ax, x0, 0)
        path(ax, error, ORANGE, x0, 0)
        for correction in corrections:
            path(ax, correction, GREEN, x0, 0, lw=2.6, ls=(0, (2.2, 1.2)))
        for a, b in defects:
            ax.plot(x0 + a, b, "o", ms=11, color=X, zorder=3)
        ax.text(x0 + 2.4, 5.4, title, ha="center", fontsize=11.5, weight="bold", color=INK)
    for x, text in (
        (2.4, "orange: qubits that were flipped\nred: checks that fire, the ends of the chain"),
        (
            9.4,
            "error and correction (green) form a loop\nthat can shrink to a point: nothing "
            "happened",
        ),
        (16.4, "the loop goes around the torus\n(right and left side are the same)"),
    ):
        ax.text(x, -0.95, text, ha="center", va="center", fontsize=9.5, color=GREY)
    save(fig, "papers_01_chains")


def history():
    """Space and time: qubit errors are horizontal edges, wrong measurements vertical ones."""
    fig = plt.figure(figsize=(9.6, 3.6))
    ax = fig.add_axes((0.02, -0.12, 0.44, 1.24), projection="3d")
    size = range(4)
    for t in size:
        for i in size:
            ax.plot([0, 3], [i, i], [t, t], color=LINE, lw=0.8)
            ax.plot([i, i], [0, 3], [t, t], color=LINE, lw=0.8)
            ax.plot([i, i], [t, t], [0, 3], color=LINE, lw=0.8)
    ax.plot([1, 2], [1, 1], [1, 1], color=ORANGE, lw=5)
    ax.plot([2, 2], [2, 2], [2, 3], color=GREEN, lw=5)
    for points, color in ((((1, 1, 1), (2, 1, 1)), X), (((2, 2, 2), (2, 2, 3)), X)):
        ax.plot(*zip(*points), "o", color=color, ms=7)
    ax.set_axis_off()
    ax.view_init(16, -62)
    fig.text(0.035, 0.5, "time ↑", fontsize=10.5, color=GREY, va="center")
    fig.text(
        0.5,
        0.62,
        "a qubit is flipped between two measurements:\ntwo checks change in space",
        fontsize=11,
        color=ORANGE,
        va="center",
    )
    fig.text(
        0.5,
        0.42,
        "a check is measured wrongly once:\nit changes, and changes back in time",
        fontsize=11,
        color=GREEN,
        va="center",
    )
    fig.text(
        0.5,
        0.24,
        "red: changes of a check, which matching connects",
        fontsize=11,
        color=X,
        va="center",
    )
    save(fig, "papers_01_history")


if __name__ == "__main__":
    chains()
    history()
