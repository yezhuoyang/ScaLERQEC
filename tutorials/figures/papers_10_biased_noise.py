"""The figures of papers/10_biased_noise.ipynb.

Rows go down and columns to the right, as in the code of the notebook.
"""

from style import (
    GREEN,
    GREY,
    INK,
    LINE,
    ORANGE,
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

PAULI = {"X": X, "Z": Z, "Y": GREEN}
ERRORS = [(1, 1), (2, 3), (3, 2)]  # rows and columns of the qubits with a Z error


def patch(ax, x0, size, colour):
    """Qubits (i, j) at x = x0 + j, y = -i, and the faces between them."""
    for i in range(size - 1):
        for j in range(size - 1):
            corners = [(x0 + j, -i), (x0 + j + 1, -i), (x0 + j + 1, -i - 1), (x0 + j, -i - 1)]
            face(ax, corners, colour(i, j), 0.16)
            ax.plot(*zip(*corners, corners[0]), color=LINE, lw=1, zorder=1)


def fired(seen, size):
    """The faces (i, j) that an odd number of errors touches, if an error on qubit (i, j) touches
    the faces `seen(i, j)`.
    """
    faces = set()
    for i, j in ERRORS:
        faces ^= set(seen(i, j))
    return [(i, j) for i, j in faces if 0 <= i < size - 1 and 0 <= j < size - 1]


def lines():
    """Which checks the Z errors connect: a plane of them in the surface code, separate lines in the
    XZZX code.
    """
    fig, ax = canvas(10, 4.3, (-1.4, 17.3), (-6.35, 1.7))
    size = 5
    is_x = lambda i, j: (i + j) % 2 == 0

    # one check
    corners = [(0, -1.3), (2, -1.3), (2, -3.3), (0, -3.3)]
    face(ax, corners, GREY, 0.14)
    ax.plot(*zip(*corners, corners[0]), color=LINE, lw=1.2, zorder=1)
    for (x, y), pauli in zip(corners, "XZXZ"):
        check(ax, x, y, "X", s=0.62, label="", size=12)
        ax.patches[-1].set_facecolor(PAULI[pauli])
        ax.text(
            x,
            y,
            pauli,
            color="white",
            ha="center",
            va="center",
            fontsize=13,
            weight="bold",
            zorder=7,
        )
    ax.text(
        1, 1.15, "a check of the XZZX code", ha="center", fontsize=11.5, weight="bold", color=INK
    )
    ax.text(
        1,
        -5.65,
        "the same four letters\non every face",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )

    def draw(x0, title, colour, seen, text):
        patch(ax, x0, size, colour)
        for i in range(size):
            for j in range(size):
                ends = [(a, b) for a, b in seen(i, j) if 0 <= a < size - 1 and 0 <= b < size - 1]
                if len(ends) == 2:
                    ax.plot(
                        [x0 + b + 0.5 for _, b in ends],
                        [-a - 0.5 for a, _ in ends],
                        color=GREEN,
                        lw=1.6,
                        zorder=2,
                    )
                qubit(ax, x0 + j, -i, r=0.11)
        for i, j in ERRORS:
            error(ax, x0 + j, -i)
        for i, j in fired(seen, size):
            ax.plot(x0 + j + 0.5, -i - 0.5, "o", ms=11, color=X, zorder=6)
        ax.text(x0 + 2, 1.15, title, ha="center", fontsize=11.5, weight="bold", color=INK)
        ax.text(x0 + 2, -5.65, text, ha="center", va="center", fontsize=9.5, color=GREY)

    # In the surface code only the X checks see a Z error: the two of the four faces around it that
    # are X checks.
    around = lambda i, j: [(i - 1, j - 1), (i - 1, j), (i, j - 1), (i, j)]
    draw(
        5.2,
        "surface code",
        lambda i, j: "X" if is_x(i, j) else "Z",
        lambda i, j: [f for f in around(i, j) if is_x(*f)],
        "red faces: X checks. The possible Z errors (green)\nform a net, and there are many ways "
        "through it",
    )
    draw(
        12.4,
        "XZZX code",
        lambda i, j: GREY,
        lambda i, j: [(i - 1, j - 1), (i, j)],
        "every Z error joins two faces on the same\ndiagonal: the net falls apart into lines",
    )
    ax.text(
        10.4,
        0.42,
        "orange: Z errors,  red dots: checks that fire",
        ha="center",
        fontsize=9.5,
        color=GREY,
    )
    save(fig, "papers_10_lines")


def torus():
    """On L x L faces there are L separate diagonals, on L x (L + 1) a single one."""
    fig, ax = canvas(9.2, 3.5, (-0.6, 13.8), (-4.55, 0.95))
    for x0, rows, columns, title in (
        (1.2, 3, 3, "3 × 3 faces: three lines of three"),
        (8.4, 3, 4, "3 × 4 faces: one line of twelve"),
    ):
        colours, left = [ORANGE, GREEN, Z], {(i, j) for i in range(rows) for j in range(columns)}
        number = 0
        while left:
            place, colour, place_in_line = min(left), colours[number % 3], 1
            while place in left:
                left.remove(place)
                i, j = place
                x, y = x0 + j, -i
                face(ax, [(x, y), (x + 1, y), (x + 1, y - 1), (x, y - 1)], colour, 0.2)
                ax.plot(
                    [x, x + 1, x + 1, x, x], [y, y, y - 1, y - 1, y], color=LINE, lw=1.1, zorder=1
                )
                ax.text(
                    x + 0.5,
                    y - 0.5,
                    str(place_in_line),
                    ha="center",
                    va="center",
                    fontsize=14,
                    color=colour,
                    weight="bold",
                    zorder=3,
                )
                place, place_in_line = ((i + 1) % rows, (j + 1) % columns), place_in_line + 1
            number += 1
        ax.text(x0 + columns / 2, 0.45, title, ha="center", fontsize=11.5, weight="bold", color=INK)
    ax.text(
        6.6,
        -3.95,
        "A Z error joins face 1 to face 2, or 2 to 3, and so on. Down and to the right is the next "
        "number,\nand opposite sides are glued together.",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    save(fig, "papers_10_torus")


def checks():
    """How a Z error looks to the checks of the surface code and to those of the XY code."""
    fig, ax = canvas(9.6, 3.9, (-0.7, 14.6), (-5.1, 1.15))
    for x0, title, other, text in (
        (0.9, "surface code: X and Z checks", "Z", "two checks fire, and the Z checks say nothing"),
        (
            8.9,
            "XY code: X and Y checks",
            "Y",
            "all four checks fire: two independent\npairs that belong to the same error",
        ),
    ):
        for i in range(3):
            for j in range(3):
                kind = "X" if (i + j) % 2 == 0 else other
                corners = [(x0 + j, -i), (x0 + j + 1, -i), (x0 + j + 1, -i - 1), (x0 + j, -i - 1)]
                face(ax, corners, PAULI[kind], 0.17)
                ax.plot(*zip(*corners, corners[0]), color=LINE, lw=1.1, zorder=1)
                fires = i in (0, 1) and j in (1, 2) and kind != "Z"  # the faces around qubit (1, 2)
                ax.text(
                    x0 + j + 0.5,
                    -i - 0.5,
                    kind,
                    ha="center",
                    va="center",
                    fontsize=13,
                    weight="bold",
                    color="white" if fires else PAULI[kind],
                    zorder=4,
                )
                if fires:
                    ax.plot(x0 + j + 0.5, -i - 0.5, "o", ms=23, color=PAULI[kind], zorder=3)
        for i in range(4):
            for j in range(4):
                qubit(ax, x0 + j, -i, r=0.11)
        error(ax, x0 + 2, -1)
        ax.text(x0 + 1.5, 0.6, title, ha="center", fontsize=11.5, weight="bold", color=INK)
        ax.text(x0 + 1.5, -4.0, text, ha="center", va="center", fontsize=9.5, color=GREY)
    ax.text(
        6.4,
        -1.5,
        "a Z error\non one\ndata qubit",
        ha="center",
        va="center",
        fontsize=10.5,
        color=ORANGE,
    )
    save(fig, "papers_10_checks")


def belief():
    """Belief-matching in four steps."""
    fig, ax = canvas(10, 2.95, (0, 20), (-2.95, 2.95))
    for x, w, title, text, colour in (
        (2.2, 3.7, "syndrome", "which detectors\nfired in this shot", GREY),
        (
            7.3,
            4.2,
            "belief propagation",
            "for every error: how likely\nis it, given the syndrome?",
            ORANGE,
        ),
        (12.8, 4.2, "new weights", "for every edge the sum\nof all errors that contain it", GREEN),
        (17.8, 3.7, "matching", "the shortest correction\nwith these weights", Z),
    ):
        box(ax, x, 0.55, w, 2.3, text, colour, size=10)
        ax.text(x, 2.25, title, ha="center", fontsize=11.5, weight="bold", color=INK)
    for a, b in ((4.05, 5.2), (9.4, 10.7), (14.9, 15.95)):
        arrow(ax, (a, 0.55), (b, 0.55))
    arrow(ax, (7.3, -0.6), (7.3, -1.55), color=GREY)
    box(
        ax,
        7.3,
        -2.05,
        10.6,
        0.9,
        "if the likely errors already explain the syndrome, they are the answer",
        GREY,
        size=10,
    )
    save(fig, "papers_10_belief")


if __name__ == "__main__":
    lines()
    torus()
    checks()
    belief()
