"""The figures of papers/02_honeycomb_code.ipynb.

The lattices are read from the codes of the package.
"""

import math

from matplotlib.patches import Polygon, Rectangle
from style import GREEN, GREY, INK, LINE, NUMBER, ORANGE, X, Z, arrow, box, canvas, plt, qubit, save

from scalerqec import codes

COLORS, PAIR = (X, GREEN, Z), ("XX", "YY", "ZZ")  # layer 0, 1, 2


def place(x, y):
    """The package counts columns x and rows y. This makes regular hexagons of them."""
    return 1.5 * x + (0.25 if (x + y) % 2 == 0 else -0.25), y * 0.866


def lattice(ax, x0=0.0, y0=0.0, *, faces=True, only=None, numbers=True, grey=False):
    """honeycomb_code(4, 6) and, pale, the first qubits on the other side of the torus."""
    at = lambda x, y: (x0 + place(x, y)[0], y0 + place(x, y)[1])
    for x in range(4):
        for y in range(6):
            if (x + y) % 2 == 0 and faces:
                corners = [
                    at(x + a, y + b) for a, b in ((0, 0), (1, 0), (1, 1), (1, 2), (0, 2), (0, 1))
                ]
                ax.add_patch(
                    Polygon(corners, fc=COLORS[(2 - y) % 3], alpha=0.16, ec="none", zorder=0)
                )
    for x in range(5):
        for y in range(8):
            for a, b in ((x, y + 1), (x + 1, y)) if (x + y) % 2 == 0 else ((x, y + 1),):
                if a > 4 or b > 7 or (x == 4 and a == 4 and y > 6):
                    continue
                inside = x < 4 and y < 6
                kind = edge_kind(x, y, a, b)
                shown = only is None or kind == only
                color = LINE if grey or not shown else COLORS[kind]
                ax.plot(
                    *zip(at(x, y), at(a, b)),
                    color=color,
                    lw=(3.4 if shown and not grey else 1.4),
                    alpha=1 if inside or not shown else 0.35,
                    zorder=1,
                    solid_capstyle="round",
                )
    for x in range(5):
        for y in range(8):
            inside = x < 4 and y < 6
            px, py = at(x, y)
            if not inside:
                ax.plot(px, py, "o", ms=6 if numbers else 3.5, color="white", mec=LINE, zorder=4)
            elif numbers:
                qubit(ax, px, py, 6 * x + y, r=0.21, side=(0, -0.01), size=8.5)
            else:
                ax.plot(px, py, "o", ms=5, color="white", mec=INK, mew=1.1, zorder=5)


CODE = codes.honeycomb_code(4, 6)
KIND = {frozenset(q for q, _ in m): t for t, layer in enumerate(CODE.layers) for m in layer}


def edge_kind(x, y, a, b):
    return KIND[frozenset((6 * (x % 4) + y % 6, 6 * (a % 4) + b % 6))]


def lattices():
    """The lattice, and what the three layers measure."""
    fig, ax = canvas(10, 4.6, (-0.9, 20.9), (-1.75, 8.05))
    lattice(ax, 0, 0.4)
    ax.text(3.1, 7.4, "honeycomb_code(4, 6)", ha="center", fontsize=12, family="monospace")
    ax.text(
        3.1,
        -0.65,
        "24 qubits on a torus. Pale: the first rows and\ncolumns again, glued to the other side",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    for t in range(3):
        x0 = 8.3 + 4.25 * t
        small, sx = ax.inset_axes([x0, 0.75, 3.7, 4.55], transform=ax.transData), 0
        small.set(xlim=(-0.7, 6.8), ylim=(-0.5, 6.7), aspect="equal")
        small.axis("off")
        lattice(small, sx, 0, only=t, numbers=False)
        ax.text(
            x0 + 1.85,
            6.1,
            f"layer {t}: {PAIR[t]}",
            ha="center",
            fontsize=12,
            weight="bold",
            color=COLORS[t],
        )
    for t in range(2):
        arrow(ax, (12.0 + 4.25 * t, 3.1), (12.5 + 4.25 * t, 3.1))
    ax.text(
        14.4,
        -0.65,
        "every layer measures one third of the edges: a pair of qubits each.\nAfter layer 2 comes "
        "layer 0 again. Three layers are a round",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    save(fig, "papers_02_lattice")


def detector():
    """Twelve pair measurements that compare one hexagon with itself."""
    fig, ax = canvas(10, 3.5, (0, 20), (0, 7))
    corners = [
        (2.6 + 1.5 * a, 4.0 + 1.5 * b)
        for a, b in ((-0.5, -0.866), (0.5, -0.866), (1, 0), (0.5, 0.866), (-0.5, 0.866), (-1, 0))
    ]
    ax.add_patch(Polygon(corners, fc=X, alpha=0.16, ec="none"))
    for i in range(6):
        t = 1 if i % 2 else 2
        (ax_, ay), (bx, by) = corners[i], corners[(i + 1) % 6]
        ax.plot([ax_, bx], [ay, by], color=COLORS[t], lw=4, zorder=1)
        mx, my = (ax_ + bx) / 2, (ay + by) / 2
        ax.text(
            2.6 + 1.42 * (mx - 2.6),
            4.0 + 1.32 * (my - 4.0),
            PAIR[t],
            ha="center",
            va="center",
            fontsize=10,
            color=COLORS[t],
        )
    for a, b in corners:
        qubit(ax, a, b, r=0.2)
    ax.text(2.6, 4.0, "$X^{\\otimes 6}$", ha="center", va="center", fontsize=15, color=X)
    ax.text(
        2.6,
        1.05,
        "(YY)(YY)(YY) · (ZZ)(ZZ)(ZZ) = XXXXXX\non the six corners, up to a sign",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    for t in range(6):
        box(ax, 7.4 + 2.2 * t, 4.4, 1.7, 1.1, PAIR[t % 3], COLORS[t % 3], size=12, weight="bold")
        ax.text(7.4 + 2.2 * t, 5.3, f"layer {t}", ha="center", fontsize=9.5, color=GREY)
        if t:
            arrow(ax, (7.4 + 2.2 * t - 1.35, 4.4), (7.4 + 2.2 * t - 0.88, 4.4))
    for i, a in enumerate((9.6, 16.2)):
        ax.plot([a - 0.8, a - 0.8, a + 3.0, a + 3.0], [3.7, 3.25, 3.25, 3.7], color=X, lw=1.6)
        ax.text(
            a + 1.1,
            2.75,
            f"value {i + 1} of the hexagon\n(6 results)",
            ha="center",
            va="center",
            fontsize=9.5,
            color=X,
        )
    ax.plot([10.7, 10.7, 17.3, 17.3], [2.2, 1.6, 1.6, 2.2], color=ORANGE, lw=1.6)
    ax.text(
        14.0,
        1.0,
        "detector: same value?  12 results",
        ha="center",
        va="center",
        fontsize=11,
        color=ORANGE,
    )
    ax.text(12.9, 6.35, "time  →", ha="center", fontsize=10.5, color=GREY)
    save(fig, "papers_02_detector")


def logicals():
    """The two paths of the paper.

    V as in the circuit of the notebook: the four orange qubits are read at the end.
    """
    fig, ax = canvas(9, 3.5, (-1.4, 18.6), (-1.0, 6.9))
    for x0, name, color, path, text in (
        (0, "V", ORANGE, [(1, y) for y in range(7)], "along the column of the qubits 6 to 11"),
        (
            10.0,
            "H",
            NUMBER,
            [(x, y) for x in range(4) for y in ((2, 3) if x % 2 else (3, 2))] + [(4, 3)],
            "along two rows",
        ),
    ):
        lattice(ax, x0, 0, numbers=False, grey=True)
        ax.plot(
            *zip(*((x0 + place(*p)[0], place(*p)[1]) for p in path)),
            color=color,
            lw=5,
            alpha=0.6,
            zorder=2,
            solid_capstyle="round",
        )
        ax.text(x0 + 7.0, 4.0, name, fontsize=20, color=color, weight="bold", va="center")
        ax.text(x0 + 3.0, -0.8, text, ha="center", va="center", fontsize=10, color=GREY)
    for q in (7, 8, 10, 11):
        qubit(ax, *place(q // 6, q % 6), q, r=0.2, fill="#fdd9c5", side=(0.0, -0.01), size=8.5)
    save(fig, "papers_02_logicals")


def timing():
    """The time steps of the ancillas for SD6 and SI1000, as in the function with_ancillas of the
    notebook.
    """
    fig, ax = canvas(10, 4.7, (-2.7, 21.2), (-1.0, 10.3))
    sd6 = lambda t: (2 * t, 2 * t + 1, 2 * t + 3, 2 * t + 4)
    si1000 = lambda t: (0, 2 + 2 * (t % 3), 3 + 2 * (t % 3), 9)
    for y0, name, steps, layers, last in ((6.2, "SD6", sd6, 6, 14), (0.4, "SI1000", si1000, 3, 9)):
        ax.text(-2.6, y0 + 3.75, name, fontsize=13, weight="bold", va="center")
        for t in range(3):
            y = y0 + 2.2 - 1.05 * t
            ax.text(
                -0.35,
                y,
                f"{PAIR[t]} ancillas",
                ha="right",
                va="center",
                fontsize=9.5,
                color=COLORS[t],
            )
            ax.plot([-0.1, last + 0.9], [y, y], color=LINE, lw=1, zorder=0)
        for t in range(layers):
            y = y0 + 2.2 - 1.05 * (t % 3)
            for s, text in zip(steps(t), "R12M"):
                gate = text in "12"
                ax.add_patch(
                    Rectangle(
                        (s + 0.02, y - 0.4),
                        0.86,
                        0.8,
                        fc=COLORS[t % 3] if gate else "white",
                        ec=COLORS[t % 3],
                        lw=1.5,
                        zorder=3,
                    )
                )
                ax.text(
                    s + 0.45,
                    y - 0.02,
                    text,
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if gate else COLORS[t % 3],
                    weight="bold",
                    zorder=4,
                )
        for s in range(last + 1):
            ax.text(s + 0.45, y0 + 3.0, s, ha="center", va="center", fontsize=8.5, color=GREY)
    ax.text(
        16.0,
        8.0,
        "layers overlap: 2 steps for\neach layer, 6 for a round.\nEvery data qubit has a gate\nin "
        "every second step",
        va="center",
        fontsize=10,
        color=GREY,
    )
    ax.text(
        11.2,
        1.7,
        "resets and measurements are slow and disturb\nall others: do them together, once in a "
        "round.\nEmpty steps: Hadamard gates in the paper",
        va="center",
        fontsize=10,
        color=GREY,
    )
    ax.text(
        9.2,
        5.1,
        "R reset    1 gate with the first qubit of the pair    2 gate with the second    M "
        "measurement",
        ha="center",
        va="center",
        fontsize=9.5,
        color=INK,
    )
    save(fig, "papers_02_timing")


def planar():
    """planar_honeycomb_code(6, 9), the patch with d = 3."""
    code = codes.planar_honeycomb_code(6, 9)
    fig, ax = canvas(9.4, 4.6, (-1.3, 19.4), (-1.1, 9.0))
    at = {q: place(*xy) for q, xy in code.coordinates.items()}
    for stabilizer in code.stabilizers:
        terms = [(int(p[1:]), p[0]) for p in stabilizer.split("*")]
        middle = [sum(at[q][k] for q, _ in terms) / len(terms) for k in (0, 1)]
        order = sorted(
            (at[q] for q, _ in terms), key=lambda p: math.atan2(p[1] - middle[1], p[0] - middle[0])
        )
        ax.add_patch(
            Polygon(order, fc=COLORS["XYZ".index(terms[0][1])], alpha=0.16, ec="none", zorder=0)
        )
    for m in {m for layer in code.layers for m in layer}:
        color = COLORS["XYZ".index(m[0][1])]
        if len(m) == 2:
            ax.plot(
                *zip(at[m[0][0]], at[m[1][0]]),
                color=color,
                lw=3.4,
                zorder=1,
                solid_capstyle="round",
            )
    lonely = {m[0] for layer in code.layers for m in layer if len(m) == 1}
    for px, py in at.values():
        ax.plot(px, py, "o", ms=8, color="white", mec=INK, mew=1.3, zorder=5)
    for q, kind in lonely:
        ax.plot(*at[q], "o", ms=8, color=COLORS["XYZ".index(kind)], mec=INK, mew=1.3, zorder=6)
    ax.text(11.6, 6.6, "planar_honeycomb_code(6, 9)", fontsize=12, family="monospace", va="center")
    ax.text(
        11.6,
        5.3,
        f"{code.n} qubits, one logical qubit, d = 3",
        fontsize=10.5,
        color=GREY,
        va="center",
    )
    ax.text(
        11.6,
        3.9,
        "filled circles: the boundary cuts through\na pair, and the qubit is measured alone",
        fontsize=10.5,
        color=GREY,
        va="center",
    )
    ax.text(11.6, 1.9, "order of the layers:", fontsize=10.5, color=GREY, va="center")
    for i, k in enumerate("XYZXZY"):
        ax.text(
            11.8 + 1.0 * i,
            0.9,
            k * 2,
            fontsize=12,
            weight="bold",
            color=COLORS["XYZ".index(k)],
            va="center",
        )
    save(fig, "papers_02_planar")


if __name__ == "__main__":
    for draw in (lattices, detector, logicals, timing, planar):
        draw()
    plt.close("all")
