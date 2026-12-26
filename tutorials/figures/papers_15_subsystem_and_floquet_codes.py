"""The figures of papers/15_subsystem_and_floquet_codes.ipynb."""

import cmath
import math

import numpy as np
from matplotlib.patches import Circle, PathPatch, Polygon
from matplotlib.path import Path
from style import (
    GREEN,
    GREY,
    INK,
    LINE,
    NUMBER,
    ORANGE,
    PALE,
    SOFT,
    X,
    Z,
    arrow,
    box,
    canvas,
    qubit,
    save,
)

COLOR = {"X": X, "Z": Z}
# As in the notebook: the triangles of a face. In v10 the vertex is one row down, in v01 one column
# to the right.
CORNERS = {"Z": ("v11 h10 w01", "v00 h00 w00"), "X": ("v10 h10 w00", "v01 h00 w01")}
L = 3


def place(name, r=0, c=0, s=2.0):
    r, c = r + int(name[1]), c + int(name[2])
    return s * (c + 0.5 * (name[0] == "h")), -s * (r + 0.5 * (name[0] == "w"))


def triangle(ax, corner, kind, r=0, c=0, s=2.0, x0=0.0, y0=0.0, alpha=0.22, edge=None):
    points = [(x0 + x, y0 + y) for x, y in (place(name, r, c, s) for name in corner.split())]
    ax.add_patch(
        Polygon(
            points, closed=True, fc=COLOR[kind], ec=edge or "none", lw=1.8, alpha=alpha, zorder=1
        )
    )
    return points


def triangles():
    """The code for L = 3, the four triangles of a face, and the two stabilizers."""
    fig, ax = canvas(10, 4.6, (-0.9, 21.1), (-8.0, 2.12))
    for i in range(L + 1):
        ax.plot([0, 2 * L], [-2 * i] * 2, color=LINE, lw=1.3, zorder=0)
        ax.plot([2 * i] * 2, [0, -2 * L], color=LINE, lw=1.3, zorder=0)
    for r in range(L):
        for c in range(L):
            for kind, corners in CORNERS.items():
                for corner in corners:
                    triangle(ax, corner, kind, r, c)
    for r in range(L + 1):
        for c in range(L + 1):
            for i, kind in enumerate("vhw"):
                x, y = place(kind + "00", r, c)
                if x <= 2 * L and y >= -2 * L:
                    inside = r < L and c < L
                    number = 3 * (r % L * L + c % L) + i
                    ax.add_patch(
                        Circle(
                            (x, y), 0.27, fc="white", ec=INK if inside else LINE, lw=1.4, zorder=5
                        )
                    )
                    ax.text(
                        x,
                        y - 0.02,
                        str(number),
                        color=NUMBER if inside else GREY,
                        alpha=1 if inside else 0.7,
                        ha="center",
                        va="center",
                        fontsize=8,
                        zorder=6,
                    )
    ax.text(3, 1.45, "the code with L = 3", ha="center", fontsize=12, weight="bold")
    ax.text(3, 0.75, "27 data qubits on a torus", ha="center", fontsize=9.5, color=GREY)
    ax.text(
        3,
        -7.3,
        "grey numbers: the first row and column again,\nglued to the other side",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )

    x0, y0, s = 8.6, -0.9, 4.0
    ax.add_patch(
        Polygon(
            [(x0, y0), (x0 + s, y0), (x0 + s, y0 - s), (x0, y0 - s)],
            fc="none",
            ec=LINE,
            lw=1.5,
            zorder=0,
        )
    )
    for kind, corners in CORNERS.items():
        for corner in corners:
            points = triangle(ax, corner, kind, 0, 0, s, x0, y0, alpha=0.3)
            x, y = np.mean(points, axis=0)
            ax.text(
                x,
                y,
                f"{kind}{kind}{kind}",
                color=COLOR[kind],
                ha="center",
                va="center",
                fontsize=11,
                weight="bold",
                zorder=6,
            )
    for name, side in (
        ("v00", (-0.1, 0.5)),
        ("h00", (0, 0.5)),
        ("v01", (0.1, 0.5)),
        ("w00", (-0.65, 0)),
        ("w01", (0.65, 0)),
        ("v10", (-0.1, -0.5)),
        ("h10", (0, -0.5)),
        ("v11", (0.1, -0.5)),
    ):
        x, y = place(name, 0, 0, s)
        qubit(ax, x0 + x, y0 + y, name, r=0.19, side=side, size=10)
    ax.text(x0 + s / 2, 1.45, "what is measured", ha="center", fontsize=12, weight="bold")
    ax.text(x0 + s / 2, 0.75, "four triangles in every face", ha="center", fontsize=9.5, color=GREY)
    ax.text(
        x0 + s / 2,
        -7.0,
        "a red and a blue triangle of a face\nshare one qubit: they do not commute",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )

    s = 2.0
    for y0, kind in (-0.6, "Z"), (-3.7, "X"):
        for corner in CORNERS[kind]:
            x0 = 14.3
            triangle(ax, corner, kind, 0, 0, s, x0, y0, alpha=0.3)
            for name in corner.split():
                x, y = place(name, 0, 0, s)
                qubit(ax, x0 + x, y0 + y, r=0.15)
        ax.add_patch(
            Polygon(
                [(x0, y0), (x0 + s, y0), (x0 + s, y0 - s), (x0, y0 - s)],
                fc="none",
                ec=LINE,
                lw=1.3,
                zorder=0,
            )
        )
        ax.text(
            x0 + s + 0.6,
            y0 - s / 2,
            f"${kind}^{{\\otimes 6}}$",
            color=COLOR[kind],
            ha="left",
            va="center",
            fontsize=15,
        )
        ax.text(
            x0 + s + 2.2,
            y0 - s / 2,
            "commutes with\nall triangles",
            color=GREY,
            ha="left",
            va="center",
            fontsize=9,
        )
    ax.text(17.3, 1.45, "what is protected", ha="center", fontsize=12, weight="bold")
    ax.text(17.3, 0.75, "two stabilizers in every face", ha="center", fontsize=9.5, color=GREY)
    ax.text(
        17.3,
        -7.0,
        "the product of the two triangles\nof one colour",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    save(fig, "papers_15_triangles")


def fixing():
    """Which results are compared, for the words ZX and ZZXX. One face, only its X triangles."""
    fig, ax = canvas(10, 5.0, (-3.4, 20.6), (-8.9, 3.1))
    for y0, word, times in (0.0, "ZX", 4), (-6.2, "ZZXX", 2):
        ax.text(
            -1.7,
            y0 + 0.35,
            word,
            fontsize=14,
            weight="bold",
            ha="center",
            va="center",
            family="monospace",
        )
        ax.text(
            -1.7, y0 - 0.45, "again and\nagain", fontsize=9, ha="center", va="center", color=GREY
        )
        before = None
        for k, kind in enumerate(word * times):
            x = 0.9 + 2.45 * k
            if kind == "Z":
                box(ax, x, y0, 1.7, 1.5, "Z layer", Z, size=10)
                fixed = False
                continue
            box(ax, x, y0, 1.7, 1.5, "", X)
            for name, dx in ("a", -0.42), ("b", 0.42):
                ax.add_patch(Circle((x + dx, y0), 0.32, fc="white", ec=X, lw=1.4, zorder=5))
                ax.text(
                    x + dx,
                    y0 - 0.03,
                    f"${name}$",
                    ha="center",
                    va="center",
                    fontsize=11,
                    color=X,
                    zorder=6,
                )
            if before is not None and not fixed:
                ax.plot(
                    [before - 0.55, before - 0.55, before + 0.55, before + 0.55],
                    [y0 + 0.85, y0 + 1.05, y0 + 1.05, y0 + 0.85],
                    color=ORANGE,
                    lw=1.5,
                )
                ax.plot(
                    [x - 0.55, x - 0.55, x + 0.55, x + 0.55],
                    [y0 + 0.85, y0 + 1.05, y0 + 1.05, y0 + 0.85],
                    color=ORANGE,
                    lw=1.5,
                )
                top = 2.0
                ax.plot(
                    [before + 0.2, before + 0.2, x - 0.2, x - 0.2],
                    [y0 + 1.05, y0 + top, y0 + top, y0 + 1.05],
                    color=ORANGE,
                    lw=1.5,
                )
                ax.text(
                    (before + x) / 2,
                    y0 + top + 0.32,
                    "$ab$ = old $ab$ ?",
                    color=ORANGE,
                    ha="center",
                    va="center",
                    fontsize=10.5,
                )
            elif before is not None:
                for dx, down in (-0.42, 1.55), (0.42, 1.2):
                    ax.plot(
                        [before + dx, before + dx, x + dx, x + dx],
                        [y0 - 0.34, y0 - down, y0 - down, y0 - 0.34],
                        color=GREEN,
                        lw=1.6,
                        zorder=4,
                    )
                ax.text(
                    (before + x) / 2,
                    y0 - 2.0,
                    "$a$ = old $a$ ?   $b$ = old $b$ ?",
                    color=GREEN,
                    ha="center",
                    va="center",
                    fontsize=10.5,
                )
            before, fixed = x, True
    ax.text(
        9.5,
        -1.75,
        "The Z layer makes $a$ and $b$ random. Only their product, the stabilizer, survives.",
        ha="center",
        fontsize=10,
        color=GREY,
    )
    ax.text(-1.7, -8.0, "time →", ha="center", fontsize=10, color=GREY)
    save(fig, "papers_15_fixing")


def conveyor():
    """The overlapping layers of the word ZX."""
    fig, ax = canvas(10, 4.5, (-4.3, 15.7), (-7.75, 1.25))
    names = ["prepare", "gate 1", "gate 2", "gate 3", "measure"]
    kinds = ["Z", "Z", "X", "X", "Z", "Z", "X", "X"]
    for t, kind in enumerate(kinds):
        y = -0.85 * t
        ax.text(
            -0.75,
            y,
            f"layer {t}",
            ha="right",
            va="center",
            fontsize=10.5,
            color=COLOR[kind],
            weight="bold",
        )
        ax.text(
            -2.55,
            y,
            f"{kind} {'lower' if t % 2 == 0 else 'upper'}",
            ha="right",
            va="center",
            fontsize=9.5,
            color=GREY,
        )
        for stage, name in enumerate(names):
            strong = 1 <= stage <= 3
            box(
                ax,
                t + stage,
                y,
                0.92,
                0.66,
                name,
                COLOR[kind] if strong else GREY,
                size=7.8 if strong else 7,
            )
    ax.add_patch(
        Polygon(
            [(4.52, 0.55), (5.48, 0.55), (5.48, -6.4), (4.52, -6.4)],
            fc="none",
            ec=ORANGE,
            lw=1.8,
            ls=(0, (4, 2)),
            zorder=6,
        )
    )
    ax.text(
        5.0,
        -6.75,
        "one time step",
        ha="center",
        va="center",
        fontsize=10.5,
        color=ORANGE,
        weight="bold",
    )
    ax.text(
        5.0,
        -7.3,
        "three layers have a gate, on different data qubits: none of the $3L^2$ data qubits waits",
        ha="center",
        va="center",
        fontsize=9.5,
        color=ORANGE,
    )
    arrow(ax, (-0.4, 0.85), (12.4, 0.85), "time", GREY, shift=(0, 0.24))
    save(fig, "papers_15_conveyor")


# The Bolza surface, as in the notebook: the corners of the faces of the colours 0, 1 and 2.
FACES = [
    [[1, 2, 10, 13, 5, 6, 14, 9], [3, 4, 12, 15, 7, 0, 8, 11]],
    [[0, 1, 9, 12, 4, 5, 13, 8], [2, 3, 11, 14, 6, 7, 15, 10]],
    [[0, 1, 2, 3, 4, 5, 6, 7], [8, 11, 14, 9, 12, 15, 10, 13]],
]
LAYER = (X, GREEN, Z)


def geodesic(a, b):
    """The circle through a and b that meets the edge of the disc at right angles: centre and square
    of the radius.
    """
    x, y = np.linalg.solve(
        [[2 * a.real, 2 * a.imag], [2 * b.real, 2 * b.imag]], [1 + abs(a) ** 2, 1 + abs(b) ** 2]
    )
    return complex(x, y), x * x + y * y - 1


def reflect(z, a, b):
    """The mirror image of z at the line through a and b.

    A line through the middle of the disc is straight.
    """
    if abs((a.conjugate() * b).imag) < 1e-9:
        return (a - b) ** 2 / abs(a - b) ** 2 * z.conjugate()
    centre, square = geodesic(a, b)
    return centre + square / (z - centre).conjugate()


def arc(a, b):
    n = 1 + int(14 * abs(a - b))
    if abs((a.conjugate() * b).imag) < 1e-9:
        return [a, b]
    centre, _ = geodesic(a, b)
    first, turn = a - centre, cmath.phase((b - centre) / (a - centre))
    return [centre + first * cmath.exp(1j * turn * i / n) for i in range(n + 1)]


def tiles(depth):
    """Octagons of the hyperbolic plane with the qubits at their corners, from the middle to the
    outside.
    """
    faces = [(c, face) for c, pair in enumerate(FACES) for face in pair]
    r = math.sqrt(
        (1 / (math.tan(math.pi / 8) * math.tan(math.pi / 3)) - 1)
        / (1 / (math.tan(math.pi / 8) * math.tan(math.pi / 3)) + 1)
    )
    # The first octagon has the qubits 0 to 7, counterclockwise.
    todo = [(2, FACES[2][0], [r * cmath.exp(1j * math.pi * (2 * i + 1) / 8) for i in range(8)], 0)]
    seen, out = set(), []
    while todo:
        colour, names, corners, ring = todo.pop(0)
        key = tuple(np.round([sum(corners).real / 8, sum(corners).imag / 8], 6) + 0.0)
        if key in seen:
            continue
        seen.add(key)
        out.append((colour, names, corners, ring))
        if ring == depth:
            continue
        for i in range(8):
            a, b = names[i], names[(i + 1) % 8]
            other, face = next(
                (c, f)
                for c, f in faces
                if c != colour and any({f[j], f[(j + 1) % 8]} == {a, b} for j in range(8))
            )
            j = face.index(b)
            face = face[j:] + face[:j]
            if face[1] != a:  # the neighbour runs along the common edge in the other direction
                face = [face[0], *face[:0:-1]]
            assert face[:2] == [b, a]
            image = [reflect(z, corners[i], corners[(i + 1) % 8]) for z in corners]
            order = [(i + 1 - k) % 8 for k in range(8)]
            todo.append((other, face, [image[k] for k in order], ring + 1))
    return out


def tiling():
    """Left: octagons in the hyperbolic plane. Right: the 16 qubits and the 24 pairs."""
    fig, ax = canvas(10, 5.1, (-1.12, 3.1), (-1.215, 0.935))
    drawn, size = set(), 0.93
    ax.add_patch(Circle((0, -0.05), size, fc=PALE, ec=LINE, lw=1.2, zorder=0))
    fillings, thick, thin = {0: [], 1: [], 2: []}, [], []
    everything = tiles(3)
    for colour, _, corners, ring in everything:
        if max(abs(a - b) for a in corners for b in corners) < 0.02:
            continue
        line = [size * z - 0.05j for i in range(8) for z in arc(corners[i], corners[(i + 1) % 8])]
        fillings[colour].append(line)
        (thick if ring < 2 else thin).append(line)
    for colour, lines in fillings.items():
        path = Path.make_compound_path(
            *(Path([(z.real, z.imag) for z in line], closed=True) for line in lines)
        )
        ax.add_patch(PathPatch(path, fc=SOFT[LAYER[colour]], ec="none", zorder=1))
    for lines, width in (thick, 0.9), (thin, 0.4):
        path = Path.make_compound_path(
            *(Path([(z.real, z.imag) for z in line], closed=True) for line in lines)
        )
        ax.add_patch(PathPatch(path, fc="none", ec=INK, lw=width, zorder=2))
    for _, names, corners, ring in everything:
        if ring < 2:
            for z, name in zip(corners, names):
                key = (round(z.real, 5), round(z.imag, 5))
                if key not in drawn:
                    drawn.add(key)
                    big = abs(z) < 0.5
                    ax.add_patch(
                        Circle(
                            (size * z.real, size * z.imag - 0.05),
                            0.042 if big else 0.026,
                            fc="white",
                            ec=INK,
                            lw=0.9,
                            zorder=5,
                        )
                    )
                    ax.text(
                        size * z.real,
                        size * z.imag - 0.052,
                        str(name),
                        ha="center",
                        va="center",
                        fontsize=9 if big else 6,
                        color=NUMBER,
                        zorder=6,
                    )
    ax.text(
        0,
        -1.06,
        "octagons, three at every corner: too much for a flat plane.\nThe numbers repeat: there "
        "are only 16 qubits and 6 octagons",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )

    x0, y0 = 2.02, -0.05
    at = {
        i: (
            x0 + 0.80 * math.cos(math.pi * (2 * i + 1) / 8),
            y0 + 0.80 * math.sin(math.pi * (2 * i + 1) / 8),
        )
        for i in range(8)
    }
    at |= {
        8 + i: (
            x0 + 0.46 * math.cos(math.pi * (2 * i + 1) / 8),
            y0 + 0.46 * math.sin(math.pi * (2 * i + 1) / 8),
        )
        for i in range(8)
    }
    sides = {}
    for colour, pair in enumerate(FACES):
        for face in pair:
            for i in range(8):
                sides.setdefault(frozenset((face[i], face[(i + 1) % 8])), []).append(colour)
    for pair, colours in sides.items():
        a, b = pair
        ax.plot(
            *zip(at[a], at[b]),
            color=LAYER[3 - sum(colours)],
            lw=2.6,
            zorder=2,
            solid_capstyle="round",
        )
    for q, (x, y) in at.items():
        ax.add_patch(Circle((x, y), 0.052, fc="white", ec=INK, lw=1.3, zorder=5))
        ax.text(x, y - 0.003, str(q), ha="center", va="center", fontsize=9, color=NUMBER, zorder=6)
    for i, text in enumerate(("layer 0: XX", "layer 1: YY", "layer 2: ZZ")):
        ax.text(
            1.32 + 0.7 * i,
            -1.02,
            text,
            ha="center",
            va="center",
            fontsize=11,
            weight="bold",
            color=LAYER[i],
        )
    ax.text(
        x0,
        -1.14,
        "the 24 edges. Every octagon has two colours of edges",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
    )
    save(fig, "papers_15_tiling")


if __name__ == "__main__":
    triangles()
    fixing()
    conveyor()
    tiling()
