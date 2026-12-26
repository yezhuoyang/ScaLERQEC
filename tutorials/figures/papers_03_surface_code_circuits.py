"""The figures of papers/03_surface_code_circuits.ipynb.

The circuits are those of the notebook: its functions are read from the file.
"""

import json
import re
from collections import Counter, defaultdict
from itertools import count

import stim
from matplotlib.patches import Rectangle
from style import GREY, HERE, INK, LINE, NUMBER, ORANGE, SOFT, X, Z, arrow, canvas, plt, qubit, save

from scalerqec import codes

SPACE = {
    "codes": codes,
    "stim": stim,
    "Counter": Counter,
    "defaultdict": defaultdict,
    "count": count,
}
for cell in json.loads(
    (HERE.parent / "papers" / "03_surface_code_circuits.ipynb").read_text(encoding="utf-8")
)["cells"]:
    source = "".join(cell["source"])
    if cell["cell_type"] == "code" and re.search(
        r"^def (square_grid|role|hexagonal_grid|pentagons)\b", source, re.MULTILINE
    ):
        # without the lines that print
        exec(source.split("\nprint(")[0].split("\nfor circuit in ")[0], SPACE)
square_grid, hexagonal_grid, pentagons = (
    SPACE[name] for name in ("square_grid", "hexagonal_grid", "pentagons")
)


def square_places(d):
    """Data qubits at (column, row), and every ancilla of the square grid in the middle of its
    check.
    """
    surface = codes.surface_code(d)
    places = {q: (q % d, q // d) for q in range(d * d)}
    for a, row in enumerate([*surface.hx, *surface.hz], d * d):
        corners = [places[q] for q in row.nonzero()[0].tolist()]
        x, y = (sum(c[k] for c in corners) / len(corners) for k in (0, 1))
        if len(corners) == 2:
            x, y = {0: -0.5, d - 1: d - 0.5}.get(x, x), {0: -0.5, d - 1: d - 0.5}.get(y, y)
        places[a] = x, y
    return places


def hexagonal_places(d):
    return {
        q: (q % d + 0.5 * (q >= d * d), q % (d * d) // d + 0.5 * (q >= d * d))
        for q in range(2 * d * d - 1)
    }


def couplers(circuit):
    """Which qubits share a gate, and the gates of every time step."""
    steps, t = defaultdict(list), 0
    for line in circuit.flattened():
        t += line.name == "TICK"
        if line.name == "CX":
            steps[t] += [frozenset(q.value for q in pair) for pair in line.target_groups()]
    return {pair for gates in steps.values() for pair in gates}, steps


def dot(ax, x, y, data, *, kind=None, r=0.13):
    if data:
        qubit(ax, x, y, r=r, fill=kind or "white")
    else:
        s = 1.6 * r
        ax.add_patch(
            Rectangle((x - s / 2, y - s / 2), s, s, fc=kind or "#dddddd", ec=INK, lw=1.2, zorder=5)
        )


def grids():
    """Which qubits have to interact, for d = 3."""
    fig, ax = canvas(10, 3.9, (-0.9, 12.9), (3.75, -1.65))
    d = 3
    for x0, name, circuit, places in (
        (0, "square grid", square_grid(d, 4), square_places(d)),
        (4.9, "hexagonal grid", hexagonal_grid(d, 4), hexagonal_places(d)),
    ):
        pairs, _ = couplers(circuit)
        for a, b in pairs:
            ax.plot(
                *zip(*((x0 + places[q][0], places[q][1]) for q in (a, b))),
                color=GREY,
                lw=1.8,
                zorder=1,
            )
        for q, (x, y) in places.items():
            dot(ax, x0 + x, y, q < d * d)
        most = max(Counter(q for pair in pairs for q in pair).values())
        ax.text(x0 + 1.1, -1.25, name, ha="center", fontsize=12.5, weight="bold")
        ax.text(
            x0 + 1.1,
            3.2,
            f"{len(places)} qubits, at most {most} couplers",
            ha="center",
            fontsize=10,
            color=GREY,
        )
    x0, surface, code = 9.8, square_places(d), pentagons(d)
    places = {q: (q % d, q // d) for q in range(d * d)}
    partners = defaultdict(list)
    for layer in code.layers:
        for pair in layer:
            if len(pair) == 2 and min(q for q, _ in pair) < d * d:
                partners[pair[1][0]].append(pair[0][0])
    # the ancilla is near its two data qubits, inside its check
    for a, (first, second) in partners.items():
        middle = [(places[first][k] + places[second][k]) / 2 for k in (0, 1)]
        across = 0 if places[first][0] == places[second][0] else 1
        other = [
            b
            for layer in code.layers
            for pair in layer
            if len(pair) == 2 and a in dict(pair)
            for b in dict(pair)
            if b >= d * d and b != a
        ]
        if other:
            target = [(places[q][across]) for q in partners[other[0]]]
            sign = 1 if target[0] > middle[across] else -1
        else:
            sign = -1 if middle[across] == 0 else 1
        middle[across] += 0.27 * sign
        places[a] = tuple(middle)
    for layer in code.layers:
        for pair in layer:
            if len(pair) == 2:
                (a, pauli), (b, _) = pair
                ax.plot(
                    *zip(*((x0 + places[q][0], places[q][1]) for q in (a, b))),
                    color={"X": X, "Z": Z}[pauli],
                    lw=2.4,
                    zorder=1,
                )
    for q, (x, y) in places.items():
        dot(ax, x0 + x, y, q < d * d, r=0.13 if q < d * d else 0.1)
    ax.text(x0 + 1.1, -1.25, "pairs on pentagons", ha="center", fontsize=12.5, weight="bold")
    ax.text(
        x0 + 1.1,
        3.2,
        f"{code.n} qubits, no gates. Red XX, blue ZZ",
        ha="center",
        fontsize=10,
        color=GREY,
    )
    ax.text(
        5.9,
        3.66,
        "circles: data qubits.  squares: ancillas.  The code has distance 3 in all three",
        ha="center",
        fontsize=10,
        color=GREY,
    )
    save(fig, "papers_03_grids")
    assert surface


def regions():
    """The detecting region of one X check, for d = 5, while it shrinks."""
    fig, ax = canvas(10, 4.75, (-2.9, 17.9), (8.7, -1.45))
    d = 5
    rows = []
    for circuit, places, _start in (
        (square_grid(d, 6), square_places(d), None),
        (hexagonal_grid(d, 8), hexagonal_places(d), None),
    ):
        found = circuit.detecting_regions()
        for detector in range(circuit.num_detectors):
            region = found[stim.DemTarget(f"D{detector}")]
            ticks = sorted(region)
            last = region[ticks[-1]]
            sizes = [sum(p != 0 for p in region[t]) for t in ticks]
            corner = (
                [places[q] for q in range(len(last)) if last[q]] if sizes[-1] == 1 else [(9, 9)]
            )
            if (
                ticks[0] > 10
                and len(ticks) == 11
                and corner[0] == (2.5, 1.5)
                and {"_XYZ"[p] for p in last} == {"_", "X"}
            ):
                rows.append((circuit, places, region, ticks[-5:]))
                break
    for y0, name, (circuit, places, region, ticks) in zip(
        (0, 4.4), ("square\ngrid", "hexagonal\ngrid"), rows
    ):
        pairs, steps = couplers(circuit)
        ax.text(-2.75, y0 + 1.0, name, fontsize=12.5, weight="bold", va="center")
        places = {q: (x - 1, y - 0.75) for q, (x, y) in places.items()}
        shown = {q for q, (x, y) in places.items() if -0.1 <= x <= 2.6 and -0.3 <= y <= 2.3}
        for n, t in enumerate(ticks):
            x0 = 3.75 * n
            for a, b in pairs:
                if {a, b} <= shown:
                    ax.plot(
                        *zip(*((x0 + places[q][0], y0 + places[q][1]) for q in (a, b))),
                        color=LINE,
                        lw=1.2,
                        zorder=1,
                    )
            inside = {q for q in range(len(region[t])) if region[t][q]}
            assert inside <= shown, (inside, shown)
            for a, b in steps[t]:  # the gates between this moment and the last one
                if (
                    n
                    and {a, b} <= shown
                    and (
                        a in inside
                        or b in inside
                        or {a, b} & {q for q in range(len(region[t - 1])) if region[t - 1][q]}
                    )
                ):
                    ax.plot(
                        *zip(*((x0 + places[q][0], y0 + places[q][1]) for q in (a, b))),
                        color=ORANGE,
                        lw=4,
                        zorder=2,
                        solid_capstyle="round",
                    )
            for q in shown:
                x, y = places[q]
                dot(ax, x0 + x, y0 + y, q < d * d, kind=X if q in inside else None, r=0.17)
                if q in inside:
                    ax.text(
                        x0 + x,
                        y0 + y + 0.01,
                        q,
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white",
                        weight="bold",
                        zorder=7,
                    )
            if n:
                arrow(ax, (x0 - 0.98, y0 + 1.0), (x0 - 0.5, y0 + 1.0))
            if y0 == 0:
                ax.text(
                    x0 + 1.05,
                    -0.95,
                    (
                        "after the reset",
                        "after gate layer 1",
                        "after layer 2",
                        "after layer 3",
                        "after layer 4",
                    )[n],
                    ha="center",
                    fontsize=10.5,
                    color=INK,
                )
            ax.text(
                x0 + 1.05,
                y0 + 2.75,
                f"{len(inside)} qubit{'s' * (len(inside) > 1)}",
                ha="center",
                fontsize=10,
                color=X,
            )
    ax.text(
        7.5,
        8.2,
        "red: the region.  circles: data qubits.  squares: ancillas.  orange: the gates that have "
        "just moved it",
        ha="center",
        fontsize=10,
        color=GREY,
    )
    save(fig, "papers_03_region")


def tile():
    """The five pair measurements of an X check, as in pentagons() of the notebook."""
    fig, ax = canvas(10, 3.15, (-0.6, 16.6), (-1.55, 3.9))
    spots = {"1": (0, 0), "2": (0, 2), "3": (2, 0), "4": (2, 2), "a": (0.45, 1), "b": (1.55, 1)}
    steps = (
        ("layer 0", [("1", "a"), ("3", "b")], X, "XX"),
        ("layer 1", [("a", "b")], Z, "ZZ"),
        ("layer 2", [("2", "a"), ("4", "b")], X, "XX"),
        ("layer 3", [], Z, "Z"),
    )
    for n, (name, pairs, color, _text) in enumerate(steps):
        x0 = 4.35 * n
        ax.add_patch(Rectangle((x0, 0), 2, 2, fc=X, alpha=0.08, ec="none", zorder=0))
        for pair in pairs:
            (ax_, ay), (bx, by) = (spots[q] for q in pair)
            ax.plot(
                [x0 + ax_, x0 + bx], [ay, by], color=color, lw=5, zorder=2, solid_capstyle="round"
            )
        for q, (x, y) in spots.items():
            if q in "ab":
                alone = n == 3
                ax.add_patch(
                    Rectangle(
                        (x0 + x - 0.2, y - 0.2),
                        0.4,
                        0.4,
                        fc=Z if alone else "#dddddd",
                        ec=INK,
                        lw=1.2,
                        zorder=5,
                    )
                )
                ax.text(
                    x0 + x,
                    y - 0.02,
                    q,
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="white" if alone else INK,
                    zorder=6,
                )
            else:
                qubit(ax, x0 + x, y, q, r=0.24, side=(0, -0.02), size=11)
        ax.text(x0 + 1, 3.25, name, ha="center", fontsize=11.5, weight="bold")
        ax.text(
            x0 + 1,
            2.62,
            ("X₁Xₐ and X₃X_b", "ZₐZ_b", "X₂Xₐ and X₄X_b", "Zₐ and Z_b alone")[n]
            .replace("X_b", r"X$_b$")
            .replace("Z_b", r"Z$_b$"),
            ha="center",
            fontsize=10.5,
            color=color,
        )
        if n < 3:
            arrow(ax, (x0 + 2.75, 1), (x0 + 3.6, 1))
    ax.text(
        7.5,
        -0.95,
        r"$(X_1X_a)\,(X_3X_b)\,(X_2X_a)\,(X_4X_b)\;=\;X_1X_2X_3X_4$",
        ha="center",
        va="center",
        fontsize=14,
        color=X,
    )
    save(fig, "papers_03_tile")
    assert SOFT and NUMBER


if __name__ == "__main__":
    for draw in (grids, regions, tile):
        draw()
    plt.close("all")
