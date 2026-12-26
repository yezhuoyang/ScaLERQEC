"""The figures of papers/16_lattice_surgery.ipynb."""

import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from style import GREEN, GREY, INK, LINE, ORANGE, X, Z, arrow, canvas, plt, qubit, save

from scalerqec import Program, codes

COLOR = {"X": X, "Z": Z}
CORNERS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def shape(ax, corners, kind, middle=None, alpha=0.3, edge=False):
    """The face of a check. With two corners it is a triangle that points to the ancilla."""
    corners = [tuple(c) for c in corners]
    if len(corners) < 3:
        corners.append(middle)
    x, y = np.mean(corners, axis=0)
    corners.sort(key=lambda c: np.arctan2(c[1] - y, c[0] - x))
    ax.add_patch(
        Polygon(
            corners,
            closed=True,
            fc=COLOR[kind],
            ec=COLOR[kind] if edge else "white",
            alpha=alpha,
            lw=2 if edge else 1,
            zorder=2 if edge else 1,
        )
    )


def surgery():
    """ZZ of two patches of distance 3: before, during."""
    d = 3
    code = codes.surface_code(d)
    fig, ax = canvas(10, 3.45, (-1.0, 18.6), (-4.55, 2.2))

    def draw(x0, places, rows, new=()):
        for kind, hx in rows:
            for row in hx:
                on = [int(q) for q in np.flatnonzero(row)]
                at = [(x0 + places[q][0], -places[q][1]) for q in on]
                x, y = np.mean(at, axis=0)
                if len(on) == 2:
                    if at[0][0] == at[1][0]:
                        x += 0.55 if x > x0 + min(p[0] for p in places) + 0.1 else -0.55
                    else:
                        y += 0.55 if y > -0.5 else -0.55
                mine = bool(new) and kind == "Z" and any(q in new for q in on)
                shape(ax, at, kind, (x, y), 0.65 if mine else 0.28, mine)
        for q, (x, y) in enumerate(places):
            qubit(ax, x0 + x, -y, r=0.13, fill=ORANGE if q in new else "white")

    rows = [("X", code.hx), ("Z", code.hz)]
    grid = [(q % d, q // d) for q in range(d * d)]
    draw(0, grid, rows)
    draw(4, grid, rows)
    program = Program()
    a, b = program.block(code), program.block(code)
    program.surgery("ZZ", a, b, rounds=1)
    patch = next(iter(program._regions.values()))[0]
    places = [*grid, *((x + 4, y) for x, y in grid), *((3, y) for y in range(d))]
    x0 = 11
    draw(
        x0,
        places,
        [("X", patch.code.hx), ("Z", patch.code.hz)],
        new={*range(2 * d * d, 2 * d * d + d)},
    )
    ax.text(1, 1.75, "patch a", ha="center", fontsize=11, weight="bold")
    ax.text(5, 1.75, "patch b", ha="center", fontsize=11, weight="bold")
    ax.text(x0 + 3, 1.75, "one patch, for some rounds", ha="center", fontsize=11, weight="bold")
    arrow(ax, (7.75, -0.85), (9.75, -0.85), "join")
    arrow(ax, (9.75, -1.25), (7.75, -1.25), "cut", shift=(0, -0.3))
    ax.text(3, -3.45, "two logical qubits", ha="center", va="center", fontsize=10, color=GREY)
    ax.text(
        x0 + 3,
        -3.75,
        "The product of the four dark blue checks:\nevery orange qubit is in two of them and "
        "cancels.\n" + r"What remains is $Z_a Z_b$: the edge of a times the edge of b.",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
        linespacing=1.4,
    )
    save(fig, "papers_16_surgery")


def checks(data, d):
    found = {}
    for x, y in {(x + a, y + b) for x, y in data for a, b in CORNERS}:
        corners = {(x + a, y + b) for a, b in CORNERS} & data
        kind = "XZ"[(x + y) // 2 % 2]
        end = y == 4 * d - 1 or (y == 2 * d - 1 and (0, 0) not in data)
        if (
            len(corners) == 4
            or (kind == "Z" and end and len(corners) == 2)
            or (kind == "X" and not end)
        ):
            found[x, y] = kind, corners
    return found


def region():
    """The two patches of the paper for d = 3, apart and joined."""
    d = 3
    legs = {
        (x, y) for x in range(0, 6 * d, 2) for y in range(2 * d, 4 * d, 2) if not 2 * d <= x < 4 * d
    }
    bridge = {(x, y) for x in range(0, 6 * d, 2) for y in range(0, 2 * d, 2)}
    fig, ax = canvas(10, 5.0, (-2.6, 45.4), (-17.6, 6.4))
    for x0, data in (0, legs), (25, legs | bridge):
        for (x, y), (kind, corners) in checks(data, d).items():
            shape(ax, [(x0 + a, -b) for a, b in corners], kind, (x0 + x, -y), 0.28)
        for x, y in data:
            qubit(ax, x0 + x, -y, r=0.27, fill=ORANGE if (x, y) in bridge else "white")
        for x, name in (2, "a"), (14, "b"):
            ax.text(
                x0 + x,
                -12.9,
                f"patch {name}",
                ha="center",
                va="center",
                fontsize=10.5,
                weight="bold",
            )
    ax.text(
        8,
        3.6,
        "apart: d - 1 rounds before,\nand d - 1 rounds after",
        ha="center",
        va="center",
        fontsize=10.5,
        linespacing=1.4,
    )
    ax.text(33, 4.1, "joined: d + 1 rounds", ha="center", va="center", fontsize=10.5)
    path = (
        [(4, y) for y in range(10, 3, -2)]
        + [(x, 4) for x in range(6, 11, 2)]
        + [(12, y) for y in range(6, 11, 2)]
    )
    ax.plot(
        [25 + x for x, _ in path],
        [-y for _, y in path],
        color=GREEN,
        lw=5,
        alpha=0.75,
        zorder=4,
        solid_capstyle="round",
    )
    ax.text(
        33,
        -8.2,
        "the operator\nthat is tested",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREEN,
        linespacing=1.3,
    )
    for start, end in (
        ((23.9, -9.0), (30.1, -9.0)),
        ((35.9, -9.0), (42.1, -9.0)),
        ((33, 1.1), (33, -5.1)),
    ):
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="<|-|>",
                mutation_scale=15,
                lw=2.4,
                color=INK,
                zorder=8,
                shrinkA=0,
                shrinkB=0,
            )
        )
    ax.text(
        21,
        -15.9,
        "Black: the shortest chains of X errors that change the green operator. They go sideways "
        "in the patches, and up and down in the new part.",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
    )
    ax.text(
        8,
        -4.2,
        "orange: new qubits\n(on the right side)",
        ha="center",
        va="center",
        fontsize=9.5,
        color=GREY,
        linespacing=1.3,
    )
    save(fig, "papers_16_region")


def hooks():
    """A fault in the middle of an X check, and how such faults join in time."""
    fig, ax = canvas(10, 4.5, (-1.2, 21.0), (-7.0, 2.95))
    x0 = 0.3
    ax.add_patch(Rectangle((x0, -2), 2, 2, fc=X, alpha=0.25, zorder=1))
    for i, (x, y) in enumerate([(0, 0), (0, -2), (2, 0), (2, -2)]):
        late = i > 1
        qubit(ax, x0 + x, y, r=0.24, fill=ORANGE if late else "white")
        ax.text(
            x0 + x + (0.5 if x else -0.5),
            y + 0.1,
            str(i + 1),
            ha="center",
            va="center",
            fontsize=12,
            weight="bold",
            color=ORANGE if late else INK,
        )
        ax.plot([x0 + 1, x0 + x], [-1, y], color=ORANGE if late else GREY, lw=1.6, zorder=2)
    ax.add_patch(Rectangle((x0 + 0.75, -1.25), 0.5, 0.5, fc=X, zorder=5))
    ax.text(
        x0 + 1,
        -1.01,
        "X",
        color="white",
        ha="center",
        va="center",
        fontsize=10,
        weight="bold",
        zorder=6,
    )
    ax.text(x0 + 1, 2.2, "a hook", ha="center", fontsize=12, weight="bold")
    ax.text(
        x0 + 1,
        -4.35,
        "The ancilla of an X check\nhas a bit flip after gate 2.\nGates 3 and 4 copy it:\ntwo X "
        "errors, one above\nthe other, by one fault.",
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
        linespacing=1.45,
    )

    rounds, rows = 6, 4
    for left, title, text, alternating in (
        (6.4, "normal", "the same order in every round", False),
        (14.4, "alternating", "backwards in every second round", True),
    ):
        at = lambda t, row: (left + t * 1.15, -row * 1.35)
        ax.text(left + 2.9, 2.2, title, ha="center", fontsize=12, weight="bold")
        ax.text(left + 2.9, 1.5, text, ha="center", fontsize=10, color=GREY)
        for t in range(rounds):
            for row in range(rows):
                ax.plot(*at(t, row), "o", ms=8, mfc="white", mec=Z, mew=1.6, zorder=5)
            ax.text(at(t, 0)[0], -4.75, t + 7, ha="center", va="center", fontsize=9.5, color=GREY)
        for t in range(rounds - 1):
            for row in range(rows - 1):
                backwards = alternating and t % 2 == 1
                start, end = (
                    (at(t + 1, row), at(t, row + 1))
                    if backwards
                    else (at(t, row), at(t + 1, row + 1))
                )
                chain = not alternating and t - row == 1
                ax.plot(
                    [start[0], end[0]],
                    [start[1], end[1]],
                    color=ORANGE,
                    lw=4.5 if chain else 1.6,
                    alpha=1 if chain else 0.75,
                    zorder=4 if chain else 3,
                    solid_capstyle="round",
                )
        if not alternating:
            for (ta, ra), (tb, rb) in (((1, 0), (0.45, -0.62)), ((4, 3), (4.55, 3.62))):
                a, b = at(ta, ra), at(tb, rb)
                ax.plot(
                    [a[0], b[0]],
                    [a[1], b[1]],
                    color=ORANGE,
                    lw=4.5,
                    zorder=4,
                    solid_capstyle="round",
                )
        ax.plot([left - 0.5, left + 6.25], [0.95, 0.95], color=LINE, lw=1.4, ls="--")
        ax.text(left + 2.9, -5.25, "round", ha="center", va="center", fontsize=10, color=GREY)
    ax.text(
        5.75,
        -2.0,
        "down through the new part",
        rotation=90,
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
    )
    ax.text(
        13.3,
        -6.2,
        "Circles: the detectors of the Z checks of one column.\nA line is a hook. It fires the "
        "two detectors at its ends.",
        linespacing=1.4,
        ha="center",
        va="center",
        fontsize=10,
        color=GREY,
    )
    save(fig, "papers_16_hooks")


if __name__ == "__main__":
    for draw in (surgery, region, hooks):
        draw()
    plt.close("all")
