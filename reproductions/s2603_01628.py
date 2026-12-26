"""No more hooks in the surface code (Hirai, Ikari, Ueno, Suzuki 2026): lattice surgery for XX with
different orders of the gates.

Two patches with d x d data qubits are the legs of a U, whose upper part has d x 3d new data qubits.
For d + 1 rounds the checks of the whole U are measured, with d - 1 rounds of the two patches alone
before and after. The observable is Z_A Z_B, which the surgery must not change. It fails if a chain
of X errors crosses a leg from left to right, or the upper part from top to bottom. Errors on the
ancillas of X checks in the middle of a round ("hooks") make vertical steps of two qubits. This is
harmless in the legs, but not in the upper part.

`Program.surgery` joins two patches by a strip between them. This region has another form, and the
order of the gates changes from round to round, so the circuit is written here.
"""

from itertools import count

import stim
from compare import Item, Study

from scalerqec import SD6NoiseModel, SI1000NoiseModel

# The corners of a face for the four layers of gates. The way back is the same in the opposite
# order.
ORDER = {"X": [(-1, -1), (-1, 1), (1, -1), (1, 1)], "Z": [(-1, -1), (1, -1), (-1, 1), (1, 1)]}


def faces(data, d):
    """The checks on these data qubits: place of the ancilla -> kind."""
    found = {}
    for x, y in {(x + a, y + b) for x, y in data for a, b in ORDER["X"]}:
        kind = "XZ"[(x + y) // 2 % 2]
        corners = sum((x + a, y + b) in data for a, b in ORDER["X"])
        # the legs end in Z checks, all other sides have X checks
        end = y == 4 * d - 1 or (y == 2 * d - 1 and (0, 0) not in data)
        if corners == 4 or (kind == "Z" and end and corners == 2) or (kind == "X" and not end):
            found[x, y] = kind
    return found


def xx_surgery(d, schedule, merged=None, around=None, basis="Z"):
    """The circuit without noise. y grows downwards; data qubits have even coordinates, ancillas odd
    ones.
    """
    legs = {
        (x, y)
        for x in [*range(0, 2 * d, 2), *range(4 * d, 6 * d, 2)]
        for y in range(2 * d, 4 * d, 2)
    }
    bridge = {(x, y) for x in range(0, 6 * d, 2) for y in range(0, 2 * d, 2)}
    apart, joined = faces(legs, d), faces(legs | bridge, d)
    around, merged = around or d - 1, merged or d + 1
    rounds = (
        [(legs, apart)] * around + [(legs | bridge, joined)] * merged + [(legs, apart)] * around
    )
    number = {q: i for i, q in enumerate(sorted(legs | bridge) + sorted(joined))}
    lines = [f"QUBIT_COORDS({x}, {y}) {i}" for (x, y), i in number.items()]
    records = count()
    # what was measured last: place -> numbers of outcomes whose product is the check, or the data
    # qubit
    outcome = {}

    def add(name, places):
        if places:
            lines.append(f"{name} " + " ".join(str(number[q]) for q in places))

    def detector(x, y, t, known):
        lines.append(
            f"DETECTOR({x}, {y}, {t}) " + " ".join(f"rec[{r - total}]" for r in sorted(known))
        )

    for t, (data, checks) in enumerate(rounds):
        new = data - rounds[t - 1][0] if t else data
        gone = data - rounds[t + 1][0] if t + 1 < len(rounds) else data
        turned = [q for q, kind in checks.items() if kind == "X"]
        add("R", [*new, *checks])
        lines.append("TICK")
        add("H", [*turned, *(new if basis == "X" else ())])
        lines.append("TICK")
        for layer in range(4):
            step = 3 - layer if schedule == "alternating" and t % 2 == 0 else layer
            pairs = [
                (a, (a[0] + ORDER[kind][step][0], a[1] + ORDER[kind][step][1]), kind)
                for a, kind in checks.items()
            ]
            add(
                "CX",
                [
                    q
                    for a, b, kind in pairs
                    if b in data
                    for q in ((a, b) if kind == "X" else (b, a))
                ],
            )
            lines.append("TICK")
        add("H", [*turned, *(gone if basis == "X" else ())])
        lines.append("TICK")
        add("M", [*checks, *gone])
        if t + 1 < len(rounds):
            lines.append("TICK")
        now = {q: {next(records)} for q in [*checks, *gone]}
        total = max(max(x) for x in now.values()) + 1
        for (x, y), kind in checks.items():
            before = outcome.get((x, y))
            if (
                before is not None
                or (kind == basis and t == 0)
                or (kind == basis and {(x + a, y + b) for a, b in ORDER["X"]} & data <= new)
            ):
                detector(x, y, t, now[x, y] ^ (before or set()))
        outcome = {q: now[q] for q in checks if q in now}
        for (x, y), kind in checks.items():
            mine = {(x + a, y + b) for a, b in ORDER["X"]} & data
            # the data qubits that are left know the check together with those that were measured
            if kind == basis and mine & gone:
                known = now[x, y].union(*(now[q] for q in mine & gone))
                if mine <= gone:
                    detector(x, y, t + 1, known)
                else:
                    outcome[x, y] = known
        outcome = {
            q: x for q, x in outcome.items() if t + 1 < len(rounds) and q in rounds[t + 1][1]
        }
        if t == around + merged - 1:
            # it closes the U between the legs
            path = set().union(*(now[x, 2 * d - 2] for x in range(2 * d - 2, 4 * d, 2)))
    sides = set().union(*(now[x, y] for x in (2 * d - 2, 4 * d) for y in range(2 * d, 4 * d, 2)))
    lines.append(
        "OBSERVABLE_INCLUDE(0) " + " ".join(f"rec[{r - total}]" for r in sorted(path | sides))
    )
    return stim.Circuit("\n".join(lines))


def noisy(schedule, d, p, noise="SD6"):
    return {"SD6": SD6NoiseModel, "SI1000": SI1000NoiseModel}[noise](p).apply(
        xx_surgery(d, schedule)
    )


study = Study(
    paper="2603.01628",
    title="No More Hooks in the Surface Code: Distance-Preserving Syndrome Extraction for Arbitrary Layouts at Minimum Depth",
    authors="Y. Hirai, S. Ikari, Y. Ueno, Y. Suzuki",
    journal="arXiv (2026)",
    items=[
        Item(
            "Logical XX measurement, normal order of the gates", build=noisy, decoder="pymatching"
        ),
        Item(
            "Logical XX measurement, alternating order of the gates",
            build=noisy,
            decoder="pymatching",
        ),
        Item("The same with SI1000 noise, normal order", build=noisy, decoder="pymatching"),
        Item("The same with SI1000 noise, alternating order", build=noisy, decoder="pymatching"),
    ],
)
