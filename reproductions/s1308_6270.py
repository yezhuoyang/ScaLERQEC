"""Surface code with holes: logical error rates down to 1e-19 (Bravyi and Vargo 2013), the paper
that introduced splitting here.

A hole, called defect, is a square of r x r plaquettes that are not measured. Two of them hold a
logical qubit in the planar surface code. A logical error is either a path of bit flips from one
hole to the other or a loop of phase flips around one hole. Both have at least 4 r errors. The paper
studies each of them on its own graph: bit flips on the plaquettes around both holes, and phase
flips on the sites around one hole. Errors at the outer border of the first one are left out. All
errors have the same weight there, and the choice between equally short corrections changes the rate
of paths by up to 13 % (r = 2, p = 0.08).

With noisy syndromes, a circuit with six steps is repeated 4 r times, and the rate is given per
repetition. As in the paper, the circuit is not simulated itself: it gives the probabilities of the
edges of the graph, which are added up for all errors in the circuit that flip the same two checks,
and then the edges fail independently.

For perfect syndromes, the codes and the measurement of their checks are programs in LogicalQ, see
`punctured`. The graph for noisy syndromes is written with Stim.

The paper has a drawing of this graph. It shows what the text leaves open: the graph has 4 r layers,
all of them as in the middle of a long experiment, without the edges that lead out of them; and the
line between the holes has the direction of the first and the last gate. With the first and the last
gate across this line, paths with r = 2 would be more likely by a factor between 2.5 (p = 0.015 %)
and 1.5 (0.6 %).
"""

from functools import lru_cache

import stim
from compare import Item, Study
from noises import noise_of
from punctured import LookAtOne, LookAtTwo

from scalerqec.logicalq import Trial

PAPER = "1308.6270"

# the directions to the data qubits, in the order of the gates
GATES = [(1, 0), (0, -1), (0, 1), (-1, 0)]


def lattice(r, kind, border=None):
    """The data qubits, the measured checks "X" and "Z", and the data qubits of which a logical
    error flips an odd number.

    Around the holes there are 4 r rows of plaquettes, or as many as `border` says.

    In these coordinates sites are at (even, even), plaquettes at (odd, odd), and the data qubits
    between them.
    """
    b = 4 * r if border is None else border
    if kind == "paths":
        width, height, holes = 2 * b + 6 * r - 1, 2 * b + r, [(b, b), (b + 5 * r - 1, b)]
    else:
        width, height, holes = 2 * b + r - 2, 2 * b + r - 2, [(b - 1, b - 1)]
    inside = {
        (2 * x + i, 2 * y + j) for x, y in holes for i in range(1, 2 * r) for j in range(1, 2 * r)
    }
    places = [
        (x, y) for x in range(2 * width + 1) for y in range(2 * height + 1) if (x, y) not in inside
    ]
    data = [q for q in places if (q[0] + q[1]) % 2]
    checks = {
        "X": [q for q in places if q[0] % 2 == q[1] % 2 == 0],
        "Z": [q for q in places if q[0] % 2 == q[1] % 2 == 1],
    }
    x, y = holes[0]
    if kind == "paths":  # the border of the left hole
        logical = [q for q in data if 2 * x <= q[0] <= 2 * (x + r) and 2 * y <= q[1] <= 2 * (y + r)]
    else:  # a straight line from the hole to the outer border
        logical = [(i, 2 * y + 1) for i in range(0, 2 * x + 1, 2)]
    return data, checks, logical


def neighbors(q, places):
    return [(q[0] + i, q[1] + j) for i, j in GATES if (q[0] + i, q[1] + j) in places]


def at_a_hole(r, q, border, distance=0):
    """At one of the two holes or between them, and not at the outer border."""
    x, y = q[0] - 2 * border, q[1] - 2 * border
    return -distance <= x <= 12 * r - 2 + distance and -distance <= y <= 2 * r + distance


@lru_cache(maxsize=8)
def look(kind, r):
    return (LookAtTwo if kind == "paths" else LookAtOne)(r)


def perfect_syndromes(r, kind) -> Trial:
    """All checks are measured without errors. For paths, the loop around the first hole and the Z checks
    count, and for loops, the path from the hole to the border and the X checks.
    """
    logical, checks = ([2], "Z") if kind == "paths" else ([0], "X")
    return look(kind, r).trial(observables=logical, detectors=checks, unproved=True)


def with_errors(r, kind):
    """The numbers of the qubits with errors: all of the code and, for paths, not those at the outer border."""
    data, _, _ = lattice(r, kind)
    right, low = map(max, zip(*data))
    inside = [(x, y) for x, y in data if kind == "loops" or 0 < x < right and 0 < y < low]
    return [(right + 1) * (y // 2) + y % 2 * (right // 2) + x // 2 for x, y in inside]


def flips(r, kind, p):
    """Bit flips for paths, and phase flips for loops."""
    return noise_of(PAPER, kind)(p=p, data=with_errors(r, kind))


def circuit(r, kind, p, rounds, border=None):
    """A round has six steps: prepare the ancillas, four gates, measure.

    A qubit without a gate is idle, with noise. The detectors belong to the Z checks for paths of
    bit flips, and to the X checks for loops of phase flips.
    """
    data, checks, logical = lattice(r, kind, border)
    basis, other = "ZX" if kind == "paths" else "XZ"
    number = {q: k for k, q in enumerate([*data, *checks["X"], *checks["Z"]])}
    ancillas = {kind: [number[q] for q in checks[kind]] for kind in "XZ"}
    qubits, n = list(range(len(data))), len(checks[basis])

    def line(name, targets):
        return " ".join([name, *map(str, targets)])

    steps = [line("RX", ancillas["X"]), line(f"Z_ERROR({p})", ancillas["X"])]
    steps += [line("R", ancillas["Z"]), line(f"X_ERROR({p})", ancillas["Z"])]
    steps.append(line(f"DEPOLARIZE1({p})", qubits))
    for i, j in GATES:
        pairs = [
            (kind, number[q], number.get((q[0] + i, q[1] + j)))
            for kind in "XZ"
            for q in checks[kind]
        ]
        gates = [
            q for kind, a, b in pairs if b is not None for q in ((a, b) if kind == "X" else (b, a))
        ]
        steps += [
            line("CX", gates),
            line(f"DEPOLARIZE2({p})", gates),
            line(f"DEPOLARIZE1({p})", {*number.values()} - {*gates}),
        ]
    steps.append(line(f"DEPOLARIZE1({p})", qubits))
    steps += [line(f"M{other}({p})", ancillas[other]), line(f"M{basis}({p})", ancillas[basis])]

    lines = [line("R" + basis, qubits)]
    for t in range(rounds):
        lines += steps
        for k, (x, y) in enumerate(checks[basis]):
            # this result and the one before
            back = [n - k, n - k + len(checks["X"]) + len(checks["Z"])][: t + 1]
            lines.append(line(f"DETECTOR({x}, {y}, {t})", [f"rec[-{i}]" for i in back]))
    lines.append(line("M" + basis, qubits))  # without noise
    result = {q: f"rec[{k - len(data)}]" for k, q in enumerate(data)}
    for k, q in enumerate(checks[basis]):
        lines.append(
            line(
                f"DETECTOR({q[0]}, {q[1]}, {rounds})",
                [f"rec[{k - n - len(data)}]", *(result[d] for d in neighbors(q, result))],
            )
        )
    lines.append(line("OBSERVABLE_INCLUDE(0)", [result[q] for q in logical]))
    return stim.Circuit("\n".join(lines))


def noisy_syndromes(r, kind, p, border=None):
    """The graph of the circuit.

    For a tiny p0, an edge has p0 times the sum of the probabilities; so p / p0 gives the sum for p.

    Of 4 r + 1 rounds, the detectors in the middle make 4 r layers that do not see the perfect
    beginning and end.
    """
    p0, lines = 1e-7, []
    border = 4 * r if border is None else border
    model = circuit(r, kind, p0, 4 * r + 1, border).detector_error_model()
    places = model.get_detector_coordinates()
    first = sum(t == 0 for _, _, t in places.values())
    for error in model.flattened():
        if error.type == "error":
            ends = [t.val for t in error.targets_copy() if t.is_relative_detector_id()]
            inside = all(1 <= places[k][2] <= 4 * r for k in ends)
            if inside and (
                len(ends) == 2 or kind == "paths" and at_a_hole(r, places[ends[0]], border, 1)
            ):
                flipped = [f"D{k - first}" for k in ends] + ["L0"] * (
                    len(ends) < len(error.targets_copy())
                )
                lines.append(f"error({error.args_copy()[0] * p / p0}) {' '.join(flipped)}")
    return stim.DetectorErrorModel("\n".join(lines))


def rows_around(r, p):
    """With 4 r rows around large holes, the tables for rare events would take gigabytes and hours.

    Errors far from the holes hardly matter: 4 rows instead of 8 change the rate for r = 2 by -4 %
    (paths, p = 0.3 %) and by less than 5 % (loops).
    """
    return 4 if r > 2 and p < 0.006 else 4 * r


def per_repetition(rate, r):
    return rate / (4 * r)


def perfect_paths(r) -> Trial:
    return perfect_syndromes(r, "paths")


def perfect_loops(r) -> Trial:
    return perfect_syndromes(r, "loops")


study = Study(
    paper=PAPER,
    title="Simulation of rare events in quantum error correction",
    authors="S. Bravyi, A. Vargo",
    journal="Phys. Rev. A 88, 062308 (2013)",
    drawn=(
        "The smallest code of the paper, two holes with r = 2, with less around them than the 8 rows of the paper",
        lambda: circuit(2, "paths", 0.001, 2, border=2),
    ),
    items=[
        Item(
            "Perfect syndromes, paths",
            build=perfect_paths,
            noise=lambda r, p: flips(r, "paths", p),
            decoder="pymatching",
        ),
        Item(
            "Perfect syndromes, loops",
            build=perfect_loops,
            noise=lambda r, p: flips(r, "loops", p),
            decoder="pymatching",
        ),
        Item(
            "Noisy syndromes, paths",
            build=lambda r, p: noisy_syndromes(r, "paths", p, rows_around(r, p)),
            decoder="pymatching",
            convert=per_repetition,
        ),
        Item(
            "Noisy syndromes, loops",
            build=lambda r, p: noisy_syndromes(r, "loops", p, rows_around(r, p)),
            decoder="pymatching",
            convert=per_repetition,
        ),
    ],
)
