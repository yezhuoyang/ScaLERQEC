"""The subsystem toric code with gauge fixing (Higgott and Breuckmann 2021).

Every face of a square lattice on a torus has four triangles of three qubits, two of Z and two of X.
They are the gauge operators that are measured, and the two triangles of a kind together are a
stabilizer. A schedule is a word such as ZZXX: after a layer of X triangles, only the product of the
two is compared with its last value. But if the layer before was of X too, every single triangle has
its value from before. This is "gauge fixing": it gives more and smaller detectors.

The layers overlap in time: in the middle of the experiment every data qubit has a CX gate in every
step. So this script writes the steps itself. Only the X triangles are decoded, and a failure is a Z
error of any of the two logical qubits.
"""

from pathlib import Path

import stim
from compare import Choice, Item, Ours, Study

from scalerqec import CustomNoiseModel, threshold

POINTS = Path(__file__).parent / "results"


def circuit(L, schedule, p, gauge_fixing=True):
    # on the vertex v, on the edge h to the right of it, or on the edge w below it
    def qubit(kind, r, c):
        return 3 * (r % L * L + c % L) + "vhw".index(kind)

    faces = [(r, c) for r in range(L) for c in range(L)]
    triangles = {  # the first one of each kind begins one step later
        "Z": (
            [[qubit("v", r, c), qubit("h", r, c), qubit("w", r, c)] for r, c in faces],
            [
                [qubit("v", r + 1, c + 1), qubit("h", r + 1, c), qubit("w", r, c + 1)]
                for r, c in faces
            ],
        ),
        "X": (
            [[qubit("v", r, c + 1), qubit("h", r, c), qubit("w", r, c + 1)] for r, c in faces],
            [[qubit("v", r + 1, c), qubit("h", r + 1, c), qubit("w", r, c)] for r, c in faces],
        ),
    }
    data, F = 3 * L * L, L * L
    steps = [[] for _ in range(2 * len(schedule) + 4)]
    for k, kind in enumerate(schedule):
        for which in 0, 1:
            # Layers of the same kind overlap, so they take turns with two sets of ancillas.
            ancillas = [
                data + F * (4 * (k % 2) + 2 * "ZX".index(kind) + which) + f for f in range(F)
            ]
            start = 2 * k + 1 + (which == 0)
            text = " ".join(map(str, ancillas))
            steps[start - 1].append(f"{'R' if kind == 'Z' else 'RX'} {text}")
            for i in range(3):
                gates = [
                    (t[i], a) if kind == "Z" else (a, t[i])
                    for t, a in zip(triangles[kind][which], ancillas)
                ]
                steps[start + i].append("CX " + " ".join(f"{a} {b}" for a, b in gates))
            steps[start + 3].append((k, which, f"{'M' if kind == 'Z' else 'MX'} {text}"))
    lines, results, total = [f"RX[ideal] {' '.join(map(str, range(data)))}"], {}, 0
    for step in steps:
        lines.append("TICK")
        for op in step:
            if isinstance(op, tuple):
                k, which, op = op
                results[k, which] = total  # the number of the first result
                total += F
            lines.append(op)
    lines += ["TICK", f"MX[ideal] {' '.join(map(str, range(data)))}"]
    end = total + data

    # The values of the triangles after each layer of X: which results give them. The first state
    # has known values without any result.
    values, fixed = [[[]] * F] * 2, True
    for k, kind in enumerate(schedule + "."):
        if kind == "Z":
            fixed = False
            continue
        if kind == "X":
            new = [[[results[k, which] + f] for f in range(F)] for which in (0, 1)]
        else:  # the data qubits at the end
            new = [
                [[total + q for q in triangle] for triangle in triangles["X"][which]]
                for which in (0, 1)
            ]
        for groups in (
            [(values[0], new[0]), (values[1], new[1])]
            if fixed and gauge_fixing
            else [(*values, *new)]
        ):
            lines += [
                "DETECTOR " + " ".join(f"rec[{x - end}]" for group in groups for x in group[f])
                for f in range(F)
            ]
        values, fixed = new, True
    row, column = (
        [("v", 0, c) for c in range(L)] + [("h", 0, c) for c in range(L)],
        [(x, r, 0) for r in range(L) for x in "vw"],
    )
    for i, line in enumerate((row, column)):  # the logical operators of X
        lines.append(
            f"OBSERVABLE_INCLUDE({i}) "
            + " ".join(f"rec[{total + qubit(*place) - end}]" for place in line)
        )
    flip = f"FLIP({2 * p / 3})"
    noise = CustomNoiseModel(
        {"CX": f"DEPOLARIZE2({p})", "reset": flip}, before={"measurement": flip}
    )
    return noise.apply(stim.Circuit("\n".join(lines)))


def repeated(L, schedule, times, p):
    return circuit(L, schedule * times, p)


def any_of(value, copies):
    """The probability that any of several equal codes fails."""
    return 1 - (1 - value) ** copies


def smallest(schedule, times):
    """One of the circuits for the threshold."""
    return repeated(26, schedule, times, 0.0060)


def crossing(schedule, times):
    """The threshold, with the three smallest sizes of the paper.

    It takes an hour, so the failures are kept in a file.

    Smaller codes would not do: all sizes have the same number of rounds, as in the paper, and this
    moves the crossing.
    """
    ps = [0.0060, 0.0062, 0.0064, 0.0066, 0.0068, 0.0070, 0.0072]
    file = POINTS / "2010.09626_ZX.json"
    found = threshold(
        lambda L, p: repeated(L, schedule, times, p),
        (26, 30, 34),
        ps,
        decoder="pymatching",
        shots=1200,
        file=file,
    )
    return Ours(
        found.p,
        found.p - 1.96 * found.error,
        found.p + 1.96 * found.error,
        f"fit to {len(found.points)} points",
    )


study = Study(
    paper="2010.09626",
    title="Subsystem codes with high thresholds by gauge fixing and reduced qubit overhead",
    authors="O. Higgott, N. P. Breuckmann",
    journal="Phys. Rev. X 11, 031039 (2021)",
    choices=[
        Choice(
            "The preparation and the last measurement of the data qubits have no noise.",
            "The paper does not say how an experiment begins and ends. We have no numbers for another way.",
            looked=None,
        )
    ],
    items=[
        Item(
            "Small toric codes, many copies", build=repeated, decoder="pymatching", convert=any_of
        ),
        Item(
            "Large toric codes near the threshold",
            build=repeated,
            decoder="pymatching",
            quick={"L": 26, "schedule": "ZX"},
        ),
        Item("Threshold of ZX", measure=crossing, counted=smallest),
    ],
)
