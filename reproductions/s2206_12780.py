"""The surface code made of pair measurements on pentagons (Gidney 2023).

Every stabilizer of the rotated surface code has two ancillas. Each ancilla is measured together
with two data qubits, one after the other, and in between the two ancillas are measured together. So
a stabilizer needs five pair measurements, and at the boundary two. The stabilizers X and Z take
turns, and overlap: a round has six layers. The hook errors halve the distance.

Here the ancillas are qubits of the code too, because `codes.MeasurementCode` finds the detectors
from the layers alone. It does not know resets. So an ancilla that is reset gets back the result
that it had, by a gate that depends on this result. This costs nothing and has no noise: the authors
put the same corrections into their detectors.
"""

from compare import Item, Study
from s2202_11845 import of_a_cell

from scalerqec import CustomNoiseModel, codes


def patch(d):
    """The code and the number of data qubits.

    These are at multiples of 4, and the tiles of the stabilizers between them.
    """
    data = [(x, y) for x in range(0, 4 * d, 4) for y in range(0, 4 * d, 4)]
    number, tiles = {place: q for q, place in enumerate(data)}, {}
    for x in range(-2, 4 * d, 4):
        for y in range(-2, 4 * d, 4):
            basis, arms = "X" if (x + y) % 8 else "Z", []
            # an ancilla, and the data qubits that it is measured with first and second
            for s in -1, 1:
                ends = (
                    [(x + 2 * s, y - 2), (x + 2 * s, y + 2)]
                    if basis == "X"
                    else [(x - 2, y + 2 * s), (x + 2, y + 2 * s)]
                )
                if all(place in number for place in ends):
                    arms.append(((x + s, y) if basis == "X" else (x, y + s), *ends))
            if arms:
                tiles[x, y] = basis, arms
    for _, arms in tiles.values():
        for ancilla, *_ in arms:
            number[ancilla] = len(number)
    pairs, singles = [[] for _ in range(6)], [[] for _ in range(6)]
    for basis, arms in tiles.values():
        t, other = (0, "Z") if basis == "X" else (3, "X")
        for ancilla, first, second in arms:
            pairs[t].append({number[first]: basis, number[ancilla]: basis})
            pairs[t + 2].append({number[second]: basis, number[ancilla]: basis})
            singles[(t + 3) % 6].append({number[ancilla]: other})
        if len(arms) == 2:
            pairs[t + 1].append({number[ancilla]: other for ancilla, *_ in arms})
    # A detector needs the qubits of a tile and the ancillas of the tiles beside it.
    cells = []
    for (x, y), (_, arms) in tiles.items():
        beside = [
            tiles[place][1]
            for place in ((x - 4, y), (x + 4, y), (x, y - 4), (x, y + 4))
            if place in tiles
        ]
        cells.append(
            {number[place] for arm in arms for place in arm}
            | {number[arm[0]] for others in beside for arm in others}
        )
    return codes.MeasurementCode(
        [a + b for a, b in zip(pairs, singles)], cells, {q: place for place, q in number.items()}
    ), len(data)


def circuit(d, basis, p):
    code, n = patch(d)

    def measure(t, layer):
        text = []
        if t % 3 == 2:  # reset the ancillas that were measured two layers ago
            before = [m for m in code.layers[(t - 2) % 6] if len(m) == 1]
            last, state = len(before) + len(code.layers[(t - 1) % 6]), before[0][0][1]
            text.append(
                f"{'RX' if state == 'X' else 'R'} {' '.join(str(q) for ((q, _),) in before)}"
            )
            text += [
                f"{'CZ' if state == 'X' else 'CX'} rec[{i - last}] {q}"
                for i, ((q, _),) in enumerate(before)
            ]
        text.append(
            "MPP " + " ".join("*".join(f"{x}{q}" for q, x in m) for m in layer if len(m) == 2)
        )
        text += [f"{'MX' if x == 'X' else 'M'} {q}" for m in layer if len(m) == 1 for q, x in m]
        return "\n".join(text)

    # The bases of the ancillas are chosen so that their first and last results say nothing.
    start, end = ({q: basis if q < n else x for q in code.qubits} for x in "ZX")
    noise = CustomNoiseModel(
        {
            "R": f"X_ERROR({p})",
            "RX": f"Z_ERROR({p})",
            "measurement": f"DEPOLARIZE1({p})",
            "parity measurement": f"DEPOLARIZE2({p})",
        },
        wrong={"measurement": p, "parity measurement": p},
        idle=f"DEPOLARIZE1({p})",
    )
    return noise.apply(code.memory(18 * d, start, final=end, extraction=measure))


study = Study(
    paper="2206.12780",
    title="A pair measurement surface code on pentagons",
    authors="C. Gidney",
    journal="Quantum 7, 1156 (2023)",
    items=[
        Item(
            "Pair measurements on pentagons, correlated matching",
            build=circuit,
            decoder="correlated",
            convert=of_a_cell,
            tolerance=0.25,
            why="The decoder of the paper is not public. PyMatching with correlations uses the same idea, but not the same rules.",
        ),
    ],
)
