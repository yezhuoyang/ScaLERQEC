"""The concatenated matching decoder for the triangular 6.6.6 color code (Lee, Li and Bartlett
2024).

Matching cannot decode a color code directly, because an X error flips the Z checks of up to three
faces. This decoder matches twice for each color c. The first matching only sees the checks of the
other two colors, and tells which pairs of them were hit. In the second one every pair is a detector
of its own, next to the checks of color c. The lightest of the three corrections counts.

The circuit has two ancillas on every face and the best of all orders of the CNOT gates with seven
steps. In the eighth step of a round, all ancillas are measured and reset while the data qubits
wait. The paper always prepares the logical state 0; its rate p_fail^(X) is that of the circuit in
which the X and the Z checks have exchanged their steps.

Bit flips occur before the round and once more before the measurement of the data qubits, as in the
published program.
"""

from functools import partial
from math import hypot

import numpy as np
import pymatching
import stim
from compare import Item, Ours, Study
from scipy.sparse import csc_matrix

from scalerqec import SD6NoiseModel, codes, logical_error_rate

# Where the data qubits of a face are, and in which step a Z check has its gate there. An X check is
# one step later.
STEPS = {(-2, 0): 1, (-1, 1): 2, (1, 1): 3, (-1, -1): 4, (1, -1): 5, (2, 0): 6}


def lattice(d):
    """The positions of the faces and of the data qubits. The color of a face is y modulo 3."""
    side = 3 * (d - 1) // 2
    sites = [(x, y) for y in range(side + 1) for x in range(y, 2 * side - y + 1, 2)]
    faces = [(x, y) for x, y in sites if ((x - y) // 2 - y) % 3 == 2]
    return faces, [site for site in sites if site not in faces]


def color_code(d, kind="Z"):
    """The code with its schedule. The kind "X" exchanges the steps of the X and the Z checks."""
    faces, data = lattice(d)
    first = np.array([[STEPS.get((x - fx, y - fy), 0) for x, y in data] for fx, fy in faces])
    second = first + (first > 0)
    return codes.CheckMatrices(
        first > 0, first > 0, (second, first) if kind == "Z" else (first, second)
    )


def circuit(d, T, p, kind):
    code = color_code(d, kind)
    noisy = SD6NoiseModel(p).apply(code.memory(rounds=T, basis="Z", common_readout=True))
    # The data qubits are measured one step after the ancillas of the last round, not together with
    # them.
    end = max(i for i, operation in enumerate(noisy) if operation.name == "TICK")
    noisy.insert(end + 1, stim.CircuitInstruction("DEPOLARIZE1", range(code.n), [p]))
    return noisy


def bit_flips(d, p):
    return color_code(d).phenomenological(rounds=2, data=f"X_ERROR({p})", readout=0, basis="Z")


def either(p, q):
    """The probability that one of two independent errors happens, but not both."""
    return p + q - 2 * p * q


class ConcatenatedMatching:
    """Algorithm 1 of the paper, for an error model whose detectors have the coordinates (face,
    round, 0 for X and 1 for Z).
    """

    def __init__(self, colors, model):
        place = model.get_detector_coordinates()
        self.color = np.array([colors[int(place[i][0])] for i in range(model.num_detectors)])
        errors = {}  # the X and the Z part of an error are taken for two errors
        for line in model.flattened():
            if line.type == "error":
                parts = [set(), set()]
                for target in line.targets_copy():
                    if target.is_relative_detector_id():
                        parts[int(place[target.val][2])] ^= {target.val}
                    elif target.is_logical_observable_id():
                        parts[1] ^= {"L"}
                for part in map(frozenset, parts):
                    if part:
                        errors[part] = either(errors.get(part, 0), line.args_copy()[0])
        self.passes = {c: self.prepare(errors, c) for c in (2, 0, 1)}

    def prepare(self, errors, c):
        """The two matchings for color c."""
        pairs, edges = {}, []
        for error, p in errors.items():
            detectors = error - {"L"}
            pair = frozenset(i for i in detectors if self.color[i] != c)
            rest = detectors - pair
            if len(pair) <= 2 and len(rest) + bool(pair) <= 2:  # otherwise it is no edge
                if pair:
                    pairs[pair] = either(pairs.get(pair, 0), p)
                edges.append((rest, pair, "L" in error, p))
        new = {pair: len(self.color) + i for i, pair in enumerate(pairs)}
        first = matching(pairs, pairs.values(), len(self.color))
        ends = [[*rest, new[pair]] if pair else rest for rest, pair, _, _ in edges]
        flips = csc_matrix([[flip for _, _, flip, _ in edges]], dtype=np.uint8)
        return first, matching(
            ends, [p for *_, p in edges], len(self.color) + len(pairs), faults_matrix=flips
        )

    def decode_batch(self, shots):
        flips, lightest = np.zeros(len(shots), np.uint8), np.full(len(shots), np.inf)
        for c, (first, second) in self.passes.items():
            pairs = first.decode_batch(shots * (self.color != c))
            flip, weight = second.decode_batch(
                np.hstack([shots * (self.color == c), pairs]), return_weights=True
            )
            flips = np.where(weight < lightest, flip[:, 0], flips)
            lightest = np.minimum(weight, lightest)
        return flips[:, None]


def matching(edges, rates, detectors, **options):
    """PyMatching for a list of edges, each with the detectors at its ends."""
    column, row = zip(*((i, end) for i, edge in enumerate(edges) for end in edge))
    rates = np.array(list(rates))
    checks = csc_matrix((np.ones(len(row), np.uint8), (row, column)), shape=(detectors, len(rates)))
    return pymatching.Matching(checks, weights=np.log((1 - rates) / rates), **options)


def decoder(d):
    return partial(ConcatenatedMatching, [y % 3 for _, y in lattice(d)[0]])


def both_kinds(d, T, p):
    """The sum of the rates for the two kinds, which exceeds 1 for many rounds."""
    x, z = (
        logical_error_rate(circuit(d, T, p, kind), decoder=decoder(d), rel_err=0.01, seconds=60)
        for kind in "XZ"
    )
    half = hypot(x.high - x.low, z.high - z.low) / 2
    return Ours(x.ler + z.ler, x.ler + z.ler - half, x.ler + z.ler + half, x.method)


study = Study(
    paper="2404.07482",
    title="Color code decoder with improved scaling for correcting circuit-level noise",
    authors="S.-H. Lee, A. Li, S. D. Bartlett",
    journal="Quantum 9, 1609 (2025)",
    notes="The bit flips occur twice, before the round and before the measurement of the data qubits, "
    "as in the published program. With one layer only, about half as many shots fail for d = 3.",
    items=[
        Item("Bit flips", build=bit_flips, decoder=decoder, quick={"d": 3}),
        Item("Circuit noise near the threshold", measure=both_kinds, quick={"d": 3}),
        Item("Circuit noise, seven rounds", build=circuit, decoder=decoder),
        Item(
            "Circuit noise, 4 d rounds",
            build=circuit,
            decoder=decoder,
            convert=lambda ler, T: ler / T,
            quick={"d": 3},
        ),
    ],
)
