"""The concatenated matching decoder for the triangular 6.6.6 color code (Lee, Li and Bartlett
2024).

Matching cannot decode a color code directly, because an X error flips the Z checks of up to three
faces. This decoder matches twice for each color c. The first matching only sees the checks of the
other two colors, and tells which pairs of them were hit. In the second one every pair is a detector
of its own, next to the checks of color c. The lightest of the three corrections counts.

The circuit is a program in LogicalQ. It has two ancillas on every face and the best of all orders of the CNOT
gates with seven steps. In the eighth step of a round, all ancillas are measured and reset while the
data qubits wait. The data qubits are measured one step after the last ancillas. The paper always
prepares the logical state 0; its rate p_fail^(X) is that of the circuit in which the X and the Z
checks have exchanged their steps. Here it is the memory of the state |+⟩ with the same circuit for each
round, which has the same errors.

Bit flips occur before the round and once more before the measurement of the data qubits, as in the
published program.
"""

from functools import lru_cache, partial
from math import hypot

import numpy as np
import pymatching
from compare import Item, Ours, Study
from noises import noise_of
from scipy.sparse import csc_matrix

from scalerqec import logical_error_rate
from scalerqec.logicalq import Trial
from scalerqec.logicalq.library import Color
from scalerqec.logicalq.rounds import ColorRound, direct_round, memory_program

PAPER = "2404.07482"
# the kind of the rate, and the basis of the memory
MEMORY = {
    kind: lru_cache(maxsize=4)(memory_program(ColorRound, kind, tick=False, apart="end"))
    for kind in "XZ"
}


def memory(d, T, kind="Z") -> Trial:
    return MEMORY[kind](d, T).trial(unproved=True)


def noise(p):
    return noise_of(PAPER, "circuit")(p=p)


def bit_flips(d) -> Trial:
    return direct_round(Color)(d).memory(2, "Z", unproved=True, detectors="Z")


def flips(p):
    return noise_of(PAPER, "bit flips")(p=p, q=0)


def either(p, q):
    """The probability that one of two independent errors happens, but not both."""
    return p + q - 2 * p * q


class ConcatenatedMatching:
    """Algorithm 1 of the paper, for an error model of a memory of `Color(d)` in a basis.

    The checks of a round stand in this order: first the X checks of the color 0, of the color 1 and of the color 2, then
    the Z checks in the same way. At the start and at the end there are only those of the basis. The second coordinate of
    a detector is its time.
    """

    def __init__(self, d, basis, model):
        faces = 3 * (d * d - 1) // 8
        place = model.get_detector_coordinates()
        time = np.array([place[i][1] for i in range(model.num_detectors)])
        assert (np.diff(time) >= 0).all()
        first, last = (np.searchsorted(time, time, side) for side in ("left", "right"))
        number = np.arange(len(time)) - first
        self.color = number % faces * 3 // faces
        own = basis == "Z"
        is_z = np.where(last - first == faces, own, number >= faces)
        errors = {}  # the X and the Z part of an error are taken for two errors
        for line in model.flattened():
            if line.type == "error":
                parts = [set(), set()]
                for target in line.targets_copy():
                    if target.is_relative_detector_id():
                        parts[int(is_z[target.val])] ^= {target.val}
                    elif target.is_logical_observable_id():
                        parts[own] ^= {"L"}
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


def decoder(d, kind="Z"):
    return partial(ConcatenatedMatching, d, kind)


def of_both_kinds(d, T, p):
    return [memory(d, T, kind).circuit(noise(p)) for kind in "XZ"]


def both_kinds(d, T, p):
    """The sum of the rates for the two kinds, which exceeds 1 for many rounds."""
    x, z = (
        logical_error_rate(each, decoder=decoder(d, kind), rel_err=0.01, seconds=60)
        for kind, each in zip("XZ", of_both_kinds(d, T, p))
    )
    half = hypot(x.high - x.low, z.high - z.low) / 2
    return Ours(x.ler + z.ler, x.ler + z.ler - half, x.ler + z.ler + half, x.method)


study = Study(
    paper=PAPER,
    title="Color code decoder with improved scaling for correcting circuit-level noise",
    authors="S.-H. Lee, A. Li, S. D. Bartlett",
    journal="Quantum 9, 1609 (2025)",
    notes="The bit flips occur twice, before the round and before the measurement of the data qubits, "
    "as in the published program. With one layer only, about half as many shots fail for d = 3.",
    items=[
        Item("Bit flips", build=bit_flips, noise=flips, decoder=decoder, quick={"d": 3}),
        Item(
            "Circuit noise near the threshold",
            measure=both_kinds,
            of=memory,
            counted=of_both_kinds,
            quick={"d": 3},
        ),
        Item("Circuit noise, seven rounds", build=memory, noise=noise, decoder=decoder),
        Item(
            "Circuit noise, 4 d rounds",
            build=memory,
            noise=noise,
            decoder=decoder,
            convert=lambda ler, T: ler / T,
            quick={"d": 3},
        ),
    ],
)
