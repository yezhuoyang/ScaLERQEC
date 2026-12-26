"""The threshold of the noise with which Sparse Blossom, the matching of PyMatching 2, was timed
(Higgott and Gidney 2025).

The circuit is the memory experiment for the rotated surface code that Stim generates, with d rounds
and the same strength p for all four kinds of noise, as in the files that the authors published. The
article is about the speed of decoding, and gives no other rate.
"""

from pathlib import Path

import stim
from compare import Item, Ours, Study

from scalerqec import threshold

DISTANCES = 13, 17, 21, 25
STRENGTHS = 0.0064, 0.0067, 0.007, 0.0073, 0.0076, 0.0079


def memory(d, p):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def crossing(decoder):
    """The failures are kept in a file, because they take minutes.

    Without the file they are measured again.
    """
    file = Path(__file__).parent / "results" / "2303.15933_memory.json"
    found = threshold(memory, DISTANCES, STRENGTHS, decoder=decoder, shots=20_000, file=file)
    return Ours(
        found.p,
        found.p - 1.96 * found.error,
        found.p + 1.96 * found.error,
        f"fit to {len(found.points)} points",
    )


study = Study(
    paper="2303.15933",
    title="Sparse Blossom: correcting a million errors per core second with minimum-weight matching",
    authors="O. Higgott, C. Gidney",
    journal="Quantum 9, 1600 (2025)",
    items=[Item("Threshold", measure=crossing)],
)
