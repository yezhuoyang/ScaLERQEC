"""The threshold of the noise with which Sparse Blossom, the matching of PyMatching 2, was timed
(Higgott and Gidney 2025).

The circuit is the memory experiment for the rotated surface code that Stim generates, with d rounds
and the same strength p for all four kinds of noise, as in the files that the authors published.
Here it is a program in LogicalQ, with the preparation of the data qubits and their measurement at the
end. It has the same errors with the same probabilities. The article is about the speed of decoding,
and gives no other rate.
"""

from functools import lru_cache
from pathlib import Path

from compare import Item, Ours, Study
from noises import noise_of

from scalerqec import codes, threshold
from scalerqec.logicalq import Trial
from scalerqec.logicalq.rounds import SurfaceRoundH, memory_program

PAPER = "2303.15933"
memory_of = lru_cache(maxsize=8)(memory_program(SurfaceRoundH, "X", tick=False))
DISTANCES = 13, 17, 21, 25
STRENGTHS = 0.0064, 0.0067, 0.007, 0.0073, 0.0076, 0.0079


def memory(d) -> Trial:
    return memory_of(d, d).trial(unproved=True)


def noise(p):
    return noise_of(PAPER)(p=p)


def crossing(decoder):
    """The failures are kept in a file, because they take minutes.

    Without the file they are measured again.
    """
    file = Path(__file__).parent / "results" / "2303.15933_memory.json"
    found = threshold(
        lambda d, p: memory(d).circuit(noise(p)),
        DISTANCES,
        STRENGTHS,
        decoder=decoder,
        shots=20_000,
        file=file,
    )
    return Ours(
        found.p,
        found.p - 1.96 * found.error,
        found.p + 1.96 * found.error,
        f"fit to {len(found.points)} points",
    )


study = Study(
    paper=PAPER,
    title="Sparse Blossom: correcting a million errors per core second with minimum-weight matching",
    authors="O. Higgott, C. Gidney",
    journal="Quantum 9, 1600 (2025)",
    drawn=("The surface code for d = 5", lambda: codes.surface_code(5)),
    items=[
        Item(
            "Threshold",
            measure=crossing,
            of=memory,
            counted=lambda: memory(DISTANCES[0]).circuit(noise(STRENGTHS[0])),
        )
    ],
)
