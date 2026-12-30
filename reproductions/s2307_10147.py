"""The rotated surface code with which "Tangling schedules" are compared (Geher et al. 2024).

The paper is about patches with a gap between two rows of data qubits, and compares them with the
usual rotated surface code of the same size. Here is only the latter. The rate is that of a failure
in two rounds. The noise is the one of arXiv:2312.11605.

The memory is one program in LogicalQ, with the gates CZ and H of the paper. The circuits of the authors
are those of the library if the names X and Z are exchanged: the paper's basis X is the memory of Z̄ here,
and its basis Z is the memory of X̄. The circuits of the authors are in stimprograms/surface_cz, and a test compares all errors.
"""

from functools import lru_cache

from compare import Item, Study
from noises import noise_of

from scalerqec.logicalq import Trial
from scalerqec.logicalq.rounds import SurfaceRectangleRoundCZ, memory_program

PAPER = "2307.10147"
MEMORY = {basis: memory_program(SurfaceRectangleRoundCZ, other) for basis, other in ("XZ", "ZX")}


@lru_cache(maxsize=16)
def program_of(basis, h, w):
    return MEMORY[basis](w, h, 2)


def default(basis, h, w) -> Trial:
    return program_of(basis, h, w).trial(unproved=True)


def noise(p):
    return noise_of(PAPER)(p=p)


study = Study(
    paper=PAPER,
    title="Tangling schedules eases hardware connectivity requirements for quantum error correction",
    authors="G. P. Geher, O. Crawford, E. T. Campbell",
    journal="PRX Quantum 5, 010348 (2024)",
    others=1,
    items=[
        Item("Rotated surface code", build=default, noise=noise, decoder="pymatching"),
    ],
)
