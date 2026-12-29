"""The surface codes in the main figure of "Computing Efficiently in QLDPC Codes" (Malcolm et al.
2025).

The paper is about SHYPS codes, and compares a memory of [[49,9,4]] with nine patches of the rotated
surface code with distance 3. The numbers of shots and failures are in the repository of the
authors. The circuit is the one of Stim with d rounds, and all four kinds of noise have the strength
p: the circuit of the authors for p = 0.001 is this one, line by line. Here it is a program in
LogicalQ, which has the same errors with the same probabilities. The rate is that of a failure of any
patch in one round.
"""

from functools import lru_cache

from compare import Item, Study
from noises import noise_of

from scalerqec.logicalq import Trial
from scalerqec.logicalq.rounds import SurfaceRoundH, memory_program

PAPER = "2502.07150"
memory_of = lru_cache(maxsize=8)(memory_program(SurfaceRoundH, tick=False))


def surface_code(d) -> Trial:
    return memory_of(d, d).trial(unproved=True)


def noise(p):
    return noise_of(PAPER)(p=p)


def per_round_of_copies(P, d, copies):
    """The rate for one round, if any of several patches may fail."""
    return 1 - ((1 + (1 - 2 * P) ** (1 / d)) / 2) ** copies


study = Study(
    paper=PAPER,
    title="Computing Efficiently in QLDPC Codes",
    authors="A. J. Malcolm, A. N. Glaudell, P. Fuentes, D. Chandra, A. Schotte, C. DeLisle, R. Haenel, A. Ebrahimi, J. Roffe, and others",
    journal="Nat. Commun. 17, 7286 (2026)",
    others=3,
    items=[
        Item(
            "Nine surface codes of distance 3",
            build=surface_code,
            noise=noise,
            decoder="pymatching",
            convert=per_round_of_copies,
        ),
    ],
)
