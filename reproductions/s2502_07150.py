"""The surface codes in the main figure of "Computing Efficiently in QLDPC Codes" (Malcolm et al.
2025).

The paper is about SHYPS codes, and compares a memory of [[49,9,4]] with nine patches of the rotated
surface code with distance 3. The numbers of shots and failures are in the repository of the
authors. The circuit is the one of Stim with d rounds, and all four kinds of noise have the strength
p. The rate is that of a failure of any patch in one round.
"""

import stim
from compare import Item, Study


def surface_code(d, p):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def per_round_of_copies(P, d, copies):
    """The rate for one round, if any of several patches may fail."""
    return 1 - ((1 + (1 - 2 * P) ** (1 / d)) / 2) ** copies


study = Study(
    paper="2502.07150",
    title="Computing Efficiently in QLDPC Codes",
    authors="A. J. Malcolm, A. N. Glaudell, P. Fuentes, D. Chandra, A. Schotte, C. DeLisle, R. Haenel, A. Ebrahimi, J. Roffe, and others",
    journal="Nat. Commun. 17, 7286 (2026)",
    others=3,
    items=[
        Item(
            "Nine surface codes of distance 3",
            build=surface_code,
            decoder="pymatching",
            convert=per_round_of_copies,
        ),
    ],
)
