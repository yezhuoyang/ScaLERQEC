"""The toric code with PyMatching (Higgott 2021): failure probabilities near the threshold, and the
thresholds themselves.

The figures of the paper show both over the number of neighbours m of "local matching", which
connects every defect only with its m nearest ones. This belongs to the first version of PyMatching.
Since version 2.0 the matching is always exact, so the numbers here are those that the paper finds
for many neighbours, where its curves are flat.

All errors have the same weight, so there are often several smallest matchings, and versions may
differ in their choice. This matters: with a random choice (weights that differ by up to 0.1 %), 10
% fewer shots fail for L = 20 and p = 0.1, and 26 % fewer with noisy syndromes and p = 0.029. So a
difference of 1 or 2 % from the old version would be no surprise.

A failure is an error of any of the two logical qubits. With noisy syndromes there are L rounds; the
last syndrome is perfect, as in the example notebook of PyMatching 0.4 (the paper does not say it).
In the circuit of ScaLERQEC a perfect measurement follows directly after the last noisy one, which
gives the same information.
"""

from pathlib import Path

from compare import Choice, Item, Ours, Study

from scalerqec import codes, threshold

POINTS = Path(__file__).parent / "results"


def perfect_syndromes(L, p):
    return codes.toric_code(L).code_capacity(f"X_ERROR({p})", basis="Z")


def noisy_syndromes(L, p):
    return codes.toric_code(L).phenomenological(
        rounds=L, data=f"X_ERROR({p})", readout=p, basis="Z"
    )


def crossing(lattice, workers=2, seed=0):
    """The threshold with the sizes of the paper and its fit, that of Wang, Harrington and Preskill.

    The failures are kept in a file, because they take minutes. Without the file they are measured
    again.
    """
    if lattice == "square":
        family, ps, shots = (
            perfect_syndromes,
            (0.097, 0.099, 0.101, 0.103, 0.105, 0.107, 0.109),
            200_000,
        )
    else:
        family, ps, shots = (
            noisy_syndromes,
            (0.0272, 0.0279, 0.0286, 0.0292, 0.0298, 0.0305, 0.0312),
            10_000,
        )
    found = threshold(
        family,
        (24, 28, 32, 36),
        ps,
        shots=shots,
        workers=workers,
        seed=seed,
        file=POINTS / f"2105.13082_{lattice}.json",
    )
    return Ours(
        found.p,
        found.p - 1.96 * found.error,
        found.p + 1.96 * found.error,
        f"fit to {len(found.points)} points",
    )


study = Study(
    paper="2105.13082",
    title="PyMatching: A Python package for decoding quantum codes with minimum-weight perfect matching",
    authors="O. Higgott",
    journal="ACM Trans. Quantum Comput. 3, 16 (2022)",
    choices=[
        Choice(
            "With noisy syndromes, the last one is perfect, as in the example notebook of PyMatching 0.4.",
            "The paper does not say it. We have no numbers for another end.",
            looked=None,
        )
    ],
    items=[
        Item("Failures, perfect syndromes", build=perfect_syndromes),
        Item("Failures, noisy syndromes", build=noisy_syndromes),
        Item("Threshold, perfect syndromes", measure=crossing),
        Item("Threshold, noisy syndromes", measure=crossing),
    ],
    notes="The paper varies the number of neighbours in local matching, which PyMatching no longer has; compared is the limit "
    "of many neighbours.",
)
