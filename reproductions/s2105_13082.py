"""The toric code with PyMatching (Higgott 2021): failure probabilities near the threshold, and the
thresholds themselves.

All errors have the same weight, so there are often several smallest matchings, and versions may
differ in their choice. This matters: with a random choice (weights that differ by up to 0.1 %), 10
% fewer shots fail for L = 20 and p = 0.1, and 26 % fewer with noisy syndromes and p = 0.029. So a
difference of 1 or 2 % from the old version would be no surprise.

A failure is an error of any of the two logical qubits. With perfect syndromes there is one round,
and with noisy ones there are L. The rounds are a program in LogicalQ: its results are the checks of
the toric code, and it leaves X̄ and Z̄ as they are. All checks are measured once before and once after
the rounds without noise.
"""

from functools import lru_cache
from pathlib import Path

from compare import Choice, Item, Ours, Study
from noises import noise_of

from scalerqec import codes, threshold
from scalerqec.logicalq import Trial
from scalerqec.logicalq.rounds import ToricRound

POINTS = Path(__file__).parent / "results"
PAPER = "2105.13082"

lattice = lru_cache(maxsize=4)(ToricRound)


def perfect_syndromes(L) -> Trial:
    """One round. Only the data qubits have errors, so all its results are right."""
    return lattice(L).memory(1, "Z", unproved=True)


def noisy_syndromes(L) -> Trial:
    """L rounds. In each one, the data qubits have errors and the results can be wrong."""
    return lattice(L).memory(L, "Z", unproved=True)


def flips(p):
    return noise_of(PAPER, "perfect syndromes")(p=p, q=0)


def flips_and_wrong_results(p):
    return noise_of(PAPER, "noisy syndromes")(p=p, q=p)


def crossing(lattice, workers=2, seed=0):
    """The threshold with the sizes of the paper and its fit, that of Wang, Harrington and Preskill.

    The failures are kept in a file, because they take minutes. Without the file they are measured
    again.
    """
    if lattice == "square":
        rounds, noise, ps, shots = (
            perfect_syndromes,
            flips,
            (0.097, 0.099, 0.101, 0.103, 0.105, 0.107, 0.109),
            200_000,
        )
    else:
        rounds, noise, ps, shots = (
            noisy_syndromes,
            flips_and_wrong_results,
            (0.0272, 0.0279, 0.0286, 0.0292, 0.0298, 0.0305, 0.0312),
            10_000,
        )
    found = threshold(
        lambda L, p: rounds(L).circuit(noise(p)),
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
    paper=PAPER,
    title="PyMatching: A Python package for decoding quantum codes with minimum-weight perfect matching",
    authors="O. Higgott",
    journal="ACM Trans. Quantum Comput. 3, 16 (2022)",
    drawn=("The toric code for L = 5", lambda: codes.toric_code(5)),
    choices=[
        Choice(
            "With noisy syndromes, the last one is perfect, as in the example notebook of PyMatching 0.4.",
            "The paper does not say it. We have no numbers for another end.",
            looked=None,
        )
    ],
    items=[
        Item("Failures, perfect syndromes", build=perfect_syndromes, noise=flips),
        Item("Failures, noisy syndromes", build=noisy_syndromes, noise=flips_and_wrong_results),
        Item(
            "Threshold, perfect syndromes",
            measure=crossing,
            of=perfect_syndromes,
            counted=lambda: perfect_syndromes(24).circuit(flips(0.097)),
        ),
        Item(
            "Threshold, noisy syndromes",
            measure=crossing,
            of=noisy_syndromes,
            counted=lambda: noisy_syndromes(24).circuit(flips_and_wrong_results(0.0272)),
        ),
    ],
    notes='The figures of the paper show both over the number of neighbours m of "local matching", which connects every defect '
    "only with its m nearest ones. This belongs to the first version of PyMatching. Since version 2.0 the matching is always "
    "exact, so the numbers here are those that the paper finds for many neighbours, where its curves are flat.",
)
