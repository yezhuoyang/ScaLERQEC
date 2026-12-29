"""Yoked surface codes (Gidney et al. 2023): patches of the surface code whose logical operators are
checks of a small outer code.

A patch of distance d stores one logical qubit for some rounds between perfect measurements. The
logical operators X and Z are compared at the same time, with the help of a perfect reference qubit.
With two yokes, the products of all logical X and of all logical Z of n patches are known at the
end, too. This detects one failed patch, and tells the decoder which of the two solutions was the
wrong one. A single yoke is the product of all logical Y. A shot fails if any logical operator is
predicted wrongly.

The noise is SI1000 for p = 0.001. The circuits of the paper have CZ gates and four layers of
Hadamard gates in each round. This round is a program of LogicalQ with a proof,
`scalerqec.logicalq.rounds.SurfaceRoundCZ`: it gives the checks and leaves X̄ and Z̄ as they are, for
any number of rounds. The patches of a yoked code never meet. So their circuit is that of one patch,
several times, and the products of their logical operators are written with Stim.
"""

from functools import lru_cache

import stim
from claims import Paper, claimed
from compare import Choice, Item, Study
from noises import noise_of

from scalerqec import codes, test
from scalerqec.logicalq import Trial
from scalerqec.logicalq.rounds import SurfaceRoundCZ

PAPER = "2312.04522"

one_round = lru_cache(maxsize=4)(SurfaceRoundCZ)


def patch(d, rounds, p):
    """One patch, between perfect measurements. The first two and the last two of its measurements are logical X and Z."""
    circuit = stim.Circuit()
    for step in one_round(d).memory(rounds, unproved=True).circuit(noise_of(PAPER)(p=p)):
        if step.name != "OBSERVABLE_INCLUDE":
            circuit.append(step)
    return circuit


def yoked(patches, yokes, d, rounds, compare="XZ"):
    """The patches never meet, so they can follow each other in time on the same qubits."""
    one = patch(d, rounds, 0.001)
    size = one.num_measurements
    circuit = one * patches

    def changes(which, *of):
        """The first and the last value of logical X (0) and Z (1) in some patches."""
        return [
            stim.target_rec(place - size * (patches - i))
            for i in of
            for k in which
            for place in (k, size - 2 + k)
        ]

    for which in {0: [], 1: [(0, 1)], 2: [(0,), (1,)]}[yokes]:
        circuit.append("DETECTOR", changes(which, *range(patches)))
    for i in range(patches * len(compare)):
        circuit.append(
            "OBSERVABLE_INCLUDE",
            changes(["XZ".index(compare[i % len(compare)])], i // len(compare)),
            i,
        )
    return circuit


def single(d, compare) -> Trial:
    """The proof is about every number of rounds."""
    return one_round(d).memory(4 * d, compare, unproved=True)


def strength():
    return noise_of(PAPER)(p=0.001)


study = Study(
    paper=PAPER,
    title="Yoked surface codes",
    authors="C. Gidney, M. Newman, P. Brooks, C. Jones",
    journal="Nature Communications 16, 4498 (2025)",
    items=[
        Item("Patches with and without yokes, plain matching", build=yoked, decoder="pymatching"),
        Item(
            "Logical errors of one patch, plain matching",
            build=single,
            noise=strength,
            decoder="pymatching",
        ),
        Item(
            "Matching with correlations",
            build=yoked,
            decoder="correlated",
            tolerance=0.1,
            why="The paper used an early version of the matching with correlations that is now in PyMatching. For one patch at d=5, "
            "PyMatching 2.4 fails 10 % more often than published, also when it decodes the "
            "published circuit without ScaLERQEC.",
        ),
    ],
    choices=[
        Choice(
            "For one patch, a difference of up to 5 % is allowed.",
            "The published numbers have errors of 0.3 to 1.8 %. Nothing is chosen in the program: with 1 %, it only takes longer "
            "until a number is CONFIRMED.",
            looked=True,
        ),
    ],
)


# One patch as claims

ONE = "Logical errors of one patch, plain matching"
ONE_PATCH = {"One patch": "XZ", "Logical X": "X", "Logical Z": "Z"}


def one_patch():
    """The published numbers for one patch: one test for both logical operators, and one for each."""
    points = study.published()[ONE]["points"]
    for name, letters in ONE_PATCH.items():
        claims = [
            f"P[fail] = {claimed(x)} for d = {x['d']}, p = 1/1000 by paper [2312.04522, stats_check.csv] within 5 %"
            for x in points
            if x["compare"] == letters
        ]
        only = "" if letters == "XZ" else f", {letters}"
        yield test(
            f"test {name} (d : Nat) (p : Real) |= {', '.join(claims)} := "
            f"memory(SurfaceRoundCZ(d), 4*d{only}) | SI1000M(p) | pymatching",
            SI1000M=noise_of(PAPER).noise,
            unproved=True,  # for the largest distances
        )


paper = Paper(
    study,
    tests=[*one_patch()],
    instead_of=[ONE],
    code=codes.surface_code,
    about="One patch of the surface code stores a logical qubit for 4·d rounds between perfect measurements. In one test, a "
    "shot fails if X̄ or Z̄ is wrong, in the others only if this one is wrong. All three are measured: the rates of X̄ and Z̄ "
    "alone only say that both together are between the larger one and their sum.",
)
