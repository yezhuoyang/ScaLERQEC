"""Triangular color codes on squares and octagons (Landahl, Anderson and Rice 2011): exact failure
polynomials, noisy syndromes.

A bit flip on a data qubit is seen by up to three checks, so matching does not apply. The decoder of
the paper is an integer program that finds the smallest set of errors. All qubits together are a
logical operator, so two errors with the same perfect syndrome and different logical values cannot
have the same size. The smallest error is never a matter of choice, and the failure probability is a
polynomial in p that the paper prints for d = 3, 5 and 7. ScaLERQEC computes these without sampling.

With noisy syndromes there are d rounds, and also the last one is noisy. The integer program
explains them with the smallest number of flipped qubits and wrong results. The remaining errors are
added over all rounds, and corrected after one perfect measurement (algorithm 1 of the paper). This
is not the same as decoding everything together.

The code, and the round in which each check is measured as one product, are texts in LogicalQ.
"""

from functools import lru_cache

import numpy as np
from compare import Item, Study
from noises import noise_of
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import block_array, eye_array, kron

from scalerqec import codes
from scalerqec.logicalq import Trial, code
from scalerqec.logicalq.rounds import direct_round

PAPER = "1108.5738"
SQUARE_OCTAGON = code("""
    -- The triangular color code on squares and octagons, for odd d. The qubits stand in rows, two and two next to each other. The rows 2·r and 2·r + 1
    -- have r + 1 pairs, which are the sides of squares, and begin with the qubits 2·r·(r + 1) and 2·(r + 1)². The last row is single, and one
    -- qubit at its end is cut off: its d qubits are one side of the triangle. First come the squares, then the octagons, of which half is
    -- cut off in the last row, and then those with four corners at the left and at the right side.

    code SquareOctagon (d : ℕ)
      ⊨ ⟦(d + 1)²/2 − 1, 1, d⟧, X̄ = ∏ j ∈ {0..d − 1}, X[(d² − 1)/2 + j], Z̄ = ∏ j ∈ {0..d − 1}, Z[(d² − 1)/2 + j], weight ≤ 8, CSS ≔
          ⟨X[2·r·(r + 1) + 2·j]·X[2·r·(r + 1) + 2·j + 1]·X[2·(r + 1)² + 2·j]·X[2·(r + 1)² + 2·j + 1]
             | r ∈ {0..(d − 3)/2}, j ∈ {0..r},
           (∏ i ∈ {2·j..2·j + 1}, X[2·r² + i])·(∏ i ∈ {2·j + 1..2·j + 2}, X[2·r·(r + 1) + i])
           ·(∏ i ∈ {2·j + 1..2·j + 2} with 2·r ≤ d − 3, X[2·(r + 1)² + i]·X[2·(r + 1)·(r + 2) + i + 1])
             | r ∈ {1..(d − 1)/2}, j ∈ {0..r − 1},
           X[2·r·(r + 1)]·X[2·(r + 1)²]·X[2·(r + 1)·(r + 2)]·X[2·(r + 1)·(r + 2) + 1]
             | r ∈ {0..(d − 3)/2}, u ∈ {0..(d − 3)/2} with 2·r + 4·u = d − 3,
           X[2·r·(r + 1) + 2·r + 1]·X[2·(r + 1)² + 2·r + 1]·X[2·(r + 1)·(r + 2) + 2·r + 2]·X[2·(r + 1)·(r + 2) + 2·r + 3]
             | r ∈ {0..(d − 3)/2}, u ∈ {0..(d − 3)/2} with 2·r + 4·u = d − 5,
           Z[2·r·(r + 1) + 2·j]·Z[2·r·(r + 1) + 2·j + 1]·Z[2·(r + 1)² + 2·j]·Z[2·(r + 1)² + 2·j + 1]
             | r ∈ {0..(d − 3)/2}, j ∈ {0..r},
           (∏ i ∈ {2·j..2·j + 1}, Z[2·r² + i])·(∏ i ∈ {2·j + 1..2·j + 2}, Z[2·r·(r + 1) + i])
           ·(∏ i ∈ {2·j + 1..2·j + 2} with 2·r ≤ d − 3, Z[2·(r + 1)² + i]·Z[2·(r + 1)·(r + 2) + i + 1])
             | r ∈ {1..(d − 1)/2}, j ∈ {0..r − 1},
           Z[2·r·(r + 1)]·Z[2·(r + 1)²]·Z[2·(r + 1)·(r + 2)]·Z[2·(r + 1)·(r + 2) + 1]
             | r ∈ {0..(d − 3)/2}, u ∈ {0..(d − 3)/2} with 2·r + 4·u = d − 3,
           Z[2·r·(r + 1) + 2·r + 1]·Z[2·(r + 1)² + 2·r + 1]·Z[2·(r + 1)·(r + 2) + 2·r + 2]·Z[2·(r + 1)·(r + 2) + 2·r + 3]
             | r ∈ {0..(d − 3)/2}, u ∈ {0..(d − 3)/2} with 2·r + 4·u = d − 5⟩
""")


@lru_cache(maxsize=4)
def checks_of(d):
    return direct_round(SQUARE_OCTAGON(d))


def perfect_syndrome(d) -> Trial:
    """All Z checks, measured once. X errors flip them, and Z errors do nothing here."""
    return checks_of(d).trial(observables="Z", detectors="Z", unproved=True)


def noisy_syndromes(d) -> Trial:
    return checks_of(d).memory(d, "Z", detectors="Z", unproved=True)


def exact_results(p):
    return noise_of(PAPER, "perfect syndromes")(p=p, q=0)


def wrong_results(p):
    return noise_of(PAPER, "noisy syndromes")(p=p, q=p)


def matrices(d):
    """The Z checks and the logical Z operator, with one column per qubit."""
    sheet = SQUARE_OCTAGON(d).sheet
    words = [w.z for w in (*sheet.checks, *sheet.Z) if w.z]
    rows = np.array([[w >> q & 1 for q in range(sheet.n)] for w in words])
    return rows[:-1], rows[-1]


def drawing(d):
    """The code with places for its qubits: a square is two pairs one above the other, and the pairs of the next rows are between them."""
    faces, data = matrices(d)[0], []
    for r in range((d + 1) // 2):
        for row in range(2 if r < d // 2 else 1):
            data += [(4 * j - 2 * r + i, -4 * r - 2 * row) for j in range(r + 1) for i in (-1, 1)]
    data = np.array(data[: faces.shape[1]], float)
    middles = faces @ data / faces.sum(1, keepdims=True)
    places = np.vstack([data, middles - (0.6, 0), middles + (0.6, 0)])
    return codes.CheckMatrices(faces, faces, positions=places)


class LookupTable:
    """What the smallest error does to the logical operator, for every perfect syndrome."""

    def __init__(self, d):
        checks, logical = matrices(d)
        self.bit = 1 << np.arange(len(checks))
        columns = (self.bit @ checks).tolist()
        self.flips = np.full(1 << len(self.bit), 2, np.uint8)  # 2: not known yet
        self.flips[0], last = 0, np.array([0])
        while len(last):  # the syndromes that need one error more
            found = []
            for column, flip in zip(columns, logical):
                new = last ^ column
                unknown = self.flips[new] == 2
                self.flips[new[unknown]] = self.flips[last[unknown]] ^ flip
                found.append(new[unknown])
            last = np.concatenate(found)

    def decode_batch(self, shots):
        """The checks are measured once more at the end, and see nothing then."""
        return self.flips[shots[:, : len(self.bit)] @ self.bit][:, None]


class IntegerProgram:
    """Rounds with noisy syndromes, and one with a perfect syndrome."""

    def __init__(self, d, rounds):
        self.table, self.rounds = LookupTable(d), rounds
        self.h, self.logical = matrices(d)
        checks, n = self.h.shape
        before = eye_array(rounds, k=-1)  # a wrong result changes two differences
        flips, wrong = (
            kron(eye_array(rounds), self.h),
            kron(eye_array(rounds) + before, eye_array(checks)),
        )
        # the last part makes it modulo 2
        self.left = block_array([[flips, wrong, -2 * eye_array(rounds * checks)]]).tocsc()
        self.cost = np.r_[np.ones(rounds * (n + checks)), np.zeros(rounds * checks)]
        self.bounds = Bounds(0, np.r_[np.ones(rounds * (n + checks)), np.full(rounds * checks, 5)])

    def decode_batch(self, shots):
        return np.array([self.decode(shot.astype(int)) for shot in shots])[:, None]

    def decode(self, shot):
        checks, n = self.h.shape
        noisy = shot[: self.rounds * checks]
        exact = LinearConstraint(self.left, noisy, noisy)
        found = milp(
            self.cost, constraints=exact, bounds=self.bounds, integrality=np.ones_like(self.cost)
        )
        flips = np.rint(found.x[: self.rounds * n]).astype(int).reshape(self.rounds, n).sum(axis=0)
        # of all errors together, after this correction
        syndrome = (shot.reshape(-1, checks).sum(axis=0) + self.h @ flips) % 2
        return (self.logical @ flips + self.table.decode_batch(syndrome[None])[0, 0]) % 2


def smallest(d):
    return LookupTable(d)


def algorithm_1(d):
    return IntegerProgram(d, rounds=d)


study = Study(
    paper=PAPER,
    title="Fault-tolerant quantum computing with color codes",
    authors="A. J. Landahl, J. T. Anderson, P. R. Rice",
    journal="arXiv:1108.5738 (2011)",
    drawn=(
        "The code for d = 7, on squares and octagons",
        lambda: drawing(7),
    ),
    others=1,
    items=[
        Item(
            "Perfect syndromes, exact polynomials",
            build=perfect_syndrome,
            noise=exact_results,
            decoder=smallest,
        ),
        Item(
            "Perfect syndromes, d = 9",
            build=perfect_syndrome,
            noise=exact_results,
            decoder=smallest,
        ),
        Item(
            "Noisy syndromes, d rounds",
            build=noisy_syndromes,
            noise=wrong_results,
            decoder=algorithm_1,
            quick={"d": 5, "p": 0.036},
        ),
    ],
)
