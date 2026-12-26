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
"""

import numpy as np
from compare import Item, Study
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import block_array, eye_array, kron

from scalerqec import codes


def square_octagon_faces(d):
    """The faces as {step: qubit}, where step is the number of the corner, from the top to the
    bottom and from left to right.

    The qubits lie in rows, two and two next to each other. Rows 2 r and 2 r + 1 are the same and
    have r + 1 pairs, which are the sides of squares. The last row is single, and one qubit at its
    end is cut off.
    """
    half = (d - 1) // 2
    left = [2 * (half - r) for r in range(half + 1)]  # the column of the first pair
    rows = [(2 * r + s, r) for r in range(half + 1) for s in range(2 if r < half else 1)]
    places = [(row, left[r] + 4 * j + i) for row, r in rows for j in range(r + 1) for i in (0, 1)]
    places.remove((d - 1, 4 * half + 1) if half % 2 else (d - 1, 0))
    faces = [
        [(2 * r + s, left[r] + 4 * j + i) for s in (0, 1) for i in (0, 1)]
        for r in range(half)
        for j in range(r + 1)
    ]
    octagon = [(-1, 2), (-1, 3), (0, 1), (0, 4), (1, 1), (1, 4), (2, 2), (2, 3)]
    # an octagon between two pairs, and at every second row one more at the left or right end
    for r in range(half + 1):
        for j in range(r) if r == half else range(-1, r) if r % 2 == 0 else range(r + 1):
            faces.append([(2 * r + row, left[r] + 4 * j + column) for row, column in octagon])
    return [
        {step: places.index(place) for step, place in enumerate(face, 1) if place in places}
        for face in faces
    ]


def square_octagon_code(d):
    faces = square_octagon_faces(d)
    h = np.zeros((len(faces), (d + 1) ** 2 // 2 - 1), np.uint8)
    for row, face in zip(h, faces):
        row[list(face.values())] = 1
    return codes.CheckMatrices(h, h.copy())


class LookupTable:
    """What the smallest error does to the logical operator, for every perfect syndrome."""

    def __init__(self, code):
        self.bit = 1 << np.arange(len(code.hz))
        columns, logical = (self.bit @ code.hz).tolist(), code.logicals[1][0]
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
        return self.flips[shots @ self.bit][:, None]


class IntegerProgram:
    """Rounds with noisy syndromes, and one with a perfect syndrome."""

    def __init__(self, code, rounds):
        self.table, self.h, self.logical, self.rounds = (
            LookupTable(code),
            code.hz.astype(int),
            code.logicals[1][0].astype(int),
            rounds,
        )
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


def perfect_syndrome(d, p):
    return square_octagon_code(d).code_capacity(f"X_ERROR({p})", basis="Z")


def noisy_syndromes(d, p):
    return square_octagon_code(d).phenomenological(
        rounds=d, data=f"X_ERROR({p})", readout=p, basis="Z"
    )


study = Study(
    paper="1108.5738",
    title="Fault-tolerant quantum computing with color codes",
    authors="A. J. Landahl, J. T. Anderson, P. R. Rice",
    journal="arXiv:1108.5738 (2011)",
    others=1,
    items=[
        Item(
            "Perfect syndromes, exact polynomials",
            build=perfect_syndrome,
            decoder=lambda d: LookupTable(square_octagon_code(d)),
        ),
        Item(
            "Perfect syndromes, d = 9",
            build=perfect_syndrome,
            decoder=lambda d: LookupTable(square_octagon_code(d)),
        ),
        Item(
            "Noisy syndromes, d rounds",
            build=noisy_syndromes,
            decoder=lambda d: IntegerProgram(square_octagon_code(d), d),
            quick={"d": 5, "p": 0.036},
        ),
    ],
)
