"""BP-OSD, the decoder that made general quantum LDPC codes usable, and codes for it (Panteleev and
Kalachev 2021).

Code capacity: every qubit is depolarized with probability p, and the syndrome is perfect. A failure
is an error of any logical qubit, X or Z. The decoder of the paper is not public. `PauliBpOsd` below
follows its description: belief propagation with the Pauli errors I, X, Y, Z of a qubit as one
variable (normalized min-sum with the factor 0.625, check by check, at most 32 iterations) and, if
that does not end with the right syndrome, ordered statistics decoding with order w.

The codes are texts in LogicalQ, and all checks are measured once. In the paper, B1 and B2 are 7 x 7 matrices whose rows
are the shifts of the first one, with powers of x as entries. Here y shifts these rows.
"""

from functools import lru_cache

import numpy as np
from compare import Choice, Item, Study
from noises import noise_of

from scalerqec.logicalq import Trial, code
from scalerqec.logicalq.rounds import direct_round

PAPER = "1904.02703"


CODES = {
    "A1 [[254,28]]": """
        x ∈ ℤ₁₂₇, a = 1 + x¹⁵ + x²⁰ + x²⁸ + x⁶⁶, b = 1 + x⁵⁸ + x⁵⁹ + x¹⁰⁰ + x¹²¹""",
    "A2 [[126,28,8]]": """
        x ∈ ℤ₆₃, a = 1 + x + x¹⁴ + x¹⁶ + x²², b = 1 + x³ + x¹³ + x²⁰ + x⁴²""",
    "A5 [[180,10]]": """
        x ∈ ℤ₉₀, a = 1 + x²⁸ + x⁸⁰ + x⁸⁹, b = 1 + x² + x²¹ + x²⁵""",
    "A6 [[900,50,15]]": """
        x ∈ ℤ₄₅₀, a = 1 + x⁹⁷ + x³⁷² + x⁴²⁵, b = 1 + x⁵⁰ + x²⁶⁵ + x³⁹⁰""",
    "B1 [[882,24]]": """
        y, x ∈ ℤ₇ × ℤ₆₃, a = x²⁷ + y² + y·x⁵⁴, b = 1 + x + x⁶""",
    "B2 [[882,48,16]]": """
        y, x ∈ ℤ₇ × ℤ₆₃, a = x²⁷ + y + y²·x²⁷ + y³·x¹⁸ + y⁴, b = 1 + x + x⁶""",
    "D [[1024,30]]": """
        x, y, z ∈ ℤ₈ × ℤ₈ × ℤ₈, a = 1 + x + y + z, b = 1 + x·y + y·z + x·z""",
}


@lru_cache(maxsize=2)
def code_of(name):
    """The numbers of qubits are in the names. What the paper says about the distance is not repeated in the text, because
    nobody proves it here.
    """
    title, size = name.split()
    n, k = size.strip("[]").split(",")[:2]
    if title == "C2":  # the product of a cyclic code with itself
        return code(f"""
            code C2 ⊨ ⟦{n}, {k}⟧, weight ≤ 6, CSS ≔
              ⟨X: [h ⊗ 1[31] | 1[31] ⊗ hᵀ], Z: [1[31] ⊗ h | hᵀ ⊗ 1[31]]⟩
              where x ∈ ℤ₃₁, h = 1 + x² + x⁵""")
    return code(f"""
            code {title} ⊨ ⟦{n}, {k}⟧, CSS ≔
              ⟨X: [aᵀ | bᵀ], Z: [b | a]⟩
              where {CODES[name].strip()}""")


@lru_cache(maxsize=2)
def checks_of(name):
    return direct_round(code_of(name))


def checks(code) -> Trial:
    """All checks of a code, measured once."""
    return checks_of(code).trial(unproved=True)


def depolarized(p):
    return noise_of(PAPER)(p=p)


def layers(h):
    """Every check is updated after all earlier ones that share a qubit with it, and at once with
    others of the same weight. This gives exactly the same as one check after the other, but is
    faster.
    """
    # the first layer in which each qubit has nothing left to wait for
    found, free = {}, np.zeros(h.shape[1], int)
    for check, qubits in enumerate(np.asarray(h, bool)):
        layer = free[qubits].max()
        free[qubits] = layer + 1
        found.setdefault((layer, qubits.sum()), []).append(check)
    return [found[key] for key in sorted(found)]


def rows(operators, n):
    """The matrix of operators with one letter, which are integers with one bit per qubit."""
    return np.array([[r >> q & 1 for q in range(n)] for r in operators if r], np.float32)


class PauliBpOsd:
    """BP with four values per qubit, then OSD of the given order.

    Order None: no OSD, and there is no answer if BP does not end with the right syndrome. Such a shot counts as a failure.

    `answers` gets the X checks and then the Z checks of every shot, and predicts the logical X, then the logical Z.
    """

    can_fail = True

    def __init__(self, code, p, order):
        n, checks = code.sheet.n, code.sheet.checks
        self.hx, self.lx = (rows([w.x for w in some], n) for some in (checks, code.sheet.X))
        self.hz, self.lz = (rows([w.z for w in some], n) for some in (checks, code.sheet.Z))
        self.p, self.order = p, order
        # (0 for X checks, 1 for Z checks; the numbers of the checks among all; their qubits, one
        # column per check)
        split = [
            (kind, checks, h) for kind, h in enumerate((self.hx, self.hz)) for checks in layers(h)
        ]
        self.layers = [
            (kind, np.array(c) + kind * len(self.hx), np.array([np.flatnonzero(h[i]) for i in c]).T)
            for kind, c, h in split
        ]
        # What an X and a Z error of every qubit flip, as an integer with one bit per check.
        self.flips = [
            [pack(np.r_[0 * x, z]), pack(np.r_[x, 0 * z])] for x, z in zip(self.hx.T, self.hz.T)
        ]

    def decode_batch(self, shots):
        """All checks are measured again after the errors have been found. These detectors see nothing."""
        return self.answers(shots[:, : len(self.hx) + len(self.hz)])[0]

    def attempt(self, packed):
        """The predictions, and which shots have no answer. All bits are packed into bytes."""
        checks = len(self.hx) + len(self.hz)
        predicted, silent = self.answers(
            np.unpackbits(packed, axis=1, bitorder="little", count=checks)
        )
        return np.packbits(predicted, axis=1, bitorder="little"), silent

    def answers(self, shots):
        predicted = np.empty((len(shots), len(self.lx) + len(self.lz) + 1), bool)
        for start in range(0, len(shots), 500):
            syndromes = shots[start : start + 500].astype(np.uint8)
            x, z, sure, solved = self.propagate(syndromes)
            if self.order is not None:
                for i in np.flatnonzero(~solved):
                    x[i], z[i] = self.post_process(syndromes[i], x[i], z[i], sure[i])
                solved[:] = True
            predicted[start : start + 500] = np.c_[odd(z, self.lx), odd(x, self.lz), ~solved]
        return predicted[:, :-1], predicted[:, -1]

    def propagate(self, syndromes):
        """The X and Z parts of the errors, ln(1/P(I)) of every qubit, and whether the syndrome is
        right.
        """
        shape = (self.hx.shape[1], len(syndromes))
        # ln(P(I)/P(E)) for E = Z, X, Y
        weights = np.full((3, *shape), np.log((1 - self.p) / (self.p / 3)), np.float32)
        messages = [
            np.zeros((*qubits.shape, len(syndromes)), np.float32) for _, _, qubits in self.layers
        ]
        signs = 1 - 2 * syndromes.T.astype(np.float32)
        x, z, sure = (
            np.zeros(shape[::-1], np.uint8),
            np.zeros(shape[::-1], np.uint8),
            np.zeros(shape[::-1], np.float32),
        )
        solved, active = np.zeros(len(syndromes), bool), np.arange(len(syndromes))
        for _ in range(32):
            for message, (kind, checks, qubits) in zip(messages, self.layers):
                # An X check sees Z and Y, a Z check X and Y. Its new message comes from what all
                # others say.
                seen, y, other = (
                    weights[kind, qubits] - message,
                    weights[2, qubits] - message,
                    weights[1 - kind, qubits],
                )
                # against "not flipped": I or the other error
                flipped = np.minimum(seen, y) - np.minimum(other, 0)
                message[:] = (
                    np.minimum(0.625 * smallest_of_others(abs(flipped)), 50) * signs[checks]
                )
                negative = flipped < 0
                np.negative(message, out=message, where=negative ^ np.logical_xor.reduce(negative))
                weights[kind, qubits], weights[2, qubits] = seen + message, y + message
            best = np.where(weights.min(0) < 0, weights.argmin(0), 3).T  # 0: Z, 1: X, 2: Y, 3: I
            x[active], z[active] = (best == 1) | (best == 2), (best == 0) | (best == 2)
            right = (
                np.c_[odd(z[active], self.hx), odd(x[active], self.hz)] == syndromes[active]
            ).all(1)
            solved[active[right]] = True
            weights, messages, signs, active = (
                weights[..., ~right],
                [m[..., ~right] for m in messages],
                signs[:, ~right],
                active[~right],
            )
            if not len(active):
                break
        sure[active] = np.logaddexp.reduce(-np.concatenate([weights, 0 * weights[:1]])).T
        return x, z, sure, solved

    def post_process(self, syndrome, x, z, sure):
        """OSD: change as few of the reliable qubits as possible.

        Integers hold the flipped checks and, above them, the bits that flip them, so that one XOR
        does both parts of the Gaussian elimination.
        """
        size = len(syndrome)
        checks = (1 << size) - 1
        basis = {}

        def reduce(vector):
            while (low := vector & checks & -vector) and low in basis:
                vector ^= basis[low]
            return vector

        rest, looked, free = pack(syndrome ^ np.r_[odd(z, self.hx), odd(x, self.hz)]), [], []
        for qubit in np.argsort(-sure, kind="stable").tolist():
            for part in (0, 1):
                vector = reduce(self.flips[qubit][part] | 1 << size + 2 * len(looked) + part)
                if low := vector & checks & -vector:
                    basis[low] = vector
                    rest = reduce(rest)
                elif len(free) < self.order:
                    free.append(vector >> size)  # another error with the same syndrome
            looked.append(qubit)
            if not rest & checks and len(free) == self.order:
                break
        bits = 2 * len(looked)
        change = unpack(rest >> size, bits)
        if free:  # all combinations; the one with the smallest number of qubits with an error wins
            choices = np.arange(1 << len(free))[:, None] >> np.arange(len(free)) & 1
            change = (
                choices.astype(np.float32) @ np.array([unpack(f, bits) for f in free]) + change
            ).astype(int) % 2
            errors = np.c_[x[looked], z[looked]].ravel() ^ change
            change = change[(errors[:, ::2] | errors[:, 1::2]).sum(1).argmin()]
        x, z = x.copy(), z.copy()
        x[looked] ^= change[::2].astype(np.uint8)
        z[looked] ^= change[1::2].astype(np.uint8)
        return x, z


def odd(errors, h):
    """For every shot (row) and every check whether it is flipped."""
    return (errors.astype(np.float32) @ h.T).astype(int).astype(np.uint8) % 2


def pack(bits):
    return int.from_bytes(np.packbits(bits.astype(np.uint8), bitorder="little").tobytes(), "little")


def unpack(number, length):
    return np.unpackbits(
        np.frombuffer(number.to_bytes(length // 8 + 1, "little"), np.uint8),
        count=length,
        bitorder="little",
    )


def smallest_of_others(a):
    """For every element of a column the smallest one of the other elements."""
    first, second = np.partition(a, 1, axis=0)[:2]
    return np.where(a == first, second, first)


def decoder(code, p, osd=None):
    """Without `osd`: belief propagation alone."""
    return PauliBpOsd(code_of(code), p, osd)


study = Study(
    paper=PAPER,
    title="Degenerate quantum LDPC codes with good finite length performance",
    authors="P. Panteleev, G. Kalachev",
    journal="Quantum 5, 585 (2021)",
    others=1,
    choices=[
        Choice(
            'We read "min-sum" so that the smaller one of two weights also stands for "one of two errors".',
            "The exact sum fails about 5 % less often.",
        ),
        Choice(
            'The schedule is "layered (serial)": the checks are updated in the order of the matrix, first those of X and then '
            "those of Z.",
            "Other orders change the rates of BP alone by up to 50 %.",
        ),
        Choice(
            "The messages of belief propagation are limited to 50. The paper mentions no limit.",
            "Without one, they grow in every iteration if belief propagation does not converge, and after 32 iterations they "
            "say little about the qubits. Then BP-OSD-0 fails 3 to 12 times as often for the code with 1024 qubits at p = 0.1, "
            "depending on the order of the checks. With limits from 5 to 200 the rate is the same. The limit came when the "
            "first comparison, without one, had failed, and then all points were measured again.",
            looked=True,
            about=["rates with OSD"],
        ),
    ],
    items=[
        Item("BP alone", build=checks, noise=depolarized, decoder=decoder),
        Item("BP-OSD-0", build=checks, noise=depolarized, decoder=decoder),
        Item("[[882,48,16]], order of the OSD", build=checks, noise=depolarized, decoder=decoder),
        Item(
            "Codes with 180, 900 and 1922 qubits, BP-OSD-10",
            build=checks,
            noise=depolarized,
            decoder=decoder,
        ),
    ],
)
