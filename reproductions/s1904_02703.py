"""BP-OSD, the decoder that made general quantum LDPC codes usable, and codes for it (Panteleev and
Kalachev 2021).

Code capacity: every qubit is depolarized with probability p, and the syndrome is perfect. A failure
is an error of any logical qubit, X or Z. The decoder of the paper is not public. `PauliBpOsd` below
follows its description: belief propagation with the Pauli errors I, X, Y, Z of a qubit as one
variable (normalized min-sum with the factor 0.625, check by check, at most 32 iterations) and, if
that does not end with the right syndrome, ordered statistics decoding with order w.

Three things are open in the text.

* We read "min-sum" so that the smaller one of two weights also stands for "one of two errors". The
  exact sum fails about 5 % less often.
* The schedule is "layered (serial)". We update the checks in the order of the matrix, first those
  of X and then those of Z. Other orders change the rate of belief propagation alone by up to 50 %.
* The paper mentions no limit for the messages, and here it is 50. Without one, the messages grow in
  every iteration if belief propagation does not converge, and after 32 iterations they say little
  about the qubits. The post-processing suffers from this: for the code with 1024 qubits and p =
  0.1, BP-OSD-0 then fails 3 to 12 times as often, depending on the order of the checks. The value
  does not matter: with limits from 5 to 200 the rate is the same. We added the limit when the first
  comparison, without one, had failed, and then measured all points again.
"""

import numpy as np
from compare import Choice, Item, Study

from scalerqec import codes


def generalized_bicycle(l, a, b):
    """The polynomials are given by their exponents."""
    (x,) = codes.cyclic(l).generators
    a, b = (sum((x**k for k in exponents[1:]), x ** exponents[0]) for exponents in (a, b))
    return codes.two_block_code(a, b)


def generalized_product(row):
    """A 7 x 7 matrix, whose rows are the shifts of the first one, times 1 + x + x^6.

    The entries are exponents; None is 0.
    """
    (x,) = codes.cyclic(63).generators
    matrix = [
        [0 if row[(j - i) % 7] is None else x ** row[(j - i) % 7] for j in range(7)]
        for i in range(7)
    ]
    return codes.lifted_product(matrix, [[1 + x + x**6]])


def haah_code(l):
    x, y, z = codes.direct_product(codes.cyclic(l), codes.cyclic(l), codes.cyclic(l)).generators
    return codes.two_block_code(1 + x + y + z, 1 + x * y + y * z + x * z)


def product_of_cyclic_code(l, exponents):
    h = sum(np.roll(np.eye(l, dtype=int), k, axis=1) for k in exponents)
    return codes.hypergraph_product(h, h)


CODES = {
    "A1 [[254,28]]": lambda: generalized_bicycle(127, (0, 15, 20, 28, 66), (0, 58, 59, 100, 121)),
    "A2 [[126,28,8]]": lambda: generalized_bicycle(63, (0, 1, 14, 16, 22), (0, 3, 13, 20, 42)),
    "A5 [[180,10]]": lambda: generalized_bicycle(90, (0, 28, 80, 89), (0, 2, 21, 25)),
    "A6 [[900,50,15]]": lambda: generalized_bicycle(450, (0, 97, 372, 425), (0, 50, 265, 390)),
    "B1 [[882,24]]": lambda: generalized_product((27, None, None, None, None, 0, 54)),
    "B2 [[882,48,16]]": lambda: generalized_product((27, None, None, 0, 18, 27, 0)),
    "C2 [[1922,50,16]]": lambda: product_of_cyclic_code(31, (0, 2, 5)),
    "D [[1024,30]]": lambda: haah_code(8),
}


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


class PauliBpOsd:
    """BP with four values per qubit, then OSD of the given order.

    Order None: no OSD, and the last observable reports a failure.

    `decode_batch` gets the X checks and then the Z checks of every shot, and predicts the logical
    X, then the logical Z.
    """

    def __init__(self, code, p, order):
        self.hx, self.hz = (np.asarray(h, np.float32) for h in (code.hx, code.hz))
        self.lx, self.lz = (np.asarray(l, np.float32) for l in code.logicals)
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
        predicted = np.empty((len(shots), len(self.lx) + len(self.lz) + 1), bool)
        for start in range(0, len(shots), 500):
            syndromes = shots[start : start + 500].astype(np.uint8)
            x, z, sure, solved = self.propagate(syndromes)
            if self.order is not None:
                for i in np.flatnonzero(~solved):
                    x[i], z[i] = self.post_process(syndromes[i], x[i], z[i], sure[i])
                solved[:] = True
            predicted[start : start + 500] = np.c_[odd(z, self.lx), odd(x, self.lz), ~solved]
        return predicted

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


def depolarized(code, p):
    """The last observable is never flipped. The decoder uses it to say that it has no answer."""
    circuit = CODES[code]().code_capacity(f"DEPOLARIZE1({p})", basis="XZ")
    circuit.append("OBSERVABLE_INCLUDE", [], circuit.num_observables)
    return circuit


def decoder(code, p, osd=None):
    """Without `osd`: belief propagation alone."""
    return PauliBpOsd(CODES[code](), p, osd)


study = Study(
    paper="1904.02703",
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
            "The checks are updated in the order of the matrix, first those of X and then those of Z.",
            "Other orders change the rates of BP alone by up to 50 %.",
        ),
        Choice(
            "The messages of belief propagation are limited to 50. The paper mentions no limit.",
            "Without one, BP-OSD-0 fails 3 to 12 times as often for the code with 1024 qubits at p = 0.1. With limits from 5 to "
            "200 the rate is the same.",
            looked=True,
            about=["rates with OSD"],
        ),
    ],
    items=[
        Item("BP alone", build=depolarized, decoder=decoder),
        Item("BP-OSD-0", build=depolarized, decoder=decoder),
        Item("[[882,48,16]], order of the OSD", build=depolarized, decoder=decoder),
        Item("Codes with 180, 900 and 1922 qubits, BP-OSD-10", build=depolarized, decoder=decoder),
    ],
)
