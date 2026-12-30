"""Constant-overhead quantum error correction with thin planar connectivity (Tremblay, Delfosse and
Beverland 2021).

Measured again: the failure rate per round of hypergraph product codes [[25 s^2, s^2]] with the cardinal
    circuit, for ten rounds.

The matrices of the authors are not published. They are the best of many random codes, chosen with
the decoder. The ones here are others, chosen by their distance and then by their number of words of
this weight; their Tanner graphs have girth 8, and 6 for [[625,25]], where 8 is impossible.

The decoder is the one of arXiv:2004.11199, to which the paper refers. It sees one round at a time:
belief propagation goes on as long as the number of violated checks falls. After the last round,
"small set flip" is tried after every iteration of belief propagation, until no violated check is
left.
"""

from functools import partial

import numpy as np
import stim
from compare import Item, Study
from scipy.sparse import csr_matrix

from scalerqec import SD6NoiseModel, codes

# The bits of each check of the classical codes. Every check has four bits, and every bit is in
# three checks.
CODES = {
    "[[625,25]]": "5 7 12 19 | 4 9 11 13 | 0 14 16 19 | 6 10 15 18 | 3 15 16 17 | 0 12 13 15 | 2 4 "
    "8 16 | 1 5 10 17 | 2 9 10 19 | 11 12 "
    "14 17 | 1 4 6 14 | 2 3 7 18 | 0 8 11 18 | 1 7 8 9 | 3 5 6 13",
    "[[2500,100]]": "4 10 20 34 | 1 11 21 31 | 2 4 22 32 | 3 10 13 23 | 0 14 24 34 | 5 18 25 35 | "
    "16 26 36 39 | 4 7 12 16 | 6 18 28 38 | 6 "
    "8 9 32 | 0 6 21 39 | 1 12 27 30 | 2 13 28 31 | 3 14 29 32 | 9 20 25 30 | 5 11 14 16 | 17 22 "
    "26 35 | 7 23 33 38 | 8 19 "
    "24 37 | 10 15 18 36 | 0 15 22 30 | 1 19 23 35 | 2 24 33 36 | 3 21 25 37 | 26 27 34 38 | 5 8 "
    "13 27 | 12 17 28 37 | 7 15 "
    "29 31 | 19 20 29 39 | 9 11 17 33",
    "[[5625,225]]": "1 12 24 44 | 10 11 42 54 | 20 27 39 56 | 11 14 17 47 | 39 40 50 53 | 2 17 45 "
    "50 | 7 44 47 48 | 3 14 40 55 | 12 22 26 "
    "50 | 0 4 28 56 | 5 7 16 38 | 0 29 33 34 | 5 22 23 30 | 6 10 43 53 | 8 18 25 32 | 15 21 37 58 "
    "| 6 16 24 28 | 12 49 55 "
    "57 | 9 13 19 43 | 38 46 54 55 | 5 19 27 45 | 1 15 27 51 | 6 31 41 57 | 18 51 52 59 | 13 18 24 "
    "40 | 22 25 43 47 | 3 20 "
    "30 59 | 29 39 48 49 | 1 9 11 23 | 3 7 9 21 | 31 32 38 58 | 2 13 15 46 | 14 31 34 51 | 29 41 "
    "46 59 | 16 20 35 37 | 8 10 "
    "26 35 | 8 30 36 44 | 33 36 52 54 | 0 19 26 58 | 2 28 42 48 | 17 36 41 56 | 4 23 32 53 | 33 35 "
    "45 57 | 4 21 49 52 | 25 "
    "34 37 42",
}


def product(code):
    rows = [list(map(int, bits.split())) for bits in CODES[code].split("|")]
    checks = np.zeros((len(rows), 4 * len(rows) // 3), int)
    for check, bits in enumerate(rows):
        checks[check, bits] = 1
    return codes.hypergraph_product(checks, checks)


def memory(code, p):
    """The state 0 for ten rounds, and then the state + for ten rounds.

    The first state and one more round at the end are perfect. In each round the ancillas are
    prepared in one step, have their gates in eight steps, X and Z checks at the same time, and are
    measured in one step.
    """
    built, circuit = product(code), stim.Circuit()
    for shift, basis in ((0, "Z"), (built.k, "X")):
        one = built.memory(
            10, basis, detectors=basis, ideal="start end", common_readout="two steps"
        )
        for gate in SD6NoiseModel(p).apply(one).flattened():
            if gate.name == "OBSERVABLE_INCLUDE":
                gate = stim.CircuitInstruction(
                    gate.name, gate.targets_copy(), [gate.gate_args_copy()[0] + shift]
                )
            circuit.append(gate)
    return circuit


class OneRound:
    """`checks` see the errors that flip the `logicals`, and `others` are the checks of the other
    type. Belief propagation expects an error at every qubit and at every outcome of a check with
    the probability `prior`.
    """

    def __init__(self, checks, others, logicals, prior):
        dense = checks.astype(int)
        m, n = dense.shape
        self.checks, self.logicals = csr_matrix(dense), csr_matrix(logicals.astype(int))
        self.prior = np.log((1 - prior) / prior)
        # Belief propagation: the seven qubits of each check, and the sum of their messages at each
        # qubit.
        self.qubits = np.array([row.nonzero()[0] for row in dense])
        edges = np.arange(self.qubits.size)
        self.sums = csr_matrix(
            (np.ones(self.qubits.size, np.float32), (self.qubits.ravel(), edges)),
            (n, self.qubits.size),
        )
        # Small set flip: all subsets of the seven qubits of each other check, the checks near them,
        # and which of these each subset flips.
        self.sets = np.arange(1, 128)[:, None] >> np.arange(7) & 1
        self.members = np.array([row.nonzero()[0] for row in others])
        near = [dense[:, qubits].any(axis=1).nonzero()[0] for qubits in self.members]
        # check m does not exist
        self.near = np.array(
            [[*checks, *[m] * (max(map(len, near)) - len(checks))] for checks in near]
        )
        padded = np.vstack([dense, np.zeros((1, n), int)])
        self.flips = np.array(
            [self.sets @ padded[np.ix_(z, x)].T % 2 for z, x in zip(self.near, self.members)],
            np.int32,
        )
        self.touching = np.array([(self.near == check).any(axis=1) for check in range(m)])

    def first(self, shots):
        return np.full((*self.qubits.shape, shots), np.tanh(self.prior / 2), np.float32)

    def iteration(self, syndrome, messages, trust):
        """One iteration of the sum-product algorithm for many shots (one per column): the errors
        and the next messages.
        """
        before, after = np.ones_like(messages), np.ones_like(messages)
        np.cumprod(messages[:, :-1], axis=1, out=before[:, 1:])
        after[:, :-1] = np.cumprod(messages[:, :0:-1], axis=1)[:, ::-1]
        signs = (1 - 2 * syndrome).astype(np.float32)[:, None]
        answers = 2 * np.arctanh(np.clip(trust * signs * before * after, -0.999999, 0.999999))
        beliefs = np.float32(self.prior) + self.sums @ answers.reshape(-1, messages.shape[2])
        return (beliefs <= 0).astype(np.int32), np.tanh((beliefs[self.qubits] - answers) / 2)

    def noisy_round(self, syndrome):
        """The errors just before the number of violated checks stops falling."""
        errors = np.zeros((self.checks.shape[1], syndrome.shape[1]), np.int32)
        active, violated = np.arange(syndrome.shape[1]), syndrome.sum(0)
        messages, trust = self.first(len(active)), np.tanh(self.prior / 2)
        while len(active):
            guess, messages = self.iteration(syndrome[:, active], messages, trust)
            now = ((syndrome[:, active] + self.checks @ guess) % 2).sum(0)
            falls = now < violated
            active, messages, violated = active[falls], messages[..., falls], now[falls]
            errors[:, active] = guess[:, falls]
        return errors

    def small_set_flip(self, syndrome):
        """Flip the set that repairs the most checks per qubit, as long as there is one."""
        syndrome, errors = np.append(syndrome, 0), np.zeros(self.checks.shape[1], np.int32)
        while syndrome.any():
            places = self.touching[syndrome[:-1] == 1].any(axis=0).nonzero()[0]
            gain = (self.flips[places] @ (2 * syndrome[self.near[places]] - 1)[..., None])[
                ..., 0
            ] / self.sets.sum(1)
            place, chosen = np.unravel_index(gain.argmax(), gain.shape)
            if gain[place, chosen] <= 0:
                break
            errors[self.members[places[place]]] ^= self.sets[chosen]
            np.bitwise_xor.at(syndrome, self.near[places[place]], self.flips[places[place], chosen])
        return errors, not syndrome.any()

    def perfect_round(self, syndrome):
        errors, active = (
            np.zeros((self.checks.shape[1], syndrome.shape[1]), np.int32),
            np.arange(syndrome.shape[1]),
        )
        guess, messages = errors.copy(), self.first(len(active))
        for _ in range(101):
            left = (syndrome[:, active] + self.checks @ guess) % 2
            answers = [self.small_set_flip(column) for column in left.T]
            errors[:, active] = guess ^ np.array([flips for flips, _ in answers]).T
            going = np.array([not done for _, done in answers])
            active, messages = active[going], messages[..., going]
            if not len(active):
                break
            guess, messages = self.iteration(syndrome[:, active], messages, 1)
        return errors

    def decode(self, shots):
        rows = (
            shots.astype(np.int32).reshape(len(shots), -1, self.checks.shape[0]).transpose(1, 2, 0)
        )
        syndrome = np.zeros(rows[0].shape, np.int32)  # of the last round, after all corrections
        flipped = np.zeros((self.logicals.shape[0], len(shots)), np.int32)
        for i, row in enumerate(rows):
            syndrome = (syndrome + row) % 2
            errors = (
                self.noisy_round(syndrome) if i < len(rows) - 1 else self.perfect_round(syndrome)
            )
            syndrome = (syndrome + self.checks @ errors) % 2
            flipped = (flipped + self.logicals @ errors) % 2
        return flipped.T.astype(np.uint8)


class BothBases:
    def __init__(self, dem, code, prior):
        self.num_detectors, self.num_observables = dem.num_detectors, dem.num_observables
        logical_x, logical_z = code.logicals
        self.halves = [
            OneRound(code.hz, code.hx, logical_z, prior),
            OneRound(code.hx, code.hz, logical_x, prior),
        ]

    def decode_batch(self, shots, **_):
        parts = [shots[i : i + 200] for i in range(0, len(shots), 200)]  # for the memory
        return np.vstack(
            [
                np.hstack([x.decode(half) for x, half in zip(self.halves, np.hsplit(part, 2))])
                for part in parts
            ]
        )


def one_round(code, p):
    return partial(BothBases, code=product(code), prior=p)


def per_round(P):
    """The paper counts a failure if any logical qubit has an X error or a Z error.

    In a test with qubits that are entangled with the logical ones, both types failed independently
    of each other within 2 %, so that both bases one after the other are the same.
    """
    return 1 - (1 - P) ** (1 / 10)


study = Study(
    paper="2109.14609",
    title="Constant-overhead quantum error correction with thin planar connectivity",
    authors="M. A. Tremblay, N. Delfosse, M. E. Beverland",
    journal="Phys. Rev. Lett. 129, 050504 (2022)",
    items=[
        Item(
            "Hypergraph product codes",
            build=memory,
            decoder=one_round,
            convert=per_round,
            tolerance=0.25,
            why="The matrices of the authors are not published. In a test with five random codes [[625,25]], the rates "
            "differ by up to 30 %.",
            quick={"code": "[[625,25]]", "p": 0.0015},
        ),
    ],
)
