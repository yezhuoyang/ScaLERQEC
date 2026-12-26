"""Random programs that need a decoder, and the best decoder."""

import random

import numpy as np
import stim

from scalerqec.feedback import dynamic

QUBITS = 3
CODES = [  # checks and a logical operator that is certain in |000>
    (["ZZI", "IZZ"], "ZII"),
    (["XXX", "ZZI"], "ZIZ"),
    (["YYI", "ZZZ"], "ZZI"),
    (["ZZZ"], "IZI"),
    (["XXI", "ZZZ"], "ZZI"),
]


PLAIN = ["check", "check", "flip", "table"]


class Likely:
    """The most likely decoder: it knows the probability of everything that can happen."""

    def __init__(self, dem):
        self.detectors, self.observables = dem.num_detectors, dem.num_observables
        size = self.detectors + self.observables
        p = np.zeros(1 << size)
        p[0] = 1
        for error in dem.flattened():
            if error.type == "error":
                flips = 0
                for t in error.targets_copy():
                    if not t.is_separator():
                        flips ^= 1 << t.val + self.detectors * t.is_logical_observable_id()
                q = error.args_copy()[0]
                p = (1 - q) * p + q * p[np.arange(1 << size) ^ flips]
        self.best = p.reshape(1 << self.observables, -1).argmax(axis=0)

    def decode_batch(self, shots):
        best = self.best[shots.astype(int) @ (1 << np.arange(self.detectors))]
        return (best[:, None] >> np.arange(self.observables) & 1).astype(bool)


def anticommute(a, b):
    return not stim.PauliString(a).commutes(stim.PauliString(b))


@dynamic
def measured(c, text, twice):
    """A check that is perhaps measured again if it is 1."""
    result = c(text)
    if twice and result:
        result = c(text)
        c.syndrome(result ^ c(text))
    return result


def random_memory(seed, named=False, twice=False):
    """Checks of a small code in random order, with decisions and corrections that depend on them.

    What a correction flips is known, so the logical value is always certain without faults.
    """
    rng = random.Random(seed)
    checks, logical = rng.choice(CODES)
    noise = rng.choice(["DEPOLARIZE1(0.04)", "X_ERROR(0.06)", "PAULI_CHANNEL_1(0.03,0.01,0.05)"])
    table = tuple(rng.randrange(2) for _ in range(4))

    def block(kinds):
        out = []
        for _ in range(rng.randint(1, 3)):
            kind = rng.choice(kinds)
            if kind == "check":
                out.append((kind, rng.randrange(len(checks))))
            elif kind in ("flip", "table"):
                pauli = ["I"] * QUBITS
                pauli[rng.randrange(QUBITS)] = rng.choice("XYZ")
                out.append((kind, "".join(pauli), rng.randrange(2)))
            else:
                out.append((kind, rng.randrange(3), block(PLAIN), block(PLAIN)))
        return out

    body = [("check", 0), *block([*PLAIN, "if", "while"]), *block(["check", "if", "table"])]

    @dynamic(most=2, then=rng.choice(["discard", "fail"]))
    def adaptive_memory(c):
        value = [0] * len(checks)  # what each check gives without faults, if it is known
        known = [not {"X", "Y"} & {*check} for check in checks]
        frame, last = c("R 0 1 2\nM[ideal] 3"), [c("M 3"), c("M 3")]

        def check(k):
            nonlocal last
            c(f"{noise} 0 1 2")
            paulis = "*".join(f"{x}{q}" for q, x in enumerate(checks[k]) if x != "I")
            new = measured(c, f"MPP(0.03) {paulis}", twice)
            if named and known[k]:
                c.detector(new, value[k])
            elif not named:
                c.syndrome(new)
            value[k], known[k] = new, True
            last = [last[1], new]

        def flip(pauli, when):
            nonlocal frame
            for q, x in enumerate(pauli):
                if x != "I":
                    getattr(c, x.lower())(q, when=when)
            for k, other in enumerate(checks):
                if anticommute(pauli, other):
                    value[k] = value[k] ^ when
            if anticommute(pauli, logical):
                frame = frame ^ when

        def play(statements):
            for kind, *what in statements:
                if kind == "check":
                    check(*what)
                elif kind == "flip":
                    flip(what[0], last[what[1]])
                else:
                    flip(what[0], c.compute(lambda x: [table[2 * a + b] for a, b in x], *last))

        for kind, *what in body:
            if kind == "if":
                if [last[1], last[0] ^ last[1], last[0] & last[1]][what[0]]:
                    play(what[1])
                else:
                    play(what[2])
            elif kind == "while":
                while last[1] if what[0] else last[0] ^ last[1]:
                    check(0)
                    play(what[1])
            else:
                play([(kind, *what)])
        for k in range(len(checks)):
            check(k)
        c.observable(
            0, c("MPP " + "*".join(f"{x}{q}" for q, x in enumerate(logical) if x != "I")), frame
        )

    return adaptive_memory
