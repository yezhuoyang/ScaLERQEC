"""Morphing circuits for bivariate bicycle codes (Shaw and Terhal, Phys. Rev. Lett. 134, 090602
(2025)).

Reproduced: the logical error rate per round of morphing circuits, and of the standard circuits of
    Bravyi et al. (arXiv:2308.07915).

A morphing circuit needs no ancillas. CNOT gates shrink half of the checks of a bicycle code to
single qubits, which are measured and reset. The gates backwards bring the code back, and other
gates shrink the other half. In between, the logical qubits are in a code of half the size, the
"end-cycle code".

The experiment begins and ends without noise: every logical qubit is entangled with a perfect
reference qubit, and all logical X and Z operators count. The noise is the standard one, also for
idle qubits, as in the authors' program.

The decoder is that of the authors' program: BP+OSD for X and Z errors together, min-sum with the
parallel schedule, factor 1, at most 10,000 iterations, and a combination sweep of order 20.

The text says that the number of rounds is the distance of the end-cycle code. That would be 4 and 7
for the reversed circuits. But the published rates and error bars give the numbers of failures and
shots, and for these circuits both are whole numbers only with 3 and 6 rounds, as for the circuits
that are not reversed. So these numbers are used.

Not measured: the codes [[90,8,10]], [[108,8,10]] and [[144,12,12]]. If belief propagation finds no
solution, all 10,000 iterations run, and one shot takes up to a minute. Also [[72,12,7]] at p =
0.001, which has less than 10 failures in 20 minutes.
"""

from functools import partial

import numpy as np
import stim
from compare import Item, Study
from s2308_07915 import memory as standard_memory
from s2308_07915 import per_cycle

from scalerqec import BpOsd, SD6NoiseModel, codes

# The size of the group with the generators x and y, and the exponents of the terms of A and B. The
# first term of each is the one whose parity differs from the others. The gates of the last term
# come in the first step, those of the second term in the second step. That order changes the rates
# by up to a factor of 2. The paper lists it for the reversed circuits; for the others it is that of
# the authors' program (github.com/Mac-Shaw/morphing_qec_circuits).
MORPHING = {
    "[[36,12,3]] f_x": ((6, 6), [(3, 0), (0, 2), (0, 1)], [(1, 0), (2, 0), (0, 3)], (1, 0), False),
    "[[36,12,3]] f_y": ((6, 6), [(0, 1), (0, 2), (3, 0)], [(0, 3), (2, 0), (1, 0)], (0, 1), False),
    "[[36,12,3]] f_xy": ((6, 6), [(0, 2), (3, 0), (0, 1)], [(2, 0), (0, 3), (1, 0)], (1, 1), False),
    "[[72,12,6]] f_xy": (
        (12, 6),
        [(0, 2), (3, 0), (0, 1)],
        [(2, 0), (0, 3), (1, 0)],
        (1, 1),
        False,
    ),
    "[[144,12,12]] f_xy": (
        (12, 12),
        [(0, 2), (3, 0), (0, 7)],
        [(2, 0), (0, 3), (1, 0)],
        (1, 1),
        False,
    ),
    "[[54,8,8]] f_y": ((9, 6), [(0, 1), (0, 2), (3, 0)], [(0, 3), (2, 0), (1, 0)], (0, 1), False),
    "[[36,12,4]] f_xy, reversed": (
        (6, 6),
        [(0, 2), (0, 1), (3, 0)],
        [(2, 0), (1, 0), (0, 3)],
        (1, 1),
        True,
    ),
    "[[72,12,7]] f_y, reversed": (
        (12, 6),
        [(0, 1), (0, 2), (3, 0)],
        [(0, 3), (1, 0), (2, 0)],
        (0, 1),
        True,
    ),
}


def text(name, targets):
    return f"{name} {' '.join(map(str, np.ravel(targets)))}\n"


class Morphing:
    """The gates and the checks.

    The qubits L are those of the end-cycle code, and the qubits R are measured.
    """

    def __init__(self, name):
        (self.l, self.m), self.a, self.b, self.parity, self.reversed = MORPHING[name]
        self.half = self.l * self.m
        self.group = [(i, j) for i in range(self.l) for j in range(self.m)]
        a, b, everything = self.a, self.b, range(self.half)
        inverse = [(-i, -j) for i, j in a], [(-i, -j) for i, j in b]
        self.checks = [
            ("X", [self.left(g, x) for x in a] + [self.right(g, x) for x in b]) for g in everything
        ]
        self.checks += [
            ("Z", [self.left(g, x) for x in inverse[1]] + [self.right(g, x) for x in inverse[0]])
            for g in everything
        ]
        self.checks = [
            stim.PauliString([pauli if q in qubits else "I" for q in range(2 * self.half)])
            for pauli, qubits in self.checks
        ]
        self.gates, self.bases = zip(self.contraction(0), self.contraction(1))

    def left(self, g, *terms):
        """The qubit L of the group element g times these terms."""
        i, j = (sum(e) for e in zip(self.group[g], *terms))
        return i % self.l * self.m + j % self.m

    def right(self, g, *terms):
        return self.half + self.left(g, *terms)

    def contraction(self, which):
        """The three steps of gates that shrink the checks, and the qubits that are measured then in
        the bases X and Z.
        """
        parity = [(i * self.parity[0] + j * self.parity[1]) % 2 for i, j in self.group]
        k = [g for g in range(self.half) if parity[g] == which]
        other = [g for g in range(self.half) if parity[g] != which]
        left, right = self.left, self.right
        b1, b2, b3 = self.b
        i1, i2, i3 = ((-i, -j) for i, j in self.a)
        steps = [
            [(left(g), right(g, i1, b3)) for g in k] + [(right(h, i3, b1), left(h)) for h in other]
        ]
        if self.reversed:
            steps += [
                [(right(g, i1, b2), left(g)) for g in k]
                + [(left(h), right(h, i2, b1)) for h in other]
            ]
            steps += [
                [(right(h, i2, b2), left(h)) for h in other]
                + [(left(g), right(g, i2, b2)) for g in k]
            ]
            bases = {"X": [right(h, i2, b2) for h in other], "Z": [right(g, i2, b2) for g in k]}
        else:
            steps += [
                [(left(g), right(g, i1, b2)) for g in k]
                + [(right(h, i2, b1), left(h)) for h in other]
            ]
            steps += [
                [(right(g, i1, b1), left(g)) for g in k]
                + [(left(h), right(h, i1, b1)) for h in other]
            ]
            bases = {"X": [right(g, i1, b1) for g in k], "Z": [right(h, i1, b1) for h in other]}
        return [text("CX", step) for step in steps], bases


def morphing_memory(code, rounds, p):
    """Two perfect rounds, the noisy ones, and one perfect round.

    Stim's Pauli strings tell which results an operator needs.

    One round measures only half of the checks. The authors' program ends in this way, and two
    perfect rounds give the same rates.
    """
    code = Morphing(code)
    n, total = 2 * code.half, rounds + 3
    forward = [stim.Circuit("".join(steps)) for steps in code.gates]
    measured = [np.concatenate([bases["X"], bases["Z"]]) for bases in code.bases]
    place = [{q: i for i, q in enumerate(qubits)} for qubits in measured]

    def split(operator, which):
        """The part of an operator on the measured qubits, as numbers of results, and the rest."""
        records = [place[which][q] for q in operator.pauli_indices() if q in place[which]]
        return records, stim.PauliString(
            [0 if q in place[which] else operator[q] for q in range(n)]
        )

    def grown(checks):
        rows = [np.isin(range(n), check.pauli_indices()) for check in checks]
        return np.array([row for row in rows if row.any()], np.uint8)

    # The code between the rounds, after the contraction 1 (the round before the first), and its
    # logical operators.
    after = [split(check.after(forward[1]), 1)[1] for check in code.checks]
    half = code.half
    small = codes.CheckMatrices(grown(after[:half])[:, :half], grown(after[half:])[:, :half])
    k = len(small.logicals[0])
    rows = [(pauli, row) for pauli, rows in zip("XZ", small.logicals) for row in rows]
    logicals = [
        stim.PauliString([pauli if q < half and row[q] else "I" for q in range(n)])
        for pauli, row in rows
    ]
    perfect = [check for check in after if check.weight]

    def product(operator, reference=None):
        letters = [f"{'_XYZ'[operator[q]]}{q}" for q in operator.pauli_indices()]
        return "*".join(
            letters
            + (
                [f"{'X' if letters[0][0] == 'X' else 'Z'}{n + reference}"]
                if reference is not None
                else []
            )
        )

    noise = SD6NoiseModel(p)
    circuit = stim.Circuit("MPP " + " ".join(product(check) for check in perfect))
    circuit += stim.Circuit(
        "MPP " + " ".join(product(operator, i % k) for i, operator in enumerate(logicals))
    )
    signs = [stim.Circuit(f"OBSERVABLE_INCLUDE({i}) rec[{i - 2 * k}]") for i in range(2 * k)]
    circuit += sum(signs, stim.Circuit())
    for t in range(total):
        last, now = (t + 1) % 2, t % 2
        steps = [
            text("R", code.bases[last]["Z"]) + text("RX", code.bases[last]["X"]),
            *code.gates[last][::-1],
            *code.gates[now],
        ]
        steps += [text("MX", code.bases[now]["X"]) + text("M", code.bases[now]["Z"])]
        cycle = stim.Circuit("TICK\n".join([*steps, ""]))
        circuit += noise.apply(cycle) if 2 <= t < rounds + 2 else cycle
        size = len(measured[now])
        for i, check in enumerate(code.checks):
            result, rest = split(check.after(forward[now]), now)
            if rest.weight == 0:  # it is measured in this round
                before, _ = split(check.after(forward[last]), last)
                if t:
                    records = [f"rec[{r - size}]" for r in result] + [
                        f"rec[{r - 2 * size}]" for r in before
                    ]
                    circuit += stim.Circuit(
                        f"DETECTOR({i % half}, {t}, {int(i >= half)}) " + " ".join(records)
                    )
        for i, operator in enumerate(logicals):
            records, logicals[i] = split(operator.before(forward[last]).after(forward[now]), now)
            if records:
                circuit += stim.Circuit(
                    f"OBSERVABLE_INCLUDE({i}) " + " ".join(f"rec[{r - size}]" for r in records)
                )
    circuit += stim.Circuit(
        "MPP " + " ".join(product(operator, i % k) for i, operator in enumerate(logicals))
    )
    return circuit + sum(signs, stim.Circuit())


def bp_osd():
    return partial(BpOsd, schedule="parallel", scale=1.0, iterations=10_000, order=20)


def memory(code, rounds, p):
    return (
        morphing_memory(code, rounds, p) if code in MORPHING else standard_memory(code, rounds, p)
    )


def per_round(rate, rounds):
    return per_cycle(rate, rounds)


study = Study(
    paper="2407.16336",
    title="Lowering connectivity requirements for bivariate bicycle codes using morphing circuits",
    authors="M. H. Shaw, B. M. Terhal",
    journal="Phys. Rev. Lett. 134, 090602 (2025)",
    items=[
        Item("End-cycle code [[72,12,6]]", build=memory, decoder=bp_osd, convert=per_round),
        Item("End-cycle code [[54,8,8]]", build=memory, decoder=bp_osd, convert=per_round),
        Item("Reversed circuits", build=memory, decoder=bp_osd, convert=per_round),
    ],
)
