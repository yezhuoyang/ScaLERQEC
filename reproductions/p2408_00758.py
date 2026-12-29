"""To reset the ancillas, or not to reset them (Geher et al. 2024): the stability experiments, proved."""

import math
from fractions import Fraction

from about import About, main

from scalerqec.claims.schemes.certified import CertifiedProgram
from scalerqec.logicalq import *
from scalerqec.logicalq.library import StabilityPatch


@program
def Stability(n: ℕ, k: ℕ):
    # n rounds of all checks of a 4 x 4 patch. L is the sum of the results of the Z checks in the first round, and the product of these checks is 1.
    # For k = 1 the ancillas x and z are reset before each round. For k = 2 they are not, so a result is compared with the one two rounds before.
    # CZ gates with H before and after them measure X and Z, and two H one after the other are left out. The qubits 7, 13 and 15 have no gate in the
    # last step with CZ gates, so their H waits for the next round.
    q = qubits()
    x = qubits()
    z = qubits()
    sum = bits()
    u = bits()
    v = bits()
    d = bits(n - 1, 12)
    e = bits(n + 1, 5)
    for j in range(16):
        q[j] = zero()
    for t in range(n):
        if t > 0:
            tick()
        for r in range(1, 4):
            for c in range(1, 4):
                if (r + c) % 2 == 0 and (t == 0 or k == 1):
                    x[r, c] = zero()
        for r in range(5):
            for c in range(5):
                if (r + c) % 2 == 1 and (t == 0 or k == 1):
                    z[r, c] = zero()
        if t == 0 or k == 1:
            tick()
        for r in range(1, 4):
            for c in range(1, 4):
                if (r + c) % 2 == 0:
                    H(x[r, c])
        for r in range(4):
            for c in range(4):
                if (r + c) % 2 == 1:
                    H(z[r, c])
        for r in range(4):
            for c in range(4):
                if (r + c) % 2 == 1 and t == 0:
                    H(q[4 * r + c])
        for j in range(7, 16):
            if (j == 7 or j == 13 or j == 15) and t > 0:
                H(q[j])
        tick()
        for r in range(1, 4):
            for c in range(1, 4):
                if (r + c) % 2 == 0:
                    CZ(x[r, c], q[4 * r + c])
        for r in range(4):
            for c in range(4):
                if (r + c) % 2 == 1:
                    CZ(z[r, c], q[4 * r + c])
        tick()
        for j in range(16):
            H(q[j])
        for r in range(5):
            for c in range(5):
                if (r + c) % 2 == 1 and (r == 4 or c == 4):
                    H(z[r, c])
        tick()
        for r in range(1, 4):
            for c in range(1, 4):
                if (r + c) % 2 == 0:
                    CZ(x[r, c], q[4 * (r - 1) + c])
        for r in range(4):
            for c in range(1, 5):
                if (r + c) % 2 == 1:
                    CZ(z[r, c], q[4 * r + c - 1])
        tick()
        for r in range(1, 4):
            for c in range(1, 4):
                if (r + c) % 2 == 0:
                    CZ(x[r, c], q[4 * r + c - 1])
        for r in range(1, 5):
            for c in range(4):
                if (r + c) % 2 == 1:
                    CZ(z[r, c], q[4 * (r - 1) + c])
        tick()
        for j in range(15):
            if j != 7 and j != 13:
                H(q[j])
        tick()
        for r in range(1, 4):
            for c in range(1, 4):
                if (r + c) % 2 == 0:
                    CZ(x[r, c], q[4 * (r - 1) + c - 1])
        for r in range(1, 5):
            for c in range(1, 5):
                if (r + c) % 2 == 1:
                    CZ(z[r, c], q[4 * (r - 1) + c - 1])
        tick()
        for r in range(1, 4):
            for c in range(1, 4):
                if (r + c) % 2 == 0:
                    H(x[r, c])
        for r in range(5):
            for c in range(5):
                if (r + c) % 2 == 1:
                    H(z[r, c])
        for r in range(4):
            for c in range(4):
                if ((r + c) % 2 == 1 or r == 3 and c > 0 or r == 1 and c == 3) and t == n - 1:
                    H(q[4 * r + c])
        tick()
        for r in range(1, 4):
            for c in range(1, 4):
                if (r + c) % 2 == 0:
                    u[t, (3 * r + c - 4) // 2] = measure(Z(x[r, c]))
        for r in range(5):
            for c in range(5):
                if (r + c) % 2 == 1:
                    v[t, (5 * r + c - 1) // 2] = measure(Z(z[r, c]))
    m = [measure(Z(q[j])) for j in range(16)]
    sum[0] = 0
    for i in range(12):
        sum[i + 1] = sum[i] ^ v[0, i]
    L = sum[12]
    for t in range(1, n):
        for i in range(12):
            if t >= k:
                d[t - 1, i] = v[t, i] ^ v[t - k, i]
            if t < k:
                d[t - 1, i] = v[t, i]
    for i in range(5):
        e[0, i] = u[0, i]
        for t in range(1, n):
            if t >= k:
                e[t, i] = u[t, i] ^ u[t - k, i]
            if t < k:
                e[t, i] = u[t, i]
        if k == 1:
            e[n, i] = u[n - 1, i] ^ StabilityPatch(4, 4).S[i](m)
        if k == 2:
            e[n, i] = u[n - 1, i] ^ u[n - 2, i] ^ StabilityPatch(4, 4).S[i](m)
    ensures(
        1 >> (-1) ** L,
        all(1 >> (-1) ** d[t, i] for t in range(n - 1) for i in range(12)),
        all(1 >> (-1) ** e[t, i] for t in range(n + 1) for i in range(5)),
    )
    return L, d, e


def durations(p):
    """The noise of the paper at one p. A qubit that waits for t nanoseconds is depolarized with the probability 3/4·(1 − exp(−t·p/300)). This is a·p, where a is
    rounded to 12 digits after the point.
    """

    a, b, c, d = (
        round(Fraction(-3 / 4 * math.expm1(-t * p / 300)) / p, 12) for t in (600, 500, 40, 20)
    )

    @noise
    def Durations(p: ℝ):
        requires(p <= 1 / 5)
        ensures(
            independent,
            local,
            each <= 5 * p,
            Pauli,
            implies(p == 0, ideal),
            gate2 == p,
            gate1 == p / 10,
            reset == 2 * p,
            measure == 1 - (1 - 4 * p) * (1 - p),
        )
        return {
            gate2: after(depolarize2(p)),
            gate1: after(depolarize(p / 10)),
            reset: after(flip(2 * p)),
            measure: [before(flip(4 * p)), flip_result(p)],
            idle(during=measure): depolarize(a * p),
            idle(during=reset): depolarize(b * p),
            idle(during=gate2): depolarize(c * p),
            idle: depolarize(d * p),
        }

    return Durations(p=p)


ENDS = {
    (0.001, 5, True): ("0.0003445", "0.0007708", 0),
}
"""Both ends of the theorems, as the search finds them, by the labels of the published numbers: p, the rounds, and whether the ancillas are reset. The last number is
the largest number of detectors in a region of the lower end, or 0 if it is from pairs of sets of errors."""


def _theorem(p, rounds, reset):
    low, high, most = ENDS[p, rounds, reset]
    return CertifiedProgram.at(
        f"Stability{rounds}{'' if reset else 'NoReset'}_{str(p).replace('.', '_')}",
        Stability(rounds, 1 if reset else 2),
        durations(Fraction(str(p))),
        Fraction(str(p)),
        ends=(low, high),
        most=most,
    )


THEOREMS = {labels: _theorem(*labels) for labels in ENDS}


SAYS = (
    "The paper decodes with PyMatching. Each theorem is about every decoder whose set of edges is at most 1/100 heavier than a lightest one. Blossom is proved "
    "to be one. For PyMatching this is tested, not proved: for samples of patterns. The upper end adds up chains of errors. The lower end holds for every "
    "decoder that gets the same results: it is from pairs of sets of errors that look the same and differ in L, or it adds up what the best decoder loses in "
    "regions of the detectors. L is the product of all Z checks in the first round, which is 1 without errors. The X checks are measured, too, but the Z part "
    "of an error flips only them and never L, so matching does not use them for L. The rates of qubits that wait are those of the paper, rounded to 12 digits "
    "after the point."
)
"""What a page says below the theorems."""

ABOUT = About(
    "2408.00758",
    lambda labels: StabilityPatch(4, 4),
    THEOREMS,
    labels=("p", "rounds", "reset"),
    items=("Stability experiment",),
    what="{n} rates of the stability experiments, with and without a reset",
    says=SAYS,
    decoders="every one at most 1/100 from a lightest set; for the paper's PyMatching this is tested, not proved",
)

if __name__ == "__main__":
    main(ABOUT)
