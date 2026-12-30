"""To reset the ancillas, or not to reset them (Geher et al. 2024): stability experiments and memories, proved."""

import math
from fractions import Fraction

from about import About, Said, main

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


@program
def Memory(a: ℕ, n: ℕ, k: ℕ, b: ℕ):
    # n rounds of all checks of Surface(a). For b = 0 the qubits begin in |0⟩, and for b = 1 in |+⟩. L is the result of Z̄, or of X̄ for b = 1. The results of the
    # X checks are in u, and those of the Z checks in v. d has the checks of the same kind as L. k is as above, and two H one after the other are left out, too.
    q = qubits()
    x = qubits()
    z = qubits()
    u = bits()
    v = bits()
    d = bits(n + 1, (a**2 - 1) // 2)
    e = bits(n - 1, (a**2 - 1) // 2)
    for j in range(a**2):
        q[j] = zero()
    for t in range(n):
        if t > 0:
            tick()
        for r in range(1, a):
            for c in range(a + 1):
                if (r + c) % 2 == 1 and (t == 0 or k == 1):
                    x[r, c] = zero()
        for r in range(a + 1):
            for c in range(1, a):
                if (r + c) % 2 == 0 and (t == 0 or k == 1):
                    z[r, c] = zero()
        if t == 0 or k == 1:
            tick()
        for r in range(1, a):
            for c in range(1, a + 1):
                if (r + c) % 2 == 1:
                    H(x[r, c])
        for r in range(a):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    H(z[r, c])
        for r in range(a):
            for c in range(a):
                if t == 0 and b == 0 and (r + c) % 2 == 0 and r > 0:
                    H(q[a * r + c])
                if t == 0 and b == 1 and (r + c) % 2 == 1 and c < a - 1:
                    H(q[a * r + c])
                if t > 0 and (r % 2 == 1 and c == 0 or r == a - 1 and c % 2 == 0):
                    H(q[a * r + c])
        tick()
        for r in range(1, a):
            for c in range(1, a + 1):
                if (r + c) % 2 == 1:
                    CZ(x[r, c], q[a * r + c - 1])
        for r in range(a):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    CZ(z[r, c], q[a * r + c - 1])
        tick()
        for r in range(1, a):
            if r % 2 == 1:
                H(x[r, 0])
        for c in range(1, a):
            if c % 2 == 1:
                H(z[a, c])
        for r in range(a):
            for c in range(a):
                if (
                    t > 0
                    or b == 0
                    and (r > 0 or c % 2 == 1)
                    or b == 1
                    and (r % 2 == 0 or c < a - 1)
                ):
                    H(q[a * r + c])
        tick()
        for r in range(1, a):
            for c in range(1, a + 1):
                if (r + c) % 2 == 1:
                    CZ(x[r, c], q[a * (r - 1) + c - 1])
        for r in range(a):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    CZ(z[r, c], q[a * r + c])
        tick()
        for r in range(1, a):
            for c in range(a):
                if (r + c) % 2 == 1:
                    CZ(x[r, c], q[a * r + c])
        for r in range(1, a + 1):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    CZ(z[r, c], q[a * (r - 1) + c - 1])
        tick()
        for r in range(a):
            for c in range(a):
                if (r % 2 == 0 or c > 0) and (r < a - 1 or c % 2 == 1):
                    H(q[a * r + c])
        tick()
        for r in range(1, a):
            for c in range(a):
                if (r + c) % 2 == 1:
                    CZ(x[r, c], q[a * (r - 1) + c])
        for r in range(1, a + 1):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    CZ(z[r, c], q[a * (r - 1) + c])
        tick()
        for r in range(1, a):
            for c in range(a + 1):
                if (r + c) % 2 == 1:
                    H(x[r, c])
        for r in range(a + 1):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    H(z[r, c])
        for r in range(a):
            for c in range(a):
                if t == n - 1 and b == 0 and r < a - 1 and ((r + c) % 2 == 0 or c == 0):
                    H(q[a * r + c])
                if t == n - 1 and b == 1 and (r == a - 1 or (r + c) % 2 == 1 and c > 0):
                    H(q[a * r + c])
        tick()
        for r in range(1, a):
            for c in range(a + 1):
                if (r + c) % 2 == 1:
                    u[t, ((a + 1) * (r - 1) + c - c % 2) // 2] = measure(Z(x[r, c]))
        for r in range(a + 1):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    v[t, ((a - 1) * r + c - 2 + c % 2) // 2] = measure(Z(z[r, c]))
    m = [measure(Z(q[j])) for j in range(a**2)]
    if b == 0:
        L = Surface(a).Z̄(m)
    if b == 1:
        L = Surface(a).X̄(m)
    for i in range((a**2 - 1) // 2):
        for t in range(n):
            if b == 0 and t < k:
                d[t, i] = v[t, i]
            if b == 0 and t >= k:
                d[t, i] = v[t, i] ^ v[t - k, i]
            if b == 1 and t < k:
                d[t, i] = u[t, i]
            if b == 1 and t >= k:
                d[t, i] = u[t, i] ^ u[t - k, i]
        for t in range(1, n):
            if b == 0 and t < k:
                e[t - 1, i] = u[t, i]
            if b == 0 and t >= k:
                e[t - 1, i] = u[t, i] ^ u[t - k, i]
            if b == 1 and t < k:
                e[t - 1, i] = v[t, i]
            if b == 1 and t >= k:
                e[t - 1, i] = v[t, i] ^ v[t - k, i]
        if b == 0 and k == 1:
            d[n, i] = v[n - 1, i] ^ Surface(a).S[i + (a**2 - 1) // 2](m)
        if b == 0 and k == 2:
            d[n, i] = v[n - 1, i] ^ v[n - 2, i] ^ Surface(a).S[i + (a**2 - 1) // 2](m)
        if b == 1 and k == 1:
            d[n, i] = u[n - 1, i] ^ Surface(a).S[i](m)
        if b == 1 and k == 2:
            d[n, i] = u[n - 1, i] ^ u[n - 2, i] ^ Surface(a).S[i](m)
    ensures(
        1 >> (-1) ** L,
        all(1 >> (-1) ** d[t, i] for t in range(n + 1) for i in range((a**2 - 1) // 2)),
        all(1 >> (-1) ** e[t, i] for t in range(n - 1) for i in range((a**2 - 1) // 2)),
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
    (0.001, 5, True): ("0.0003445", "0.0007708", 0, 100),
    (0.001, 7, False): ("0.0001935", "0.0005389", 18, 100),
    (0.001, 9, True): ("8.216e-7", "5.127e-6", 0, 100),
    (0.001, 11, False): ("1.482e-6", "1.078e-5", 20, 50),
    (0.003162, 5, False): ("0.01672", "0.05829", 16, 100),
    (0.001, 5, True, "Z"): ("0.0004016", "0.001015", 0, 100),
    (0.001, 5, True, "X"): ("0.0004", "0.00101", 0, 100),
    (0.001259, 5, False, "Z"): ("0.0004969", "0.001574", 0, 100),
    (0.001259, 5, False, "X"): ("0.0004945", "0.001566", 0, 100),
}
"""Both ends of the theorems, as the search finds them, by p, the rounds, and whether the ancillas are reset, and for a memory by its basis, too. Then the largest
number of detectors in a region of the lower end follows, or 0 if it is from pairs of sets of errors. The last number n says that the edges of a decoder may be 1/n
heavier than a lightest set. For many detectors n has to be smaller, because Lean has whole numbers as weights."""


def _theorem(p, rounds, reset, basis=""):
    low, high, most, within = ENDS[(p, rounds, reset, basis) if basis else (p, rounds, reset)]
    k = 1 if reset else 2
    return CertifiedProgram.at(
        f"{'Memory' if basis else 'Stability'}{rounds}{basis}{'' if reset else 'NoReset'}_{str(p).replace('.', '_')}",
        Memory(rounds, rounds, k, "ZX".index(basis)) if basis else Stability(rounds, k),
        durations(Fraction(str(p))),
        Fraction(str(p)),
        delta=Fraction(1, within),
        ends=(low, high),
        most=most,
    )


THEOREMS = {labels: _theorem(*labels) for labels in ENDS}


def _labels(item, known):
    """The labels of the theorem about a published number of a stability experiment."""
    return None if item == "Quantum memory" else (known["p"], known["rounds"], known["reset"])


def _said(item, known):
    """The paper combines the rates of both memories: P = 1 − (1 − P_X)·(1 − P_Z)."""
    if item != "Quantum memory":
        return None
    x, z = (ABOUT.theorem((known["p"], known["d"], known["reset"], b)) for b in "XZ")
    if not x or not z:
        return None
    low, high = (1 - (1 - a[0]) * (1 - b[0]) for a, b in zip(x.ends, z.ends))
    return Said(
        x, low, high, "calculated from two proved ends each: 1 − (1 − P_X)·(1 − P_Z)", also=(z,)
    )


SAYS = (
    "The paper decodes with PyMatching. Each theorem is about every decoder whose set of edges is at most 1/100 heavier than a lightest one"
    ", or 1/50 for 11 rounds"
    ". Blossom is proved to be one. For PyMatching this is tested, not proved: for samples of patterns. The upper end adds up chains of errors. The lower "
    "end holds for every decoder that gets the same results: it is from pairs of sets of errors that look the same and differ in L, or it adds up what the best "
    "decoder loses in regions of the detectors. In the stability experiment L is the product of all Z checks in the first round, which is 1 without errors. The "
    "checks of the other kind are measured, too, but no part of an error flips only them and L, so matching does not use them for L. A memory of the paper is two "
    "memories, for X̄ and for Z̄, with P = 1 − (1 − P_X)·(1 − P_Z), and there is a theorem about each. The rates of qubits that wait are those of the paper, "
    "rounded to 12 digits after the point."
)
"""What a page says below the theorems."""

ABOUT = About(
    "2408.00758",
    lambda labels: StabilityPatch(4, 4) if len(labels) == 3 else Surface(labels[1]),
    THEOREMS,
    labels=_labels,
    said=_said,
    what="{n} rates of stability experiments and memories, with and without a reset",
    says=SAYS,
    decoders="every one at most 1/100 from a lightest set, or 1/50 for 11 rounds; for the paper's PyMatching this is tested, not proved",
)

if __name__ == "__main__":
    main(ABOUT)
