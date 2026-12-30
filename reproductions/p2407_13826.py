"""Two ancillas for each check (Derks et al. 2025): stability experiments and memories, proved."""

from dataclasses import replace
from fractions import Fraction

from about import About, main

from scalerqec.claims.schemes.certified import CertifiedProgram
from scalerqec.logicalq import *
from scalerqec.logicalq import Noise
from scalerqec.logicalq.noises import SI1000


def biased(p, bias):
    """SDMB: each operation fails with the probability p, and a result is flipped with η·p. The name of the model has the value of η, the bias."""
    most = max(1, bias)

    @noise
    def Biased(p: ℝ):
        requires(p <= 1 / 40)
        ensures(
            independent,
            local,
            each <= most * p,
            Pauli,
            implies(p == 0, ideal),
            gate1 == p,
            gate2 == p,
            reset == p,
            measure == bias * p,
            idle == p,
        )
        return {
            gate2: after(depolarize2(p)),
            gate1: after(depolarize(p)),
            reset: after(flip(p)),
            measure: flip_result(bias * p),
            idle: depolarize(p),
        }

    return Noise.of(replace(Biased.definition, name=f"Biased{bias}"))(p=p)


@code
def Patch(d: ℕ):
    # X checks on all four sides, for even d, and Z checks only inside. Each qubit is in two X checks, so the product of all X checks is 1.
    ensures(parameters(d**2, 0), weight <= 4, CSS)
    return [
        prod(
            X[d * i + j]
            for i in range(r - 1, r + 1)
            if 0 <= i <= d - 1
            for j in range(c - 1, c + 1)
            if 0 <= j <= d - 1
        )
        for r in range(d + 1)
        for c in range(d + 1)
        if (r + c) % 2 == 1
    ] + [
        prod(Z[d * i + j] for i in range(r - 1, r + 1) for j in range(c - 1, c + 1))
        for r in range(1, d)
        for c in range(1, d)
        if (r + c) % 2 == 0
    ]


@program
def Stability(a: ℕ, n: ℕ, k: ℕ):
    # n rounds of all checks of Patch(a). Each check has k ancillas: x and z, and for k = 2 also y and w, which get a copy. Row m of u has the results of the X
    # checks for the readout number m, and row m of v those of the Z checks. L is the sum of the results of all X checks in the last round, for the first ancilla.
    # After the first round the qubits wait for two time steps more. For k = 2 the ancillas are reset again in one of them, and b[0] is such an ancilla.
    q = qubits()
    x = qubits()
    y = qubits()
    z = qubits()
    w = qubits()
    b = qubits()
    sum = bits()
    u = bits()
    v = bits()
    d = bits(k * n - 1, a * (a + 2) // 2)
    e = bits(k * n + 1, a**2 // 2 - a + 1)
    for j in range(a**2):
        q[j] = zero()
    for t in range(n):
        if t > 0:
            tick()
        if t == 1:
            tick()
            if k == 2:
                b[0] = zero()
            tick()
        for r in range(a + 1):
            for c in range(a + 1):
                if (r + c) % 2 == 1:
                    x[r, c] = zero()
                if (r + c) % 2 == 1 and k == 2:
                    y[r, c] = zero()
        for r in range(1, a):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    z[r, c] = zero()
                if (r + c) % 2 == 0 and k == 2:
                    w[r, c] = zero()
        tick()
        for r in range(a + 1):
            for c in range(a + 1):
                if (r + c) % 2 == 1:
                    H(x[r, c])
                if (r + c) % 2 == 1 and k == 2:
                    H(y[r, c])
        tick()
        for r in range(a):
            for c in range(a):
                if (r + c) % 2 == 1:
                    CX(x[r, c], q[a * r + c])
        for r in range(1, a):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    CX(q[a * r + c], z[r, c])
        tick()
        for r in range(a):
            for c in range(1, a + 1):
                if (r + c) % 2 == 1:
                    CX(x[r, c], q[a * r + c - 1])
        for r in range(1, a):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    CX(q[a * (r - 1) + c], z[r, c])
        tick()
        for r in range(1, a + 1):
            for c in range(a):
                if (r + c) % 2 == 1:
                    CX(x[r, c], q[a * (r - 1) + c])
        for r in range(1, a):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    CX(q[a * r + c - 1], z[r, c])
        tick()
        for r in range(1, a + 1):
            for c in range(1, a + 1):
                if (r + c) % 2 == 1:
                    CX(x[r, c], q[a * (r - 1) + c - 1])
        for r in range(1, a):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    CX(q[a * (r - 1) + c - 1], z[r, c])
        tick()
        if k == 2:
            for r in range(a + 1):
                for c in range(a + 1):
                    if (r + c) % 2 == 1:
                        CX(y[r, c], x[r, c])
            for r in range(1, a):
                for c in range(1, a):
                    if (r + c) % 2 == 0:
                        CX(z[r, c], w[r, c])
            tick()
        for r in range(a + 1):
            for c in range(a + 1):
                if (r + c) % 2 == 1:
                    H(x[r, c])
                if (r + c) % 2 == 1 and k == 2:
                    H(y[r, c])
        tick()
        for r in range(a + 1):
            for c in range(a + 1):
                if (r + c) % 2 == 1:
                    u[k * t, ((a + 1) * r + c - 1) // 2] = measure(Z(x[r, c]))
                if (r + c) % 2 == 1 and k == 2:
                    u[k * t + 1, ((a + 1) * r + c - 1) // 2] = measure(Z(y[r, c]))
        for r in range(1, a):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    v[k * t, ((a - 1) * (r - 1) + c - 1) // 2] = measure(Z(z[r, c]))
                if (r + c) % 2 == 0 and k == 2:
                    v[k * t + 1, ((a - 1) * (r - 1) + c - 1) // 2] = measure(Z(w[r, c]))
    m = [measure(Z(q[j])) for j in range(a**2)]
    sum[0] = 0
    for i in range(a * (a + 2) // 2):
        sum[i + 1] = sum[i] ^ u[k * (n - 1), i]
    L = sum[a * (a + 2) // 2]
    for i in range(a * (a + 2) // 2):
        for t in range(k * n - 1):
            d[t, i] = u[t, i] ^ u[t + 1, i]
    for i in range(a**2 // 2 - a + 1):
        e[0, i] = v[0, i]
        for t in range(k * n - 1):
            e[t + 1, i] = v[t, i] ^ v[t + 1, i]
        e[k * n, i] = v[k * n - 1, i] ^ Patch(a).S[i + a * (a + 2) // 2](m)
    ensures(
        1 >> (-1) ** L,
        all(1 >> (-1) ** d[t, i] for t in range(k * n - 1) for i in range(a * (a + 2) // 2)),
        all(1 >> (-1) ** e[t, i] for t in range(k * n + 1) for i in range(a**2 // 2 - a + 1)),
    )
    return L, d, e


@program
def Memory(a: ℕ, n: ℕ, k: ℕ):
    # n rounds of all checks of Surface(a), with k ancillas for each check as above. The qubits begin in |0⟩ and are measured at the end, and L is the result of Z̄. The
    # results of the Z checks are in v, and those of the X checks in u. At the end the qubits are compared with the first ancilla.
    q = qubits()
    x = qubits()
    y = qubits()
    z = qubits()
    w = qubits()
    b = qubits()
    u = bits()
    v = bits()
    d = bits(k * n + 1, (a**2 - 1) // 2)
    e = bits(k * n - 1, (a**2 - 1) // 2)
    for j in range(a**2):
        q[j] = zero()
    for t in range(n):
        if t > 0:
            tick()
        if t == 1:
            tick()
            if k == 2:
                b[0] = zero()
            tick()
        for r in range(1, a):
            for c in range(a + 1):
                if (r + c) % 2 == 1:
                    x[r, c] = zero()
                if (r + c) % 2 == 1 and k == 2:
                    y[r, c] = zero()
        for r in range(a + 1):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    z[r, c] = zero()
                if (r + c) % 2 == 0 and k == 2:
                    w[r, c] = zero()
        tick()
        for r in range(1, a):
            for c in range(a + 1):
                if (r + c) % 2 == 1:
                    H(x[r, c])
                if (r + c) % 2 == 1 and k == 2:
                    H(y[r, c])
        tick()
        for r in range(1, a):
            for c in range(a):
                if (r + c) % 2 == 1:
                    CX(x[r, c], q[a * r + c])
        for r in range(a):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    CX(q[a * r + c], z[r, c])
        tick()
        for r in range(1, a):
            for c in range(a):
                if (r + c) % 2 == 1:
                    CX(x[r, c], q[a * (r - 1) + c])
        for r in range(a):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    CX(q[a * r + c - 1], z[r, c])
        tick()
        for r in range(1, a):
            for c in range(1, a + 1):
                if (r + c) % 2 == 1:
                    CX(x[r, c], q[a * r + c - 1])
        for r in range(1, a + 1):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    CX(q[a * (r - 1) + c], z[r, c])
        tick()
        for r in range(1, a):
            for c in range(1, a + 1):
                if (r + c) % 2 == 1:
                    CX(x[r, c], q[a * (r - 1) + c - 1])
        for r in range(1, a + 1):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    CX(q[a * (r - 1) + c - 1], z[r, c])
        tick()
        if k == 2:
            for r in range(1, a):
                for c in range(a + 1):
                    if (r + c) % 2 == 1:
                        CX(y[r, c], x[r, c])
            for r in range(a + 1):
                for c in range(1, a):
                    if (r + c) % 2 == 0:
                        CX(z[r, c], w[r, c])
            tick()
        for r in range(1, a):
            for c in range(a + 1):
                if (r + c) % 2 == 1:
                    H(x[r, c])
                if (r + c) % 2 == 1 and k == 2:
                    H(y[r, c])
        tick()
        for r in range(1, a):
            for c in range(a + 1):
                if (r + c) % 2 == 1:
                    u[k * t, ((a + 1) * (r - 1) + c - c % 2) // 2] = measure(Z(x[r, c]))
                if (r + c) % 2 == 1 and k == 2:
                    u[k * t + 1, ((a + 1) * (r - 1) + c - c % 2) // 2] = measure(Z(y[r, c]))
        for r in range(a + 1):
            for c in range(1, a):
                if (r + c) % 2 == 0:
                    v[k * t, ((a - 1) * r + c - 2 + c % 2) // 2] = measure(Z(z[r, c]))
                if (r + c) % 2 == 0 and k == 2:
                    v[k * t + 1, ((a - 1) * r + c - 2 + c % 2) // 2] = measure(Z(w[r, c]))
    m = [measure(Z(q[j])) for j in range(a**2)]
    L = Surface(a).Z̄(m)
    for i in range((a**2 - 1) // 2):
        d[0, i] = v[0, i]
        for t in range(k * n - 1):
            d[t + 1, i] = v[t, i] ^ v[t + 1, i]
            e[t, i] = u[t, i] ^ u[t + 1, i]
        d[k * n, i] = v[k * (n - 1), i] ^ Surface(a).S[i + (a**2 - 1) // 2](m)
    ensures(
        1 >> (-1) ** L,
        all(1 >> (-1) ** d[t, i] for t in range(k * n + 1) for i in range((a**2 - 1) // 2)),
        all(1 >> (-1) ** e[t, i] for t in range(k * n - 1) for i in range((a**2 - 1) // 2)),
    )
    return L, d, e


ENDS = {
    ("stability", 1, 4, 0.0014, 1): ("0.002767", "0.005109", 18, 100),
    ("stability", 2, 4, 0.0014, 1): ("0.001392", "0.004073", 0, 100),
    ("stability", 1, 4, 0.0014, 5): ("0.007519", "0.01411", 18, 100),
    ("stability", 2, 4, 0.0014, 10): ("0.00212", "0.008018", 16, 100),
    ("stability", 1, 4, 0.0014, 20): ("0.04326", "0.08851", 18, 100),
    ("stability", 2, 4, 0.0014, 20): ("0.004036", "0.01691", 16, 100),
    ("stability", 1, 4, 0.0014, 0): ("0.005896", "0.009991", 18, 100),
    ("stability", 2, 4, 0.0014, 0): ("0.00084", "0.003681", 20, 100),
    ("memory", 1, 5, 0.00095, 0): ("0.0004843", "0.001257", 0, 100),
    ("memory", 2, 5, 0.00095, 0): ("0.0001313", "0.0013115", 0, 28),
}
"""Both ends of the theorems, as the search finds them, by the labels of the published numbers: the experiment, the ancillas of each check, the size of the patch, p, and
how much noisier the results are than the gates. This is 0 for SI1000. The third number is the largest number of detectors in a region of the lower end, or 0 if it is from
pairs of sets of errors. The last number n says that the edges of a decoder may be 1/n heavier than a lightest set. For many detectors n has to be smaller, because Lean has
whole numbers as weights. There the search for the lower end takes smaller steps."""


def _theorem(experiment, ancillas, a, p, bias):
    low, high, most, within = ENDS[experiment, ancillas, a, p, bias]
    of, rate = Stability if experiment == "stability" else Memory, Fraction(str(p))
    return CertifiedProgram.at(
        f"{of.name}{a}{'One' if ancillas == 1 else 'Two'}{f'Biased{bias}' if bias else 'SI'}_{str(p).replace('.', '_')}",
        of(a, a, ancillas),
        biased(rate, bias) if bias else SI1000(p=rate),
        rate,
        delta=Fraction(1, within),
        ends=(low, high),
        most=most,
        closer=within < 100,
    )


THEOREMS = {labels: _theorem(*labels) for labels in ENDS}

SAYS = (
    "The paper decodes with PyMatching. Each theorem is about every decoder whose set of edges is at most 1/100 heavier than a lightest one"
    ", or 1/28 for the memory with two ancillas"
    ". Blossom is proved to be one. For PyMatching this is tested, not proved: for samples of patterns. The upper end adds up chains of errors. The lower end "
    "holds for every decoder that gets the same results: it is from pairs of sets of errors that look the same and differ in L, or it adds up what the best "
    "decoder loses in regions of the detectors. The checks of the other kind are measured, too, but no error of one place flips only them and L, so matching "
    "does not use them for L."
)
"""What a page says below the theorems."""

ABOUT = About(
    "2407.13826",
    lambda labels: Patch(labels[2]) if labels[0] == "stability" else Surface(labels[2]),
    THEOREMS,
    labels=("experiment", "ancillas", "d", "p", "bias"),
    what="{n} rates of stability experiments and memories with one or two ancillas for each check",
    says=SAYS,
    decoders="every one at most 1/100 from a lightest set, or 1/28 for the memory with two ancillas; for the paper's PyMatching this is tested, not proved",
)

if __name__ == "__main__":
    main(ABOUT)
