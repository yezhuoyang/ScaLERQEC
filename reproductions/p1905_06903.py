"""Magic state distillation with perfect logical gates (Litinski 2019, arXiv:1905.06903), as Python functions with a specification."""

from fractions import Fraction

from about import About, main

from scalerqec.claims.schemes.kept_exactly import KeptExactly
from scalerqec.logicalq import *

HERE = Fraction(1, 10000)
"""The paper has its numbers for this p."""


@code
def Fifteen():
    # One qubit for each rotation of figure 4 ("15-to-1"), in its order. S[i] is on the rotations that act on qubit i + 2 of the figure, and X̄ on those that act on its qubit 1.
    ensures(
        parameters(15, 1, 3),
        X̄ == prod(X[i] for i in range(5, 12)),
        Z̄ == Z[4] * Z[10] * Z[13],
        CSS,
    )
    return [
        X[0] * X[4] * X[5] * X[6] * X[9] * X[11] * X[13] * X[14],
        X[1] * X[4] * X[5] * X[7] * X[10] * X[11] * X[12] * X[14],
        X[2] * X[4] * X[6] * X[7] * X[8] * X[11] * X[12] * X[13],
        X[3] * X[8] * X[9] * X[10] * X[11] * X[12] * X[13] * X[14],
        Z[0] * Z[1] * Z[2] * Z[4],
        Z[0] * Z[1] * Z[3] * Z[14],
        Z[0] * Z[1] * Z[6] * Z[7],
        Z[0] * Z[1] * Z[8] * Z[11],
        Z[0] * Z[1] * Z[9] * Z[10],
        Z[0] * Z[1] * Z[12] * Z[13],
        Z[0] * Z[2] * Z[3] * Z[13],
        Z[0] * Z[2] * Z[5] * Z[7],
        Z[0] * Z[2] * Z[8] * Z[9],
        Z[0] * Z[3] * Z[5] * Z[10],
    ]


@program
def Distill15(q: Fifteen):
    d = bits(4)
    for i in range(4):
        d[i] = measure(S[i](q))
    ensures(X̄(q) >> X̄(q), Z̄(q) >> Z̄(q), all(S[i](q) >> (-1) ** d[i] for i in range(4)))
    return q, d


@noise
def Rotations(p: ℝ):
    requires(p <= 1)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {Z: p}, joint: nothing}


@noise
def Paulis(p: ℝ):
    requires(p <= 1)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {X: p / 3, Y: p / 3, Z: p / 3}, joint: nothing}


@code
def Twenty():
    # One qubit for each rotation of figure 7 ("20-to-4"), in its order. S[i] is on the rotations that act on qubit i + 5 of the figure, and X̄[i] on those that act on its qubit i + 1.
    ensures(
        parameters(20, 4, 2),
        X̄
        == [
            X[4] * X[5] * X[6] * X[8] * X[10] * X[12] * X[14],
            X[7] * X[8] * X[9] * X[10] * X[11] * X[12] * X[14],
            X[8] * X[10] * X[12] * X[13] * X[14] * X[15] * X[16],
            X[8] * X[10] * X[12] * X[14] * X[17] * X[18] * X[19],
        ],
        Z̄ == [Z[0] * Z[1] * Z[4], Z[0] * Z[1] * Z[7], Z[0] * Z[1] * Z[13], Z[0] * Z[1] * Z[17]],
        CSS,
    )
    return [
        X[0] * X[3] * X[4] * X[6] * X[7] * X[9] * X[10] * X[12] * X[13] * X[15] * X[17] * X[18],
        X[1] * X[3] * X[4] * X[5] * X[7] * X[8] * X[11] * X[12] * X[13] * X[16] * X[17] * X[19],
        X[2] * X[3] * X[5] * X[6] * X[9] * X[11] * X[12] * X[14] * X[15] * X[16] * X[18] * X[19],
        Z[0] * Z[1] * Z[2] * Z[3],
        Z[0] * Z[1] * Z[5] * Z[6],
        Z[0] * Z[1] * Z[8] * Z[10],
        Z[0] * Z[1] * Z[9] * Z[11],
        Z[0] * Z[1] * Z[12] * Z[14],
        Z[0] * Z[1] * Z[15] * Z[16],
        Z[0] * Z[1] * Z[18] * Z[19],
        Z[0] * Z[2] * Z[4] * Z[5],
        Z[0] * Z[2] * Z[7] * Z[11],
        Z[0] * Z[2] * Z[8] * Z[12],
        Z[0] * Z[2] * Z[13] * Z[16],
        Z[0] * Z[2] * Z[17] * Z[19],
        Z[0] * Z[4] * Z[7] * Z[8] * Z[15] * Z[19],
    ]


@program
def Distill20(q: Twenty):
    d = bits(3)
    for i in range(3):
        d[i] = measure(S[i](q))
    ensures(
        all(X̄[i](q) >> X̄[i](q) for i in range(4)),
        all(Z̄[i](q) >> Z̄[i](q) for i in range(4)),
        all(S[i](q) >> (-1) ** d[i] for i in range(3)),
    )
    return q, d


FIGURE_4 = (
    *("2", "3", "4", "5", "234", "123", "124", "134", "145", "125", "135", "12345", "345"),
    *("245", "235"),
)
"""The rotations of the 15-to-1 circuit, each by the numbers of its qubits. All of them are π/8 rotations."""
FIGURE_7 = (
    *("−5", "−6", "−7", "−567", "156", "167", "157", "256", "12346", "257", "12345", "267"),
    *("1234567", "356", "12347", "357", "367", "456", "457", "467"),
)
"""The same for the 20-to-4 circuit. The first four have the angle −π/8."""

FIFTEEN = KeptExactly(
    "Fifteen_to_one",
    Distill15,
    Rotations,
    kept="(1 + 15 * (1 - 2 * p) ^ 8) / 16",
    rate="(1 - 15 * (1 - 2 * p) ^ 7 + 15 * (1 - 2 * p) ^ 8 - (1 - 2 * p) ^ 15) / (2 * (1 + 15 * (1 - 2 * p) ^ 8))",
    p=HERE,
    figure=FIGURE_4,
)
FIFTEEN_XYZ = KeptExactly(
    "Fifteen_to_one_XYZ",
    Distill15,
    Paulis,
    kept="(1 + 15 * (1 - 4 * p / 3) ^ 8) / 16",
    rate="(1 - 15 * (1 - 4 * p / 3) ^ 7 + 15 * (1 - 4 * p / 3) ^ 8 - (1 - 4 * p / 3) ^ 15) / (2 * (1 + 15 * (1 - 4 * p / 3) ^ 8))",
    p=HERE,
    letters="XYZ",
    parts=3,
    figure=FIGURE_4,
    errors="pauliErrors",
)
TWENTY = KeptExactly(
    "Twenty_to_four",
    Distill20,
    Rotations,
    kept="(1 + (1 - 2 * p) ^ 8 + 6 * (1 - 2 * p) ^ 12) / 8",
    rate="(15 - 6 * (1 - 2 * p) ^ 6 - 8 * (1 - 2 * p) ^ 7 + 9 * (1 - 2 * p) ^ 8 - 24 * (1 - 2 * p) ^ 9 - 36 * (1 - 2 * p) ^ 10 - 24 * (1 - 2 * p) ^ 11"
    " + 89 * (1 - 2 * p) ^ 12 - 8 * (1 - 2 * p) ^ 13 - 6 * (1 - 2 * p) ^ 14 - (1 - 2 * p) ^ 20) / (16 * (1 + (1 - 2 * p) ^ 8 + 6 * (1 - 2 * p) ^ 12))",
    p=HERE,
    each=4,
    figure=FIGURE_7,
)

THEOREMS = {
    (0.0001, "15-to-1", "Z"): FIFTEEN,
    (0.0001, "15-to-1", "X, Y, Z"): FIFTEEN_XYZ,
    (0.0001, "20-to-4", "Z"): TWENTY,
}
"""By the labels ``p``, ``protocol`` and ``error`` of the published numbers."""


def code(labels: tuple[float, str, str]) -> Code:
    """The code of a theorem."""
    return {"15-to-1": Fifteen, "20-to-4": Twenty}[labels[1]]


ABOUT = About(
    "1905.06903",
    code,
    THEOREMS,
    labels=("p", "protocol", "error"),
    what="all {n} output errors with perfect logical gates",
    says="No decoder: only the shots with d = 0 count. The equations hold for 0 ≤ p ≤ 1, and each published number is their value at p = 10⁻⁴, rounded. The "
    "noise is that of the paper: after each π/8 rotation a Pauli error with probability p. LogicalQ has no T gates, so the program has a qubit for each "
    "rotation. Each file also has the paper's own definition with density matrices, and the proof that its output error is the rate in the assertion.",
    decoders="none: only the shots with d = 0 count",
    each=True,
)

if __name__ == "__main__":
    main(ABOUT)
