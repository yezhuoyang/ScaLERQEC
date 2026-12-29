"""Fast and parallelizable logical computation with homological product codes (Xu et al. 2024).

The paper has no simulation. Computed again: its table of four hypergraph product codes, and the gate
for which they were made. The base code of each is quasi-cyclic: its check matrix consists of l x l
circulants, and it encodes l bits. If the rows and the columns of the qubits are shifted within the
circulants, the l x l logical qubits are shifted in the same way.
"""

import numpy as np
from compare import Item, Ours, Study

from scalerqec import codes

# The size l of the circulants, and the base matrices. The number e is the circulant x^e, and the
# point is 0.
BASES = {
    "[[117,9,4]]": (3, "2 2 2 | 1 2 ."),
    "[[225,9,6]]": (3, "2 2 2 . | 2 . 2 2 | 2 2 1 2"),
    "[[400,16,8]]": (4, "3 3 . 3 | 3 2 3 2 | 3 3 2 ."),
    "[[625,25,9]]": (5, "4 . 4 3 | . 3 3 4 | 3 4 . 3"),
}


def checks(code):
    size, base = BASES[code]
    x, zero = np.roll(np.eye(size, dtype=int), 1, axis=1), np.zeros((size, size), int)
    rows = [
        [zero if e == "." else np.linalg.matrix_power(x, int(e)) for e in row.split()]
        for row in base.split("|")
    ]
    return np.block(rows)


def product(code):
    return codes.hypergraph_product(checks(code), checks(code))


def exactly(number):
    return Ours(number, number, number, "exact")


def logical_qubits(code):
    return exactly(product(code).k)


def distance(code):
    """Between the proven bound and the weight of the lightest logical operator that was found."""
    lower, upper = product(code).distance_bounds()
    return Ours(upper, lower, upper, "search")


def translations(code):
    """How many shifts by i rows and j columns keep all checks and move the logical qubit (a, b) to
    (a + i, b + j), modulo l.
    """
    size, h, quantum = BASES[code][0], checks(code), product(code)
    r, n = h.shape
    words = np.arange(2**n)[:, None] >> np.arange(n) & 1
    words = words[~(words @ h.T % 2).any(axis=1)]
    # one per logical bit
    generators = np.array(
        [w for unit in np.eye(size, dtype=int) for w in words if (w[:size] == unit).all()]
    )
    units = np.eye(n, dtype=int)[:size]
    # Z and X, on n x n qubits
    logicals = [
        np.einsum("ai,bj->abij", generators, units),
        np.einsum("ai,bj->abij", units, generators),
    ]

    def shifted(array, rows, columns):
        """The entry of row a + rows goes to row a, within each block of l, and the same for the
        columns.
        """
        a, b = (
            np.arange(length) // size * size + (np.arange(length) + by) % size
            for length, by in zip(array.shape, (rows, columns))
        )
        return array[a][:, b]

    grids = np.split(np.arange(quantum.n), [n * n])  # the numbers of the qubits, n x n and r x r
    good = 0
    for i in range(size):
        for j in range(size):
            moved = np.concatenate(
                [
                    shifted(grid.reshape(side, side), -i, -j).ravel()
                    for grid, side in zip(grids, (n, r))
                ]
            )
            kept = all(
                {*map(bytes, h[:, moved].astype(np.uint8))} == {*map(bytes, h.astype(np.uint8))}
                for h in (quantum.hx, quantum.hz)
            )
            right = all(
                (shifted(logical[a, b], -i, -j) == logical[(a + i) % size, (b + j) % size]).all()
                for logical in logicals
                for a in range(size)
                for b in range(size)
            )
            good += kept and right
    return exactly(good)


study = Study(
    paper="2407.18490",
    title="Fast and Parallelizable Logical Computation with Homological Product Codes",
    authors="Q. Xu, H. Zhou, G. Zheng, D. Bluvstein, J. P. Bonilla Ataides, M. D. Lukin, L. Jiang",
    journal="Phys. Rev. X 15, 021065 (2025)",
    drawn=("The code ⟦117, 9, 4⟧", lambda: product("[[117,9,4]]")),
    items=[
        Item("Number of logical qubits", measure=logical_qubits),
        Item("Distance", measure=distance),
        Item("Logical translations", measure=translations),
    ],
)
