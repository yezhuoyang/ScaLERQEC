"""A worked example: the recursion behind SymbolicLERcalc, with SymPy, for a circuit with four fault
sites.

.. code-block:: text

    R 0 1
    CX 0 1                         # site 0 on qubit 0, site 1 on qubit 1
    M 0 1                          # site 2 on qubit 0, site 3 on qubit 1
    DETECTOR rec[-2]               # D0
    OBSERVABLE_INCLUDE(0) rec[-1]  # O0

Just before its gate or measurement, every site has an X, a Y or a Z error with probability p / 3
each. An X or a Y error flips both results at site 0, the first one at site 2 and the second one at
sites 1 and 3. A Z error flips nothing.

Let ``table[w][v]`` be the probability that exactly w sites have an error and that these errors flip
the outputs v = 2 D0 + O0. One more site changes it like this::

    table[w][v]  <-  (1 - p) table[w][v]  +  p / 3 * sum over X, Y, Z of table[w - 1][v ^ flips]

A decoder that never corrects anything fails for the patterns 1 and 3, which contain O0:

>>> from scalerqec.Symbolic import symbolic
>>> symbolic.calculate_LER([1, 3])
32*p**3/27 - 8*p**2/3 + 2*p

:mod:`~scalerqec.Symbolic.symbolicNaive` finds the same by going through all 256 combinations of
errors.
"""

from sympy import Expr, Integer, expand, symbols

p = symbols("p")

FLIPS = [(0b11, 0b11, 0), (0b01, 0b01, 0), (0b10, 0b10, 0), (0b01, 0b01, 0)]
"""What an X, a Y and a Z error flip, for every site."""


def fill_table() -> list[list[Expr]]:
    """The table after all four sites: ``table[w][v]`` for w = 0 ... 4 and v = 0 ... 3."""
    table = [[Integer(w == v == 0) for v in range(4)] for w in range(5)]
    for flips in FLIPS:
        table = [
            [
                expand(
                    (1 - p) * table[w][v]
                    + (p / 3 * sum(table[w - 1][v ^ f] for f in flips) if w else 0)
                )
                for v in range(4)
            ]
            for w in range(5)
        ]
    return table


def calculate_LER(failing: list[int]) -> Expr:
    """The logical error rate of a decoder that fails for the given patterns v."""
    return expand(sum(row[v] for row in fill_table() for v in failing))


if __name__ == "__main__":
    print(calculate_LER([1, 3]))
