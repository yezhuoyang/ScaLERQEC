"""The circuits of 2005.07016 as they were written before there was a language. The tests compare the new ones with them."""

import numpy as np

from scalerqec import codes
from scalerqec.QEC import hypergraph_product

RANDOM = {
    "[[400,16,6]]": "0 1 4 5|2 6 7 12|3 4 6 13|5 8 9 15|1 7 8 11|8 12 13 14|0 7 13 15|3 5 10 12|2 "
    "3 11 15|4 9 10 11|1 6 10 14|0 2 9 14",
    "[[625,25,8]]": "3 4 17 19|1 6 14 19|5 9 15 16|2 6 13 16|8 9 11 18|4 10 14 15|7 9 12 17|1 2 3 "
    "12|"
    "5 8 12 14|7 10 11 16|3 5 7 18|0 11 13 19|0 4 6 18|0 2 8 15|1 10 13 17",
    "[[900,36,10]]": "1 14 15 18|6 7 15 22|3 8 19 23|2 11 13 23|9 11 16 19|5 8 17 22|0 1 7 16|5 12 "
    "13 14|0 10 18 23|"
    "4 16 21 22|1 4 6 11|3 7 14 17|8 10 20 21|0 4 19 20|2 5 6 10|9 13 18 21|2 12 15 17|3 9 12 20",
}


def random_code(name):
    supports = [list(map(int, check.split())) for check in RANDOM[name].split("|")]
    h = np.zeros((len(supports), 1 + max(map(max, supports))), int)
    for row, bits in zip(h, supports):
        row[bits] = 1
    return hypergraph_product(h, h)


def semi_topological_code(g):
    """The product of the code with two checks on three bits.

    On each of its six edges are g more bits and g more checks.
    """
    h = np.zeros((2 + 6 * g, 3 + 6 * g), int)
    for edge, (check, bit) in enumerate((c, b) for c in range(2) for b in range(3)):
        for k in range(g):
            new = edge * g + k
            h[2 + new, [bit, 3 + new]] = 1
            bit = 3 + new
        h[check, bit] = 1
    return hypergraph_product(h, h)


def x_errors(code, p):
    """The code: a distance of the toric code, a name in RANDOM, or the g of a semi-topological
    code, such as "g=2".
    """
    if isinstance(code, int):
        matrices = codes.toric_code(code)
    else:
        matrices = (
            random_code(code)
            if code in RANDOM
            else semi_topological_code(int(code.removeprefix("g=")))
        )
    return matrices.code_capacity(f"X_ERROR({p})", basis="Z")


def x_errors_and_flag(code, p):
    """One more observable that no error flips. OnlyBP flips it to say that it has no answer."""
    circuit = x_errors(code, p)
    circuit.append("OBSERVABLE_INCLUDE", [], circuit.num_observables)
    return circuit
