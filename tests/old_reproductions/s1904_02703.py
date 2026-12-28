"""The circuits of 1904.02703 as they were written before there was a language. The tests compare the new ones with them."""

import numpy as np

from scalerqec import codes


def generalized_bicycle(l, a, b):
    """The polynomials are given by their exponents."""
    (x,) = codes.cyclic(l).generators
    a, b = (sum((x**k for k in exponents[1:]), x ** exponents[0]) for exponents in (a, b))
    return codes.two_block_code(a, b)


def generalized_product(row):
    """A 7 x 7 matrix, whose rows are the shifts of the first one, times 1 + x + x^6.

    The entries are exponents; None is 0.
    """
    (x,) = codes.cyclic(63).generators
    matrix = [
        [0 if row[(j - i) % 7] is None else x ** row[(j - i) % 7] for j in range(7)]
        for i in range(7)
    ]
    return codes.lifted_product(matrix, [[1 + x + x**6]])


def haah_code(l):
    x, y, z = codes.direct_product(codes.cyclic(l), codes.cyclic(l), codes.cyclic(l)).generators
    return codes.two_block_code(1 + x + y + z, 1 + x * y + y * z + x * z)


def product_of_cyclic_code(l, exponents):
    h = sum(np.roll(np.eye(l, dtype=int), k, axis=1) for k in exponents)
    return codes.hypergraph_product(h, h)


CODES = {
    "A1 [[254,28]]": lambda: generalized_bicycle(127, (0, 15, 20, 28, 66), (0, 58, 59, 100, 121)),
    "A2 [[126,28,8]]": lambda: generalized_bicycle(63, (0, 1, 14, 16, 22), (0, 3, 13, 20, 42)),
    "A5 [[180,10]]": lambda: generalized_bicycle(90, (0, 28, 80, 89), (0, 2, 21, 25)),
    "A6 [[900,50,15]]": lambda: generalized_bicycle(450, (0, 97, 372, 425), (0, 50, 265, 390)),
    "B1 [[882,24]]": lambda: generalized_product((27, None, None, None, None, 0, 54)),
    "B2 [[882,48,16]]": lambda: generalized_product((27, None, None, 0, 18, 27, 0)),
    "C2 [[1922,50,16]]": lambda: product_of_cyclic_code(31, (0, 2, 5)),
    "D [[1024,30]]": lambda: haah_code(8),
}


def depolarized(code, p):
    """The last observable is never flipped. The decoder uses it to say that it has no answer."""
    circuit = CODES[code]().code_capacity(f"DEPOLARIZE1({p})", basis="XZ")
    circuit.append("OBSERVABLE_INCLUDE", [], circuit.num_observables)
    return circuit
