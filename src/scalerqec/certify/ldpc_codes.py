"""Families of quantum LDPC codes from the literature, as check matrices for
:mod:`scalerqec.certify.codes`.

Every code here is a CSS code ``(HX, HZ)``. The tables give the parameters as the sources state
them; the tests compute the number of qubits and of logical qubits again, and the distances where a
search takes seconds. :data:`EVIDENCE` says for each code which part of its distance was proved by
our search and which part is quoted; ``python -m scalerqec.certify.ldpc_codes`` computes the
parameters again and prints both.

* **Lifted product codes** of a 3 x 5 matrix of monomials with its conjugate transpose
  (:data:`LIFTED`), from Q. Xu, J. P. Bonilla Ataides, C. A. Pattison, N. Raveendran, D. Bluvstein,
  J. Wurtz, B. Vasic, M. D. Lukin, L. Jiang, H. Zhou, "Constant-overhead fault-tolerant quantum
  computation with reconfigurable atom arrays", arXiv:2308.08648, Methods, equations (5) and (6).
  The construction is the one of P. Panteleev, G. Kalachev, "Quantum LDPC codes with almost linear
  minimum distance", arXiv:2012.04068. The source says of the distances 12, 16, 20, 24: they "are
  upper bounded by the classical code distances" of the lifted matrices, and "we believe these upper
  bounds are tight".
* **Hypergraph product codes** (J.-P. Tillich, G. Zemor, arXiv:0903.0566) of one classical code with
  itself: of random (3, 4)-regular codes without cycles of length four (:data:`REGULAR`), as in Xu
  et al. and in M. A. Tremblay, N. Delfosse, M. E. Beverland, arXiv:2109.14609, but with matrices
  that were drawn here, and of cyclic codes (:data:`CYCLIC`), where ``hgp1922`` is code C2 of
  Panteleev and Kalachev below. The distance of the product is the smaller one of the distances of
  the classical code and of its transposed code, which is a theorem.
* **Generalized bicycle codes** ``HX = [A, B]``, ``HZ = [B^T, A^T]`` with two circulants
  (:data:`BICYCLES`), and a **generalized hypergraph product codes** (:data:`GHP`): codes A1 to A6,
  B1 and B2 in appendix B of P. Panteleev, G. Kalachev, "Degenerate quantum LDPC codes with good
  finite length performance", Quantum 5, 585 (2021), arXiv:1904.02703.
* **Two-block group algebra codes** ``HX = [L(a), R(b)]`` with the left and the right regular
  representation of a group (:data:`GROUP_ALGEBRA`): tables I, II and III of H.-K. Lin, L. P.
  Pryadko, "Quantum two-block group algebra codes", Phys. Rev. A 109, 022407 (2024),
  arXiv:2306.16400.
* **Haah's cubic code** (:data:`CUBIC`), a code in three dimensions without string operators.
* **Bivariate bicycle codes** (``codes.BICYCLE`` and :data:`MORE_BICYCLE`): the two largest codes of
  table 3 of S. Bravyi, A. W. Cross, J. M. Gambetta, D. Maslov, P. Rall, T. J. Yoder, Nature 627,
  778 (2024), arXiv:2308.07915, in the format of ``codes.BICYCLE``.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from . import codes
from .codes import Code

Polynomial = tuple[int, ...]
"""A polynomial in the shift ``x`` with coefficients zero and one: the exponents of its monomials.
"""


class Stated(NamedTuple):
    """What a source says about a code: qubits, logical qubits, and limits for the distance from
    both sides.
    """

    n: int
    k: int
    least: int
    most: int


# --------------------------------------------------------------------------------------------------
# The tables
# --------------------------------------------------------------------------------------------------

LIFTED: dict[str, tuple[int, list[list[int]]]] = {
    "lp544": (16, [[0, 0, 0, 0, 0], [0, 2, 4, 7, 11], [0, 3, 10, 14, 15]]),
    "lp714": (21, [[0, 0, 0, 0, 0], [0, 4, 5, 7, 17], [0, 14, 18, 12, 11]]),
    "lp1020": (30, [[0, 0, 0, 0, 0], [0, 2, 14, 24, 25], [0, 16, 11, 14, 13]]),
    "lp1428": (42, [[0, 0, 0, 0, 0], [0, 6, 7, 9, 30], [0, 40, 15, 31, 35]]),
    "lp272": (8, [[0, 0, 0, 0, 0], [0, 2, 6, 4, 5], [0, 1, 6, 5, 7]]),
}
"""Xu et al., equations (5) and (6): the order of the shift, and the exponents of the monomials of
the matrix. ``lp272`` is not from the source: a small code of the same form with random exponents,
with the distance 6 for bit flips by the search; direct sampling can see its failures, so the draws
are compared with it.
"""

REGULAR: dict[str, str] = {
    # [20, 5, 8], seed 70 of `regular_code`
    "hgp625": "2 5 13 16, 4 7 12 14, 3 5 12 17, 1 6 11 19, 0 6 13 15, 0 8 14 17, 1 7 10 17, 3 7 11 16, 4 9 11 18, 0 "
    "5 10 19, 3 8 13 18, 1 9 14 16, 2 6 10 18, 4 8 15 19, 2 9 12 15",
    # [24, 6, 10], seed 11149 of `regular_code`
    "hgp900": "1 11 17 23, 3 8 13 22, 4 9 13 19, 1 9 18 22, 5 10 17 20, 5 8 15 23, 2 6 16 18, 3 7 12 21, 1 10 16 "
    "21, 3 11 15 16, 0 10 12 19, 5 6 12 22, 0 11 13 20, 4 6 15 21, 0 9 14 23, 2 8 14 20, 4 7 14 18, 2 7 "
    "17 19",
    # [28, 7, 10], seed 57 of `regular_code`
    "hgp1225": "6 11 20 21, 0 11 18 26, 3 13 19 24, 5 7 18 23, 2 7 20 25, 2 12 21 22, 4 12 14 23, 3 10 17 27, 4 7 17 "
    "26, 1 10 14 24, 4 11 16 27, 3 8 18 25, 6 10 19 25, 6 13 17 22, 0 8 15 27, 5 12 15 24, 1 13 15 21, 0 "
    "9 16 20, 1 9 19 26, 5 9 14 22, 2 8 16 23",
    # [32, 8, 10], seed 10 of `regular_code`
    "hgp1600": "5 15 21 26, 3 11 21 28, 2 10 16 24, 3 12 19 25, 1 14 16 30, 0 12 18 29, 6 15 17 24, 7 13 20 26, 5 8 "
    "19 29, 4 14 23 29, 3 15 22 31, 2 12 21 30, 4 13 17 25, 7 8 18 24, 6 14 20 25, 4 11 19 26, 7 9 23 30, "
    "1 8 17 31, 0 10 20 31, 1 13 23 27, 2 11 22 27, 5 9 18 27, 0 9 16 28, 6 10 22 28",
}
"""Classical codes with three checks for each bit and four bits in each check, without cycles of
length four and of full rank: the bits of each check. They were drawn here with
:func:`regular_code`; of 20000 seeds for each length these are the first ones with the largest
distance that was seen (8, 10, 10, 10 for 20, 24, 28, 32 bits).
"""

CYCLIC: dict[str, tuple[int, Polynomial]] = {
    "hgp98": (7, (0, 1, 3)),
    "hgp450": (15, (0, 1, 4)),
    "hgp1922": (31, (0, 2, 5)),
}
"""Cyclic codes by their length and their check polynomial. ``hgp1922`` is code C2 of Panteleev and
Kalachev, the others are the simplex codes of the lengths 7 and 15 in the same form.
"""

BICYCLES: dict[str, tuple[int, Polynomial, Polynomial]] = {
    "gb254": (127, (0, 15, 20, 28, 66), (0, 58, 59, 100, 121)),  # A1
    "gb126": (63, (0, 1, 14, 16, 22), (0, 3, 13, 20, 42)),  # A2
    "gb48": (24, (0, 2, 8, 15), (0, 2, 12, 17)),  # A3
    "gb46": (23, (0, 5, 8, 12), (0, 1, 5, 7)),  # A4
    "gb180": (90, (0, 28, 80, 89), (0, 2, 21, 25)),  # A5
    "gb900": (450, (0, 97, 372, 425), (0, 50, 265, 390)),  # A6
}
"""Panteleev and Kalachev, appendix B, part A: the size of the circulants, and the polynomials ``a``
and ``b``.
"""

GHP: dict[str, tuple[int, int, list[tuple[int, int]], Polynomial]] = {
    "ghp882": (63, 7, [(0, 27), (1, 54), (2, 0)], (0, 1, 6)),  # B1
    "ghp882b": (63, 7, [(0, 27), (1, 0), (2, 27), (3, 18), (4, 0)], (0, 1, 6)),  # B2
}
"""Panteleev and Kalachev, appendix B, part B: the order of the shift ``x``; the size of the matrix
``A``, which is a circulant of monomials, as pairs (how far the diagonal is shifted, exponent of
``x``): in B1 row ``i`` has ``x^27`` in column ``i``, ``x^54`` in column ``i - 1`` and ``1`` in
column ``i - 2``; and the polynomial ``b`` of ``B = b(x) I``.
"""

GROUPS: dict[str, tuple[str, int, int]] = {
    "C27": ("abelian", 1, 27),
    "C30": ("abelian", 1, 30),
    "C35": ("abelian", 1, 35),
    "C36": ("abelian", 1, 36),
    "C10xC2": ("abelian", 2, 10),
    "C14xC2": ("abelian", 2, 14),
    "D16": ("r by s", 2, 16),
    "C9:C4": ("r by s", 4, 9),
    "C12:C4": ("r by s", 4, 12),
    "C5:C8": ("s by r", 5, 8),
    "C3:C16": ("s by r", 3, 16),
    "C2x(C3:C8)": ("s by r", 6, 8),
}
"""Groups with two generators ``s`` and ``r``: a kind, and the orders of ``s`` and of ``r``. The
elements are ``s^i r^j``. ``abelian``: ``s r = r s``. ``r by s``: ``s^-1 r s = r^-1`` (the dihedral
groups, and the relation ``s^-1 r s r`` of the source). ``s by r``: ``r^-1 s r = s^-1`` (the
relation ``r^-1 s r s`` of the source).
"""

Word = tuple[int, int]
GROUP_ALGEBRA: dict[str, tuple[str, list[Word], list[Word]]] = {
    # table I, row weights 2 and 6
    "ga72a": ("C36", [(0, 0), (0, 28)], [(0, 0), (0, 9), (0, 18), (0, 12), (0, 29), (0, 14)]),
    # table I, row weights 4 and 4, abelian
    "ga54": ("C27", [(0, 0), (0, 1), (0, 3), (0, 7)], [(0, 0), (0, 1), (0, 12), (0, 19)]),
    "ga60": ("C30", [(0, 0), (0, 10), (0, 6), (0, 13)], [(0, 0), (0, 25), (0, 16), (0, 12)]),
    "ga70": ("C35", [(0, 0), (0, 15), (0, 16), (0, 18)], [(0, 0), (0, 1), (0, 24), (0, 27)]),
    "ga72b": ("C36", [(0, 0), (0, 9), (0, 28), (0, 31)], [(0, 0), (0, 1), (0, 21), (0, 34)]),
    "ga72c": ("C36", [(0, 0), (0, 9), (0, 28), (0, 13)], [(0, 0), (0, 1), (0, 3), (0, 22)]),
    # table I, row weights 4 and 4, not abelian
    "ga72d": ("C9:C4", [(0, 0), (1, 0), (0, 1), (1, 6)], [(0, 0), (2, 1), (2, 6), (0, 2)]),
    "ga80": ("C5:C8", [(0, 0), (0, 1), (1, 0), (3, 5)], [(0, 0), (0, 2), (1, 4), (3, 2)]),
    "ga96a": ("C3:C16", [(0, 0), (0, 1), (1, 0), (0, 14)], [(0, 0), (0, 2), (1, 4), (0, 11)]),
    "ga96b": ("C12:C4", [(0, 0), (1, 0), (0, 9), (1, 1)], [(0, 0), (2, 9), (0, 7), (0, 2)]),
    "ga96c": ("C2x(C3:C8)", [(0, 0), (0, 1), (3, 2), (2, 3)], [(0, 0), (0, 1), (4, 6), (5, 3)]),
    # table II (abelian, weights 2 and 6) and table III (dihedral, weights 2 and 6)
    "ga40": ("C10xC2", [(0, 0), (0, 1)], [(0, 0), (0, 5), (0, 6), (1, 6), (0, 7), (1, 3)]),
    "ga56": ("C14xC2", [(0, 0), (0, 1)], [(0, 0), (0, 7), (1, 8), (0, 2), (0, 3), (1, 11)]),
    "ga64": ("D16", [(0, 0), (0, 6)], [(0, 0), (1, 12), (1, 9), (0, 6), (1, 0), (1, 1)]),
}
"""Lin and Pryadko: the group, and the elements ``a`` and ``b`` of its algebra as lists of words
``(i, j)`` for ``s^i r^j``.
"""

CUBIC: dict[str, tuple[int, list[tuple[int, int, int]], list[tuple[int, int, int]]]] = {
    "haah1024": (
        8,
        [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
        [(0, 0, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1)],
    ),
}
"""Haah's cubic code (code 1 of J. Haah, Phys. Rev. A 83, 042330 (2011), arXiv:1101.1962) on a cube
with periodic boundaries: the length of the cube, and the polynomials ``A = 1 + x + y + z`` and
``B = 1 + xy + xz + yz`` as exponents of ``x, y, z``. Panteleev and Kalachev list the code of the
length 8 as ``[[1024, 30, d]]`` with ``13 <= d <= 32``.
"""

MORE_BICYCLE = {
    "bb360": (30, 6, [(9, 0), (0, 1), (0, 2)], [(0, 3), (25, 0), (26, 0)]),
    "bb756": (21, 18, [(3, 0), (0, 10), (0, 17)], [(0, 5), (3, 0), (19, 0)]),
}
"""Bravyi et al., table 3: ``A = x^9 + y + y^2``, ``B = y^3 + x^25 + x^26`` with ``x^30 = y^6 = 1``,
and ``A = x^3 + y^10 + y^17``, ``B = y^5 + x^3 + x^19`` with ``x^21 = y^18 = 1``.
"""

STATED: dict[str, Stated] = {
    "lp544": Stated(544, 80, 0, 12),
    "lp714": Stated(714, 100, 0, 16),
    "lp1020": Stated(1020, 136, 0, 20),
    "lp1428": Stated(1428, 184, 0, 24),
    "lp272": Stated(272, 48, 6, 6),
    "hgp625": Stated(625, 25, 8, 8),
    "hgp900": Stated(900, 36, 10, 10),
    "hgp1225": Stated(1225, 49, 10, 10),
    "hgp1600": Stated(1600, 64, 10, 10),
    "hgp98": Stated(98, 18, 4, 4),
    "hgp450": Stated(450, 32, 8, 8),
    "hgp1922": Stated(1922, 50, 16, 16),
    "gb254": Stated(254, 28, 14, 20),
    "gb126": Stated(126, 28, 8, 8),
    "gb48": Stated(48, 6, 8, 8),
    "gb46": Stated(46, 2, 9, 9),
    "gb180": Stated(180, 10, 15, 18),
    "gb900": Stated(900, 50, 15, 15),
    "ghp882": Stated(882, 24, 18, 24),
    "ghp882b": Stated(882, 48, 16, 16),
    "ga72a": Stated(72, 8, 9, 9),
    "ga54": Stated(54, 6, 9, 9),
    "ga60": Stated(60, 6, 10, 10),
    "ga70": Stated(70, 8, 10, 10),
    "ga72b": Stated(72, 8, 10, 10),
    "ga72c": Stated(72, 10, 9, 9),
    "ga72d": Stated(72, 8, 9, 9),
    "ga80": Stated(80, 8, 10, 10),
    "ga96a": Stated(96, 8, 12, 12),
    "ga96b": Stated(96, 10, 12, 12),
    "ga96c": Stated(96, 12, 10, 10),
    "ga40": Stated(40, 4, 8, 8),
    "ga56": Stated(56, 4, 10, 10),
    "ga64": Stated(64, 8, 8, 8),
    "haah1024": Stated(1024, 30, 13, 32),
    "bb72": Stated(72, 12, 6, 6),
    "bb90": Stated(90, 8, 10, 10),
    "bb108": Stated(108, 8, 10, 10),
    "bb144": Stated(144, 12, 12, 12),
    "bb288": Stated(288, 12, 18, 18),
    "bb360": Stated(360, 12, 0, 24),
    "bb756": Stated(756, 16, 0, 34),
}
"""The parameters as the sources give them. A lower limit of zero means that the source has an upper
bound only. The random regular codes and ``lp272`` are from here, not from a source.
"""


class Evidence(NamedTuple):
    """What is known here about a distance."""

    size: int
    """The size of the search of :mod:`scalerqec.certify.cluster` for logical operators; zero if
    there was none.
    """
    least: int
    """The distance is at least this number: the search found no smaller operator. If all logical
    operators have even sizes (:func:`only_even`), an odd number is rounded up.
    """
    operators: int
    """So many logical operators with ``least`` qubits were found, up to products with checks that
    they contain.
    """
    most: int
    """The distance is at most this number."""
    how: str
    """Where the upper bound is from: ``search``, ``information sets`` (:func:`light_logical`),
    ``draws`` (an operator that the sampler ran into, :data:`LIGHT`) or ``source`` (quoted, not
    computed again).
    """

    @property
    def proved(self) -> bool:
        """Whether the distance is known, with an operator of this size at hand."""
        return self.least == self.most and self.how != "source"


EVIDENCE: dict[str, Evidence] = {
    "lp272": Evidence(8, 6, 40, 6, "search"),
    "lp544": Evidence(12, 12, 320, 12, "search"),
    "lp714": Evidence(16, 16, 3885, 16, "search"),
    "lp1020": Evidence(14, 16, 0, 16, "draws"),
    "lp1428": Evidence(0, 0, 0, 24, "source"),
    "hgp98": Evidence(6, 4, 98, 4, "search"),
    "hgp450": Evidence(10, 8, 450, 8, "search"),
    "hgp625": Evidence(10, 8, 180, 8, "search"),
    "hgp900": Evidence(10, 10, 480, 10, "search"),
    "hgp1225": Evidence(10, 10, 504, 10, "search"),
    "hgp1600": Evidence(10, 10, 256, 10, "search"),
    "hgp1922": Evidence(18, 16, 1922, 16, "search"),
    "gb46": Evidence(10, 9, 368, 9, "search"),
    "gb48": Evidence(8, 8, 402, 8, "search"),
    "gb126": Evidence(10, 8, 63, 8, "search"),
    "gb180": Evidence(14, 15, 0, 18, "information sets"),
    "gb254": Evidence(14, 16, 0, 20, "source"),
    "gb900": Evidence(18, 15, 1500, 15, "search"),
    "ghp882": Evidence(18, 20, 0, 24, "source"),
    "ghp882b": Evidence(0, 0, 0, 16, "source"),
    "ga40": Evidence(8, 8, 640, 8, "search"),
    "ga54": Evidence(10, 9, 393, 9, "search"),
    "ga56": Evidence(10, 10, 1470, 10, "search"),
    "ga60": Evidence(10, 10, 1878, 10, "search"),
    "ga64": Evidence(8, 8, 344, 8, "search"),
    "ga70": Evidence(10, 10, 707, 10, "search"),
    "ga72a": Evidence(10, 9, 20, 9, "search"),
    "ga72b": Evidence(10, 10, 1188, 10, "search"),
    "ga72c": Evidence(10, 9, 124, 9, "search"),
    "ga72d": Evidence(10, 9, 176, 9, "search"),
    "ga80": Evidence(10, 10, 224, 10, "search"),
    "ga96a": Evidence(12, 12, 960, 12, "search"),
    "ga96b": Evidence(12, 12, 1276, 12, "search"),
    "ga96c": Evidence(10, 10, 192, 10, "search"),
    "haah1024": Evidence(16, 18, 0, 32, "source"),
    "bb288": Evidence(18, 18, 336, 18, "search"),
    "bb360": Evidence(18, 20, 0, 24, "information sets"),
    "bb756": Evidence(18, 20, 0, 34, "source"),
}
"""What the searches of this project found for bit flips (sets of qubits that violate no check of
type Z and flip a logical operator of type Z). For all codes but those in :data:`TWO_SIDED` the
phase flips are the same up to the order of the qubits (:func:`exchange`), so the distance of the
code is meant. For the codes in ``TWO_SIDED`` both types were searched, to the same size and with
the same number of operators. :func:`searched_distance` repeats a search; the largest ones have 1 to
5 million states and take up to 20 minutes and 3 GB.
"""

TWO_SIDED = ("ga64", "ga72d", "ga80", "ga96a", "ga96b", "ga96c")
"""The codes of groups that are not abelian."""

LIGHT: dict[str, tuple[int, ...]] = {
    "lp1020": (609, 650, 653, 669, 672, 675, 683, 702, 705, 713, 714, 715, 740, 743, 744, 745),
}
"""Logical operators for bit flips that no search of ours has reached: the qubits. The source of
``lp1020`` says that its distance is at most 20 and believes that this is tight; this operator has
16 qubits.
"""


# --------------------------------------------------------------------------------------------------
# Linear algebra
# --------------------------------------------------------------------------------------------------


def rank(matrix: np.ndarray) -> int:
    """The rank over the field with two elements."""
    return len(codes._reduce(matrix)[0])


def css(HX: np.ndarray, HZ: np.ndarray) -> Code:
    """The code with these check matrices, after a test that the checks commute."""
    HX, HZ = HX.astype(np.uint8) % 2, HZ.astype(np.uint8) % 2
    if (HX.astype(np.int64) @ HZ.T.astype(np.int64) % 2).any():
        raise ValueError("the checks of the two types do not commute")
    return Code(HX, HZ, codes.logical_operators(HX, HZ))


def dual(code: Code) -> Code:
    """The same code with the roles of the two types exchanged: its circuits are about phase flips
    of the original one.
    """
    return Code(code.HZ, code.HX, codes.logical_operators(code.HZ, code.HX))


def parameters(code: Code) -> tuple[int, int]:
    """The numbers of qubits and of logical qubits."""
    n = code.HX.shape[1]
    return n, n - rank(code.HX) - rank(code.HZ)


def kernel(H: np.ndarray) -> np.ndarray:
    """A basis of the words of the classical code with the check matrix ``H``."""
    reduced, lead = codes._reduce(H)
    n = H.shape[1]
    free = np.setdiff1d(np.arange(n), lead)
    out = np.zeros((len(free), n), dtype=np.uint8)
    out[np.arange(len(free)), free] = 1
    if len(lead):
        out[:, lead] = reduced[:, free].T
    return out


def classical_distance(H: np.ndarray, most: int = 24) -> int:
    """The least weight of a word of the classical code other than zero, by enumeration of all
    words; ``n + 1`` if there is none. The code may have at most ``2^most`` words.
    """
    basis = kernel(H)
    n = H.shape[1]
    if len(basis) == 0:
        return n + 1
    if len(basis) > most:
        raise ValueError(f"a code with 2^{len(basis)} words")
    words = np.zeros((1, n), dtype=np.uint8)
    for row in basis:
        words = np.vstack([words, words ^ row])
    return int(np.min(np.sum(words[1:], axis=1)))


# --------------------------------------------------------------------------------------------------
# Matrices of polynomials in a shift
# --------------------------------------------------------------------------------------------------


def lift(order: int, matrix: Sequence[Sequence[Polynomial]]) -> np.ndarray:
    """The binary matrix of a matrix of polynomials in ``x`` with ``x^order = 1``: a monomial
    ``x^e`` becomes the cyclic shift by ``e`` places, which has a one in row ``i`` and column
    ``i + e``.
    """
    rows, columns = len(matrix), len(matrix[0])
    out = np.zeros((rows * order, columns * order), dtype=np.uint8)
    i = np.arange(order)
    for r, row in enumerate(matrix):
        for c, entry in enumerate(row):
            for e in entry:
                out[r * order + i, c * order + (i + e) % order] ^= 1
    return out


def _times(order: int, p: Polynomial, q: Polynomial) -> Polynomial:
    """The product of two polynomials in the shift."""
    found: set[int] = set()
    for e in p:
        for f in q:
            found ^= {(e + f) % order}
    return tuple(sorted(found))


def _kron(
    order: int, A: Sequence[Sequence[Polynomial]], B: Sequence[Sequence[Polynomial]]
) -> list[list[Polynomial]]:
    """The Kronecker product of two matrices of polynomials."""
    return [[_times(order, x, y) for x in row for y in other] for row in A for other in B]


def _one(size: int) -> list[list[Polynomial]]:
    return [[(0,) if i == j else () for j in range(size)] for i in range(size)]


def _star(order: int, A: Sequence[Sequence[Polynomial]]) -> list[list[Polynomial]]:
    """The conjugate transpose: the lift of it is the transpose of the lift."""
    return [
        [tuple(sorted(-e % order for e in A[i][j])) for i in range(len(A))]
        for j in range(len(A[0]))
    ]


def lifted_product(order: int, exponents: Sequence[Sequence[int]]) -> Code:
    """The lifted product of a matrix ``B`` of monomials with its conjugate transpose ``B*``:
    ``HX = [B (x) 1, 1 (x) B*]`` and ``HZ = [1 (x) B, B* (x) 1]`` over the ring of the shift, and
    then the lift.

    For a matrix with ``r`` rows and ``c`` columns there are ``(c^2 + r^2) * order`` qubits and
    ``r * c * order`` checks of each type. Up to the order of the qubits this is equation (4) of Xu
    et al. with ``B_1 = B_2 = B``.
    """
    B: list[list[Polynomial]] = [[(e % order,) for e in row] for row in exponents]
    r, c = len(B), len(B[0])
    star = _star(order, B)
    HX = np.hstack(
        [lift(order, _kron(order, B, _one(c))), lift(order, _kron(order, _one(r), star))]
    )
    HZ = np.hstack(
        [lift(order, _kron(order, _one(c), B)), lift(order, _kron(order, star, _one(r)))]
    )
    return css(HX, HZ)


def hypergraph_product(H: np.ndarray) -> Code:
    """The hypergraph product of a classical code with itself: ``HX = [H (x) 1, 1 (x) H^T]``,
    ``HZ = [1 (x) H, H^T (x) 1]``.
    """
    checks, bits = H.shape
    one_bits, one_checks = np.eye(bits, dtype=np.uint8), np.eye(checks, dtype=np.uint8)
    HX = np.hstack([np.kron(H, one_bits), np.kron(one_checks, H.T)])
    HZ = np.hstack([np.kron(one_bits, H), np.kron(H.T, one_checks)])
    return css(HX, HZ)


def circulant(order: int, polynomial: Polynomial) -> np.ndarray:
    """The circulant matrix of a polynomial in the shift."""
    return lift(order, [[polynomial]])


def two_blocks(A: np.ndarray, B: np.ndarray) -> Code:
    """``HX = [A, B]`` and ``HZ = [B^T, A^T]`` for two square matrices that commute."""
    return css(np.hstack([A, B]), np.hstack([B.T, A.T]))


def generalized_bicycle(order: int, a: Polynomial, b: Polynomial) -> Code:
    """The generalized bicycle code of two polynomials."""
    return two_blocks(circulant(order, a), circulant(order, b))


def cubic(
    length: int, a: Sequence[tuple[int, int, int]], b: Sequence[tuple[int, int, int]]
) -> Code:
    """The code ``HX = [A, B]``, ``HZ = [B^T, A^T]`` of two polynomials in three shifts of a cube
    with periodic boundaries.
    """
    size = length**3
    site = np.arange(size)
    x, y, z = site // length**2, site // length % length, site % length

    def matrix(terms: Sequence[tuple[int, int, int]]) -> np.ndarray:
        out = np.zeros((size, size), dtype=np.uint8)
        for i, j, k in terms:
            out[
                site, (x + i) % length * length**2 + (y + j) % length * length + (z + k) % length
            ] ^= 1
        return out

    return two_blocks(matrix(a), matrix(b))


def generalized_product(order: int, matrix: Sequence[Sequence[Polynomial]], b: Polynomial) -> Code:
    """The generalized hypergraph product code ``HX = [A, b(x) 1]`` of Panteleev and Kalachev for a
    square matrix ``A`` of polynomials.
    """
    size = len(matrix)
    B = lift(order, [[b if i == j else () for j in range(size)] for i in range(size)])
    return two_blocks(lift(order, matrix), B)


def monomial_circulant(size: int, diagonals: Sequence[tuple[int, int]]) -> list[list[Polynomial]]:
    """The circulant matrix of monomials that has ``x^e`` in row ``i`` and column ``i - s`` for each
    pair ``(s, e)``.
    """
    matrix: list[list[Polynomial]] = [[() for _ in range(size)] for _ in range(size)]
    for i in range(size):
        for s, e in diagonals:
            matrix[i][(i - s) % size] = (e,)
    return matrix


# --------------------------------------------------------------------------------------------------
# Groups
# --------------------------------------------------------------------------------------------------


def group_product(name: str) -> tuple[int, Callable[[int, int], int], Callable[[Word], int]]:
    """A group of ``GROUPS``: its order, its product on the numbers of its elements, and the number
    of ``s^i r^j``.
    """
    kind, order_s, order_r = GROUPS[name]

    def number(word: Word) -> int:
        return word[0] % order_s * order_r + word[1] % order_r

    def times(x: int, y: int) -> int:
        (i, j), (k, m) = divmod(x, order_r), divmod(y, order_r)
        if kind == "abelian":
            return number((i + k, j + m))
        if kind == "r by s":  # r^j s^k = s^k r^(j or -j)
            return number((i + k, (j if k % 2 == 0 else -j) + m))
        if kind == "s by r":  # r^j s^k = s^(k or -k) r^j
            return number((i + (k if j % 2 == 0 else -k), j + m))
        raise KeyError(kind)

    return order_s * order_r, times, number


def is_group(name: str) -> bool:
    """Whether the product of a group of ``GROUPS`` is associative and has inverses, by trying all
    triples.
    """
    order, times, _ = group_product(name)
    table = np.array([[times(x, y) for y in range(order)] for x in range(order)])
    rows = all(sorted(row) == list(range(order)) for row in table.tolist())
    columns = all(sorted(column) == list(range(order)) for column in table.T.tolist())
    return rows and columns and bool((table[table] == table[:, table]).all())


def group_algebra(name: str, a: Sequence[Word], b: Sequence[Word]) -> Code:
    """The two-block group algebra code ``HX = [L(a), R(b)]``: ``L(g)`` has a one in row ``x`` and
    column ``g x``, and ``R(g)`` in row ``x`` and column ``x g``. The two commute because the
    product is associative.
    """
    order, times, number = group_product(name)
    A = np.zeros((order, order), dtype=np.uint8)
    B = np.zeros((order, order), dtype=np.uint8)
    for x in range(order):
        for g in a:
            A[x, times(number(g), x)] ^= 1
        for g in b:
            B[x, times(x, number(g))] ^= 1
    return two_blocks(A, B)


# --------------------------------------------------------------------------------------------------
# Random classical codes
# --------------------------------------------------------------------------------------------------


def regular_code(bits: int, checks: int, column: int, row: int, seed: int) -> np.ndarray | None:
    """A random matrix with ``column`` ones in each column and ``row`` in each row, in which no two
    rows share two columns (the graph has no cycle of length four). The bits choose their checks one
    after the other, at random among the checks that have room and share no bit with the checks that
    the bit already has. Nothing if some bit finds no check.
    """
    if bits * column != checks * row:
        raise ValueError("the numbers of ones do not agree")
    rng = np.random.default_rng(seed)
    H = np.zeros((checks, bits), dtype=np.uint8)
    for bit in range(bits):
        for _ in range(column):
            room = H.sum(1) < row
            mine = H[:, bit] == 1
            near = (H[:, H[mine].any(0)].any(1)) if mine.any() else np.zeros(checks, dtype=bool)
            free = np.flatnonzero(room & ~mine & ~near)
            if len(free) == 0:
                return None
            # prefer the checks with the fewest bits, which keeps the rows even
            size = np.sum(H[free], axis=1)
            fewest = free[size == np.min(size)]
            H[rng.choice(fewest), bit] = 1
    return H


def from_rows(rows: Sequence[Sequence[int]], bits: int) -> np.ndarray:
    """The check matrix with the given bits in each check."""
    H = np.zeros((len(rows), bits), dtype=np.uint8)
    for i, row in enumerate(rows):
        H[i, list(row)] = 1
    return H


# --------------------------------------------------------------------------------------------------
# All codes by name
# --------------------------------------------------------------------------------------------------


def register() -> None:
    """Add the bicycle codes of ``MORE_BICYCLE`` to ``codes.BICYCLE``, so that
    ``codes.circuit_level`` knows them.
    """
    codes.BICYCLE.update(MORE_BICYCLE)
    # upper bounds; only the numbers of rounds depend on them
    codes.DISTANCE.update({"bb360": 24, "bb756": 34})


def classical(name: str) -> np.ndarray:
    """The check matrix of the classical code behind a hypergraph product code."""
    if name in CYCLIC:
        return circulant(*CYCLIC[name])
    rows = [[int(x) for x in row.split()] for row in REGULAR[name].split(",")]
    return from_rows(rows, 4 * len(rows) // 3)


def names() -> list[str]:
    """All names that :func:`code` knows, apart from those of ``codes.BICYCLE``."""
    return [*LIFTED, *REGULAR, *CYCLIC, *BICYCLES, *GHP, *GROUP_ALGEBRA, *CUBIC, *MORE_BICYCLE]


def code(name: str) -> tuple[Code, list[tuple[int, int]] | None]:
    """The check matrices and logical operators of a code, and the positions of its checks if it is
    a bicycle code. The name with ``*`` at the end is the same code with the two types exchanged.
    """
    if name.endswith("*"):
        return dual(code(name[:-1])[0]), None
    register()
    if name in codes.BICYCLE:
        return codes.bicycle(name), codes.places(name)
    if name in LIFTED:
        return lifted_product(*LIFTED[name]), None
    if name in REGULAR or name in CYCLIC:
        return hypergraph_product(classical(name)), None
    if name in BICYCLES:
        return generalized_bicycle(*BICYCLES[name]), None
    if name in GHP:
        order, size, diagonals, b = GHP[name]
        return generalized_product(order, monomial_circulant(size, diagonals), b), None
    if name in GROUP_ALGEBRA:
        return group_algebra(*GROUP_ALGEBRA[name]), None
    if name in CUBIC:
        return cubic(*CUBIC[name]), None
    raise KeyError(name)


def exchange(name: str) -> np.ndarray | None:
    """An order of the qubits that turns the checks of type X into those of type Z: ``HX[:, order]``
    and ``HZ`` have the same rows. With it every result about bit flips is one about phase flips.
    Nothing for the codes in ``TWO_SIDED``.

    In a product of a matrix with its own transpose the two factors change places. In a code
    ``[A, B]`` over an abelian group each element goes to its inverse, and the two blocks change
    places.
    """

    def swapped(size: int, order: int) -> np.ndarray:
        i = np.arange(size * size * order).reshape(size, size, order)
        return i.transpose(1, 0, 2).ravel()

    def inverse(orders: Sequence[int]) -> np.ndarray:
        size = math.prod(orders)
        places = np.unravel_index(np.arange(size), orders)
        there = np.ravel_multi_index([-x % m for x, m in zip(places, orders)], orders)
        return np.concatenate([size + there, there])

    if name in TWO_SIDED:
        return None
    if name in LIFTED or name in REGULAR or name in CYCLIC:
        if name in LIFTED:
            order, exponents = LIFTED[name]
            rows, columns = len(exponents), len(exponents[0])
        else:
            order, (rows, columns) = 1, classical(name).shape
        return np.concatenate([swapped(columns, order), columns**2 * order + swapped(rows, order)])
    if name in BICYCLES:
        return inverse([BICYCLES[name][0]])
    if name in GHP:
        return inverse([GHP[name][1], GHP[name][0]])
    if name in GROUP_ALGEBRA:
        return inverse(GROUPS[GROUP_ALGEBRA[name][0]][1:])
    if name in CUBIC:
        return inverse([CUBIC[name][0]] * 3)
    register()
    return inverse(codes.BICYCLE[name][:2])


# --------------------------------------------------------------------------------------------------
# An upper bound for the distance that does not use the search
# --------------------------------------------------------------------------------------------------


def _pack(rows: np.ndarray) -> np.ndarray:
    return np.packbits(rows.astype(np.uint8), axis=1, bitorder="little")


def light_logical(code: Code, trials: int, seed: int = 0) -> tuple[int, np.ndarray]:
    """A logical operator of few qubits, found by random information sets: the least weight that was
    seen, and the operator.

    The operators in question are sets of bit flips that violate no check of type Z and flip a
    logical operator of type Z. Each trial orders the qubits at random, brings a basis of the kernel
    of ``HZ`` into reduced form for this order, and looks at its rows and at the sums of two of the
    lightest of them. The result is an upper bound for the distance of this type. It does not use
    the search of :mod:`scalerqec.certify.cluster`. If no trial saw such an operator, the result is
    the number of qubits plus one and the empty set.
    """
    rng = np.random.default_rng(seed)
    basis = kernel(code.HZ)
    n = basis.shape[1]
    logicals = code.logicals.astype(np.int64)
    best, word = n + 1, np.zeros(n, dtype=np.uint8)
    for _ in range(trials):
        order = rng.permutation(n)
        reduced, _ = codes._reduce(basis[:, order])
        rows = np.zeros_like(reduced)
        rows[:, order] = reduced
        basis = rows
        weights = rows.sum(1)
        # the rows that flip a logical operator of type Z
        flipping = (rows.astype(np.int64) @ logicals.T % 2).any(1)
        for i in np.flatnonzero(flipping & (weights < best)).tolist():
            if weights[i] < best:
                best, word = int(weights[i]), rows[i].copy()
        light = np.argsort(weights)[:48]
        for a in range(len(light)):
            sums = rows[light[a + 1 :]] ^ rows[light[a]]
            w = sums.sum(1)
            for j in np.flatnonzero(w < best).tolist():
                if (logicals @ sums[j] % 2).any() and w[j] < best:
                    best, word = int(w[j]), sums[j].copy()
    return best, word


def searched_distance(code: Code, size: int, limit: int = 10**6) -> tuple[int, int] | None:
    """What the search of :mod:`scalerqec.certify.cluster` says about the distance for bit flips:
    every set of bit flips that violates no check of type Z and flips a logical operator of type Z
    has at least so many qubits; and the number of such sets with exactly so many that do not fall
    into two of them, or zero if the search found none up to ``size`` (then the first number is
    ``size + 1``). Nothing if the search needs more than ``limit`` states. For phase flips use
    :func:`dual`.
    """
    from . import cluster

    graph = cluster.cluster_graph(codes.capacity(*code, 1e-3))
    forest = cluster.search(graph, cluster.symmetries(graph), size, limit)
    if forest is None:
        return None
    d = forest.distance
    return d, (forest.count(d) if d <= size else 0)


def only_even(code: Code) -> bool:
    """Whether bit flips that violate no check of type Z always hit an even number of qubits: the
    set of all qubits is then a product of checks of type Z. So a search that found no logical
    operator up to an even size proves two more.
    """
    everything = np.ones((1, code.HZ.shape[1]), dtype=np.uint8)
    return rank(np.vstack([code.HZ, everything])) == rank(code.HZ)


def is_logical(code: Code, qubits: Sequence[int]) -> bool:
    """Whether bit flips on these qubits violate no check of type Z and flip a logical operator of
    type Z.
    """
    word = np.zeros(code.HZ.shape[1], dtype=np.int64)
    word[list(qubits)] = 1
    return not (code.HZ.astype(np.int64) @ word % 2).any() and bool(
        (code.logicals.astype(np.int64) @ word % 2).any()
    )


# --------------------------------------------------------------------------------------------------
# The table of all codes
# --------------------------------------------------------------------------------------------------


def distance_text(name: str) -> str:
    """The distance of a code in words, with what is proved and what is quoted."""
    if name not in EVIDENCE:
        return f"{STATED[name].most} (quoted)"
    e = EVIDENCE[name]
    if e.proved:
        return f"{e.most} (proved: search, and an operator from the {e.how})"
    low = (
        f"at least {e.least} (proved: search up to {e.size})"
        if e.size
        else "no lower bound of ours"
    )
    return f"{low}, at most {e.most} ({'quoted' if e.how == 'source' else 'proved: ' + e.how})"


def main(arguments: Sequence[str] | None = None) -> int:
    """Compute the parameters of the codes again and print a table. The result is the number of
    codes that disagree.
    """
    parser = argparse.ArgumentParser(
        prog="python -m scalerqec.certify.families", description=main.__doc__
    )
    parser.add_argument("names", nargs="*", help="codes (all by default)")
    parser.add_argument(
        "--states",
        type=int,
        default=0,
        help="also repeat the searches that need at most so many states",
    )
    given = parser.parse_args(arguments)
    wrong = 0
    for name in given.names or STATED:
        found, _ = code(name)
        n, k = parameters(found)
        fine = (n, k) == STATED[name][:2] and not (found.HX.astype(np.int64) @ found.HZ.T % 2).any()
        weight = max(int(found.HX.sum(1).max()), int(found.HZ.sum(1).max()))
        text = f"{name:9} [[{n}, {k}]] checks of weight {weight}, distance {distance_text(name)}"
        e = EVIDENCE.get(name)
        if e and e.size and given.states:
            again = searched_distance(found, e.size, given.states)
            if again is None:
                text += "; search not repeated"
            else:
                same = (
                    again == (e.least, e.operators)
                    if e.operators
                    else again[0] in (e.least, e.least - 1) and again[1] == 0
                )
                fine &= same
                text += "; search repeated: " + ("the same" if same else f"{again}, DIFFERENT")
        if not fine:
            wrong += 1
        print(text + ("" if fine else "  WRONG"), flush=True)
    return wrong


if __name__ == "__main__":
    raise SystemExit(main())
