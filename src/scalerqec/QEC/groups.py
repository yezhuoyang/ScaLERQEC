"""Finite groups, and sums of their elements modulo 2: the alphabet of lifted product codes.

::

    G = cyclic(12)
    x, = G.generators
    a = 1 + x + x**3                             # a polynomial with x**12 = 1

    G = semidirect(cyclic(9, "c"), cyclic(12, "y"), 5)       # y c y^-1 = c^5
    c, y = G.generators
    b = G("c^8 + y^7") + c**2 * y                # the same in letters and in symbols

The elements of a group have the numbers 0, 1, ..., and 0 is the identity. A sum of elements is an
element of the group algebra GF(2)[G]: sums are added modulo 2, so equal terms cancel, and
multiplied term by term.

**Matrices.** Two kinds of permutation matrices represent a group element g, and `Sum.left` and
`Sum.right` extend them to sums::

    left(g):  column h has its 1 in row g h            right(g): column h has its 1 in row h g^-1

Every left matrix commutes with every right matrix, because (g h) k = g (h k). This is all that
makes the checks of a lifted product code commute, also if the group itself does not commute. The
theorem is proved in verified/prob/ScalerProb/Families.lean.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import cached_property
from itertools import product
from math import prod
from numbers import Integral
from typing import Any

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[Any]
MOST = 6000  # elements: the table of the products has the square of this number of entries


class Group:
    """A finite group, given by its multiplication table.

    Args:
        table: The element ``table[g][h]`` is the number of the product g h. Element 0 is the
            identity.
        generators: Names for some of the elements, for example ``{"x": 1}``. They must generate the
            group.

    Raises:
        ValueError: If the table is not that of a group, or if the generators do not generate it.
        TypeError: If the generators are not a dictionary of names and element numbers.
    """

    def __init__(self, table: Any, generators: dict[str, int]) -> None:
        try:
            table = np.asarray(table)
        except ValueError:  # rows of different lengths
            table = np.zeros(0)
        n = table.shape[0] if table.ndim else 0
        if table.shape != (n, n) or n == 0 or table.dtype.kind not in "iu":
            raise ValueError("the multiplication table must be a square matrix of element numbers")
        if not isinstance(generators, dict):
            raise TypeError(
                f'the generators must be a dictionary such as {{"x": 1}}, not {generators!r}'
            )
        everything = np.arange(n)
        if not all((np.sort(t, axis=1) == everything).all() for t in (table, table.T)):
            raise ValueError(
                "every element must appear exactly once in every row and column of the "
                "multiplication table"
            )
        if (table[0] != everything).any() or (table[:, 0] != everything).any():
            raise ValueError("element 0 must be the identity")
        for name, g in generators.items():
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z]\d*", name):
                raise ValueError(
                    "the name of a generator is a letter, or a letter and a number, such as x or "
                    f"f2, not {name!r}"
                )
            if not isinstance(g, Integral) or not 0 <= g < n:
                raise ValueError(f"the generator {name} must be an element 0 to {n - 1}, not {g!r}")
        self.table = table.astype(np.int64)
        self.table.flags.writeable = False
        self.inverse = np.argmin(self.table, axis=1)  # where the row has its 0
        self.names = {name: int(g) for name, g in generators.items()}
        if len(self.words) < n:
            raise ValueError(
                f"the generators {', '.join(self.names) or '(none)'} generate only "
                f"{len(self.words)} of {n} elements"
            )
        # (h g) k = h (g k) for all h and k. If this holds for g and g', it holds for g g'. So it is
        # enough to test it for the generators (Light's test).
        for g in self.names.values():
            if (table[table[:, g]] != table[:, table[g]]).any():
                raise ValueError("this multiplication is not associative")

    @property
    def order(self) -> int:
        """The number of elements."""
        return len(self.table)

    @property
    def is_abelian(self) -> bool:
        """Whether all elements commute."""
        return bool((self.table == self.table.T).all())

    @property
    def one(self) -> Sum:
        """The identity."""
        return Sum(self, (0,))

    @property
    def generators(self) -> tuple[Sum, ...]:
        """The generators, in the order of their names in `names`."""
        return tuple(Sum(self, (g,)) for g in self.names.values())

    @cached_property
    def words(self) -> dict[int, tuple[str, ...]]:
        """Every element as a product of powers of generators, with as few powers as possible."""
        words: dict[int, tuple[str, ...]] = {0: ()}
        found = [0]
        for g in found:
            for name, h in self.names.items():
                power: tuple[str, ...] = (name,)
                gh = int(self.table[g, h])
                while gh != g:
                    if gh not in words:
                        words[gh] = words[g] + power
                        found.append(gh)
                    power, gh = (*power, name), int(self.table[gh, h])
        return words

    def element(self, number: int) -> Sum:
        """The element with this number."""
        if not isinstance(number, Integral) or not 0 <= number < self.order:
            raise ValueError(f"the elements have the numbers 0 to {self.order - 1}, not {number!r}")
        return Sum(self, (int(number),))

    def __call__(self, text: Any) -> Sum:
        """Read a sum such as ``"1 + x^3 y + y^-1"``; a list of numbers is the sum of these
        elements.
        """
        if isinstance(text, Sum):
            if text.group is not self:
                raise ValueError("this sum belongs to another group")
            return text
        if isinstance(text, Integral):
            if text not in (0, 1):
                raise ValueError(
                    f"0 and 1 are the only numbers in the algebra, not {text!r}; element(i) has "
                    "the number i"
                )
            return self.one if text else Sum(self, ())
        if not isinstance(text, (str, Iterable)):
            raise TypeError(f"write a sum of group elements such as '1 + x^3', not {text!r}")
        if not isinstance(text, str):
            return sum((self.element(g) for g in text), Sum(self, ()))
        total = Sum(self, ())
        for term in text.replace("*", " ").split("+"):
            letters = term.replace(" ", "")
            if letters == "0":
                continue
            power = rf"({'|'.join(sorted(self.names, key=len, reverse=True))})(?:\^(-?\d+))?"
            if letters != "1" and not re.fullmatch(f"(?:{power})+", letters):
                raise ValueError(
                    f"cannot read the term {term.strip()!r}: write sums such as 1 + x^3 with the "
                    f"generators {', '.join(self.names)}"
                )
            value = self.one
            for name, exponent in re.findall(power, letters) if letters != "1" else ():
                value = value * Sum(self, (self.names[name],)) ** int(exponent or 1)
            total = total + value
        return total

    def __repr__(self) -> str:
        return f"<group of order {self.order} with the generators {', '.join(self.names)}>"

    def __reduce__(self):
        return Group, (np.asarray(self.table), self.names)


class Sum:
    """A sum of group elements modulo 2. Made by a `Group`, not directly."""

    __slots__ = ("group", "terms")

    def __init__(self, group: Group, terms: Iterable[int]) -> None:
        self.group = group
        self.terms = tuple(sorted(terms))  # the numbers of the elements, each once

    def _other(self, other: Any) -> Sum | None:
        if isinstance(other, Sum) and other.group is not self.group:
            raise ValueError("these sums belong to different groups")
        return (
            other
            if isinstance(other, Sum)
            else self.group(other)
            if isinstance(other, Integral)
            else None
        )

    def __add__(self, other: Any) -> Sum:
        other = self._other(other)
        return NotImplemented if other is None else Sum(self.group, {*self.terms} ^ {*other.terms})

    __radd__ = __sub__ = __rsub__ = __add__

    def __mul__(self, other: Any) -> Sum:
        other = self._other(other)
        if other is None:
            return NotImplemented
        products = (
            self.group.table[np.ix_(self.terms, other.terms)].ravel()
            if self.terms and other.terms
            else np.empty(0, int)
        )
        return Sum(self.group, np.flatnonzero(np.bincount(products, minlength=1) % 2).tolist())

    def __rmul__(self, other: Any) -> Sum:
        other = self._other(other)
        return NotImplemented if other is None else other * self

    def __pow__(self, power: int) -> Sum:
        if not isinstance(power, Integral):
            return NotImplemented
        if power < 0 and len(self.terms) != 1:
            raise ValueError(f"only a single element has a power {power}, and {self} is a sum")
        base, result = self.star if power < 0 else self, self.group.one
        for bit in f"{abs(power):b}":
            result = result * result * (base if bit == "1" else 1)
        return result

    @property
    def star(self) -> Sum:
        """The sum of the inverse elements. Its matrices are the transposed ones."""
        return Sum(self.group, self.group.inverse[list(self.terms)].tolist())

    def left(self) -> Matrix:
        """The matrix of the multiplication h -> g h, summed over the terms g."""
        return self._matrix(self.group.table)

    def right(self) -> Matrix:
        """The matrix of the multiplication h -> h g^-1, summed over the terms g."""
        return self._matrix(self.group.table.T[self.group.inverse])

    def _matrix(self, image: Matrix) -> Matrix:
        n = self.group.order
        matrix = np.zeros((n, n), np.uint8)
        for g in self.terms:
            matrix[image[g], np.arange(n)] = 1
        return matrix

    def __iter__(self) -> Iterator[Sum]:
        return (Sum(self.group, (g,)) for g in self.terms)

    def __len__(self) -> int:
        return len(self.terms)

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, Integral):
            return self.terms == ((0,) if other == 1 else ()) and other in (0, 1)
        return isinstance(other, Sum) and self.group is other.group and self.terms == other.terms

    def __hash__(self) -> int:
        return hash((id(self.group), self.terms))

    def __str__(self) -> str:
        def written(word: tuple[str, ...]) -> str:
            powers = [(name, len(run)) for name, run in _runs(word)]
            return " ".join(name if n == 1 else f"{name}^{n}" for name, n in powers) or "1"

        return " + ".join(written(self.group.words[g]) for g in self.terms) or "0"

    __repr__ = __str__


def _runs(word: Sequence[str]) -> list[tuple[str, list[str]]]:
    runs: list[tuple[str, list[str]]] = []
    for letter in word:
        if runs and runs[-1][0] == letter:
            runs[-1][1].append(letter)
        else:
            runs.append((letter, [letter]))
    return runs


def _positive(n: Any, what: str) -> int:
    if not isinstance(n, Integral) or isinstance(n, bool) or n < 1:
        raise ValueError(f"{what} must be a positive integer, not {n!r}")
    return int(n)


def _small(order: int) -> int:
    if order > MOST:
        raise ValueError(
            f"this group has {order} elements or more, but the table of all products is stored, "
            f"which works for up to {MOST}"
        )
    return order


def _groups(*groups: Any) -> None:
    for group in groups:
        if not isinstance(group, Group):
            raise TypeError(f"a product is made of groups, such as cyclic(3), not {group!r}")


def cyclic(n: int, name: str = "x") -> Group:
    """The cyclic group of order n: the powers of x, with x^n = 1. Element i is x^i."""
    i = np.arange(_small(_positive(n, "the order")))
    return Group((i[:, None] + i) % n, {name: 1 % n})


def direct_product(*groups: Group) -> Group:
    """The direct product.

    Element (g, h) of G x H has the number g * m + h, where m is the order of H.

    Generators keep their names; if two factors use the same name, they get numbers: x1, x2.
    """
    if not groups:
        raise ValueError("a product needs at least one group")
    _groups(*groups)
    _small(prod(group.order for group in groups))
    table = np.zeros((1, 1), np.int64)
    names: list[tuple[str, int]] = []
    for group in groups:
        m = group.order
        table = np.kron(table, np.full((m, m), m)) + np.tile(group.table, table.shape)
        names = [(name, g * m) for name, g in names] + [*group.names.items()]
    return Group(table, _distinct(names))


def _distinct(names: list[tuple[str, int]]) -> dict[str, int]:
    letters = [name for name, _ in names]
    if len(set(letters)) == len(letters):
        return dict(names)
    # a name is a letter, or a letter and a number
    return {f"{name[0]}{i}": g for i, (name, g) in enumerate(names, 1)}


def semidirect(normal: Group, other: Group, action: int | Callable[[Sum], Sum]) -> Group:
    """The semidirect product N x| H of two groups, where ``other`` is cyclic with the generator y.

    ``action`` says what y does to the elements of ``normal``: y a y^-1 = action(a). A number k is
    short for a -> a^k. Element (a, y^j) = a y^j has the number a * m + j, where m is the order of
    H.

    Raises:
        ValueError: If ``other`` has several generators, or if the action is not an automorphism of
            ``normal`` whose order divides m.
        TypeError: If ``normal`` or ``other`` is not a group, or the action no number or function.
    """
    _groups(normal, other)
    _small(normal.order * other.order)
    if not isinstance(action, Integral) and not callable(action):
        raise TypeError(
            "the action is a number k, for a -> a^k, or a function of a group element, not "
            f"{action!r}"
        )
    if len(other.names) != 1:
        raise ValueError("the second group must be cyclic, with one generator")
    n, m = normal.order, other.order
    step = np.array([_image(normal, action, a) for a in range(n)])
    if (np.sort(step) != np.arange(n)).any() or (
        step[normal.table] != normal.table[np.ix_(step, step)]
    ).any():
        raise ValueError("this action is not an automorphism of the first group")
    y = next(iter(other.names.values()))
    # powers[h] is the automorphism of the element h of the second group
    powers = np.empty((m, n), np.int64)
    h, automorphism = 0, np.arange(n)
    for _ in range(m):
        powers[h] = automorphism
        h, automorphism = int(other.table[h, y]), step[automorphism]
    if (automorphism != np.arange(n)).any():
        raise ValueError(
            f"y^{m} = 1, but the action does not have the order {m}, or a divisor of it"
        )
    a, i = np.divmod(np.arange(n * m), m)
    table = normal.table[a[:, None], powers[i][:, a]] * m + other.table[np.ix_(i, i)]
    return Group(
        table,
        _distinct([(name, g * m) for name, g in normal.names.items()] + [*other.names.items()]),
    )


def _image(group: Group, action: int | Callable[[Sum], Sum], a: int) -> int:
    image = action(group.element(a)) if callable(action) else group.element(a) ** action
    if not isinstance(image, Sum) or image.group is not group or len(image) != 1:
        raise ValueError("an action must return a single group element, one of the first group")
    return image.terms[0]


def dihedral(n: int) -> Group:
    """The symmetries of a polygon with n corners, of order 2 n: r^n = s^2 = 1 and s r s = r^-1.

    Often called D_n, sometimes D_2n.
    """
    return semidirect(cyclic(n, "r"), cyclic(2, "s"), -1)


def permutation_group(generators: dict[str, Sequence[int]]) -> Group:
    """The group that is generated by permutations: ``{"a": [1, 2, 0], "b": [1, 0, 2]}``, where a
    sends 0 to 1.

    The product a b applies b first. Elements are numbered in the order in which they are found: the
    identity, the generators, products of two generators, and so on.
    """
    if not isinstance(generators, dict) or not generators:
        raise ValueError('give the generators with their names, such as {"a": [1, 2, 0]}')
    given = {
        name: tuple(p) if isinstance(p, (list, tuple, range, np.ndarray)) else ()
        for name, p in generators.items()
    }
    size = len(next(iter(given.values())))
    if not size or any({*p} != {*range(size)} or len(p) != size for p in given.values()):
        raise ValueError("every generator must be a permutation of the same numbers 0, 1, ...")
    elements = {tuple(range(size)): 0}
    made = [(0, "")]  # every element as an earlier one times a generator
    for number, a in enumerate(found := [*elements]):
        for name, b in given.items():
            ab = tuple(a[i] for i in b)
            if ab not in elements:
                elements[ab] = _small(len(elements) + 1) - 1
                found.append(ab)
                made.append((number, name))
    table = np.empty((len(found), len(found)), np.int64)
    table[0] = np.arange(len(found))
    rows = {
        name: np.array([elements[tuple(b[i] for i in h)] for h in found])
        for name, b in given.items()
    }
    for number, (earlier, name) in enumerate(made[1:], 1):  # (a b) h = a (b h)
        table[number] = table[earlier][rows[name]]
    return Group(table, {name: elements[g] for name, g in given.items()})


def symmetric(n: int) -> Group:
    """All permutations of n things, generated by a rotation r of all of them and an exchange s of
    the first two.
    """
    rotation, exchange = [*range(1, _positive(n, "n")), 0], [1, 0, *range(2, n)] if n > 1 else [0]
    return permutation_group({"r": rotation, "s": exchange})


def alternating(n: int) -> Group:
    """All even permutations of n things.

    The generators are the rotations (0 1 i) of three of them.
    """
    if _positive(n, "n") < 3:
        raise ValueError("n must be at least 3")
    rotations: dict[str, Sequence[int]] = {
        f"a{i - 1}": [1, i, *range(2, i), 0, *range(i + 1, n)] for i in range(2, n)
    }
    return permutation_group(rotations)


def all_words(order: Sequence[int]) -> list[tuple[int, ...]]:
    """The exponents (e1, e2, ...) with 0 <= ei < order[i], sorted by their sum and then as words.

    This is how GAP sorts the elements f1^e1 f2^e2 ... of a group that is given by a polycyclic
    presentation, such as ``SmallGroup(60, 11)``, and papers quote these positions.
    """
    if not isinstance(order, (list, tuple)) or not order:
        raise ValueError(f"give the orders of the generators, such as (2, 3), not {order!r}")
    _small(prod(_positive(size, "an order") for size in order))
    letters = [
        tuple(i for i, e in enumerate(exponents) for _ in range(e))
        for exponents in product(*map(range, order))
    ]
    words = sorted(letters, key=lambda word: (len(word), word))
    return [tuple(word.count(i) for i in range(len(order))) for word in words]
