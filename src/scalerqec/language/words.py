"""The words of the languages for programs that are Python functions, as far as several layers have them.

They are only read, and never called: see :mod:`scalerqec.language.python`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any, NoReturn, TypeVar

F = TypeVar("F", bound=Callable[..., Any])
T = TypeVar("T")

_WORDS: dict[int, str] = {}


def word(function: F) -> F:
    """Marks a function that is a word of a language. It is only read, and never called."""
    _WORDS[id(function)] = function.__name__
    return function


def named(value: T, name: str) -> T:
    """The same for something that has no name of its own. It has to stay there as long as the program runs."""
    _WORDS[id(value)] = name
    return value


class Thing:
    """A word of a language that is no function, such as ``total``. It is only read."""

    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return self.name

    def _outside(self, *others: Any) -> NoReturn:
        outside(self.name)

    __bool__ = __lt__ = __le__ = __gt__ = __ge__ = __iter__ = __call__ = _outside


def spelled(value: Any) -> str | None:
    """The name of a word, or None if this is something else."""
    if isinstance(value, Thing):
        return value.name
    return _WORDS.get(id(value))


def outside(what: str) -> NoReturn:
    """A word was called, and not read."""
    raise ValueError(
        f"{what} can only stand in a function with @code, @program, @noise, @decoder or @theorem"
    )


@word
def requires(*conditions: Any) -> None:
    """What holds before the program, as the first statement of a function.

    Example: ``requires(s == boundary(T), size(T) <= 1)``
    """
    outside("requires(...)")


@word
def ensures(*promises: Any, when: Any = None) -> None:
    """What holds after the program, below ``requires`` or directly above ``return``.

    Args:
        promises: One promise or more.
        when: What has to hold before for these promises, if this is not the same for all of them.
    """
    outside("ensures(...)")


@word
def assume(promise: Any) -> Any:
    """A promise that nobody proves. This is printed wherever it is used.

    Example: ``ensures(assume(distance >= 12))``
    """
    outside("assume(...)")


@word
def implies(a: Any, b: Any) -> Any:
    """``a → b`` in a formula: if ``a`` is true, then ``b`` is."""
    outside("implies(a, b)")


@word
def xor(values: Iterable[Any]) -> Any:
    """``⊕ i, f(i)`` in a formula: 1 if an odd number of the values is 1.

    Example: ``out == xor(T[e] * g.flips[e] for e in range(g.edges))``
    """
    outside("xor(... for ...)")


@word
def at_most(number: int) -> Any:
    """The largest number of turns of a loop in a decoder, as its first line. After them there is no answer.

    In a code, ``parameters(n, k, at_most(d))`` says that the distance is not larger.
    """
    outside("at_most(n)")


@word
def bits(*size: int) -> Any:
    """In a program a table of results, and in a decoder an array with one bit for each entry, all 0 at the start.

    In a program, ``d = bits(2)`` says that ``d[0]`` and ``d[1]`` are results, and ``s = bits(n, m)`` has m columns. The numbers
    are needed only if the table is returned.
    """
    outside("bits(n)")


weight: Any = Thing("weight")
"""``weight(T)`` in a decoder: the sum of the weights of the edges in a set. ``weight <= 4`` in a code: every check is on at
most so many qubits."""
total: Any = Thing("total")
"""A promise of a decoder: for every syndrome the program ends."""


@word
def P(event: Any) -> Any:
    """``ℙ(E)`` in ``ensures``: the probability of an event. Python reads ``ℙ`` and ``P`` as the same name.

    In a theorem the event is about the final state. In a decoder it is about a set of errors, where each edge ``e`` is in the set with
    probability ``g.chance[e] / 2**32``, whatever the other edges do.

    Example: ``ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= 3 * p**2)``
    """
    outside("ℙ(...)")


class Sized(type):
    """``𝔹**n`` is 𝔹^n, and ``𝔹 ** (n, m)`` a table with m columns. Before Python 3.14 the type of a parameter has a value, too."""

    def __pow__(cls, size: Any) -> Any:
        return Thing(f"{cls.__name__}**{size}")

    def __contains__(cls, value: Any) -> bool:
        return outside(f"x in {cls.__name__}")

    def __iter__(cls) -> Iterator[Any]:
        return outside(f"for x in {cls.__name__}")


class N(int, metaclass=Sized):
    """``d: ℕ`` is 0, 1, 2, …, as is ``d: int``. ``all(... for k in ℕ)`` is about all of them."""


__all__ = [
    "N",
    "P",
    "Sized",
    "Thing",
    "assume",
    "at_most",
    "bits",
    "ensures",
    "implies",
    "named",
    "outside",
    "requires",
    "spelled",
    "total",
    "weight",
    "word",
    "xor",
]
