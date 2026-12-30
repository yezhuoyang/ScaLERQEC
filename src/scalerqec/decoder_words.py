"""The words of a decoder that is a Python function, see :mod:`scalerqec.decoder_python`. They are only read, and never called."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from . import decoder_names as names
from .language.words import N, P, Thing, bits, outside, total, weight, word

if TYPE_CHECKING:

    class Graph(names.Graph):
        """In a function, ``g.edges`` is a number, and ``g.ends[e]`` is a list of detectors."""

        edges: Any
        near: Any
        ends: Any
        flips: Any
        weight: Any
        chance: Any
        distance: Any
else:
    Graph = names.Graph


class Graph2(Graph):
    """``Graph₂``: a graph in which each edge has at most two detectors, as for matching."""


class Syndrome:
    """The input ``s``: one bit for each detector."""

    def __getitem__(self, at: int) -> int:
        return outside("s[d]")

    def __setitem__(self, at: int, value: int) -> None:
        outside("s[d]")


class _Sets(type):
    def __iter__(self) -> Iterator[Any]:
        return outside("for C in Errors")


class Errors(metaclass=_Sets):
    """A set ``T`` of edges, which are the errors that have happened. It is no input of the decoder: a parameter ``T: Errors``
    says that the promise is for every such set. ``T[e]`` is 1 if ``e`` is in it. ``any(... for C in Errors)`` is ``∃ C, …``, and
    ``ℙ(... for T in Errors)`` is the probability of an event about ``T``.
    """

    def __getitem__(self, at: int) -> int:
        return outside("T[e]")


steps: Any = Thing("steps")
"""``ensures(steps <= n)``: it ends after at most ``n`` instructions."""
answer: Any = Thing("answer")
"""What the decoder returns: ``c`` in the text. ``answer is None`` is ``c = ⊥``: it returns nothing."""
rest: Any = Thing("rest")
"""In the invariant of a loop over a list: what is still to come."""


@word
def array(*size: int) -> Any:
    """Many words of 32 bits, all 0 at the start.

    ``a = array(n, m)`` has n rows with m words, and ``a[i, j]`` is a word of the row ``i``.

    Example: ``parent = array(g.detectors + 1)``
    """
    outside("array(n)")


@word
def ghost(value: Any) -> Any:
    """An array or a number that is only for the proof.

    Example: ``x = ghost(bits(g.edges))``
    """
    outside("ghost(...)")


@word
def invariant(formula: Any) -> None:
    """What is true before every turn of a loop, and after the last."""
    outside("invariant(...)")


@word
def require(condition: Any) -> None:
    """There is no answer if the condition is false."""
    outside("require(c)")


@word
def signed(word: int) -> Any:
    """The word as a number with a sign, for a comparison of two such numbers or for ``signed(x) >> n``."""
    outside("signed(x)")


@word
def old(value: Any) -> Any:
    """In an invariant: the value at the start of the decoder."""
    outside("old(x)")


@word
def size(of: Any) -> int:
    """``|T|``: how many edges are in a set, or numbers in a list such as ``g.ends[e]``."""
    outside("size(T)")


@word
def boundary(errors: Any) -> Any:
    """``∂T``: the syndrome of a set of edges."""
    outside("boundary(T)")


@word
def comes_before(one: Any, other: Any) -> bool:
    """``C ≼ T``: of two sets of edges with the same syndrome, ``C`` comes before ``T`` in the order of a search, or is the same set.

    Take the first detector that is lit, and in each of the two sets the edge there with the smallest number. The set with the smaller
    one comes first. If it is the same edge, take it out of both sets, and compare what is left in the same way.

    Example: ``size(C) < size(T) or size(C) == size(T) and comes_before(C, T)``
    """
    outside("comes_before(C, T)")


@word
def L(errors: Any) -> int:
    """The observables that a set of edges flips, as bits."""
    outside("L(T)")


@word
def dB(number: int) -> Any:
    """``3 dB``: the answer is at most this much less likely.

    Example: ``weight(C) <= weight(T) + dB(3)``
    """
    outside("dB(3)")


__all__ = [
    "Errors",
    "Graph",
    "Graph2",
    "L",
    "N",
    "P",
    "Syndrome",
    "answer",
    "array",
    "bits",
    "boundary",
    "comes_before",
    "dB",
    "ghost",
    "invariant",
    "old",
    "require",
    "rest",
    "signed",
    "size",
    "steps",
    "total",
    "weight",
]
