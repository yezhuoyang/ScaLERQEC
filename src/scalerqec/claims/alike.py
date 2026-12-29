"""X, Y and Z seen in one basis: outcomes of a place that flip the same are one error.

With X, Y and Z each with probability p/3, the Z checks and the operators Z̄ see the same after X and Y, and nothing after Z. So for them each
qubit has one error, with probability u = 2·p/3, and all rules for places with one error each give lines about u. The last line (H-noise) says
that the noise of the theorem is this one.
"""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

from ..language.expressions import Binary, Expression, Name, Number, Unary
from ..language.source import LanguageError
from .ends import Places, merged, polynomial
from .rates import Experiment
from .runs import NoRule
from .syntax import filled

NAMES = ("u", "v", "w", "r", "s")
"""Names for the probability of an error after they are put together: the first one that the theorem does not use."""


class Merged(Experiment):
    """An experiment where outcomes of a place that flip the same are one error, with the sum of their probabilities."""

    def __init__(self, of: Experiment, places: Places) -> None:
        self.__dict__.update(of.__dict__)
        for name in ("kinds", "sorts", "own_sorts", "effects", "together"):
            self.__dict__.pop(name, None)
        self.__dict__["places"] = places
        self._faults = [row for row in of.sources if any(v for v, _ in row.sets)]


class Alike(Experiment):
    """The same, where each place has one error with the probability `u`, which is the parameter.

    Attributes:
        source: The experiment of the theorem, with its parameter p.
        share, means: The probability u is ``share·p/parts``, and this as it is written: ``2·p/3``.
    """

    def __init__(self, source: Merged) -> None:
        self.__dict__.update(source.__dict__)
        self.source, tree, places = source, source.tree, source.places
        self.share = places.shares[0]
        self.means = source.part(self.share)
        self.__dict__["places"] = replace(places, parts=1, shares=())
        part = Fraction(self.share, places.parts)
        names = [name for name, of in tree.short.items() if self._is(of)] or [
            name for name in NAMES if name not in tree.names
        ]
        self.parameter = name = names[0]
        # p for what is left of it: 3·u/2
        back = {source.parameter: _written(1 / part, Name(name))}

        def end(of: Expression | None) -> Expression | None:
            return of and filled(self._folded(filled(of, tree.short)), back)

        (bounds,) = tree.range
        assert isinstance(bounds, Binary)
        *first, most = bounds.parts
        (high,) = polynomial(most, source.parameter)
        self.tree = replace(
            tree,
            range=(replace(bounds, parts=(first[0], Name(name), _written(high * part))),),
            low=end(tree.low),
            value=end(tree.value),
            high=end(tree.high),
            lets=tuple((n, of) for n, of in tree.lets if n not in tree.short),
        )

    def _is(self, of: Expression) -> bool:
        """Whether this number is ``share·p/parts``."""
        p = self.source.parameter
        try:
            return polynomial(of, p) == polynomial(self.means, p)
        except LanguageError:  # an exponent, or a number with another name
            return False

    def _folded(self, of: Expression) -> Expression:
        """The same with ``u`` for ``share·p/parts``."""
        if self._is(of):
            return Name(self.parameter)
        if isinstance(of, Unary):
            return replace(of, of=self._folded(of.of))
        if isinstance(of, Binary):
            return replace(of, parts=tuple(map(self._folded, of.parts)))
        return of


def _written(x: Fraction, of: Expression | None = None) -> Expression:
    """``3·u/2``, or only the number."""
    top: Expression = Number(x.numerator)
    if of is not None:
        top = of if x.numerator == 1 else Binary("·", (top, of))
    return top if x.denominator == 1 else Binary("/", (top, Number(x.denominator)))


def alike(of: Experiment) -> Alike | None:
    """The same experiment with one error at each place. None if outcomes of one place flip different things, or with different probabilities."""
    try:
        places = of.places
    except NoRule:
        return None
    if of.tree.on or len(of.tree.range) != 1 or places.errors == 1 and not places.shares:
        return None
    rows = [[(v, rate.of, rate.parts) for v, rate in row.sets] for row in of.sources]
    made = merged(rows, of.parameter, places.detectors, places.observables)
    if isinstance(made, str) or made.errors > 1 or len({*made.shares}) > 1:
        return None
    return Alike(Merged(of, made))


__all__ = ["Alike", "Merged", "alike"]
