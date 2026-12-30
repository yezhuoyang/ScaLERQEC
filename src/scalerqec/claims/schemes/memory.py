"""Both ends of the error rate of a memory, with the form of theorem that is best for it.

A memory is a program, its noise a model, and its decoder one that stays close to a lightest set of edges. There are several forms of theorems about it. They say
the same and count in different ways, so each one is good for other sizes. `memory_rate` tries them, and takes the one whose ends are closest:

* `Near` adds up all patterns of the detectors. Both ends are nearly the same, for any p, and it is for small codes.
* `Curved` is one theorem for every p up to a limit, for the same sizes. `CurvedKinds` is for noise with several rates, such as 5·p and 2·p in SI1000.
* `Ranged` is one, too, for more detectors: it adds up all cases with two errors at most, so it is good for distance 3.
* `Few` adds up all cases with two errors at most. It has no limit for the detectors, and is good for little noise and distance 3.
* `Certified` adds up chains of errors, for larger patches. The decoder gets only the checks of the kind of L. The ends are a factor of about 2 apart if there is
  little noise, and the search needs the extra "proofs".

If only some shots count, `NearKept` has both numbers for one p, and `KeptRange` for every p up to a limit. `KeptFew` is for more detectors: it counts one and two errors
exactly, and three or more only as shots that count.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from fractions import Fraction
from typing import Any, Literal

from ...logicalq import Code, Noise, Program, Trial
from .certified import Certified
from .curved import Curved
from .curved_kinds import CurvedKinds
from .few import Few
from .form import EveryP
from .found import FoundRate, Way, exact
from .kept_few import KeptFew
from .kept_range import KeptRange
from .near import Near, NearKept
from .ranged import Ranged

ALL = 18
"""So many detectors that count for L can have all their patterns added up."""
SCALE = 10_000
"""With more than 20 detectors, `Blossom` and the sum have the same weights: this number times ln((1 − P)/P), rounded. The rounding has to be
finer than `within`, see `Near.tolerance`."""


class MemoryRate(FoundRate[Near]):
    """Both ends of ℙ[ c ≠ L ] for a memory and every decoder that is close to a lightest set of edges."""

    def often(self, p: float | Fraction | str | None = None) -> tuple[Fraction, Fraction]:
        """Both ends of the probability that a shot counts, at one p. Without `keep` every shot does."""
        return self._at(p).often or (Fraction(1), Fraction(1))


def memory_rate(
    memory: Program | Trial,
    noise: Callable[..., Noise],
    p: float | Fraction | str | None = None,
    *,
    up_to: float | Fraction | str | None = None,
    at: Iterable[float | Fraction | str] = (),
    within: float | Fraction | str = Fraction(1, 20),
    copies: int | None = None,
    keep: int | Literal["rounds"] = 0,
    name: str = "",
) -> MemoryRate:
    """Both ends of the error rate of a memory, as a theorem for Lean.

    .. code-block:: python

        memory = memory_program(SurfaceRound)(3, 3)       # distance 3, three rounds
        rate = memory_rate(memory, SI1000, p="1/1000")
        rate.at()                                         # both ends
        rate.proof.check()                                # Lean checks everything, in a few minutes
        memory_rate(memory, SI1000, up_to="1/200", at=["1/1000", "1/500"])    # one theorem for every p
        memory_rate(memory, SD6, up_to="1/200", keep="rounds")                # only the shots with no detector in the rounds

    One theorem for every p works for noise whose rates are numbers times p, such as SI1000 with 5·p before a measurement and p/10 for an idle qubit.

    The theorem is about every decoder that answers with a set of edges at most `within` heavier than a lightest one. `Blossom` is proved to be one of them.

    Args:
        memory: A program of `memory_program` with its numbers: two rounds or more.
        noise: A noise model with one open number p.
        p: The value of p, for a theorem about this one.
        up_to: A largest p, 1/b, for one theorem about every p up to it.
        at: Values of p for which that theorem gets a line of its own.
        within: How much heavier than a lightest set the edges of a decoder may be. An edge with the probability P weighs ln((1 − P)/P).
        copies: The ends are for 1 − ((1 + (1 − 2·P)^(1/rounds))/2)^copies, the rate at which any of so many copies fails in a round, and not for P = ℙ[ c ≠ L ].
        keep: Only the shots count whose first `keep` detectors are 0, with both ends of how often this is. "rounds" are all detectors of the rounds: those of the
            last measurements are left for the decoder. If many more are left, the ends are further apart.
        name: The name of the theorem.

    Raises:
        ValueError: If no form of theorem is for this memory. The text says why.
    """
    if (p is None) == (up_to is None):
        raise ValueError("either p, or up_to for one theorem about every p")
    trial = memory if isinstance(memory, Trial) else memory.trial(unproved=True)
    program = trial.program
    rounds = program.numbers.get("n")
    codes = [x for x in program.cases[0].codes.values() if isinstance(x, Code)]
    if type(rounds) is not int or rounds < 2 or len(codes) != 1:
        raise ValueError(
            "this is no memory of one code with two rounds or more, as `memory_program` makes it"
        )
    values = "_".join(map(str, program.numbers.values()))
    top = exact(up_to if up_to is not None else 1)
    here = exact(p) if p is not None else min(top, Fraction(1, 1000))
    base = Near(
        name or f"{program.definition.name}_{values}",
        trial,
        noise(p=here),
        here,
        rounds,
        1,
        exact(within),
        copies,
    )
    base = replace(
        base, unit=math.lcm(*(x.denominator for row in base._errors.shares for _, x in row))
    )
    points = [exact(x) for x in at]
    if keep:
        ways = [_selected(base, None if up_to is None else top, points, keep)]
    else:
        ways = list(_ways(base) if up_to is None else _curve(base, top, points, noise))
    ways.sort(key=lambda way: (way.of is None, way.ends is not None and _apart(*way.ends)))
    if ways[0].of is None:
        raise ValueError(f"no form of theorem is for {base.name}: " + "; ".join(map(str, ways)))
    return MemoryRate(ways, codes[0])


def _side(base: Near) -> int:
    """How many detectors count for L: those that are connected with an edge that flips it."""
    side = {d for at, flips, _ in base.edges if flips for d in at}
    while more := {d for at, _, _ in base.edges if side & {*at} for d in at} - side:
        side |= more
    return len(side)


def _apart(low: Fraction, high: Fraction) -> float:
    return float(high / low) if low else math.inf


def _tried(form: str, says: str, make: Callable[[], Near]) -> Way[Near]:
    """This form, if its search ends well."""
    try:
        of = make()
        here = of.single(of.top) if isinstance(of, EveryP) else of
        if not 0 < here.low <= here.high:
            return Way(form, says, why="it finds no lower end")
    except (ValueError, ArithmeticError, ImportError) as error:
        return Way(form, says, why=str(error))
    return Way(form, says, of, ends=(of.low, of.high) if here is of else None)


def _ways(base: Near) -> Iterator[Way[Near]]:
    """The forms for one p, the cheap ones first. If one has both ends nearly the same, no other one is tried."""
    side = _side(base)
    says = f"the sum over all 2^{side} patterns of the detectors that count for L"
    if side <= ALL:
        yield _tried("Near", says, lambda: base)
        return
    yield Way("Near", says, why=f"{side} detectors count for L, and {ALL} are the most")
    shared: dict[str, Any] = {f: getattr(base, f) for f in base.__dataclass_fields__}
    shared["scale"] = SCALE
    says = "all cases with two errors at most"
    few = _tried("Few", says, lambda: Few(**shared))
    yield few
    if few.ends is None or _apart(*few.ends) > 2:
        says = "chains of errors, for a decoder that gets the checks of the kind of L"
        yield _tried("Certified", says, lambda: Certified.of(base))


def _names(base: Near, top: Fraction, at: list[Fraction]) -> dict[str, Fraction]:
    """The theorems about these values of p, by their names."""
    if off := [str(x) for x in at if not 0 < x <= top]:
        raise ValueError(f"{', '.join(off)}: this is not between 0 and {top}")
    return {f"{base.name}_at_{x.numerator}_{x.denominator}": x for x in at}


def _selected(base: Near, top: Fraction | None, at: list[Fraction], keep: int | str) -> Way[Near]:
    """The form for the shots whose first detectors are 0."""
    every = base.graph.detectors
    count = every - len(base.seen[2]) if keep == "rounds" else int(keep)
    if not 0 < count <= every:
        raise ValueError(f"keep={keep}: there are {every} detectors")
    if base.copies is not None:
        raise ValueError("copies and keep together: the rate in a round has no meaning then")
    many = (side := _side(base)) > ALL
    if many and top is None:
        raise ValueError(
            f"keep: {side} detectors count for L, and {ALL} are the most for one p. A theorem for every p `up_to` a limit can have more"
        )
    shared: dict[str, Any] = {f: getattr(base, f) for f in base.__dataclass_fields__}
    says = f"the shots in which the first {count} of {every} detectors are 0"
    if top is None:
        return _tried("NearKept", says, lambda: NearKept(**shared, first=count))
    names, says = _names(base, top, at), f"for every p up to {top}, from {says}"
    if many:
        shared["scale"] = SCALE
        says += ", and one and two errors exactly"
        return _tried(
            "KeptFew", says, lambda: KeptFew(**shared, top=top, published=names, selected=count)
        )
    return _tried(
        "KeptRange", says, lambda: KeptRange(**shared, top=top, published=names, selected=count)
    )


def _curve(
    base: Near, top: Fraction, at: list[Fraction], noise: Callable[..., Noise]
) -> Iterator[Way[Near]]:
    """The form for every p up to `top`."""
    shared: dict[str, Any] = {f: getattr(base, f) for f in base.__dataclass_fields__}
    names = _names(base, top, at)
    side = _side(base)
    says = f"for every p up to {top}, from the sum over all 2^{side} patterns of the detectors that count for L"
    if side > ALL:
        yield Way("Curved", says, why=f"{side} detectors count for L, and {ALL} are the most")
        says = f"for every p up to {top}, from all cases with two errors at most"
        # the shares of the errors are multiples of p/parts
        parts = math.lcm(*((x / base.p).denominator for row in base._errors.shares for _, x in row))
        shared |= {"noise": noise(p=top), "p": top, "unit": parts * top.denominator}
        yield _tried("Ranged", says, lambda: Ranged(**shared, published=names, parts=parts))
        return
    shared |= {"top": top, "published": names, "terms": 7}
    if any(sum(x for _, x in row) > base.p for row in base._errors.shares):
        yield _tried("CurvedKinds", says, lambda: CurvedKinds(**shared).shorter())
        return
    yield _tried("Curved", says, lambda: Curved(**shared))
