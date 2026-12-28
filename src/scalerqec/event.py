"""One line that says which event a logical error rate is the probability of::

    L ≠ c: at least one of the 12 observables L0 to L11 is not what the decoder answers, c

Every result has this line: `Answer`, `Diagnosis`, `Curves`, `Comparison` and `Test`.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

FEW = 4
"""So many observables or lines of a specification are all named."""


def _some(names: Sequence[str]) -> str:
    """``L0, L1``, or ``L0 to L11``."""
    return ", ".join(names) if len(names) <= FEW else f"{names[0]} to {names[-1]}"


def event(
    observables: int | Collection[int] | None = None,
    lines: Sequence[str] = (),
    *,
    decides: bool = False,
    decoder: bool = True,
    silent: bool = False,
) -> str:
    """The event, as a formula and in words.

    Args:
        observables: How many observables count, or their numbers. None if nobody knows it yet.
        lines: For a program with a specification, the line that belongs to each of them.
        decides: Whether the program itself can say that a shot has failed.
        decoder: Whether there is one.
        silent: Whether it can be without an answer.
    """
    own = "the program itself says so"
    if decides and observables is not None and not observables:
        return own
    numbers = [*range(observables)] if isinstance(observables, int) else [*(observables or ())]
    if lines:
        some = [lines[i] for i in numbers] if observables is not None else [*lines]
        which = (
            f"the sign of the line {some[0]}"
            if len(some) == 1
            else f"the sign of at least one of the {len(some)} lines {_some(some)}"
        )
    elif not numbers:
        which = "an observable L at the end"
    elif len(numbers) == 1:
        which = f"the observable L{numbers[0]}"
    else:
        apart = "" if numbers[-1] - numbers[0] == len(numbers) - 1 else "out of "
        which = f"at least one of the {len(numbers)} observables {apart}{_some([f'L{i}' for i in numbers])}"
    first = f"{own}, or " if decides else ""
    if not decoder:
        return f"{first}L ≠ ℓ: {which} is not what it is without noise, ℓ"
    none = ". No answer counts, too" if silent else ""
    return f"{first}L ≠ c: {which} is not what the decoder answers, c{none}"


def together(events: Collection[str]) -> str:
    """One line for several results: their event if it is the same one, and otherwise what they have in common."""
    different = {*events} - {""}
    if len(different) < 2:
        return next(iter(different), "")
    return event(
        decides=any(e.startswith("the program") for e in different),
        silent=any(e.endswith("too") for e in different),
    )


__all__ = ["event", "together"]
