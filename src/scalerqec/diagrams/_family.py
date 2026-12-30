"""A program or a code with an open number, such as ``d : ℕ``, is a family: a diagram shows some of its members, one at a time."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

from ..language.source import LanguageError

if TYPE_CHECKING:
    from ._show import Diagram

VALUES = range(2, 10)
"""These values are tried for the open numbers."""
MEMBERS = 5
"""So many members are drawn at most."""


def open_numbers(of: Any) -> list[str]:
    """The numbers without a value, or nothing if it is no family."""
    return (
        [*of.missing] if all(hasattr(of, x) for x in ("missing", "parameters", "numbers")) else []
    )


def members(of: Any, size: Callable[[Any], int], most: int) -> Iterator[tuple[str, Any]]:
    """Members with small numbers. All open numbers of one have the same value.

    Args:
        of: The family.
        size: How many qubits a member has. It raises an error if there is no such member.
        most: Larger ones are left out.
    """
    names = open_numbers(of)
    for value in VALUES:
        try:
            made = of(**dict.fromkeys(names, value))
            n = size(made)
        except (LanguageError, TypeError, ValueError):
            continue
        if n > most:
            return
        yield ", ".join(f"{name} = {value}" for name in names), made


def chosen(some: Sequence[tuple[str, Any]]) -> list[tuple[str, Any]]:
    """At most `MEMBERS` of them, and the odd ones if there are too many: distances are often odd."""
    if len(some) > MEMBERS and len(odd := [x for x in some if x[0][-1] in "3579"]) > 2:
        some = odd
    return [*some[:MEMBERS]]


def pictures(
    of: Any, size: Callable[[Any], int], most: int, draw: Callable[[Any], Diagram]
) -> list[tuple[str, Diagram]]:
    """The diagrams of some members.

    Raises:
        ValueError: If no member with small numbers can be drawn.
    """
    found = [(name, draw(x)) for name, x in chosen([*members(of, size, most)])]
    if not found:
        raise ValueError(
            f"{of.name} has open numbers: give them values, such as {of.name}({', '.join(f'{n}=3' for n in open_numbers(of))})"
        )
    return found


__all__ = ["members", "open_numbers", "pictures"]
