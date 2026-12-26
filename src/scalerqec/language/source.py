"""Places in a text, and errors that name them."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple


class Place(NamedTuple):
    """A place in a text. Both numbers begin with 1; (0, 0) is a part that was not read from a text."""

    line: int = 0
    column: int = 0


NOWHERE = Place()


class LanguageError(ValueError):
    """Something in a text is wrong. The message begins with the line and the column.

    Attributes:
        place: Where it is.
        reason: The message without the place.
    """

    def __init__(self, reason: str, place: Place = NOWHERE) -> None:
        where = f"line {place.line}, column {place.column}: " if place.line else ""
        super().__init__(where + reason)
        self.place, self.reason = place, reason


@dataclass(frozen=True)
class Node:
    """A part of a program. Two parts are equal if they say the same, wherever they stand."""

    place: Place = field(default=NOWHERE, kw_only=True, compare=False, repr=False)
