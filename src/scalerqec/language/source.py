"""Places in a text or in a Python file, and errors that name them."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import NamedTuple, TypeVar

T = TypeVar("T")

PACKAGE = __name__.partition(".")[0]


class Place(NamedTuple):
    """A place in a text. Both numbers begin with 1; (0, 0) is a part that was not read from a text."""

    line: int = 0
    column: int = 0

    def __str__(self) -> str:
        return f"line {self.line}, column {self.column}" if self.line else ""


NOWHERE = Place()


class PythonPlace(Place):
    """A line of a Python file, for a part that was built there."""

    file: str

    def __new__(cls, line: int, file: str, column: int = 0) -> PythonPlace:
        """The file is named without its folder. In a notebook the name of the file says nothing."""
        made = super().__new__(cls, line, column)
        cell = file.startswith("<ipython-input") or "ipykernel" in file
        made.file = "this cell" if cell else Path(file).name
        return made

    def __getnewargs__(self) -> tuple[int, str, int]:
        """For copies and pickles."""
        return self.line, self.file, self.column

    def __str__(self) -> str:
        return f"{self.file}, line {self.line}"


def here() -> Place:
    """The line of Python outside of ScaLERQEC that is running now."""
    frame = inspect.currentframe()
    # not by the path: Windows can write one folder as Lib and as lib
    while frame and str(frame.f_globals.get("__package__")).partition(".")[0] == PACKAGE:
        frame = frame.f_back
    if frame is None:
        return NOWHERE
    return PythonPlace(frame.f_lineno, frame.f_code.co_filename)


class LanguageError(ValueError):
    """Something in a text is wrong. The message begins with the place.

    Attributes:
        place: Where it is.
        reason: The message without the place.
    """

    def __init__(self, reason: str, place: Place = NOWHERE) -> None:
        super().__init__(f"{place}: {reason}" if place.line else reason)
        self.place, self.reason = place, reason


@dataclass(frozen=True)
class Node:
    """A part of a program. Two parts are equal if they say the same, wherever they stand."""

    place: Place = field(default=NOWHERE, kw_only=True, compare=False, repr=False)


def placed(part: T, place: Place) -> T:
    """The same part of a tree at another place."""
    return _placed(part, lambda _: place)


def moved(part: T, lines: int, columns: int) -> T:
    """The same part of a tree, if so many lines and columns stand before the text from which it was read."""

    def new(at: Place) -> Place:
        return Place(at.line + lines, at.column + columns) if at.line else at

    return _placed(part, new)


def _placed(part: T, new: Callable[[Place], Place]) -> T:
    if isinstance(part, Place):
        return new(part)  # type: ignore[return-value]
    if isinstance(part, tuple):
        return tuple(_placed(inner, new) for inner in part)  # type: ignore[return-value]
    if not isinstance(part, Node):
        return part
    return replace(part, **{f.name: _placed(getattr(part, f.name), new) for f in fields(part)})
