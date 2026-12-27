"""Texts with a fixed form, described once for both directions: the same description reads a text and writes it.

.. code-block:: python

    number = leaf("[0-9]+", int, str)
    point = form(Point, "(‹x›, ‹y›)", x=number, y=number)

    point.read("(3, 4)")        # Point(x=3, y=4)
    point.write(Point(3, 4))    # "(3, 4)"

`read` refuses every text that `write` would not give back sign by sign. So nothing in a text can be overlooked.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from operator import attrgetter
from typing import Any


class Unread(ValueError):
    """The text does not have this form.

    Attributes:
        at: Where it is different.
        wanted: What should stand there.
    """

    def __init__(self, at: int, wanted: str) -> None:
        super().__init__(f"{wanted!r} is missing")
        self.at, self.wanted = at, wanted


@dataclass(frozen=True)
class Form:
    """How something is written.

    Attributes:
        start: Reads it at a place of a text. The answer is what it is, and the place after it.
        write: Its text.
        first: The text begins with these signs, if that is always so.
    """

    start: Callable[[str, int], tuple[Any, int]]
    write: Callable[[Any], str]
    first: str = ""

    def read(self, text: str) -> Any:
        """What the whole text says.

        Raises:
            Unread: If it does not have this form.
        """
        found, at = self.start(text, 0)
        again = self.write(found)
        if at != len(text) or again != text:
            same = next((i for i, (a, b) in enumerate(zip(text, again)) if a != b), at)
            raise Unread(same, again[same : same + 40])
        return found


def leaf(pattern: str, value: Callable[[str], Any], text: Callable[[Any], str]) -> Form:
    """A single sign, number or word: what a regular expression finds."""
    look = re.compile(pattern)

    def start(all_: str, at: int) -> tuple[Any, int]:
        if not (found := look.match(all_, at)):
            raise Unread(at, pattern)
        return value(found[0]), found.end()

    return Form(start, text)


def form(make: Callable[..., Any] | None, template: str, **parts: Form) -> Form:
    """A text with parts in it. ``‹name›`` is the place of a part, and the attribute `name` of what is read. With one part
    and ``make=None`` it is the part itself.
    """
    first, *pieces = re.split("‹(\\w+)›", template)
    rows = [(parts[name], name, after) for name, after in zip(pieces[::2], pieces[1::2])]
    assert make or len({name for _, name, _ in rows}) == 1

    def start(all_: str, at: int) -> tuple[Any, int]:
        at = _literal(first, all_, at)
        found = {}
        for part, name, after in rows:
            found[name], at = part.start(all_, at)
            at = _literal(after, all_, at)
        return (make(**found) if make else found[rows[0][1]]), at

    def write(value: Any) -> str:
        out = [first]
        for part, name, after in rows:
            out += [part.write(attrgetter(name)(value) if make else value), after]
        return "".join(out)

    return Form(start, write, first)


def _literal(wanted: str, text: str, at: int) -> int:
    if not text.startswith(wanted, at):
        same = next((i for i, (a, b) in enumerate(zip(wanted, text[at:])) if a != b), 0)
        raise Unread(at + same, wanted[same:])
    return at + len(wanted)


def many(of: Form, between: str, end: str = "") -> Form:
    """Several of them, with a sign between each two. Without `end`, there is at least one. With `end`, every one has the
    sign behind it, and the last thing is the end. One of them can look like the end, too.
    """

    def start(text: str, at: int) -> tuple[tuple[Any, ...], int]:
        found = []

        def over() -> bool:
            more = bool(between) and text.startswith(f"{end}{between}", at)
            return bool(end) and text.startswith(end, at) and not more

        while not over():
            one, at = of.start(text, at)
            found.append(one)
            if not end and not text.startswith(between, at):
                return tuple(found), at
            at = _literal(between, text, at)
        return tuple(found), at + len(end)

    def write(value: Sequence[Any]) -> str:
        texts = map(of.write, value)
        return "".join(f"{t}{between}" for t in texts) + end if end else between.join(texts)

    return Form(start, write)


def row(of: Form, between: str = ", ") -> Form:
    """``[a, b, c]``, also without anything in it."""
    inside = many(of, between)

    def start(text: str, at: int) -> tuple[tuple[Any, ...], int]:
        at = _literal("[", text, at)
        if text.startswith("]", at):
            return (), at + 1
        found, at = inside.start(text, at)
        return found, _literal("]", text, at)

    return Form(start, lambda value: f"[{inside.write(value)}]", "[")


def with_same(of: Form, again: Callable[[Any], str]) -> Form:
    """Something, and behind it a text that follows from it."""

    def start(text: str, at: int) -> tuple[Any, int]:
        found, at = of.start(text, at)
        return found, _literal(again(found), text, at)

    return Form(start, lambda value: of.write(value) + again(value), of.first)


def one_of(kinds: Mapping[type, Form] | Callable[[], Mapping[type, Form]]) -> Form:
    """One of several kinds. The first one that fits is taken. A function is asked later, for forms that contain
    themselves.
    """

    def every() -> Mapping[type, Form]:
        return kinds() if callable(kinds) else kinds

    def start(text: str, at: int) -> tuple[Any, int]:
        far = Unread(at, " or ".join(k.__name__ for k in every()))
        for of in every().values():
            if text.startswith(of.first, at):
                try:
                    return of.start(text, at)
                except Unread as error:
                    far = max(far, error, key=lambda e: e.at)
        raise far

    return Form(start, lambda value: every()[type(value)].write(value))


__all__ = ["Form", "Unread", "form", "leaf", "many", "one_of", "row", "with_same"]
