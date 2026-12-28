"""What has changed from one proof to another: a shorter one of the same theorem, or a new one after the code, the noise or the decoder has changed.

``view.changes(new)`` compares them, so people and their agent look only at the lines that are new::

    before = Rep3Memory.proof.view()
    ...                                  # the noise changes, and the theorem is made again
    print(before.changes(Rep3Memory))

Only texts are compared here. Whether the new theorem is proved is said by its own status.
"""

from __future__ import annotations

import textwrap
from collections import defaultdict
from collections.abc import Iterator, Mapping
from difflib import SequenceMatcher
from functools import cached_property

from .lines import Line
from .shown import Shown, Text, derived, listed, many
from .view import Tree, View

MOST = 12
"""So many new lines are printed at most, and so many that are gone. The others are counted."""


class Changes(Shown):
    """The way from an old proof to a new one.

    Attributes:
        old, new: The two proofs.
        same: The lines that say the same about the same: the new number of each, by its old one.
        letters: The letters that mean something else now.
        again: As `same`, for lines with the same words that speak of one of these letters or parts, also through lines that they use.
            They say something else.
        gone: The lines that are only in the old proof.
        added: The lines that are only in the new one.
        parts: The names of the parts that are not the same, such as the noise. A theorem with the same words says something else then.
        python: For a view that people have written: the function for the new proof. What it said about lines that are not the same stands
            there as a comment, to be written again.
    """

    python = Text("")

    def __init__(self, old: Tree, new: Tree) -> None:
        self.old, self.new = old, new
        self.letters = [k for k, says in old.letters.items() if new.letters.get(k, says) != says]
        names = dict.fromkeys([*old.about, *new.about])
        self.parts = [k for k in names if old.about.get(k) != new.about.get(k)]
        self.same, self.again = dict[str, str](), dict[str, str]()
        self.gone, there = list[Line](), defaultdict[object, list[Line]](list)
        for line in new.every:
            there[line.rows].append(line)
        for line in old.every:
            if not (found := there[line.rows]):
                self.gone.append(line)
                continue
            other = next((x for x in found if x.number == line.number), found[0])
            there[line.rows] = [x for x in found if x is not other]
            about = old.speaks(line, deep=bool(self.parts))
            to = self.same if about.keys().isdisjoint([*self.letters, *self.parts]) else self.again
            to[line.number] = other.number
        self.added = [x for x in new.every if any(x is y for y in there[x.rows])]

    @cached_property
    def says(self) -> bool:
        """Whether both say the same: the same words, about the same parts."""
        return self.old.head == self.new.head and not self.parts

    @property
    def text(self) -> str:
        """The plain text."""
        sizes = (
            many(len([*x.every]), "line") if x.lines else "no proof" for x in (self.old, self.new)
        )
        says = f"The new one says {'the same' if self.says else 'something else'}"
        if self.parts and self.old.head == self.new.head:
            says = f"The words are the same, but about another {listed(self.parts)}"
        rows = [f"{' → '.join(sizes)}. {says}", self.new.known]
        for name in self.parts:
            about = (x.about.get(name, "") for x in (self.old, self.new))
            rows += ["", f"  {name}", *_was(*about)]
        if self.old.head != self.new.head:
            rows += ["", "  the statement", *_was(self.old.head, self.new.head)]
        for name in self.letters:
            rows += [
                "",
                f"  the letter {name}",
                *_was(self.old.letters[name], self.new.letters[name]),
            ]
        if self.python:
            rows += [
                "",
                "  .python is the view for the new proof, with comments for what has to be written again",
            ]
        if not self.new.lines:
            return "\n".join(rows)
        rows.append("")
        if self.same:
            rows.append(f"  the same: {_moved(self.same)}")
        if self.again:
            rows.append(f"  the same words, but about what has changed: {_moved(self.again)}")
        for what, tree, lines in (("gone", self.old, self.gone), ("new", self.new, self.added)):
            if lines:
                laid = "\n".join(View(tree, float("inf")).laid(lines[:MOST]))
                rows += [f"  {what}:", textwrap.indent(laid, "  ")]
            if len(lines) > MOST:
                rows.append(f"    … and {many(len(lines) - MOST, 'more line')}")
        return "\n".join(rows)

    def _pieces(self, text: str) -> Iterator[tuple[str, str]]:
        return derived(text)


def _was(a: str, b: str) -> Iterator[str]:
    """The rows that are not in both texts."""
    old, new = ([row.strip() for row in x.split("\n") if row.strip()] for x in (a, b))
    for what, i, j, k, m in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if what != "equal":
            yield from (f"    was  {row}" for row in old[i:j])
            yield from (f"    is   {row}" for row in new[k:m])


def _moved(numbers: Mapping[str, str]) -> str:
    """``1, 2 and 4 (was 3)``, or how many they are."""
    if len(numbers) > MOST:
        return many(len(numbers), "line")
    return listed(b if a == b else f"{b} (was {a})" for a, b in numbers.items())


__all__ = ["Changes"]
