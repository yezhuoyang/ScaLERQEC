"""What a file p<paper>.py says about its theorems. So a new paper, or more theorems about one, is one file, and no other file has a list of them.

    ABOUT = About(
        "2502.07150",            # the paper
        code,                    # code(labels) is the code of a theorem
        THEOREMS,                # {labels: theorem}
        ON_CURVES,               # the same for what the theorems about every p say at the published values
        labels=("p",),           # which labels of a published number say which theorem is about it
        what="{n} rates of …",   # and the texts for the pages
    )

    if __name__ == "__main__":
        main(ABOUT)

A paper can have several files, such as p2604_21472.py and p2604_21472_memory.py. `theorems.py` finds them.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from scalerqec.claims.ends import Polynomial, polynomial
from scalerqec.claims.schemes.form import AtP, Form
from scalerqec.claims.schemes.whole import Stated, record_text, whole
from scalerqec.logicalq import Code

Known = Mapping[str, Any]
"""The labels of a published number: {"d": 3, "p": 0.001}"""


@dataclass(frozen=True)
class Whole:
    """A theorem about a paper, with its code."""

    paper: str
    of: Stated
    code: Code

    @property
    def says(self) -> str:
        """What Lean is asked, as people read it."""
        return str(self.of).partition(" ≔")[0] if isinstance(self.of, Code) else str(self.of.spec)

    @property
    def name(self) -> str:
        return f"{self.paper} {self.of.file if isinstance(self.of, Form) else self.of.name}"

    @property
    def file(self) -> str:
        """The name of its record. The theorem for all p and those for the published p are in one file."""
        return f"{self.paper} {self.of.of.name}" if isinstance(self.of, AtP) else self.name

    @property
    def text(self) -> str:
        """The file for Lean. To write it takes some seconds."""
        return whole(self.of, self.code)

    @property
    def record_text(self) -> str:
        """What its record is about: this file, or only what it says if the rest needs a search."""
        return record_text(self.of, self.code)

    @property
    def ends(self) -> tuple[Polynomial, Polynomial]:
        """The lower and the upper end, as polynomials in p. They are the same if the theorem says ℙ[E] = …"""
        if isinstance(self.of, Form):
            low, high = self.of.printed
            return [low], [high]
        assert not isinstance(self.of, Code)
        tree = self.of.tree
        low, high = (tree.value or x for x in (tree.low, tree.high))
        assert low is not None and high is not None
        return polynomial(low, "p"), polynomial(high, "p")


@dataclass(frozen=True)
class Said:
    """What a theorem says about a published number: both ends of it, and in words how they follow."""

    by: Whole
    low: Fraction
    high: Fraction
    how: str
    shot: tuple[Fraction, Fraction] | None = None
    """Both ends for a shot, if the paper has another unit."""
    often: tuple[Fraction, Fraction] | None = None
    """Both ends of how often a shot is kept, if only some count."""
    also: tuple[Whole, ...] = ()
    """More theorems, if the number needs several."""


@dataclass(frozen=True)
class About:
    """What a file says about its theorems.

    Attributes:
        paper: Its number.
        code: The code of a theorem, by the labels.
        theorems: The theorems by their labels.
        curves: What the theorems about every p say at the published values, by the same labels.
        labels: The labels of a number that say which theorem is about it. A function gets the item and the labels of the number.
        items: The items of the study that the theorems are about, if there are others with the same labels.
        what: How a page says what is reproduced, with the place {n} for how many numbers.
        says: What the theorems say about these numbers, for the page.
        decoders: Which decoders the theorems are about, for the table at the top of the page.
        each: Whether a page prints the formula of each theorem, and not only of the first one of each form.
        facts: Items that are only about a code: its "k" or its "d". There is no program, noise, decoder or rate, so they are counted apart.
        said: What the theorems say about a number, if this needs more than its labels. It can answer None.
    """

    paper: str
    code: Callable[[Any], Code]
    theorems: Mapping[Hashable, Stated]
    curves: Mapping[Hashable, AtP] = field(default_factory=dict)
    labels: tuple[str, ...] | Callable[[str, Known], Hashable] = ("d",)
    items: tuple[str, ...] = ()
    what: str = ""
    says: str = ""
    decoders: str = ""
    each: bool = False
    facts: Mapping[str, str] = field(default_factory=dict)
    said: Callable[[str, Known], Said | None] | None = None

    def key(self, item: str, known: Known) -> Hashable:
        """The labels of the theorem about this number."""
        if callable(self.labels):
            return self.labels(item, known)
        found = tuple(known.get(x, 0) for x in self.labels)
        return found if len(found) > 1 else found[0]

    def theorem(self, labels: Hashable) -> Whole | None:
        """The theorem with these labels, for one p or for every p."""
        return self._whole(labels, self.theorems.get(labels))

    def on_curve(self, labels: Hashable) -> Whole | None:
        """What a theorem for every p says at the published value with these labels."""
        return self._whole(labels, self.curves.get(labels))

    def _whole(self, labels: Hashable, of: Stated | None) -> Whole | None:
        return None if of is None else Whole(self.paper, of, self.code(labels))

    @property
    def files(self) -> list[Whole]:
        """The theorems that each have a file and a record, those for every p first."""
        wide = {of.of.name: self._whole(labels, of.of) for labels, of in self.curves.items()}
        return [x for x in (*wide.values(), *map(self.theorem, self.theorems)) if x]


def main(about: About) -> None:
    """Prints what the theorems say. With a folder it writes their files for Lean there, and with more words only those with one of them in the name."""
    folder, *words = sys.argv[1:] or [""]
    if not folder:
        for one in (*about.curves.values(), *about.theorems.values()):
            print(f"{one.name}: {one.formula}" if isinstance(one, Form) else f"{one}\n")
        return
    Path(folder).mkdir(exist_ok=True)
    for whole_ in about.files:
        name = whole_.file.partition(" ")[2]
        if not words or any(x in name for x in words):
            (Path(folder) / f"{name}.lean").write_text(whole_.text, encoding="utf-8", newline="\n")
            print(name)
