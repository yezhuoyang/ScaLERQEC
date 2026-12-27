"""What a decoder can promise, and how a promise is written.

A promise stands after ``⊨``. Its meaning is a proposition in Lean about the runs of the program
(``written/lean/DecoderProof/Promises.lean``), and nothing in it depends on how it is proved.

==================  ==============================================================================
``total``           for every syndrome the program stops, with an answer or without one, and it never
                    leaves its memory
``steps ≤ n``       it stops after at most ``n`` instructions
``explains``        every answer belongs to a correction that flips the detectors that fired
``lightest``        no other such correction weighs less
``within k``        no other such correction is lighter by more than ``k``, in the units of the
                    weights, or ``within k dB``
``two_passes``      every answer belongs to a lightest correction, for weights that another lightest
                    correction has lowered: this is matching in two passes
``corrects(t)``     if at most ``t`` edges have happened, there is an answer, and it is right. With
                    ``corrects(0)`` it corrects nothing if nothing has fired
==================  ==============================================================================

With ``assume`` before it, a promise is not proved, and this is printed wherever the decoder is used.
``corrects`` may stand there more than once: ``corrects(0), assume corrects(2)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .decoder_ir import Reader
from .language import expressions
from .language.shown import listed
from .language.source import Node

PROMISES = ("total", "steps ≤ n", "explains", "lightest", "within k", "two_passes", "corrects(t)")

MOST_SETS = 50_000
"""For ``corrects(t)``, so many sets of edges are tried at most when a decoder is made for a circuit."""


@dataclass(frozen=True)
class Said(Node):
    """What is promised. `number` is what stands in ``steps ≤ n``, ``within k`` or ``corrects(t)``."""

    name: str
    number: Any = None

    def __str__(self) -> str:
        n = self.number
        forms = {"steps": f"steps ≤ {n}", "within": f"within {n}", "corrects": f"corrects({n})"}
        return forms.get(self.name, self.name)


class Promise(expressions.Promise):
    """A part of the specification of a decoder."""

    of: Said  # type: ignore[assignment]

    @property
    def name(self) -> str:
        """The word with which it begins."""
        return self.of.name

    @property
    def number(self) -> Any:
        """What stands in ``steps ≤ n``, ``within k`` or ``corrects(t)``."""
        return self.of.number


class Heading(Reader):
    """Reads the first line of a decoder: ``(g : Graph, s : Syndrome) ⊨ total, explains``."""

    allowed: tuple[str, ...] = PROMISES
    """What can be promised in this language."""

    def amount(self) -> Any:
        """The number in a promise. A language with sizes of the graph has more than numbers."""
        return self.constant()

    def inputs(self, *, memory: bool = False) -> None:
        """The graph and the syndrome, for some programs also a memory: ``(g : Graph, s : Syndrome)``."""
        self.need("(", "after the name")
        for k, kind in enumerate(("Graph", "Syndrome", "Memory")[: 3 if memory else 2]):
            if k:
                self.need(",", "and the next input")
            self.input(kind)
        self.need(")", "after the inputs")

    def input(self, kind: str) -> str:
        """``g : Graph``."""
        name = self.kind("word", f"a name for the {kind.lower()}")
        self.need(":", "and what it is")
        self.need(kind, "after the colon")
        return name

    def read_promises(self) -> tuple[Promise, ...]:
        """What stands after ⊨, or nothing."""
        found = self.many(self.promise) if self.take("⊨") else ()
        names = [str(p.of) if p.name == "corrects" else p.name for p in found]
        if twice := {n for n in names if names.count(n) > 1}:
            self.fail(f"{listed(sorted(twice))} is promised twice")
        return found

    def promise(self) -> Promise:
        """One of `PROMISES`, perhaps with ``assume`` before it."""
        token, assumed = self.now, self.take("assume")
        name = self.kind("word", "a promise")
        number: Any = None
        if name == "steps":
            self.need("≤", "and the number of instructions")
            number = self.amount()
        elif name == "within":
            number = self.amount()
            if self.take("dB"):
                number = f"{number} dB"
        elif name == "corrects":
            self.need("(", "and the number of edges")
            number = self.constant()
            self.need(")", "after the number")
        elif name not in self.allowed:
            self.fail(
                f"the promises are {listed(repr(p) for p in self.allowed)}, not {name!r}", token
            )
        return Promise(Said(name, number, place=token.place), assumed, place=token.place)  # type: ignore[arg-type]
