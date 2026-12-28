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
``corrects T | …``  if the edges in ``T`` have happened, and no others, there is an answer, and it is
                    right. This is for every set ``T`` that satisfies the condition behind the bar:
                    ``corrects T | 2·weight(T) < g.distance``
``corrects(t)``     short for ``corrects T | |T| ≤ t``. With ``corrects(0)`` it corrects nothing if
                    nothing has fired
==================  ==============================================================================

``g.distance`` is the weight of the lightest set of edges that flips an observable and no detector. If
there is no such set, every number is below it. If all edges have the same weight, ``2·weight(T) <
g.distance`` is the usual ``2t < d``. For other weights it is not, and then ``corrects(t)`` with ``2t < d``
is false in general, also for matching. :mod:`scalerqec.corrects` has the conditions that can stand there.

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

PROMISES = (
    *("total", "steps ≤ n", "explains", "lightest", "within k", "two_passes"),
    *("corrects T | …", "corrects(t)"),
)

MOST_SETS = 50_000
"""For ``corrects``, so many sets of edges are tried at most when a decoder is made for a circuit."""


@dataclass(frozen=True)
class Said(Node):
    """What is promised.

    Attributes:
        name: The word with which it begins.
        number: What stands in ``steps ≤ n``, ``within k`` or ``corrects(t)``. For ``corrects T | …`` it is
            the condition.
        errors: The name ``T`` of the set of edges in ``corrects T | …``, or "".
    """

    name: str
    number: Any = None
    errors: str = ""

    def __str__(self) -> str:
        n = self.number
        corrects = f"corrects {self.errors} | {n}" if self.errors else f"corrects({n})"
        forms = {"steps": f"steps ≤ {n}", "within": f"within {n}", "corrects": corrects}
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
        """What stands in ``steps ≤ n``, ``within k`` or ``corrects(t)``, or the condition of ``corrects T``."""
        return self.of.number

    @property
    def errors(self) -> str:
        """The name of the set of edges in ``corrects T | …``, or ""."""
        return self.of.errors


class Heading(Reader):
    """Reads the first line of a decoder: ``(g : Graph, s : Syndrome) ⊨ total, explains``."""

    allowed: tuple[str, ...] = PROMISES
    """What can be promised in this language."""
    pairs = False
    """Whether the text says ``Graph₂``."""

    def amount(self) -> Any:
        """The number in a promise. A language with sizes of the graph has more than numbers."""
        return self.constant()

    def condition(self, errors: str) -> Any:
        """What stands after ``corrects T |``. A language with sizes of the graph has such conditions."""
        self.fail("here only corrects(t) can be promised")

    def inputs(self, *, memory: bool = False) -> None:
        """The graph and the syndrome, for some programs also a memory: ``(g : Graph, s : Syndrome)``."""
        self.need("(", "after the name")
        for k, kind in enumerate(("Graph", "Syndrome", "Memory")[: 3 if memory else 2]):
            if k:
                self.need(",", "and the next input")
            self.input(kind)
        self.need(")", "after the inputs")

    def input(self, kind: str) -> str:
        """``g : Graph``, or ``g : Graph₂`` if each edge has at most two detectors."""
        name = self.kind("word", f"a name for the {kind.lower()}")
        self.need(":", "and what it is")
        if kind == "Graph" and (self.take("Graph₂") or self.take("Graph2")):
            self.pairs = True
        else:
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
        errors = ""
        if name == "steps":
            self.need("≤", "and the number of instructions")
            number = self.amount()
        elif name == "within":
            number = self.amount()
            if self.take("dB"):
                number = f"{number} dB"
        elif name == "corrects" and self.take("("):
            number = self.constant()
            self.need(")", "after the number")
        elif name == "corrects":
            errors = self.kind("word", "'(' and the number of edges, or a name for a set of edges")
            self.need("|", "and which sets of edges are meant, as in T | 2·weight(T) < g.distance")
            number = self.condition(errors)
        elif name not in self.allowed:
            self.fail(
                f"the promises are {listed(repr(p) for p in self.allowed)}, not {name!r}", token
            )
        said = Said(name, number, errors, place=token.place)
        return Promise(said, assumed, place=token.place)  # type: ignore[arg-type]
