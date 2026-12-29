"""What a decoder can promise, and how it is written.

A promise stands after ``⊨``. Its meaning is a proposition in Lean about the runs of the program
(``written/lean/DecoderProof/Promises.lean``), and nothing in it depends on how it is proved.

Each promise about the answer is a formula ``{ before } ↦ { after }``. ``c`` is what the program returns, and
``c = ⊥`` says that it returns nothing. ``T`` and ``C`` are sets of edges, which are the errors of a circuit. ``∂T``
is the syndrome of ``T``, and ``L(T)`` are the logical operators that ``T`` flips (`MEANT`)::

    ∀ T, |T| ≤ 1: { s = ∂T } ↦ { c = L(T) }
    { any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) }
    { any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) }

If a condition says more than one thing about the graph, this part can have a name, ``G(g)``, and stand behind the promises::

    ∀ T, 2·|T| < g.edges ∧ G(g): { s = ∂T } ↦ { c = L(T) }
    where G(g) ≔ g.edges = g.detectors + 1 ∧ ∀ d < g.detectors, g.near[d] = {d, d + 1}

The formula is what every print shows. A person who writes a text can use a short word for it:

==================  ==============================================================================
``corrects T | φ``  ``∀ T, φ: { s = ∂T } ↦ { c = L(T) }``, for every condition ``φ`` about ``T`` and about
                    the graph, such as ``2·weight(T) < g.distance``
``corrects(t)``     the same with the condition ``|T| ≤ t``
``answers T | φ``   ``∀ T, φ: { s = ∂T } ↦ { c ≠ ⊥ }``: the decoder returns something. The other formulas are true, too, for
                    a decoder that never returns anything
``explains``        the second formula above
``lightest``        the third one
``within k``        the third one with ``weight(C) ≤ weight(T) + k``, in the units of the weights, or
                    ``within k dB``
``fewest``          ``{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }``: no other set has fewer edges
``first``           ``{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| < |T| ∨ (|C| = |T| ∧ C ≼ T) }``: ``C`` is
                    the first of the smallest sets, in the order of a search. ``fewest`` is true, too
``lowest``          ``{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → ∀ e ∈ C, ∃ i ∈ T, g.weight[e] ≤
                    g.weight[i] }``: no other set has a lighter heaviest edge
``likeliest(k)``    ``{ any s } ↦ { c = ⊥ ∨ ∀ o, ℙ[∂T = s ∧ L(T) = o] ≤ ℙ[∂T = s ∧ L(T) = c] + k/2³⁰ }``: no answer is more
                    likely than ``c``, up to the error of the numbers with 32 bits
``two_passes``      for matching in two passes: ``C₁`` is a lightest set for the syndrome, and ``C₂`` one for the weights
                    that ``C₁`` has lowered. ``c = L(C₂)``
==================  ==============================================================================

Two more promises are words. ``total``: for every syndrome the program ends and never leaves its memory. ``steps ≤ n``: it
ends after at most ``n`` instructions.

``C ≼ T`` says that ``C`` comes before ``T`` in the order of a search, or is the same set. Take the first detector that is lit
in ``s``, and in each of the two sets the edge there with the smallest number. If these are two edges, the set with the smaller number
comes first. If they are the same edge, take it out of both sets, and compare what is left in the same way.

``g.distance`` is the weight of the lightest set of edges that flips a logical operator and no detector. If
there is no such set, every number is below it. If all edges have the same weight, ``2·weight(T) <
g.distance`` is the usual ``2t < d``. For other weights it is not, and then the formula with ``|T| ≤ t`` and ``2t < d``
is false in general, also for matching. :mod:`scalerqec.corrects` has the conditions that can stand there.

With ``assume`` before it, a promise is not proved, and this is printed wherever the decoder is used. There can be
several promises about sets ``T``: ``corrects(0), assume corrects(2)``.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, NoReturn

from .decoder_ir import Reader
from .language import expressions
from .language.reader import cleaned
from .language.shown import listed
from .language.source import Node, Place

PROMISES = (
    *("total", "steps ≤ n", "explains", "lightest", "within k", "two_passes"),
    *(
        "fewest",
        "first",
        "lowest",
        "likeliest(k)",
        "answers T | …",
        "corrects T | …",
        "corrects(t)",
    ),
)
WITH_MEMORY = tuple(
    p for p in PROMISES if p not in ("fewest", "first", "lowest", "likeliest(k)", "answers T | …")
)
"""Those that a program with a memory can have, where somebody proposes the correction."""

MOST_SETS = 50_000
"""For ``corrects``, so many sets of edges are tried at most when a decoder is made for a circuit."""

_SOME = "{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C)"
_LEAST = " ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T)"
FORMULAS = {
    "explains": f"{_SOME} }}",
    "lightest": f"{_SOME}{_LEAST} }}",
    "within": f"{_SOME}{_LEAST} + # }}",
    "fewest": f"{_SOME} ∧ ∀ T, ∂T = s → |C| ≤ |T| }}",
    "first": f"{_SOME} ∧ ∀ T, ∂T = s → |C| < |T| ∨ (|C| = |T| ∧ C ≼ T) }}",
    "lowest": f"{_SOME} ∧ ∀ T, ∂T = s → ∀ e ∈ C, ∃ i ∈ T, g.weight[e] ≤ g.weight[i] }}",
    "likeliest": "{ any s } ↦ { c = ⊥ ∨ ∀ o, ℙ[∂T = s ∧ L(T) = o] ≤ ℙ[∂T = s ∧ L(T) = c] + #/2³⁰ }",
    "two_passes": (
        "{ any s } ↦ { c = ⊥ ∨ ∃ C₁ C₂, ∂C₁ = s ∧ ∂C₂ = s ∧ c = L(C₂) ∧ "
        "∀ T, ∂T = s → weight(C₁) ≤ weight(T) ∧ weight(C₂ | C₁) ≤ weight(T | C₁) }"
    ),
}
"""What the short words mean, with ``s`` for the syndrome, ``g`` for the graph and ``#`` for the number."""
BEFORE, AFTER = "{ s = ∂T }", "{ c = L(T) }"
"""The two sides of the promise about every set ``T`` with some condition."""
FORMS = (
    f"∀ T, φ: {BEFORE} ↦ {AFTER}",
    f"∀ T, φ: {BEFORE} ↦ {{ c ≠ ⊥ }}",
    *(f.replace("#", "k") for f in FORMULAS.values()),
)
"""All formulas that can be promised."""
TAKEN = ("c", "C", "L", "T")
"""These names have a meaning in the formulas."""


def specified(head: str, promises: Iterable[str], where: str = "") -> str:
    """The first line of a decoder with its promises. Each has a line of its own if they do not fit. ``where`` is
    the definition of a name in them, such as ``G(g) ≔ g.edges < 100``.
    """
    if where:
        return f"{specified(head, promises)}\n{textwrap.indent(f'where {where}', '    ')}"
    texts = [*promises]
    line = ", ".join(texts)
    if not texts:
        return head
    if len(head) + len(line) < 95:
        return f"{head} ⊨ {line}"
    return f"{head}\n    ⊨ " + ",\n      ".join(texts)


_MEANT = (
    ("∂", "(∂T)[v] = ⊕ e ∈ g.near[v], T[e]"),
    (r"L\(", "L(T) = ⊕ e < g.edges, T[e]·g.flips[e]"),
    (" ∈ C,", "e ∈ T says T[e] = 1"),
    (r"\|\w+\|", "|T| = Σ e < g.edges, T[e]"),
    (r"\|∂\w+\|", "|∂T| = Σ v < g.detectors, (∂T)[v]"),
    (
        "≼",
        "C ≼ T says that C comes before T in the order of a search: take the first detector that is lit in s, and in each of the "
        "two sets the edge there with the smallest number. The set with the smaller one comes first. If it is the same edge, take it "
        "out of both sets, and compare what is left in the same way",
    ),
    (r"weight\(", "weight(T) = Σ e < g.edges, T[e]·g.weight[e]"),
    (r" \| C₁\)", "weight(T | C₁) is this sum with the weights that C₁ has lowered"),
    (
        r"\.distance",
        "g.distance is the least weight(T) with ∂T = 0 and L(T) ≠ 0, ∞ if there is none",
    ),
    (
        "ℙ",
        "in ℙ[…], each edge e is in T with probability g.chance[e]/2³², whatever the other edges do",
    ),
    ("c [=≠] ", "c is what the program returns, ⊥ if nothing"),
)


def meant(text: str, graph: str = "g") -> list[str]:
    """What the signs in some promises mean: a definition for each of them."""
    return [says.replace("g.", f"{graph}.") for sign, says in _MEANT if re.search(sign, text)]


@dataclass(frozen=True)
class Said(Node):
    """What is promised.

    Attributes:
        name: Its short word, such as ``corrects``.
        number: What stands in ``steps ≤ n`` or ``within k``. For ``corrects`` it is the condition about ``T``.
        errors: The name ``T`` of the set of edges in ``corrects T | …``, or "".
        syndrome: The name of the syndrome in the text.
        graph: The name of the graph in it.
    """

    name: str
    number: Any = None
    errors: str = ""
    syndrome: str = field(default="s", compare=False)
    graph: str = field(default="g", compare=False)

    def __str__(self) -> str:
        return self.shown(str(self.number))

    def shown(self, number: str) -> str:
        """The formula with this text for the number, or for the condition."""
        T, s = self.errors, self.syndrome
        if T:
            after = f"c = L({T})" if self.name == "corrects" else "c ≠ ⊥"
            return f"∀ {T}, {number}: {{ {s} = ∂{T} }} ↦ {{ {after} }}"
        if self.name in FORMULAS:
            formula = FORMULAS[self.name].replace("g.", f"{self.graph}.")
            return formula.replace(" s ", f" {s} ").replace("#", number)
        return f"steps ≤ {number}" if self.name == "steps" else self.name


class Promise(expressions.Promise):
    """A part of the specification of a decoder."""

    of: Said  # type: ignore[assignment]

    @property
    def name(self) -> str:
        """Its short word."""
        return self.of.name

    @property
    def number(self) -> Any:
        """What stands in ``steps ≤ n`` or ``within k``, or the condition of ``corrects T``."""
        return self.of.number

    @property
    def errors(self) -> str:
        """The name of the set of edges in ``corrects T | …``, or ""."""
        return self.of.errors

    def shown(self, number: str) -> str:
        """The promise with this text for the number, or for the condition."""
        return f"{'assume ' * self.assumed}{self.of.shown(number)}"


class Heading(Reader):
    """Reads the first line of a decoder: ``(g : Graph, s : Syndrome) ⊨ total, explains``."""

    allowed: tuple[str, ...] = WITH_MEMORY
    """What can be promised in this language."""
    pairs = False
    """Whether the text says ``Graph₂``."""
    syndrome, of = "s", "g"
    """The names of the syndrome and of the graph."""
    short = False
    """Whether a promise is written with its short word."""
    between: tuple[Place, Place] | None = None
    """Where the promises begin, and what comes after them."""

    def amount(self) -> Any:
        """The number in a promise. A language with sizes of the graph has more than numbers."""
        return self.constant()

    def condition(self, errors: str) -> Any:
        """What stands after ``corrects T |``. A language with sizes of the graph has more such conditions."""
        for sign in ("|", errors, "|", "≤"):
            self.need(sign, f"in the condition |{errors}| ≤ t, the only one that is possible here")
        return self.few(errors, self.constant())

    @staticmethod
    def few(errors: str, most: int) -> Any:
        """The condition ``|T| ≤ t``."""
        from .decoder_tree import Binary, Length, Name, Number

        return Binary("≤", Length(Name(errors)), Number(most))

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
        if self.now.text in TAKEN:
            self.fail(
                f"{self.now.text!r} has a meaning in the promises, so no input can have this name"
            )
        name = self.kind("word", f"a name for the {kind.lower()}")
        self.need(":", "and what it is")
        if kind == "Graph" and (self.take("Graph₂") or self.take("Graph2")):
            self.pairs = True
        else:
            self.need(kind, "after the colon")
        if kind == "Syndrome":
            self.syndrome = name
        elif kind == "Graph":
            self.of = name
        return name

    def read_promises(self) -> tuple[Promise, ...]:
        """What stands after ⊨, or nothing."""
        if not self.take("⊨"):
            return ()
        start = self.now.place
        found = self.many(self.promise)
        self.between = start, self.now.place
        names = [str(p.of) if p.errors else p.name for p in found]
        if twice := [str(p.of) for p, name in zip(found, names) if names.count(name) > 1]:
            self.fail(f"{twice[0]} is promised twice")
        return found

    def promise(self) -> Promise:
        """One of `PROMISES`, or its formula, perhaps with ``assume`` before it."""
        token, assumed = self.now, self.take("assume")
        name, number, errors = self.by_formula() if self.now.text in ("∀", "{") else self.by_word()
        said = Said(name, number, errors, self.syndrome, self.of, place=token.place)
        return Promise(said, assumed, place=token.place)  # type: ignore[arg-type]

    def by_word(self) -> tuple[str, Any, str]:
        """A promise that is written with its short word: its name, its number and its set of errors."""
        token, name = self.now, self.kind("word", "a promise")
        if name == "steps":
            self.need("≤", "and the number of instructions")
            return name, self.amount(), ""
        self.short |= name != "total"
        if name == "within":
            return name, self.more(), ""
        if name == "corrects" and self.take("("):
            most = self.constant()
            self.need(")", "after the number")
            return name, self.few("T", most), "T"
        if name == "likeliest" and "likeliest(k)" in self.allowed:
            self.need("(", "and the number k of the error k/2³⁰")
            error = self.amount()
            self.need(")", "after the number")
            return name, error, ""
        if name == "corrects" or (name == "answers" and "answers T | …" in self.allowed):
            errors = self.set_of_edges("'(' and the number of edges, or a name for a set of edges")
            self.need("|", "and which sets of edges are meant, as in T | 2·weight(T) < g.distance")
            return name, self.condition(errors), errors
        if name not in self.allowed:
            self.fail(
                f"the promises are {listed(repr(p) for p in self.allowed)}, not {name!r}", token
            )
        return name, None, ""

    def set_of_edges(self, what: str) -> str:
        """A name for a set of edges."""
        token, name = self.now, self.kind("word", what)
        if name in ("c", "L", self.syndrome):
            self.fail(f"{name!r} has a meaning here already", token)
        return name

    def more(self) -> Any:
        """The number in ``within k``: ``3``, or ``3 dB``."""
        number = self.constant()
        return f"{number} dB" if self.take("dB") else number

    def by_formula(self) -> tuple[str, Any, str]:
        """The same for one that is written as a formula."""
        if self.take("∀"):
            errors = self.set_of_edges("a name for a set of edges")
            self.need(
                ",", "and which sets are meant, as in ∀ T, |T| ≤ 1: { s = ∂T } ↦ { c = L(T) }"
            )
            number = self.condition(errors)
            self.like(f": {{ s = ∂ {errors} }} ↦ {{ c", {errors: errors})
            if "answers T | …" in self.allowed and self.take("≠"):
                self.like("⊥ }", {})
                return "answers", number, errors
            self.like(f"= L ( {errors} ) }}", {errors: errors})
            return "corrects", number, errors
        names: dict[str, str] = {}
        self.like("{ any s } ↦ { c = ⊥ ∨", names)
        if self.now.text == "∀" and "likeliest(k)" in self.allowed:
            self.like("∀ o , ℙ [ ∂ T = s ∧ L ( T ) = o ] ≤ ℙ [ ∂ T = s ∧ L ( T ) = c ] +", names)
            error = self.amount()
            self.like("/ 2 ^ 30 }", names)
            return "likeliest", error, ""
        self.like("∃ C", names)
        if self.now.text != ",":
            self.like(
                "C₂ , ∂ C = s ∧ ∂ C₂ = s ∧ c = L ( C₂ ) ∧ ∀ T , ∂ T = s → "
                "weight ( C ) ≤ weight ( T ) ∧ weight ( C₂ | C ) ≤ weight ( T | C ) }",
                names,
            )
            if "two_passes" not in self.allowed:
                self.no_rules()
            return "two_passes", None, ""
        self.like(", ∂ C = s ∧ c = L ( C )", names)
        if self.take("}"):
            return "explains", None, ""
        self.like("∧ ∀ T , ∂ T = s →", names)
        if self.now.text == "∀" and "lowest" in self.allowed:
            self.like("∀ e ∈ C , ∃ i ∈ T , g . weight [ e ] ≤ g . weight [ i ] }", names)
            return "lowest", None, ""
        if self.now.text == "|" and "fewest" in self.allowed:
            self.like("| C |", names)
            if "first" in self.allowed and self.take("<"):
                self.like("| T | ∨ ( | C | = | T | ∧ C ≼ T ) }", names)
                return "first", None, ""
            self.like("≤ | T | }", names)
            return "fewest", None, ""
        self.like("weight ( C ) ≤ weight ( T )", names)
        more = self.more() if self.take("+") else None
        self.need("}", "after the formula")
        return ("lightest", None, "") if more is None else ("within", more, "")

    def like(self, form: str, names: dict[str, str]) -> None:
        """Goes on if these signs are there. ``C``, ``C₂``, ``T``, ``e``, ``i`` and ``o`` can be any names, ``s`` is the
        syndrome and ``g`` the graph.
        """
        given = {"s": self.syndrome, "g": self.of}
        for sign in form.split():
            token = self.now
            if sign in ("C", "C₂", "T", "e", "i", "o") and sign not in names:
                what = "a name for a set of edges" if sign in ("C", "C₂", "T") else "a name"
                name = self.kind("word", what)
                if name in (*names.values(), "c", "L", *given.values()):
                    self.fail(f"{name!r} has a meaning here already", token)
                names[sign] = name
            elif not self.take(names.get(sign, given.get(sign, sign))):
                self.no_rules()

    def no_rules(self) -> NoReturn:
        """The formula is none of `FORMS`."""
        self.fail(
            f"from {self.now.text!r} on, this is an assertion for which there are no proof rules yet. There are rules for\n  "
            + "\n  ".join(FORMS)
        )


def written_out(text: str, heading: Heading, promises: Iterable[str], where: str = "") -> str:
    """The text of a decoder with the formula in the place of each short word. The rest stays as it is, also the comments.
    The ``promises`` are their formulas, and ``where`` is for `specified`.
    """
    if heading.between is None or not heading.short:
        return text
    text = cleaned(text)
    starts = [0, *(m.end() for m in re.finditer("\n", text))]
    first, last = (starts[p.line - 1] + p.column - 1 for p in heading.between)
    before, after = text[:first].rstrip().removesuffix("⊨").removesuffix("|=").rstrip(), text[last:]
    line = before.rpartition("\n")[2]
    return f"{before[: len(before) - len(line)]}{specified(line, promises, where)} {after}"


__all__ = [
    "AFTER",
    "BEFORE",
    "FORMS",
    "FORMULAS",
    "MOST_SETS",
    "PROMISES",
    "WITH_MEMORY",
    "Heading",
    "Promise",
    "Said",
    "meant",
    "specified",
    "written_out",
]
