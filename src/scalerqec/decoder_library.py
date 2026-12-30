"""Decoders whose specifications are proved for every graph, with derivations that people wrote.

The text of each one stands in ``written/``, with the invariants of its loops. ``DecoderProof/<Name>Text.lean`` has the same
program with the same invariants as a term, and ``DecoderProof/<Name>.lean`` the derivation with the rules of Hoare logic.
``Fewest`` is a program for every number of errors, so its text comes from a function, :mod:`scalerqec.decoder_fewest`.
:func:`of` finds out whether a program is one of them. Then its proof uses the theorems of this file in Lean, and the promises
that they are about hold for every graph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path

from . import decoder_fewest, decoder_proof
from . import decoder_names as names
from .decoder_names import Fact, Size
from .decoder_python import Read
from .decoder_tree import Array, Number, Program, tree
from .promises import Promise

WRITTEN = Path(__file__).with_name("written")
"""Where the texts are."""
_LAST = 1 << 32  # a name that no text has


def text(file: str) -> str:
    """A program that is shipped, with its comments."""
    return (WRITTEN / f"{file}.decoder").read_text(encoding="utf-8")


@dataclass(frozen=True)
class Theorem:
    """What is proved about one promise.

    Attributes:
        promise: The name of the promise, such as ``answers``.
        says: What it is in Lean, for a graph ``B``: a property of ``Promises.lean``. For a promise about errors only its name.
        premises: The premises after the first one, that it is the same program.
        name: The name of the theorem.
    """

    promise: str
    says: str
    premises: str
    name: str


@dataclass(frozen=True)
class ByHand:
    """A program with a derivation that people wrote.

    Attributes:
        file: The name of its text.
        lean: The name of its files in Lean, and of its namespace.
        theorems: What is proved, for each promise.
        goal: What holds at its end, for people. ``#`` is the name of the ghost with the correction.
        numbers: For ``Fewest`` its numbers ``K`` and ``q``. The derivation is for all of them.
    """

    file: str
    lean: str
    theorems: tuple[Theorem, ...]
    goal: str
    numbers: tuple[int, ...] = ()

    @property
    def term(self) -> str:
        """The program in Lean."""
        name = f"Named.{self.lean}.text"
        return f"({name} {' '.join(map(str, self.numbers))})" if self.numbers else name

    @cached_property
    def tree(self) -> Program:
        """The program."""
        if self.numbers:
            return Read(decoder_fewest.program(*self.numbers)).tree
        return tree(text(self.file))

    def same(self, program: Program) -> bool:
        """Whether this is the same program, with the same invariants. Its name and its promises can be others."""
        return all(
            getattr(self.tree, x) == getattr(program, x) for x in ("parts", "body", "answer")
        )

    def theorem(self, promise: Promise) -> Theorem | None:
        """What is proved about a promise. None if it is not one of the promises of the text."""
        theirs = [str(p) for p in self.tree.promises]
        if promise.assumed or str(promise) not in theirs:
            return None
        return next((t for t in self.theorems if t.promise == promise.name), None)


def _of(name: str, premises: str, promises: dict[str, tuple[str, str]]) -> tuple[Theorem, ...]:
    """The theorems of one file, which all have the same premises: for each promise the name of one, and what it says."""
    return tuple(
        Theorem(p, says, premises, f"Named.{name}.{of}") for p, (of, says) in promises.items()
    )


_CORRECTION = "∂# = old({s}) ∧ c = L(#) ∧ "


def _fewest(K: int, q: int) -> ByHand:
    """The search for at most ``K`` edges, with at most ``2^q`` edges at each detector."""
    return ByHand(
        "fewest",
        "Fewest",
        _of(
            "Fewest",
            "(by decide) (by decide) (by decide) (by decide +kernel) (by decide)",
            {
                "first": ("first", "First B.graph B.detectors"),
                "answers": ("answered", "Answered"),
            },
        ),
        _CORRECTION + "∀ T, ∂T = old({s}) → |#| < |T| ∨ (|#| = |T| ∧ # ≼ T)",
        (K, q),
    )


LIBRARY = (
    ByHand(
        "lightest",
        "Table",
        _of(
            "Table",
            "(by decide) (by decide)",
            {
                "lightest": ("lightest", "Lightest B.graph B.detectors"),
                "answers": ("answered", "Answered"),
                "corrects": ("corrects", "Right"),
            },
        ),
        _CORRECTION + "∀ T, ∂T = old({s}) → weight(#) ≤ weight(T)",
    ),
    ByHand(
        "likeliest",
        "Likeliest",
        _of(
            "Likeliest",
            "⟨by decide, by decide, by decide⟩",
            {
                "likeliest": (
                    "likeliest",
                    "Likeliest B.graph B.detectors B.graph.length 1073741824",
                ),
                "answers": ("answered", "Answered"),
            },
        ),
        "∀ o, ℙ[∂T = old({s}) ∧ L(T) = o] ≤ ℙ[∂T = old({s}) ∧ L(T) = c] + {g}.edges/2³⁰",
    ),
    _fewest(4, 3),
    ByHand(
        "elimination",
        "Elimination",
        _of(
            "Elimination",
            "(by decide)",
            {
                "lowest": ("lowest", "Lowest B.graph B.detectors fun _ => B.weight"),
                "answers": ("answered", "Answered"),
            },
        ),
        _CORRECTION + "∀ T, ∂T = old({s}) → ∀ e ∈ #, ∃ i ∈ T, {g}.weight[e] ≤ {g}.weight[i]",
    ),
    ByHand(
        "one_turn",
        "OneTurn",
        _of(
            "OneTurn",
            "",
            {"answers": ("answered", "Answered"), "corrects": ("one_error", "Right")},
        ),
        _CORRECTION + "∀ T, ∂T = old({s}) → ∀ e ∈ #, ∃ i ∈ T, key[e] ≤ key[i]",
    ),
    ByHand(
        "one_turn_sweep",
        "OneTurnSweep",
        _of("OneTurnSweep", "", {"answers": ("answered", "Answered")}),
        _CORRECTION + "∀ T, ∂T = old({s}) ∧ |{{e ∈ T | basis[e] = 0}}| ≤ 1 → |#| ≤ |T|",
    ),
)
"""The programs whose derivations are in the library."""


@cache
def of(program: Program) -> ByHand | None:
    """The program of the library that this one is."""
    arrays = [s.size for s in program.body if isinstance(s, Array) and isinstance(s.size, Number)]
    known: tuple[ByHand, ...] = LIBRARY
    if (
        len(arrays) == 5
    ):  # it can be the search for the fewest edges: K + 2 levels, and 2^q edges at a detector
        K, q = arrays[0].value - 2, arrays[3].value.bit_length() - 1
        known += (_fewest(K, q),) if decoder_fewest.proved(K, q) else ()
    return next((x for x in known if x.same(program)), None)


def outline(named: names.Block, correction: int | None) -> decoder_proof.Proof:
    """The program with its invariants, where behind those of a loop stands what is known before it and still true. The derivation
    in Lean is about this term.

    Args:
        named: The program with names.
        correction: The number of the ghost with the correction, if there is one.
    """
    syndrome = Fact("bit", (0, Fact("var", (_LAST,))))
    same = Fact("eq", (syndrome, Fact("old", (syndrome,))))
    every = Fact("all", (_LAST, Fact("num", (0,)), Fact("size", (Size(name="detectors"),)), same))
    wanted = [("var", 0)] + ([] if correction is None else [("bit", correction)])
    return decoder_proof.derive(named, frozenset(wanted), always=(every,))


def lean(which: ByHand, named: names.Block, correction: int | None) -> str:
    """The file ``<Name>Text.lean`` of a program. Lean compares it with the text."""
    if which.numbers:
        return _lean_for_all(which, decoder_proof.lean(outline(named, correction)))
    return f"""import DecoderProof.Corrected
/-!
# {which.lean}: the program and its invariants

`{which.file}.decoder` as a derivation, with a number for each name.  Python writes this term, and Lean compares it with the text.
-/
namespace DecoderProof.IR.Named.{which.lean}

/-- The program with the invariants of its loops.  Behind the invariants of a loop stands what is known before it and still true. -/
def text : Proof :=
{decoder_proof.lean(outline(named, correction))}

end DecoderProof.IR.Named.{which.lean}
"""


def _lean_for_all(which: ByHand, term: str) -> str:
    """The file ``FewestText.lean``: the term with ``K`` and ``q`` in the place of the numbers. All six numbers have to be different."""
    K, q = which.numbers
    said = {K: "K", K + 1: "(K + 1)", K + 2: "(K + 2)", 2**q: "(2 ^ q)", q: "q"}
    said[decoder_fewest.turns(K, 2**q)] = "(total K q)"
    if len(said) < 6 or min(said) < 3:
        raise ValueError("take other numbers: one of them means two things")
    general = re.sub(r"\(\.num (\d+)\)", lambda m: f"(.num {said.get(int(m[1]), m[1])})", term)
    return f"""import DecoderProof.Levels
/-!
# {which.lean}(K, q): the program and its invariants

The program of `decoder_fewest.py` as a derivation, with a number for each name, for every number `K` of edges and every `2^q` edges at a detector.  Python writes
this term, and Lean compares it with the text for the numbers of a decoder.
-/
namespace DecoderProof.IR.Named.{which.lean}
open Levels (total)

/-- The program with the invariants of its loops.  Behind the invariants of a loop stands what is known before it and still true. -/
def text (K q : Nat) : Proof :=
{general}

end DecoderProof.IR.Named.{which.lean}
"""


__all__ = ["LIBRARY", "ByHand", "Theorem", "lean", "of", "outline", "text"]
