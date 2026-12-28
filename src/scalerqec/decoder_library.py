"""Decoders whose specifications are proved for every graph, with derivations that people wrote.

The text of each one stands in ``written/``, with the invariants of its loops. ``DecoderProof/<Name>Text.lean`` has the same
program with the same invariants as a term, and ``DecoderProof/<Name>.lean`` the derivation with the rules of Hoare logic.
:func:`of` finds out whether a program is one of them. Then its proof uses the theorems of this file in Lean, and the promises
that they are about hold for every graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path

from . import decoder_names as names
from . import decoder_proof
from .decoder_names import Fact, Size
from .decoder_tree import Program, tree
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
    """

    file: str
    lean: str
    theorems: tuple[Theorem, ...]
    goal: str

    @property
    def text(self) -> str:
        """The program with its comments."""
        return text(self.file)

    @cached_property
    def tree(self) -> Program:
        """The program."""
        return tree(self.text)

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
    ByHand(
        "fewest",
        "Fewest",
        _of(
            "Fewest",
            "(by decide)",
            {
                "fewest": ("fewest", "Fewest B.graph B.detectors"),
                "answers": ("answered", "Answered"),
            },
        ),
        _CORRECTION + "∀ T, ∂T = old({s}) → |#| ≤ |T|",
    ),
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
)
"""The programs whose derivations are in the library."""


@cache
def of(program: Program) -> ByHand | None:
    """The program of the library that this one is."""
    return next((x for x in LIBRARY if x.same(program)), None)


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


__all__ = ["LIBRARY", "ByHand", "Theorem", "lean", "of", "outline", "text"]
