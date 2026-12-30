"""All decoders of ScaLERQEC, each with its specification, its whole program, and its proof.

    from scalerqec import decoders

    decoders.matching()                         # what it promises, and how this is known
    print(decoders.matching())                  # the whole program with it
    print(decoders.matching().review)           # in words, and what is left open
    print(decoders.matching().compiled)         # the machine code
    logical_error_rate(circuit, decoder=decoders.matching())

====================  ==============================  ================================================
``matching()``        `CertifiedMatching`             minimum-weight matching
``two_passes()``      `CertifiedCorrelated`           matching in two passes
``search()``          `CertifiedHypergraph`           the fewest errors, for errors of any size
``bp_osd()``          `CompiledBpOsd`                 belief propagation with ordered statistics
``blossom()``         a decoder from a text           minimum-weight matching, without search from outside
``union_find()``      a decoder from a text           clusters that grow, without search from outside
``elimination()``     a decoder from a text           ordered statistics decoding of order 0
``one_turn()``        a decoder from a text           BP+OSD with one turn
``one_turn_sweep()``  a decoder from a text           BP+OSD with one turn, and order 1
``fewest()``          a decoder from a text           all sets of at most four errors, the small ones first
``lightest()``        a decoder from a text           the lightest set of errors, from a table
``likeliest()``       a decoder from a text           the most likely answer, from a table
====================  ==============================  ================================================

:func:`decoder` reads what is printed, and texts of your own in the language of
:mod:`scalerqec.decoder_language`. :func:`outside` is for a decoder that was written elsewhere.

The first three check an answer. A search in C++ or Python, which nobody has to trust, proposes a
correction together with numbers that show that none is lighter. The program gets both in its memory
and refuses what is not right. The promises hold whatever is proposed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache, cached_property, partial
from typing import Any

import stim

from . import certified, specified
from .decoder_ir import Reader
from .decoder_language import (
    HeraldedProgram,
    WrittenDecoder,
    blossom,
    elimination,
    fewest,
    lightest,
    likeliest,
    one_turn,
    one_turn_sweep,
    union_find,
)
from .decoder_text import MemoryProgram, written
from .decoder_tree import Trees
from .language.shown import Text
from .promises import Promise, written_out
from .specified import Compiled, Rule, Specified

_SEARCH = (
    "how often c = ⊥. The correction comes from a program outside, and the decoder returns nothing if "
    "its own check refuses it. This has never been seen"
)
_MEMORY = (
    "that the tables in the memory are the graph of the circuit, and that they fit: the theorems are "
    "about graphs whose tables need less than 4 GB, with numbers below 2^32. This is tested, and so is "
    "the processor in the C++ engine that runs the code"
)


@dataclass(frozen=True)
class _Known:
    """How the text of a decoder and the theorems of the library belong together.

    Attributes:
        rules: The theorems, each with its file.
        premises: What the promises need: the graph, and that its tables fit into the memory.
        start: The decoder in Lean, with ``@`` for its program.
        same: The program of the library that the text means.
        proof: How the promises follow.
        opens: What the specification leaves open.
        logic: What is proved with the rules of Hoare logic on the program.
    """

    rules: tuple[tuple[str, str], ...]
    premises: str
    start: str
    same: str
    proof: str
    opens: tuple[str, ...]
    logic: str = f"{specified.LOGIC}. The program checks a proposal from outside, and this is about every c ≠ ⊥ that it returns"


_GRAPH = "{G : Graph} {n long : Nat} "
_OURS = {
    "Matching": _Known(
        (("Written", "Checker.matching"),),
        _GRAPH + "(h : Checker.ready G n long = true)",
        "Checker.decoder @ G n long",
        "Checker.program",
        "exact Checker.matching h",
        (
            "which one it takes if several corrections have the same weight",
            _SEARCH,
            _MEMORY,
        ),
    ),

    "TwoPass": _Known(
        (("Written", "Checker.two_passes"),),
        _GRAPH + "{R : List Rule} (h : Checker.readyTwice G n R long = true)",
        "Checker.decoderTwice @ G n R long",
        "Checker.twice",
        "exact Checker.two_passes h",
        (
            "a bound for the weight of C₂. The second pass has other weights, so c can differ from L(T) for few errors T",
            "which one it takes in each pass if several corrections have the same weight",
            _SEARCH,
            _MEMORY,
        ),
    ),
    "Search": _Known(
        (("Written", "Searched.lightest"),),
        "{G : Graph} {n m long : Nat} (one : 0 < m) (h : Searched.ready (G.scale m) n (m - 1) long = true)",
        "Searched.decoder @ (G.scale m) n (m - 1) long",
        "Searched.program",
        "exact Searched.lightest one h",
        (
            "which one it takes if several corrections have the same weight. By default every error "
            "weighs 1, and it should be the most likely one of them",
            _SEARCH.replace("This has never been seen", "It also has none if the search needs too much room"),
            _MEMORY,
        ),
    ),
    "BpOsd": _Known(
        (("Written", "Tabled.always"),),
        "{M : DecoderProof.BpOsd.Model} {n : Nat} (h : M.loaded.sized = true)",
        "Decoder.mk @ M.loaded.promising.start",
        "DecoderProof.BpOsd.program",
        "exact Tabled.always M.sound h n",
        (
            "everything about c: that c = L(C) for a set C of errors with ∂C = s, and how likely C is. "
            "They are those of the decoder \"bposd\" in all shots that were compared",
            "how long it takes. It has a limit of 2^64 - 1 turns",
            _MEMORY,
        ),
        "Nothing is proved about its answers",
    ),
}  # fmt: skip
_IN_LEAN = {
    "total": "@.Total n",
    "lightest": "@.Lightest G n",
    "two_passes": "@.TwoPasses G R n",
}
"""The promises as propositions of ``Promises.lean``, with ``@`` for the decoder."""


class OurDecoder(Specified):
    """One of the decoders whose text is in the folder ``written``.

    Attributes:
        given: Makes the decoder for a circuit.
        source: The tree of its text.
    """

    def __init__(self, name: str, given: Callable[[stim.DetectorErrorModel], Any]):
        """Use the functions of this module.

        Args:
            name: Its name in the text.
            given: See above.
        """
        self.name, self._known, self.given = name, _OURS[name], given
        self.source: MemoryProgram = written(name)
        self.promises: tuple[Promise, ...] = self.source.promises
        self.pairs = self.source.pairs
        self.inputs = f"(g : Graph{'₂' * self.pairs}, s : Syndrome, mem : Memory)"

    def __reduce__(self) -> tuple:
        return type(self), (self.name, self.given), {"doubt": self.doubt}

    def __call__(self, model: stim.DetectorErrorModel) -> Any:
        """The decoder for a circuit."""
        return self.given(model)

    @property
    def program(self) -> Text:
        """The whole program: the names, the parts, and the decoder at the end."""
        return Text(self.source.text)

    @cached_property
    def compiled(self) -> Compiled:
        """The machine code."""
        return Compiled(
            self.name,
            self.source.program(),
            certified.machine_code(self.name),
            "Compiled from the text here. That the proved compiler gives the same code, and that the text "
            "is the program of the theorems, is proved in .lean",
        )

    def way(self, promise: Promise) -> str:
        """All its promises are proved."""
        return specified.EVERY_GRAPH

    @property
    def rules(self) -> tuple[Rule, ...]:
        """The theorems that the proof uses."""
        return tuple(specified.rule(*r) for r in self._known.rules)

    @property
    def logic(self) -> str:
        """What is proved with the rules of Hoare logic on the program."""
        return self._known.logic

    @property
    def opens(self) -> tuple[str, ...]:
        """What the specification leaves open."""
        return self._known.opens

    @cached_property
    def lean(self) -> Text:
        """The tree of the text, node by node, the text that Lean makes of it, and the theorems."""
        known, code = self._known, ", ".join(map(str, self.compiled.code.tolist()))
        decoder = f"({known.start.replace('@', 'program')})"
        promises = " ∧\n      ".join(_IN_LEAN[p.name].replace("@", decoder) for p in self.promises)
        return Text(f"""import DecoderProof.Written
import DecoderProof.Memory
/-! {self.name}: its promises -/
set_option autoImplicit false
open DecoderProof DecoderProof.IR

namespace Text

/-- The tree of the text. -/
def written : Memory.Decoder := {self.source.lean()}

-- Lean prints the tree. This is the text, without its comments.
#guard written.text = "{self.source}"

def program : Stmt := {known.same}

/-- This is what the text means. `Memory.lean` says how. -/
theorem same : written.program = some program := by decide +kernel

/-- {self._first} -/
theorem promises {known.premises} :
    {promises} := by
  {known.proof}

/-- This is its machine code. The compiler is proved. -/
theorem machine : program.words = [{code}] := by decide +kernel

end Text
#print axioms Text.same
#print axioms Text.promises
#print axioms Text.machine
""")


@cache
def _matching(one_basis: bool) -> OurDecoder:
    given = certified.CertifiedOneBasis if one_basis else certified.CertifiedMatching
    return OurDecoder("Matching", given)


def matching(one_basis: bool = False) -> OurDecoder:
    """Minimum-weight matching with a check of every answer. ``decoder="matching"`` is the same.
    ``"certified"``, too, for circuits that suit matching. This one is only matching: like
    ``"pymatching"``, it ignores a part of an error that flips an observable and no detector.

    With ``one_basis``, or ``decoder="matching on one basis"``, the program gets only the detectors
    that the matching graph connects with an observable, such as those of the Z checks for Z̄.
    """
    return _matching(one_basis)


@cache
def two_passes(by_basis: bool = False) -> OurDecoder:
    """Matching in two passes with a check of both. An error is split into the parts that Stim gives,
    as for ``"correlated"``, or into parts of one basis, as for ``"correlated_by_basis"``.
    """
    given = certified.CertifiedByBasis if by_basis else certified.CertifiedCorrelated
    return OurDecoder("TwoPass", given)


def _search(model: stim.DetectorErrorModel) -> Any:
    from .decoding import certified_search

    return certified_search()(model)


@cache
def search() -> OurDecoder:
    """The fewest errors, for errors that flip any number of detectors, with a check of every answer."""
    return OurDecoder("Search", _search)


def bp_osd(**options: Any) -> OurDecoder:
    """BP+OSD as one program. The options are those of :class:`scalerqec.bp_osd.BpOsd`."""
    return OurDecoder("BpOsd", partial(certified.CompiledBpOsd, **options))


def with_heralds(
    written: WrittenDecoder, heralds: Iterable[int] | Callable[[list[float]], bool] | None = None
) -> Callable[[stim.DetectorErrorModel], HeraldedProgram]:
    """A decoder from a text that uses heralds, such as those of erasures:

        logical_error_rate(circuit, decoder=decoders.with_heralds(decoders.union_find()))

    A circuit says which detectors are heralds with a tag: ``DETECTOR[herald] rec[-1]``. Without the
    tag, those of ``HERALDED_ERASE`` are found by themselves, unless Stim cannot split the errors of
    the circuit into edges. ``heralds`` tells them, too: their numbers, or a function that says it
    for the coordinates of a detector.
    What heralds tell is in the weights, and every shot has its own: see
    :class:`scalerqec.decoder_language.HeraldedProgram`. ``two_passes()`` uses heralds by itself.
    """
    if not isinstance(written, WrittenDecoder):
        raise TypeError(
            "with_heralds takes a decoder in the language of scalerqec.decoder_language, such as "
            f"decoders.union_find(), not {type(written).__name__}"
        )
    return partial(HeraldedProgram, written, heralds=heralds)


class _Outside(Trees):
    """Reads ``decoder Name (g : Graph, s : Syndrome) ⊨ { any s } ↦ { … } ≔ outside``."""

    def __init__(self, text: str):
        super().__init__(text)
        self.need("decoder", "at the start")
        self.name = self.kind("word", "the name of the decoder")
        self.inputs()
        self.graph, _ = self._names
        start = self.now
        self.promises = self.read_promises()
        for p in self.promises:
            if (
                p.name in ("total", "steps", "fewest", "first", "lowest", "likeliest")
                and not p.assumed
            ):
                self.fail(
                    f"nobody can prove or check {p} of a program outside: write 'assume {p}'", start
                )
        self.need("≔", "after the promises")
        if not self.take("outside"):
            raise self.expected("'outside'")
        self.end("the text")


class OutsideDecoder(Specified):
    """A decoder that was not written here, with a specification that is checked while it runs.

    Attributes:
        given: The decoder: whatever :class:`scalerqec.Decoder` takes.
    """

    def __init__(self, text: str, given: Any):
        """See :func:`outside`."""
        read = _Outside(text)
        self._text, self.given = written_out(text, read, map(str, read.promises)), given
        self.name, self.promises, self.pairs = read.name, read.promises, read.pairs
        self.inputs = f"(g : Graph{'₂' * self.pairs}, s : Syndrome)"

    def __reduce__(self) -> tuple:
        return type(self), (self._text, self.given), {"doubt": self.doubt}

    @property
    def program(self) -> Text:
        """The text. The program itself is somewhere else."""
        return Text(self._text)

    @property
    def compiled(self) -> Compiled:
        """There is none.

        Raises:
            ValueError: always.
        """
        raise ValueError(
            f"{self.name} is a program outside of ScaLERQEC, so there is no code to show"
        )

    @property
    def opens(self) -> tuple[str, ...]:
        """What the specification leaves open."""
        weights = "the weights are those of PyMatching for the error model that the decoder gets"
        return (
            "everything about the program itself. Only its answers are seen, and nothing is proved",
            "the set C behind an answer c. One sees only c, and in most codes every c is L(C) for some C with ∂C = s",
            *((weights,) if {p.name for p in self.promises} & {"lightest", "within"} else ()),
        )

    def __call__(self, model: stim.DetectorErrorModel) -> Any:
        """The decoder for a circuit, with the checks."""
        from .decoding import Decoder

        return Decoder(model, self)


def outside(text: str, decoder: Any) -> OutsideDecoder:
    """Give a decoder from outside a specification. Every answer is checked while it runs::

        blossom = outside(
            "decoder PyMatching (g : Graph₂, s : Syndrome) ⊨ lightest ≔ outside", "pymatching"
        )
        logical_error_rate(circuit, decoder=blossom)

    An answer that breaks a promise is counted, and the result says how many there were. It is still
    the answer of this decoder, so the logical error rate is not changed.

    Args:
        text: The specification. It can have the formulas of :mod:`scalerqec.promises`, or their short words
            ``explains``, ``lightest``, ``within k dB`` and ``corrects(t)``, and everything after the word ``assume``.
        decoder: Everything that :class:`scalerqec.Decoder` takes: a name such as ``"pymatching"``, a
            decoder of sinter or ldpc, or a function that builds one.

    Raises:
        LanguageError: if there is an error in the text.
    """
    return OutsideDecoder(text, decoder)


def decoder(text: str) -> Specified:
    """Read a decoder from its text: one of your own, or one of this module as ``print`` shows it.

    ``decoder(str(x)) == x`` is true for all of them. The numbers and options of a decoder stand in a
    comment and are not read, so for ``bp_osd(iterations=10)`` the result is ``bp_osd()``.

    Raises:
        LanguageError: if there is an error in the text. The message has the line and the column.
        ValueError: if a part of the decoder is not in the text.
    """
    words = [t.text for t in Reader(text).all]
    if "outside" in words[-2:]:
        name = _Outside(text).name
        raise ValueError(
            f"the program {name} is not in this text: scalerqec.decoders.outside(text, program) puts both together"
        )
    head = words[words.index("decoder") :] if "decoder" in words else []
    if "Memory" not in head[: head.index(")") if ")" in head else 0]:
        return WrittenDecoder(text)
    read = MemoryProgram(text)
    makers = (matching, two_passes, search, bp_osd)
    for made in (make() for make in makers):
        if made.name == read.name and made._signs == tuple(words):
            return made
    raise ValueError(
        f"this text of {read.name} is not one of scalerqec.decoders. A program with 'mem : Memory' also "
        "needs somebody who fills its memory, and only for theirs this is known"
    )


def ours() -> tuple[Specified, ...]:
    """All of them."""
    given = matching(), two_passes(), search(), bp_osd()
    return (
        *given,
        blossom(),
        union_find(),
        elimination(),
        one_turn(),
        one_turn_sweep(),
        fewest(),
        lightest(),
        likeliest(),
    )


__all__ = [
    "OurDecoder",
    "OutsideDecoder",
    "WrittenDecoder",
    "blossom",
    "bp_osd",
    "decoder",
    "elimination",
    "fewest",
    "lightest",
    "likeliest",
    "matching",
    "one_turn",
    "one_turn_sweep",
    "ours",
    "outside",
    "search",
    "two_passes",
    "union_find",
    "with_heralds",
]
