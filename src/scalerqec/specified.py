"""What every decoder with a specification has: the interface of :mod:`scalerqec.language`.

=================  =================================================================================
``print(x)``       all of it as one text, and in a comment how the promises are known.
                   :func:`scalerqec.decoders.decoder` reads this text again
``x`` alone        in Python and Jupyter: the specification, and how it is known
``x.spec``         its name, what it gets, and after ⊨ what it promises. This is what people review
``x.review``       the same in words, and what is left open
``x.program``      the whole program
``x.proof``        for each promise how it is known. ``x.proof.status`` says it in one line
``x.check()``      asks Lean now
``x.compile()``    itself, as all functions use it, or the error `Unproved`. With ``unproved=True``
                   it is used without a proof, and every result says so
``x.rules``        the theorems that are used, with what they need
``x.compiled``     the machine code, and how it follows from the program
``x(model)``       the decoder for a circuit
=================  =================================================================================

:mod:`scalerqec.decoders` has all decoders of ScaLERQEC in this form.
"""

from __future__ import annotations

import re
from abc import abstractmethod
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from functools import cache, cached_property, partial
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import stim

from . import decoder_ir as ir
from .language.checked import Checked, Unproved, brief
from .language.lean import Library
from .language.shown import Shown, Text, listed, with_comment
from .promises import MOST_SETS, Promise

FOLDER = Path(__file__).with_name("written")
"""The texts of our decoders, and the records of their proofs."""
RULES = Library(
    "DecoderProof",
    files=("Settled", "Meant", "Written", "LoadQuick", "UnionFind", "Corrected"),
    records=FOLDER / "proofs.json",
    project="src/scalerqec/written/lean",
    sources=FOLDER / "lean",
    memory=6000,
)
"""The logic of DecoderIR, its compiler, and what our decoders promise, in Lean."""

EVERY_GRAPH = "proved for every graph"
LOGIC = "Hoare logic on the program: each loop has an invariant"
EACH_GRAPH = "checked once for each graph"
EACH_SHOT = "checked in every shot"
ASSUMED = "ASSUMED"
_SHORT = 40  # what is said about a longer promise is in the next line


@dataclass(frozen=True)
class Rule(Shown):
    """A theorem of the library: what it says in words, and its statement in Lean with all premises.

    Attributes:
        name: Such as ``Checker.matching``.
        says: Its description.
        statement: The premises, a colon and the conclusion.
        file: Where it is in ``written/lean``.
    """

    name: str
    says: str
    statement: str
    file: str

    @property
    def text(self) -> str:
        """All of it."""
        return f"{self.name}   -- {self.file}\n{self.says}\n\n  {self.statement}"


@cache
def rule(file: str, name: str) -> Rule:
    """A theorem of the library, read from its file."""
    text = (FOLDER / "lean" / "DecoderProof" / f"{file}.lean").read_text(encoding="utf-8")
    found = re.search(
        rf"/--((?:(?!-/).)*)-/\s*theorem {re.escape(name.rsplit('.', maxsplit=1)[-1])}\b(.*?) :=",
        text,
        re.DOTALL,
    )
    if found is None:
        raise ValueError(f"there is no theorem {name} in {file}.lean")
    says = re.sub(r"\s+", " ", found[1].replace("**", "")).strip()
    return Rule(name, says, found[2].strip(), f"DecoderProof/{file}.lean")


@dataclass(frozen=True)
class Compiled(Shown):
    """The machine code of a program.

    Attributes:
        name: The name of the decoder.
        ir: The program in DecoderIR, without names.
        code: The RV32IM instructions, as 32-bit words.
        how: How we know that the code does what the program says.
    """

    name: str
    ir: ir.Block
    code: np.ndarray
    how: str

    @property
    def text(self) -> str:
        """The code with an assembly listing. The registers x9 to x31 are the variables."""
        from .certified import digest

        rows = zip(self.code.tolist(), ir.instructions(self.ir), strict=True)
        lines = [f"{4 * at:6x}  {word:08x}  {_shown(i)}" for at, (word, i) in enumerate(rows)]
        head = f"{self.name}: {len(self.code)} RV32IM instructions, SHA-256 {digest(self.code)}"
        return "\n".join([head, self.how, "", *lines])


def _shown(i: ir.Ins) -> str:
    """An instruction as in an assembly listing. Jumps say how many instructions they go on."""
    name, *x = i
    if name in ("lw", "sw"):
        value, base = (x[0], x[1]) if name == "lw" else (x[1], x[0])
        return f"{name:<6}x{value}, {x[2]}(x{base})"
    if name == "jump":
        return f"j     {x[0]:+d}"
    if name == "beq":
        return f"beq   x{x[0]}, x{x[1]}, {x[2]:+d}"
    if not x:
        return name
    last = str(x[-1]) if name.endswith("i") else f"x{x[-1]}"
    return f"{name:<6}{', '.join([*(f'x{r}' for r in x[:-1]), last])}"


def _meaning(p: Promise) -> str:
    """What a promise says, in words."""
    n = p.number
    if p.errors:
        said = (
            f"if {p.errors} is a set of edges that satisfies the condition, and just these edges have happened, there "
            "is an answer, and it is right"
        )
        if ".distance" not in str(n):
            return said
        return (
            f"{said}. The distance is the weight of the lightest set of edges that flips an observable and no detector. "
            "If there is none, every number is below it. If all weights are equal, less than half of it is the usual "
            "rule about the number of errors"
        )
    if p.name == "corrects" and str(n) == "0":
        return "if nothing has fired, the answer is that nothing has happened"
    return {
        "total": "for every syndrome the program stops, with an answer or without one",
        "steps": f"it stops after at most {n} instructions",
        "explains": "every answer belongs to a correction that flips the detectors that fired",
        "lightest": "no other correction of these detectors weighs less than this one",
        "within": f"no other correction of these detectors is lighter by more than {n}",
        "two_passes": "it is a lightest one for weights that another lightest correction has lowered",
        "corrects": f"if at most {n} edges have happened, there is an answer, and it is right",
    }[p.name]


Own = TypeVar("Own", bound="Specified")


class Specified(Shown):
    """A decoder with a specification. See the top of this file.

    Attributes:
        name: Its name.
        inputs: What it gets, such as ``(g : Graph, s : Syndrome)``.
        promises: What stands after ⊨.
        given: What makes the decoder for a circuit, if the program alone does not.
        graph_name: The name of the graph in it.
        pairs: Whether it takes a ``Graph₂``, where each edge has at most two detectors. In a ``Graph`` each error of
            the circuit is one edge.
    """

    name: str
    graph_name: str = "g"
    pairs: bool = True
    inputs: str = "(g : Graph₂, s : Syndrome)"
    promises: tuple[Promise, ...] = ()
    given: Any = None
    doubt: str = ""
    """What nobody has proved about it, if it is used in spite of that: see `compile`."""

    @property
    @abstractmethod
    def program(self) -> Text:
        """The whole program."""

    @property
    @abstractmethod
    def compiled(self) -> Compiled:
        """The machine code."""

    @abstractmethod
    def __call__(self, model: stim.DetectorErrorModel) -> Any:
        """The decoder for a circuit."""

    @property
    def lean(self) -> Text:
        """What Lean checks, or nothing."""
        return Text("")

    @property
    def derived(self) -> Text:
        """A derivation with the rules of Hoare logic, line by line, or nothing."""
        return Text("")

    @property
    def logic(self) -> str:
        """What was proved with the rules of Hoare logic on the program, in one line, or ""."""
        return ""

    @property
    def rules(self) -> tuple[Rule, ...]:
        """The theorems that the proof uses."""
        return ()

    def way(self, promise: Promise) -> str:
        """How one can know that a promise holds: `EVERY_GRAPH` and so on. ``x.proof.way`` says
        whether it is known.
        """
        if promise.assumed:
            return ASSUMED
        if promise.name in ("explains", "lightest", "within"):
            return EACH_SHOT
        return EACH_GRAPH if promise.name == "corrects" else "NOT PROVED"

    @property
    def opens(self) -> Iterable[str]:
        """Sentences about what the specification leaves open."""
        return ()

    @property
    def spec(self) -> Text:
        """The specification. This is what people review."""
        head = f"decoder {self.name} {self.inputs}"
        promises = [str(p) for p in self.promises]
        line = f"{head} ⊨ {', '.join(promises)}" if promises else head
        if len(line) > 100:
            line = f"{head}\n        ⊨ " + ",\n          ".join(promises)
        return Text(line)

    @property
    def review(self) -> Text:
        """The specification in words, how each promise is known, and what is left open."""
        return self.reviewed({})

    def reviewed(self, unknown: Mapping[Promise, str]) -> Text:
        """`review` for one circuit, for which some promises are not known, each with the reason."""
        ways = {p: unknown.get(p) or _sentence(self.proof.way(p)) for p in self.promises}
        lines = [f"• {p}: {_meaning(p)}. {ways[p]}" for p in self.promises]
        if self.lean:
            code = "the machine code that runs is this program"
            lines.append(f"• the program: {code}. {_sentence(self.proof.known)}")
        opens = [*self.opens]
        corrects = [p for p in self.promises if p.name == "corrects" and str(p.number) != "0"]
        if any(self.way(p) == EACH_GRAPH for p in corrects):
            opens.append(
                f"for `corrects`, graphs with more than {MOST_SETS:,} sets of edges. They are not tried, and a "
                "warning says so. For one circuit, Lean's kernel can run the program on all of them, if they are few: see decoder(model).proof"
            )
        if any(".distance" in str(p) for p in corrects):
            opens.append(
                "what the promise about the distance means for the errors of a circuit. It is about the whole numbers "
                f"{self.graph_name}.weight, for both sides. An edge with probability p has 64·ln((1 − p)/p), rounded, and at least 1. "
                "An error with several parts is several edges. An error that flips an observable and no detector is not "
                "in the graph, because no decoder can do anything about it"
            )
        lines += ["", "What is left open:", *(f"• {line}" for line in opens)]
        head = f"{self.spec}\n{self.proof.told(unknown)}"
        return Text("\n".join([head, "", *lines]), prose=True)

    @cached_property
    def proof(self) -> DecoderProof:
        """For each promise how it is known. Lean is asked when it is printed."""
        return DecoderProof(self)

    def check(self) -> Text:
        """Asks Lean now, and does not read the record of an earlier answer."""
        return self.proof.check()

    def compile(self: Own, *, unproved: bool = False) -> Own:
        """The decoder as all functions take it: itself, if it is proved.

        What runs is machine code. That it is the program in the text, and that it keeps the promises,
        is what Lean checks. So every function that takes a decoder does the same as this one, and
        refuses a decoder that nobody has checked. If there is no record that Lean has accepted it,
        here or in the package, Lean is asked now.

        Args:
            unproved: Also without a proof. Lean is not asked then, and every result says that this
                decoder is not proved. Use this while you work on a decoder.

        Raises:
            Unproved: if it is not proved. The message says why, and what to do.
        """
        why = self.proof.unasked
        if unproved:
            if self.doubt or not why:
                return self
            made = object.__new__(type(self))
            made.__dict__.update(self.__dict__, doubt=self._doubted(why))
            return made
        if why and (why := self.proof.missing):
            raise Unproved(
                self.name,
                f"NOT PROVED. {self._doubted(why)}. To use it in spite of this, write "
                f"decoder={self.name}.compile(unproved=True): then every result says so",
            )
        return self

    def demand(self) -> None:
        """Raises `Unproved` if it is not proved and nobody has said ``compile(unproved=True)``."""
        if not self.doubt:
            self.compile()

    def _doubted(self, why: str) -> str:
        """What is not proved, and why."""
        if not self.lean:
            return why
        promises = f", nor that it keeps its promises ({listed(map(str, self.promises))})"
        return (
            "Lean has not checked that the machine code is this program"
            f"{promises if self.promises else ''}: {why}"
        )

    @property
    def text(self) -> str:
        """The whole program, and in a comment its options and how its promises are known."""
        options = [f"{k} = {v}" for k, v in _built(self.given)[1].items()]
        return with_comment(self.program.rstrip(), "\n".join([*options, self.proof.status.text]))

    brief = property(brief)

    @cached_property
    def _signs(self) -> tuple[str, ...]:
        """The program without comments and spaces."""
        return tuple(t.text for t in ir.Reader(self.program).all)

    def __eq__(self, other: object) -> bool:
        """Whether both have the same text, but for comments and spaces, and the same function that builds
        them, with the same options.
        """
        if not isinstance(other, Specified):
            return NotImplemented
        mine, theirs = [(x._kind, x._signs, _built(x.given)) for x in (self, other)]
        return mine == theirs

    @property
    def _kind(self) -> type:
        """Only decoders of the same kind can be equal."""
        return type(self)

    def __hash__(self) -> int:
        return hash(self._signs)


def _built(given: Any) -> tuple[Any, Mapping[str, Any]]:
    """What builds a decoder, and its options."""
    return (given.func, given.keywords) if isinstance(given, partial) else (given, {})


def _sentence(way: str) -> str:
    return way[0].upper() + way[1:] + "."


class AboutDecoders(Checked):
    """What the proofs about decoders have in common."""

    library = RULES

    @property
    def _refused(self) -> str:
        """Why Lean has not accepted the text, or ""."""
        why = super()._refused
        if (answer := self._answer) is None or answer.good or not answer.ran:
            return why
        at = re.search(r"^Proof\.lean:(\d+):\d+: error", answer.text, re.MULTILINE)
        before = "\n".join(self.lean.split("\n")[: int(at[1])]) if at else ""
        last = "".join(re.findall(r"^theorem (\w+)", before, re.MULTILINE)[-1:])
        promise = {"text_right": "explains", "errors_right": "corrects"}.get(last)
        if promise:
            return (
                f"the invariants do not prove '{promise}' for every graph: one of them is not true, or they "
                "say too little, or a step is too hard for Lean's tactic. .proof.answer.text has the step"
            )
        return why


class DecoderProof(AboutDecoders):
    """How the promises of a decoder are known."""

    def __init__(self, of: Specified):
        self.of = of

    @cached_property
    def lean(self) -> Text:
        """What Lean checks: these lines, and nothing else."""
        return self.of.lean

    @property
    def theorems(self) -> int:
        """How many theorems are in this text."""
        return self.lean.count("#print axioms")

    @property
    def rules(self) -> tuple[Rule, ...]:
        """The theorems of the library that the text uses."""
        return self.of.rules

    def way(self, promise: Promise) -> str:
        """How it is known that a promise holds. "proved" is said only if Lean has accepted it."""
        way = self.of.way(promise)
        return self.known if way == EVERY_GRAPH else way

    @property
    def gap(self) -> str:
        """The promises that are not proved, or ""."""
        found = [str(p) for p in self.of.promises if "NOT PROVED" in self.of.way(p)]
        return f"{listed(found)}, see .proof" if found else ""

    @property
    def missing(self) -> str:
        """Why the specification is not proved, or ""."""
        return self.gap or (super().missing if self.lean else "")

    @property
    def unasked(self) -> str:
        """The same, but Lean is not started for this answer."""
        if self._answer or self.gap or not self.lean:
            return self.missing
        return "" if self.recorded else "there is no record of it"

    @property
    def assumed(self) -> tuple[str, ...]:
        """The promises after ``assume``. Nobody proves them."""
        return tuple(str(p.of) for p in self.of.promises if p.assumed)

    _numbers = " for every graph"

    @property
    def status(self) -> Text:
        """One line: how are the promises known?"""
        return self.told(())

    def told(self, unknown: Collection[Promise]) -> Text:
        """`status` for one circuit, for which some promises are not known."""
        ways = {p: self.of.way(p) for p in self.of.promises if p not in unknown}
        checked = [
            f"{way}: {listed(p for p in ways if ways[p] == way)}"
            for way in (EACH_GRAPH, EACH_SHOT)
            if way in ways.values()
        ]
        if self.lean and self.gap and self.answer and self.answer.good:
            first = f"○ {self._how()}, but NOT PROVED: {self.gap}"
        elif self.lean or self.gap:
            first = str.__str__(super().status)
        elif checked:
            first = f"○ {checked.pop(0)}"
        else:
            first = "✗ nothing is known" if self.of.promises else "✗ it promises nothing"
        notes = [f"⚠ NOT KNOWN for this circuit: {listed(unknown)}"] if unknown else []
        if self.assumed and "ASSUMED" not in first:
            notes.append(f"⚠ ASSUMED: {listed(self.assumed)}")
        return Text(". ".join(["; ".join([first, *checked]), *notes]))

    @property
    def text(self) -> str:
        """A line for each promise: what it says, and how it is known. Then the derivation, if there is one."""
        width = max((k for p in self.of.promises if (k := len(str(p))) <= _SHORT), default=8)
        lines = [f"{self.of.name}   {self.status}", ""]
        for p in self.of.promises:
            said = (
                [_meaning(p)] if len(str(p)) <= _SHORT else ["", f"  {'':<{width}}   {_meaning(p)}"]
            )
            lines += [f"  {p!s:<{width}}   {said[0]}".rstrip(), *said[1:]]
            if (way := self.way(p)) != self.known or not self.lean:  # the first line says the rest
                lines.append(f"  {'':<{width}}     {way}")
        if self.of.logic:
            lines += ["", self.of.logic]
        if self.of.derived:
            lines += ["", str.__str__(self.of.derived)]
        if self.rules:
            lines += [
                "",
                f"by {listed(r.name for r in self.rules)}: see .rules, and .lean for the text",
            ]
        return "\n".join(lines)
