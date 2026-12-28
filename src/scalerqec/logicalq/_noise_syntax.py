"""The text of a noise model: tree, parser, printer.

.. code-block:: text

    noise SI1000 (p : ℝ)
          ⊨ p ≤ 1/5, independent, local, each ≤ 5·p, Pauli, ideal if p = 0 ≔
      gate₂ ↦ depolarize₂(p) after ;
      gate₁ ↦ depolarize(p/10) after ;
      reset ↦ flip(2·p) after ;
      measure ↦ flip(5·p) before ;
      idle ↦ depolarize(p/10) ;
      wait ↦ depolarize(2·p)

A `NoiseDef` has parameters, promises (the specification), abbreviations and rules. A `Rule` says what happens at a
place of the circuit, a `Where`: a list of channels, each a `Channel` or a `Choice`. Expressions are those of
`scalerqec.language.expressions`, and there is `Pair` for ``(a, b) ∈ S``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache
from itertools import product
from typing import TypeAlias

from ..language.expressions import (
    Apply,
    Binary,
    Expression,
    Expressions,
    Index,
    Name,
    Number,
    Promise,
    Type,
    Typed,
)
from ..language.reader import LOWERED, SUBSCRIPTS, Reader
from ..language.source import LanguageError, Node, Place

GATE1, GATE2, RESET, MEASURE, JOINT = CLASSES = ("gate₁", "gate₂", "reset", "measure", "joint")
"""The classes of operations. ``joint`` is a measurement of a product: MPP, MXX, MYY and MZZ."""
CHANNELS = ("depolarize", "depolarize₂", "flip", "flip_result", "uniform", "erase")
RESULTS = ("flip_result", "uniform")
"""The channels that change what a measurement reports."""
SPELLINGS = {"depolarize1": "depolarize", "depolarize2": "depolarize₂", "wrong": "flip_result"}
"""Other words for channels that are read, too."""
PROMISES = ("independent", "local", "Pauli")
BOUNDS = ("each", "unreported", "total")
"""The promises with a largest number, such as ``each ≤ 5·p``."""
_NEVER = {
    "each": "'each' is about all places, also about those without noise, such as a qubit that rests while others are "
    "measured. Write what happens at each kind of place, such as gate₂ = p, gate₁ = p/10",
    "unreported": "an equation is about all that happens at a place, with and without a report. "
    "For the part without a report, write 'unreported ≤ ...'",
    "total": "how much happens in a whole circuit depends on the circuit. Write 'assume total ≤ ...'",
}
"""Why these words have no equation."""
_SOME = (
    "an equation is about all places of a kind, so it has no 'if' and no 'during'. "
    "Its value can depend on the qubits, as in CX(a, b) = g(a, b)"
)
TYPES = ("ℝ", "𝒬 → ℝ", "𝒬 × 𝒬 → ℝ", "𝒬 → 𝒬", "Set 𝒬", "Set (𝒬 × 𝒬)")
"""The types of parameters: numbers, tables, partners of qubits, sets of qubits and of pairs."""
SIGNS = (
    *("idle", "wait", "at", "during", "before", "after", "nothing", "others", "erased", "Set"),
    *(*BOUNDS, "ideal", *PROMISES),
)
"""Words that stand between the parts of a noise model."""
WORDS = (
    *SIGNS,
    *(c for c in (*CHANNELS, *CLASSES) if c.isascii()),
    *("exp", "max", "min", "w"),
)
"""Words that cannot be names in a noise model. ``w`` is the number of qubits of a place."""
_HERALD = "an error that is reported is erase(p). If only some are, write {erased : p, Z : q}"
LATER = {
    "leak": "leakage has no rules here yet, because it changes what later gates do. "
    "scalerqec.leakage simulates circuits with leakage",
    "eras": _HERALD,
    "herald": _HERALD,
    "rotat": "a coherent rotation is no channel of Stim. scalerqec.leakage simulates R_X(a) in a circuit",
    "damp": "amplitude damping depends on the state of the qubit, and Stim cannot simulate that",
}
"""Noise that has no rules yet, and what to do instead."""


# The tree


@dataclass(frozen=True)
class Pair(Node):
    """``(a, b)``."""

    parts: tuple[Expression, ...]

    def __str__(self) -> str:
        return f"({', '.join(map(str, self.parts))})"


@dataclass(frozen=True)
class Ideal(Node):
    """``ideal if p = 0``."""

    when: Expression

    def __str__(self) -> str:
        return f"ideal if {self.when}"

    @property
    def zero(self) -> tuple[str, ...]:
        """The names of the parameters that are 0 then."""
        both = isinstance(self.when, Binary) and self.when.sign == "∧"
        parts = self.when.parts if both and isinstance(self.when, Binary) else (self.when,)
        return tuple(str(part.parts[0]) for part in parts if isinstance(part, Binary))


@dataclass(frozen=True)
class Where(Node):
    """The places for a rule.

    Attributes:
        kind: "operation", "idle", "wait" or "at".
        names: For an operation its classes and names. For ``idle during ...`` those of the others. For ``at`` the mark.
        qubits: Names for the qubits. Their number has to be that of the operation.
        beside: Another operation in the same time step, and its qubits.
        condition: What has to be true.
    """

    kind: str
    names: tuple[str, ...] = ()
    qubits: tuple[str, ...] = ()
    beside: tuple[str, tuple[str, ...]] | None = None
    condition: Expression | None = None

    def __str__(self) -> str:
        names, given = ", ".join(self.names), f"({', '.join(self.qubits)})" if self.qubits else ""
        text = {
            "operation": names + given,
            "at": f"at {names}{given}",
            "idle": f"idle{given}" + (f" during {names}" if names else ""),
        }.get(self.kind, self.kind + given)
        if self.beside:
            text += f" with {self.beside[0]}({', '.join(self.beside[1])})"
        return text + (f" if {self.condition}" if self.condition else "")


@dataclass(frozen=True)
class Equal(Node):
    """``gate₂ = p``: at every such place, something happens with this probability, not more and not less.

    If several equations are about a place, the first one counts, as for rules.

    Attributes:
        parts: The places. ``idle and wait`` has two parts: a place has to be of both kinds.
        right: The probability. ``w`` is the number of qubits.
    """

    parts: tuple[Where, ...]
    right: Expression

    @property
    def left(self) -> str:
        """The places, as they are written."""
        return " and ".join([*(p.kind for p in self.parts[:-1]), str(self.parts[-1])])

    @property
    def qubits(self) -> tuple[str, ...]:
        """The names of the qubits. All parts have the same."""
        return self.parts[-1].qubits

    @property
    def kinds(self) -> tuple[str, ...]:
        """What the parts are: "operation", "at", "idle", "wait", or "idle" and "wait"."""
        return tuple(p.kind for p in self.parts)

    def __str__(self) -> str:
        return f"{self.left} = {self.right}"


@dataclass(frozen=True)
class Channel(Node):
    """``depolarize(p/10) after``, ``flip(p) before`` or ``flip_result(p)``. An idle qubit has no before and after.

    A channel can have a `tag`, as in ``depolarize[gates](p)``. Then the noise in the circuit has it, too.
    """

    kind: str
    rate: Expression
    side: str = ""
    tag: str = ""

    def __str__(self) -> str:
        return f"{self.kind}{_tag(self.tag)}({self.rate})" + (f" {self.side}" if self.side else "")


@dataclass(frozen=True)
class Choice(Node):
    """``{Z(a) : p, Z(a)·Z(b) : p/2, others : p/100} after``: at most one of these operators happens.

    In ``{erased : r, others : p/15}``, one of the events is an erasure: all qubits of the operation become completely
    mixed, and there is one report for them. The other events have none.
    """

    parts: tuple[tuple[Expression, Expression], ...]
    others: Expression | None = None
    side: str = ""
    tag: str = ""
    erased: Expression | None = None

    def __str__(self) -> str:
        parts = [f"erased : {self.erased}"] if self.erased else []
        parts += [f"{operator} : {rate}" for operator, rate in self.parts]
        parts += [f"others : {self.others}"] if self.others else []
        return f"{{{', '.join(parts)}}}{_tag(self.tag)}" + (f" {self.side}" if self.side else "")


def _tag(tag: str) -> str:
    return f"[{tag}]" if tag else ""


Happens: TypeAlias = Channel | Choice


def report_of(channel: Happens) -> Choice | None:
    """A channel that reports some of its errors, as a choice: ``erase(p)`` is ``{erased : p}``. None if it has no report."""
    if isinstance(channel, Choice):
        return channel if channel.erased else None
    if channel.kind != "erase":
        return None
    return Choice((), None, channel.side, channel.tag, channel.rate, place=channel.place)


@dataclass(frozen=True)
class Rule(Node):
    """``measure ↦ flip(5·p) before``. Without channels, nothing happens."""

    where: Where
    channels: tuple[Happens, ...] = ()

    def __str__(self) -> str:
        return f"{self.where} ↦ {', '.join(map(str, self.channels)) or 'nothing'}"


@dataclass(frozen=True)
class Let(Node):
    """``let z ≔ p·η/(1 + η)``."""

    name: str
    value: Expression

    def __str__(self) -> str:
        return f"let {self.name} ≔ {self.value}"


@dataclass(frozen=True)
class NoiseDef(Node):
    """A noise model."""

    name: str
    parameters: tuple[Typed, ...] = ()
    promises: tuple[Promise, ...] = ()
    lets: tuple[Let, ...] = ()
    rules: tuple[Rule, ...] = ()

    @property
    def signature(self) -> str:
        """The name with the parameters."""
        inside = ", ".join(map(str, self.parameters))
        return f"{self.name} ({inside})" if inside else self.name

    @property
    def specification(self) -> str:
        """The name with its parameters, and what is promised."""
        from ._syntax import behind

        if not self.promises:
            return self.signature
        return behind(self.name, self.signature, list(map(str, self.promises)))

    @property
    def body(self) -> str:
        return " ;\n".join(map(str, [*self.lets, *self.rules]))

    def __str__(self) -> str:
        return f"noise {self.specification} ≔\n" + "\n".join(
            "  " + line for line in self.body.split("\n")
        )


def paulis(of: Expression) -> dict[str, str] | None:
    """The letters of ``Z(a)·X(b)``, by the names of their qubits. ``{"": "Z"}`` for a letter without a qubit."""
    if isinstance(of, Name) and of.text in ("I", "X", "Y", "Z"):
        return {"": of.text}
    found: dict[str, str] = {}
    for part in of.parts if isinstance(of, Binary) and of.sign == "·" else (of,):
        if not (
            isinstance(part, Apply)
            and isinstance(part.head, Name)
            and part.head.text in ("I", "X", "Y", "Z")
            and len(part.arguments) == 1
            and isinstance(q := part.arguments[0], Name)
            and q.text not in found
        ):
            return None
        found[q.text] = part.head.text
    return found


def others(choice: Choice, qubits: tuple[str, ...]) -> list[dict[str, str]]:
    """The operators on these qubits that ``others`` stands for."""
    named = [
        {q: x for q, x in (paulis(operator) or {}).items() if x != "I"}
        for operator, _ in choice.parts
    ]
    every = (
        {q: x for q, x in zip(qubits, letters) if x != "I"}
        for letters in product("IXYZ", repeat=len(qubits))
    )
    return [each for each in every if each and each not in named]


# The parser


@cache
def _aliases() -> dict[str, str]:
    import stim

    return {alias: name for name, gate in stim.gate_data().items() for alias in gate.aliases}


def with_subscript(name: str) -> str:
    """``T₁`` for ``T1``: both are the same name of a parameter, an abbreviation or a qubit."""
    letters = name.rstrip("0123456789")
    if letters[-1:].isalpha():
        return letters + name[len(letters) :].translate(LOWERED)
    return name


def operation(name: str) -> str | None:
    """The first spelling of a class or of a name of Stim, such as ``gate₂`` for ``gate2`` and ``CX`` for ``CNOT``."""
    if name in ("gate1", "gate2"):
        return name[:-1] + "₁₂"[name == "gate2"]
    if name in CLASSES:
        return name
    from ._walk import KINDS, NOISE, NOTE

    found = _aliases().get(name)
    return found if found and KINDS.get(found, NOTE) not in (NOTE, NOISE) else None


class NoiseReader(Expressions):
    """Reads a noise model in the middle of a text that another reader reads."""

    points = sets = True

    def __init__(self, text: str | Reader) -> None:
        if isinstance(text, Reader):
            self.all, self.at, self.depth = text.all, text.at, 0
        else:
            super().__init__(text)

    def noise(self, place: Place) -> NoiseDef:
        """What stands after the word ``noise``."""
        name = self.name("the name of the noise model")
        parameters = self.parameters()
        promises = self.many(self.promise) if self.take("⊨") else ()
        self.need("≔", "and the rules")
        lets: list[Let] = []
        rules: list[Rule] = []
        while self.now.kind != "end" and self.now.text not in ("def", "code", "noise"):
            if self.now.text == "let" and not rules:
                lets.append(self.let())
            else:
                rules.append(self.rule())
            if not self.take(";"):
                break
        if self.now.kind != "end" and self.now.text not in ("def", "code", "noise"):
            raise self.expected("';' and the next rule")
        return NoiseDef(name, parameters, promises, tuple(lets), tuple(rules), place=place)

    # Parameters and promises

    def name(self, what: str) -> str:
        """A name that is no word of noise models."""
        if self.now.text in WORDS:
            raise LanguageError(
                f"'{self.now.text}' has a meaning in noise models, and cannot be {what}",
                self.now.place,
            )
        return self.kind("word", what)

    def short(self, what: str) -> str:
        """A name in formulas, such as ``p``, ``T₁`` or ``T1``. The last two are the same."""
        name = self.name(what)
        if self.now.kind == "subscript":
            name += self.kind("subscript", "").translate(SUBSCRIPTS)
        return with_subscript(name)

    def typed(self) -> Typed:
        """``g h : 𝒬 → ℝ``."""
        place, names = self.now.place, [self.short("a name")]
        while self.now.kind == "word":
            names.append(self.short("a name"))
        self.need(":", "and a type")
        return Typed(tuple(names), self.type(), place=place)

    def type(self) -> Type:
        """One of `TYPES`. ``Qubit * Qubit`` is 𝒬 × 𝒬."""
        place, found = self.now.place, ""
        if self.take("Set"):
            closed = self.take("(")
            found = "Set " + ("(𝒬 × 𝒬)" if (pair := self._qubits()) == "𝒬 × 𝒬" else pair)
            if closed:
                self.need(")", "after the type")
        elif self.take("ℝ"):
            found = "ℝ"
        else:
            found = f"{self._qubits()} → "
            self.need("→", "and the type of the values")
            found += self.kind("type", "ℝ or 𝒬")
        if found not in TYPES:
            raise LanguageError(f"a parameter has one of the types {', '.join(TYPES)}", place)
        return Type(found, place=place)

    def _qubits(self) -> str:
        if not self.take("𝒬"):
            raise self.expected("a type: " + ", ".join(TYPES))
        if not (self.take("×") or self.take("·")):
            return "𝒬"
        self.need("𝒬", "after ×")
        return "𝒬 × 𝒬"

    def promise(self) -> Promise:
        """``each ≤ 5·p``, ``gate₂ = p``, ``local``, ``ideal if p = 0``, or a range such as ``p ≤ 1/5``.

        All but a range and an equation can have ``assume`` before them.
        """
        place, assumed = self.now.place, self.take("assume")
        if equation := self.equation(place):
            if assumed:
                raise LanguageError(
                    f"'{equation}' is about the numbers in this text: it is right or wrong, and needs no 'assume'",
                    place,
                )
            return Promise(equation, place=place)  # type: ignore[arg-type]
        if self.take("ideal"):
            self.need("if", "and when it is ideal, such as p = 0")
            when = self.expression()
            for part in when.parts if isinstance(when, Binary) and when.sign == "∧" else (when,):
                if not (
                    isinstance(part, Binary)
                    and part.sign == "="
                    and len(part.parts) == 2
                    and isinstance(part.parts[0], Name)
                    and part.parts[1] == Number(0)
                ):
                    raise LanguageError("after 'ideal if' stands p = 0, or p = 0 ∧ q = 0", place)
            return Promise(Ideal(when, place=place), assumed, place=place)  # type: ignore[arg-type]
        if self.now.text in PROMISES:
            self.at += 1
            return Promise(Name(self.all[self.at - 1].text, place=place), assumed, place=place)
        if self.now.text in BOUNDS:
            self.at += 1
            left: Expression = Name(self.all[self.at - 1].text, place=place)
            if self.now.text == "=":
                raise LanguageError(_NEVER[str(left)], place)
            self.need("≤", "and the largest value")
            of = Binary("≤", (left, self.expression(5)), place=place)
            return Promise(of, assumed, place=place)
        found = self.expression()
        if assumed:
            raise LanguageError(
                "a range is what the other promises are about: it needs no 'assume'", place
            )
        if not (isinstance(found, Binary) and found.sign == "≤" and len(found.parts) == 2):
            raise LanguageError(
                f"a promise is one of {', '.join(PROMISES)}, 'each ≤ ...', 'unreported ≤ ...', 'total ≤ ...', 'gate₂ = ...', "
                f"'ideal if p = 0' and a range such as 'p ≤ 3/4', but not '{found}'",
                place,
            )
        return Promise(found, place=place)

    def equation(self, place: Place) -> Equal | None:
        """``gate₂ = p``, ``gate₁, reset = p/10``, ``CX(a, b) = g(a, b)``, ``idle and wait = q``. None if something else stands here."""
        start, rests = self.at, self.now.text in ("idle", "wait", "at")
        if not rests:  # a parameter can have the name of an operation, as in R ≤ 1
            try:
                left = self.where()
            except LanguageError as error:
                read = [token.text for token in self.all[start : self.at]]
                if read[1:] and "if" in read:
                    raise LanguageError(_SOME, place) from error
                if read[:1] == ["gate"] or {*read[:1]} & {*CLASSES}:
                    raise
                self.at = start
                return None
            if self.now.text != "=" and not (left.condition or {*left.names} & {*CLASSES}):
                self.at = start
                return None
            parts: tuple[Where, ...] = (left,)
        elif self.all[self.at + 1].text == "∧":  # this is how 'and' is read
            self.at += 2
            if [self.all[start].text, self.now.text] != ["idle", "wait"]:
                raise LanguageError(
                    "only 'idle and wait' is a place of two kinds: a qubit that rests while others are measured or reset",
                    place,
                )
            self.at += 1
            qubits = self.qubits(1)
            parts = tuple(Where(kind, qubits=qubits, place=place) for kind in ("idle", "wait"))
        else:
            parts = (self.where(),)
        left = parts[-1]
        if left.condition or left.beside or left.kind == "idle" and left.names:
            raise LanguageError(_SOME, place)
        if self.now.text == "≤":
            raise LanguageError(
                f"for the largest value write 'each ≤ ...', which is about all places, and '{left} = ...' if it is exact",
                place,
            )
        self.need("=", "and the probability that something happens there")
        return Equal(parts, self.expression(5), place=place)

    def let(self) -> Let:
        """``let z ≔ p·η/(1 + η)``."""
        place = self.now.place
        self.need("let", "")
        name = self.short("the name of the abbreviation")
        self.need("≔", "and its value")
        return Let(name, self.expression(), place=place)

    # Rules

    def rule(self) -> Rule:
        """``measure ↦ flip(5·p) before``."""
        place, where = self.now.place, self.where()
        self.need("↦", "and what happens there")
        if self.take("nothing"):
            return Rule(where, place=place)
        return Rule(where, self.many(self.happens), place=place)

    def where(self) -> Where:
        """``gate₂(a, b)``, ``MX(q) if q ∉ data``, ``idle during measure`` or ``at round``."""
        place, names, beside = self.now.place, (), None  # type: tuple[Place, tuple[str, ...], tuple[str, tuple[str, ...]] | None]
        kind = self.now.text if self.now.text in ("idle", "wait", "at") else "operation"
        if kind == "operation":
            names, qubits = self.many(self.operation), self.qubits(2 * 26)
            if self.take("with"):
                other = self.now.place, self.operation(), self.qubits(26)
                if not (qubits and other[2]):
                    raise LanguageError(
                        "'with' needs names for the qubits of both, such as CX(a, b) with CX(c, d)",
                        place,
                    )
                if both := {*qubits} & {*other[2]}:
                    raise LanguageError(f"{min(both)} is there twice", other[0])
                beside = other[1:]
        else:
            self.at += 1
            if kind == "at":
                names = (self.name("the mark of the circuit, such as round"),)
            qubits = self.qubits(2 if kind == "at" else 1)
            if kind == "idle" and self.take("during"):
                names = self.many(self.operation)
        condition = self.expression() if self.take("if") else None
        return Where(kind, names, qubits, beside, condition, place=place)

    def operation(self) -> str:
        """A class such as ``gate₂``, or a name of Stim."""
        place = self.now.place
        name = self.kind(
            "word", f"an operation: {', '.join(CLASSES)}, or a name of Stim such as CX"
        )
        if self.now.kind == "subscript":
            name += self.kind("subscript", "").translate(SUBSCRIPTS)
        if found := operation(name):
            return found
        near = next((c for c in CLASSES if name.startswith(c[:4]) or c.startswith(name)), "")
        raise LanguageError(
            f"there is no operation '{name}'"
            + (f"; is it {near}?" if near else f": write {', '.join(CLASSES)}, or a name of Stim"),
            place,
        )

    def qubits(self, most: int) -> tuple[str, ...]:
        """``(a, b)``, or nothing."""
        place = self.now.place
        if not self.take("("):
            return ()
        names = self.many(lambda: self.short("the name of a qubit"))
        self.need(")", "after the names of the qubits")
        if len({*names}) < len(names):
            raise LanguageError("two qubits have the same name", place)
        if len(names) > most:
            raise LanguageError(f"there can be {most} at most", place)
        return names

    def happens(self) -> Happens:
        """``depolarize(p) after`` or ``{X : p, Z : 2·p}[idle]``."""
        place = self.now.place
        if self.take("{"):
            made: Happens = self.choice(place)
        else:
            kind = self.kind("word", f"a channel: {', '.join(CHANNELS)} or {{X : p, ...}}")
            if self.now.kind == "subscript":
                kind += self.kind("subscript", "").translate(SUBSCRIPTS)
            kind = SPELLINGS.get(kind, kind)
            for word, why in LATER.items():
                if kind not in CHANNELS and kind.lower().startswith(word):
                    raise LanguageError(why, place)
            if kind not in CHANNELS:
                raise LanguageError(
                    f"there is no channel '{kind}': write {', '.join(CHANNELS)} or {{X : p, ...}}",
                    place,
                )
            tag = self.tag()
            self.need("(", "and the probability")
            rate = self.expression()
            self.need(")", "after the probability")
            made = Channel(kind, rate, tag=tag, place=place)
        if self.now.text in ("before", "after"):
            self.at += 1
            made = replace(made, side=self.all[self.at - 1].text)
        return made

    def choice(self, place: Place) -> Choice:
        """What stands after ``{``."""
        parts, rest, erased = list[tuple[Expression, Expression]](), None, None
        if self.take("erased"):
            self.need(":", "and its probability")
            erased = self.expression()
            if not self.take(","):
                raise LanguageError(f"without other errors, write erase({erased})", place)
        while rest is None:
            if self.now.text == "erased":
                raise LanguageError("'erased' stands before the operators", self.now.place)
            if self.take("others"):
                self.need(":", "and the probability of each of them")
                rest = self.expression()
                break
            there, operator = self.now.place, self.expression(6)
            letters = paulis(operator)
            if letters is None:
                raise LanguageError(
                    f"'{operator}' should be a Pauli operator such as Z, or Z(a)·Z(b)", there
                )
            self.need(":", "and its probability")
            parts.append((operator, self.expression()))
            if not self.take(","):
                break
        self.need("}", "or ',' and the next operator")
        return Choice(tuple(parts), rest, tag=self.tag(), erased=erased, place=place)

    def tag(self) -> str:
        """``[gates]``, or nothing."""
        if not self.take("["):
            return ""
        words = [self.kind("word", "a word that names this noise")]
        while self.now.kind == "word":
            words.append(self.kind("word", ""))
        self.need("]", "after the word")
        return " ".join(words)

    # Expressions

    def part(self) -> Expression:
        """Also ``(a, b)`` and ``√(p)``, and numbers with a point."""
        place = self.now.place
        if self.take("("):
            parts = self.many(self.expression)
            self.need(")", "that closes the parenthesis")
            return parts[0] if len(parts) == 1 else Pair(parts, place=place)  # type: ignore[return-value]
        if self.now.text in SIGNS:
            raise self.expected("a number or a name")
        if self.take("√"):
            return Apply(Name("√", place=place), (self.nested(self.part),), place=place)
        found = super().part()
        after = self.now
        if (
            isinstance(found, Number)
            and after.text[:1] in ("e", "E")
            and after.kind == "word"
            and (
                after.text[1:].isdigit()
                or after.text in "eE"
                and self.all[self.at + 1].text in "−+"
            )
        ):
            raise LanguageError("write a small number as 0.001 or 1/1000", place)
        if isinstance(found, Apply):
            return replace(found, head=self._named(found.head))
        return self._named(found) if isinstance(found, (Name, Index)) else found

    def _named(self, found: Name | Index) -> Name | Index:
        """A name with a subscript is one name, and no entry of a table: those are ``g(a)``."""
        if isinstance(found, Name):
            return replace(found, text=with_subscript(found.text))
        if isinstance(found.at, Number) and found.then is None and isinstance(found.at.value, int):
            return Name(with_subscript(f"{found.of}{found.at.value}"), place=found.place)
        return found


__all__ = [
    "BOUNDS",
    "Channel",
    "Choice",
    "Equal",
    "Ideal",
    "Let",
    "NoiseDef",
    "NoiseReader",
    "Rule",
    "Where",
    "report_of",
]
