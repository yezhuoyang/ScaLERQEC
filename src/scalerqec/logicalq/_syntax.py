"""The text of a LogicalQ program: tree, parser, printer.

.. code-block:: text

    def Teleport (a : 𝒬) : (b : 𝒬) ⊨ X(a) ↦ X(b), Z(a) ↦ Z(b) ≔
      b ← |0⟩ ;
      x ← M(X(a)·X(b)) ;
      z ← M(Z(a)) ;
      Z(b)^x ; X(b)^z ;
      return b

    code Repetition (n : ℕ) ⊨ ⟦n, 1, 1⟧, X̄ = ∏ i ∈ {0..n − 1}, X[i], Z̄ = Z[0], weight ≤ 2 ≔
      ⟨Z[i]·Z[i + 1] | i ∈ {0..n − 2}⟩

Every sign can also be typed with a normal keyboard: ``|->`` is ↦, ``:=`` is ≔, and so on (`ASCII`).

A `Def` has parameters, results, flows and bounds (the specification) and a body, which is a tuple of steps: `Bind`,
`Do`, `If`, `While`, `For`, `Match`, `Return` and `Stop`. Expressions are `Number`, `Name`, `Index`, `Apply`,
`Within`, `Unary`, `Binary` and `Product`. What an expression is, a number, a bit or a Pauli operator, does not
follow from the text alone; `scalerqec.logicalq._meaning` knows it. ``str`` prints every part, and the
printed text gives the same tree again.

A `CodeDef` has parameters, `Claims` (the specification) and the checks, which are operators or the rows of
matrices (`scalerqec.logicalq._matrices`). The claims are ⟦n, k, d⟧, the logical
operators X̄ and Z̄, and promises such as ``weight ≤ 4``. In a code, ``X[3]`` is X on the qubit 3, and ``XZZXI``
has one letter for each qubit.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import TypeAlias

from ..language.expressions import (
    Binary,
    Expression,
    Expressions,
    Index,
    Name,
    Promise,
    Range,
    Type,
    Typed,
)
from ..language.shown import many
from ..language.source import LanguageError, Node, Place
from ._matrices import (
    Above,
    Beside,
    Bits,
    Generators,
    Kron,
    Matrix,
    One,
    Plus,
    Power,
    Rows,
    Times,
    Turned,
    Where,
)
from ._noise_syntax import NoiseDef, NoiseReader

WIDE = 100
"""A specification that is longer has a line for each of its parts."""
ROW = 74
"""The same for a program. With ``def`` and ``≔`` its first line has at most 80 signs."""

# The tree


@dataclass(frozen=True)
class Bind(Node):
    """``b ← |0⟩``, ``m ← M(P)``, ``x, y ← Other(a)``, or ``s ← ⟨M(P) | i ∈ {0..3}⟩``, which gives s[0], s[1], ..."""

    names: tuple[Name | Index, ...]
    value: Expression | str | tuple[Each, ...]  # a state is one of KETS

    def __str__(self) -> str:
        names = f"{', '.join(map(str, self.names))} ← "
        value = listing(self.value) if isinstance(self.value, tuple) else str(self.value)
        return names + value.replace("\n", "\n" + " " * len(names))


@dataclass(frozen=True)
class Do(Node):
    """``H(a)``, ``X(b)^z``, or another program that gives nothing back."""

    what: Expression

    def __str__(self) -> str:
        return str(self.what)


@dataclass(frozen=True)
class If(Node):
    condition: Expression
    yes: tuple[Step, ...]
    no: tuple[Step, ...] = ()

    def __str__(self) -> str:
        text = f"if {self.condition} {_block(self.yes)}"
        return text + (f" else {_block(self.no)}" if self.no else "")


LIMITS = ("go on", "discard")
"""What a loop can do at its limit, if its condition still holds: the program goes on with what it has, or the shot does not count."""


@dataclass(frozen=True)
class While(Node):
    """``while again = 1 max 3 then go on { ... }``: the same steps again and again, as long as the condition holds, but at most three times.
    `then` is one of `LIMITS`.
    """

    condition: Expression
    most: Expression
    body: tuple[Step, ...]
    then: str = LIMITS[0]

    def __str__(self) -> str:
        return f"while {self.condition} max {self.most} then {self.then} {_block(self.body)}"


@dataclass(frozen=True)
class For(Node):
    """The same steps for every number in a range. If there are several ranges, then the last one goes fastest."""

    over: tuple[Range, ...]
    body: tuple[Step, ...]

    def __str__(self) -> str:
        return f"for {', '.join(map(str, self.over))} {_block(self.body)}"


@dataclass(frozen=True)
class Match(Node):
    """``match n { 0 ⇒ ... | n+1 ⇒ ... }``: recursion over a number."""

    of: str
    zero: tuple[Step, ...]
    more: tuple[Step, ...]

    def __str__(self) -> str:
        cases = f"0 ⇒ {_steps(self.zero)}\n| {self.of} + 1 ⇒\n{_indented(_steps(self.more))}"
        return f"match {self.of} {{\n{_indented(cases)}\n}}"


@dataclass(frozen=True)
class Return(Node):
    names: tuple[Name, ...]

    def __str__(self) -> str:
        return f"return {', '.join(map(str, self.names))}"


@dataclass(frozen=True)
class Stop(Node):
    """``abort`` discards the shot, ``skip`` does nothing. With ``tick``, a time step is over."""

    word: str

    def __str__(self) -> str:
        return self.word


Step: TypeAlias = Bind | Do | If | While | For | Match | Return | Stop


def things(n: int) -> str:
    """``1 thing``, ``2 things``."""
    return many(n, "thing")


def _steps(steps: Iterable[Step]) -> str:
    return " ;\n".join(map(str, steps))


def _indented(text: str) -> str:
    return "\n".join("  " + line for line in text.split("\n"))


def _block(steps: tuple[Step, ...]) -> str:
    text = _steps(steps)
    if not steps:
        return "{ }"
    return f"{{ {text} }}" if len(steps) == 1 and "\n" not in text else f"{{\n{_indented(text)}\n}}"


@dataclass(frozen=True)
class Flow(Node):
    """``P ↦ Q``: to measure Q afterwards is the same as to measure P before. There can be one for every i in a range."""

    before: Expression
    after: Expression
    over: tuple[Range, ...] = ()

    def __str__(self) -> str:
        return f"{self.before} ↦ {self.after}{_over(self.over)}"


@dataclass(frozen=True)
class Def(Node):
    name: str
    parameters: tuple[Typed, ...]
    results: tuple[Typed, ...]
    flows: tuple[Flow, ...]
    body: tuple[Step, ...]
    bounds: tuple[Expression, ...] = ()  # such as 2 ≤ rounds ≤ 4, for a number that it returns

    @property
    def signature(self) -> str:
        results = ", ".join(map(str, self.results))
        if len(self.results) != 1 or self.results[0].names:
            results = f"({results})"
        return f"{_headed(self)} : {results}"

    @property
    def outputs(self) -> tuple[Typed, ...]:
        """The types of the results, one by one. The names are those of the type or of ``return``."""
        last = self.body[-1] if self.body else None
        given = [n.text for n in last.names] if isinstance(last, Return) else None
        have = [(name, t.type) for t in self.results for name in t.names or ("",)]
        if given is None:
            given = [name for name, _ in have]
            if "" in given:
                raise LanguageError("the program has to say what it returns", self.place)
        if len(given) != len(have):
            raise LanguageError(
                f"{self.name} returns {things(len(given))}, and its type has {len(have)}",
                last.place if last else self.place,
            )
        names = [own or name for (own, _), name in zip(have, given)]
        if len(set(names)) != len(names):
            raise LanguageError("two results have the same name", self.place)
        return tuple(Typed((name,), t) for name, (_, t) in zip(names, have))

    def named(self) -> Def:
        """The same program. In its signature, every result has its name."""
        return replace(self, results=grouped(self.outputs))

    @property
    def steps(self) -> tuple[Step, ...]:
        """The body without ``return``."""
        body = self.body
        return body[:-1] if body and isinstance(body[-1], Return) else body

    @property
    def counters(self) -> frozenset[str]:
        """The names of the numbers that it counts with: those with a step such as ``rounds ← rounds + 1``, or that it returns."""
        types = [(n, t.type.name) for t in self.results for n in t.names or ("",)]
        last = self.body[-1] if self.body else None
        given = [n.text for n in last.names] if isinstance(last, Return) else [n for n, _ in types]
        return counters(self.body) | {n for n, (_, t) in zip(given, types) if t == "ℕ"}

    @property
    def promises(self) -> list[str]:
        """The lines of the specification."""
        return [*map(str, self.flows), *map(str, self.bounds)]

    @property
    def specification(self) -> str:
        """In one line if it is short, and else with a line for every flow."""
        return behind(self.name, self.signature, self.promises, wide=ROW)

    @property
    def tall(self) -> str:
        """The same, always with a line for every flow. The text for Lean has it, and the records belong to this text."""
        return behind(self.name, self.signature, self.promises, wide=0)

    def __str__(self) -> str:
        return f"def {self.specification} ≔\n{_indented(_steps(self.body))}"


def every(steps: Iterable[Step]) -> Iterator[Step]:
    """These steps, and those inside of them."""
    for step in steps:
        yield step
        if isinstance(step, If):
            yield from every((*step.yes, *step.no))
        elif isinstance(step, Match):
            yield from every((*step.zero, *step.more))
        elif isinstance(step, (For, While)):
            yield from every(step.body)


def counters(steps: Iterable[Step]) -> frozenset[str]:
    """The names with a step such as ``rounds ← rounds + 1``."""
    return frozenset(
        str(step.names[0])
        for step in every(steps)
        if isinstance(step, Bind)
        and isinstance(value := step.value, Binary)
        and value.sign == "+"
        and step.names == value.parts[:1]
    )


def grouped(typed: Iterable[Typed]) -> tuple[Typed, ...]:
    """``a b : 𝒬`` for ``a : 𝒬, b : 𝒬``."""
    groups: list[Typed] = []
    for t in typed:
        if groups and groups[-1].type == t.type:
            groups[-1] = replace(groups[-1], names=groups[-1].names + t.names)
        else:
            groups.append(t)
    return tuple(groups)


def behind(name: str, head: str, parts: Sequence[str], wide: int = WIDE) -> str:
    """``head ⊨ part, part``. If this is too long, every part has its own line."""
    if not parts:
        return head
    line = f"{head} ⊨ {', '.join(parts)}"
    if len(line) <= wide and "\n" not in line:
        return line
    space = " " * (len(name) + 1)
    rows = ",\n".join(parts).replace("\n", f"\n{space}  ")
    return f"{head}\n{space}⊨ {rows}"


def _headed(of: Def | CodeDef) -> str:
    """The name with the parameters."""
    inside = ", ".join(map(str, of.parameters))
    return f"{of.name} ({inside})" if inside else of.name


@dataclass(frozen=True)
class Each(Node):
    """``P | i ∈ {0..n − 1}``: an operator for every value of i. There can be several variables, or none."""

    of: Expression
    over: tuple[Range, ...] = ()

    def __str__(self) -> str:
        return f"{self.of}{_over(self.over)}"


def _over(ranges: Sequence[Range]) -> str:
    return f" | {', '.join(map(str, ranges))}" if ranges else ""


def listing(given: Sequence[Each]) -> str:
    """``⟨P, Q | i ∈ {0..3}⟩``. With ranges, every part has a line of its own."""
    between = ",\n " if any(e.over for e in given) else ", "
    return f"⟨{between.join(map(str, given))}⟩"


@dataclass(frozen=True)
class Size(Node):
    """``⟦n, k, d⟧``. `sign` is ≥ or ≤ if only one end of the distance is claimed."""

    n: Expression
    k: Expression
    d: Expression | None = None
    sign: str = ""

    def __str__(self) -> str:
        last = f"{self.sign} {self.d}".lstrip()
        return f"⟦{self.n}, {self.k}{f', {last}' if self.d else ''}⟧"


def row(bar: str, given: Sequence[Each]) -> str:
    """``X̄ = P`` or ``X̄ = ⟨P, Q⟩``."""
    one = len(given) == 1 and not given[0].over
    return f"{bar} = {given[0] if one else '⟨' + ', '.join(map(str, given)) + '⟩'}"


@dataclass(frozen=True)
class Claims(Node):
    """What stands behind ⊨ in a code. If X̄ and Z̄ are not there, they are chosen later.

    A promise is ``distance ≥ 12``, with ≥, ≤ or =, or ``weight ≤ 4``, ``degree ≤ 4`` or ``CSS``.
    """

    size: Size
    x: tuple[Each, ...] | None = None
    z: tuple[Each, ...] | None = None
    promises: tuple[Promise, ...] = ()

    @property
    def parts(self) -> list[str]:
        logical = [row(bar, r) for bar, r in (("X̄", self.x), ("Z̄", self.z)) if r is not None]
        return [str(self.size), *logical, *map(str, self.promises)]

    def __str__(self) -> str:
        return ", ".join(self.parts)


@dataclass(frozen=True)
class Inside(Node):
    """``Iceberg(m) ∘ Surface(d)``: a block of the second code is in the place of every qubit of the first one."""

    outer: Type
    inner: Type

    def __str__(self) -> str:
        return f"{self.outer} ∘ {self.inner}"


@dataclass(frozen=True)
class CodeDef(Node):
    """A stabilizer code. Its checks are operators, or the rows of one matrix for X and of one for Z, or the code is made of
    two others.

    `where` has the names of matrices.
    """

    name: str
    parameters: tuple[Typed, ...]
    claims: Claims
    checks: tuple[Each, ...] | tuple[Rows, ...] | Inside
    where: tuple[Where | Generators, ...] = ()

    @property
    def matrices(self) -> tuple[Rows, ...]:
        """The checks, if they are given by matrices."""
        if isinstance(self.checks, Inside):
            return ()
        return tuple(c for c in self.checks if isinstance(c, Rows))

    @property
    def specification(self) -> str:
        return behind(self.name, _headed(self), self.claims.parts)

    @property
    def body(self) -> str:
        if isinstance(self.checks, Inside):
            return str(self.checks)
        given = [e for e in self.checks if isinstance(e, Each)]
        text = listing(given) if given else f"⟨{', '.join(map(str, self.checks))}⟩"
        if self.where:
            text += f"\nwhere {f',{chr(10)}      '.join(map(str, self.where))}"
        return text

    def __str__(self) -> str:
        return f"code {self.specification} ≔\n{_indented(self.body)}"


# The parser

STARTS = ("def", "code", "noise", "")
"""With these words the next definition begins, or the text is over."""


def parse(text: str) -> tuple[Def | CodeDef | NoiseDef, ...]:
    """Reads the programs, the codes and the noise models in a text.

    Raises:
        LanguageError: With the line, the column, and what should stand there.
    """
    reader = _Reader(text)
    found: list[Def | CodeDef | NoiseDef] = []
    while reader.now.kind != "end":
        place = reader.now.place
        if reader.take("noise"):
            inner = NoiseReader(reader)
            found.append(inner.noise(place))
            reader.at = inner.at
        else:
            found.append(reader.code(place) if reader.take("code") else reader.definition())
    if not found:
        raise LanguageError(
            "there is nothing: a program begins with def, a code with code, a noise model with noise",
            Place(1, 1),
        )
    return tuple(found)


def operator(text: str) -> Expression:
    """Reads one operator, such as ``X[0]·X[3]``."""
    reader = _Reader(text)
    found = reader.expression()
    reader.end("the operator")
    return found


def claims(text: str) -> Claims:
    """Reads ``⟦n, k, d⟧, weight ≤ 4``: what stands behind ⊨ in a code."""
    reader = _Reader(text)
    found = reader.claims()
    reader.end("the specification")
    return found


PROMISES = {"distance": "≥≤=", "weight": "≤", "degree": "≤", "CSS": ""}
"""What a code can promise, and with which signs."""


class _Reader(Expressions):
    """Reads the parts of a program, each by its own method."""

    codes = True
    behind = ("max", "then")

    # Definitions

    def definition(self) -> Def:
        place = self.now.place
        self.need("def", "that begins a program")
        name = self.kind("word", "the name of the program")
        parameters = self.parameters()
        self.need(":", "and the type of the result")
        if self.take("("):
            results: tuple[Typed, ...] = () if self.now.text == ")" else self.many(self.typed)
            self.need(")", "after the results")
        else:
            results = tuple(Typed((), t, place=t.place) for t in self.many(self.type, "⊗"))
        lines = self.many(self.line) if self.take("⊨") else ()
        self.need("≔", "and the steps of the program")
        body = self.steps()
        if self.now.text not in STARTS:
            raise self.expected("';' and the next step")
        flows = tuple(x for x in lines if isinstance(x, Flow))
        bounds = tuple(x for x in lines if not isinstance(x, Flow))
        return Def(name, parameters, results, flows, body, bounds, place=place)

    def code(self, place: Place) -> CodeDef:
        name = self.kind("word", "the name of the code")
        parameters = self.parameters()
        self.need("⊨", "and ⟦n, k, d⟧")
        claimed = self.claims()
        self.need("≔", "and the checks, or ',' and the next promise")
        rows = self.all[self.at + 2].text == ":" if self.now.text == "⟨" else False
        checks = self.inside() or (self.rows() if rows else self.family())
        where = (
            self.many(self.where) if not isinstance(checks, Inside) and self.take("where") else ()
        )
        if self.now.text not in STARTS:
            raise self.expected("the end of the code")
        return CodeDef(name, parameters, claimed, checks, where, place=place)

    def claims(self) -> Claims:
        """``⟦n, k, d⟧, X̄ = P, Z̄ = Q, weight ≤ 4``."""
        place, size = self.now.place, self.size()
        given: dict[str, tuple[Each, ...]] = {}
        promises: list[Promise] = []
        while self.take(","):
            if self.now.kind != "bar":
                promises.append(self.promised())
                continue
            bar = self.kind("bar", "")
            if bar == "Ȳ" or bar in given:
                raise LanguageError("X̄ and Z̄ are given, each one once", self.all[self.at - 1].place)
            self.need("=", "and the logical operators")
            given[bar] = self.family()
        if len(given) == 1:
            raise self.expected(f"',' and {'Z̄' if 'X̄' in given else 'X̄'}, too")
        return Claims(size, given.get("X̄"), given.get("Z̄"), tuple(promises), place=place)

    def size(self) -> Size:
        """``⟦n, k, d⟧``, ``⟦n, k, ≥ d⟧``, ``⟦n, k, ≤ d⟧`` or ``⟦n, k⟧``."""
        place = self.now.place
        if not self.take("⟦") and not (self.take("[") and self.take("[")):
            raise self.expected("⟦n, k, d⟧")
        n, d, sign = self.expression(), None, ""
        self.need(",", "and k: a code has two or three numbers, ⟦n, k⟧ or ⟦n, k, d⟧")
        k = self.expression()
        if self.take(","):
            if self.now.text in ("≥", "≤"):
                sign = self.now.text
                self.at += 1
            d = self.expression()
        if not self.take("⟧") and not (self.take("]") and self.take("]")):
            raise self.expected("'⟧' after the numbers")
        return Size(n, k, d, sign, place=place)

    def promised(self) -> Promise:
        """``weight ≤ 4``, perhaps with ``assume`` before it."""
        place, assumed = self.now.place, self.take("assume")
        if self.now.text in ("⟦", "["):
            raise LanguageError(
                "⟦n, k, d⟧ stands first, and n and k are never assumed. Of the distance it can be said: "
                "⟦n, k⟧, assume distance ≥ d",
                self.now.place,
            )
        there, word = self.now.place, self.now.text
        if word not in PROMISES:
            raise self.expected("a promise: distance ≥ d, weight ≤ w, degree ≤ w or CSS")
        self.at += 1
        of: Expression = Name(word, place=there)
        if signs := PROMISES[word]:
            sign = self.now.text
            if sign not in tuple(signs):
                raise self.expected(f"{' or '.join(signs)} and a number after {word}")
            self.at += 1
            of = Binary(sign, (of, self.expression(5)), place=there)
        return Promise(of, assumed, place=place)

    def inside(self) -> Inside | None:
        """``A(m) ∘ B(d)``, or None if something else stands there."""
        place, after, deep = self.now.place, self.at + 1, 0
        while self.now.kind == "word" and (deep or self.all[after].text == "("):
            deep += {"(": 1, ")": -1}.get(self.all[after].text, 0)
            after += 1
            if not deep or self.all[after].text in STARTS:
                break
        if self.now.kind != "word" or self.all[after].text != "∘":
            return None
        outer = self.type()
        self.need("∘", "")
        found = Inside(outer, self.type(), place=place)
        if self.now.text == "∘":
            raise LanguageError(
                "A ∘ B ∘ C needs a name for one part: code D ⊨ … ≔ B ∘ C, and then A ∘ D",
                self.now.place,
            )
        return found

    def family(self) -> tuple[Each, ...]:
        """One operator, or ``⟨ ... ⟩``."""
        if not self.take("⟨"):
            place = self.now.place
            return (Each(self.expression(), place=place),)
        found = () if self.now.text == "⟩" else self.many(self.each)
        self.need("⟩", "after the operators")
        return found

    # Matrices

    def rows(self) -> tuple[Rows, ...]:
        """``⟨X: A, Z: B⟩``. One of them can be missing."""
        self.need("⟨", "")
        found = self.many(self.letter)
        if [r.letter for r in found] not in (["X"], ["Z"], ["X", "Z"]):
            raise LanguageError(
                "matrices are given as ⟨X: A, Z: B⟩, each one once", found[-1].place
            )
        self.need("⟩", "after the matrices")
        return found

    def letter(self) -> Rows:
        place, letter = self.now.place, self.kind("word", "X: and a matrix, or Z: and a matrix")
        self.need(":", "and a matrix. Matrices and operators cannot be mixed")
        return Rows(letter, self.matrix(), place=place)

    def where(self) -> Where | Generators:
        """``h = [101, 011]`` or ``x, y ∈ ℤ₁₂ × ℤ₆``."""
        place, name = self.now.place, self.kind("word", "the name of a matrix")
        if self.now.text not in (",", "∈"):
            self.need("=", "and the matrix")
            return Where(name, self.matrix(), place=place)
        names = [name]
        while self.take(","):
            names.append(self.kind("word", "the name of a generator"))
        self.need("∈", "and a group, such as ℤ₁₂ × ℤ₆")
        sizes = [self.cyclic()]
        while self.take("×") or self.take("·"):
            sizes.append(self.cyclic())
        return Generators(tuple(names), tuple(sizes), place=place)

    def cyclic(self) -> Expression:
        """The n of ``ℤₙ``, which can be written ``ℤ[n]``."""
        self.need("ℤ", "and the size of the group: ℤ₁₂ or ℤ[n]")
        return self.index("and the number of its elements: ℤ[n]")

    def index(self, what: str) -> Expression:
        """A subscript, or ``[n]``."""
        if self.now.kind == "subscript":
            return self.lowered()
        self.need("[", what)
        size = self.expression()
        self.need("]", "after the number")
        return size

    def matrix(self) -> Matrix:
        """``A + B``, where A and B can be products ``A ⊗ B`` or ``A·B``."""
        place = self.now.place
        parts = self.nested(lambda: self.many(self.product, "+"))
        return Plus(parts, place=place) if len(parts) > 1 else parts[0]

    def product(self) -> Matrix:
        place, sign = self.now.place, ""
        parts = [self.raised()]
        while self.now.text in ("⊗", "·"):
            if sign not in ("", self.now.text):
                raise LanguageError("⊗ and · need parentheses", self.now.place)
            sign = self.now.text
            self.at += 1
            parts.append(self.raised())
        if not sign:
            return parts[0]
        return (Kron if sign == "⊗" else Times)(tuple(parts), place=place)

    def raised(self) -> Matrix:
        """A matrix, perhaps with ᵀ, which can be written ^T, or with a power."""
        place, found = self.now.place, self.one_matrix()
        while self.now.text in ("ᵀ", "^"):
            if self.take("ᵀ"):
                found = Turned(found, place=place)
                continue
            self.at += 1
            if self.take("T"):
                found = Turned(found, place=place)
            elif self.now.kind in ("number", "word") or self.now.text == "(":
                found = Power(found, self.part(), place=place)
            else:
                raise self.expected("T or a number: A^T is the matrix turned around, and A² is A·A")
        return found

    def one_matrix(self) -> Matrix:
        place = self.now.place
        if self.take("("):
            inside = self.matrix()
            self.need(")", "that closes the parenthesis")
            return inside
        if self.take("["):
            bits = self.now.kind == "number" and self.all[self.at + 1].text in (",", "]")
            if bits:
                rows = self.many(self.bits)
                self.need("]", "after the rows")
                return Bits(rows, place=place)
            parts = self.many(self.side_by_side)
            if len(parts) == 1 and not isinstance(parts[0], Beside):
                raise self.expected("'|' and the matrix at the right side: [A | B]")
            self.need("]", "after the matrix")
            return Above(parts, place=place) if len(parts) > 1 else parts[0]
        if self.now.kind == "word":
            return self.name()
        if self.kind("number", "a matrix: a name, 1[n] or [101, 011]") != "1":
            raise LanguageError("a matrix is a name, 1[n] or [101, 011]", place)
        if self.now.kind != "subscript" and self.now.text != "[":
            return One(None, place=place)
        return One(self.index("and the number of its rows: 1[n]"), place=place)

    def side_by_side(self) -> Matrix:
        place, parts = self.now.place, self.many(self.matrix, "|")
        return Beside(parts, place=place) if len(parts) > 1 else parts[0]

    def bits(self) -> str:
        place, row = self.now.place, self.kind("number", "a row, such as 1010")
        if set(row) - {"0", "1"}:
            raise LanguageError(f"{row} is not a row of 0 and 1", place)
        return row

    def each(self) -> Each:
        place, of = self.now.place, self.expression()
        if not self.take("|"):
            return Each(of, place=place)
        return Each(of, self.ranges(), place=place)

    def line(self) -> Flow | Expression:
        """``P ↦ Q``, or ``2 ≤ rounds ≤ 4``."""
        start, first = self.at, self.expression()
        if isinstance(first, Binary) and first.sign in "≤=" and self.now.text != "↦":
            return first
        self.at = start
        return self.flow()

    def flow(self) -> Flow:
        place, before = self.now.place, self.expression()
        self.need("↦", "and what it becomes")
        after = self.expression()
        return Flow(before, after, self.ranges() if self.take("|") else (), place=place)

    # Steps

    def steps(self) -> tuple[Step, ...]:
        found: list[Step] = []
        while self.now.text not in ("}", "|", *STARTS):
            if found and isinstance(found[-1], Return):
                raise LanguageError("nothing can stand after return", self.now.place)
            found.append(self.step())
            if not self.take(";"):
                break
        return tuple(found)

    def block(self) -> tuple[Step, ...]:
        self.need("{", "that begins the block")
        found = self.nested(self.steps)
        self.need("}", "or ';' after this step")
        return found

    def step(self) -> Step:
        place = self.now.place
        if self.take("return"):
            return Return(self.many(self.name), place=place)
        if self.now.text in ("abort", "skip", "tick"):
            self.at += 1
            return Stop(self.all[self.at - 1].text, place=place)
        if self.take("if"):
            condition, yes = self.expression(), self.block()
            if not self.take("else"):
                return If(condition, yes, place=place)
            inner = self.now.text == "if"
            return If(condition, yes, (self.step(),) if inner else self.block(), place=place)
        if self.take("while"):
            condition = self.expression()
            self.need(
                "max", "and how often the loop runs at most, as in 'while again = 1 max 3 { ... }'"
            )
            most, then = self.expression(), LIMITS[0]
            if self.take("then"):
                then = LIMITS[self.take("discard")]
                if then == LIMITS[0]:
                    self.need("go", "because at its limit a loop can 'go on' or 'discard'")
                    self.need("on", "because at its limit a loop can 'go on' or 'discard'")
            return While(condition, most, self.block(), then, place=place)
        if self.take("for"):
            return For(self.ranges(), self.block(), place=place)
        if self.take("match"):
            return self.match(place)
        start, first = self.at, self.expression()
        if self.now.text not in ("←", ","):
            return Do(first, place=place)
        self.at = start
        targets = self.many(self.target)
        self.need("←", "after the names")
        if self.now.kind == "ket":
            return Bind(targets, self.kind("ket", ""), place=place)
        if self.now.text == "⟨":
            return Bind(targets, self.family(), place=place)
        return Bind(targets, self.expression(), place=place)

    def target(self) -> Name | Index:
        place, kind, found = self.now.place, self.now.kind, self.part()
        if kind != "word" or not isinstance(found, (Name, Index)):
            raise LanguageError("before ← stand names, such as m or s[0]", place)
        return found

    def name(self) -> Name:
        place = self.now.place
        return Name(self.kind("word", "the name of a result"), place=place)

    def match(self, place: Place) -> Match:
        name = self.kind("word", "the name of a number")
        self.need("{", "that begins the cases")
        self.take("|")
        self.need("0", "for the first case")
        self.need("⇒", "after the case")
        zero = self.nested(self.steps)
        self.need("|", f"and the case {name} + 1")
        for sign in (name, "+", "1", "⇒"):
            self.need(sign, f"because the second case is {name} + 1")
        more = self.nested(self.steps)
        self.need("}", "or ';' after this step")
        return Match(name, zero, more, place=place)
