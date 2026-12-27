"""Reads a proof that a person or a machine has written in the notation in which proofs are printed.

.. code-block:: text

    X(a) ↦ X(b)
      { X(a) }          b ← |0⟩
      { X(a) }          x ← M(X(a)·X(b))
      { (−1)^x·X(b) }   z ← M(Z(a))
      { (−1)^x·X(b) }   Z(b)^x
      { X(b) }          X(b)^z            { X(b) }

A proof has a part for each line of the specification, and the program stands in it line by line. ``{ … }`` before a line says
what holds there. What is left out is looked for here: single assertions, and whole lines of the specification. The numbers, the rules and
the last line with ∴ can be there, so the text of a printed proof is read again as the same proof.

What is read here is only where to look. The proof is then written for Lean and checked as every other one.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..language.expressions import Expression
from ..language.source import LanguageError, Place
from . import _algebra as algebra
from . import _proof as proof
from ._algebra import ANY, Assertion, Condition, Is, Word
from ._meaning import (
    Block,
    Line,
    Lost,
    Meaning,
    Measure,
    Qubits,
    Row,
    Value,
    bit,
    pauli,
    with_codes,
)
from ._syntax import Flow, _Reader

_FLOW = re.compile(r"↦|\|->")
_CASE = re.compile(r"\s*for (.*):\s*$")
_NEVER = re.compile(r"(.*) never happens\b")
_LAST = re.compile(r"\s*∴")
_FOUND_HERE = re.compile(
    r"\s*(The checks of the result |These results are certain|A derivation was found|The bits that go in )"
)
_NUMBER = re.compile(r"^\s*\d+(\.\d+)*\s+(?=\{)")
_RULE = re.compile(r"\s+by H-.*$")
_STATUS = re.compile("[✓○✗⚠]")


@dataclass
class Case:
    """The lines for some results: ``for x = 1, y = 0:``.

    Attributes:
        says: The results, or "".
        never: Whether these results never happen.
        lines: The lines of the text, by their numbers.
        at: Where it begins.
    """

    says: str
    at: Place
    never: bool = False
    lines: dict[int, str] = field(default_factory=dict)


def looks(text: str) -> bool:
    """Whether this is a proof in our notation, and not one in Lean."""
    begins = re.compile(rf"{_NUMBER.pattern}|\s*\{{|{_LAST.pattern}|{_NEVER.pattern}")
    lean = re.compile(r"\s*(by(?! H-)|def|theorem|lemma)\b")
    rows = text.splitlines()
    return any(map(begins.match, rows)) and not any(map(lean.match, rows))


def parts(text: str, flows: Sequence[Flow]) -> dict[int, list[Case]]:
    """The proof of each line of the specification, by its number."""
    found: dict[int, list[Case]] = {}
    names, now = [str(f) for f in flows], list[Case]()
    here, skip = False, False  # in a part, or in one that is found here in any case
    if not any(_FLOW.search(row) and not _LAST.match(row) for row in text.splitlines()):
        if len(flows) != 1:
            raise LanguageError("before each part stands a line of the specification", Place(1, 1))
        now, here = found.setdefault(0, []), True
    for i, row in enumerate(text.splitlines(), 1):
        place = Place(i, len(row) - len(row.lstrip()) + 1)
        if _FOUND_HERE.match(row) or _LAST.match(row):
            here, skip = False, not _LAST.match(row) or skip
        elif _FLOW.search(row) and not re.match(r"\s*that is ", row):
            reader = _Reader(row)
            says = str(reader.flow())
            reader.end("this line of the specification")
            if says not in names:
                raise LanguageError(f"the specification has no line {says}", place)
            if names.index(says) in found:
                raise LanguageError(f"{says} has two proofs", place)
            now, here, skip = found.setdefault(names.index(says), []), True, False
        elif here and (m := _NEVER.match(row)):
            now.append(Case(m[1].strip(), place, never=True))
        elif here and (m := _CASE.match(row)):
            now.append(Case(m[1], place))
        elif here and row.strip() and not re.match(r"\s*that is ", row):
            if not now or now[-1].never:
                now.append(Case("", place))
            now[-1].lines[i] = _RULE.sub("", _NUMBER.sub(lambda m: " " * len(m[0]), row))
        elif row.strip() and not (skip or here or not found and _STATUS.search(row)):
            raise LanguageError("this line belongs to no line of the specification", place)
    return found


_OPERATOR = r"(S|[XZ]\u0304|\u0232|[XYZ]bar)(\[[^\]]*\])?\("  # of a code


def _named(text: str) -> str:
    """Names such as ``Check.b`` and ``result 3`` as one word. But ``Steane.S[0](m)`` is a sum of bits, and no name."""
    text = re.sub(rf"(?<=\w)\.(?!{_OPERATOR})(?=[^\W\d])", "ꞏ", text)
    return re.sub(r"\bresult (?=\d)", "resultꞏ", text)


class _Lines(_Reader):
    """Reads the lines of one case, next to those of the program."""

    def __init__(self, case: Case, made: Meaning) -> None:
        last = max(case.lines, default=0)
        super().__init__(_named("\n".join(case.lines.get(i, "") for i in range(1, last + 1))))
        self.made, self.given = made, dict[int, Assertion]()
        self.names = _names(made)

    def branch(self, rows: Sequence[Row]) -> None:
        """The lines of a branch. A name of a result means the one that is measured there."""
        before = self.names
        own = {
            row.text.split(" ←")[0]: algebra.Sum(1 << row.first)
            for row in rows
            if isinstance(row, Line)
            and len(row.commands) == 1
            and isinstance(row.commands[0], Measure)
        }
        self.names = {**before, **{_named(n): v for n, v in own.items() if n in self.made.results}}
        self.need("{", "that begins the branch")
        self.lines(rows)
        self.need("}", "after the branch")
        self.names = before

    def bit(self, e: Expression) -> Condition:
        return with_codes(e, self.names, lambda t: self.made.codes[str(t)].sheet)

    def assertion(self) -> Assertion:
        """What stands between ``{`` and ``}``."""
        if self.now.text == "(" and self.all[self.at + 1].text == "if":
            self.at += 1
            found = self.nested(self.assertion)
            self.need(")", "after the assertion")
        elif self.take("anything"):
            found = ANY
        elif self.take("if"):
            on = self.bit(self.expression())
            self.need("then", "after the condition")
            yes = self.nested(self.assertion)
            self.need("else", "after what holds if it is true")
            found = algebra.branch(on, yes, self.nested(self.assertion))
        else:
            word, sign = pauli(self.expression(), self.names)
            found = algebra.branch(sign, Is(-word), Is(word))
        if self.take("where"):
            for e in self.many(self.expression):
                found = algebra.only(self.bit(e), found)
        return found

    def holds(self) -> list[tuple[Assertion, Place]]:
        """All assertions that stand here."""
        found = []
        while self.now.text == "{":
            place = self.now.place
            self.at += 1
            found.append((self.assertion(), place))
            self.need("}", "after the assertion")
        return found

    def command(self, text: str) -> None:
        """This command of the program has to be next."""
        for token in _Reader(_named(text)).all[:-1]:
            if self.now.text != token.text or self.now.kind == "end":
                seen = f"'{self.now.text}'" if self.now.text else "the end"
                raise LanguageError(
                    f"the next line of the program is '{text}', but there is {seen}", self.now.place
                )
            self.at += 1

    def lines(self, rows: Sequence[Row]) -> None:
        """The lines of the program, each with what holds before it."""
        for i, row in enumerate(rows):
            some = self.holds()
            if len(some) > 1 and i and not proof.same(some[0][0], some[-1][0]):
                raise LanguageError(
                    "after one line and before the next one stand two different assertions",
                    some[-1][1],
                )
            if some:
                self.given[id(row)] = some[-1][0]
            self.command(row.text)
            if isinstance(row, proof.Fork):
                self.branch(row.yes)
                if self.take("else"):
                    self.branch(row.no)
                elif row.no:
                    raise self.expected("'else'")
        if (some := self.holds()) and rows:
            self.given[id(rows)] = some[0][0]


def _names(made: Meaning) -> dict[str, Value]:
    """What the names in a printed proof stand for."""
    found: dict[str, Value] = {}
    for side in (made.inputs, made.outputs):
        found.update((name, v) for name, v in side.items() if isinstance(v, Block))
    registers: dict[str, list[int]] = {}
    for q, name in enumerate(made.qubits):
        registers.setdefault(name.split("[")[0], []).append(q)
    for name in registers:
        if name not in found:
            found[name] = Qubits(made.register(registers[name][0])[1])
    found.update((name, Qubits([q])) for q, name in enumerate(made.qubits))
    for i, name in enumerate(made.results):
        own = name or f"result {i}"
        twice = made.outputs.get(own, Lost(f"{own} has two meanings here"))
        found[own] = twice if own in found else algebra.Sum(1 << i)
    return {_named(name): value for name, value in found.items()}


def _when(case: Case, made: Meaning) -> list[tuple[int, bool]]:
    """``x = 1, y = 0``: the sums, and their values."""
    reader = _Reader(_named(case.says))
    found = []
    for e in reader.many(reader.expression):
        of, value = _sum(bit(e, _names(made)), True)
        if not of:
            raise LanguageError(f"{e} is no value of a sum of results", case.at)
        found.append((of, value))
    reader.end("the results of this case")
    return found


def _sum(e: Condition, value: bool) -> tuple[int, bool]:
    """The sum of results and its value, for a condition that has this value. The sum is 0 if it is another condition."""
    if isinstance(e, algebra.Not):
        return _sum(e.of, not value)
    if isinstance(e, algebra.Sum):
        return e.of, value
    (a, x), (b, y) = _sum(e.left, True), _sum(e.right, True)
    return (a ^ b, value ^ x ^ y) if e.sign == "⊕" and a and b else (0, value)


def _tree(
    leaves: list[tuple[list[tuple[int, bool]], proof.Derivation | proof.Never]], at: Place
) -> proof.Tree:
    """One proof from those of its cases."""
    if len(leaves) == 1 and not leaves[0][0]:
        return leaves[0][1]
    if not leaves or not leaves[0][0]:
        raise LanguageError("the cases do not cover all results", at)
    of = leaves[0][0][0][0]
    if any(not when or when[0][0] != of for when, _ in leaves):
        raise LanguageError("all cases have to begin with the same sum of results", at)
    yes, no = ([(w[1:], t) for w, t in leaves if w[0][1] == v] for v in (True, False))
    return proof.Split(of, _tree(yes, at), _tree(no, at))


def read(
    cases: Sequence[Meaning], every: Sequence[Case], before: Word, after: Assertion
) -> tuple[proof.Tree, ...]:
    """The proof of ``before ↦ after`` for each of the two cases of a recursion, or for the one program."""

    def one(case: Case, made: Meaning, when: algebra.When = ()) -> proof.Derivation:
        reader = _Lines(case, made)
        reader.lines(made.rows)
        reader.end("the program")
        return proof.follow(made, before, after, reader.given, when)

    if len(cases) == 2:
        if [bool(re.match(r"\w+ (= 0$|\+ 1\b)", c.says)) for c in every] != [True, True]:
            raise LanguageError("it needs a part 'for n = 0:' and one 'for n + 1:'", every[0].at)
        return tuple(one(case, made) for case, made in zip(every, cases))
    made, leaves = cases[0], list[tuple[list[tuple[int, bool]], proof.Derivation | proof.Never]]()
    for case in every:
        when = _when(case, made) if case.says else []
        known = tuple(reversed(when))
        if not case.never:
            leaves.append((when, one(case, made, known)))
        elif found := proof.never(made, known):
            leaves.append((when, found))
        else:
            raise LanguageError(f"no proof was found that {case.says} never happens", case.at)
    return (_tree(leaves, every[0].at),)


__all__ = ["looks", "parts", "read"]
