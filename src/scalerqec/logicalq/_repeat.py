"""Any number of rounds of a program: the proof, by H-repeat, that they meet the specification of one round.

If a program gives back what it gets, then its specification says what ``k`` rounds of it do, too:

* a line about something that is known, such as ``S[i](q) ↦ (−1)^s[i]``, is true for every round, with its own results;
* what every round gives back up to a sign, such as ``X̄(q)``, all rounds together give back with all these signs.

One proof is enough for every ``k``. It uses the proof for one round, and nothing about how that was found.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from functools import cached_property
from typing import TYPE_CHECKING

from ..language.checked import Unproved
from ..language.expressions import Binary, Expression, Unary
from ..language.shown import Text
from . import _check as rules
from ._algebra import Assertion, Cases, Group, Is, Word, plain
from ._lean import Proved
from ._meaning import Block, Value, choices, placed
from ._proof_text import Op
from ._statement import words

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ._program import Program

_END = "\n#print axioms meets\nend LogicalQ.Checked\n"
_MORE = """
/-- For every line of the specification: which checks of the input it is about, or 0 if something comes back -/
def about : List ℕ := [{about}]
{all}
/-- **Any number of rounds meets the specification**, with the results of all rounds. -/
theorem rounds_meet (k : ℕ) : (program.times k).Meets (spec.flatMap (repeated program.outputs k)) :=
  {proof} k

-- For two rounds, Lean prints it.
#guard (program.times 2).says (spec.flatMap (repeated program.outputs 2)) = [
  {two}]

#print axioms meets
#print axioms rounds_meet
end LogicalQ.Checked
"""

_ALL = """
/-- All checks of the blocks, before a round and after it -/
def all : List (Word {n}) := {checks}
"""
_LARGE = """\
Many.repeat meets (S := all) (used := about) {bits} rfl
    first last (Nat.le_of_ble_eq_true rfl) (Nat.le_of_ble_eq_true rfl)
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)"""
_TOGETHER = "\ndef first : "  # the lines go through the circuit together, see `_proof_text.shared`
LARGE = 100
"""With more checks than this, all of them are written down once, because Lean needs too long to make them again for every line."""


def _known(v: Value) -> bool:
    """Whether this is a block whose checks are all 1."""
    return isinstance(v, Block) and v.known is True


def checks(side: Mapping[str, Value]) -> list[Word]:
    """All checks of the blocks on one side, also those that are products of others."""
    blocks = [v for v in side.values() if isinstance(v, Block)]
    return [placed(p, block) for block in blocks for p in block.code.checks]


class Repeated(Proved):
    """The proof that ``k`` rounds of a program meet its specification, for every ``k``.

    Attributes:
        of: The program, which is one round.
    """

    def __init__(self, of: Program) -> None:
        self.of = of

    @cached_property
    def _found(self) -> tuple[tuple[int, ...], str]:
        """Which checks of the input each line is about, as the bits of a number. And why this is not possible, or ""."""
        of = self.of
        made = of.cases[0]
        sides = made.inputs, made.outputs
        if made.known or any(isinstance(v, Block) and v.bits for v in made.outputs.values()):
            return (), "H-repeat is about checks without a sign, and no bit can go in"
        # with the type Code[?] nothing is known about the checks
        before, after = (checks({k: v for k, v in s.items() if _known(v)}) for s in sides)
        if set(before) != set(after):
            return (), f"{of.title} does not give back the blocks that it gets"
        group, found = Group(len(made.qubits), before), list[int]()
        place = {id(w): i for i, w in reversed([*enumerate(before)])}
        for flow, (a, b) in zip(of.instances, of.flows, strict=True):
            back = _operator(b)
            if back is None:
                return (), f"the line {flow} says different things for different results"
            if back.qubits:
                if plain(a) != plain(back) or str(flow.before).startswith("−"):
                    return (), f"the line {flow} does not give back what it is about"
                found.append(0)
            elif (used := group.parts(a)) is None:
                return (), f"after one round, nobody knows what {flow.before} is"
            else:
                words = [w for i, w in enumerate(group.words) if used >> i & 1]
                found.append(sum(1 << place[id(w)] for w in words))
        return tuple(found), ""

    @property
    def gap(self) -> str:
        if self.of.missing:
            return f"one round needs a value for {' and '.join(self.of.missing)}"
        return self.of.proof.gap or self._found[1]

    _by_hand = ".check()"  # it is ``round.repeated`` and ``memory.proof``

    @property
    def _subject(self) -> str:
        return f"the proof of any number of rounds of {self.of.name}"

    @property
    def theorems(self) -> int:
        return 2

    @cached_property
    def lean(self) -> Text:
        if self.gap:
            raise Unproved(f"any number of rounds of {self.of.name}", self.gap)
        one = self.of.proof.lean.text
        assert one.endswith(_END)
        two = [f'"{x}"' for x in self._two]
        about = ", ".join(map(hex, self._found[0]))
        made, n = self.of.cases[0], len(self.of.cases[0].qubits)
        file, all_, proof = "Repeat", "", "meets.repeat about (by decide +kernel)"
        if len(b := checks(made.inputs)) > LARGE and b == checks(made.outputs) and _TOGETHER in one:
            file, all_ = "Rounds", _ALL.format(n=n, checks=words(b, n))
            proof = _LARGE.format(bits=n.bit_length())
        more = _MORE.format(about=about, all=all_, proof=proof, two=",\n  ".join(two))
        return Text(f"import LogicalQ.{file}\n{one[: -len(_END)]}\n{more.lstrip(chr(10))}")

    @property
    def _two(self) -> Iterator[str]:
        """The specification of two rounds, as Lean prints it."""
        made = self.of.cases[0]
        bits = {name: len(v) for name, v in made.outputs.items() if isinstance(v, tuple)}
        for flow, (_, b) in zip(self.of.instances, self.of.flows, strict=True):
            back = _operator(b)
            assert back is not None
            signs, rest = _factors(flow.after)
            if back.qubits and signs:
                parts = [_later(s, r, bits) for r in (1, 0) for s in signs]
                yield f"{flow.before} ↦ {'·'.join([*parts, *rest])}"
            elif back.qubits:
                yield str(flow)
            else:
                yield from (f"{flow.before} ↦ {_later(str(flow.after), r, bits)}" for r in range(2))

    @property
    def again(self) -> str | None:
        """Multiplies the checks once more, with the second checker."""
        if self.gap or (own := self.of.proof.again):
            return "" if self.gap else own
        if own is None:
            return None
        made = self.of.cases[0]
        before = [Op(w.a, w.x, w.z) for w in checks(made.inputs)]
        for flow, (a, _), used in zip(self.of.instances, self.of.flows, self._found[0]):
            about = rules.product(before, used)
            if used and Op(a.a, a.x, a.z) not in (about, rules.minus(about)):
                return f"{flow} is not about these checks"
        return ""

    @property
    def _numbers(self) -> str:
        own = self.of.proof._numbers
        return f"{own} and any number of rounds" if own else " for any number of rounds"

    @property
    def lines(self) -> list[str]:
        """The specification of all rounds. The number of the round stands in front of the other index of a result."""
        of, found, ends = self.of, list[str](), iter(self.of.flows)
        names = "|".join(re.escape(t.names[0]) for t in of.definition.outputs if t.type.name == "𝔹")
        used = {r.name for flow in of.definition.flows for r in flow.over}
        t = next(x for x in ("r", "t", "round") if x not in used)
        for flow in of.definition.flows:
            row = [next(ends)[1] for _ in choices(flow.over, of.cases[0].inputs)]
            after = str(flow.after)
            if not names or not row or not re.search(rf"\b(?:{names})\b", after):
                found.append(str(flow))
                continue
            after = re.sub(rf"\b({names})\[", rf"\1[{t}, ", after)
            after = re.sub(rf"\b({names})\b(?!\[)", rf"\1[{t}]", after)
            back = _operator(row[0])
            all_ = "∏ " * bool(back and back.qubits)
            over = ", ".join([f"{t} ∈ {{0..rounds − 1}}", *map(str, flow.over)])
            found.append(f"{flow.before} ↦ {all_}{after} | {over}")
        return found

    @property
    def text(self) -> str:
        """What is proved, and how it follows from the proof for one round."""
        name = self.of.title
        head = f"Any number of rounds of {self.of.name}   {self.status}"
        if self.of.missing or self._found[1]:
            return head
        body = "\n".join(f"  {line}" for line in self.lines)
        return (
            f"{head}\n\n{body}\n\n"
            f"  1  {{ P }}   {name}   {{ P }}   for every P that comes back, up to the sign of this round, and for every check\n"
            f"  ∴  {{ P }}   repeat rounds {{ {name} }}   {{ P }}   by H-repeat, line 1, with the signs of all rounds"
        )


def _later(text: str, r: int, bits: Mapping[str, int]) -> str:
    """The same with the results of round r. `bits` says how many of them a name has in one round."""
    if not bits:
        return text

    def later(found: re.Match[str]) -> str:
        return f"{found[1]}[{r * bits[found[1]] + int(found[2] or 0)}]"

    return re.sub(rf"\b({'|'.join(map(re.escape, bits))})\b(?:\[(\d+)\])?", later, text)


def _factors(e: Expression) -> tuple[list[str], list[str]]:
    """The signs of an operator, and the rest, as Lean prints them one after the other."""
    if isinstance(e, Unary) and e.sign == "−":
        signs, rest = _factors(e.of)
        return ["−1", *signs], rest
    if isinstance(e, Binary) and e.sign == "·":
        parts = [_factors(p) for p in e.parts]
        return [s for signs, _ in parts for s in signs], [r for _, rest in parts for r in rest]
    if isinstance(e, Binary):  # (−1)^m
        return [str(e)], []
    return [], [str(e)]


def _operator(b: Assertion) -> Word | None:
    """What is behind the sign. None if this depends on the results."""
    if isinstance(b, Is):
        return b.word
    if isinstance(b, Cases):
        yes, no = _operator(b.yes), _operator(b.no)
        return yes if yes is not None and no is not None and plain(yes) == plain(no) else None
    return None
