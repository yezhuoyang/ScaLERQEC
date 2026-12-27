"""The proof that a code has everything that its specification says: one line and one rule for each promise."""

from __future__ import annotations

import re
import textwrap
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING

from ..language.checked import Unproved
from ..language.expressions import Binary, Expression
from ..language.reader import SUPERSCRIPTS
from ..language.shown import Text, listed, many
from . import _algebra as algebra
from . import _distance as distance
from . import _statement as statement
from ._algebra import Word
from ._lean import Proved
from ._statement import word
from ._syntax import WIDE

if TYPE_CHECKING:
    from ._code import Claim, Code, Sheet

MEANS = {
    "distance≥": ("lower", "AtLeast", "atLeast"),
    "distance≤": ("upper", "AtMost", "atMost"),
    "weight≤": ("weight", "Weight", "weight"),
    "degree≤": ("degree", "Degree", "degree"),
    "CSS": ("css", "CSS", "css"),
}
"""For every promise the name of its theorem in the text for Lean, its definition in ``Code.lean``, and its `Promise`."""
SIZE = ("commute", "count", "logical")
"""The three theorems for ⟦n, k⟧ with X̄ and Z̄."""
KERNEL = "(by decide +kernel)"
SHORT = 200
"""So many rounds are used to look for an error that shows that an assumption about the distance is wrong."""
FEW = 4
"""The printed proof has so many examples of errors that only one check sees. For large codes it has one."""


@dataclass(frozen=True)
class Theorem:
    """Theorems of ``LogicalQ/library``: a family of codes with one number.

    Attributes:
        family: The family in Lean.
        name: The theorem for ⟦n, k, d⟧ with X̄ and Z̄.
        first: It holds for this number and all larger ones.
        more: Theorems for other promises.
    """

    family: str
    name: str
    first: int = 0
    more: Mapping[str, str] = field(default_factory=dict)

    @property
    def module(self) -> str:
        return f"LogicalQ.library.{self.family.split('.')[0]}"


@dataclass(frozen=True)
class Step:
    """One line of the proof.

    Attributes:
        says: What it shows, as people read it.
        rules: The names of the rules.
        name: Its theorem in the text for Lean.
        means: What the theorem says about the code: a definition of ``Code.lean``.
        term: Its proof in Lean.
        why: The reasons, as people read them.
        given: Definitions that the proof in Lean uses.
    """

    says: str
    rules: str
    name: str
    means: str
    term: str
    why: tuple[str, ...] = ()
    given: tuple[str, ...] = ()


class CodeProof(Proved):
    """The proof that a code meets its specification."""

    def __init__(self, of: Code) -> None:
        self.of = of

    @property
    def theorems(self) -> int:
        return (
            1 if self.of.missing else 2
        )  # all promises, and that the operators are the written ones

    @property
    def assumed(self) -> tuple[str, ...]:
        if self.of.missing:
            return tuple(str(p.of) for p in self.of.claimed.promises if p.assumed)
        return tuple(str(c) for c in self.of.claims if c.assumed)

    # The two ends of the distance

    def _distance(self, sign: str) -> int:
        """The strongest claim for this end, or 0."""
        own = [c.value for c in self.of.claims if c.what == "distance" and c.sign == sign]
        return (max if sign == "≥" else min)(own, default=0)

    @cached_property
    def evidence(self) -> distance.Evidence | Word | None:
        """Why the distance is large enough, or an error that shows that it is not. None if nothing was found."""
        c = self.of.sheet
        return distance.evidence(c.n, self._distance("≥"), c.S, c.X, c.Z)

    @cached_property
    def lightest(self) -> Word | None:
        """An error that no check sees and that changes a logical qubit, on as few qubits as the text says."""
        c, d = self.of.sheet, self._distance("≤")
        return distance.light(c.n, d, c.S, c.X, c.Z) if d else None

    # What is wrong

    @property
    def gap(self) -> str:
        return self._gap[0]

    @cached_property
    def _gap(self) -> tuple[str, str]:
        """Why there is no proof, and the operator that is wrong."""
        if self.of.missing:
            return self._open(), ""
        c = self.of.sheet
        if c.wrong:
            return (f"{c.line}: {c.wrong}" if c.line else c.wrong), c.line
        ends = [x for x in self.of.claims if x.what == "distance"]
        for x in ends:
            for y in ends:
                if x.sign == "≥" and y.sign == "≤" and x.value > y.value:
                    return f"{x} and {y} contradict each other", ""
        for claim in self.of.claims:
            if why := self._false(c, claim):
                return f"{'the assumption is wrong: ' * claim.assumed}{why}", ""
        return "", ""

    def _open(self) -> str:
        """The same for a family without a number."""
        theorem, names = self.of.theorem, listed(self.of.missing)
        if not theorem:
            return f"it needs a value for {names}"
        for p in self.of.claimed.promises:
            if not p.assumed and str(p.of) not in theorem.more:
                return f"the library has no proof of {p} for every {names}"
        return ""

    def _false(self, c: Sheet, claim: Claim) -> str:
        """Why this promise is wrong or cannot be proved, or ""."""
        every, own = c.checks, claim.value
        if claim.what == "weight":
            i = max(range(len(every)), key=lambda i: algebra.weight(every[i]), default=0)
            size = algebra.weight(every[i]) if every else 0
            what = f"the check S[{i}] is on {many(size, 'qubit')}"
            return f"{what}, so {claim} is wrong" if size > own else ""
        if claim.what == "degree":
            size, q = max((sum(p.qubits >> q & 1 for p in every), -q) for q in range(c.n))
            return f"the qubit {-q} is in {size} checks, so {claim} is wrong" if size > own else ""
        if claim.what == "CSS":
            mixed = [p for p in every if p.x and p.z]
            return f"the check {c.text(mixed[0])} has X and Z" if mixed else ""
        if claim.sign == "≥":
            return self._too_close(c, claim)
        if claim.assumed or self.of.theorem or self.lightest is not None:
            return ""
        above = distance.evidence(c.n, own + 1, c.S, c.X, c.Z)
        if isinstance(above, distance.Evidence):
            return (
                f"the distance is larger than {own}: every error on up to {many(own, 'qubit')} is seen by a "
                "check, or changes no logical qubit"
            )
        return (
            f"no error on up to {many(own, 'qubit')} was found that no check sees and that changes a logical "
            f"qubit. If only the lower end is sure, write ⟦{c.n}, {c.k}, ≥ {own}⟧"
        )

    def _too_close(self, c: Sheet, claim: Claim) -> str:
        if self.of.theorem and not claim.assumed:
            return ""
        found = (
            distance.light(c.n, claim.value - 1, c.S, c.X, c.Z, SHORT)
            if claim.assumed
            else self.evidence
        )
        if isinstance(found, Word):
            return (
                f"the error {c.text(found)} is on {many(algebra.weight(found), 'qubit')}, no check sees it, "
                f"and it changes a logical qubit, so {claim} is wrong"
            )
        if found is None and not claim.assumed:
            return (
                f"no proof was found that the distance is at least {claim.value}, and there are too many errors "
                "to look at all of them"
            )
        return ""

    def complete(self) -> None:
        """Raises `Unproved` if there is no proof."""
        why, line = self._gap
        if why:
            raise Unproved(self.of.name, why.removeprefix(f"{line}: ") if line else why, line)

    # The lines

    @cached_property
    def steps(self) -> tuple[Step, ...]:
        """One line for each promise, and three for ⟦n, k⟧ with X̄ and Z̄."""
        self.complete()
        found = list[Step]()
        for step in self._every() if self.of.missing else self._one():
            twice = sum(s.name.rstrip("0123456789") == step.name for s in found)
            found.append(replace(step, name=f"{step.name}{twice + 1}") if twice else step)
        return tuple(found)

    def _one(self) -> Iterator[Step]:
        """The lines for a code with given numbers."""
        yield from map(self._shorter, _size(self.of.sheet))
        for claim in self.of.claims:
            if not claim.assumed:
                yield self._shorter(self._claim(self.of.sheet, claim))

    def _claim(self, c: Sheet, claim: Claim) -> Step:
        name, means, _ = MEANS[claim.what + claim.sign]
        means = f"{means} {claim.value}" if claim.sign else means
        step = Step(str(claim), f"C-{claim.what}", name, means, f"sheet.C_{name} {KERNEL}")
        if claim.what == "degree":
            return replace(step, term=f"{step.term} {KERNEL}")
        if claim.what != "distance" or self.of.theorem:
            return step
        if claim.sign == "≥":
            assert isinstance(self.evidence, distance.Evidence)
            given, term = self.evidence.lean()
            return replace(
                step,
                rules=f"C-distance, {self.evidence.rule}",
                term=f"sheet.C_distance {KERNEL} ({term})",
                why=(str(self.evidence),),
                given=tuple(given),
            )
        e = self.lightest
        assert e
        j, bar = next(
            (j, bar)
            for bar, row in (("X̄", c.X), ("Z̄", c.Z))
            for j, p in enumerate(row)
            if not e.commutes(p)
        )
        why = (
            f"{c.text(e)} is on {many(algebra.weight(e), 'qubit')}. It commutes with every check, and it "
            f"anticommutes with {bar}{f'[{j}]' * (c.k > 1)}"
        )
        term = f"sheet.C_operator {word(e, c.n)} {j} {KERNEL}"
        return replace(step, rules="C-operator", term=term, why=(why,))

    def _shorter(self, step: Step) -> Step:
        """The same line with a theorem of the library, if there is one."""
        theorem = self.of.theorem
        if (
            not theorem
            or step.name in ("weight", "degree", "css")
            and step.says not in theorem.more
        ):
            return step
        (number,) = self.of.numbers.values()
        term, name = f"{theorem.name} {number}{' (by decide)' * (theorem.first > 0)}", theorem.name
        term = f"({term}).{step.name}"
        if step.says in theorem.more:
            name = theorem.more[step.says]
            term = f"{name} {number}"
        return replace(step, rules=f"C-library ({name})", term=f"member ▸ {term}", why=(), given=())

    def _every(self) -> Iterator[Step]:
        """The lines for a family of the library, for every number."""
        theorem, (name,) = self.of.theorem, self.of.missing
        assert theorem
        has = f"{theorem.name} {name}{' h' * (theorem.first > 0)}"
        parts = [("⟦n, k⟧: the checks commute", "commute", "Commute")]
        parts += [("⟦n, k⟧: n − k checks are independent", "count", "Count")]
        parts += [("X̄ and Z̄ are logical operators", "logical", "Logical")]
        size = self.of.claimed.size
        for sign in (size.sign or "≥≤") * (size.d is not None):
            part, means, _ = MEANS["distance" + sign]
            assert size.d
            parts.append((f"distance {sign} {size.d}", part, f"{means} {_in_lean(size.d)}"))
        for says, part, means in parts:
            yield Step(says, f"C-library ({theorem.name})", part, means, f"({has}).{part}")
        for p in self.of.claimed.promises:
            if p.assumed:
                continue
            sign, value = (p.of.sign, p.of.parts[1]) if isinstance(p.of, Binary) else ("", None)
            what = str(p.of.parts[0] if isinstance(p.of, Binary) else p.of)
            part, means, _ = MEANS[what + sign]
            proof = theorem.more[str(p.of)]
            means += f" {_in_lean(value)}" if value else ""
            yield Step(str(p.of), f"C-library ({proof})", part, means, f"{proof} {name}")

    # The text for Lean

    @cached_property
    def lean(self) -> Text:
        steps, theorem = self.steps, self.of.theorem
        module = theorem.module if theorem else "LogicalQ.Certificate"
        out = [f"import {module}", "namespace LogicalQ.Checked", f"/-!\n{self.of.spec}\n-/", ""]
        about, given = "code", ""
        if self.of.missing:
            assert theorem
            (name,) = self.of.missing
            about = f"({theorem.family} {name})"
            given = f" ({name} : ℕ)" + f" (h : 0 < {name})" * (theorem.first > 0)
        else:
            c = self.of.sheet
            others = tuple(c.checks[i] for i in c.others)
            rows = {"S": c.S, "X": c.X, "Z": c.Z, **({"T": others} if others else {})}
            out[1:1] = ["import LogicalQ.Text"]
            out[2:2] = ["set_option maxRecDepth 100000", "set_option maxHeartbeats 0"]
            out += [
                *statement.code(c),
                "",
                "/-- The independent checks, and then the others -/",
                f"def sheet : Sheet {c.n} {c.k} where",
                *(f"  {key} := {statement.words(row, c.n)}" for key, row in rows.items()),
                "theorem same : code = sheet.code := Sheet.of_right rows_right (by decide +kernel)",
            ]
            if theorem:
                (number,) = self.of.numbers.values()
                out.append(
                    f"theorem member : sheet.code = {theorem.family} {number} := {KERNEL[1:-1]}"
                )
        for s in steps:
            out += s.given and ["", *s.given]
            term = s.term if self.of.missing else f"same ▸ {s.term}"
            out += ["", f"/-- {s.says} -/"]
            out += [f"theorem {s.name}{given} : {about}.{s.means} :=", f"  {term}"]
        out += self._together(about, given)
        names = ["rows_right"] * (not self.of.missing) + ["meets"]
        out += ["", *(f"#print axioms {name}" for name in names), "end LogicalQ.Checked", ""]
        return Text("\n".join(out))

    def _together(self, about: str, given: str) -> list[str]:
        """The specification, and the theorem that the code has all of it."""
        more = [s for s in self.steps if s.name not in SIZE]
        head = {means: claim for _, means, claim in MEANS.values()}
        claims = [
            f".{head[(w := s.means.split(' ', 1))[0]]} {' '.join(w[1:])}".rstrip() for s in more
        ]
        used = "".join(f" {name}" for name in re.findall(r"[(](\w+) :", given))
        number = f" {self.of.missing[0]}" if self.of.missing else ""
        proofs = [f"⟨{', '.join(name + used for name in SIZE)}⟩", *(s.name + used for s in more)]
        out = [
            "",
            "/-- The specification. What is only assumed is not there. -/",
            f"def spec{given.split(' (h', maxsplit=1)[0]} : List Promise := [{', '.join(['.size', *claims])}]",
        ]
        if not self.of.missing:
            c = self.of.sheet
            texts = [f"⟦{c.n}, {c.k}⟧", *(str(x) for x in self.of.claims if not x.assumed)]
            says = ", ".join(map(statement.quoted, texts))
            out.append(f"#guard spec.map (·.text {c.n} {c.k}) = [{says}]")
        return [
            *out,
            "",
            "/-- **The code meets its specification.** -/",
            f"theorem meets{given} : ∀ c ∈ spec{number}, {about}.Has c :=",
            f"  {statement.members(proofs)}",
        ]

    # The text for people

    @property
    def _numbers(self) -> str:
        if self.of.missing and self.of.theorem:
            return f" for every {self.of.missing[0]} ≥ {self.of.theorem.first}"
        return ""

    @property
    def text(self) -> str:
        """What is proved, and how."""
        out = [f"{self.of.name}   {self.status}", ""]
        if self.gap:
            return "\n".join(out)
        wide = max(len(s.says) for s in self.steps)
        for i, s in enumerate(self.steps, 1):
            out.append(f"  {i}  {s.says:{wide}}   by {s.rules}")
            out += [f"       {row}" for w in s.why for row in _wrapped(w)]
        out += [f"  –  {a:{wide}}   ASSUMED" for a in self.assumed]
        spec = textwrap.indent(self.of.spec.text, "     ").strip()
        last = f"lines 1 to {len(self.steps)}" + ", and what is assumed" * bool(self.assumed)
        out += ["", f"  ∴  {spec}", f"     by {last}"]
        if theorem := self.of.theorem:
            these = "each number that is used" if self.of.missing else "this number"
            out += [
                "",
                f"  C-library: a theorem for every number, about {theorem.family} in the library.",
            ]
            out.append(
                f"  For {these}, Lean compares the operators of the text with it, one by one."
            )
        return "\n".join(out)


def _wrapped(text: str) -> list[str]:
    """Lines that are not too long. A product is only broken after one of its signs."""
    return [row.replace("· ", "·") for row in textwrap.wrap(text.replace("·", "· "), WIDE - 10)]


def _size(c: Sheet) -> Iterator[Step]:
    """The lines for ⟦n, k⟧ with X̄ and Z̄."""
    names, m = [f"S[{i}]" for i in c.free], len(c.free)
    says = "S[i]·S[j] = S[j]·S[i]" if m > 1 else "there is no other check" if m else "no check"
    yield Step(says, "C-commute", "commute", "Commute", f"sheet.C_commute {KERNEL}")
    errors = algebra.witnesses(c.S, c.n)
    few = FEW if c.n <= WIDE // 2 else 1
    why = [f"only {n} sees the error {c.text(e)}" for n, e in list(zip(names, errors))[:few]]
    if m > few:
        why.append(f"and so on for {m - few} more checks")
    for i, used in list(zip(c.others, c.products))[:few]:
        why.append(f"S[{i}] = {'·'.join(n for j, n in enumerate(names) if used >> j & 1) or 1}")
    if len(c.others) > few:
        why.append(f"and so on for {len(c.others) - few} more products")
    products = ", ".join(map(hex, c.products))
    yield Step(
        f"{many(m, 'check')} {'is' if m == 1 else 'are'} independent, n − k = {c.n} − {c.k}",
        "C-count",
        "count",
        "Count",
        f"sheet.C_count errors [{products}] {KERNEL}",
        tuple(why),
        (
            "/-- For every check in `S` an error that only this check sees. -/",
            f"def errors : List (Word {c.n}) := {statement.words(errors, c.n)}",
        ),
    )
    says = "X̄[i]·Z̄[i] = −Z̄[i]·X̄[i], and all others commute" if c.k > 1 else "no logical qubit"
    if c.k == 1:
        says = "X̄·S[i] = S[i]·X̄, Z̄·S[i] = S[i]·Z̄, X̄·Z̄ = −Z̄·X̄"
    yield Step(says, "C-logical", "logical", "Logical", f"sheet.C_logical {KERNEL}")


def _in_lean(e: Expression) -> str:
    text = str(e).replace("·", " * ").replace("−", "-")
    return "(" + re.sub("[⁰¹²³⁴-⁹]+", lambda m: f"^{m[0].translate(SUPERSCRIPTS)}", text) + ")"
