"""The proof that a code has everything that its specification says: one line and one rule for each promise."""

from __future__ import annotations

import html
import re
import textwrap
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING

from ..language.checked import Unproved
from ..language.expressions import Binary, Expression
from ..language.forms import Unread
from ..language.shown import Text, listed, many, page, pieces, spans
from ..language.source import LanguageError
from . import _algebra as algebra
from . import _branch as branch
from . import _code_text as code_text
from . import _code_view as code_view
from . import _distance as distance
from . import _inside as inside
from . import _matrices as matrices
from . import _product as product
from . import _statement as statement
from ._algebra import Word
from ._check import Refused
from ._lean import Proved
from ._recorded import instead
from ._statement import word
from ._syntax import WIDE, CodeDef

if TYPE_CHECKING:
    from ._code import Claim, Code, Sheet
    from ._matrices import Table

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
LARGE = 100
"""A surface code with more qubits is compared with the family by ``Surface.code_of_words``."""
SHORT = 200
"""So many rounds are used to look for an error that shows that an assumption about the distance is wrong."""


@dataclass(frozen=True)
class Theorem:
    """Theorems of ``LogicalQ/library``: a family of codes with one number, or with several.

    Attributes:
        family: The family in Lean.
        name: The theorem for ⟦n, k, d⟧ with X̄ and Z̄.
        first: It holds if every number is at least this one: 0 or 1.
        more: Theorems for other promises, which hold for all numbers.
        why: The idea of the proof, in a few sentences for people.
        short: The theorem that an operator X̄ has only X and is on at most d qubits, for a code with this one inside.
        empty: If the family has no checks: the theorem that everything is right for all of its checks.
    """

    family: str
    name: str
    first: int = 0
    more: Mapping[str, str] = field(default_factory=dict)
    why: str = ""
    short: str = ""
    empty: str = ""

    @property
    def module(self) -> str:
        return f"LogicalQ.library.{self.family.split('.')[0]}"

    def reasons(self, names: Sequence[str]) -> list[str]:
        """The names of the reasons why the numbers are large enough, in the theorem for all of them."""
        return ["h" + "'" * i for i in range(len(names))] if self.first else []


@dataclass(frozen=True)
class Step:
    """One line of the proof.

    Attributes:
        says: What it shows, as people read it.
        name: Its theorem in the text for Lean.
        means: What the theorem says about the code: a definition of ``Code.lean``.
        term: Its proof in Lean.
        given: Definitions that the proof in Lean uses.
    """

    says: str
    name: str
    means: str
    term: str
    given: tuple[str, ...] = ()


class CodeProof(Proved):
    """The proof that a code meets its specification."""

    def __init__(self, of: Code) -> None:
        self.of = of

    @cached_property
    def instead(self) -> str:
        """The largest size that has a record."""
        return instead(self.of)

    @property
    def theorems(self) -> int:
        # all promises, that the operators are the written ones, and that the matrices fit
        if self.of.missing:
            return 2 if self.of.inside else 1
        return 3 if self.of.rows else 2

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
    def factors(self) -> tuple[matrices.Matrix, matrices.Matrix] | None:
        """A and B, if the text says that the code is their hypergraph product."""
        return matrices.factors(self.of.rows)

    @cached_property
    def _pair(self) -> tuple[Table, Table] | None:
        """The values of A and B."""
        if not self.factors:
            return None
        a, b = (matrices.value(e, self.of.tables, self.of.number) for e in self.factors)
        return a, b

    @cached_property
    def blocks(self) -> tuple[CodeProof, ...]:
        """The proofs of the outer code and of the inner code, if the text says ``Outer ∘ Inner``."""
        return () if self.of.missing else tuple(p.found for p in self.of.parts)

    @cached_property
    def evidence(
        self,
    ) -> distance.Evidence | product.Product | branch.Branches | inside.Blocks | Word | None:
        """Why the distance is large enough, or an error that shows that it is not. None if nothing was found."""
        c, d = self.of.sheet, self._distance("≥")
        if self.blocks and (blocks := inside.Blocks.of(*self.blocks)).distance >= d:
            return blocks
        if self.factors and self._pair:
            a, b = self.factors
            names = (str(a), str(b)), (self._matrix(a), self._matrix(b))
            if found := product.certificate(*self._pair, d, *names):
                return found
        known = distance.evidence(c.n, d, c.S, c.X, c.Z)
        return known or branch.branches(c.n, d, c.S, (*c.X, *c.Z))

    @cached_property
    def lightest(self) -> Word | None:
        """An error that no check sees and that changes a logical qubit, on as few qubits as the text says."""
        c, d = self.of.sheet, self._distance("≤")
        for e in product.operators(*self._pair) if self._pair else ():
            if algebra.weight(e) <= d and not all(e.commutes(p) for p in (*c.X, *c.Z)):
                return e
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
        for part in self.blocks:
            if part.gap:
                return f"{part.of.name} is not proved: {part.gap}", ""
        ends = [x for x in self.of.claims if x.what == "distance"]
        for x in ends:
            for y in ends:
                if x.sign == "≥" and y.sign == "≤" and x.value > y.value:
                    return f"{x} and {y} contradict each other", ""
        for claim in self.of.claims:
            if why := self._false(c, claim):
                return f"{'the assumption does not hold: ' * claim.assumed}{why}", ""
        return "", ""

    def _open(self) -> str:
        """The same for a family without a number."""
        theorem, names = self.of.theorem, listed(self.of.missing)
        if self.of.inside:
            return inside.Every(self.of).gap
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
            return f"{what}, so {claim} does not hold" if size > own else ""
        if claim.what == "degree":
            size, q = max((sum(p.qubits >> q & 1 for p in every), -q) for q in range(c.n))
            return (
                f"the qubit {-q} is in {size} checks, so {claim} does not hold"
                if size > own
                else ""
            )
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
        if self.blocks and not claim.assumed and self.evidence is None:
            return (
                f"no proof was found that the distance is at least {claim.value}. From {self.of.inside} follows "
                f"distance ≥ {inside.Blocks.of(*self.blocks).distance}"
            )
        found = (
            distance.light(c.n, claim.value - 1, c.S, c.X, c.Z, SHORT)
            if claim.assumed
            else self.evidence
        )
        if isinstance(found, Word):
            return (
                f"the error {c.text(found)} is on {many(algebra.weight(found), 'qubit')}, no check sees it, "
                f"and it changes a logical qubit, so {claim} does not hold"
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
        if self.of.rows:
            sheet = self.of.sheet
            free = ", ".join(str(i in sheet.free).lower() for i in range(len(sheet.checks)))
            yield self._step(
                "given",
                "Rows rowsX rowsZ",
                f"same ▸ sheet.C_values {matrices.is_('X')} {matrices.is_('Z')} [{free}] {KERNEL}",
            )
        yield from map(self._shorter, self._sizes())
        for claim in self.of.claims:
            if not claim.assumed:
                yield self._shorter(self._claim(self.of.sheet, claim))

    def _step(self, name: str, means: str, term: str, given: tuple[str, ...] = ()) -> Step:
        c = self.of.sheet
        return Step(code_text.says(means, c.n, c.k, len(c.S)), name, means, term, given)

    def _sizes(self) -> Iterator[Step]:
        """The lines for ⟦n, k⟧ with X̄ and Z̄."""
        c, products = self.of.sheet, ", ".join(map(hex, self.of.sheet.products))
        if self.blocks:
            for name, means, part in (
                ("commute", "Commute", "1"),
                ("count", "Count", "2.1"),
                ("logical", "Logical", "2.2"),
            ):
                yield self._step(name, means, f"sound.{part}")
            return
        errors = (
            "/-- For every check in `S` an error that only this check sees. -/",
            f"def errors : List (Word {c.n}) := {statement.words(algebra.witnesses(c.S, c.n), c.n)}",
        )
        yield self._step("commute", "Commute", f"same ▸ sheet.C_commute {KERNEL}")
        count = f"same ▸ sheet.C_count errors [{products}] {KERNEL}"
        yield self._step("count", "Count", count, errors)
        yield self._step("logical", "Logical", f"same ▸ sheet.C_logical {KERNEL}")

    def _claim(self, c: Sheet, claim: Claim) -> Step:
        name, means, _ = MEANS[claim.what + claim.sign]
        means = f"{means} {claim.value}" if claim.sign else means
        step = self._step(name, means, f"same ▸ sheet.C_{name} {KERNEL}")
        if claim.what == "degree":
            return replace(step, term=f"{step.term} {KERNEL}")
        if claim.what != "distance" or self.of.theorem:
            return step
        if claim.sign == "≥" and isinstance(self.evidence, inside.Blocks):
            return replace(step, term="far", given=self.evidence.lean(claim.value))
        if claim.sign == "≥" and isinstance(self.evidence, product.Product):
            return replace(step, term=self.evidence.term(KERNEL))
        if claim.sign == "≥":
            assert isinstance(self.evidence, distance.Evidence | branch.Branches)
            given, term = self.evidence.lean()
            term = f"same ▸ sheet.C_distance {KERNEL} ({term})"
            return replace(step, term=term, given=tuple(given))
        e = self.lightest
        assert e
        some = (j for row in (c.X, c.Z) for j, p in enumerate(row) if not e.commutes(p))
        return replace(step, term=f"same ▸ sheet.C_operator {word(e, c.n)} {next(some)} {KERNEL}")

    def _shorter(self, step: Step) -> Step:
        """The same line with a theorem of the library, if there is one."""
        theorem = self.of.theorem
        if (
            not theorem
            or step.name in ("weight", "degree", "css")
            and step.says not in theorem.more
        ):
            return step
        numbers, name = self._given, theorem.name
        term = " ".join([name, *numbers, *["(by decide)"] * (theorem.first and len(numbers))])
        term = f"({term}).{step.name}"
        if step.says in theorem.more:
            name = theorem.more[step.says]
            term = " ".join([name, *numbers])
        return replace(step, term=f"same ▸ member ▸ {term}", given=())

    def _every(self) -> Iterator[Step]:
        """The lines for a family of the library, for every number."""
        theorem, names = self.of.theorem, self.of.missing
        if self.of.inside:
            yield from (Step(*s) for s in inside.Every(self.of).steps)
            return
        assert theorem
        has = " ".join([theorem.name, *names, *theorem.reasons(names)])
        parts = [("⟦n, k⟧: the checks commute", "commute", "Commute")]
        parts += [("⟦n, k⟧: n − k checks are independent", "count", "Count")]
        parts += [("X̄ and Z̄ are logical operators", "logical", "Logical")]
        size = self.of.claimed.size
        for sign in (size.sign or "≥≤") * (size.d is not None):
            part, means, _ = MEANS["distance" + sign]
            assert size.d
            parts.append((f"distance {sign} {size.d}", part, f"{means} {inside.in_lean(size.d)}"))
        for says, part, means in parts:
            yield Step(says, part, means, f"({has}).{part}")
        for p in self.of.claimed.promises:
            if p.assumed:
                continue
            sign, value = (p.of.sign, p.of.parts[1]) if isinstance(p.of, Binary) else ("", None)
            what = str(p.of.parts[0] if isinstance(p.of, Binary) else p.of)
            part, means, _ = MEANS[what + sign]
            proof = theorem.more[str(p.of)]
            means += f" {inside.in_lean(value)}" if value else ""
            yield Step(str(p.of), part, means, " ".join([proof, *names]))

    # The text for Lean

    @property
    def _given(self) -> list[str]:
        """The numbers of the family, in the order of its parameters."""
        return [str(self.of.numbers[name]) for t in self.of.parameters for name in t.names]

    @cached_property
    def lean(self) -> Text:
        steps, theorem = self.steps, self.of.theorem
        # with many qubits, it takes too long to compare each qubit of each check
        large = (
            theorem is not None
            and theorem.family == "Surface.code"
            and not self.of.missing
            and self.of.sheet.n > LARGE
        )
        modules = (
            [theorem.module, *["LogicalQ.library.SurfaceWords"] * large]
            if theorem
            else self._modules
        )
        out = self._head(modules)
        about, given = "code", ""
        if self.of.missing and self.of.inside:
            every = inside.Every(self.of)
            out += every.definition
            about, given = every.about, every.given
        elif self.of.missing:
            assert theorem
            names = self.of.missing
            about = f"({' '.join([theorem.family, *names])})"
            given = f" ({' '.join(names)} : ℕ)"
            given += "".join(f" ({h} : 0 < {n})" for h, n in zip(theorem.reasons(names), names))
        else:
            c = self.of.sheet
            others = tuple(c.checks[i] for i in c.others)
            rows = {"S": c.S, "X": c.X, "Z": c.Z, **({"T": others} if others else {})}
            out += [
                "",
                "/-- The independent checks, and then the others -/",
                f"def sheet : Sheet {c.n} {c.k} where",
                *(f"  {key} := {statement.words(row, c.n)}" for key, row in rows.items()),
                "theorem same : code = sheet.code := Sheet.of_right rows_right (by decide +kernel)",
            ]
            if theorem:
                family = " ".join([theorem.family, *self._given])
                proof = KERNEL[1:-1]
                if large:
                    (d,) = self._given
                    proof = f"Surface.code_of_words (d := {d}) (c := sheet) {KERNEL}"
                out.append(f"theorem member : sheet.code = {family} := {proof}")
            if self.blocks:
                out += inside.member(*(p.of.sheet for p in self.blocks))
        for s in steps:
            out += s.given and ["", *s.given]
            out += ["", f"/-- {s.says} -/"]
            out += [f"theorem {s.name}{given} : {about}.{s.means} :=", f"  {s.term}"]
        out += self._together(about, given)
        names = ["rows_right"] * (not self.of.missing) + ["given"] * bool(self.of.rows) + ["meets"]
        if self.of.missing and self.of.inside:
            names = ["numbers", *names]
        out += ["", *(f"#print axioms {name}" for name in names), "end LogicalQ.Checked", ""]
        return Text("\n".join(out))

    def _head(self, modules: Sequence[str]) -> list[str]:
        """The beginning of a text for Lean, with the operators as they are written if the numbers are given."""
        out = [*(f"import {m}" for m in ("LogicalQ.Text", *modules))]
        if not self.of.missing:
            out += ["set_option maxRecDepth 100000", "set_option maxHeartbeats 0"]
        out += ["namespace LogicalQ.Checked", f"/-!\n{self.of.spec}\n-/", ""]
        if self.blocks:
            own = inside.imports(["\n".join(out), *(p.lean.text for p in self.blocks)])
            out = [*(f"import {m}" for m in own), *(r for r in out if not r.startswith("import "))]
            out += [self._two, *statement.inside(self.of.sheet, " ∘ ".join(self._two_names))]
        elif not self.of.missing:
            out += [*self._given_matrices(), *statement.code(self.of.sheet, self._values)]
        return out

    @property
    def _two_names(self) -> list[str]:
        return [str(p.of.type) for p in self.blocks]

    @property
    def _two(self) -> str:
        """The proofs of the outer and of the inner code, for Lean."""
        return "\n\n".join(
            f"/-! ## {name} -/\n{inside.nested(p.lean.text, part)}"
            for part, name, p in zip(inside.PARTS, self._two_names, self.blocks)
        )

    @cached_property
    def statement(self) -> str:
        if self.closed:
            raise LanguageError(self.closed)
        own = [c for c in self.of.claims if not c.assumed]
        claims = [f".{MEANS[c.what + c.sign][2]} {c.value if c.sign else ''}".rstrip() for c in own]
        modules = ["LogicalQ.Complete", "LogicalQ.Branch", "LogicalQ.library.Hypergraph"]
        end = ["/-- What has to be proved -/", "def Goal : Prop := ∀ c ∈ spec, code.Has c"]
        out = [*self._head(modules), *self._spec(claims), "", *end]
        return "\n".join([*out, "end LogicalQ.Checked"])

    @property
    def closed(self) -> str:
        if self.of.missing:
            return f"a statement in Lean needs a value for {listed(self.of.missing)}"
        c = self.of.sheet
        if c.wrong:
            return f"{c.line}: {c.wrong}" if c.line else c.wrong
        return next((why for x in self.of.claims if x.assumed and (why := self._false(c, x))), "")

    @property
    def _values(self) -> tuple[str, str] | None:
        """The theorems with the values of the two matrices, if the text has matrices."""
        return (matrices.is_("X"), matrices.is_("Z")) if self.of.rows else None

    @property
    def _modules(self) -> list[str]:
        """The files with the rules, for a code that is not in the library."""
        if self.of.inside:
            return inside.modules(self.of)
        found = ["LogicalQ.TableProof"] if self.of.rows else []
        ends = {c.sign for c in self.of.claims if c.what == "distance" and not c.assumed}
        if "≥" in ends and isinstance(self.evidence, product.Product):
            return [*found, self.evidence.module]
        if "≥" in ends and isinstance(self.evidence, branch.Branches):
            found.append(self.evidence.module)
        return found or ["LogicalQ.Certificate"]

    def _matrix(self, e: matrices.Matrix) -> str:
        """A matrix for Lean, as it stands in the text."""
        return matrices.in_lean(e, self._size)

    def _size(self, e: Expression) -> str:
        """The size of a matrix for Lean, as it stands in the text."""
        text = inside.in_lean(e)
        for name in self.of.numbers:
            text = re.sub(rf"\b{re.escape(name)}\b", matrices.own(name), text)
        return text

    def _given_matrices(self) -> Iterator[str]:
        """The matrices of the text, for Lean."""
        if not isinstance(definition := self.of.definition, CodeDef) or not self.of.rows:
            return
        for name, number in self.of.numbers.items():
            yield f"def {matrices.own(name)} : ℕ := {number}"
        for w in definition.where:
            yield from matrices.given(w, self._size)
            yield from matrices.values(w, self.of.tables, self.of.number, self._size)
        for letter in "XZ":
            of = next((r.of for r in self.of.rows if r.letter == letter), None)
            term = self._matrix(of) if of else f"⟨{self.of.sheet.n}, []⟩"
            yield f"/-- {letter}: {of or 'no row'} -/\ndef rows{letter} : Table := {term}"
            empty = matrices.Known(matrices.Table(self.of.sheet.n, ()), "rfl")
            value = matrices.why(of, self.of.tables, self.of.number, self._size) if of else empty
            yield matrices.theorem(matrices.is_(letter), f"rows{letter}", value)

    def _together(self, about: str, given: str) -> list[str]:
        """The specification, and the theorem that the code has all of it."""
        more = [s for s in self.steps if s.name not in (*SIZE, "given", "numbers")]
        head = {means: claim for _, means, claim in MEANS.values()}
        claims = [
            f".{head[(w := s.means.split(' ', 1))[0]]} {' '.join(w[1:])}".rstrip() for s in more
        ]
        theorem, names = self.of.theorem, self.of.missing
        number = "".join(f" {name}" for name in names)
        reasons = theorem.reasons(names) if theorem else []
        if names and self.of.inside:
            reasons = inside.Every(self.of).reasons
        used = number + "".join(f" {h}" for h in reasons)
        proofs = [f"⟨{', '.join(name + used for name in SIZE)}⟩", *(s.name + used for s in more)]
        return [
            *self._spec(claims, given.split(" (h", maxsplit=1)[0]),
            "",
            "/-- **The code meets its specification.** -/",
            f"theorem meets{given} : ∀ c ∈ spec{number}, {about}.Has c :=",
            f"  {statement.members(proofs)}",
        ]

    def _spec(self, claims: Sequence[str], given: str = "") -> list[str]:
        """The specification for Lean. If the numbers are given, Lean prints it."""
        out = [
            "",
            "/-- The specification. What is only assumed is not there. -/",
            f"def spec{given} : List Promise := [{', '.join(['.size', *claims])}]",
        ]
        if not self.of.missing:
            c = self.of.sheet
            texts = [f"⟦{c.n}, {c.k}⟧", *(str(x) for x in self.of.claims if not x.assumed)]
            says = ", ".join(map(statement.quoted, texts))
            out.append(f"#guard spec.map (·.text {c.n} {c.k}) = [{says}]")
        return out

    # The text for people

    @property
    def _numbers(self) -> str:
        if self.of.missing and self.of.inside:
            return f" for every {' and '.join(self.of.missing)} ≥ 1"
        if self.of.missing and self.of.theorem:
            return f" for every {' and '.join(self.of.missing)} ≥ {self.of.theorem.first}"
        return ""

    @cached_property
    def _checked(self) -> tuple[code_text.CodeProof | code_text.FamilyProof, tuple[str, ...]]:
        """What the text for Lean says, after it was checked again and compared with this code, and what was not
        checked again because it takes long.

        Raises:
            Unread: If the text has another form.
            Refused: If something is not right.
        """
        found, of = code_text.read(self.lean), self.of
        self._same(found.title == of.spec.text)
        if isinstance(found, code_text.FamilyProof):
            return found, ()
        long, c = code_text.check(found), of.sheet
        own = ((), *c.written[1:]) if of.rows else ((), (), ()) if of.inside else c.written
        self._same((found.checks, found.xs, found.zs) == tuple(tuple(map(str, row)) for row in own))
        for rows, some in ((found.rows_S, c.checks), (found.rows_X, c.X), (found.rows_Z, c.Z)):
            self._same([(p.a, p.x, p.z) for p in rows] == [(p.a, p.x, p.z) for p in some])
        self._same((found.name, found.n, found.k) == (c.name, c.n, c.k))
        given = [self._two] if of.inside else self._given_matrices()
        self._same(found.given == "".join(f"{row}\n" for row in given))
        self._same(found.promises[1:] == tuple(str(x) for x in of.claims if not x.assumed))
        return found, long

    def _same(self, right: bool) -> None:
        if not right:
            raise Refused("the text for Lean is about another code, or another specification")

    @property
    def again(self) -> str | None:
        """Why the second checker refuses the text for Lean, or "". A family has none: it is about every number."""
        try:
            return "" if self.gap or self._checked and not self.of.missing else None
        except (Unread, Refused) as error:
            return str(error)

    @property
    def long(self) -> tuple[str, ...]:
        return () if self.gap or self.again else self._checked[1]

    @property
    def lines(self) -> tuple[code_view.Shown, ...]:
        """The lines of the printed proof. There are none if the proof has a gap."""
        if self.gap or self.again:
            return ()
        known = "" if self.of.missing or self.of.theorem else str(self.evidence)
        plain = str if self.of.missing else self.of.sheet.text
        return tuple(code_view.lines(self._checked[0], plain, known))

    @property
    def rules(self) -> Text:
        """The rules that `text` names, with what they need and what follows from them."""
        named = {name for r in self.lines for name in re.findall(r"C-[A-Za-z]+", r.by)}
        return Text("\n\n\n".join(r.text for r in code_view.RULES if r.name in named))

    @property
    def _end(self) -> list[str]:
        """What follows from the lines, and what is known about the theorems of the library."""
        spec = textwrap.indent(self.of.spec.text, "     ").strip()
        last = f"lines 1 to {len(self.lines)}" + ", and what is assumed" * bool(self.assumed)
        out = [f"  ∴  {spec}", f"     by {last}"]
        if self.of.inside:
            these = "the library has theorems for every number about both of them"
            if self.blocks:
                these = "their proofs are in the same text for Lean"
            two = f"{self.of.inside.outer} and {self.of.inside.inner}"
            out += [
                "",
                f"  C-inside: a theorem for all codes C ∘ D. Here these are {two}, and",
                f"  {these}.",
            ]
        if theorem := self.of.theorem:
            these = "each number that is used" if self.of.missing else "this number"
            about = f"a theorem for every number, about {theorem.family} in the library."
            out += ["", f"  C-library: {about}"]
            out += textwrap.wrap(theorem.why, WIDE, initial_indent="  ", subsequent_indent="  ")
            out.append(
                f"  For {these}, Lean compares the operators of the text with it, one by one."
            )
        return out

    @property
    def text(self) -> str:
        """What is proved, and how. If many reasons are alike, there are some of them."""
        return self._text(lambda rest: [f"{rest.says}. .whole shows them"])

    @property
    def whole(self) -> Text:
        """`text` with every reason."""
        return Text(self._text(lambda rest: rest.rows))

    def _text(self, shown: Callable[[code_view.Rest], Iterable[str]]) -> str:
        out = [f"{self.of.name}   {self.status}", ""]
        if not (rows := self.lines):
            return "\n".join(out)
        wide = max(len(r.says) for r in rows)
        for i, r in enumerate(rows, 1):
            out.append(f"  {i}  {r.says:{wide}}   by {r.by}")
            for w in r.why:
                said = [w] if isinstance(w, str) else shown(w)
                out += [f"       {line}" for row in said for line in _wrapped(row)]
        out += [f"  –  {a:{wide}}   ASSUMED" for a in self.assumed]
        return "\n".join([*out, "", *self._end])

    def _pieces(self, text: str) -> Iterator[tuple[str, str]]:
        # below the lines with a number stand sentences
        for line in text.splitlines(keepends=True):
            formal = re.match(r"\S|  (?:\d+|∴|–|   by) ", line)
            yield from pieces(line, prose=not formal, program=False)

    @property
    def latex(self) -> str:
        """The same for a paper, without the reasons."""
        return code_view.latex(self.lines)

    def _repr_html_(self) -> str:
        def color(text: str, prose: bool = False) -> str:
            return spans(pieces(text, prose=prose, program=False))

        head = f"<pre><b>{html.escape(self.of.name)}</b>   {color(self.status.text)}</pre>"
        if not self.lines:
            return page(head)
        rows = [code_view.Shown(a, "ASSUMED") for a in self.assumed]
        last, *about = textwrap.dedent("\n".join(self._end)).split("\n\n")
        end = "\n\n".join([color(last), *(color(x, True) for x in about)])
        return page(f"{head}<br>{code_view.page(self.lines, rows)}<br><pre>{end}</pre>")


def _wrapped(text: str) -> list[str]:
    """Lines that are not too long. A product is only broken after one of its signs."""
    return [row.replace("· ", "·") for row in textwrap.wrap(text.replace("·", "· "), WIDE - 10)]
