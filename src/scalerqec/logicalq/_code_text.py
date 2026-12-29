"""Reads the text of the proof of a code that Lean checks, and checks it once more.

This is for codes what `scalerqec.logicalq._proof_text` and `scalerqec.logicalq._check` are for programs. `read` refuses
every text with another form. `check` multiplies and counts again, with nothing from the search for the proof.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, partial
from itertools import combinations
from math import comb
from typing import TypeAlias

from ..language.forms import Form, form, leaf, many, one_of, row
from ..language.shown import many as many_
from . import _check as rules
from ._check import Refused, commute, product
from ._proof_text import (
    KERNEL,
    Op,
    Qubits,
    Term,
    forms,
    hexadecimal,
    members,
    note,
    number,
    operator,
    quoted,
)

LOOK = 200_000
"""A promise about the distance is only checked here once more if no longer list of errors is needed."""


# What is in a text


@dataclass(frozen=True)
class Direct:
    """C-commute, C-logical, C-weight, C-degree or C-CSS: a look at the operators is enough."""

    rule: str


@dataclass(frozen=True)
class Count:
    """C-count. The other checks are products of the independent ones: the digits of each number say of which."""

    products: tuple[int, ...]


@dataclass(frozen=True)
class Operator:
    """C-operator: this error changes the logical qubit `j`."""

    error: Op
    j: int


@dataclass(frozen=True)
class Values:
    """C-rows: the checks are the rows of the matrices for X and Z. `free` says which ones are independent."""

    free: tuple[str, ...]


@dataclass(frozen=True)
class Search:
    """C-search: a table of all errors on up to `b` qubits, and so many of them make every error on up to `a + b`."""

    a: int
    b: int


@dataclass(frozen=True)
class Halves:
    """C-halves: the same with one table for X errors and one for Z errors."""

    a: int
    b: int


@dataclass(frozen=True)
class Copies:
    """C-copies: no qubit is in two copies of the same logical operator."""


@dataclass(frozen=True)
class Branches:
    """C-branch: a search for a smallest error."""


@dataclass(frozen=True)
class Product:
    """C-product: the hypergraph product of these two matrices."""

    a: str
    b: str
    words: str


@dataclass(frozen=True)
class Library:
    """C-library: a theorem for every number."""

    theorem: str


@dataclass(frozen=True)
class Inside:
    """C-inside: a block of a code is in the place of every qubit of another one. `part` says which third of ⟦n, k⟧ this is."""

    part: str


@dataclass(frozen=True)
class InsideDistance:
    """C-inside: the distance is at least the product."""


Reason: TypeAlias = (
    Direct
    | Count
    | Operator
    | Values
    | Search
    | Halves
    | Copies
    | Branches
    | Product
    | Library
    | Inside
    | InsideDistance
)


@dataclass(frozen=True)
class Errors:
    """For every independent check an error that only this one sees."""

    of: tuple[Op, ...]


@dataclass(frozen=True)
class CopiesOf:
    """For every logical operator, and for each copy of it, which checks are in the product."""

    of: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Blocks:
    """The distance d follows from two theorems about the outer and the inner code."""

    d: int
    outer: str
    inner: str


@dataclass(frozen=True)
class Tables:
    """What only Lean uses."""

    lines: str


@dataclass(frozen=True)
class Theorem:
    """One line of the proof: the code has this property, such as ``AtLeast 3``.

    Attributes:
        given: Definitions that only this line needs.
        says: The same for people.
        name: The name of the theorem, and in a family its numbers.
        of: The code, or the family.
        means: The property.
        by: The proof.
    """

    given: Errors | CopiesOf | Blocks | Tables
    says: str
    name: str
    of: str
    means: str
    by: Reason


@dataclass(frozen=True)
class CodeProof:
    """The whole text for a code with given numbers.

    Attributes:
        given: The matrices, with their values. Or the proofs of the two parts of ``Outer ∘ Inner``.
        S, X, Z: The operators as they are written. Without the checks, if there are matrices.
        checks, xs, zs: The same for people.
        inside: Such as ``Iceberg(1) ∘ Surface(3)``. Then `S`, `X` and `Z` are empty.
        member: The code of the library that this one is.
    """

    imports: str
    title: str
    n: int
    given: str
    S: tuple[Term, ...]
    X: tuple[Term, ...]
    Z: tuple[Term, ...]
    checks: tuple[str, ...]
    xs: tuple[str, ...]
    zs: tuple[str, ...]
    name: str
    k: int
    free: tuple[int, ...]
    rows_S: tuple[Op, ...]
    rows_X: tuple[Op, ...]
    rows_Z: tuple[Op, ...]
    own_S: tuple[Op, ...]
    own_X: tuple[Op, ...]
    own_Z: tuple[Op, ...]
    own_T: tuple[Op, ...] | str
    member: str
    theorems: tuple[Theorem, ...]
    spec: tuple[str, ...]
    promises: tuple[str, ...]
    proofs: tuple[str, ...]
    inside: str = ""


@dataclass(frozen=True)
class FamilyProof:
    """The whole text for a family of the library. It is about every number."""

    imports: str
    title: str
    code: str
    theorems: tuple[Theorem, ...]
    names: str
    spec: tuple[str, ...]
    meets: str
    proofs: tuple[str, ...]


# How it is written

_HEAD = """\
‹imports›set_option maxRecDepth 100000
set_option maxHeartbeats 0
namespace LogicalQ.Checked
/-!
‹title›
-/

‹given›"""
_FILE = """
/-- The operators, part by part as they are written. -/
def listed : Listed where
  S := ‹S›
  X := ‹X›
  Z := ‹Z›

-- Lean prints them.
#guard listed.says #n = [
  ‹checks›,
  ‹xs›,
  ‹zs›]

/-- The same multiplied out, for programs that use the code. -/
"""
_INSIDE = """
/-- The checks, X̄ and Z̄ of ‹inside›, multiplied out, for programs that use the code. -/
"""
_REST = """\
def rows : Rows where
  name := ‹name›
  k := #n
  S := ‹rows_S›
  X := ‹rows_X›
  Z := ‹rows_Z›
theorem rows_right : #given = rows.words := #why

/-- The code with these operators -/
def code : Code ‹n› ‹k› := (Sheet.of (#given) ‹k› ‹free›).code

/-- The independent checks, and then the others -/
def sheet : Sheet #n ‹k› where
  S := ‹own_S›
  X := ‹own_X›
  Z := ‹own_Z›
‹own_T›theorem same : code = sheet.code := Sheet.of_right rows_right (by decide +kernel)
‹member›‹theorems› What is only assumed is not there. -/
def spec : List Promise := ‹spec›
#guard spec.map (·.text #n ‹k›) = ‹promises›

/-- **The code meets its specification.** -/
theorem meets : ∀ c ∈ spec, code.Has c :=
  ‹proofs›

#print axioms rows_right
#prints#print axioms meets
end LogicalQ.Checked
"""
_MATRICES = {
    "#given": "listed.withRows rowsX rowsZ #n",
    "#why": f"Listed.withRows_eq Given.«X is» Given.«Z is» (rows.right {KERNEL})",
    "#prints": "#print axioms given\n",
}
_OPERATORS = {"#given": "listed.words #n", "#why": f"rows.right {KERNEL}", "#prints": ""}
_BLOCKS = {**_OPERATORS, "#given": "Outer.rows.over Inner.rows"}
_TWO = """\
theorem inside : sheet.code = Concatenated.code Outer.code Inner.code (by decide) :=
  (Sheet.C_inside (m := ‹n›) (n := ‹n›) (outer := Outer.sheet) (inner := Inner.sheet) (by decide +kernel) _).trans
    (by rw [Outer.same, Inner.same])
theorem sound : Concatenated.Sound code :=
  same ▸ inside ▸ Concatenated.sound ⟨Outer.commute, Outer.count, Outer.logical⟩ ⟨Inner.commute, Inner.count, Inner.logical⟩ _
"""
_FAMILY = """\
‹imports›namespace LogicalQ.Checked
/-!
‹title›
-/

‹code›‹theorems› What is only assumed is not there. -/
def spec‹names› : List Promise := ‹spec›

/-- **The code meets its specification.** -/
theorem meets‹meets›
  ‹proofs›

#numbers#print axioms meets
end LogicalQ.Checked
"""
_NUMBERS = "#print axioms numbers\n"
_THEOREM = "‹given›\n/-- ‹says› -/\ntheorem ‹name› : ‹of›.‹means› :=\n  ‹by›\n"
_ERRORS = """
/-- For every check in `S` an error that only this check sees. -/
def errors : List (Word #n) := ‹of›
"""
_COPIES = """
/-- For every logical operator, and for each copy of it, which checks are in the product. -/
def copies : List (List ℕ) := ‹of›
"""
_FAR_APART = """
/-- The blocks one by one, and then the outer code -/
theorem far : code.AtLeast ‹d› :=
  same ▸ inside ▸ Code.AtLeast.inside Outer.‹outer› Inner.‹inner› (by decide) _
"""
_FAR = f"same ▸ sheet.C_distance {KERNEL} (Sheet."
_MATRIX = "(A := ‹a›) (B := ‹b›) given count logical\n    ‹words›"
_BRANCH = f"checks0 logical0 products0 checks1 logical1 products1 {KERNEL} {KERNEL} tight0 tight1)"

_rule = leaf(
    f"commute|logical|weight|css|degree {re.escape(KERNEL)}",
    lambda t: t.split(" ")[0],
    lambda v: f"{v} {KERNEL}" if v == "degree" else v,
)
_tables = leaf("(?:\n[^/\n][^\n]*(?:\n[^\n]+)*\n)?", Tables, lambda v: v.lines)
_numbers = leaf("(?: [(][^)]*[)])*", str, str)
_word = leaf("[a-z0-9]+", str, str)
_named = leaf("[a-z0-9]+(?: [(][^)]*[)])*", str, str)
_of = leaf("code|[(][^)]*[)]", str, str)
_members = members(leaf("⟨[^⟩]*⟩|[^,⟨]+", str, str))


def _until(end: str) -> Form:
    """All lines up to this one."""
    return leaf(f"(?s:.*?)(?={re.escape(end)})", str, str)


def _theorems(n: int) -> Form:
    word, count = forms(n).word, {"a": number, "b": number}
    reasons = one_of(
        {
            kind: form(kind, template, **parts)
            for kind, template, parts in (
                (Direct, f"same ▸ sheet.C_‹rule› {KERNEL}", {"rule": _rule}),
                (Count, f"same ▸ sheet.C_count errors ‹products› {KERNEL}", {"products": row(hexadecimal)}),
                (Operator, f"same ▸ sheet.C_operator ‹error› ‹j› {KERNEL}", {"error": word, "j": number}),
                (Values, f"same ▸ sheet.C_values Given.«X is» Given.«Z is» ‹free› {KERNEL}",
                 {"free": row(leaf("true|false", str, str))}),
                (Search, f"{_FAR}C_search table0 ‹a› ‹b› columns0 {KERNEL} {KERNEL})", count),
                (Halves, f"{_FAR}C_halves table0 table1 ‹a› ‹b› columns0 columns1 {' '.join([KERNEL] * 4)})", count),
                (Copies, f"{_FAR}C_copies 1 copies {KERNEL})", {}),
                (Branches, f"{_FAR}C_branch {_BRANCH}", {}),
                (Product, f"Code.C_product {_MATRIX}", {"a": _until(") (B"), "b": _until(") given"), "words": _until("\n\n")}),
                (Inside, "sound.‹part›", {"part": leaf("1|2[.]1|2[.]2", str, str)}),
                (InsideDistance, "far", {}),
                (Library, "‹theorem›", {"theorem": leaf("(same ▸ member ▸ )?[(]?[A-Z][^\n]*|⟨by ring, by ring⟩", str, str)}),
            )
        }
    )  # fmt: skip
    given = {
        Errors: form(Errors, _ERRORS.replace("#n", str(n)), of=row(word, ",\n    ")),
        CopiesOf: form(CopiesOf, _COPIES, of=row(row(hexadecimal), ",\n    ")),
        Blocks: form(Blocks, _FAR_APART, d=number, outer=_word, inner=_word),
        Tables: _tables,
    }
    parts = {"says": note, "name": _named, "of": _of, "means": _until(" :="), "by": reasons}
    return many(
        form(Theorem, _THEOREM, given=one_of(given), **parts), "", "\n/-- The specification."
    )


_SPEC = row(leaf("[.][a-zA-Z]+(?: [^\\],]+)?", str, str))
_imports = leaf("(?:import [^\n]*\n)*", str, str)


@cache
def file(n: int, kind: str) -> Form:
    """The form of the whole text for a code on n qubits. `kind` is matrices, operators or blocks."""
    template = _HEAD + (_INSIDE if kind == "blocks" else _FILE) + _REST
    signs = {"matrices": _MATRICES, "operators": _OPERATORS, "blocks": _BLOCKS}[kind]
    for sign, text in {**signs, "#n": str(n)}.items():
        template = template.replace(sign, text)
    operators = row(forms(n).word, ",\n    ")
    others = one_of({tuple: form(None, "  T := ‹of›\n", of=operators), str: leaf("", str, str)})
    given = _until("\n/-- The operators, part by part")
    words = r"Surface[.]code_of_words \(d := \d+\) \(c := sheet\) \(by decide [+]kernel\)"
    proofs = f"(?:by decide [+]kernel|{words})"
    member = leaf(f"(?:theorem member : sheet[.]code = [^\n]* := {proofs}\n)?", str, str)
    make: Callable[..., CodeProof] = CodeProof
    if kind == "blocks":
        member = leaf(re.escape(_TWO).replace("‹n›", "[0-9]+"), str, str)
        given = leaf("(?s:.*)(?=\n/-- The checks, X̄ and Z̄ of )", str, str)
        make = partial(CodeProof, S=(), X=(), Z=(), checks=(), xs=(), zs=())
    return form(
        make, template, inside=_until(", multiplied out"),
        imports=_imports, title=_until("\n-/"), given=given,
        **{key: row(operator, ",\n    ") for key in "SXZ"},
        **{key: row(quoted) for key in ("checks", "xs", "zs")},
        **{f"{of}_{key}": operators for of in ("rows", "own") for key in "SXZ"},
        name=quoted, n=number, k=number, free=row(number), own_T=others, member=member,
        theorems=_theorems(n), spec=_SPEC, promises=row(quoted), proofs=_members,
    )  # fmt: skip


def _every(numbers: str) -> Form:
    return form(
        FamilyProof, _FAMILY.replace("#numbers", numbers),
        imports=_imports, title=_until("\n-/"), code=leaf("(?:/-- .* -/\nabbrev code .*\n  .*\n)?", str, str),
        theorems=_theorems(0), names=_numbers, spec=_SPEC, meets=leaf("[^\n]+", str, str), proofs=_members,
    )  # fmt: skip


_EVERY, _EVERY_INSIDE = _every(""), _every(_NUMBERS)


def form_of(text: str) -> Form:
    """The form that a text for Lean about a code should have."""
    # the proofs of the parts of Outer ∘ Inner stand before the code itself
    if found := re.findall("^def code : Code ([0-9]+) ", text, re.MULTILINE):
        matrices = "matrices" if "\ndef rowsX : " in text else "operators"
        return file(int(found[-1]), "blocks" if "\nnamespace Outer\n" in text else matrices)
    return _EVERY_INSIDE if _NUMBERS in text else _EVERY


def read(text: str) -> CodeProof | FamilyProof:
    """What a text for Lean says about a code.

    Raises:
        Unread: If it has another form.
    """
    return form_of(text).read(text)


def parts(given: str) -> list[str]:
    """The texts of the proofs for the outer and for the inner code, as if they stood alone.

    Raises:
        Refused: If something else is there.
    """
    found, rows, names = list[str](), list[str](), list[str]()
    for line in given.splitlines():
        if line.startswith("end ") and [line[4:]] == names[-1:]:
            names.pop()
            if not names:
                body = "\n".join([*rows, ""])
                prints = [
                    "rows_right",
                    *["given"] * ("\ndef rowsX : " in body and "\nnamespace Outer\n" not in body),
                    "meets",
                ]
                ends = "".join(f"#print axioms {name}\n" for name in prints)
                found.append(
                    "set_option maxRecDepth 100000\nset_option maxHeartbeats 0\nnamespace LogicalQ.Checked\n"
                    f"{body}\n{ends}end LogicalQ.Checked\n"
                )
                rows = []
                continue
        elif line.startswith("namespace "):
            names.append(line[10:])
            if len(names) == 1:
                continue
        if names:
            rows.append(line)
        elif line and not re.fullmatch("/-! ## .* -/", line):
            raise Refused(f"this does not belong to one of the two parts: {line}")
    if len(found) != 2 or names:
        raise Refused("there are not two parts")
    return found


def over(outer: CodeProof, inner: CodeProof) -> list[tuple[Op, ...]]:
    """The checks, X̄ and Z̄ of ``Outer ∘ Inner``, multiplied from the operators of the two texts."""
    n = inner.n

    def at(b: int, p: Op) -> Op:
        return Op(p.a, p.x << n * b, p.z << n * b)

    def up(p: Op) -> Op:
        made = Op(p.a, 0, 0)
        for b in range(outer.n):
            for part, letter in ((p.x, inner.rows_X[0]), (p.z, inner.rows_Z[0])):
                made = rules.mul(made, at(b, letter)) if part >> b & 1 else made
        return made

    blocks = tuple(at(b, p) for b in range(outer.n) for p in inner.rows_S)
    return [
        (*blocks, *map(up, outer.rows_S)),
        tuple(map(up, outer.rows_X)),
        tuple(map(up, outer.rows_Z)),
    ]


# The check


def on(p: Op) -> int:
    """On how many qubits an operator is."""
    return (p.x | p.z).bit_count()


def alone(rows: Sequence[Op], others: Sequence[Op]) -> bool:
    """Whether two operators of the lists anticommute exactly if they have the same number."""
    return all(commute(p, q) != (i == j) for i, p in enumerate(rows) for j, q in enumerate(others))


def calm(rows: Sequence[Op], others: Sequence[Op]) -> bool:
    """Whether all of them commute."""
    return all(commute(p, q) for p in rows for q in others)


class Checker:
    """What the rules need, for the operators of one text. Each answer is why the rule cannot be used, or ""."""

    def __init__(self, p: CodeProof) -> None:
        self.n, self.k = p.n, p.k
        self.S, self.X, self.Z = p.own_S, p.own_X, p.own_Z
        self.T = p.own_T if isinstance(p.own_T, tuple) else ()
        self.every, self.logical = (*self.S, *self.T), (*self.X, *self.Z)

    def commute(self) -> bool:
        return all(map(rules.good, self.S)) and calm(self.S, self.S)

    def pairs(self) -> bool:
        return (
            len(self.X) == len(self.Z) == self.k
            and all(map(rules.good, self.logical))
            and calm(self.logical, self.S)
            and calm(self.X, self.X)
            and calm(self.Z, self.Z)
            and alone(self.X, self.Z)
        )

    def count(self, errors: Sequence[Op], products: Sequence[int]) -> bool:
        """There are n − k checks, for each one an error that only this one sees, and the others are products of them."""
        return (
            len(self.S) == len(errors) == self.n - self.k >= 0
            and alone(errors, self.S)
            and self.T == tuple(product(self.S, m) for m in products)
        )

    def independent(self) -> bool:
        """The same without a certificate: each independent check has a qubit and a letter that no later one has."""
        rows = list[tuple[int, Op]]()

        def rest(p: Op) -> Op:
            for bit, s in rows:
                p = rules.mul(p, s) if (p.x | p.z << self.n) >> bit & 1 else p
            return p

        for s in self.S:
            p = rest(s)
            rows.append(((p.x | p.z << self.n).bit_length() - 1, p))
            if not p.x | p.z:
                return False
        return len(self.S) == self.n - self.k and all(rest(s) == rules.UNIT for s in self.T)

    def css(self) -> bool:
        return all(not p.x or not p.z for p in self.every)

    def weight(self, most: int) -> bool:
        return all(on(p) <= most for p in self.every)

    def degree(self, most: int) -> bool:
        return all(sum((p.x | p.z) >> q & 1 for p in self.every) <= most for q in range(self.n))

    def changes(self, r: Operator, most: int) -> bool:
        """An error on so few qubits that no check sees and that changes a logical qubit."""
        both = self.X[r.j], self.Z[r.j]
        return on(r.error) <= most and calm([r.error], self.S) and not calm([r.error], both)

    def apart(self, copies: Sequence[Sequence[int]], d: int) -> bool:
        """There are d copies of every logical operator, and no qubit is in two of them. An error that changes the logical
        qubit anticommutes with each copy, so it touches each one.
        """
        for p, own in zip(self.logical, copies, strict=True):
            some = [rules.mul(p, product(self.S, m)) for m in own]
            if len(own) < d or any((a.x | a.z) & (b.x | b.z) for a, b in combinations(some, 2)):
                return False
        return True

    def far(self, d: int) -> bool | None:
        """Whether no error on fewer than d qubits is unseen and changes a logical qubit. None if this takes long.

        Such an error is the product of one on up to (d − 1) // 2 qubits and one on up to d // 2 qubits, which look the
        same to the checks, but not to the logical qubits.
        """
        every, half = (*self.S, *self.logical), d // 2
        kinds = ["X", "Z"] if all(not p.x or not p.z for p in every) else ["XYZ"]
        long = max(comb(self.n, w) * len(x) ** w for x in kinds for w in range(half + 1))
        if long > LOOK:
            return None
        for x in kinds:
            sees = [
                [sum((not commute(e, p)) << i for i, p in enumerate(every)) for e in (rules.letter(y, q) for y in x)]
                for q in range(self.n)
            ]  # fmt: skip
            found: dict[int, int] = {}
            errors = [(0, 0)]  # what every and which qubit is next
            for w in range(half + 1):
                for e, _ in errors:
                    checks, logical = e & (1 << len(self.S)) - 1, e >> len(self.S)
                    if found.get(checks, logical) != logical:
                        return False
                    if w <= (d - 1) // 2:
                        found[checks] = logical
                if w < half:
                    errors = [
                        (e ^ s, r + 1) for e, q in errors for r in range(q, self.n) for s in sees[r]
                    ]
        return True


_SIZE = {"commute": "Commute", "count": "Count", "logical": "Logical"}
_PART = {"Commute": "1", "Count": "2.1", "Logical": "2.2"}


def check(p: CodeProof) -> tuple[str, ...]:
    """Checks every line of the proof again.

    Returns:
        The lines that would take too long, as people read them.

    Raises:
        Refused: If something is not right.
    """
    try:
        return _check(p)
    except Refused:
        raise
    except (LookupError, ValueError):
        raise Refused("something is used that is not there") from None


def _check(p: CodeProof) -> tuple[str, ...]:
    def ask(right: bool, what: str) -> None:
        if not right:
            raise Refused(what)

    checker, long, least = Checker(p), list[str](), dict[str, int]()
    if p.inside:
        outer, inner = (
            file_ for file_ in map(read, parts(p.given)) if isinstance(file_, CodeProof)
        )
        for name, of in (("Outer", outer), ("Inner", inner)):
            long += [f"{of.name}: {line}" for line in check(of)]
            ends = (t for t in of.theorems if t.means.startswith("AtLeast "))
            least |= {f"{name}.{t.name}": int(t.means.split()[1]) for t in ends}
        ask(p.inside == f"{outer.name} ∘ {inner.name}", "a part has another name")
        ask((outer.n * inner.n, outer.k, inner.k) == (p.n, p.k, 1), "the parts do not fit")
        ask(over(outer, inner) == [p.rows_S, p.rows_X, p.rows_Z], "an operator is another one")
    ask(
        all((q.x | q.z) >> p.n == 0 for q in (*checker.every, *checker.logical)),
        "a qubit is not there",
    )
    # the operators are the ones that people read
    meaning, texts = (
        rules.Meaning([Qubits("", tuple(range(p.n)), None)], {}),
        (p.checks, p.xs, p.zs),
    )
    for terms, printed, rows in zip((p.S, p.X, p.Z), texts, (p.rows_S, p.rows_X, p.rows_Z)):
        ask(tuple(map(_plain, terms)) == printed, "Lean would print the operators in another way")
        if not p.inside and not (p.given and printed is p.checks):
            ask(tuple(meaning.term(e)[0] for e in terms) == rows, "an operator is another one")
    if p.given and not p.inside:
        x, z = (_values(p.given, letter) for letter in "XZ")
        made = (*(Op(0, r, 0) for r in x), *(Op(0, 0, r) for r in z))
        ask(not p.S and made == p.rows_S, "a check is no row of the matrices")
    free = p.free
    ask(
        len(free) == p.n - p.k and tuple(p.rows_S[i] for i in free) == checker.S,
        "the independent checks are others",
    )
    ask(
        tuple(s for i, s in enumerate(p.rows_S) if i not in free) == checker.T, "a check is missing"
    )
    ask((p.rows_X, p.rows_Z) == (checker.X, checker.Z), "X̄ or Z̄ is another one")
    # each promise
    proved = dict[str, str]()
    for t in p.theorems:
        ask(t.of == "code" and t.name not in proved, "a line is about something else")
        ask(t.says == says(t.means, p.n, p.k, len(checker.S)), "a line has another comment")
        proved[t.name] = t.means
        right = _holds(p, checker, t, least)
        ask(right is not False, f"{t.says}: this is not right")
        if right is None:
            long.append(t.says)
    ask(
        p.proofs[:1] == ("⟨commute, count, logical⟩",) and p.spec[:1] == (".size",),
        "⟦n, k⟧ is missing",
    )
    ask(all(proved.get(name) == means for name, means in _SIZE.items()), "⟦n, k⟧ is missing")
    ask(
        proved.get("given") == ("Rows rowsX rowsZ" if p.given and not p.inside else None),
        "it is missing that the checks are the rows of the matrices",
    )
    ask(len(p.spec) == len(p.proofs) == len(p.promises), "a promise is missing")
    read_ = [f"⟦{p.n}, {p.k}⟧"]
    for promise, name in zip(p.spec[1:], p.proofs[1:]):
        what, _, number_ = promise[1:].partition(" ")
        means = {"css": "CSS"}.get(what, what[0].upper() + what[1:])
        means = f"{means} {number_}".strip()
        ask(proved[name] == means, f"{promise} is not proved")
        read_.append(says(means, p.n, p.k, 0))
    ask(tuple(read_) == p.promises, "Lean would print the specification in another way")
    return tuple(long)


def says(means: str, n: int, k: int, m: int) -> str:
    """What a property of a code is for people. The code has m independent checks."""
    what, _, value = means.partition(" ")
    if what == "Commute":
        return "S[i]·S[j] = S[j]·S[i]" if m > 1 else "there is no other check" if m else "no check"
    if what == "Count":
        return f"{many_(m, 'check')} {'is' if m == 1 else 'are'} independent, n − k = {n} − {k}"
    if what == "Logical" and k == 1:
        return "X̄·S[i] = S[i]·X̄, Z̄·S[i] = S[i]·Z̄, X̄·Z̄ = −Z̄·X̄"
    if what == "Logical":
        return "X̄[i]·Z̄[i] = −Z̄[i]·X̄[i], and all others commute" if k else "no logical qubit"
    if what == "Rows":
        return "the checks are the rows of the matrices"
    words = {"AtLeast": "distance ≥", "AtMost": "distance ≤", "CSS": "CSS"}.get(
        what, f"{what.lower()} ≤"
    )
    return f"{words} {value}".strip()


def _holds(p: CodeProof, c: Checker, t: Theorem, least: Mapping[str, int]) -> bool | None:
    """Whether this line is right. None if it takes too long. For a theorem of the library, the promise itself is checked.

    `least` has the lower ends of the distance of the two parts, by the names of their theorems.
    """
    r, (what, _, value) = t.by, t.means.partition(" ")
    most, library = int(value) if value.isdigit() else 0, isinstance(r, Library)
    if isinstance(r, Inside):
        library = bool(p.inside) and r.part == _PART.get(what)
    if isinstance(r, InsideDistance):
        two = t.given
        if not isinstance(two, Blocks) or what != "AtLeast" or most != two.d:
            return False
        first, second = least[f"Outer.{two.outer}"], least[f"Inner.{two.inner}"]
        return most <= first * second and c.far(most) is not False
    direct = {
        "Commute": c.commute,
        "Logical": c.pairs,
        "CSS": c.css,
        "Weight": lambda: c.weight(most),
        "Degree": lambda: c.degree(most),
    }
    if what in direct:
        return (library or r == Direct(what.lower())) and direct[what]()
    if t.means == "Rows rowsX rowsZ":  # the checks were compared with the matrices before
        return r == Values(tuple(str(i in p.free).lower() for i in range(len(p.rows_S))))
    if what == "Count":
        if isinstance(r, Count) and isinstance(t.given, Errors):
            return c.count(t.given.of, r.products)
        return library and c.independent()
    if what == "AtMost":
        if isinstance(r, Operator):
            return c.changes(r, most)
        if not library or any(on(p) <= most for p in c.logical):
            return library  # X̄ and Z̄ are such errors, too
        return None if (far := c.far(most + 1)) is None else not far
    if what != "AtLeast":
        return False
    if isinstance(r, Copies) and isinstance(t.given, CopiesOf):
        return c.apart(t.given.of, most)
    if isinstance(r, (Search, Halves)) and most > r.a + r.b + 1:
        return False
    return c.far(most) if library or isinstance(r, (Search, Halves, Branches, Product)) else False


def _values(given: str, letter: str) -> tuple[int, ...]:
    """The rows of the matrix for this letter: what its theorem says."""
    found = re.search(
        rf"^theorem Given[.]«{letter} is» : rows{letter} = ⟨[0-9]+, \[(.*)\]⟩ := by$",
        given,
        re.MULTILINE,
    )
    if not found:
        raise Refused("a matrix is missing")
    return tuple(int(v, 16) for v in found[1].split(", ") if v)


def _plain(e: Term) -> str:
    """An operator of a code. Its qubits have no name, only numbers."""
    return re.sub(r"\((\[[0-9]+\])\)", r"\1", rules.spelled(e, [""])[0]).replace("()", "")


__all__ = ["CodeProof", "FamilyProof", "check", "file", "over", "parts", "read", "says"]
