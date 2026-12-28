"""The proof of a code as people read it. Like `scalerqec.logicalq._view`, it shows what was read in the text for Lean.

Each line has a promise and the rule that proves it, and below it why the rule can be used. ``RULES`` says what each
rule needs.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from math import comb

from ..language.hoare import QUBITS, Rule
from ..language.latex import tex
from ..language.shown import many, pieces, spans
from . import _code_text as text
from ._algebra import Word
from ._check import commute

FEW = 4
"""The printed proof has so many examples of errors that only one check sees. For large codes it has one."""


@dataclass(frozen=True)
class Shown:
    """A line of the printed proof: a promise, the rules, and the reasons, each a sentence or an equation."""

    says: str
    by: str
    why: tuple[str | Rest, ...] = ()


@dataclass(frozen=True)
class Rest:
    """Reasons that are like those before them: a short text for them, and they themselves."""

    says: str
    rows: tuple[str, ...]


RULES = tuple(
    Rule(name, premises, conclusion, says, QUBITS)
    for name, premises, conclusion, says in (
        ("C-rows", ("row i of A is row i of B",), "the checks are the rows of the matrices",
         "Lean multiplies the matrices of the text, and compares the result with the checks."),
        ("C-commute", ("S[i]·S[j] = S[j]·S[i] for all i, j",), "all checks can be 1 together",
         "The checks are observables, and every two of them commute."),
        ("C-count", ("E[i]·S[j] = −S[j]·E[i] exactly if i = j", "there are n − k of them"), "n − k checks are independent",
         "Each of these errors is seen by only one check, so no check is a product of the others. Every other check of "
         "the code is a product of these."),
        ("C-logical", ("X̄[i] and Z̄[i] commute with every check", "X̄[i]·Z̄[j] = −Z̄[j]·X̄[i] exactly if i = j"),
         "X̄ and Z̄ are the operators of k qubits", "Also all X̄[i] commute with each other, and so do all Z̄[i]."),
        ("C-operator", ("E commutes with every check", "E anticommutes with X̄[j] or Z̄[j]", "E is on d qubits"),
         "distance ≤ d", "The error E changes a logical qubit, and no check sees it."),
        ("C-distance", ("an error on fewer than d qubits that commutes with every check commutes with all X̄ and Z̄",),
         "distance ≥ d", "The next rule says how this is known: C-search, C-halves, C-copies or C-branch."),
        ("C-search", ("errors on up to d/2 qubits that look the same to the checks do the same to X̄ and Z̄",), "distance ≥ d",
         "Every error on fewer than d qubits is a product of two of them."),
        ("C-halves", ("the same for X errors", "the same for Z errors"), "distance ≥ d",
         "If every check has only X or only Z, then X errors and Z errors can be looked at one after the other."),
        ("C-copies", ("X̄[j] and Z̄[j] have d copies, which are products with checks", "no two copies share a qubit"), "distance ≥ d",
         "An error that changes the logical qubit touches every copy."),
        ("C-branch", ("an error on up to d − 1 qubits violates a check, or changes no logical qubit",),
         "distance ≥ d", "A violated check needs one more error on one of its qubits, so only these are tried."),
        ("C-product", ("every w ≠ 0 with A·w = 0 has at least d ones", "the same for B, Aᵀ and Bᵀ"), "distance ≥ d",
         "This is for the hypergraph product of A and B, by a theorem in Lean (Tillich and Zémor)."),
        ("C-inside", ("the operators are those of C ∘ D", "distance of C ≥ c, distance of D ≥ d"), "distance ≥ c·d",
         "Every qubit of C is a block of D. A theorem in Lean says for all C and D that this is a code with the logical qubits of C. An error on fewer "
         "than d qubits of a block that no check sees does nothing to this block, so an error on fewer than c·d qubits changes fewer than c qubits of C."),
        ("C-weight", (), "weight ≤ w", "The qubits of every check are counted."),
        ("C-degree", (), "degree ≤ w", "The checks on every qubit are counted."),
        ("C-CSS", (), "CSS", "Every check has only X or only Z."),
        ("C-library", ("the operators are those of the family",), "all promises of the family",
         "A theorem of the library is about every size of the family. Lean compares the operators one by one."),
    )
)  # fmt: skip


def lines(
    p: text.CodeProof | text.FamilyProof, plain: Callable[[Word], str], known: str
) -> Iterator[Shown]:
    """The lines of a proof that was read and checked.

    Args:
        p: What was read.
        plain: How an operator is written.
        known: Why the distance is large enough, if only Lean uses the tables with the reason.
    """
    for t in p.theorems:
        if isinstance(t.by, text.Library) and isinstance(p, text.FamilyProof) and p.code:
            names = dict.fromkeys(
                re.findall(r"(?<![.\w])(?!Concatenated|Code)[A-Z]\w*[.]\w+", t.by.theorem)
            )
            by = f"C-inside, C-library ({', '.join(names)})" if names else "arithmetic"
            yield Shown(t.says, by)
            continue
        if isinstance(t.by, text.Library):
            yield Shown(t.says, f"C-library ({_name(t.by.theorem)})")
            continue
        assert isinstance(p, text.CodeProof)
        by, why = _by(p, t, lambda o: plain(Word(o.a, o.x, o.z)), known)
        yield Shown(t.says, by, tuple(why))


def _name(theorem: str) -> str:
    """The name of the theorem of the library, such as ``Surface.valid``."""
    found = re.search(r"[A-Z][\w.]*", theorem)
    assert found
    return found[0]


def _by(
    p: text.CodeProof, t: text.Theorem, op: Callable[[text.Op], str], known: str
) -> tuple[str, Iterable[str | Rest]]:
    r = t.by
    if isinstance(r, text.Direct):
        return f"C-{ {'css': 'CSS'}.get(r.rule, r.rule) }", ()
    if isinstance(r, text.Values):
        return "C-rows", ()
    if isinstance(r, text.Inside):
        return "C-inside", ()
    if isinstance(r, text.InsideDistance):
        return "C-inside", (known,)
    if isinstance(r, text.Count):
        assert isinstance(t.given, text.Errors)
        return "C-count", _count(p, t.given.of, r.products, op)
    if isinstance(r, text.Operator):
        j, bar = r.j, "Z̄" if commute(r.error, p.own_X[r.j]) else "X̄"
        return "C-operator", (
            f"{op(r.error)} is on {many((r.error.x | r.error.z).bit_count(), 'qubit')}. It commutes with every check, "
            f"and it anticommutes with {bar}{f'[{j}]' * (p.k > 1)}",
        )
    if isinstance(r, text.Product):
        return "C-product", (known,)
    if isinstance(r, text.Branches):
        return "C-distance, C-branch", (known,)
    if isinstance(r, text.Copies):
        assert isinstance(t.given, text.CopiesOf)
        d = min(map(len, t.given.of))
        if d == 1:
            why = "every logical operator is on at least 1 qubit, since it is not the identity"
            return "C-distance, C-copies", (why,)
        return "C-distance, C-copies", (
            f"every logical operator has {d} copies, which are products with checks, and "
            "no two of them are on the same qubit. An error that changes the logical qubit has to touch each copy, so it "
            f"is on at least {d} qubits",
        )
    assert isinstance(r, (text.Search, text.Halves))
    halves = isinstance(r, text.Halves)
    number = sum(comb(p.n, w) * (1 if halves else 3**w) for w in range(r.b + 1)) * (1 + halves)
    return f"C-distance, C-{'halves' if halves else 'search'}", (
        f"all {number} errors on up to {many(r.b, 'qubit')}{' (X errors and Z errors apart)' * halves} are in a table. "
        "Those that look the same to the checks do the same to the logical qubits. So the product of two such errors "
        f"does nothing if no check sees it, and every error on fewer than {many(r.a + r.b + 1, 'qubit')} is such a product",
    )


def _count(
    p: text.CodeProof,
    errors: Sequence[text.Op],
    products: Sequence[int],
    op: Callable[[text.Op], str],
) -> Iterator[str | Rest]:
    names, few = [f"S[{i}]" for i in p.free], FEW if p.n <= 49 else 1
    others = [i for i in range(len(p.rows_S)) if i not in p.free]
    seen = [f"only {name} sees the error {op(e)}" for name, e in zip(names, errors)]
    made = [
        f"S[{i}] = {'·'.join(n for a, n in enumerate(names) if m >> a & 1) or '1'}"
        for i, m in zip(others, products)
    ]
    for what, rows in (("check", seen), ("product", made)):
        yield from rows[:few]
        if rest := tuple(rows[few:]):
            yield Rest(f"and so on for {many(len(rest), f'more {what}')}", rest)


def page(rows: Sequence[Shown], assumed: Sequence[Shown] = ()) -> str:
    """A table, with a row for each line and a row for its reasons."""

    def row(i: object, r: Shown) -> str:
        says, by = (spans(pieces(w, program=False)) for w in (r.says, r.by))
        left = '<td style="text-align:left">'
        return f"<tr>{left}{i}</td>{left}{says}</td>{left}{by}</td></tr>"

    out = []
    for i, r in enumerate(rows, 1):
        out.append(row(i, Shown(r.says, f"by {r.by}")))
        if r.why:
            why = "".join(map(_reason, r.why))
            style = "text-align:left;white-space:normal;overflow-wrap:anywhere;max-width:80ch"
            out.append(f'<tr><td></td><td colspan="2" style="{style}">{why}</td></tr>')
    out += [row("–", r) for r in assumed]
    return f"<table>{''.join(out)}</table>"


def _reason(w: str | Rest) -> str:
    if isinstance(w, str):
        return f"<div>{spans(pieces(w, prose=True))}</div>"
    return f"<details><summary>{w.says}</summary>{''.join(map(_reason, w.rows))}</details>"


def latex(rows: Sequence[Shown]) -> str:
    """For a paper: one row for each promise."""
    table = " \\\\\n".join(
        f"{i} & {tex(r.says)} & {tex(f'by {r.by}')}" for i, r in enumerate(rows, 1)
    )
    return f"\\[\\begin{{array}}{{rll}}\n{table}\n\\end{{array}}\\]"


__all__ = ["RULES", "Rest", "Shown", "latex", "lines", "page"]
