"""Bicycle codes (Bravyi and others, arXiv:2308.07915): two polynomials in shifts, as a text with a specification."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from ..language.expressions import Number
from ..QEC.ldpc import BICYCLES
from ._algebra import Word, weight
from ._branch import Branches, branches
from ._code import Code
from ._product import promise
from ._syntax import CodeDef, parse

PUBLISHED = {
    "[[288,12,18]]": "assume distance = 18",
    "[[360,12,24]]": "assume distance ≤ 24",
    "[[756,16,34]]": "assume distance ≤ 34",
}
"""What the paper says about the distance of the codes that are too large for the search."""


def bicycle(
    l: int | str, m: int = 0, a: str = "", b: str = "", d: int | None = None, name: str = "Bicycle"
) -> CodeDef:
    """The text of a bicycle code, with all that can be promised about it.

    Raises:
        ValueError: If the name is not in the paper.
        LanguageError: If a polynomial cannot be read.
    """
    more = ""
    if isinstance(l, str):
        if (known := l.replace(" ", "")) not in BICYCLES:
            raise ValueError(f"{l!r} is unknown: the names are {', '.join(BICYCLES)}")
        l, m, a, b = BICYCLES[known]
        more = PUBLISHED.get(known, "")
    n = 2 * l * m
    text = (
        f"code {name} ⊨ ⟦{n}, 0⟧{f', {more}' * bool(more)}, CSS ≔ ⟨X: [a | b], Z: [bᵀ | aᵀ]⟩ "
        f"where x, y ∈ ℤ[{l}] × ℤ[{m}], a = {a}, b = {b}"
    )
    (tree,) = parse(text)
    assert isinstance(tree, CodeDef)
    code = Code(tree)
    x, z = code.matrices["X"], code.matrices["Z"]
    k = n - x.rank - z.rank
    most = max(r.bit_count() for t in (x, z, x.turned, z.turned) for r in t.rows)
    claims = replace(tree.claims, size=replace(tree.claims.size, k=Number(k)))
    if k and d is None and not more:
        sheet = Code(replace(tree, claims=claims)).sheet
        d = exact(n, sheet.S, (*sheet.X, *sheet.Z))
    if k and d is not None:
        claims = replace(claims, size=replace(claims.size, d=Number(d)))
    bounds = tuple(promise(what, "≤", most) for what in ("weight", "degree"))
    claims = replace(claims, promises=(*claims.promises[:-1], *bounds, claims.promises[-1]))
    return replace(tree, claims=claims)


def exact(n: int, checks: Sequence[Word], logical: Sequence[Word]) -> int | None:
    """The distance of a code whose checks have only X or only Z, or None if the search is too long."""
    d = 2
    while isinstance(found := branches(n, d, checks, logical), Branches):
        d += 1
    return weight(found) if found else None
