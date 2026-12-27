"""Families of codes. Their parameters are proved in Lean for every size. Only for `StabilityPatch`, which has no
logical qubit, and for `Color`, each size has a proof of its own.

Every program can use them: ``def Wait (a : Surface(5)) : Surface(5) ⊨ ... ≔ ...``. For a given size, Lean compares
the operators of the text below, one by one, with those of the family in the proof (``LogicalQ/library``).
"""

from __future__ import annotations

from typing import Any

from ..language.shown import listed
from . import _bicycle as shifts
from . import _product as hypergraph
from ._algebra import weight
from ._code import Code
from ._code_proof import Theorem
from ._inside import Blocks
from ._syntax import CodeDef, parse

TEXT = """
-- Rows and columns are counted from 0, and qubit d·i + j is in row i and column j.
-- There is a check at each corner between the rows r − 1 and r and the columns c − 1 and c. This is surface_code(d) of
-- scalerqec.codes: Z̄ is a column, and the checks on two qubits are Z above and below, and X on the left and the right.

code Surface (d : ℕ)
  ⊨ ⟦d², 1, d⟧, X̄ = ∏ j ∈ {0..d − 1}, X[j], Z̄ = ∏ i ∈ {0..d − 1}, Z[d·i], weight ≤ 4, CSS ≔
  ⟨∏ i ∈ {r − 1..r}, ∏ j ∈ {c − 1..c} with 0 ≤ j ≤ d − 1, X[d·i + j]
     | r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1,
   ∏ i ∈ {r − 1..r} with 0 ≤ i ≤ d − 1, ∏ j ∈ {c − 1..c}, Z[d·i + j]
     | r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0⟩

-- Codes for the outer place of Outer ∘ Inner, where every qubit is a block of the inner code. Qubits(k) has no check: it is k blocks side by side.
-- ParityY(k) has one check, Y on all qubits.

code Qubits (k : ℕ) ⊨ ⟦k, k, 1⟧, X̄ = ⟨X[j] | j ∈ {0..k − 1}⟩, Z̄ = ⟨Z[j] | j ∈ {0..k − 1}⟩, weight ≤ 0, CSS ≔ ⟨⟩

code ParityY (k : ℕ)
  ⊨ ⟦k + 1, k, 1⟧, X̄ = ⟨X[j]·X[k] | j ∈ {0..k − 1}⟩, Z̄ = ⟨Y[j] | j ∈ {0..k − 1}⟩ ≔ ⟨∏ i ∈ {0..k}, Y[i]⟩

-- The same on a rows and b columns: surface_code(a, b).

code SurfaceRectangle (a b : ℕ)
  ⊨ ⟦a·b, 1, min(a, b)⟧, X̄ = ∏ j ∈ {0..b − 1}, X[j], Z̄ = ∏ i ∈ {0..a − 1}, Z[b·i], weight ≤ 4, CSS ≔
  ⟨∏ i ∈ {r − 1..r}, ∏ j ∈ {c − 1..c} with 0 ≤ j ≤ b − 1, X[b·i + j]
     | r ∈ {1..a − 1}, c ∈ {0..b} with (r + c) % 2 = 1,
   ∏ i ∈ {r − 1..r} with 0 ≤ i ≤ a − 1, ∏ j ∈ {c − 1..c}, Z[b·i + j]
     | r ∈ {0..a}, c ∈ {1..b − 1} with (r + c) % 2 = 0⟩

-- A patch without a logical qubit: only Z checks at its four sides. a and b are even. Each qubit is in two Z checks, so the product of
-- all Z checks is 1. This is for stability experiments: stability_patch(a, b).

code StabilityPatch (a b : ℕ) ⊨ ⟦a·b, 0⟧, weight ≤ 4, CSS ≔
  ⟨∏ i ∈ {r − 1..r}, ∏ j ∈ {c − 1..c}, X[b·i + j]
     | r ∈ {1..a − 1}, c ∈ {1..b − 1} with (r + c) % 2 = 0,
   ∏ i ∈ {r − 1..r} with 0 ≤ i ≤ a − 1, ∏ j ∈ {c − 1..c} with 0 ≤ j ≤ b − 1, Z[b·i + j]
     | r ∈ {0..a}, c ∈ {0..b} with (r + c) % 2 = 1⟩

-- Surface with X and Z exchanged on every second qubit, those where row + column is even. So all checks inside read XZZX, row by
-- row, as in arXiv:2009.07851. The checks at the border are on two qubits.

code XZZX (d : ℕ)
  ⊨ ⟦d², 1, d⟧,
    X̄ = (∏ i ∈ {0..d − 1} with i % 2 = 0, X[d·i])·(∏ i ∈ {0..d − 1} with i % 2 = 1, Z[d·i]),
    Z̄ = (∏ j ∈ {0..d − 1} with j % 2 = 0, Z[j])·(∏ j ∈ {0..d − 1} with j % 2 = 1, X[j]),
    weight ≤ 4 ≔
  ⟨X[d·(r − 1) + c − 1]·Z[d·(r − 1) + c]·Z[d·r + c − 1]·X[d·r + c] | r ∈ {1..d − 1}, c ∈ {1..d − 1},
   Z[c − 1]·X[c] | c ∈ {1..d − 1} with c % 2 = 0,
   X[d·(d − 1) + c − 1]·Z[d·(d − 1) + c] | c ∈ {1..d − 1} with (d + c) % 2 = 0,
   Z[d·(r − 1)]·X[d·r] | r ∈ {1..d − 1} with r % 2 = 1,
   X[d·r − 1]·Z[d·r + d − 1] | r ∈ {1..d − 1} with (r + d) % 2 = 1⟩

-- The toric code on a rows and b columns, with qubits on two kinds of edges: b·i + j and a·b + b·i + j. It is toric_code(a, b) of
-- scalerqec.codes. The last X check and the last Z check are products of the others.

code ToricRectangle (a b : ℕ)
  ⊨ ⟦2·a·b, 2, min(a, b)⟧,
    X̄ = ⟨∏ j ∈ {0..b − 1}, X[j], ∏ i ∈ {0..a − 1}, X[a·b + b·i]⟩,
    Z̄ = ⟨∏ i ∈ {0..a − 1}, Z[b·i], ∏ j ∈ {0..b − 1}, Z[a·b + j]⟩,
    weight ≤ 4, CSS ≔
  ⟨X[b·i + j]·X[b·((i + 1) % a) + j]·X[a·b + b·i + j]·X[a·b + b·i + (j + b − 1) % b] | i ∈ {0..a − 1}, j ∈ {0..b − 1},
   Z[b·i + j]·Z[b·i + (j + 1) % b]·Z[a·b + b·i + j]·Z[a·b + b·((i + a − 1) % a) + j] | i ∈ {0..a − 1}, j ∈ {0..b − 1}⟩

code Toric (d : ℕ)
  ⊨ ⟦2·d², 2, d⟧,
    X̄ = ⟨∏ j ∈ {0..d − 1}, X[j], ∏ i ∈ {0..d − 1}, X[d² + d·i]⟩,
    Z̄ = ⟨∏ i ∈ {0..d − 1}, Z[d·i], ∏ j ∈ {0..d − 1}, Z[d² + j]⟩,
    weight ≤ 4, CSS ≔
  ⟨X[d·i + j]·X[d·((i + 1) % d) + j]·X[d² + d·i + j]·X[d² + d·i + (j + d − 1) % d] | i ∈ {0..d − 1}, j ∈ {0..d − 1},
   Z[d·i + j]·Z[d·i + (j + 1) % d]·Z[d² + d·i + j]·Z[d² + d·((i + d − 1) % d) + j] | i ∈ {0..d − 1}, j ∈ {0..d − 1}⟩

-- The surface code that is not rotated: a·b qubits b·i + j, and (a − 1)·(b − 1) qubits a·b + (b − 1)·i + j between them. It is
-- planar_code(a, b) of scalerqec.codes.

code PlanarRectangle (a b : ℕ)
  ⊨ ⟦a·b + (a − 1)·(b − 1), 1, min(a, b)⟧, X̄ = ∏ j ∈ {0..b − 1}, X[j], Z̄ = ∏ i ∈ {0..a − 1}, Z[b·i], weight ≤ 4, CSS ≔
  ⟨X[b·i + j]·X[b·i + j + b]·(∏ c ∈ {j − 1..j} with 0 ≤ c ≤ b − 2, X[a·b + (b − 1)·i + c]) | i ∈ {0..a − 2}, j ∈ {0..b − 1},
   Z[b·i + j]·Z[b·i + j + 1]·(∏ r ∈ {i − 1..i} with 0 ≤ r ≤ a − 2, Z[a·b + (b − 1)·r + j]) | i ∈ {0..a − 1}, j ∈ {0..b − 2}⟩

code Planar (d : ℕ)
  ⊨ ⟦d² + (d − 1)², 1, d⟧, X̄ = ∏ j ∈ {0..d − 1}, X[j], Z̄ = ∏ i ∈ {0..d − 1}, Z[d·i], weight ≤ 4, CSS ≔
  ⟨X[d·i + j]·X[d·i + j + d]·(∏ c ∈ {j − 1..j} with 0 ≤ c ≤ d − 2, X[d² + (d − 1)·i + c]) | i ∈ {0..d − 2}, j ∈ {0..d − 1},
   Z[d·i + j]·Z[d·i + j + 1]·(∏ r ∈ {i − 1..i} with 0 ≤ r ≤ d − 2, Z[d² + (d − 1)·r + j]) | i ∈ {0..d − 1}, j ∈ {0..d − 2}⟩

code Iceberg (m : ℕ)
  ⊨ ⟦2·m + 2, 2·m, 2⟧,
    X̄ = ⟨X[0]·X[j + 1] | j ∈ {0..2·m − 1}⟩,
    Z̄ = ⟨Z[j + 1]·Z[2·m + 1] | j ∈ {0..2·m − 1}⟩,
    CSS ≔
  ⟨∏ i ∈ {0..2·m + 1}, X[i], ∏ i ∈ {0..2·m + 1}, Z[i]⟩

-- The triangular color code with hexagons. The qubits stand in rows. The rows 3·a, 3·a + 1 and 3·a + 2 have d − 2·a, d − 2·a − 1 and d − 2·a − 2 of them, and
-- the row 3·a begins with the qubit 3·a·(d − a). The first d qubits are one side of the triangle. Each hexagon has an X check and a Z check on its corners: two
-- qubits next to each other in its own row, and two in each row beside it. Those at the border have only four corners. There are three colors of hexagons, one for each
-- kind of row, and c counts those of a row. Each odd d has a proof of its own.

code Color (d : ℕ)
  ⊨ ⟦(3·d² + 1)/4, 1, d⟧, X̄ = ∏ j ∈ {0..d − 1}, X[j], Z̄ = ∏ j ∈ {0..d − 1}, Z[j], weight ≤ 6, CSS ≔
  ⟨(∏ i ∈ {2·c + 1..2·c + 2}, X[3·a·(d − a) + i])·(∏ i ∈ {2·c..2·c + 1}, X[3·a·(d − a) + d − 2·a + i])·(∏ i ∈ {2·c + 1..2·c + 2} with a ≥ 1, X[3·a·(d − a) − d + 2·a + i])
     | a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a},
   (∏ i ∈ {2·c..2·c + 1}, X[3·a·(d − a) + i])·(∏ i ∈ {2·c − 1..2·c} with i ≥ 0, X[3·a·(d − a) + d − 2·a + i]·X[3·a·(d − a) + 2·d − 4·a + i − 1])
     | a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a},
   (∏ i ∈ {2·c..2·c + 1}, X[3·a·(d − a) + d − 2·a + i])·(∏ i ∈ {2·c..2·c + 1} with i ≤ d − 3 − 2·a, X[3·a·(d − a) + 2·d − 4·a + i − 1]·X[3·a·(d − a) + 3·d − 6·a + i − 3])
     | a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a},
   (∏ i ∈ {2·c + 1..2·c + 2}, Z[3·a·(d − a) + i])·(∏ i ∈ {2·c..2·c + 1}, Z[3·a·(d − a) + d − 2·a + i])·(∏ i ∈ {2·c + 1..2·c + 2} with a ≥ 1, Z[3·a·(d − a) − d + 2·a + i])
     | a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a},
   (∏ i ∈ {2·c..2·c + 1}, Z[3·a·(d − a) + i])·(∏ i ∈ {2·c − 1..2·c} with i ≥ 0, Z[3·a·(d − a) + d − 2·a + i]·Z[3·a·(d − a) + 2·d − 4·a + i − 1])
     | a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a},
   (∏ i ∈ {2·c..2·c + 1}, Z[3·a·(d − a) + d − 2·a + i])·(∏ i ∈ {2·c..2·c + 1} with i ≤ d − 3 − 2·a, Z[3·a·(d − a) + 2·d − 4·a + i − 1]·Z[3·a·(d − a) + 3·d − 6·a + i − 3])
     | a ∈ {0..(d − 3)/2}, c ∈ {0..(d − 3)/2 − a}⟩

-- Patches of the surface code side by side, and with one or two more checks over all patches: yoked surface codes, as in arXiv:2312.04522.

code SurfacePatches (k d : ℕ) ⊨ ⟦k·d², k, d⟧, weight ≤ 4, CSS ≔ Qubits(k) ∘ Surface(d)

code YokedSurface (m d : ℕ) ⊨ ⟦(2·m + 2)·d², 2·m, 2·d⟧, CSS ≔ Iceberg(m) ∘ Surface(d)

code YokedSurfaceY (k d : ℕ) ⊨ ⟦(k + 1)·d², k, ≥ d⟧ ≔ ParityY(k) ∘ Surface(d)
"""


def _product(family: str, part: str, of: str) -> Theorem:
    """A family whose proof uses the theorem about hypergraph products."""
    why = (
        f"It is the hypergraph product of two {of}. Each check of these compares two neighbors, so a word that they do "
        f"not see is 0 or has a 1 at every bit. The rest is a theorem about all hypergraph products."
    )
    name = f"{family}.{part}_" if part else f"{family}."
    more = {"weight ≤ 4": f"{name}weight", "CSS": f"{name}css"}
    return Theorem(f"{family}.{part or 'code'}", f"{name}valid", 1, more, why)


_THEOREMS = {
    "Surface": Theorem(
        "Surface.code",
        "Surface.valid",
        1,
        {"weight ≤ 4": "Surface.weight", "CSS": "Surface.css"},
        "Checks move X̄ to each of the d rows, and Z̄ to each of the d columns. So an error that changes the logical qubit "
        "touches every row or every column, and is on at least d qubits.",
        short="Surface.short",
    ),
    "Qubits": Theorem(
        "Qubits.code",
        "Qubits.valid",
        1,
        {"weight ≤ 0": "Qubits.weight", "CSS": "Qubits.css"},
        "There is no check, so an error on one qubit is not seen.",
        short="Qubits.short",
        empty="Qubits.every",
    ),
    "ParityY": Theorem(
        "ParityY.code",
        "ParityY.valid",
        1,
        why="Y on one qubit commutes with the check, and it is a logical operator.",
    ),
    "SurfaceRectangle": Theorem(
        "Surface.rectangle",
        "Surface.rectangle_valid",
        1,
        {"weight ≤ 4": "Surface.rectangle_weight", "CSS": "Surface.rectangle_css"},
        "Checks move X̄ to each of the a rows, and Z̄ to each of the b columns. So an error that changes the logical qubit "
        "touches every row or every column, and is on at least a or at least b qubits.",
    ),
    "XZZX": Theorem(
        "Surface.xzzx",
        "Surface.xzzx_valid",
        1,
        {"weight ≤ 4": "Surface.xzzx_weight"},
        "It is Surface with X and Z exchanged on every second qubit. This changes no weight, so the distance is the same.",
    ),
    "ToricRectangle": _product("Toric", "rectangle", "rings of a and b bits"),
    "Toric": _product("Toric", "", "rings of d bits"),
    "PlanarRectangle": _product("Planar", "rectangle", "repetition codes with a and b bits"),
    "Planar": _product("Planar", "", "repetition codes with d bits"),
    "Iceberg": Theorem(
        "Iceberg.code",
        "Iceberg.valid",
        1,
        {"CSS": "Iceberg.css"},
        "Each error on one qubit is seen by at least one of the two checks, and X[0]·X[1] is a logical operator.",
        short="Iceberg.short",
    ),
}
LIBRARY: dict[str, Any] = {}
for _c in parse(TEXT):
    assert isinstance(_c, CodeDef)
    LIBRARY[_c.name] = Code(_c, theorem=_THEOREMS.get(_c.name), library=LIBRARY)

Surface, SurfaceRectangle = LIBRARY["Surface"], LIBRARY["SurfaceRectangle"]
StabilityPatch = LIBRARY["StabilityPatch"]
XZZX, Iceberg = LIBRARY["XZZX"], LIBRARY["Iceberg"]
Toric, ToricRectangle = LIBRARY["Toric"], LIBRARY["ToricRectangle"]
Color = LIBRARY["Color"]
Planar, PlanarRectangle = LIBRARY["Planar"], LIBRARY["PlanarRectangle"]
Qubits, ParityY = LIBRARY["Qubits"], LIBRARY["ParityY"]
SurfacePatches = LIBRARY["SurfacePatches"]
YokedSurface, YokedSurfaceY = LIBRARY["YokedSurface"], LIBRARY["YokedSurfaceY"]


def product(h1: Any, h2: Any, name: str = "Product") -> Code:
    """The hypergraph product of two check matrices, as a code with a proof.

    .. code-block:: python

        ring = [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
        product(ring, ring)  # a toric code: ⟦18, 2, 3⟧

    It is ``scalerqec.codes.hypergraph_product(h1, h2)`` with a specification: n, k, the weight of the checks, and
    the distance if the classical codes have at most 2^12 words. The text has the two matrices, so it can be copied and
    changed.

    Args:
        h1, h2: Matrices of 0 and 1: lists of rows, or arrays of NumPy.
        name: The name of the code.
    """
    return Code(hypergraph.product(h1, h2, name))


def bicycle(
    l: int | str, m: int = 0, a: str = "", b: str = "", d: int | None = None, name: str = "Bicycle"
) -> Code:
    """A bivariate bicycle code (Bravyi and others, arXiv:2308.07915), as a code with a proof.

    .. code-block:: python

        bicycle("[[144,12,12]]")  # a code of the paper
        bicycle(12, 6, "x³ + y + y²", "y³ + x + x²")  # the same code by its definition

    It is ``scalerqec.codes.bicycle_code`` with a specification. The names are the same. If `d` is not given, the distance
    is looked for, and it is exact. For more than about 150 qubits this takes too long. Then the text says nothing about
    the distance, or, for a code of the paper, what the paper says, as an assumption.

    Args:
        l, m: The sizes of the two cyclic groups, for 2·l·m qubits. Or the name of a code of the paper.
        a, b: Polynomials in x and y.
        d: The distance, if it is known.
        name: The name of the code.
    """
    return Code(shifts.bicycle(l, m, a, b, d, name))


def concatenated(outer: Code, inner: Code, name: str = "Concatenated") -> Code:
    """A code inside a code, with a proof: a block of `inner` is in the place of every qubit of `outer`.

    .. code-block:: python

        concatenated(Iceberg(1), Surface(3), "Yoked")  # ⟦36, 2, 6⟧

    The text says ``code Yoked ⊨ ⟦36, 2, 6⟧, CSS ≔ Iceberg(1) ∘ Surface(3)``. The distance is at least the product of the
    two distances. The text says ``≥`` if no logical operator among X̄ and Z̄ is as short as this.

    Args:
        outer: A code with a value for each of its numbers.
        inner: Such a code with one logical qubit.
        name: The name of the new code.

    Raises:
        Unproved: If one of the two codes does not meet its specification.
    """
    for c in (outer, inner):
        if c.missing:
            raise ValueError(f"{c.title} needs a value for {listed(c.missing)}")
    n, k = outer.sheet.n * inner.sheet.n, outer.sheet.k
    d = Blocks.of(outer.proof, inner.proof).distance
    known = {
        c.title: Code(c.definition, c.claimed, theorem=c.theorem, library=c.library)
        for c in (outer, inner)
    }
    css = ", CSS" * all(any(x.what == "CSS" for x in c.claims) for c in (outer, inner))

    def made(size: str) -> Code:
        text = f"code {name} ⊨ ⟦{size}⟧{css} ≔ {outer.type} ∘ {inner.type}"
        (definition,) = parse(text)
        assert isinstance(definition, CodeDef)
        return Code(definition, library=known)

    if not (k and d):
        return made(f"{n}, {k}")
    found = made(f"{n}, {k}, {d}")
    short = any(weight(p) <= d for p in (*found.sheet.X, *found.sheet.Z))
    return found if short else made(f"{n}, {k}, ≥ {d}")


__all__ = [
    "XZZX",
    "Color",
    "Iceberg",
    "ParityY",
    "Planar",
    "PlanarRectangle",
    "Qubits",
    "StabilityPatch",
    "Surface",
    "SurfacePatches",
    "SurfaceRectangle",
    "Toric",
    "ToricRectangle",
    "YokedSurface",
    "YokedSurfaceY",
    "bicycle",
    "concatenated",
    "product",
]
