"""Families of codes. Their parameters are proved in Lean for every size. Only for `StabilityPatch`, which has no
logical qubit, each size has a proof of its own.

Every program can use them: ``def Wait (a : Surface(5)) : Surface(5) ⊨ ... ≔ ...``. For a given size, Lean compares
the operators of the text below, one by one, with those of the family in the proof (``LogicalQ/library``).
"""

from __future__ import annotations

from typing import Any

from . import _bicycle as shifts
from . import _product as hypergraph
from ._code import Code
from ._code_proof import Theorem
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
    ),
}
LIBRARY: dict[str, Any] = {
    c.name: Code(c, theorem=_THEOREMS.get(c.name)) for c in parse(TEXT) if isinstance(c, CodeDef)
}

Surface, SurfaceRectangle = LIBRARY["Surface"], LIBRARY["SurfaceRectangle"]
StabilityPatch = LIBRARY["StabilityPatch"]
XZZX, Iceberg = LIBRARY["XZZX"], LIBRARY["Iceberg"]
Toric, ToricRectangle = LIBRARY["Toric"], LIBRARY["ToricRectangle"]
Planar, PlanarRectangle = LIBRARY["Planar"], LIBRARY["PlanarRectangle"]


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


__all__ = [
    "XZZX",
    "Iceberg",
    "Planar",
    "PlanarRectangle",
    "StabilityPatch",
    "Surface",
    "SurfaceRectangle",
    "Toric",
    "ToricRectangle",
    "bicycle",
    "product",
]
