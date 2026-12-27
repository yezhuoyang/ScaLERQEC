"""Families of codes whose parameters are proved in Lean for every size.

Every program can use them: ``def Wait (a : Surface(5)) : Surface(5) ⊨ ... ≔ ...``. For a given size, Lean compares
the operators of the text below, one by one, with those of the family in the proof (``LogicalQ/library``).
"""

from __future__ import annotations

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

code Iceberg (m : ℕ)
  ⊨ ⟦2·m + 2, 2·m, 2⟧,
    X̄ = ⟨X[0]·X[j + 1] | j ∈ {0..2·m − 1}⟩,
    Z̄ = ⟨Z[j + 1]·Z[2·m + 1] | j ∈ {0..2·m − 1}⟩,
    CSS ≔
  ⟨∏ i ∈ {0..2·m + 1}, X[i], ∏ i ∈ {0..2·m + 1}, Z[i]⟩
"""

_THEOREMS = {
    "Surface": Theorem(
        "Surface.code", "Surface.valid", 1, {"weight ≤ 4": "Surface.weight", "CSS": "Surface.css"}
    ),
    "XZZX": Theorem("Surface.xzzx", "Surface.xzzx_valid", 1, {"weight ≤ 4": "Surface.xzzx_weight"}),
    "Iceberg": Theorem("Iceberg.code", "Iceberg.valid", 1, {"CSS": "Iceberg.css"}),
}
LIBRARY = {
    c.name: Code(c, theorem=_THEOREMS[c.name]) for c in parse(TEXT) if isinstance(c, CodeDef)
}

Surface, XZZX, Iceberg = (LIBRARY[name] for name in ("Surface", "XZZX", "Iceberg"))

__all__ = ["XZZX", "Iceberg", "Surface"]
