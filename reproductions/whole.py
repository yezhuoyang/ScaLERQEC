"""One file for Lean with all layers of a proved number: the code, the program, the decoder, the noise, the rate, and the links between them.

The file of a theorem has the program with its specification, the decoder and the noise, and the theorem is about these by name. It has only the operators of the
code. That the code is ⟦n, k, d⟧ with this X̄ and Z̄ has a proof of its own, and here a theorem says that both are about the same operators.
"""

from __future__ import annotations

import re

from scalerqec.claims.theorems import Theorem
from scalerqec.logicalq import Code

LINK = """
namespace LogicalQ.Paper
/-- The program is about the code above. -/
theorem same_code : rows = Checked.code1 := rfl
/-- **All layers**: the code meets its specification, and the program on this code has its own, and the rate. -/
theorem layers : (listed.words _ = Checked.code1.words ∧ ∀ c ∈ spec, code.Has c) ∧ Checked.program.Meets Checked.spec ∧ Stated.assertion.Holds :=
  ⟨⟨same_code ▸ rows_right, meets⟩, Checked.meets, Stated.NAME⟩
#print axioms layers
end LogicalQ.Paper
"""


def whole(of: Theorem, code: Code) -> str:
    """The text for Lean. `code` is the only code of the theorem."""
    theorem, layer = str(of.proof.lean), str(code.proof.lean)
    if "def code2 " in theorem:
        raise ValueError("this theorem is about several codes")
    imports = sorted(
        {x for text in (layer, theorem) for x in re.findall(r"^import .+$", text, re.MULTILINE)}
    )
    layer, theorem = (
        re.sub(r"^import .+\n", "", text, flags=re.MULTILINE) for text in (layer, theorem)
    )
    for word in ("namespace", "end"):
        layer = layer.replace(f"{word} LogicalQ.Checked", f"{word} LogicalQ.Paper")
    return "\n".join(imports) + "\n" + layer + theorem + LINK.replace("NAME", of.name)
