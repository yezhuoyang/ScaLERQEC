"""One file for Lean with all layers of a proved number: the code, the program, the decoder, the noise, the rate, and the links between them.

The file of a theorem has the program with its specification, the decoder and the noise, and the theorem is about these by name. It has only the operators of the
code. That the code is ⟦n, k, d⟧ with this X̄ and Z̄ has a proof of its own, and here a theorem says that both are about the same operators.
"""

from __future__ import annotations

import re
from typing import TypeAlias

from ...logicalq import Code
from ..theorems import Theorem
from .form import HOLDS, ONE_PROGRAM, Form, joined

Stated: TypeAlias = Theorem | Form | Code
"""Every kind of statement."""


def linked(link: str, theorem: str, name: str) -> str:
    """The last theorem, for this one. A file can have several about the same assertion: one about the rate, one about the rate for every such decoder, and each other one
    for so many errors. Then all of them stand in it.
    """
    kinds = r"^theorem (\w+) : assertion\.(HoldsForFewest \d+|HoldsGiven \w+) :="
    found = re.findall(kinds, theorem, re.MULTILINE)
    if not found:
        return link.replace("NAME", name)
    says = [
        f"Stated.assertion.{says.replace('HoldsGiven ', 'HoldsGiven Stated.')}" for _, says in found
    ]
    names = [f"Stated.{one}" for one, _ in found]
    if re.search(rf"^theorem {name} : assertion\.Holds :=", theorem, re.MULTILINE):
        says, names = [HOLDS, *says], [f"Stated.{name}", *names]
    link = link.replace(HOLDS, " ∧ ".join(says))
    return link.replace("Stated.NAME", ", ".join(names))


def whole(of: Stated, code: Code) -> str:
    """The text for Lean. `code` is the only code of the statement."""
    if isinstance(of, Code):
        return str(of.proof.lean)
    if isinstance(of, Form):
        return of.whole(code)
    text = str(of.proof.lean)
    return joined(code, text, linked(ONE_PROGRAM, text, of.name))


def record_text(of: Stated, code: Code) -> str:
    """What the record of a statement is about: the whole file, or for some forms only what it says. See `Form.record_text`."""
    return of.record_text(code) if isinstance(of, Form) else whole(of, code)
