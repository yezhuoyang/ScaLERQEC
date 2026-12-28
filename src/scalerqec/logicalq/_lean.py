"""The rules of LogicalQ in Lean, and the proofs that use them."""

from __future__ import annotations

from functools import partial
from pathlib import Path

from ..language.checked import Checked
from ..language.lean import Library
from ._files import DECODERS, FILES, gather

_HERE = Path(__file__)
_PACKED, _CHECKOUT = _HERE.with_name("lean"), _HERE.parents[3] / "verified"
"""``setup.py`` makes the first folder, for the package, from the second one."""

RULES = Library(
    "LogicalQ",
    FILES,
    records=_HERE.with_name("proofs.json"),
    sources=partial(gather, _CHECKOUT) if _CHECKOUT.exists() else _PACKED,
    others=DECODERS,
)


class Proved(Checked):
    """A proof with the rules of LogicalQ."""

    library = RULES
