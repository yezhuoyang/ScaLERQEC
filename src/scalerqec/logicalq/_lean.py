"""The rules of LogicalQ in Lean, and the proofs that use them."""

from __future__ import annotations

from pathlib import Path

from ..language.checked import Checked
from ..language.lean import Library

RULES = Library(
    "LogicalQ",
    (
        *("Kernel", "Circuit", "Derivation", "Gates", "Text", "Loop", "Code", "Numbers", "Certificate"),
        *(
            "Block",
            "Branch",
            "Tables",
            "TableProof",
            "library/Parts",
            "library/Surface",
            "library/Iceberg",
        ),
        *("library/Product", "library/Hypergraph", "library/Toric", "library/Planar"),
    ),
    records=Path(__file__).with_name("proofs.json"),
)


class Proved(Checked):
    """A proof with the rules of LogicalQ."""

    library = RULES
