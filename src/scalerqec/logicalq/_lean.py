"""The rules of LogicalQ in Lean, and the proofs that use them."""

from __future__ import annotations

from pathlib import Path

from ..language.checked import Checked
from ..language.lean import Library

RULES = Library(
    "LogicalQ",
    (
        *("Kernel", "Circuit", "Derivation", "Gates", "Rules", "Spec", "Term", "Text", "Loop"),
        *("Hoare", "Repeat"),
        *("Code", "Numbers", "Certificate", "Block", "Many", "Branch", "Tables", "TableProof"),
        *("library/Parts", "library/Surface", "library/Iceberg", "library/Product"),
        *("library/Hypergraph", "library/Toric", "library/Planar"),
        *("Noise", "NoiseLaw", "NoiseRules", "NoiseCases", "NoiseTable", "NoiseShort"),
        *("NoiseWrong", "NoiseProof", "NoiseStim", "NoiseText", "NoiseFits", "NoiseLoops"),
        *("NoiseEquations", "NoiseResults", "NoiseFast"),
    ),
    records=Path(__file__).with_name("proofs.json"),
)


class Proved(Checked):
    """A proof with the rules of LogicalQ."""

    library = RULES
