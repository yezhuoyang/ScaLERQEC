"""The rules of LogicalQ in Lean, as files: which ones a text can import, and how they come into the package.

In the repository they stand in ``verified/prob``, together with proofs about the sampler. A package from pip has only what is
needed to check texts. ``setup.py`` runs this file to find it, so nothing is imported here from the rest of the package.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

FILES = (
    *("Kernel", "Circuit", "Derivation", "Gates", "Rules", "Spec", "Term", "Text", "Loop"),
    *("Hoare", "Repeat", "Rounds", "Memory"),
    *("Code", "Numbers", "Certificate", "Block", "Many", "Branch", "Tables", "TableProof"),
    *("Counter", "CounterText", "CondSums"),
    "Complete",  # for a proof about a code that somebody else writes
    *(
        "library/Parts",
        "library/Surface",
        "library/SurfaceWords",
        "library/Iceberg",
        "library/Product",
    ),
    *("library/Hypergraph", "library/Toric", "library/Planar"),
    *("library/ParityY", "library/Concatenated", "library/Qubits"),
    *("Noise", "NoiseLaw", "NoiseRules", "NoiseCases", "NoiseTable", "NoiseShort"),
    *("NoiseWrong", "NoiseProof", "NoiseStim", "NoiseText", "NoiseFits", "NoiseLoops"),
    *("NoiseEquations", "NoiseResults", "NoiseFast", "Weights", "SameCircuit"),
    *("Risk", "Places", "FinalState", "Experiment", "Steps"),
    *("Ties", "Closed", "Counts", "Fewest", "Leading", "StepsFast", "StepsFewest"),
    *(
        "StepsRounds",
        "AllSets",
        "StepsSets",
        "FirstSets",
        "StepsFirst",
        "LongSum",
        "Losing",
        "StepsExact",
        "StepsStretch",
        "StepsSame",
        "StepsWays",
        "StepsSum",
        "StepsNear",
        "StepsGiven",
        "StepsHalves",
        "StepsNoMore",
        "Cycles",
        "StepsCycles",
        "ForFewest",
        "StepsFlips",
        "NearLines",
        "StepsGroups",
        "StepsKept",
        *("StepsTable", "ForColors", "ForSmallest", "StepsColors", "ColorLines"),
        "StepsKeptNear",
        "WeighsFast",
        "StepsKeptExact",
        "StepsShare",
        "SpectrumRun",
        "Distillation",
        "Digits",
        "Curve",
        "FewErrors",
        "CurveTables",
        *("RangeNear", "RangeWeights", "RangeTables", "RangeCurve"),
        *("ForRange", "RangeEnds", "RangeLines", "RangeKinds", "PerRound"),
        "CurveShare",
        "RangedLines",
        *("CurveRate", "CurveUnits", "SpectrumEvents", "SpectrumWide", "KeptRange"),
        *("FewTimes", "FewAnswers", "KeptFew"),
        *("BridgeQuick", "BridgeEdges", "BridgeNear", "BridgeTime", "BridgePacked"),
        *("BridgeCounts", "BridgeNearCounts"),
        *("WeighsShort", "WeighsOnce", "RangedOnce", "SameTable", "Least", "CourseOnce"),
    ),
)
"""What a text can import, in the folder ``LogicalQ``."""
DECODERS = tuple(
    f"DecoderProof/{f}"
    for f in (
        *("Settled", "Meant", "LoadQuick", "TablesQuick", "Sized", "UnionFind", "Corrected"),
        *("Fewest", "OneTurn", "Likeliest", "Elimination", "Uniform", "ColorDerived"),
        "OneTurnSweep",
    )
)
"""What the text of a decoder can import. The text of a theorem about an error rate has its decoder in it."""
RATES = tuple(
    f"LerProof/{f}"
    for f in (
        *("Task", "Blocks", "LoadSymptoms", "LoadWays", "LoadFewest", "ToldCircuit"),
        *("SyndromesHalves", "ShowBorn", "SameQuick", "MaskOf"),
        *("SameLaw", "Regions", "Shift"),
    )
)
"""What the text of a theorem about chains of errors can import, or about a sum in halves or in regions."""

_IMPORT = re.compile(r"^(?:public )?(?:meta )?import (?:all )?([\w.]+)", re.MULTILINE)
_OPTIONS = re.compile(r"^\[leanOptions\]\n((?:\w.*\n?)+)", re.MULTILINE)
_PROJECT = """\
name = "logicalq"
version = "0.1.0"
defaultTargets = ["LogicalQ"]
"""


def gather(verified: Path) -> dict[str, bytes]:
    """A project in Lean with these files and all that they import, by the names of its files.

    Args:
        verified: The folder ``verified`` of the repository.
    """
    prob = verified / "prob"
    folders = (
        prob,
        verified / "core",
        verified.parent / "src/scalerqec/written/lean",
        verified.parent / "src/scalerqec/certify/lean",
    )
    own = [f.replace("/", ".") for f in (*(f"LogicalQ/{f}" for f in FILES), *DECODERS, *RATES)]
    texts, options, new = dict[str, bytes](), dict[str, str](), [*own, "LogicalQ.Given"]
    while new:
        name = new.pop().replace(".", "/") + ".lean"
        folder = next((f for f in folders if (f / name).exists()), None)
        if folder and name not in texts:  # the others are from mathlib or from Lean
            texts[name] = (folder / name).read_bytes().replace(b"\r\n", b"\n")
            at = folder if folder == verified / "core" else prob  # this is where they are compiled
            found = _OPTIONS.findall((at / "lakefile.toml").read_text(encoding="utf-8"))
            options[name.split("/")[0]] = ", ".join("".join(found).splitlines())
            new += _IMPORT.findall(texts[name].decode())

    manifest = json.loads((prob / "lake-manifest.json").read_text(encoding="utf-8"))
    manifest["packages"] = [p for p in manifest["packages"] if p["type"] == "git"]
    lines = [_PROJECT]
    lines += [
        f'[[require]]\nname = "{p["name"]}"\ngit = "{p["url"]}"\nrev = "{p["inputRev"]}"\n'
        for p in manifest["packages"]
        if not p["inherited"]
    ]
    lines += [  # each library with the options that it has in the repository
        f'[[lean_lib]]\nname = "{name}"\nleanOptions = {{ {options[name]} }}\n'
        for name in sorted(options)
    ]
    root = "".join(f"import {name}\n" for name in own)
    return {
        "lean-toolchain": (prob / "lean-toolchain").read_text(encoding="utf-8").encode(),
        "lakefile.toml": "\n".join(lines).encode(),
        "lake-manifest.json": (
            json.dumps({**manifest, "name": "logicalq"}, indent=1) + "\n"
        ).encode(),
        **dict(sorted({"LogicalQ.lean": root.encode(), **texts}.items())),
    }
