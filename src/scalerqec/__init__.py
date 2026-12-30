"""ScaLERQEC: logical error rates of quantum error-correcting circuits, also where failures are too
rare to simulate.

.. code-block:: python

    import stim
    from scalerqec import SI1000NoiseModel, logical_error_rate

    ideal = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=5)
    print(logical_error_rate(ideal, noise=SI1000NoiseModel(0.0003), seconds=10))

* :func:`logical_error_rate`: the logical error rate of any circuit; it chooses the method and
  checks the result
* :class:`Test`: the same with claims, such as ``P[fail] <= 1/100 by measure``, and one page about what was
  tested and how each number is known
* :func:`diagnose`: why a circuit fails, as an interactive report: an error budget, heatmaps, the
  patterns behind the failures, and what would help
* :func:`compare`: which of several designs is best, by how much and why, with the noise for which
  the order would change
* :mod:`scalerqec.rare`: the methods themselves, which can check each other
* :mod:`scalerqec.leakage`: the same for circuits with leakage, T gates and other rotations
* :class:`CompiledDetectorSampler`: fast sampling, with the interface of Stim's detector sampler
* :mod:`scalerqec.codes`: families of codes, from the surface code to lifted products over any
  finite group
* :class:`Program`: logical operations on blocks of a code, such as transversal gates and lattice
  surgery
* :func:`distill` and :func:`cultivate`: magic state factories and cultivation, as parts of such a
  program
* :func:`dynamic`: a circuit with ``if`` and ``while`` on its measurement results, as a Python function
* :mod:`scalerqec.schemes`: ways to measure the checks of a code, with flags, cat states, whole
  blocks as ancillas, or of your own
* :mod:`scalerqec.postselection`: what discards a shot, such as flags, a condition of your own, or a
  decoder that is not sure (:func:`gap_below`)
* :class:`SD6NoiseModel`, :class:`SI1000NoiseModel`, :class:`CustomNoiseModel`, ...: put noise on
  any circuit
* :func:`sweep`: logical error rates of a family for many sizes and strengths of the noise, as
  interactive curves, and the size for a target
* :func:`threshold`: the threshold of a family of codes, of a decoder or of a noise model
* :func:`diagram`: pictures of any program, code, noise model, decoder, theorem or circuit, in which the mouse
  shows what belongs together and a click makes an error
* :class:`Summary`: published numbers, every method and the proved ends of some rates in one picture
* :func:`same_experiment`: whether two circuits have the same error model, such as your circuit and
  a published one
* :class:`StabCode`, :class:`SurfaceCode`, ...: codes that are given by their stabilizers
* :class:`BpOsd`: a fast decoder for quantum LDPC codes and color codes
* :class:`CertifiedMatching`: matching in which a proved program checks every answer, and
  :class:`CertifiedCorrelated` for matching in two passes, which uses that Y errors are seen by both
  kinds of checks
* :class:`Scaler`: the ScaLER algorithm, which measures failure rates by the number of faults
* :class:`MonteLERcalc`: plain Monte Carlo
* :class:`SymbolicLERcalc`: the exact error rate of a small circuit as a polynomial in p
* :class:`HotspotAnalyzer`: which kinds of faults cause the failures
* :mod:`scalerqec.notebook`: ``%load_ext scalerqec`` and ``%%ask`` let your own AI agent work in your
  notebook
* :mod:`scalerqec.qepg`: the first C++ core, kept as an independent second implementation

The names of this package are imported when they are first used. A program or a worker process that
only samples therefore starts without matplotlib and sympy.
"""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    __version__: str
    from . import (
        QEC,
        Analysis,
        Clifford,
        Monte,
        Stratified,
        Symbolic,
        auto,
        claims,
        codes,
        comparison,
        curves,
        decoding,
        diagnosis,
        factories,
        feedback,
        leakage,
        logical,
        notebook,
        postselection,
        qepg,
        rare,
        sampling,
        schemes,
        summary,
        util,
    )
    from .Analysis.hotspot import CategoryReport, HotspotAnalyzer, HotspotResult
    from .Analysis.visualize import labeled_circuit_latex
    from .auto import Answer, logical_error_rate
    from .bp_osd import BpOsd
    from .certified import CertifiedCorrelated, CertifiedMatching
    from .claims import Test, Theorem, test, theorem
    from .Clifford import CliffordCircuit, NoiseLabel, NoiseLabelMap
    from .comparison import Comparison, compare
    from .curves import Curves, sweep
    from .decoding import Decoder
    from .diagnosis import Diagnosis, diagnose
    from .diagrams import Diagram, diagram
    from .equivalence import Match, Verdict, protects, same_experiment
    from .factories import cultivate, distill
    from .feedback import dynamic
    from .logical import Program
    from .Monte import MonteLDPC, MonteLERcalc
    from .postselection import gap_below, more_than
    from .QEC import (
        CustomNoiseModel,
        EM3NoiseModel,
        NoiseModel,
        RepetitionCode,
        SD6NoiseModel,
        SI1000NoiseModel,
        SIDNoiseModel,
        StabCode,
        SurfaceCode,
        auto_label_from_circuit,
        auto_label_from_stabcode,
    )
    from .sampling import CompiledDetectorSampler, FaultModel
    from .Stratified import (
        LERProfile,
        LinearNoiseModel,
        StratifiedLERcalc,
        StratifiedScurveLERcalc,
    )
    from .Stratified.Scaler import Scaler
    from .Symbolic import SymbolicLERcalc
    from .thresholds import Threshold, threshold

_MODULES = (
    "Analysis",
    "Clifford",
    "Monte",
    "QEC",
    "Stratified",
    "Symbolic",
    "auto",
    "claims",
    "codes",
    "comparison",
    "curves",
    "decoding",
    "diagnosis",
    "diagrams",
    "factories",
    "feedback",
    "leakage",
    "logical",
    "notebook",
    "postselection",
    "qepg",
    "rare",
    "sampling",
    "schemes",
    "summary",
    "util",
)
_HOME = {
    name: module
    for module, names in {
        "Analysis.hotspot": "CategoryReport HotspotAnalyzer HotspotResult",
        "Analysis.visualize": "labeled_circuit_latex",
        "Clifford": "CliffordCircuit NoiseLabel NoiseLabelMap",
        "Monte": "MonteLDPC MonteLERcalc",
        "QEC": "CustomNoiseModel EM3NoiseModel NoiseModel RepetitionCode SD6NoiseModel "
        "SI1000NoiseModel SIDNoiseModel StabCode SurfaceCode "
        "auto_label_from_circuit auto_label_from_stabcode",
        "Stratified": "LERProfile LinearNoiseModel Scaler StratifiedLERcalc "
        "StratifiedScurveLERcalc",
        "Symbolic": "SymbolicLERcalc",
        "auto": "Answer logical_error_rate",
        "bp_osd": "BpOsd",
        "certified": "CertifiedCorrelated CertifiedMatching",
        "claims": "Test Theorem test theorem",
        "comparison": "Comparison compare",
        "curves": "Curves sweep",
        "decoding": "Decoder",
        "diagnosis": "Diagnosis diagnose",
        "diagrams": "Diagram diagram",
        "equivalence": "Match Verdict protects same_experiment",
        "factories": "cultivate distill",
        "feedback": "dynamic",
        "logical": "Program",
        "postselection": "gap_below more_than",
        "sampling": "CompiledDetectorSampler FaultModel",
        "summary": "Summary",
        "thresholds": "Threshold threshold",
    }.items()
    for name in names.split()
}


def _version() -> str:
    """The version of the source tree, if this is one, else that of the installed package."""
    import re
    from importlib.metadata import PackageNotFoundError, version
    from pathlib import Path

    project = Path(__file__).parents[2] / "pyproject.toml"
    if project.is_file():  # an installation from this tree can remember an older version
        found = re.search(
            r'(?s)^name = "scalerqec"\nversion = "([^"]+)"',
            project.read_text(encoding="utf-8").partition("[project]\n")[2],
        )
        if found:
            return found[1]
    try:
        return version("scalerqec")
    except PackageNotFoundError:
        return "unknown"


def __getattr__(name: str):
    if name == "__version__":
        value: object = _version()
    elif name in _HOME:
        value = getattr(_import_module(f"{__name__}.{_HOME[name]}"), name)
    elif name in _MODULES:
        value = _import_module(f"{__name__}.{name}")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def load_ipython_extension(shell) -> None:
    """``%load_ext scalerqec``: adds ``%ask``, with which an AI agent works in the notebook."""
    from .notebook import load_ipython_extension as load

    load(shell)


def unload_ipython_extension(shell) -> None:
    """``%unload_ext scalerqec``."""
    from .notebook import unload_ipython_extension as unload

    unload(shell)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, "__version__"})


__all__ = [
    "QEC",
    "Analysis",
    "Answer",
    "BpOsd",
    "CategoryReport",
    "CertifiedCorrelated",
    "CertifiedMatching",
    "Clifford",
    "CliffordCircuit",
    "Comparison",
    "CompiledDetectorSampler",
    "Curves",
    "CustomNoiseModel",
    "Decoder",
    "Diagnosis",
    "Diagram",
    "EM3NoiseModel",
    "FaultModel",
    "HotspotAnalyzer",
    "HotspotResult",
    "LERProfile",
    "LinearNoiseModel",
    "Match",
    "Monte",
    "MonteLDPC",
    "MonteLERcalc",
    "NoiseLabel",
    "NoiseLabelMap",
    "NoiseModel",
    "Program",
    "RepetitionCode",
    "SD6NoiseModel",
    "SI1000NoiseModel",
    "SIDNoiseModel",
    "Scaler",
    "StabCode",
    "Stratified",
    "StratifiedLERcalc",
    "StratifiedScurveLERcalc",
    "Summary",
    "SurfaceCode",
    "Symbolic",
    "SymbolicLERcalc",
    "Test",
    "Theorem",
    "Threshold",
    "Verdict",
    "auto",
    "auto_label_from_circuit",
    "auto_label_from_stabcode",
    "claims",
    "codes",
    "compare",
    "comparison",
    "cultivate",
    "curves",
    "decoding",
    "diagnose",
    "diagnosis",
    "diagram",
    "diagrams",
    "distill",
    "dynamic",
    "factories",
    "feedback",
    "gap_below",
    "labeled_circuit_latex",
    "leakage",
    "logical",
    "logical_error_rate",
    "more_than",
    "notebook",
    "postselection",
    "protects",
    "qepg",
    "rare",
    "same_experiment",
    "sampling",
    "schemes",
    "summary",
    "sweep",
    "test",
    "theorem",
    "threshold",
    "util",
]
