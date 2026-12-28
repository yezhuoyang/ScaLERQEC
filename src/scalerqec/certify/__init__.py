"""Machine-checked bounds on logical error rates.

:func:`error_rate` takes a noisy Stim circuit and a decoder, and returns both ends of the logical
error rate, as far as Lean has proved them. For the circuits in the records of the package the answer
is there at once; with ``check=True`` Lean checks others. No shot is sampled: the proof uses the
promise of the decoder.

::

    from scalerqec.certify import error_rate

    print(error_rate("surface_d5.stim", "matching"))

:func:`certify` writes the whole certificate, also for decoders of other codes.

For other circuits, :class:`Task` states the claim, a person or an AI agent writes the proof, and an
independent judge checks it. See ``docs/certify.md`` for what is proved, what is only tested, and
which circuits are covered.
"""

from __future__ import annotations

from importlib import import_module as _import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .agent import Task, Verdict, command, solve
    from .certificate import Certificate, Claim, ContractBroken
    from .decoders import ClassWeights, Conformance, compile_decoder, conformance, guarded
    from .estimates import Estimate, estimate
    from .lean import LeanError
    from .lightest import Guard, Hypergraph
    from .measured import Contradiction, CrossCheck
    from .model import Unsupported, circuit_text, error_graph, matching_graph, read_circuit
    from .programs import BpOsdProgram, RelayBpProgram, ViterbiProgram
    from .rates import End, RateBounds, Step, error_rate
    from .routes import certify

_HOME = {
    name: module
    for module, names in {
        "agent": "Task Verdict command solve",
        "certificate": "Certificate Claim ContractBroken",
        "decoders": "ClassWeights Conformance compile_decoder conformance guarded",
        "estimates": "Estimate estimate",
        "lean": "LeanError",
        "lightest": "Guard Hypergraph",
        "measured": "Contradiction CrossCheck",
        "model": "Unsupported circuit_text error_graph matching_graph read_circuit",
        "programs": "BpOsdProgram RelayBpProgram ViterbiProgram",
        "rates": "End RateBounds Step error_rate",
        "routes": "certify",
    }.items()
    for name in names.split()
}


def __getattr__(name: str) -> Any:
    if name not in _HOME:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        value = getattr(_import_module(f"{__name__}.{_HOME[name]}"), name)
    except ModuleNotFoundError as error:
        if (error.name or "").partition(".")[0] not in ("numba", "networkx"):
            raise
        raise ImportError(
            f'scalerqec.certify needs the package {error.name}: pip install "scalerqec[proofs]"'
        ) from error
    globals()[name] = value  # over a module with this name, such as `estimate`
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


__all__ = [
    "BpOsdProgram",
    "Certificate",
    "Claim",
    "ClassWeights",
    "Conformance",
    "ContractBroken",
    "Contradiction",
    "CrossCheck",
    "End",
    "Estimate",
    "Guard",
    "Hypergraph",
    "LeanError",
    "RateBounds",
    "RelayBpProgram",
    "Step",
    "Task",
    "Unsupported",
    "Verdict",
    "ViterbiProgram",
    "certify",
    "circuit_text",
    "command",
    "compile_decoder",
    "conformance",
    "error_graph",
    "error_rate",
    "estimate",
    "guarded",
    "matching_graph",
    "read_circuit",
    "solve",
]
