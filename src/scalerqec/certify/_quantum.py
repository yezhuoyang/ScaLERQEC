"""The rates in theorems about a circuit are the probabilities that Born's rule gives.

The theorems about rates carry each fault through the gates as a Pauli frame (``LerProof/Circuit.lean``). For one circuit,
:func:`prove` lets Lean prove that this is the same number as the one from the state vectors of the circuit (``LerProof/Born.lean``)::

    ∀ o, source.Possible n o → ∀ E, source.quantum n o E = circuit.expect fun d x => if E d x then 1 else 0

``source`` is the circuit in the file, with the matrix of each gate and with the signs of the measurements (``LerProof/Source.lean``), and
``circuit`` is the one in the theorems about rates. It has only H, S, CX, CZ, R and M: Pauli gates and signs are left out, because they
change no difference between two runs, and other gates are written with H, S, CX and CZ, up to such a Pauli gate. ``E d x`` is any
event about the detectors ``d`` and the observables ``x``, such as ``D d ≠ x`` for a decoder ``D``, and ``o`` are the results of a run
without noise.

The kernel decides with one pass through both circuits that ``circuit`` comes from ``source``, and with one more pass that every run without noise gives
the same detectors and observables.

Not proved: that ``source`` is what the text of the file means. :func:`prove` compares it line by line with what Stim has read.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterable
from fractions import Fraction
from itertools import zip_longest
from pathlib import Path

import stim

from . import _lean as lean
from ._model import (
    _MEASUREMENTS,
    _NOISE,
    _RESETTING,
    Program,
    Unsupported,
    _arguments,
    _read,
    circuit_text,
    read_circuit,
)

THEOREM = "quantum"
"""The name of the theorem in ``QuantumClaim.lean``."""

_PRODUCTS = {
    **{name: ("M", paulis) for name, paulis in _MEASUREMENTS.items()},
    **{name: ("MR", pauli) for name, pauli in _RESETTING.items()},
    **{name: ("R", pauli) for name, pauli in {"R": "Z", "RX": "X", "RY": "Y"}.items()},
    "MPP": ("M", ""),
    "SPP": ("SPP", ""),
    "SPP_DAG": ("SPP", ""),
}
"""The instructions about Pauli products: the name in ``show_source``, and the Pauli operators if the
targets do not name them."""
_ANNOTATIONS = {"TICK", "QUBIT_COORDS", "SHIFT_COORDS", "I_ERROR", "II_ERROR"}


def source_lines(circuit: stim.Circuit, den: int) -> list[str]:
    """The circuit with all its gates and signs, as ``show_source`` prints it. Probabilities are multiples of ``1 / den``.

    Raises:
        Unsupported: if the circuit has instructions that the theorems do not cover.
    """
    out: list[str] = []
    kept = Program()

    def units(p: Fraction) -> int:
        if (p * den).denominator != 1:
            raise lean.LeanError(f"the denominator {den} does not fit the probability {p}")
        return (p * den).numerator

    def join(v: Iterable[int]) -> str:
        return " ".join(map(str, v))

    for ins in circuit.flattened():
        name, args = ins.name, _arguments(ins)
        if name in _ANNOTATIONS:
            continue
        if name in _NOISE or name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            kept.ops = []
            _read(ins, kept)
            for _, faults in kept.ops:
                possible = [f for f in faults if f.p]
                texts = [
                    f"{units(f.p)} | {join(f.x)} | {join(f.z)} | {join(f.m)}" for f in possible
                ]
                out += ["noise " + " ; ".join(texts)] if texts else []
            continue
        for group in ins.target_groups():
            if any(t.is_measurement_record_target or t.is_sweep_bit_target for t in group):
                raise Unsupported(f"targets of {name} that are not qubits")
            if name in _PRODUCTS:
                word, paulis = _PRODUCTS[name]
                minus = (sum(t.is_inverted_result_target for t in group) + (name == "SPP_DAG")) % 2
                factors = zip(paulis or [t.pauli_type for t in group], group)
                text = f"{word} {'!' * minus}" + "*".join(f"{p}{t.value}" for p, t in factors)
            elif name == "MPAD" or stim.gate_data(name).is_unitary:
                text = f"{name} {join(t.value for t in group)}"
            else:
                raise Unsupported(f"the instruction {name}")
            if name.startswith("M"):
                text += f" {units(args[0]) if args else 0}"
                kept.results += 1
            out.append(text)
    out += [f"detector {join(d)}" for d in kept.detectors]
    return out + [f"observable {join(o)}" for o in kept.observables]


def _differences(printed: Path, circuit: stim.Circuit) -> list[str]:
    """Compare the source that Lean has read with the circuit that Stim has read."""
    first, *lines = printed.read_text(encoding="utf8").splitlines()
    expected = source_lines(circuit, int(first.removeprefix("den ")))
    pairs = zip_longest(
        (" ".join(x.split()) for x in lines), (" ".join(x.split()) for x in expected)
    )
    return [f"line {i}: {a!r} instead of {b!r}" for i, (a, b) in enumerate(pairs) if a != b]


def prove(folder: str | Path, circuit: stim.Circuit, *, memory: int = 6000) -> float:
    """Let Lean prove that the rates in all theorems about this circuit are those of quantum mechanics.

    The files in ``folder`` are the circuit, if it is not there yet, ``QuantumProof.lean``, and ``QuantumClaim.lean`` with the theorem.

    Args:
        folder: Where the files go. It can be the folder of a certificate for the same circuit.
        circuit: The circuit.
        memory: Megabytes for Lean.

    Returns:
        The seconds that Lean needed.

    Raises:
        LeanError: if a detector or an observable is random without noise, if the proof uses other axioms than those of Lean's
            logic, or if the theorem is about another circuit.
        Unsupported: if the circuit has instructions that the theorems do not cover.
    """
    folder, start = Path(folder), time.time()
    program = read_circuit(circuit)
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "circuit.stim").exists():
        (folder / "circuit.stim").write_text(circuit_text(circuit), encoding="utf8", newline="\n")
    proof = (
        "import LerProof.LoadQuantum\nset_option Elab.async false\nset_option maxHeartbeats 0\n"
        'circuit_quantum run "circuit.stim"\nshow_statement run "quantumstatement.txt"\n'
        'show_source run "quantumsource.txt"\n'
    )
    (folder / "QuantumProof.lean").write_text(proof, encoding="utf8", newline="\n")
    said = lean.compile_file(folder, "QuantumProof", memory=memory)
    found = next((m for x in said.messages if (m := re.search(r"for (\d+) qubits", x))), None)
    if found is None:
        raise lean.LeanError("Lean has not stated the theorem")
    n = found[1]
    claim = (
        "import QuantumProof\nopen DecoderProof LerProof\n\n"
        "/-- Each event `E d x` in circuit.stim has the probability that Born's rule gives. `run.source` is this circuit with all its\n"
        "gates and signs, and `run.circuit` is the one in the theorems about rates. `d` are the detectors, `x` the\n"
        "observables, and `o` the results of a run without noise, and there is one. -/\n"
        f"theorem {THEOREM} : (∃ o, run.source.Possible {n} o) ∧\n"
        f"    ∀ o, run.source.Possible {n} o → ∀ E : Nat → Nat → Bool,\n"
        f"      run.source.quantum {n} o E = run.circuit.expect fun d x => if E d x then 1 else 0 := run.quantum\n\n"
        f"#print axioms {THEOREM}\n"
    )
    (folder / "QuantumClaim.lean").write_text(claim, encoding="utf8", newline="\n")
    messages = lean.compile_file(folder, "QuantumClaim", memory=memory).messages
    if extra := lean.axioms_of(messages, THEOREM) - lean.AXIOMS:
        raise lean.LeanError(f"the proof uses other axioms: {sorted(extra)}")
    if wrong := lean.differences(folder / "quantumstatement.txt", program, None):
        raise lean.LeanError("the theorem is about another circuit: " + "; ".join(wrong[:3]))
    if wrong := _differences(folder / "quantumsource.txt", circuit):
        raise lean.LeanError("the theorem is about another circuit: " + "; ".join(wrong[:3]))
    return time.time() - start


__all__ = ["THEOREM", "prove", "source_lines"]
