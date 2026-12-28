"""The rates in theorems about a circuit are the probabilities that Born's rule gives.

The theorems about rates carry each fault through the gates as a Pauli frame (``LerProof/Circuit.lean``). For one circuit,
:func:`prove` lets Lean prove that this is the same number as the one from the state vectors of the circuit (``LerProof/Born.lean``)::

    ∀ o, circuit.Possible n o → ∀ E, circuit.quantum n o E = circuit.expect fun d x => if E d x then 1 else 0

``E d x`` is any event about the detectors ``d`` and the observables ``x``, such as ``D d ≠ x`` for a decoder ``D``, and ``o`` are the
results of a run without noise. The theorem holds if every such run gives the same detectors and observables, and the
kernel decides this with one pass through the circuit.

Not proved: that ``circuit`` is what the text of the file means. The reader leaves out Pauli gates and signs, because they change no
difference between two runs, and it writes other gates with H, S, CX and CZ, up to such a Pauli gate.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import stim

from . import lean
from .model import circuit_text, read_circuit

THEOREM = "quantum"
"""The name of the theorem in ``QuantumClaim.lean``."""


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
        "import LerProof.LoadQuantum\nimport LerProof.Show\nset_option Elab.async false\nset_option maxHeartbeats 0\n"
        'circuit_quantum run "circuit.stim"\nshow_statement run "quantumstatement.txt"\n'
    )
    (folder / "QuantumProof.lean").write_text(proof, encoding="utf8", newline="\n")
    said = lean.compile_file(folder, "QuantumProof", memory=memory)
    found = next((m for x in said.messages if (m := re.search(r"for (\d+) qubits", x))), None)
    if found is None:
        raise lean.LeanError("Lean has not stated the theorem")
    n = found[1]
    claim = (
        "import QuantumProof\nopen DecoderProof LerProof\n\n"
        "/-- Each event `E d x` in circuit.stim has the probability that Born's rule gives. `d` are the detectors, `x` the\n"
        "observables, and `o` the results of a run without noise, and there is one. -/\n"
        f"theorem {THEOREM} : (∃ o, run.circuit.Possible {n} o) ∧\n"
        f"    ∀ o, run.circuit.Possible {n} o → ∀ E : Nat → Nat → Bool,\n"
        f"      run.circuit.quantum {n} o E = run.circuit.expect fun d x => if E d x then 1 else 0 := run.quantum\n\n"
        f"#print axioms {THEOREM}\n"
    )
    (folder / "QuantumClaim.lean").write_text(claim, encoding="utf8", newline="\n")
    messages = lean.compile_file(folder, "QuantumClaim", memory=memory).messages
    if extra := lean.axioms_of(messages, THEOREM) - lean.AXIOMS:
        raise lean.LeanError(f"the proof uses other axioms: {sorted(extra)}")
    if wrong := lean.differences(folder / "quantumstatement.txt", program, None):
        raise lean.LeanError("the theorem is about another circuit: " + "; ".join(wrong[:3]))
    return time.time() - start


__all__ = ["THEOREM", "prove"]
