"""A normal form of Stim circuits: one operation per line.

It is for a circuit that a person wants to read line by line, or to remove the noise from a text.
:class:`~scalerqec.Clifford.clifford.CliffordCircuit`, :mod:`scalerqec.qepg` and
:mod:`scalerqec.sampling` read every spelling of a circuit and do not need it.
"""

from __future__ import annotations

import stim

from ..sampling import circuit_text, clifford_circuit

# The targets of these belong together. All other instructions act on one target (or pair, or Pauli
# product) after the other.
_WHOLE = {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "TICK", "E", "ELSE_CORRELATED_ERROR"}


def rewrite_stim_code(code: str | stim.Circuit, *, keep_noise: bool = False) -> str:
    """Write a Stim circuit with one operation per line.

    REPEAT blocks are unrolled, gates have Stim's canonical names (``CX`` for ``CNOT``, ``S`` for
    ``SQRT_Z``), and an instruction with many targets becomes one line for each target, pair of
    targets or Pauli product. No gate is replaced by others. Comments, tags and blank lines are
    dropped.

    Args:
        code: The text of a circuit, or a ``stim.Circuit``.
        keep_noise: If ``False``, noise channels and the noise of measurements are removed. (A
            herald becomes a measurement result that is always 0, so that ``rec[-k]`` keeps its
            meaning.)

    Returns:
        The text of the circuit.
    """
    circuit = clifford_circuit(code, "rewrite_stim_code").flattened().without_tags()
    lines: list[str] = []
    for line in circuit_text(circuit if keep_noise else circuit.without_noise()).splitlines():
        end = line.index(")") + 1 if "(" in line else len(line.split()[0])
        head, targets = line[:end], line[end:].split()
        name = head.split("(")[0]
        size = (
            len(targets) if name in _WHOLE else 2 if stim.gate_data(name).is_two_qubit_gate else 1
        )
        lines += (
            [" ".join([head, *targets[i : i + size]]) for i in range(0, len(targets), size)]
            if size
            else [head]
        )
    return "\n".join(lines)


class stimparser:
    """The function :func:`rewrite_stim_code` as a method."""

    def rewrite_stim_code(self, code: str | stim.Circuit, *, keep_noise: bool = False) -> str:
        """Rewrite a circuit line by line, see the function."""
        return rewrite_stim_code(code, keep_noise=keep_noise)
