"""Labels for noise sources: which part of the syndrome extraction does a fault belong to?

Every noise source of a :class:`~scalerqec.Clifford.clifford.CliffordCircuit` gets one of the
four error types of QStab. The label follows from the position of the source alone. A
*coupling* is a two-qubit gate between a data qubit and an ancilla. It is *ahead* of a
source if the qubit takes part in it later, before its next measurement or reset.

=====================  ==========  =====================================================
label                  qubit       rule
=====================  ==========  =====================================================
``data_qubit_error``   data        no coupling ahead, or before the first coupling of the
                                   circuit, or after the last measurement of an ancilla
``ghost_error``        data        all others: the checks that are ahead, in this round or
                                   a later one, see the error, and it stays on the qubit
``hook_error``         ancilla     a coupling ahead: the error can spread to data qubits
``measurement_error``  ancilla     no coupling ahead, or a flip of the outcome
=====================  ==========  =====================================================

The two sources of a two-qubit channel are labelled one by one. ``qepg.auto_label`` applies
the same rules to the circuits of the C++ core. It also knows parity measurements (MPP, MZZ
...) of data qubits and ancillas together, which are refused here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import stim

from ..Clifford.clifford import (
    CliffordCircuit,
    Measurement,
    RecordFlip,
    Reset,
    TwoQGate,
    pauliNoise,
)
from ..Clifford.noiselabel import NoiseLabelMap

if TYPE_CHECKING:
    from .qeccircuit import StabCode

TYPE0 = "data_qubit_error"
TYPE1 = "ghost_error"
TYPE2 = "hook_error"
TYPE3 = "measurement_error"

TAG_DATA = "data_qubit"
TAG_ANCILLA = "ancilla_qubit"


def auto_label_from_circuit(circuit: CliffordCircuit, num_data_qubits: int) -> NoiseLabelMap:
    """Label every noise source of a circuit.

    Args:
        circuit: The circuit, with its noise sources.
        num_data_qubits: The qubits ``0 ... num_data_qubits - 1`` are data qubits, all others
            are ancillas.

    Returns:
        A label and the tag ``data_qubit`` or ``ancilla_qubit`` for every source. The context
        names the last two-qubit gate on the qubit since its last measurement or reset, if
        there is one: ``gate``, ``control``, ``target``.

    Raises:
        ValueError: If the circuit measures a parity of data qubits and ancillas. A
            :class:`~scalerqec.Clifford.clifford.CliffordCircuit` replaces such a measurement
            by gates, which are no couplings.
    """
    if _measures_both(circuit.stimcircuit, num_data_qubits):
        raise ValueError(
            "The circuit measures a parity of data qubits and ancillas. Use qepg.auto_label, "
            "which knows such measurements."
        )
    gates = circuit.gatelists

    def is_data(qubit: int) -> bool:
        return qubit < num_data_qubits

    def is_coupling(gate: object) -> bool:
        if not isinstance(gate, TwoQGate):
            return False
        return is_data(gate.control) != is_data(gate.target)

    def reads_ancilla(gate: object) -> bool:
        return isinstance(gate, Measurement) and not is_data(gate.qubitindex)

    first = next((i for i, gate in enumerate(gates) if is_coupling(gate)), len(gates))
    readout_ahead = not any(map(reads_ancilla, gates))  # without readout: until the end
    coupling_ahead: set[int] = set()
    labels: dict[int, str] = {}
    for i in range(len(gates) - 1, -1, -1):
        gate = gates[i]
        readout_ahead |= reads_ancilla(gate)
        if is_coupling(gate):
            coupling_ahead |= {gate.control, gate.target}
        elif isinstance(gate, (Measurement, Reset)):
            coupling_ahead.discard(gate.qubitindex)
        elif isinstance(gate, pauliNoise):
            qubit = gate._qubitindex
            ahead = qubit in coupling_ahead and not isinstance(gate, RecordFlip)
            if is_data(qubit):
                label = TYPE1 if ahead and readout_ahead and i > first else TYPE0
            else:
                label = TYPE2 if ahead else TYPE3
            labels[gate._noiseindex] = label

    label_map = NoiseLabelMap()
    last_gate: dict[int, TwoQGate] = {}
    for gate in gates:
        if isinstance(gate, TwoQGate):
            last_gate[gate.control] = last_gate[gate.target] = gate
        elif isinstance(gate, pauliNoise):
            qubit, context = gate._qubitindex, {}
            if qubit in last_gate:
                two = last_gate[qubit]
                context = {
                    "gate": two.name,
                    "control": two.control,
                    "target": two.target,
                }
            label_map.add(
                gate._noiseindex,
                labels[gate._noiseindex],
                qubit=qubit,
                tags={TAG_DATA if is_data(qubit) else TAG_ANCILLA},
                context=context,
            )
        elif isinstance(gate, (Measurement, Reset)):
            last_gate.pop(gate.qubitindex, None)
    return label_map


def _measures_both(circuit: stim.Circuit, num_data_qubits: int) -> bool:
    """Whether one parity measurement of the circuit acts on data qubits and on ancillas."""
    for step in circuit:
        if isinstance(step, stim.CircuitRepeatBlock):
            if _measures_both(step.body_copy(), num_data_qubits):
                return True
        elif step.name in ("MPP", "MXX", "MYY", "MZZ"):
            for group in step.target_groups():
                if len({q.value < num_data_qubits for q in group if not q.is_combiner}) == 2:
                    return True
    return False


def auto_label_from_stabcode(code: StabCode) -> NoiseLabelMap:
    """Label the noise sources of ``code.circuit`` and say to which check they belong.

    The context of a source has in addition

    * ``round``: the number of rounds that are complete at this point. The readout of the
      data qubits after the last round has ``code.rounds``;
    * ``stabilizer_index`` and ``stabilizer``: for a source on an ancilla its check, for a
      source on a data qubit the check of the gate in the context, if there is one.

    Raises:
        ValueError: If the code is not compiled, if its circuit has no form for the old core
            (``code.legacy_backend_error`` says why), or if it uses the Knill scheme, which
            moves the data to other qubits in every round.
    """
    from .extraction import ancilla_blocks

    if not code.is_circuit_compiled():
        raise ValueError("Compile the code first: code.construct_circuit().")
    if code.scheme.name == "KNILL":
        raise ValueError(
            "The Knill scheme moves the data to other qubits in every round. These labels "
            "need fixed data qubits and ancillas."
        )
    if code.circuit is None:
        raise ValueError(f"There is no circuit to label: {code.legacy_backend_error}")
    label_map = auto_label_from_circuit(code.circuit, code.n)
    check = {a: s for s, block in enumerate(ancilla_blocks(code)) for a in block}
    measured = 0  # every ancilla is measured once per round
    for gate in code.circuit.gatelists:
        if isinstance(gate, Measurement):
            measured += 1
        elif isinstance(gate, pauliNoise):
            entry = label_map.get_entry(gate._noiseindex)
            assert entry is not None  # every noise source has a label
            record = gate._measureindex if isinstance(gate, RecordFlip) else measured
            entry.context["round"] = min(record // len(check), code.rounds)
            nearby = (
                entry.qubit,
                entry.context.get("control"),
                entry.context.get("target"),
            )
            for ancilla in nearby:
                if ancilla in check:
                    entry.context["stabilizer_index"] = check[ancilla]
                    entry.context["stabilizer"] = code.stabilizers[check[ancilla]]
                    break
    return label_map
