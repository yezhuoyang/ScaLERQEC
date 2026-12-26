"""From a compiled :class:`~scalerqec.QEC.qeccircuit.StabCode` to a Qiskit circuit."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from qiskit import QuantumCircuit

    from .qeccircuit import StabCode

# The gates that the compiler of StabCode emits. In Qiskit they are methods h, s, cx, ...
_GATES = ("H", "S", "CX", "CY", "CZ")


class qiskitIRCompiler:
    """Translates the circuit of a StabCode for Qiskit. ``StabCode.to_qiskit`` calls it."""

    def compile_IR_to_qiskit(self, code: StabCode) -> QuantumCircuit:
        """The noiseless memory circuit of a code, with named registers.

        ``data`` holds the ``n`` data qubits and ``anc`` all others, so that they can get
        separate layouts. Bit ``i`` of the register ``c`` is measurement ``i`` of
        ``code.stimcirc``. Every TICK becomes a barrier, which keeps the time steps.

        The attributes ``_scalerqec_detectors`` and ``_scalerqec_observables`` of the result
        are lists of ``{"name": "d0", "clbits": [...]}``. The bits of a detector have parity
        0 if there is no fault; the parity of an observable is the logical outcome.

        Raises:
            ImportError: If Qiskit is not installed.
            RuntimeError: If the code is not compiled.
        """
        compiled = code.stimcirc
        if compiled is None:
            raise RuntimeError("Compile the code first: code.construct_circuit().")
        try:
            from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
        except ImportError as error:
            raise ImportError(
                "This needs the package qiskit: pip install scalerqec[qiskit]"
            ) from error

        circuit = compiled.without_noise().flattened()
        data = QuantumRegister(code.n, name="data")
        anc = QuantumRegister(circuit.num_qubits - code.n, name="anc")
        c = ClassicalRegister(circuit.num_measurements, name="c")
        result, measured = QuantumCircuit(data, anc, c), 0
        qubits = [*data, *anc]
        detectors: list[dict[str, Any]] = []
        observables: list[dict[str, Any]] = []
        for op in circuit:
            name, targets = op.name, [t.value for t in op.targets_copy()]
            if name == "TICK":
                result.barrier()
            elif name == "DETECTOR":
                bits = [measured + t for t in targets]
                detectors.append({"name": f"d{len(detectors)}", "clbits": bits})
            elif name == "OBSERVABLE_INCLUDE":
                bits = [measured + t for t in targets]
                observables.append({"name": f"o{int(op.gate_args_copy()[0])}", "clbits": bits})
            elif name in _GATES:
                for group in op.target_groups():
                    getattr(result, name.lower())(*(qubits[t.value] for t in group))
            elif name in ("R", "RX", "M", "MX", "MR"):
                for q in targets:
                    if name == "MX":
                        result.h(qubits[q])
                    if name[0] == "M":
                        result.measure(qubits[q], c[measured])
                        measured += 1
                    if name[-1] == "R" or name == "RX":
                        result.reset(qubits[q])
                    if name[-1] == "X":
                        result.h(qubits[q])
            elif name != "QUBIT_COORDS":
                raise ValueError(f"No Qiskit form for '{op}'.")
        result._scalerqec_detectors = detectors
        result._scalerqec_observables = observables
        return result
