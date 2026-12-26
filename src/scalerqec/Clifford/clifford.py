"""Clifford circuit as a list of simple gates, noise sources, measurements and resets.

A circuit is built gate by gate, or read from Stim's language. All Clifford gates and
measurements of Stim are accepted; those that are not in the lists below are
decomposed into these. The circuit keeps a parallel ``stim.Circuit``.

- ``oneQGate_`` / ``oneQGateindices``: names and numbers of the one-qubit gates H, P (Stim's S), X,
  Y, Z.
- ``twoQGate_`` / ``twoQGateindices``: names and numbers of the two-qubit gates CNOT, CZ.
- ``pauliNoise_`` / ``pauliNoiseindices``: names and numbers of the errors I, X, Y, Z.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import stim

from ..sampling import clifford_circuit


def _parity_indices(indices: Iterable[int]) -> list[int]:
    """The indices that occur an odd number of times, sorted: a result that is named twice cancels."""
    support: set[int] = set()
    for index in indices:
        support ^= {index}
    return sorted(support)


oneQGate_ = ["H", "P", "X", "Y", "Z"]
oneQGateindices = {"H": 0, "P": 1, "X": 2, "Y": 3, "Z": 4}


twoQGate_ = ["CNOT", "CZ"]
twoQGateindices = {"CNOT": 0, "CZ": 1}

pauliNoise_ = ["I", "X", "Y", "Z"]
pauliNoiseindices = {"I": 0, "X": 1, "Y": 2, "Z": 3}


class SingleQGate:
    """A single-qubit Clifford gate operation.

    Represents one of {H, P, X, Y, Z} applied to a specific qubit.

    Args:
        gateindex: Index into ``oneQGate_`` identifying the gate type
            (0=H, 1=P, 2=X, 3=Y, 4=Z).
        qubitindex: The qubit this gate acts on.

    Attributes:
        name (str): Human-readable gate name (e.g. ``"H"``).
        qubitindex (int): Target qubit index.
    """

    def __init__(self, gateindex: int, qubitindex: int):
        self._name = oneQGate_[gateindex]
        self._qubitindex = qubitindex

    @property
    def qubitindex(self) -> int:
        return self._qubitindex

    @property
    def name(self) -> str:
        return self._name

    def __str__(self) -> str:
        return self._name + "[" + str(self._qubitindex) + "]"


class TwoQGate:
    """A two-qubit gate operation (CNOT or CZ).

    Args:
        gateindex: Index into ``twoQGate_`` identifying the gate type
            (0=CNOT, 1=CZ).
        control: The control qubit index.
        target: The target qubit index.

    Attributes:
        name (str): Gate name (``"CNOT"`` or ``"CZ"``).
        control (int): Control qubit index.
        target (int): Target qubit index.
    """

    def __init__(self, gateindex: int, control: int, target: int):
        self._name = twoQGate_[gateindex]
        self._control = control
        self._target = target

    @property
    def control(self) -> int:
        return self._control

    @property
    def target(self) -> int:
        return self._target

    @property
    def name(self) -> str:
        return self._name

    def __str__(self):
        return self._name + "[" + str(self._control) + "," + str(self._target) + "]"


class pauliNoise:
    """A Pauli noise channel acting on a single qubit.

    Each noise instance represents a potential error location in the circuit.
    The actual error type (I, X, Y, or Z) is controlled by :attr:`noisetype`
    and can be set after construction.

    Args:
        noiseindex: A unique integer identifier for this noise source, used
            to index into the error propagation matrix.
        qubitindex: The qubit this noise channel acts on.

    Attributes:
        noisetype (int): The Pauli error type applied at this location.
            0=I (no error), 1=X, 2=Y, 3=Z. Defaults to 0.
    """

    def __init__(self, noiseindex: int, qubitindex: int):
        self._name = "n" + str(noiseindex)
        self._noiseindex: int = noiseindex
        self._qubitindex: int = qubitindex
        self._noisetype: int = 0

    @property
    def noisetype(self) -> int:
        return self._noisetype

    @noisetype.setter
    def noisetype(self, noisetype: int):
        self._noisetype = noisetype

    def __str__(self) -> str:
        return (
            self._name
            + "("
            + pauliNoise_[self._noisetype]
            + ")"
            + "["
            + str(self._qubitindex)
            + "]"
        )


class RecordFlip(pauliNoise):
    """A flip of one measurement result, such as the noise of ``M(0.01) 0``.

    The qubit itself is not changed. It counts as an X error (noise type 1); Y and Z errors
    have no meaning here.

    Args:
        noiseindex: The number of this noise source.
        qubitindex: The measured qubit.
        measureindex: The number of the result that is flipped.
    """

    def __init__(self, noiseindex: int, qubitindex: int, measureindex: int):
        super().__init__(noiseindex, qubitindex)
        self._measureindex = measureindex


class Measurement:
    """A Z-basis measurement operation on a single qubit.

    Args:
        measureindex: A sequential integer identifier for this measurement,
            used to reference it in detector parity groups and the observable.
        qubitindex: The qubit being measured.

    Attributes:
        qubitindex (int): The measured qubit index.
    """

    def __init__(self, measureindex: int, qubitindex: int):
        self._name = "M" + str(measureindex)
        self._qubitindex = qubitindex
        self._measureindex = measureindex

    @property
    def qubitindex(self) -> int:
        return self._qubitindex

    def __str__(self) -> str:
        return self._name + "[" + str(self._qubitindex) + "]"


class Reset:
    """A qubit reset operation that projects the qubit to the ``|0>`` state.

    A reset clears any accumulated error propagation on the qubit, since
    the qubit state is discarded and re-initialized.

    Args:
        qubitindex: The qubit being reset.

    Attributes:
        qubitindex (int): The reset qubit index.
    """

    def __init__(self, qubitindex: int):
        self._name = "R"
        self._qubitindex = qubitindex

    @property
    def qubitindex(self) -> int:
        return self._qubitindex

    def __str__(self) -> str:
        return self._name + "[" + str(self._qubitindex) + "]"


class CliffordCircuit:
    """A Clifford quantum circuit with noise, measurements, and syndrome extraction.

    This is the central circuit representation used throughout ScaLERQEC. It
    maintains an ordered list of gate operations (including noise channels) and
    tracks detector parity groups and observables needed for error analysis.

    A parallel ``stim.Circuit`` is built incrementally as gates are added, so
    the circuit can also be used directly with the STIM simulator.

    Args:
        qubit_num: The number of qubits in the circuit. This may be updated
            automatically when compiling from a STIM string.

    Attributes:
        gatelists (list): Ordered list of circuit operations
            (:class:`SingleQGate`, :class:`TwoQGate`, :class:`pauliNoise`,
            :class:`Measurement`, or :class:`Reset`).
        qubitnum (int): Number of qubits.
        totalnoise (int): Total number of noise sources inserted.
        totalMeas (int): Total number of measurements.
        error_rate (float): Physical error rate used for depolarizing noise
            channels injected by :meth:`add_depolarize`.
        parityMatchGroup (list[list[int]]): Detector definitions. Each inner
            list contains measurement indices whose parity should be constant
            in the absence of errors.
        observable (list[int]): Measurement indices whose parity defines the
            logical observable. There is only one.
        stimcircuit (stim.Circuit): The equivalent STIM circuit, built in
            parallel as gates are added.
        stim_str (str | None): The raw STIM string if the circuit was compiled
            from one, otherwise ``None``.
    """

    def __init__(self, qubit_num: int):
        self._qubit_num: int = qubit_num
        self._totalnoise: int = 0
        self._totalMeas: int = 0
        self._gatelists: list[SingleQGate | TwoQGate | pauliNoise | Measurement | Reset] = []
        self._error_rate: float = 0
        self._index_to_noise: dict[int, pauliNoise] = {}
        self._index_to_measurement: dict[int, Measurement] = {}

        self._shownoise: bool = False
        # Store the repeat match group
        # For example, if we require M0=M1, M2=M3, then the match group is [[0,1],[2,3]]
        self._parityMatchGroup: list[list[int]] = []
        self._observable: list[int] = []

        self._measIdx_to_parityIdx: dict[int, list[int]] = {}

        self._stim_str: str | None = None
        self._stimcircuit: stim.Circuit = stim.Circuit()

    @property
    def gatelists(self) -> list:
        return self._gatelists

    @property
    def qubitnum(self) -> int:
        return self._qubit_num

    @qubitnum.setter
    def qubitnum(self, qubit_num: int):
        self._qubit_num = qubit_num

    def get_measIdx_to_parityIdx(self, measIdx: int) -> list[int]:
        """Return the detector indices that include a given measurement.

        Args:
            measIdx: The measurement index to look up.

        Returns:
            A list of detector (parity group) indices that reference this
            measurement.
        """
        return self._measIdx_to_parityIdx[measIdx]

    @property
    def stim_str(self) -> str | None:
        return self._stim_str

    @stim_str.setter
    def stim_str(self, stim_str: str):
        self._stim_str = stim_str

    @property
    def error_rate(self) -> float:
        return self._error_rate

    @error_rate.setter
    def error_rate(self, error_rate: float):
        self._error_rate = error_rate

    @property
    def stimcircuit(self):
        return self._stimcircuit

    @stimcircuit.setter
    def stimcircuit(self, stim_circuit):
        if isinstance(stim_circuit, str):
            self._stim_str = stim_circuit
            self._stimcircuit = clifford_circuit(stim_circuit, "CliffordCircuit")
        elif isinstance(stim_circuit, stim.Circuit):
            self._stimcircuit = stim_circuit
            self._stim_str = str(stim_circuit)

    @property
    def observable(self):
        return self._observable

    @observable.setter
    def observable(self, observablemeasurements):
        self._observable = observablemeasurements

    @property
    def parityMatchGroup(self):
        return self._parityMatchGroup

    @parityMatchGroup.setter
    def parityMatchGroup(self, parityMatchGroup):
        self._parityMatchGroup = parityMatchGroup

    @property
    def qubit_num(self):
        return self._qubit_num

    @property
    def totalnoise(self):
        return self._totalnoise

    @property
    def totalMeas(self):
        return self._totalMeas

    def read_circuit_from_file(self, filename: str) -> None:
        """Read gates from a plain-text file, one per line, and append them to this circuit.

        The gates are ``cnot`` and ``CZ`` with two qubits; ``H``, ``P``, ``X``, ``Y``, ``Z``, ``M``
        (measurement) and ``R`` (reset) with one. ``NumberOfQubit`` sets the number of qubits.

        Example file::

            NumberOfQubit 6
            cnot 1 2
            H 0
            M 0
            R 0

        Args:
            filename: Path to the circuit description file.

        Raises:
            ValueError: If a line is something else; it has the number of the line.
        """
        gates: dict[str, Callable[..., None]] = {
            "cnot": self.add_cnot,
            "CZ": self.add_cz,
            "H": self.add_hadamard,
            "P": self.add_phase,
            "X": self.add_paulix,
            "Y": self.add_pauliy,
            "Z": self.add_pauliz,
            "M": self.add_measurement,
            "R": self.add_reset,
        }
        with open(filename) as file:
            for number, line in enumerate(file, 1):
                if not line.strip():
                    continue
                name, *qubits = line.split()
                if name not in gates and name != "NumberOfQubit":
                    raise ValueError(f"line {number}: unknown gate {name}")
                if len(qubits) != (2 if name in ("cnot", "CZ") else 1) or not all(
                    q.isdecimal() for q in qubits
                ):
                    raise ValueError(f"line {number}: wrong operands in '{line.strip()}'")
                if name == "NumberOfQubit":
                    self._qubit_num = int(qubits[0])
                else:
                    gates[name](*map(int, qubits))

    def compile_from_stim_circuit_str(self, stim_str: str) -> None:
        """Read a circuit **without noise** in Stim's language, and place noise sources in it.

        There is one noise source before every qubit of every gate and of every measurement; resets
        have none. (The same rule as in :mod:`scalerqec.qepg` and
        :class:`~scalerqec.QEC.noisemodel.SIDNoiseModel`.) A gate that is decomposed has the noise
        sources of the gate as written, not of its parts. :attr:`stimcircuit` is the circuit that
        was read, without noise.

        Args:
            stim_str: The text of the circuit.
                :func:`~scalerqec.Clifford.stimparser.rewrite_stim_code` removes noise from a text.

        Raises:
            ValueError: If the circuit has noise, more than one logical observable, or an
                instruction that this class cannot represent (Paulis controlled by measurement
                results, ``MPAD``, Pauli operators in an observable).
        """
        self._read(stim_str, noisy=False)

    def compile_from_noisy_stim_circuit_str(self, stim_str: str) -> None:
        """Read a circuit with the noise that it contains.

        The noise sources are the targets of the noise instructions in the order of the circuit: a
        qubit of a Pauli channel or a factor of a correlated error is a :class:`pauliNoise`, and a
        target of a noisy measurement ``M(p)`` is a :class:`RecordFlip` after the measurement. Their
        probabilities are only in :attr:`stimcircuit`, which is the circuit that was read.

        Args:
            stim_str: The text of the circuit.

        Raises:
            ValueError: As for :meth:`compile_from_stim_circuit_str`; heralded noise cannot be
                represented either.
        """
        self._read(stim_str, noisy=True)

    def _read(self, text: str, noisy: bool) -> None:
        circuit = clifford_circuit(text, "CliffordCircuit")
        # so that a refused circuit does not leave half a circuit in self
        fresh = CliffordCircuit(circuit.num_qubits)
        observables: dict[int, list[int]] = {}
        for instruction in circuit.flattened():
            name = instruction.name
            if name == "DETECTOR":
                fresh._parityMatchGroup.append(fresh._records(instruction))
            elif name == "OBSERVABLE_INCLUDE":
                index = int(instruction.gate_args_copy()[0])
                observables[index] = observables.get(index, []) + fresh._records(instruction)
            elif name not in ("TICK", "QUBIT_COORDS", "I_ERROR", "II_ERROR"):
                fresh._read_operation(instruction, noisy)
        if len(observables) > 1:
            raise ValueError(
                "CliffordCircuit has one logical observable, but the circuit has "
                f"{len(observables)} "
                f"({', '.join(map(str, sorted(observables)))}); scalerqec.sampling and "
                "scalerqec.rare take any number"
            )
        for records in observables.values():
            fresh._observable = _parity_indices(records)
        fresh._index_detectors()
        fresh._stimcircuit, fresh._stim_str = circuit, text
        fresh._error_rate, fresh._shownoise = self._error_rate, self._shownoise
        self.__dict__.update(fresh.__dict__)

    def _records(self, instruction: stim.CircuitInstruction) -> list[int]:
        targets = instruction.targets_copy()
        if not all(t.is_measurement_record_target for t in targets):
            raise ValueError(
                f"CliffordCircuit cannot represent '{instruction}': it needs targets like rec[-1]"
            )
        if not all(-self._totalMeas <= t.value < 0 for t in targets):
            raise ValueError(
                f"'{instruction}' refers to a result that does not exist: there are "
                f"{self._totalMeas} so far"
            )
        return _parity_indices(self._totalMeas + t.value for t in targets)

    def _read_operation(self, instruction: stim.CircuitInstruction, noisy: bool) -> None:
        name, args, kind = (
            instruction.name,
            instruction.gate_args_copy(),
            stim.gate_data(instruction.name),
        )
        if (
            name == "MPAD"
            or name.startswith("HERALDED")
            or any(
                t.is_measurement_record_target or t.is_sweep_bit_target
                for t in instruction.targets_copy()
            )
        ):
            raise ValueError(f"CliffordCircuit cannot represent '{instruction}'")
        if args and not noisy:
            raise ValueError(
                f"the circuit has noise ('{instruction}'): compile_from_noisy_stim_circuit_str "
                "keeps it, "
                "rewrite_stim_code removes it"
            )
        for group in instruction.target_groups():
            targets = [t for t in group if not t.is_combiner]
            qubits = [t.value for t in targets]
            channel = args and not kind.produces_measurements
            if channel or not noisy and (kind.is_unitary or kind.produces_measurements):
                for qubit in qubits:
                    self._track_noise_location(qubit)
            if channel:
                continue
            if name in _GATES:
                _GATES[name](self, *qubits)
            else:  # signs change no error, so the parts do not need the '!' of the targets
                part = stim.Circuit()
                paulis = [
                    stim.target_pauli(t.value, t.pauli_type) for t in targets if t.pauli_type != "I"
                ]
                part.append(name, stim.target_combined_paulis(paulis) if paulis else qubits)
                for step in part.decomposed():
                    if step.name not in _GATES:  # MPP X0*X0 measures nothing
                        raise ValueError(f"CliffordCircuit cannot represent '{instruction}'")
                    for pair in step.target_groups():
                        _GATES[step.name](self, *(t.value for t in pair))
            if args:
                self._append_noise(RecordFlip(self._totalnoise, qubits[0], self._totalMeas - 1))

    def _append_noise(self, noise: pauliNoise) -> None:
        self._gatelists.append(noise)
        self._index_to_noise[self._totalnoise] = noise
        self._totalnoise += 1

    def _append_measurement(self, qubit: int) -> None:
        measurement = Measurement(self._totalMeas, qubit)
        self._gatelists.append(measurement)
        self._index_to_measurement[self._totalMeas] = measurement
        self._measIdx_to_parityIdx[self._totalMeas] = []
        self._totalMeas += 1

    def _index_detectors(self) -> None:
        for detector, group in enumerate(self._parityMatchGroup):
            for k in _parity_indices(group):
                self._measIdx_to_parityIdx[k].append(detector)

    def set_noise_type(self, noiseindex: int, noisetype: int) -> None:
        """Set the Pauli error type for a specific noise source.

        Args:
            noiseindex: The noise source index to modify.
            noisetype: The Pauli type to assign (0=I, 1=X, 2=Y, 3=Z).
        """
        self._index_to_noise[noiseindex].noisetype = noisetype

    def reset_noise_type(self) -> None:
        """Reset all noise sources to identity (no error)."""
        for i in range(self._totalnoise):
            self._index_to_noise[i].noisetype = 0

    def show_all_noise(self) -> None:
        """Print all noise sources and their current error types to stdout."""
        for i in range(self._totalnoise):
            print(self._index_to_noise[i])

    def get_noise_context(self, noise_index: int) -> dict:
        """Return contextual info about a noise source.

        Looks at the gate list entry immediately after the noise source
        to determine what gate the noise precedes.

        Args:
            noise_index: Index of the noise source.

        Returns:
            A dict with keys ``qubit``, ``following_gate``, and
            ``following_gate_type``.
        """
        noise = self._index_to_noise.get(noise_index)
        if noise is None:
            return {}

        # Find position of this noise in gate list
        result: dict[str, Any] = {"qubit": noise._qubitindex}
        for i, gate in enumerate(self._gatelists):
            if isinstance(gate, pauliNoise) and gate._noiseindex == noise_index:
                # Look at the next non-noise gate
                for j in range(i + 1, len(self._gatelists)):
                    next_gate = self._gatelists[j]
                    if not isinstance(next_gate, pauliNoise):
                        result["following_gate"] = str(next_gate)
                        result["following_gate_type"] = type(next_gate).__name__
                        break
                break

        return result

    def add_xflip_noise(self, qubit: int) -> None:
        """Add an X-flip noise channel on a qubit.

        Appends an ``X_ERROR`` instruction to the STIM circuit and a
        :class:`pauliNoise` entry to the gate list.

        Args:
            qubit: The qubit to apply the noise channel to.
        """
        self._stimcircuit.append("X_ERROR", [qubit], self._error_rate)
        self._append_noise(pauliNoise(self._totalnoise, qubit))

    def _track_noise_location(self, qubit: int) -> None:
        """Register a noise location without emitting to the stim circuit.

        Records a :class:`pauliNoise` entry in the gate list so that
        QEPG and weight-stratified sampling know about this noise site,
        but does **not** append any noise instruction to the internal
        ``stim.Circuit``.  The stim circuit remains noiseless; noise
        must be injected separately via a :class:`NoiseModel`.

        Args:
            qubit: The qubit where a noise channel could act.
        """
        self._append_noise(pauliNoise(self._totalnoise, qubit))

    def add_depolarize(self, qubit: int) -> None:
        """Add a single-qubit depolarizing noise channel.

        Appends a ``DEPOLARIZE1`` instruction to the STIM circuit and a
        :class:`pauliNoise` entry to the gate list. The depolarizing
        probability is taken from :attr:`error_rate`.

        .. deprecated::
            This method bakes noise into the circuit during compilation.
            Prefer compiling a noiseless circuit and injecting noise
            afterwards via :class:`~scalerqec.QEC.noisemodel.SIDNoiseModel`.

        Args:
            qubit: The qubit to apply the depolarizing channel to.
        """
        self._stimcircuit.append("DEPOLARIZE1", [qubit], self._error_rate)
        self._append_noise(pauliNoise(self._totalnoise, qubit))

    def add_cnot(self, control: int, target: int) -> None:
        """Add a CNOT (controlled-X) gate.

        Args:
            control: The control qubit index.
            target: The target qubit index.
        """
        self._gatelists.append(TwoQGate(twoQGateindices["CNOT"], control, target))
        self._stimcircuit.append("CNOT", [control, target])

    def add_hadamard(self, qubit: int) -> None:
        """Add a Hadamard gate.

        Args:
            qubit: The qubit to apply H to.
        """
        self._gatelists.append(SingleQGate(oneQGateindices["H"], qubit))
        self._stimcircuit.append("H", [qubit])

    def add_phase(self, qubit: int) -> None:
        """Add a phase (S) gate.

        Args:
            qubit: The qubit to apply S to.
        """
        self._gatelists.append(SingleQGate(oneQGateindices["P"], qubit))
        self._stimcircuit.append("S", [qubit])

    def add_cz(self, qubit1: int, qubit2: int) -> None:
        """Add a controlled-Z gate.

        Args:
            qubit1: The first qubit (control).
            qubit2: The second qubit (target).
        """
        self._gatelists.append(TwoQGate(twoQGateindices["CZ"], qubit1, qubit2))
        self._stimcircuit.append("CZ", [qubit1, qubit2])

    def add_paulix(self, qubit: int) -> None:
        """Add a Pauli X gate.

        Args:
            qubit: The qubit to apply X to.
        """
        self._gatelists.append(SingleQGate(oneQGateindices["X"], qubit))
        self._stimcircuit.append("X", [qubit])

    def add_pauliy(self, qubit: int) -> None:
        """Add a Pauli Y gate.

        Args:
            qubit: The qubit to apply Y to.
        """
        self._gatelists.append(SingleQGate(oneQGateindices["Y"], qubit))
        self._stimcircuit.append("Y", [qubit])

    def add_pauliz(self, qubit: int) -> None:
        """Add a Pauli Z gate.

        Args:
            qubit: The qubit to apply Z to.
        """
        self._gatelists.append(SingleQGate(oneQGateindices["Z"], qubit))
        self._stimcircuit.append("Z", [qubit])

    def add_measurement(self, qubit: int) -> None:
        """Add a Z-basis measurement on a qubit.

        Assigns a sequential measurement index and registers the measurement
        in the internal lookup tables.

        Args:
            qubit: The qubit to measure.
        """
        self._append_measurement(qubit)
        self._stimcircuit.append("M", [qubit])

    def compile_detector_and_observable(self) -> None:
        """Append the detectors and the observable to the STIM circuit.

        For circuits that were built gate by gate: call this once, after the last measurement and
        after setting :attr:`parityMatchGroup` and :attr:`observable`.
        """
        for group in self._parityMatchGroup:
            self._stimcircuit.append(
                "DETECTOR", [stim.target_rec(k - self._totalMeas) for k in group]
            )
        self._stimcircuit.append(
            "OBSERVABLE_INCLUDE",
            [stim.target_rec(k - self._totalMeas) for k in self._observable],
            0,
        )
        self._index_detectors()

    def add_reset(self, qubit: int) -> None:
        """Add a qubit reset (project to ``|0>``).

        Args:
            qubit: The qubit to reset.
        """
        self._gatelists.append(Reset(qubit))
        self._stimcircuit.append("R", [qubit])

    def setShowNoise(self, show: bool) -> None:
        """Control whether noise channels are included in string output.

        Args:
            show: If ``True``, noise channels appear in :meth:`__str__`
                and LaTeX output.
        """
        self._shownoise = show

    def __str__(self):
        str = ""
        for gate in self._gatelists:
            if isinstance(gate, pauliNoise) and not self._shownoise:
                continue
            str += gate.__str__() + "\n"
        return str

    def get_yquant_latex(self, noise_box: Callable[[pauliNoise], list[str]] | None = None) -> str:
        """The circuit as LaTeX code for the package ``yquant``, gates in their order.

        Args:
            noise_box: Returns the LaTeX lines for a noise source. The default draws a red box with
                the number of the noise source if :meth:`setShowNoise` was called with ``True``,
                else nothing.
        """

        def numbered(noise: pauliNoise) -> list[str]:
            if not self._shownoise:
                return []
            return ["[fill=red!80]", f"box {{$n_{{{noise._noiseindex}}}$}} {wire_of(noise)};"]

        lines = [
            "\\begin{yquant}",
            "",
            "% -- Qubits and classical bits --",
            f"qubit {{$\\ket{{q_{{\\idx}}}}$}} q[{self._qubit_num}];",
            f"cbit {{$c_{{\\idx}} = 0$}} c[{self._totalMeas}];",
            "",
            "% -- Circuit Operations --",
        ]
        for gate in self._gatelists:
            if isinstance(gate, pauliNoise):
                lines += (noise_box or numbered)(gate)
            elif isinstance(gate, TwoQGate):
                lines.append(
                    f"{'cnot' if gate._name == 'CNOT' else 'cz'} q[{gate._target}] | "
                    f"q[{gate._control}];"
                )
            elif isinstance(gate, SingleQGate):
                symbol = {"H": "h", "P": "box {$S$}", "X": "x", "Y": "y", "Z": "z"}[gate._name]
                lines.append(f"{symbol} q[{gate._qubitindex}];")
            elif isinstance(gate, Measurement):
                lines.append(f"measure q[{gate._qubitindex}];")
                lines.append(f"cnot c[{gate._measureindex}] | q[{gate._qubitindex}];")
                lines.append(f"discard q[{gate._qubitindex}];")
            elif isinstance(gate, Reset):
                lines.append(f"init {{$\\ket0$}} q[{gate._qubitindex}];")
        return "\n".join(lines + ["", "\\end{yquant}"])


def wire_of(noise: pauliNoise) -> str:
    """The wire of a noise source in :meth:`CliffordCircuit.get_yquant_latex`."""
    return (
        f"c[{noise._measureindex}]" if isinstance(noise, RecordFlip) else f"q[{noise._qubitindex}]"
    )


# The gates that the gate list has names for, by their names in Stim.
_GATES: dict[str, Callable[..., None]] = {
    "CX": lambda c, a, b: c._gatelists.append(TwoQGate(twoQGateindices["CNOT"], a, b)),
    "CZ": lambda c, a, b: c._gatelists.append(TwoQGate(twoQGateindices["CZ"], a, b)),
    "R": lambda c, q: c._gatelists.append(Reset(q)),
    "M": CliffordCircuit._append_measurement,
    **{
        stim_name: lambda c, q, i=oneQGateindices[name]: c._gatelists.append(SingleQGate(i, q))
        for stim_name, name in [("H", "H"), ("S", "P"), ("X", "X"), ("Y", "Y"), ("Z", "Z")]
    },
}
