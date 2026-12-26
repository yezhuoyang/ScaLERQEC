"""Which detectors and observables every single fault flips, in plain Python.

This is the readable version of what :mod:`scalerqec.qepg` does in C++, for a
:class:`~scalerqec.Clifford.clifford.CliffordCircuit`. It is meant for small circuits and for tests.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np

from .clifford import CliffordCircuit, Measurement, RecordFlip, Reset, pauliNoise


class QEPGpython:
    """Quantum error propagation graph of a circuit, built by one pass backwards through it.

    The result is the binary matrix ``_propMatrix`` with one row for every error at every noise
    source and one column for every detector, with the logical observable as the last column:

    - Rows ``[0, num_noise)``: X errors at each noise source.
    - Rows ``[num_noise, 2*num_noise)``: Y errors.
    - Rows ``[2*num_noise, 3*num_noise)``: Z errors.

    Args:
        circuit: A complete circuit with its noise sources, detectors and observable.
    """

    def __init__(self, circuit: CliffordCircuit):
        self._circuit = circuit
        self.backword_graph_construction()

    def backword_graph_construction(self) -> None:
        """Find what every single error flips.

        The constructor does this; call it again if the circuit has changed.

        The pass keeps, for every qubit, the columns that an X and a Z error at the present point of
        the circuit would flip (a Y error flips the symmetric difference). A step back over an
        operation changes them:

        - CNOT: an X error on the control spreads to the target, a Z error on the target to the
          control.
        - CZ: an X error on one qubit causes a Z error on the other.
        - H exchanges X and Z. S turns an X error into a Y error. Pauli gates change nothing.
        - Measurement: an X error before it also flips the result. A Z error does nothing.
        - Reset: errors before it are gone.

        Raises: ValueError: If a detector or the observable is random even without noise. "Flipped"
            has no
                meaning for it.
        """
        circuit = self._circuit
        nothing: frozenset[int] = frozenset()
        groups = [*circuit.parityMatchGroup, circuit.observable]
        # that a flip of each result flips
        columns: list[set[int]] = [set() for _ in range(circuit.totalMeas)]
        for column, group in enumerate(groups):
            for k in group:
                columns[k] ^= {column}  # a result that is named twice cancels
        x, z = [nothing] * circuit.qubitnum, [nothing] * circuit.qubitnum
        of_x, of_z = [nothing] * circuit.totalnoise, [nothing] * circuit.totalnoise

        def need_fixed(qubit: int, place: str) -> None:
            if z[qubit]:  # Z on a qubit in |0> is no error at all, and yet it would flip something
                column = min(z[qubit])
                name = "the observable" if column == len(groups) - 1 else f"detector {column}"
                raise ValueError(f"{name} is random even without noise ({place} qubit {qubit})")

        for gate in reversed(circuit.gatelists):
            if isinstance(gate, RecordFlip):
                of_x[gate._noiseindex] = frozenset(columns[gate._measureindex])
            elif isinstance(gate, pauliNoise):
                of_x[gate._noiseindex], of_z[gate._noiseindex] = (
                    x[gate._qubitindex],
                    z[gate._qubitindex],
                )
            elif isinstance(gate, Measurement):
                need_fixed(gate.qubitindex, "measurement of")
                x[gate.qubitindex] ^= columns[gate._measureindex]
            elif isinstance(gate, Reset):
                need_fixed(gate.qubitindex, "reset of")
                x[gate.qubitindex] = z[gate.qubitindex] = nothing
            elif gate.name == "CNOT":
                x[gate.control] ^= x[gate.target]
                z[gate.target] ^= z[gate.control]
            elif gate.name == "CZ":
                x[gate.control] ^= z[gate.target]
                x[gate.target] ^= z[gate.control]
            elif gate.name == "H":
                x[gate.qubitindex], z[gate.qubitindex] = z[gate.qubitindex], x[gate.qubitindex]
            elif gate.name == "P":
                x[gate.qubitindex] ^= z[gate.qubitindex]
        for qubit in range(circuit.qubitnum):
            need_fixed(qubit, "initial state of")
        self._total_noise, self._columns = circuit.totalnoise, len(groups)
        # the columns that an X and a Z error at each noise source flip
        self._x, self._z = of_x, of_z
        self.__dict__.pop("_propMatrix", None)

    @cached_property
    def _propMatrix(self) -> np.ndarray:
        matrix = np.zeros((3 * self._total_noise, self._columns), dtype=np.uint8)
        for i, (x, z) in enumerate(zip(self._x, self._z)):
            # it has only an X error
            is_flip = isinstance(self._circuit._index_to_noise[i], RecordFlip)
            for row, flips in enumerate((x, frozenset() if is_flip else x ^ z, z)):
                matrix[row * self._total_noise + i, list(flips)] = 1
        return matrix

    def sample_x_error(self, noise_index: int) -> list[int]:
        """What an X error at a noise source flips.

        Args:
            noise_index: The number of the noise source.

        Returns:
            One 0 or 1 for every detector and, last, for the observable.
        """
        return self._row(0, noise_index)

    def sample_y_error(self, noise_index: int) -> list[int]:
        """What a Y error at a noise source flips, as in :meth:`sample_x_error`."""
        return self._row(1, noise_index)

    def sample_z_error(self, noise_index: int) -> list[int]:
        """What a Z error at a noise source flips, as in :meth:`sample_x_error`."""
        return self._row(2, noise_index)

    def _row(self, error: int, noise_index: int) -> list[int]:
        if noise_index not in range(self._total_noise):
            raise IndexError(
                f"there are {self._total_noise} noise sources, and none has the number "
                f"{noise_index}"
            )
        row: list[int] = self._propMatrix[error * self._total_noise + noise_index].tolist()
        return row

    def sample_noise_vector(self, noise_vector: np.ndarray) -> np.ndarray:
        """What a set of errors flips.

        Args: noise_vector: How often each of the ``3 * num_noise`` errors happens, in the order of
            the rows of the
                matrix: X errors at every noise source, then Y errors, then Z errors. Two equal
                    errors cancel.

        Returns:
            One 0 or 1 for every detector and, last, for the observable.

        Raises:
            ValueError: If the vector has another length.
        """
        noise_vector = np.asarray(noise_vector)
        if noise_vector.shape != (3 * self._total_noise,):
            raise ValueError(
                f"the noise vector needs {3 * self._total_noise} entries, not {noise_vector.shape}"
            )
        return np.asarray(self._propMatrix[noise_vector % 2 == 1].sum(axis=0) % 2, np.uint8)
