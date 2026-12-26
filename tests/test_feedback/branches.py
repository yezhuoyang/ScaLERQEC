"""Programs with density matrices: a referee that shares nothing with the package but what users call.

The function runs once for every row of results that is possible, with the matrix of all qubits for
this row. So faults are in the matrix, and nothing is joined, sampled or left out.
"""

from collections import Counter

import numpy as np
import stim

from scalerqec.feedback.program import Bit, Machine, Stop

ONE = "IXYZ"
TWO = [a + b for a in ONE for b in ONE]
PAULI = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}
BASIS = {"X": "H", "Y": "H_YZ", "Z": "I"}  # turns this basis into Z, and back


class Branch(Machine):
    """One row of results. `rho` has the trace of the probability of this row until now."""

    def __init__(self, qubits, given, noise, ideal):
        super().__init__(noise)
        self.n, self.given, self.taken, self.ideal = qubits, given, [], ideal
        self.rho = np.zeros((2,) * (2 * qubits), complex)
        self.rho.flat[0] = 1
        self.values, self.counts, self.other = {}, Counter(), []

    def turn(self, matrix, qubits):
        """matrix * rho * its adjoint. The first qubit is the highest bit of an index."""
        k, rho = len(qubits), self.rho
        for m, first in ((matrix, 0), (matrix.conj(), self.n)):
            axes = [first + q for q in qubits]
            rho = np.tensordot(m.reshape((2,) * (2 * k)), rho, (range(k, 2 * k), axes))
            rho = np.moveaxis(rho, range(k), axes)
        return rho

    def gate(self, name, qubits):
        matrix = stim.gate_data(name).unitary_matrix.astype(complex)
        matrix /= np.linalg.norm(matrix[0])  # Stim has 1 / sqrt(2) with 7 digits
        k = len(qubits)  # Stim: the first qubit is the lowest bit
        order = [int(f"{i:0{k}b}"[::-1], 2) for i in range(1 << k)]
        self.rho = self.turn(matrix[np.ix_(order, order)], qubits)

    def errors(self, qubits, chances):
        """`chances`: the probability of every product of Paulis, such as "XI"."""
        rho = (1 - sum(chances.values())) * self.rho
        for paulis, p in chances.items():
            matrix = np.eye(1)
            for x in paulis:
                matrix = np.kron(matrix, PAULI[x])
            rho = rho + p * self.turn(matrix, qubits)
        self.rho = rho

    def trace(self, rho):
        return np.einsum(rho, [*range(self.n), *range(self.n)]).real

    def result(self, parts):
        """Goes on with one of the matrices for 0 and 1, and leaves the other for later."""
        weights = [self.trace(rho) for rho in parts]
        number = len(self.taken)
        if number < len(self.given):
            value = self.given[number]
        else:
            value = int(weights[0] < 1e-15)
            if not value and weights[1] >= 1e-15:
                self.other.append([*self.taken, 1])
        self.taken.append(value)
        self.rho = parts[value]
        return value

    def project(self, paulis, qubits, minus):
        """The matrices for the results 0 and 1 of a product of Paulis."""
        matrix = np.eye(1)
        for x in paulis:
            matrix = np.kron(matrix, PAULI[x])
        one = np.eye(len(matrix))
        sign = -1 if minus else 1
        return [self.turn((one + s * sign * matrix) / 2, qubits) for s in (1, -1)]

    def do(self, op):
        name, args = op.name, op.gate_args_copy()
        groups = op.target_groups()
        qubits = [[t.value for t in g] for g in groups]
        if name == "TICK":
            return []
        if name in ("X_ERROR", "Y_ERROR", "Z_ERROR"):
            chances = {name[0]: args[0]}
        elif name == "DEPOLARIZE1":
            chances = dict.fromkeys(ONE[1:], args[0] / 3)
        elif name == "DEPOLARIZE2":
            chances = dict.fromkeys(TWO[1:], args[0] / 15)
        elif name == "PAULI_CHANNEL_1":
            chances = dict(zip(ONE[1:], args))
        elif name == "PAULI_CHANNEL_2":
            chances = dict(zip(TWO[1:], args))
        elif name == "E":
            chances = {"".join(t.pauli_type for t in op.targets_copy()): args[0]}
            qubits = [[t.value for t in op.targets_copy()]]
        else:
            chances = None
        if chances is not None:
            for q in qubits:
                self.errors(q, chances)
            return []
        if name == "MPAD":
            return [t.value for t in op.targets_copy()]
        if name == "HERALDED_ERASE":
            out = []
            for (q,) in qubits:
                before = self.rho
                self.errors([q], dict.fromkeys(ONE, 0.25))
                out.append(self.result([(1 - args[0]) * before, args[0] * self.rho]))
            return out
        if name[0] in "MR":
            out = []
            basis = name[-1] if name[-1] in "XY" else "Z"
            for group, where in zip(groups, qubits):
                paulis = [t.pauli_type if name == "MPP" else basis for t in group]
                minus = sum(t.is_inverted_result_target for t in group) % 2
                parts = self.project(paulis, where, minus)
                if name[0] == "R":
                    # the qubit is thrown away, and a new one comes
                    self.rho = parts[0] + parts[1]
                else:
                    q = args[0] if args else 0
                    out.append(self.result([(1 - q) * parts[v] + q * parts[1 - v] for v in (0, 1)]))
                if "R" in name:
                    self.gate(BASIS[basis], where)
                    zero, one = np.diag([1, 0]), np.array([[0, 1], [0, 0]])
                    self.rho = self.turn(zero, where) + self.turn(one, where)
                    self.gate(BASIS[basis], where)
            return out
        for q in qubits:
            self.gate(name, q)
        return []

    # What a machine does

    def _run(self, text):
        out = []
        for op in text.circuit.without_noise() if self.ideal else text.circuit:
            if any(t.is_measurement_record_target for t in op.targets_copy()):
                for rec, q in op.target_groups():
                    if out[rec.value]:
                        self.rho = self.turn(PAULI[op.name[1]], [q.value])
            else:
                out += self.do(op)
        return [Bit(self, 0, v) for v in out]

    def _value(self, bit):
        return bit.flip

    def _flip(self, pauli, qubit, bit):
        if bit.flip:
            self.rho = self.turn(PAULI[pauli], [qubit])

    def _detect(self, bit, coordinates, tag):
        pass

    def _observe(self, number, bit):
        self.values[number] = self.values.get(number, 0) ^ bit.flip

    def _count(self, name, amount):
        self.counts[name] += amount


def ends(program, qubits, noise=None, ideal=False, most=1 << 20):
    """The probabilities of all ends, and the means of the counts. None if there are too many rows."""
    found, counts, todo = Counter(), Counter(), [[]]
    while todo:
        most -= 1
        if most < 0:
            return None
        m = Branch(qubits, todo.pop(), noise, ideal)
        try:
            program(m)
            end = tuple(sorted(m.values.items()))
        except Stop as stop:
            end = stop.how, stop.limit
        p = m.trace(m.rho)
        found[end] += p
        for k, v in m.counts.items():
            counts[k] += v * p
        todo += m.other
    assert abs(sum(found.values()) - 1) < 1e-9
    return found, counts
