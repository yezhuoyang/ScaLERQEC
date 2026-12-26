"""Small circuits with T gates, simulated with density matrices: a referee that shares no code with
the package.
"""

import random
from functools import reduce

import numpy as np
import stim

X, Z = np.array([[0, 1], [1, 0]], complex), np.diag([1, -1]).astype(complex)
PAULI = {"X": X, "Y": 1j * X @ Z, "Z": Z}
H, S, T = (X + Z) / 2**0.5, np.diag([1, 1j]), np.diag([1, np.exp(0.25j * np.pi)])
GATES = {
    ("H", ""): H,
    ("S", ""): S,
    ("S_DAG", ""): S.conj(),
    ("S", "T"): T,
    ("S_DAG", "T"): T.conj(),
    ("CX", ""): np.eye(4, dtype=complex)[[0, 1, 3, 2]],
}


class State:
    """The density matrix of the qubits for every row of results so far: axis 0 is the row."""

    def __init__(self, qubits):
        self.n = qubits
        self.rho = np.zeros((1, *(2,) * (2 * qubits)), complex)
        self.rho.flat[0] = 1

    def turned(self, gate, qubits):
        k, rho = len(qubits), self.rho
        for matrix, first in ((gate, 1), (gate.conj(), 1 + self.n)):
            axes = [first + q for q in qubits]
            rho = np.tensordot(matrix.reshape((2,) * (2 * k)), rho, (range(k, 2 * k), axes))
            rho = np.moveaxis(rho, range(k), axes)
        return rho

    def errors(self, qubits, errors):
        """`errors`: (probability, matrix), of which one happens at most."""
        self.rho = (1 - sum(p for p, _ in errors)) * self.rho + sum(
            p * self.turned(matrix, qubits) for p, matrix in errors
        )

    def measure(self, q):
        """Appends the result to the row: a new highest bit."""
        self.rho = np.concatenate([self.turned(np.diag(ends), [q]) for ends in ((1, 0), (0, 1))])

    def reset(self, q):
        self.rho = self.turned(np.diag([1, 0]), [q]) + self.turned(np.array([[0, 1], [0, 0]]), [q])

    def run(self, circuit):
        for op in circuit:
            name, qubits = op.name, [t.value for t in op.targets_copy()]
            rates, basis = op.gate_args_copy(), name[-1] if name in ("RX", "MX") else ""
            if (name, op.tag) in GATES:
                size = 2 if name == "CX" else 1
                for k in range(0, len(qubits), size):
                    self.rho = self.turned(GATES[name, op.tag], qubits[k : k + size])
            elif name == "E":
                matrices = [PAULI[t.pauli_type] for t in op.targets_copy()]
                self.errors(qubits, [(*rates, reduce(np.kron, matrices))])
            elif name == "PAULI_CHANNEL_1":
                for q in qubits:
                    self.errors([q], list(zip(rates, PAULI.values())))
            elif name in ("X_ERROR", "Y_ERROR", "Z_ERROR"):
                for q in qubits:
                    self.errors([q], [(*rates, PAULI[name[0]])])
            elif name[0] in "MR":
                for q in qubits:
                    if name[0] == "R":
                        self.reset(q)
                    self.rho = self.turned(H, [q]) if basis else self.rho
                    if name[0] == "M":
                        self.measure(q)
                        self.rho = self.turned(H, [q]) if basis else self.rho
            else:
                assert name in ("DETECTOR", "OBSERVABLE_INCLUDE"), name

    def rows(self):
        """The probability of every row of results."""
        return np.einsum(self.rho, [0, *range(1, self.n + 1), *range(1, self.n + 1)], [0]).real


def kept_and_wrong(text):
    """(probability that no detector fires, probability that then an observable flips), if all are 0
    without noise.
    """
    circuit, size, reads = stim.Circuit(text), 0, []
    for op in circuit:
        if op.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            reads.append((op.name, sum(1 << size + t.value for t in op.targets_copy())))
        size += op.num_measurements
    row = np.arange(1 << size, dtype=np.uint64)
    fired, wrong = (
        np.any([np.bitwise_count(row & np.uint64(m)) & 1 for name, m in reads if name == kind], 0)
        for kind in ("DETECTOR", "OBSERVABLE_INCLUDE")
    )
    for part in (circuit.without_noise(), circuit):
        state = State(circuit.num_qubits)
        state.run(part)
        p = state.rows()
        assert part is circuit or p[fired | wrong].sum() < 1e-12
    return p[~fired].sum(), p[~fired & wrong].sum() / p[~fired].sum()


def random_circuit(seed, p):
    """A Clifford circuit, T gates and errors, and all of it back: so every qubit ends as it began.

    Some qubits are detectors, and products of the others are observables. The errors hit one qubit,
    with different rates for X, Y and Z, or several at the same time. A T gate can come before or
    after the last detector that sees it, or no detector sees it at all.
    """
    rng = random.Random(seed)
    n = rng.randint(2, 4)
    inverse = {"S": "S_DAG", "S[T]": "S_DAG[T]", "S_DAG[T]": "S[T]"}
    lines = [f"R {n}", f"PAULI_CHANNEL_1({p},0,0) {n}", f"M {n}", "DETECTOR rec[-1]"]
    start = [rng.choice("ZXX" if q == 0 else "ZZX").replace("Z", "") for q in range(n)]
    lines += [f"R{basis} {q}" for q, basis in enumerate(start)]

    def some_noise(chance):
        if rng.random() < chance:
            rates = rng.sample([0.6, 0.1, 0.3], 3)
            lines.append(
                "PAULI_CHANNEL_1({:.6g},{:.6g},{:.6g}) ".format(*(p * x for x in rates))
                + str(rng.randrange(n))
            )
        elif rng.random() < chance:
            hit = rng.sample(range(n), rng.randint(2, n))
            lines.append(f"E({p}) " + " ".join(rng.choice("XXXYZ") + str(q) for q in hit))

    for block in range(rng.randint(1, 2)):
        there = [
            ("CX", *rng.sample(range(n), 2))
            if rng.random() < 0.4
            else (rng.choice(["S[T]", "S[T]", "S_DAG[T]", "S"]), rng.randrange(n))
            for _ in range(rng.randint(3, 7))
        ]
        for gate in there:
            lines.append(" ".join(map(str, gate)))
            some_noise(0.2)
        some_noise(1.0)
        some_noise(0.7)
        for gate in reversed(there):
            lines.append(" ".join(map(str, (inverse.get(gate[0], gate[0]), *gate[1:]))))
            some_noise(0.2)
        if block == 0 and rng.random() < 0.5:
            q = rng.randrange(n)
            lines += [f"M{start[q]} {q}", "DETECTOR rec[-1]"]
    lines += [f"M{basis} {q}" for q, basis in enumerate(start)]
    order = rng.sample(range(n), n)
    seen, read = order[: rng.randrange(n)], order[-rng.randint(1, 2) :]
    lines += [f"DETECTOR rec[{q - n}]" for q in seen if q not in read]
    lines += [
        f"OBSERVABLE_INCLUDE({k}) " + " ".join(f"rec[{q - n}]" for q in qubits)
        for k, qubits in enumerate([read, read[:1]][: rng.randint(1, len(read))])
    ]
    return "\n".join(lines) + "\n"
