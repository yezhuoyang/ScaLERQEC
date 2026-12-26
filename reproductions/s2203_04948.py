"""Belief-matching for the surface code and for the XY code, with noise that prefers Z errors
(Higgott et al. 2023).

The XY code is the rotated surface code with Y in place of every Z in its checks. Belief-matching
asks belief propagation for the probability of every error, given all the detectors. If this does
not lead to a solution, matching uses these probabilities.

There are d noisy rounds between two rounds without noise. A measurement and the next reset take one
step together. The article does not say exactly which qubits wait with noise. The published rates
come out if these are the data qubits without a gate, and all data qubits in the d - 1 steps between
two noisy rounds. If ancillas without a gate have this noise as well, there are 2.5 % more failures
for d = 5.
"""

from functools import reduce
from operator import xor

import numpy as np
import pymatching
import stim
from compare import Item, Study
from ldpc import BpDecoder
from scipy.sparse import csc_matrix

from scalerqec import codes


def memory(d, p, bias, second):
    """The logical X operator is kept for d rounds.

    `second` is the kind of the checks that are not X checks: "Z" or "Y".
    """
    code = codes.surface_code(d)  # exchanging its X and Z gives the order of the gates in the paper
    checks = [("X", steps) for steps in code.schedule[1]] + [
        (second, steps) for steps in code.schedule[0]
    ]
    z, other = p / 3, p / (3 * bias)
    pairs = [a + b for a in "IXYZ" for b in "IXYZ"][1:]
    two = [p / 15 if set(pair) <= {"I", "Z"} else p / (15 * bias) for pair in pairs]
    circuit, data = stim.Circuit(), range(code.n)

    def look():
        for kind, steps in checks:
            circuit.append(
                "MPP",
                stim.target_combined_paulis(
                    [stim.target_pauli(q, kind) for q in np.flatnonzero(steps)]
                ),
            )

    def compare():
        for i in range(len(checks)):
            circuit.append(
                "DETECTOR", [stim.target_rec(i - len(checks)), stim.target_rec(i - 2 * len(checks))]
            )

    circuit.append("RX", data)
    look()
    for n in range(d):
        for ancilla, (kind, _) in enumerate(checks, code.n):
            circuit.append("R" if kind == "Z" else "RX", ancilla)
            circuit.append(
                "X_ERROR" if kind == "Z" else "Z_ERROR", ancilla, 2 * (other if kind == "Z" else z)
            )
        for step in range(1, 5):
            gates = [
                (kind, ancilla, q)
                for ancilla, (kind, steps) in enumerate(checks, code.n)
                for q in np.flatnonzero(steps == step)
            ]
            for kind, ancilla, q in gates:
                circuit.append(
                    "CX" if kind == "Z" else "C" + kind,
                    [q, ancilla] if kind == "Z" else [ancilla, q],
                )
                circuit.append("PAULI_CHANNEL_2", [ancilla, q], two)
            circuit.append(
                "PAULI_CHANNEL_1", sorted({*data} - {q for _, _, q in gates}), [other, other, z]
            )
        for ancilla, (kind, _) in enumerate(checks, code.n):
            circuit.append("M" if kind == "Z" else "MX", ancilla, 2 * (other if kind == "Z" else z))
        compare()
        if n < d - 1:
            circuit.append("PAULI_CHANNEL_1", data, [other, other, z])
    look()
    compare()
    circuit.append("MX", data)
    circuit.append(
        "OBSERVABLE_INCLUDE",
        [stim.target_rec(int(q) - code.n) for q in np.flatnonzero(code.logicals[1][0])],
        0,
    )
    return circuit


def css(d, p):
    return memory(d, p, 1, "Z")


def xy(d, p):
    return memory(d, p, 100, "Y")


class BeliefMatching:
    """The model is one in which Stim has split every error into parts with at most two detectors."""

    def __init__(self, model):
        errors, parts = {}, {}  # errors with the same detectors and observables count as one
        for line in model.flattened():
            if line.type == "error":
                split = [frozenset(map(str, group)) for group in line.target_groups()]
                key = reduce(xor, split)
                p, _ = errors.get(key, (0, None))
                errors[key] = (
                    p + line.args_copy()[0] * (1 - 2 * p),
                    [parts.setdefault(group, len(parts)) for group in split],
                )
        whole, shape = matrix(errors, model), (len(parts), len(errors))
        self.checks, self.observables = whole[: model.num_detectors], whole[model.num_detectors :]
        entries = [
            (part, column) for column, (_, split) in enumerate(errors.values()) for part in split
        ]
        self.contains = csc_matrix((np.ones(len(entries)), np.transpose(entries)), shape)
        graph = matrix(parts, model)
        self.graph, self.flips = graph[: model.num_detectors], graph[model.num_detectors :]
        self.belief = BpDecoder(
            self.checks,
            error_channel=[p for p, _ in errors.values()],
            max_iter=30,
            bp_method="product_sum",
            schedule="parallel",
        )

    def decode_batch(self, shots):
        return np.array([self.decode(shot.astype(np.uint8)) for shot in shots], bool).reshape(
            len(shots), -1
        )

    def decode(self, shot):
        errors = self.belief.decode(shot)
        if self.belief.converge:
            return self.observables @ errors % 2
        probability = self.contains @ (
            1 / (1 + np.exp(np.clip(self.belief.log_prob_ratios, -40, 40)))
        )
        weights = -np.log(np.clip(probability, 1e-15, 1))
        return pymatching.Matching(self.graph, weights=weights, faults_matrix=self.flips).decode(
            shot
        )


def matrix(columns, model):
    """The detectors of every column are the first rows, and the observables the last ones."""
    rows = [
        (int(x[1:]) + (model.num_detectors if x[0] == "L" else 0), i)
        for i, column in enumerate(columns)
        for x in column
    ]
    return csc_matrix(
        (np.ones(len(rows), np.uint8), np.transpose(rows)),
        (model.num_detectors + model.num_observables, len(columns)),
    )


study = Study(
    paper="2203.04948",
    title="Improved decoding of circuit noise and fragile boundaries of tailored surface codes",
    authors="O. Higgott, T. C. Bohdanowicz, A. Kubica, S. T. Flammia, E. T. Campbell",
    journal="Phys. Rev. X 13, 031007 (2023)",
    others=1,
    notes="Chosen after a look at the numbers: which qubits wait with noise. Here they are the data "
    "qubits without a gate, and all data qubits between two rounds. The article does not say it "
    "exactly. If ancillas without a gate have this noise, too, 2.5 % more shots fail for d = 5.",
    items=[
        Item("Surface code, matching", build=css, decoder="pymatching", quick={"d": 5}),
        Item(
            "Surface code, belief-matching",
            build=css,
            decoder=lambda: BeliefMatching,
            quick={"d": 5},
        ),
        Item("XY code, belief-matching", build=xy, decoder=lambda: BeliefMatching, quick={"d": 5}),
    ],
)
