"""Exact answers for small circuits, to test `LinearNoiseModel` against. Nothing here uses its code.

* `exact_joint`: seven kinds of Pauli noise on the data qubits of small codes, with perfect encoding and perfect
  measurements (except in the family "readout"). The probabilities follow from which Paulis commute; no simulator is used.
* `output_distribution`: any circuit with up to about 20 detectors and observables, if its noise consists of depolarizing
  channels and independent flips. The probabilities follow from Stim's detector error model.
"""

import math
from dataclasses import dataclass

import numpy as np
import stim

FAMILIES = [
    "uniform_single",
    "nonuniform_single",
    "mixed_depolarizing",
    "biased_two_qubit",
    "correlated_else",
    "heralded_pauli",
    "readout",
]
SPECS = {
    "five_qubit": ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"],
    "steane": ["IIIXXXX", "IXXIIXX", "XIXIXIX", "IIIZZZZ", "IZZIIZZ", "ZIZIZIZ"],
    "shor": [
        "ZZIIIIIII",
        "IZZIIIIII",
        "IIIZZIIII",
        "IIIIZZIII",
        "IIIIIIZZI",
        "IIIIIIIZZ",
        "XXXXXXIII",
        "XXXIIIXXX",
    ],
    "surface": ["XXIXXIIII", "IIIIXXIXX", "IXXIIIIII", "IIIIIIXXI", "IZZIZZIII", "IIIZZIZZI", "ZIIZIIIII", "IIIIIZIIZ"],
}


def code_spec(name):
    if name.startswith("repetition_"):
        n = int(name.split("_")[1])
        stabs = ["I" * j + "ZZ" + "I" * (n - j - 2) for j in range(n - 1)]
        logical = "Z" + "I" * (n - 1)
    else:
        stabs = SPECS[name]
        logical = "Z" * len(stabs[0])
    return stabs, logical


def signature(pauli, checks):
    result = 0
    for j, check in enumerate(checks):
        parity = sum(a != "I" and b != "I" and a != b for a, b in zip(pauli, check)) % 2
        result |= parity << j
    return result


def targets(pauli, qubits):
    factory = {"X": stim.target_x, "Y": stim.target_y, "Z": stim.target_z}
    return [factory[a](q) for a, q in zip(pauli, qubits) if a != "I"]


@dataclass
class Channel:
    gate: str
    qubits: list
    rates: list
    paulis: list

    def probabilities(self, p):
        if self.gate == "chain":
            surviving = 1.0
            probabilities = []
            for rate in self.rates:
                probabilities.append(surviving * rate * p)
                surviving *= 1 - rate * p
            return [surviving] + probabilities
        probabilities = [rate * p for rate in self.rates]
        return [1 - math.fsum(probabilities)] + probabilities

    def append(self, circuit, p):
        if self.gate == "chain":
            for j, (rate, pauli) in enumerate(zip(self.rates, self.paulis)):
                circuit.append(
                    "E" if j == 0 else "ELSE_CORRELATED_ERROR",
                    targets(pauli, self.qubits),
                    rate * p,
                )
        elif self.gate in {"DEPOLARIZE1", "DEPOLARIZE2"}:
            circuit.append(self.gate, self.qubits, math.fsum(self.rates) * p)
        else:
            circuit.append(self.gate, self.qubits, np.asarray(self.rates) * p)


def channels(n, family):
    result = []
    if family == "readout":
        return result
    for q in range(n):
        scale = [0.25, 1.0, 2.0][q % 3]
        if family == "uniform_single":
            result.append(Channel("DEPOLARIZE1", [q], [1 / 3] * 3, list("XYZ")))
        elif family == "nonuniform_single":
            result.append(
                Channel(
                    "PAULI_CHANNEL_1",
                    [q],
                    [scale * x for x in [0.1, 0.2, 0.7]],
                    list("XYZ"),
                )
            )
        elif family == "heralded_pauli":
            result.append(
                Channel(
                    "HERALDED_PAULI_CHANNEL_1",
                    [q],
                    [scale * x for x in [0.3, 0.1, 0.2, 0.4]],
                    list("IXYZ"),
                )
            )
        else:
            result.append(Channel("DEPOLARIZE1", [q], [0.2 / 3] * 3, list("XYZ")))
    pairs = [a + b for a in "IXYZ" for b in "IXYZ" if a + b != "II"]
    for q in range(0, n - 1, 2):
        scale = 0.5 if q % 4 else 1.5
        if family == "mixed_depolarizing":
            result.append(Channel("DEPOLARIZE2", [q, q + 1], [scale / 15] * 15, pairs))
        elif family == "biased_two_qubit":
            rates = np.full(15, 0.01)
            rates[4] += 0.2
            rates[14] += 0.65
            result.append(
                Channel("PAULI_CHANNEL_2", [q, q + 1], (scale * rates).tolist(), pairs)
            )
        elif family == "correlated_else":
            result.append(
                Channel(
                    "chain",
                    [q, q + 1],
                    [0.8 * scale, 0.5 * scale, 0.3 * scale],
                    ["XX", "ZY", "IZ"],
                )
            )
    return result


def exact_joint(name, family, p, *, second_moment_reference=None):
    """Probabilities, shape (Pauli weights, patterns), with the stabilizers in the low bits of a pattern and the logical
    operator in the highest one. With `second_moment_reference`, instead, the sum of P_p(h)^2 / P_reference(h) over the histories h."""
    stabs, logical = code_spec(name)
    checks = stabs + [logical]
    n = len(logical)
    factors = []
    for channel in channels(n, family):
        outcomes = [(0, 0)]
        for pauli in channel.paulis:
            full = ["I"] * n
            for q, a in zip(channel.qubits, pauli):
                full[q] = a
            outcomes.append((sum(a != "I" for a in full), signature(full, checks)))
        probabilities = channel.probabilities(p)
        if second_moment_reference is not None:
            probabilities = [
                a * a / b if b else 0.0
                for a, b in zip(
                    probabilities, channel.probabilities(second_moment_reference)
                )
            ]
        factors.append((probabilities, outcomes))
    if family == "readout":
        for j in range(len(checks)):
            probability = [0.5, 1.0, 1.5][j % 3] * p
            probabilities = [1 - probability, probability]
            if second_moment_reference is not None:
                reference = [0.5, 1.0, 1.5][j % 3] * second_moment_reference
                probabilities = [
                    (1 - probability) ** 2 / (1 - reference),
                    probability**2 / reference,
                ]
            factors.append((probabilities, [(0, 0), (0, 1 << j)]))
    size = 1 << len(checks)
    indices = np.arange(size)
    mass = np.zeros((1, size))
    mass[0, 0] = 1
    for probabilities, outcomes in factors:
        next_mass = np.zeros((len(mass) + max(w for w, _ in outcomes), size))
        for probability, (weight, effect) in zip(probabilities, outcomes):
            next_mass[weight : weight + len(mass)] += (
                probability * mass[:, indices ^ effect]
            )
        mass = next_mass
    return mass


class LookupDecoder:
    """The more likely logical outcome for every syndrome, for a distribution as from `exact_joint`."""

    def __init__(self, joint):
        distribution = joint.sum(axis=0)
        half = len(distribution) // 2
        self.predictions = distribution[half:] > distribution[:half]
        self.powers = 1 << np.arange(int(math.log2(half)))

    def decode_batch(self, det):
        return self.predictions[det.astype(np.int64) @ self.powers, None]

    def failure_mass(self, joint):
        """The probability that this decoder fails, for every Pauli weight."""
        half = joint.shape[1] // 2
        failure_indices = np.arange(half) + (~self.predictions) * half
        return joint[:, failure_indices].sum(axis=1)


def exact_profile_variance(name, family, p, reference_p, shots_per_weight):
    """The true variance of the estimate from `sample_profile`, including failures that a profile happens not to see."""
    reference = exact_joint(name, family, reference_p)
    decoder = LookupDecoder(reference)
    target_failures = decoder.failure_mass(exact_joint(name, family, p))
    second = decoder.failure_mass(
        exact_joint(name, family, p, second_moment_reference=reference_p)
    )
    variance = reference.sum(axis=1) * second - target_failures**2
    return float(np.maximum(0.0, variance).sum() / shots_per_weight)


def circuit_at(name, family, p):
    stabs, logical = code_spec(name)
    checks = stabs + [logical]
    n = len(logical)
    encoder = stim.Tableau.from_stabilizers(
        [stim.PauliString(s) for s in checks]
    ).to_circuit()
    circuit = stim.Circuit()
    circuit.append("R", range(n))
    circuit += encoder
    for channel in channels(n, family):
        channel.append(circuit, p)
    for j, check in enumerate(checks):
        measured = targets(check, range(n))
        product = []
        for t in measured:
            if product:
                product.append(stim.target_combiner())
            product.append(t)
        args = [[0.5, 1.0, 1.5][j % 3] * p] if family == "readout" else []
        circuit.append("MPP", product, args)
    for j in range(len(stabs)):
        circuit.append("DETECTOR", [stim.target_rec(j - len(checks))])
    circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
    return circuit


def output_distribution(circuit):
    """The probability of every pattern of detectors (the low bits) and observables (the high bits).

    A depolarizing channel or a flip is equivalent to independent errors, and Stim's error model lists them without
    an approximation (it refuses other channels). Independent errors add modulo 2. So the Walsh transform of the
    distribution, the sum of P(x) (-1)^|x & t| over x, is the product of 1 - 2p over the errors that t sees.
    """
    n = circuit.num_detectors
    pattern = np.arange(1 << (n + circuit.num_observables))
    values = np.ones(len(pattern))
    for error in circuit.detector_error_model().flattened():
        if error.type == "error":
            flips = sum(1 << (t.val + n * t.is_logical_observable_id()) for t in error.targets_copy())
            values[np.bitwise_count(pattern & flips) % 2 == 1] *= 1 - 2 * error.args_copy()[0]
    for bit in range(n + circuit.num_observables):  # transform back
        a, b = values.reshape(-1, 2, 1 << bit).transpose(1, 0, 2)
        values = np.stack([a + b, a - b], axis=1) / 2
    return values.ravel()
