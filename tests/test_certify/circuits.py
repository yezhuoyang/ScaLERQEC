"""Circuits for the tests, and their exact logical error rates, which are computed here in another way
than in the proofs."""

import numpy as np
import pymatching
import stim

from scalerqec.certify._model import effects, error_model, matching_graph, read_circuit
from scalerqec.certify._strip import find_strip


def memory(distance, rounds, basis="z", **noise):
    return stim.Circuit.generated(
        f"surface_code:rotated_memory_{basis}", distance=distance, rounds=rounds, **noise
    )


def surface(rounds, p=1e-3, distance=3, basis="z"):
    """A memory circuit with noise of the same strength in every operation."""
    return memory(
        distance,
        rounds,
        basis,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def capacity(distance, p):
    """Depolarized data qubits and one round of perfect measurements."""
    return memory(distance, 1, before_round_data_depolarization=p)


def biased(distance, p, bias=10):
    """After each gate a Pauli error, ``bias`` times as often made of Z and the identity as not. Z
    attacks this memory.
    """
    often, rare = p * bias / (bias + 1), p / (bias + 1)
    pairs = [a + b for a in "IXYZ" for b in "IXYZ"][1:]
    out = stim.Circuit()
    for ins in memory(distance, distance, "x").flattened():
        if ins.name in ("M", "MX", "MR"):
            out.append("Z_ERROR" if ins.name == "MX" else "X_ERROR", ins.targets_copy(), p)
        out.append(ins)
        if ins.name == "H":
            out.append("PAULI_CHANNEL_1", ins.targets_copy(), [rare / 2, rare / 2, often])
        elif ins.name == "CX":
            rates = [often / 3 if set(name) <= {"I", "Z"} else rare / 12 for name in pairs]
            out.append("PAULI_CHANNEL_2", ins.targets_copy(), rates)
    return out


def correlated(p):
    """Before each round, two data qubits in opposite corners are flipped together."""
    out = stim.Circuit()
    for ins in surface(2, p).flattened():
        if ins.name == "DEPOLARIZE1" and len(ins.targets_copy()) == 9:
            out.append("E", [stim.target_x(1), stim.target_x(19)], p)
        out.append(ins)
    return out


def uneven(circuit, seed=1, shares=(0, 0.1, 0.4, 0.8)):
    """The same circuit, but every noisy operation has its own strength, a random share of the
    original one.
    """
    rng = np.random.default_rng(seed)
    out = stim.Circuit()
    for ins in circuit.flattened():
        pair = 2 if ins.name == "DEPOLARIZE2" else 1
        if ins.name in ("DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR"):
            for group in zip(*[iter(ins.targets_copy())] * pair):
                p = rng.choice(shares) * ins.gate_args_copy()[0]
                out.append(ins.name, group, round(p, 6))
        else:
            out.append(ins)
    return out


NOISE = {
    "capacity": capacity(3, 1e-2),
    "phenomenological": memory(
        3, 3, before_round_data_depolarization=3e-3, before_measure_flip_probability=3e-3
    ),
    "biased": biased(3, 1e-3),
    "each its own": uneven(surface(3, 3e-3), 2, (0.1, 0.4, 0.8)),
}


def strip_of(circuit):
    """The part of the matching graph that the observable crosses."""
    return find_strip(matching_graph(error_model(circuit)[0]))


def distribution(circuit, look=None):
    """Row ``s``: the probabilities of the syndrome ``s`` on the detectors ``look`` without and with
    a logical flip, by the reader of the package and one sum for each noisy operation.
    """
    program = read_circuit(circuit)
    count = len(program.detectors)
    look = list(range(count)) if look is None else look
    bits = {d: 1 << i for i, d in enumerate([*look, count])}
    names = [bits.get(d, 0) for d in range(count + 1)]
    found = list(effects(program, names))[::-1]
    law = np.zeros(2 ** len(bits))
    law[0], at = 1.0, 0
    index = np.arange(len(law))
    for op in program.ops:
        if op[0] == "noise":
            faults = found[at : at + len(op[1])]
            at += len(op[1])
            new = law * (1.0 - float(sum(p for p, _ in faults)))
            for p, e in faults:
                new[index ^ e] += float(p) * law
            law = new
    return law.reshape(2, -1).T


def best_decoder(circuit, keep=None):
    """The logical error rate of the best decoder, or of the best one that gets only the detectors
    ``keep``: the sum over all syndromes of the less likely value of the observable.
    """
    return float(distribution(circuit, keep).min(1).sum())


def matching_rate(circuit):
    """The logical error rate of PyMatching, from its answers to all syndromes on one basis."""
    look = strip_of(circuit).detectors
    every = np.zeros((2 ** len(look), circuit.num_detectors), dtype=np.uint8)
    every[:, look] = np.arange(2 ** len(look))[:, None] >> np.arange(len(look)) & 1
    model = circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    answers = pymatching.Matching.from_detector_error_model(model).decode_batch(every)[:, 0]
    return float(distribution(circuit, look)[np.arange(len(every)), 1 - answers.astype(int)].sum())


def lean_table(name, table):
    """A table as a circuit without gates in Lean: each error flips results."""
    rows = ",\n  ".join("[" + ", ".join(map(str, row)) + "]" for row in table.rows)
    many = table.detectors
    return f"""def {name} : Circuit where
  den := {table.denominator}
  ops := [{rows}].map fun r => .noise (r.map fun x => ⟨x.2, [], [], (List.range {many + 1}).filter x.1.testBit⟩)
  detectors := (List.range {many}).map ([·])
  observables := [[{many}]]
"""
