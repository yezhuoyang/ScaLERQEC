"""What every single fault of a circuit flips, according to Stim, and random circuits to ask about.

For every outcome of every noise channel there is one circuit in which nothing else can happen.
Stim's error analysis of that circuit names the detectors and observables that the fault flips.
Outputs are numbered as in scalerqec.qepg: detector i is i, observable j is num_detectors + j.
"""

from typing import NamedTuple

import numpy as np
import stim

PAULI_NOISE = {
    "X_ERROR",
    "Y_ERROR",
    "Z_ERROR",
    "DEPOLARIZE1",
    "DEPOLARIZE2",
    "PAULI_CHANNEL_1",
    "PAULI_CHANNEL_2",
}
HERALDS = {"HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1"}
CHAIN = {"E", "ELSE_CORRELATED_ERROR"}
WHOLE = CHAIN | {"DETECTOR", "OBSERVABLE_INCLUDE", "TICK", "SHIFT_COORDS", "QUBIT_COORDS"}


class Fault(NamedTuple):
    channel: int  # at most one fault of each channel happens; the channels are independent
    # ("noise", number of the noise target or pair) or ("record", number of the flipped result)
    place: tuple
    # 1, 2, 3 for X, Y, Z; 4 a + b for a pair; 4 + a for a herald with the error a; else 1
    outcome: int
    probability: float
    flips: frozenset


def one_hot(k, n):
    return [0.25 if i == k else 0 for i in range(n)]


def outcomes(name, args):
    """[(outcome, probability, name and arguments of an instruction with only this outcome)]"""
    if name in ("X_ERROR", "Y_ERROR", "Z_ERROR"):
        return [(1, args[0], (name, [0.25]))]
    if name in HERALDS:
        p = [args[0] / 4] * 4 if name == "HERALDED_ERASE" else args
        return [(4 + a, p[a], ("HERALDED_PAULI_CHANNEL_1", one_hot(a, 4))) for a in range(4)]
    n = 3 if name.endswith("1") else 15
    p = args if name.startswith("PAULI") else [args[0] / n] * n
    return [(k + 1, p[k], (f"PAULI_CHANNEL_{1 if n == 3 else 2}", one_hot(k, n))) for k in range(n)]


def dissect(circuit: stim.Circuit):
    """The circuit without its noise, as one operation per target, pair or product with a TICK after
    each, which keeps Stim from joining them; and the noise: [(step, channel, place, outcome,
    probability, instruction for this outcome)].
    """
    quiet, found = stim.Circuit(), []
    channels = noise = records = 0
    # in a chain of correlated errors: the probability that none has happened
    left = None
    for ins in circuit.flattened():
        name, args = ins.name, ins.gate_args_copy()
        for targets in [ins.targets_copy()] if name in WHOLE else ins.target_groups():
            step, before = len(quiet), records
            if name in CHAIN:
                if name == "E":
                    left, channels = 1.0, channels + 1
                found.append(
                    (
                        step,
                        channels - 1,
                        ("noise", noise),
                        1,
                        left * args[0],
                        stim.CircuitInstruction("E", targets, [0.25]),
                    )
                )
                left *= 1 - args[0]
            elif name in PAULI_NOISE | HERALDS:
                records += name in HERALDS
                for k, p, (kind, one) in outcomes(name, args):
                    found.append(
                        (
                            step,
                            channels,
                            ("noise", noise),
                            k,
                            p,
                            stim.CircuitInstruction(kind, targets, one),
                        )
                    )
                channels += 1
            elif stim.gate_data(name).produces_measurements:
                product = targets
                if name == "MPP":
                    product = stim.target_combined_paulis([t for t in targets if not t.is_combiner])
                quiet.append(name, product)
                records += 1
                if args:
                    found.append(
                        (
                            step,
                            channels,
                            ("record", before),
                            1,
                            args[0],
                            stim.CircuitInstruction(name, product, [0.25]),
                        )
                    )
                    channels += 1
            elif name in ("SPP", "SPP_DAG"):
                quiet.append(
                    name, stim.target_combined_paulis([t for t in targets if not t.is_combiner])
                )
            elif name not in ("I_ERROR", "II_ERROR"):
                quiet.append(name, targets, args)
            if name in PAULI_NOISE | HERALDS | CHAIN:
                noise += 1
                quiet.append("MPAD", [0]) if name in HERALDS else quiet.append("TICK")
            if len(quiet) == step:
                quiet.append("TICK")
            quiet.append("TICK")
    return quiet, found


def single_faults(circuit: stim.Circuit) -> list[Fault]:
    """All outcomes of all channels in execution order, also those with probability 0."""
    quiet, found = dissect(circuit)
    result = []
    for step, channel, place, outcome, p, instruction in found:
        alone = quiet[:step]
        alone.append(instruction)
        alone += quiet[step + 1 :]
        flips = [
            t.val + (0 if t.is_relative_detector_id() else circuit.num_detectors)
            for e in alone.detector_error_model(approximate_disjoint_errors=True)
            if e.type == "error"
            for t in e.targets_copy()
        ]
        result.append(Fault(channel, place, outcome, p, frozenset(flips)))
    return result


ONE = [n for n, g in stim.gate_data().items() if g.is_unitary and g.is_single_qubit_gate]
TWO = [n for n, g in stim.gate_data().items() if g.is_unitary and g.is_two_qubit_gate]


def deterministic_parities(circuit: stim.Circuit):
    """A basis of [(records, output Pauli)]: this parity of results times this Pauli after the
    circuit has a fixed value without noise.
    """
    rows = []
    # Stim 1.15 gets the flows of "MR 0 0" wrong, but not of "MR 0", "MR 0"
    for flow in dissect(circuit)[0].flow_generators():
        rows.append([flow.input_copy(), set(flow.measurements_copy()), flow.output_copy()])
    basis = []
    # Gaussian elimination of the input Paulis; Z on an input qubit is |0>, a fixed value
    while rows:
        a, records, pauli = rows.pop()
        pivot = next(((q, x) for q in range(len(a)) for x in (1, 2) if a[q] == x), None)
        if pivot is None:
            basis.append((records, pauli))
            continue
        for row in rows:
            if row[0][pivot[0]] in (1, 2):  # X or Y: has an X part
                row[0], row[1], row[2] = row[0] * a, row[1] ^ records, row[2] * pauli
    return basis


def random_circuit(rng: np.random.Generator, qubits: int = 5, simple: bool = False) -> str:
    """A circuit with all kinds of gates, measurements and noise, whose detectors are fixed without
    noise.

    A simple one has only what scalerqec.Clifford.CliffordCircuit can represent: one observable,
    which is a parity of results, and no MPAD, heralds or Paulis that are controlled by results.
    """
    pick = lambda options: options[rng.integers(len(options))]
    some = lambda n: [int(q) for q in rng.permutation(qubits)[:n]]
    join = lambda targets: " ".join(map(str, targets))
    p = lambda: round(float(rng.uniform(0.001, 0.4)), 4)
    flipped = lambda targets: " ".join(
        ("!" if rng.random() < 0.2 else "") + str(t) for t in targets
    )
    records = 0

    def product():
        return "*".join(
            ("!" if rng.random() < 0.1 else "") + pick("XYZ") + str(q)
            for q in some(rng.integers(1, 4))
        )

    def disjoint(n):
        weights = rng.dirichlet(np.ones(n + 1))[:n] * (rng.random(n) < 0.7) * 0.5
        return ", ".join(f"{w:.5f}" for w in weights)

    def line():
        nonlocal records
        kind = rng.random()
        flip = f"({p()})" if rng.random() < 0.5 else ""
        if kind < 0.15:
            return (
                f"{pick(ONE)} {join(some(rng.integers(1, 4)))}"
                if rng.random() < 0.9
                else f"{pick(['SPP', 'SPP_DAG'])} {product()}"
            )
        if kind < 0.35:
            return f"{pick(TWO)} {join(some(4))}"
        if kind < 0.50:
            measured = some(rng.integers(1, 3))
            records += len(measured)
            return f"{pick(['M', 'MX', 'MY', 'MR', 'MRX', 'MRY'])}{flip} {flipped(measured)}"
        if kind < 0.58:
            records += 1
            options = [
                f"{pick(['MXX', 'MYY', 'MZZ'])}{flip} {flipped(some(2))}",
                f"MPP{flip} {product()}",
                f"MPAD{flip} {rng.integers(2)}",
            ]
            return pick(options[: 2 if simple else 3])
        if kind < 0.63:
            return f"{pick(['R', 'RX', 'RY'])} {join(some(rng.integers(1, 3)))}"
        if kind < 0.70 and records and not simple:
            k, q = rng.integers(1, records + 1), some(1)[0]
            return pick(
                [
                    f"CX rec[-{k}] {q}",
                    f"CY rec[-{k}] {q}",
                    f"CZ rec[-{k}] {q}",
                    f"CZ {q} rec[-{k}]",
                    f"XCZ {q} rec[-{k}]",
                ]
            )
        if kind < 0.72:
            return pick(["TICK", "SHIFT_COORDS(1, 2)", "# M 0 1 rec[-1]", "", "I_ERROR(0.1) 0"])
        if kind < 0.80:
            return f"DEPOLARIZE1({p()}) {join(some(rng.integers(1, 4)))}"
        if kind < 0.86:
            return f"DEPOLARIZE2({p()}) {join(some(rng.choice([2, 4])))}"
        if kind < 0.90:
            return (
                f"{pick(['X_ERROR', 'Y_ERROR', 'Z_ERROR'])}({p()}) {join(some(rng.integers(1, 3)))}"
            )
        if kind < 0.94:
            pair = rng.random() < 0.5
            return f"PAULI_CHANNEL_{1 + pair}({disjoint(15 if pair else 3)}) {join(some(1 + pair))}"
        if kind < 0.97:
            chain = [
                f"{'ELSE_CORRELATED_ERROR' if i else 'E'}({p()}) {product().replace('*', ' ')}"
                for i in range(rng.integers(1, 4))
            ]
            return "\n".join(chain).replace("!", "")
        if simple:
            return "TICK"
        records += 1
        return pick(
            [
                f"HERALDED_ERASE({p()}) {some(1)[0]}",
                f"HERALDED_PAULI_CHANNEL_1({disjoint(4)}) {some(1)[0]}",
            ]
        )

    lines = ["R " + join(range(qubits))]
    while len(lines) < 25:
        if rng.random() < 0.1:
            before = records
            body = [line() for _ in range(rng.integers(1, 5))]
            times = int(rng.integers(2, 4))
            records += (times - 1) * (records - before)
            lines.append(f"REPEAT {times} {{\n    " + "\n    ".join(body) + "\n}")
        else:
            lines.append(line())

    # Each output is the parity of a few of the fixed parities: 8 detectors, which use results only,
    # and 8 parts of 5 observables, which use Pauli operators at the end, too. A line stands where
    # its last result is known, or later.
    circuit = stim.Circuit("\n".join(lines))
    basis = deterministic_parities(circuit)
    ends = [stim.Circuit("\n".join(lines[: i + 1])).num_measurements for i in range(len(lines))]
    places, last = {}, []
    for number in range(16):
        options = basis if number % 2 and not simple else [b for b in basis if not any(b[1])]
        results, pauli = set(), stim.PauliString(circuit.num_qubits)
        for i in rng.permutation(len(options))[: rng.integers(1, 4)]:
            results, pauli = results ^ options[i][0], pauli * options[i][1]
        paulis = [f"{'_XYZ'[pauli[q]]}{q}" for q in range(len(pauli)) if pauli[q]]
        head = (
            f"OBSERVABLE_INCLUDE({3 if simple else number % 5})" if number % 2 else "DETECTOR(1, 2)"
        )
        if paulis:
            last.append((head, results, paulis))
        else:
            first = next(i for i, n in enumerate(ends) if n > max(results, default=-1))
            places.setdefault(int(rng.integers(first, len(lines))), []).append((head, results, []))
    text = []
    for i, block in enumerate(lines):
        text.append(block)
        for head, results, paulis in places.get(i, []) + (last if i == len(lines) - 1 else []):
            text.append(f"{head} {' '.join([f'rec[{r - ends[i]}]' for r in results] + paulis)}")
    return "\n".join(text)
