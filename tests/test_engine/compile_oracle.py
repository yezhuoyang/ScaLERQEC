"""Oracles for the tests of the circuit compiler.

Everything here rests on Stim's own parser and on Stim's forward frame simulator: every error that
is studied gets its own instance of stim.FlipSimulator, in which nothing else happens. Nothing is
shared with the compiler under test. Output bits are numbered as in fault tables: detector i is bit
i, observable j is bit num_detectors + j.
"""

import numpy as np
import stim

WHOLE = {
    "DETECTOR",
    "OBSERVABLE_INCLUDE",
    "TICK",
    "QUBIT_COORDS",
    "SHIFT_COORDS",
    "E",
    "ELSE_CORRELATED_ERROR",
}
BASIS = {
    "M": "Z",
    "MX": "X",
    "MY": "Y",
    "MR": "Z",
    "MRX": "X",
    "MRY": "Y",
    "MXX": "X",
    "MYY": "Y",
    "MZZ": "Z",
    "R": "Z",
    "RX": "X",
    "RY": "Y",
}
ANTI = {"X": "Z", "Y": "X", "Z": "X"}  # a Pauli that anticommutes with the key
PAULI2 = [a + b for a in "IXYZ" for b in "IXYZ"][1:]  # the order of PAULI_CHANNEL_2


def atoms(circuit):
    """(name, targets, args) of each atom of the unrolled circuit: a target, a pair or a Pauli
    product, and whole instructions for E and the annotations.
    """
    for ins in circuit.flattened():
        groups = [ins.targets_copy()] if ins.name in WHOLE else ins.target_groups()
        for group in groups:
            yield ins.name, [t for t in group if not t.is_combiner], ins.gate_args_copy()


def net_pauli(targets):
    """The Pauli product of the targets, up to its phase, as {qubit: 'X', 'Y' or 'Z'}."""
    bits = {}
    for t in targets:
        bits[t.value] = bits.get(t.value, 0) ^ {"X": 1, "Z": 2, "Y": 3}[t.pauli_type]
    return {q: "_XZY"[b] for q, b in bits.items() if b}


class Forward:
    """One forward run of a circuit without its noise, with many errors in separate instances."""

    def __init__(self, circuit):
        self.circuit, self.aux = circuit, circuit.num_qubits + 1
        self.steps, self.instances = [], 0

    def do(self, name, targets=(), args=()):
        self.steps.append(stim.CircuitInstruction(name, targets, args))

    def forget(self, qubits):
        """Remove all errors from qubits that were reset.

        Stim leaves the part that commutes with the reset's basis, such as a Z after R; it is a
        stabilizer, so it flips only what the coin of that reset flips anyway.
        """
        self.do("RX", qubits)
        self.do("R", qubits)

    def inject(self, paulis, instance=None):
        """Put the errors {qubit: Pauli} into a new instance (or an old one) at this point of the
        circuit.
        """
        if instance is None:
            instance = self.instances
            self.instances += 1
        self.steps.append((instance, paulis))
        return instance

    def run(self):
        """The set of output bits flipped in each instance."""
        sim = stim.FlipSimulator(
            batch_size=max(1, self.instances),
            num_qubits=self.aux + 1,
            disable_stabilizer_randomization=True,
        )
        for step in self.steps:
            if isinstance(step, tuple):
                for qubit, pauli in step[1].items():
                    sim.set_pauli_flip(pauli, qubit_index=qubit, instance_index=step[0])
            else:
                sim.do(step)
        d, k = self.circuit.num_detectors, self.circuit.num_observables
        flips = np.zeros((d + k, sim.batch_size), bool)
        flips[: sim.num_detectors] = sim.get_detector_flips()
        flips[d : d + sim.num_observables] = sim.get_observable_flips()
        return [frozenset(np.flatnonzero(flips[:, i]).tolist()) for i in range(self.instances)]


class Truth:
    """What each error of a circuit flips.

    pairs:    [(noise atom, qubit, set flipped by X, set flipped by Z)], in execution order
    rec:      [set flipped by a flip of the measurement result]
    coins:    the distinct non-empty sets flipped by the stabilizers after resets and measurements
    channels: [[(probability, set)]]: independent noise sources, each with its disjoint outcomes
        other than "nothing"
    """

    def __init__(self, circuit):
        run = Forward(circuit)
        pairs, rec, coins, channels, chain = [], [], [], [], None
        coins += [run.inject({q: "Z"}) for q in range(circuit.num_qubits)]
        noise_atoms = 0

        def flipped_record(errors, then=lambda: None):
            """An instance with `errors` before and nothing after the operation `then`."""
            i = run.inject(errors)
            then()
            run.inject(dict.fromkeys(errors, "I"), i)
            return i

        for name, targets, args in atoms(circuit):
            qubits = [t.value for t in targets if t.is_qubit_target or t.pauli_type != "I"]
            if name in (
                "X_ERROR",
                "Y_ERROR",
                "Z_ERROR",
                "DEPOLARIZE1",
                "DEPOLARIZE2",
                "PAULI_CHANNEL_1",
                "PAULI_CHANNEL_2",
                "E",
                "ELSE_CORRELATED_ERROR",
                "HERALDED_ERASE",
                "HERALDED_PAULI_CHANNEL_1",
            ):
                for q in qubits:
                    pairs.append((noise_atoms, q, run.inject({q: "X"}), run.inject({q: "Z"})))
                noise_atoms += 1
                if name in ("E", "ELSE_CORRELATED_ERROR"):
                    if name == "E" or chain is None:
                        chain = [1.0]
                        channels.append([])
                        chain.append(channels[-1])
                    chain[1].append((chain[0] * args[0], run.inject(net_pauli(targets))))
                    chain[0] *= 1 - args[0]
                elif name.startswith("HERALDED"):
                    p = [args[0] / 4] * 4 if name == "HERALDED_ERASE" else args
                    herald = [
                        run.inject({run.aux: "X", **({} if e == "I" else {qubits[0]: e})})
                        for e in "IXYZ"
                    ]
                    alone = run.inject({run.aux: "X"})
                    run.do("M", [run.aux])
                    for i in [*herald, alone]:
                        run.inject({run.aux: "I"}, i)
                    channels.append(list(zip(p, herald)))
                    rec.append(alone)
                else:
                    if len(name) == 7:
                        outcomes = [(args[0], name[0])]
                    elif name.endswith("1"):
                        outcomes = list(
                            zip([args[0] / 3] * 3 if name == "DEPOLARIZE1" else args, "XYZ")
                        )
                    else:
                        outcomes = list(
                            zip([args[0] / 15] * 15 if name == "DEPOLARIZE2" else args, PAULI2)
                        )
                    channels.append(
                        [
                            (p, run.inject({q: e for q, e in zip(qubits, error) if e != "I"}))
                            for p, error in outcomes
                        ]
                    )
            elif name == "MPAD":
                rec.append(flipped_record({run.aux: "X"}, lambda: run.do("M", [run.aux])))
            elif name in ("I_ERROR", "II_ERROR"):
                pass
            elif name in BASIS or name == "MPP":
                product = (
                    net_pauli(targets) if name == "MPP" else dict.fromkeys(qubits, BASIS[name])
                )
                operation = stim.CircuitInstruction(
                    name, stim.target_combined_paulis(targets) if name == "MPP" else targets
                )
                if name[0] == "R":
                    run.steps.append(operation)
                    run.forget(qubits)
                elif product:
                    q, pauli = next(iter(product.items()))
                    rec.append(
                        flipped_record({q: ANTI[pauli]}, lambda: run.steps.append(operation))
                    )
                    if name[:2] == "MR":
                        run.forget(qubits)
                else:  # the measured product is the identity: only the record itself can flip
                    rec.append(flipped_record({run.aux: "X"}, lambda: run.do("M", [run.aux])))
                coins.append(run.inject(product))
            else:
                if name in ("SPP", "SPP_DAG"):
                    targets = stim.target_combined_paulis(targets)
                run.do(name, targets, args)
            if args and args[0] and (name in BASIS or name in ("MPP", "MPAD")):
                channels.append([(args[0], rec[-1])])

        flips = run.run()
        self.pairs = [(a, q, flips[x], flips[z]) for a, q, x, z in pairs]
        self.rec = [flips[i] for i in rec]
        self.coins = {flips[i] for i in coins} - {frozenset()}
        self.channels = [[(p, flips[i]) for p, i in c] for c in channels]


ONE = [n for n, g in stim.gate_data().items() if g.is_unitary and g.is_single_qubit_gate]
TWO = [n for n, g in stim.gate_data().items() if g.is_unitary and g.is_two_qubit_gate]


class RandomCircuit:
    """Random circuit text over Stim's whole instruction set."""

    def __init__(self, rng, qubits=5, probability=lambda rng: rng.uniform(0, 1)):
        self.rng, self.qubits, self.p = rng, qubits, probability
        self.records = 0  # measurement results so far, at least

    def pick(self, options):
        return options[self.rng.integers(len(options))]

    def some(self, count):
        return self.rng.permutation(self.qubits)[:count].tolist()

    def product(self):
        """A Hermitian Pauli product as text, sometimes with a repeated factor."""
        factors = [f"{self.pick('XYZ')}{q}" for q in self.some(self.rng.integers(1, 4))]
        if self.rng.random() < 0.2:
            factors.append(self.pick(factors))
        return "*".join(("!" if self.rng.random() < 0.2 else "") + f for f in factors)

    def disjoint(self, count):
        """Probabilities of disjoint outcomes, often 0."""
        p = self.rng.dirichlet(np.ones(count + 1))[:count] * (self.rng.random(count) < 0.6)
        return ",".join(f"{x:.6g}" for x in p)

    def line(self):
        rng, r = self.rng, self.rng.random()
        targets = " ".join(map(str, self.some(rng.integers(1, 4))))
        pair = "{} {}".format(*self.some(2))
        noisy = f"({self.p(rng):.17g})" if rng.random() < 0.5 else ""
        inverted = " ".join(("!" if rng.random() < 0.2 else "") + t for t in targets.split())
        if r < 0.10:
            return f"{self.pick(ONE)} {targets}"
        if r < 0.32:
            return f"{self.pick(TWO)} {pair}" + (
                " {} {}".format(*self.some(2)) if rng.random() < 0.3 else ""
            )
        if r < 0.35:
            return f"{self.pick(['SPP', 'SPP_DAG'])} {self.product()}"
        if r < 0.43:
            self.records += len(targets.split())
            return f"{self.pick(['M', 'MX', 'MY', 'MR', 'MRX', 'MRY'])}{noisy} {inverted}"
        if r < 0.46:
            return f"{self.pick(['R', 'RX', 'RY'])} {targets}"
        if r < 0.50:
            self.records += 1
            return f"{self.pick(['MXX', 'MYY', 'MZZ'])}{noisy} {pair}"
        if r < 0.54:
            self.records += 2
            return f"MPP{noisy} {self.product()} {self.product()}"
        if r < 0.55:
            self.records += 2
            return f"MPAD{noisy} 0 1"
        if r < 0.60:
            q = targets.split()[0]
            bit = (
                f"rec[-{rng.integers(1, self.records + 1)}]"
                if self.records and rng.random() < 0.9
                else "sweep[1]"
            )
            name = self.pick(["CX", "CY", "CZ", "XCZ", "YCZ", "CZ"])
            return (
                f"{name} {q} {bit}"
                if name in ("XCZ", "YCZ") or name == "CZ" and rng.random() < 0.5
                else f"{name} {bit} {q}"
            )
        if r < 0.66:
            return f"{self.pick(['X_ERROR', 'Y_ERROR', 'Z_ERROR', 'DEPOLARIZE1'])}({self.p(rng):.17g}) {targets}"
        if r < 0.72:
            return f"DEPOLARIZE2({self.p(rng):.17g}) {pair}"
        if r < 0.75:
            return f"PAULI_CHANNEL_1({self.disjoint(3)}) {targets}"
        if r < 0.78:
            return f"PAULI_CHANNEL_2({self.disjoint(15)}) {pair}"
        if r < 0.82:
            name = "E" if rng.random() < 0.5 else "ELSE_CORRELATED_ERROR"
            return f"{name}({self.p(rng):.17g}) " + " ".join(
                f"{self.pick('XYZ')}{q}" for q in targets.split()
            )
        if r < 0.84:
            self.records += len(targets.split())
            return f"HERALDED_ERASE({self.p(rng):.17g}) {targets}"
        if r < 0.86:
            self.records += len(targets.split())
            return f"HERALDED_PAULI_CHANNEL_1({self.disjoint(4)}) {targets}"
        if r < 0.87:
            return self.pick(
                [
                    "TICK",
                    "SHIFT_COORDS(1,2)",
                    "QUBIT_COORDS(3) 1",
                    "I_ERROR(0.1) 0",
                    "II_ERROR(0.1,0.2) 1 0",
                    "I_ERROR 2",
                ]
            )
        recs = [
            f"rec[-{k + 1}]" for k in rng.permutation(min(self.records, 12))[: rng.integers(0, 4)]
        ]
        if r < 0.96:
            return "DETECTOR(1, 2) " + " ".join(recs)
        paulis = [f"{self.pick('XYZ')}{q}" for q in self.some(rng.integers(0, 3))]
        return f"OBSERVABLE_INCLUDE({rng.integers(3)}) " + " ".join(recs + paulis)

    def block(self, length, depth=0):
        lines = []
        for _ in range(length):
            if depth < 2 and self.rng.random() < 0.05:
                before = self.records
                body = self.block(6, depth + 1)
                lines.append(f"REPEAT {self.rng.integers(1, 4)} {{\n{body}\n}}")
                self.records = max(self.records, before)
            else:
                lines.append(self.line())
        return "\n".join(lines)
