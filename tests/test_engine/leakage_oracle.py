"""Oracles for the tests of the leakage sampler.

They share no code with it: gates are Stim's unitary matrices, and texts are read here.

exact_law simulates a small circuit with density matrices and returns the probability of every
output. What is leaked is a classical state besides the density matrix; a qubit that leaks is traced
out.

pattern_circuit writes one particular course of events in a large circuit as a noiseless Stim
circuit.
"""

import re

import numpy as np
import stim

PAULI = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}
FLIPS = {"X_ERROR": "X", "Y_ERROR": "Y", "Z_ERROR": "Z"}
MEASURE = {"M": "Z", "MZ": "Z", "MX": "X", "MY": "Y", "MR": "Z", "MRX": "X", "MRY": "Y"}
RESET = {"R": "Z", "RX": "X", "RY": "Y"}
PAIRS = {"MXX": "X", "MYY": "Y", "MZZ": "Z"}
UNITARY = {
    name: gate
    for name, gate in stim.gate_data().items()
    if gate.is_unitary and not name.startswith("SPP")
}


def unitary_matrix(name):
    """Stim gives the matrix in single precision.

    All irrational entries of a gate are the same up to a phase, so normalizing it restores the full
    precision.
    """
    u = UNITARY[name].unitary_matrix.astype(complex)
    return u / np.sqrt(np.trace(u @ u.conj().T).real / len(u))


MATRIX = {name: unitary_matrix(name) for name in UNITARY}
TO_ZERO = {"X": "H", "Y": "H_YZ", "Z": "I"}  # gates that map a basis to Z, and Z back to it
LINE = re.compile(r"\s*(\w+)(?:\[([^]]*)\])?(?:\(([^)]*)\))?([^#]*)")


def instructions(text):
    """(line, name, tag, arguments, targets), with REPEAT unrolled. Targets are strings."""
    lines = [(i + 1, line) for i, line in enumerate(text.split("\n")) if line.split("#")[0].strip()]

    def block(i):
        out = []
        while i < len(lines) and lines[i][1].strip() != "}":
            number, line = lines[i]
            name, tag, args, rest = LINE.match(line).groups()
            if name == "REPEAT":
                body, i = block(i + 1)
                out += body * int(rest.split()[0])
            else:
                out.append(
                    (
                        number,
                        name,
                        tag,
                        [float(a) for a in args.split(",")] if args else [],
                        rest.split(),
                    )
                )
            i += 1
        return out, i

    return block(0)[0]


def outputs(program):
    """For every output (detectors, then observables) the set of its measurement results, and their
    total number.
    """
    detectors, observables, records = [], {}, 0
    for _, name, _, args, targets in program:
        if name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            mask = 0
            for t in targets:
                mask ^= 1 << records - int(t[5:-1])
            if name == "DETECTOR":
                detectors.append(mask)
            else:
                observables[int(args[0])] = observables.get(int(args[0]), 0) ^ mask
        elif name in PAIRS:
            records += len(targets) // 2
        elif (
            name in MEASURE
            or name in ("MPP", "MPAD", "HERALD_LEAKAGE_EVENT")
            or name.startswith("HERALDED")
        ):
            records += len(targets)
    return (
        detectors + [observables.get(k, 0) for k in range(max(observables, default=-1) + 1)],
        len(detectors),
        records,
    )


def noiseless(program):
    circuit = stim.Circuit()
    for _, name, _, _, targets in program:
        if name in MEASURE or name in RESET or name in PAIRS:
            # One by one, for Stim collapses the targets of an MX or MY, also of consecutive ones,
            # in the order of the qubits.
            size = 2 if name in PAIRS else 1
            for i in range(0, len(targets), size):
                circuit.append_from_stim_program_text(
                    f"{name} {' '.join(targets[i : i + size])}\nTICK"
                )
        elif name in UNITARY or name in ("MPP", "MPAD", "SPP", "SPP_DAG"):
            circuit.append_from_stim_program_text(f"{name} {' '.join(targets)}")
        elif name.startswith("HERALD"):
            circuit.append_from_stim_program_text("MPAD" + " 0" * len(targets))
    return circuit


def reference(program):
    """The results of the noiseless shot in which every random one is 0, one after the other, as
    bits of an integer.
    """
    return sum(int(b) << i for i, b in enumerate(noiseless(program).reference_sample()))


def read_outputs(records, masks, reference):
    """The outputs of an array of measurement results (integers), relative to the reference."""
    out = np.zeros(len(records), np.int64)
    for i, mask in enumerate(masks):
        out |= (np.bitwise_count(np.uint64(mask) & (records ^ np.uint64(reference))) & 1).astype(
            np.int64
        ) << i
    return out


class DensityMatrices:
    """The state of a noisy circuit with leakage: unnormalized density matrices, one for every value
    of the classical data: the set of leaked qubits, whether an E of the current chain has happened,
    and the measurement results.
    """

    def __init__(self, qubits):
        self.n, self.lifted = qubits, {}
        rho = np.zeros((1, 2**qubits, 2**qubits), complex)
        rho[0, 0, 0] = 1
        self.parts = {(0, False): (np.zeros(1, np.uint64), rho)}

    def lift(self, matrix, qubits):
        """A matrix on some qubits (the first one is the lowest bit, as in Stim) as a matrix on all."""
        rest = [q for q in range(self.n) if q not in qubits]
        full = np.kron(np.eye(2 ** len(rest)), matrix).reshape((2,) * (2 * self.n))
        order = (list(qubits) + rest)[::-1]  # which qubit the axes of `full` belong to
        axes = [order.index(q) for q in reversed(range(self.n))]
        return full.transpose(axes + [self.n + a for a in axes]).reshape(2**self.n, 2**self.n)

    def pauli(self, factors):
        """The product of [(letter, qubit)]."""
        out = np.eye(2**self.n, dtype=complex)
        for letter, q in factors:
            if (letter, q) not in self.lifted:
                self.lifted[letter, q] = self.lift(PAULI[letter], [q])
            out = out @ self.lifted[letter, q]
        return out

    def replace(self, step):
        """step(leaked, happened, records, rho) returns a list of (leaked, happened, records, rho).

        Equal ones are added.
        """
        new = {}
        for (leaked, happened), (records, rho) in self.parts.items():
            for a, b, r, m in step(leaked, happened, records, rho):
                new.setdefault((a, b), []).append((r, m))
        self.parts = {}
        for key, pieces in new.items():
            records, where = np.unique(np.concatenate([r for r, _ in pieces]), return_inverse=True)
            rho = np.zeros((len(records), 2**self.n, 2**self.n), complex)
            np.add.at(rho, where, np.concatenate([m for _, m in pieces]))
            keep = np.einsum("kii->k", rho).real > 1e-15
            if keep.any():
                self.parts[key] = records[keep], rho[keep]

    def unitary(self, matrix, qubits):
        hit = sum(1 << q for q in qubits)
        self.replace(lambda s, h, r, m: [(s, h, r, m if s & hit else matrix @ m @ matrix.conj().T)])

    def channel(self, outcomes, qubits):
        """outcomes: [(probability, [(letter, qubit)])], exclusive.

        Dropped as a whole if one of the qubits is leaked.
        """
        hit = sum(1 << q for q in qubits)

        def step(s, h, r, m):
            if s & hit:
                return [(s, h, r, m)]
            new = (1 - sum(p for p, _ in outcomes)) * m
            for p, factors in outcomes:
                e = self.pauli(factors)
                new = new + p * e @ m @ e.conj().T
            return [(s, h, r, new)]

        self.replace(step)

    def emptied(self, m, q):
        """Qubit q is traced out and put into |0>."""
        zero, lower = (
            self.lift(np.diag([1.0, 0]), [q]),
            self.lift(np.array([[0, 1.0], [0, 0]]), [q]),
        )
        return zero @ m @ zero + lower @ m @ lower.T

    def leak(self, q, p):
        def step(s, h, r, m):
            if s >> q & 1:
                return [(s, h, r, m)]
            return [(s, h, r, (1 - p) * m), (s | 1 << q, h, r, p * self.emptied(m, q))]

        self.replace(step)

    def return_(self, q, to_zero, to_one):
        x = self.pauli([("X", q)])

        def step(s, h, r, m):
            if not s >> q & 1:
                return [(s, h, r, m)]
            back = s & ~(1 << q)
            return [
                (back, h, r, to_zero * m + to_one * x @ m @ x),
                (s, h, r, (1 - to_zero - to_one) * m),
            ]

        self.replace(step)

    def measure(self, observable, qubits, record, flip, leaked_one=0.5, inverted=False):
        """The result is record number `record`.

        A leaked qubit reads 1 with probability leaked_one.
        """
        hit, bit = sum(1 << q for q in qubits), np.uint64(1 << record)

        def step(s, h, r, m):
            if s & hit:
                results = [(1 - leaked_one) * m, leaked_one * m]
            else:
                results = [
                    p @ m @ p
                    for p in ((np.eye(len(observable)) + sign * observable) / 2 for sign in (1, -1))
                ]
            if inverted:
                results.reverse()
            zero, one = results
            return [
                (s, h, r, (1 - flip) * zero + flip * one),
                (s, h, r | bit, (1 - flip) * one + flip * zero),
            ]

        self.replace(step)

    def reset(self, q, basis):
        u = self.lift(MATRIX[TO_ZERO[basis]], [q])
        self.replace(
            lambda s, h, r, m: [(s & ~(1 << q), h, r, u @ self.emptied(m, q) @ u.conj().T)]
        )

    def correlated_error(self, p, factors, first):
        def step(s, h, r, m):
            h = h and not first
            if h:
                return [(s, h, r, m)]
            e = self.pauli([(letter, q) for letter, q in factors if not s >> q & 1])
            return [(s, False, r, (1 - p) * m), (s, True, r, p * e @ m @ e.conj().T)]

        self.replace(step)


def pauli_factors(target):
    """The factors of a target such as X1*!Z2, and whether an odd number of them is inverted."""
    factors = target.split("*")
    return [(f.lstrip("!")[0], int(f.lstrip("!")[1:])) for f in factors], sum(
        f[0] == "!" for f in factors
    ) % 2 == 1


def exact_law(text, transitions=None, leaked_one=0.5):
    """{output: probability}.

    Bit i of an output is detector i, observable j is bit (number of detectors) + j, all relative to
    the noiseless circuit. `transitions` maps names to (probability to return as |0>, as |1>).
    """
    program = instructions(text)
    masks, _, _ = outputs(program)
    qubits = 1 + max(
        (
            int(q)
            for _, name, _, _, targets in program
            if name != "MPAD"
            for t in targets
            if "rec" not in t
            for q in re.findall(r"\d+", t)
        ),
        default=0,
    )
    state, record = DensityMatrices(qubits), 0
    for _, name, tag, args, targets in program:
        p = args[0] if args else 0.0
        if name in UNITARY and any("rec" in t for t in targets):
            for a, b in zip(targets[::2], targets[1::2]):
                q, k = (b, a) if "rec" in a else (a, b)
                letter = {"CX": "X", "XCZ": "X", "CY": "Y", "YCZ": "Y", "CZ": "Z"}[name]
                e, bit = state.pauli([(letter, int(q))]), np.uint64(1 << record - int(k[5:-1]))
                state.replace(
                    lambda s, h, r, m: [
                        (
                            s,
                            h,
                            r,
                            m
                            if s >> int(q) & 1
                            else np.where(((r & bit) > 0)[:, None, None], e @ m @ e.conj().T, m),
                        )
                    ]
                )
        elif name in UNITARY:
            size = 1 if UNITARY[name].is_single_qubit_gate else 2
            for i in range(0, len(targets), size):
                on = [int(t) for t in targets[i : i + size]]
                state.unitary(state.lift(MATRIX[name], on), on)
        elif name in ("SPP", "SPP_DAG"):
            for t in targets:
                factors, inverted = pauli_factors(t)
                sign = -1 if inverted != (name == "SPP_DAG") else 1
                u = (
                    (1 + 1j * sign) * np.eye(2**qubits) + (1 - 1j * sign) * state.pauli(factors)
                ) / 2
                state.unitary(u, [q for _, q in factors])
        elif name in MEASURE:
            for t in targets:
                q = int(t.lstrip("!"))
                state.measure(
                    state.pauli([(MEASURE[name], q)]), [q], record, p, leaked_one, t[0] == "!"
                )
                record += 1
                if name[:2] == "MR":
                    state.reset(q, MEASURE[name])
        elif name in PAIRS or name == "MPP":
            if name == "MPP":
                products = [pauli_factors(t) for t in targets]
            else:
                products = [
                    (
                        [(PAIRS[name], int(t.lstrip("!"))) for t in (a, b)],
                        (a[0] == "!") != (b[0] == "!"),
                    )
                    for a, b in zip(targets[::2], targets[1::2])
                ]
            for factors, inverted in products:
                assert not any(s >> q & 1 for s, _ in state.parts for _, q in factors), (
                    "a leaked qubit in a joint measurement"
                )
                state.measure(state.pauli(factors), [], record, p, inverted=inverted)
                record += 1
        elif name in RESET:
            for t in targets:
                state.reset(int(t), RESET[name])
        elif name == "MPAD":
            for t in targets:
                state.measure(np.eye(2**qubits), [], record, p, inverted=t == "1")
                record += 1
        elif name in FLIPS or name in ("DEPOLARIZE1", "PAULI_CHANNEL_1"):
            for t in targets:
                q = int(t)
                each = (
                    [p / 3] * 3
                    if name == "DEPOLARIZE1"
                    else args
                    if len(args) == 3
                    else [p * (FLIPS[name] == e) for e in "XYZ"]
                )
                state.channel([(x, [(e, q)]) for x, e in zip(each, "XYZ")], [q])
        elif name in ("DEPOLARIZE2", "PAULI_CHANNEL_2"):
            each = [p / 15] * 15 if name == "DEPOLARIZE2" else args
            for a, b in zip(targets[::2], targets[1::2]):
                a, b = int(a), int(b)
                state.channel(
                    [(x, [("IXYZ"[i // 4], a), ("IXYZ"[i % 4], b)]) for i, x in enumerate(each, 1)],
                    [a, b],
                )
        elif name in ("E", "ELSE_CORRELATED_ERROR"):
            state.correlated_error(p, [(t[0], int(t[1:])) for t in targets], name == "E")
        elif name.startswith("HERALDED"):
            for t in targets:
                q, each = int(t.lstrip("!")), [p / 4] * 4 if name == "HERALDED_ERASE" else args
                bit = np.uint64(1 << record)
                state.replace(
                    lambda s, h, r, m: [
                        (s, h, r, (1 - sum(each)) * m),
                        (
                            s,
                            h,
                            r | bit,
                            sum(
                                x * state.pauli([(e, q)]) @ m @ state.pauli([(e, q)])
                                for x, e in zip(each, "IXYZ")
                            ),
                        ),
                    ]
                )
                record += 1
        elif name == "LEAKAGE":
            for t in targets:
                state.leak(int(t), p)
        elif name == "LEVEL_TRANSITION":
            for t in targets:
                state.return_(int(t), *transitions[tag])
        elif name == "LEAKAGE_INTERACTION":
            for a, b in zip(targets[::2], targets[1::2]):
                a, b = int(a), int(b)
                before, state.parts = (
                    state.parts,
                    {k: v for k, v in state.parts.items() if k[0] >> a & 1 and not k[0] >> b & 1},
                )
                others = {k: v for k, v in before.items() if k not in state.parts}
                state.channel([(x, [(e, b)]) for x, e in zip(args, "XYZ")], [b])
                state.leak(b, args[3])
                pieces = [(*k, *v) for d in (others, state.parts) for k, v in d.items()]
                state.parts = {(0, False): (np.zeros(0, np.uint64), None)}
                state.replace(lambda *_: pieces)
        elif name == "HERALD_LEAKAGE_EVENT":
            for t in targets:
                state.replace(
                    lambda s, h, r, m: [(s, h, r | np.uint64((s >> int(t) & 1) << record), m)]
                )
                record += 1
        else:
            assert name in (
                "DETECTOR",
                "OBSERVABLE_INCLUDE",
                "TICK",
                "QUBIT_COORDS",
                "SHIFT_COORDS",
                "I_ERROR",
                "II_ERROR",
            ), name
    law, ref = {}, reference(program)
    for records, rho in state.parts.values():
        for out, probability in zip(
            read_outputs(records, masks, ref).tolist(), np.einsum("kii->k", rho).real.tolist()
        ):
            law[out] = law.get(out, 0.0) + probability
    return {out: probability for out, probability in law.items() if probability > 1e-13}


def pattern_circuit(program, leaks, errors, choices):
    """The circuit without randomness besides that of its measurements, for one course of events.

    leaks:   {(line, qubit)} that happen
    errors:  {(line, qubits): letters}: Pauli errors that happen unless one of the qubits is leaked
    choices: as for LeakageSampler.law
    """
    leaked, out, choice = set(), [], 0
    # an unused qubit
    coin = 1 + max(int(t) for _, name, _, _, targets in program if name in RESET for t in targets)
    for line, name, _, _, targets in program:
        if name in UNITARY:
            size = 1 if UNITARY[name].is_single_qubit_gate else 2
            for i in range(0, len(targets), size):
                if not leaked & set(targets[i : i + size]):
                    out.append(f"{name} {' '.join(targets[i : i + size])}")
        elif name in FLIPS or name.startswith(("DEPOLARIZE", "PAULI_CHANNEL")):
            size = 2 if name.endswith("2") else 1
            for i in range(0, len(targets), size):
                on = targets[i : i + size]
                if not leaked & set(on):
                    out += [
                        f"{e} {q}"
                        for e, q in zip(errors.get((line, tuple(map(int, on))), ""), on)
                        if e != "I"
                    ]
        elif name == "LEAKAGE":
            leaked |= {t for t in targets if (line, int(t)) in leaks}
        elif name == "LEVEL_TRANSITION":
            for t in targets:
                if t in leaked and choices[choice]:
                    leaked.remove(t)
                    out.append(f"R {t}" + (f"\nX {t}" if choices[choice] == 2 else ""))
                choice += 1
        elif name == "LEAKAGE_INTERACTION":
            for a, b in zip(targets[::2], targets[1::2]):
                if a in leaked and b not in leaked:
                    out.append(f"{'IXYZ'[choices[choice] & 3]} {b}")
                    leaked |= {b} if choices[choice] & 4 else set()
                choice += 1
        elif name in MEASURE:
            for t in targets:
                out.append(f"RX {coin}\nM {coin}" if t in leaked else f"{name} {t}")
                if t in leaked and name[:2] == "MR":
                    leaked.remove(t)
                    out.append(f"{name[1:]} {t}")
        elif name in RESET:
            leaked -= set(targets)
            out.append(f"{name} {' '.join(targets)}")
        else:
            assert name in ("DETECTOR", "OBSERVABLE_INCLUDE"), name
    return stim.Circuit("\n".join(out))


def sampled_space(circuit, masks, reference, shots, seed):
    """Outputs of shots of a pattern circuit, as integers.

    If their affine hull has dimension k, it is the whole output space except with probability 2^(k
    - shots).
    """
    records = circuit.compile_sampler(seed=seed).sample(shots)
    records = [
        int("".join("01"[b] for b in shot[::-1]), 2) ^ reference for shot in records.tolist()
    ]
    return [sum((r & mask).bit_count() % 2 << i for i, mask in enumerate(masks)) for r in records]
