"""An independent reference for NearCliffordSampler: the exact law of all measurement results of a
small circuit.

It evolves the density matrix of n qudits, whose levels are 0, 1, leaked from 0, leaked from 1 and
lost, and applies every instruction as a set of Kraus operators, once for each history of
measurement results. It has its own parser and takes the unitary matrices from Stim. No code or
table of the engine is used.
"""

import itertools
import re

import numpy as np
import stim

I2 = np.eye(2)
PAULI = {"X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
# The +1 and the -1 eigenstate of each Pauli.
BASIS = {
    "Z": (np.array([1, 0]), np.array([0, 1])),
    "X": (np.array([1, 1]) / 2**0.5, np.array([1, -1]) / 2**0.5),
    "Y": (np.array([1, 1j]) / 2**0.5, np.array([1, -1j]) / 2**0.5),
}
ALIASES = {"CNOT": "CX", "ZCX": "CX", "MZ": "M", "MRZ": "MR", "RZ": "R", "CORRELATED_ERROR": "E"}


def parse(text):
    """The circuit as a flat list of (name, tag, args, targets), with REPEAT unrolled."""
    lines = [line.split("#")[0].strip() for line in text.split("\n")]

    def block(i):
        out = []
        while i < len(lines):
            line = lines[i]
            i += 1
            if line == "}":
                break
            if line.startswith("REPEAT"):
                body, i = block(i)
                out += body * int(line.split()[1])
            elif line:
                name, tag, args, targets = re.fullmatch(
                    r"(\w+)(?:\[(\w+)\])?(?:\(([^)]*)\))?\s*(.*)", line
                ).groups()
                args = [float(x) for x in args.split(",")] if args else []
                out.append((ALIASES.get(name, name), tag, args, targets.split()))
        return out, i

    return block(0)[0]


def stim_unitary(name):
    """Stim has these in single precision. Their entries are made of 0, 1/2, 1/sqrt(2) and 1."""
    exact = np.array([0, 0.5, 0.5**0.5, 1, -0.5, -(0.5**0.5), -1])
    snap = lambda x: exact[np.abs(x[..., None] - exact).argmin(axis=-1)]
    u = stim.gate_data(name).unitary_matrix
    return snap(u.real) + 1j * snap(u.imag)


def controlled(unitary):
    """A gate on (control, others), with the control as the lowest bit."""
    n = 2 * len(unitary)
    full = np.eye(n, dtype=complex)
    full[1::2, 1::2] = unitary
    return full


class Oracle:
    def __init__(
        self,
        text,
        transitions=None,
        leaked_readout=(0.5, 0.5, 0.5),
        reset_restores_lost=False,
        levels=5,
    ):
        self.program = parse(text)
        self.transitions = {name: np.array(m, float) for name, m in (transitions or {}).items()}
        self.readout = leaked_readout
        self.restores_lost = reset_restores_lost
        self.L = levels
        qubits = [
            int(q)
            for _, _, _, ts in self.program
            for t in ts
            for q in re.findall(r"(?<![\w\[-])[!XYZ]*(\d+)", t)
        ]
        self.n = max(qubits, default=0) + 1
        # The branches: rows of `records` (measurement results) and `fired` (whether the current
        # chain of correlated errors had an error), and for each an unnormalised density matrix with
        # one index per qubit for rows, then for columns.
        self.rho = np.zeros((1,) + (levels,) * (2 * self.n), complex)
        self.rho[(0,) * (2 * self.n + 1)] = 1
        self.records = np.zeros((1, 0), int)
        self.fired = np.zeros(1, int)
        self.detectors, self.observables = [], {}
        for instruction in self.program:
            self.run(*instruction)

    def law(self):
        """Probability by (results, detectors, observables), as a string of bits."""
        out = {}
        d = self.L**self.n
        for record, rho in zip(self.records, self.rho):
            bits = list(record) + [sum(record[m] for m in ms) % 2 for ms in self.detectors]
            bits += [
                sum(record[m] for m in self.observables.get(k, [])) % 2
                for k in range(max(self.observables, default=-1) + 1)
            ]
            key = "".join(map(str, bits))
            out[key] = out.get(key, 0) + np.trace(rho.reshape(d, d)).real
        return out

    # Operators on one or several qudits are given as matrices whose lowest digit is the first
    # qudit.

    def embed(self, *factors):
        """An operator that acts on the levels 0 and 1 of all of its qudits, and is the identity if
        one is in another level.
        """
        small = factors[0]
        k = int(np.log2(len(small)))
        full = np.eye(self.L**k, dtype=complex)
        index = [
            sum(b * self.L**i for i, b in enumerate(bits[::-1]))
            for bits in itertools.product(range(2), repeat=k)
        ]
        full[np.ix_(index, index)] = small
        return full

    def sandwich(self, rho, op, qubits):
        """op rho op^dagger for all branches."""
        k, n, L = len(qubits), self.n, self.L
        op = op.reshape((L,) * (2 * k))  # its first index belongs to the last qudit
        for side, m in ((1, op), (1 + n, op.conj())):
            axes = [side + q for q in reversed(qubits)]
            rho = np.moveaxis(np.tensordot(m, rho, (range(k, 2 * k), axes)), range(k), axes)
        return rho

    def channel(self, kraus, qubits):
        self.rho = sum(self.sandwich(self.rho, k, qubits) for k in kraus)

    def measure(self, kraus, qubits, flip=0.0, invert=False):
        """kraus[r] is the list of Kraus operators for the result r, which is then flipped with
        probability `flip`.
        """
        parts = [sum(self.sandwich(self.rho, k, qubits) for k in ks) for ks in kraus]
        parts = [(1 - flip) * parts[0] + flip * parts[1], (1 - flip) * parts[1] + flip * parts[0]]
        if invert:
            parts.reverse()
        self.rho = np.concatenate(parts)
        b = len(self.records)
        self.records = np.hstack([np.vstack([self.records] * 2), np.repeat([[0], [1]], b, axis=0)])
        self.fired = np.concatenate([self.fired] * 2)
        self.prune()

    def prune(self):
        weight = np.einsum(
            "bii->b", self.rho.reshape(len(self.rho), self.L**self.n, self.L**self.n)
        ).real
        keep = weight > 1e-13
        self.rho, self.records, self.fired = self.rho[keep], self.records[keep], self.fired[keep]

    def level(self, to, frm):
        op = np.zeros((self.L, self.L), complex)
        op[to, frm] = 1
        return op

    def state(self, basis, r):
        out = np.zeros(self.L, complex)
        out[:2] = BASIS[basis][r]
        return out

    def readouts(self):
        """(level, result, probability) for the levels outside 0 and 1"""
        return [
            (l, r, p if r else 1 - p)
            for l, p in zip(range(2, self.L), self.readout)
            for r in (0, 1)
        ]

    def product(self, text):
        """(Pauli matrix, qubits, inverted) for X1*Y2*..."""
        factors = [(f.lstrip("!")[0], int(f.lstrip("!")[1:])) for f in text.split("*")]
        qubits = sorted({q for _, q in factors})
        total = np.eye(2 ** len(qubits), dtype=complex)
        for p, q in factors:
            total = total @ np.kron(
                np.kron(np.eye(2 ** (len(qubits) - 1 - qubits.index(q))), PAULI[p]),
                np.eye(2 ** qubits.index(q)),
            )
        return total, qubits, text.count("!") % 2 == 1

    def rotate(self, pauli, qubits, angle):
        self.channel(
            [
                self.embed(
                    np.cos(np.pi * angle / 2) * np.eye(len(pauli))
                    - 1j * np.sin(np.pi * angle / 2) * pauli
                )
            ],
            qubits,
        )

    def leak(self, p):
        """Kraus operators of LEAKAGE(p)."""
        return [
            np.diag([(1 - p) ** 0.5] * 2 + [1] * (self.L - 2)),
            p**0.5 * self.level(2, 0),
            p**0.5 * self.level(3, 1),
        ]

    def paulis(self, probabilities, qubits):
        """A channel that applies one of several Pauli strings, such as "IXZ", or none."""
        strings = []
        for string, p in probabilities:
            matrix = np.eye(1)
            for c in string:
                matrix = np.kron(PAULI.get(c, I2), matrix)
            strings.append((matrix, p))
        nothing = max(0.0, 1 - sum(p for _, p in strings))
        self.channel(
            [nothing**0.5 * np.eye(self.L ** len(qubits))]
            + [p**0.5 * self.embed(m) for m, p in strings if p > 0],
            qubits,
        )

    def run(self, name, tag, args, targets):
        if name in ("TICK", "QUBIT_COORDS", "SHIFT_COORDS", "I_ERROR", "II_ERROR"):
            return
        p = args[0] if args else 0.0
        if name == "DETECTOR":
            now = self.records.shape[1]
            self.detectors.append([now + int(t[4:-1]) for t in targets])
        elif name == "OBSERVABLE_INCLUDE":
            now = self.records.shape[1]
            self.observables.setdefault(int(p), []).extend(now + int(t[4:-1]) for t in targets)
        elif name in ("E", "ELSE_CORRELATED_ERROR"):
            self.correlated_error(name, p, targets)
        elif name in ("MPP", "SPP", "SPP_DAG", "TPP", "TPP_DAG", "R_PAULI"):
            for t in targets:
                pauli, qubits, inverted = self.product(t)
                if name == "MPP":
                    self.measure_product(pauli, qubits, p, inverted)
                else:
                    angle = {
                        "SPP": 0.5,
                        "SPP_DAG": -0.5,
                        "TPP": 0.25,
                        "TPP_DAG": -0.25,
                        "R_PAULI": p,
                    }[name]
                    self.rotate(pauli, qubits, -angle if inverted else angle)
        elif name == "MPAD":
            for t in targets:
                same, other = np.eye(self.L), np.zeros((self.L, self.L))
                self.measure([[other], [same]] if int(t) else [[same], [other]], [0], p)
        elif any(t.startswith(("rec", "sweep")) for t in targets):
            for a, b in zip(targets[::2], targets[1::2]):
                self.feedback(name, a, b)
        else:
            size = (
                3
                if name in ("CCX", "CCZ")
                else 2
                if name in TWO_QUBITS or self.is_pair(name)
                else 1
            )
            for i in range(0, len(targets), size):
                inverted = sum(t.startswith("!") for t in targets[i : i + size]) % 2 == 1
                self.on_qubits(
                    name, tag, args, [int(t.lstrip("!")) for t in targets[i : i + size]], inverted
                )

    @staticmethod
    def is_pair(name):
        try:
            return stim.gate_data(name).is_two_qubit_gate
        except IndexError:
            return False

    def measure_product(self, pauli, qubits, flip, invert):
        one = np.eye(len(pauli))
        # where not all of the qudits are in the levels 0 and 1; never the case here
        elsewhere = self.embed(0 * one)
        self.measure(
            [[self.embed((one + sign * pauli) / 2) - elsewhere] for sign in (1, -1)],
            qubits,
            flip,
            invert,
        )

    def feedback(self, name, a, b):
        bit, qubit = (a, b) if a.startswith(("rec", "sweep")) else (b, a)
        if bit.startswith("sweep") or qubit.startswith(("rec", "sweep")):
            return
        pauli = {"CX": "X", "XCZ": "X", "CZ": "Z", "CY": "Y", "YCZ": "Y"}[name]
        on = self.records[:, int(bit[4:-1])] == 1
        self.rho = np.where(
            on.reshape((-1,) + (1,) * (2 * self.n)),
            self.sandwich(self.rho, self.embed(PAULI[pauli]), [int(qubit)]),
            self.rho,
        )

    def correlated_error(self, name, p, targets):
        if name == "E":
            self.fired = np.zeros_like(self.fired)
            self.merge()
        qubits = [int(t[1:]) for t in targets]
        hit = self.rho
        for t, q in zip(targets, qubits):
            hit = self.sandwich(hit, self.embed(PAULI[t[0]]), [q])
        free = (self.fired == 0).reshape((-1,) + (1,) * (2 * self.n))
        self.rho = np.concatenate([np.where(free, 1 - p, 1) * self.rho, np.where(free, p, 0) * hit])
        self.records = np.vstack([self.records] * 2)
        self.fired = np.concatenate([self.fired, np.ones_like(self.fired)])
        self.merge()

    def merge(self):
        keys = np.hstack([self.records, self.fired[:, None]])
        unique, where = np.unique(keys, axis=0, return_inverse=True)
        rho = np.zeros((len(unique),) + self.rho.shape[1:], complex)
        np.add.at(rho, where.reshape(-1), self.rho)
        self.rho, self.records, self.fired = rho, unique[:, :-1], unique[:, -1]
        self.prune()

    def on_qubits(self, name, tag, args, q, inverted):
        L = self.L
        p = args[0] if args else 0.0
        if name in ("M", "MX", "MY", "MR", "MRX", "MRY", "R", "RX", "RY"):
            basis = name[-1] if name[-1] in "XY" else "Z"
            up, down = self.state(basis, 0), self.state(basis, 1)
            resets, records = "R" in name, "M" in name
            kraus = [[np.outer(up, up.conj())], [np.outer(up if resets else down, down.conj())]]
            for level, r, weight in self.readouts():
                restored = resets and (level < 4 or self.restores_lost)
                kraus[r].append(
                    weight**0.5
                    * (np.outer(up, np.eye(L)[level]) if restored else self.level(level, level))
                )
            if records:
                self.measure(kraus, q, p, inverted)
            else:
                self.channel(kraus[0] + kraus[1], q)
        elif name in ("MXX", "MYY", "MZZ"):
            self.measure_product(np.kron(PAULI[name[1]], PAULI[name[1]]), q, p, inverted)
        elif name in ("X_ERROR", "Y_ERROR", "Z_ERROR"):
            self.paulis([(name[0], p)], q)
        elif name == "DEPOLARIZE1":
            self.paulis([(c, p / 3) for c in "XYZ"], q)
        elif name == "PAULI_CHANNEL_1":
            self.paulis(zip("XYZ", args), q)
        elif name == "DEPOLARIZE2":
            self.paulis([(a + b, p / 15) for a in "IXYZ" for b in "IXYZ" if a + b != "II"], q)
        elif name == "PAULI_CHANNEL_2":
            self.paulis(zip([a + b for a in "IXYZ" for b in "IXYZ"][1:], args), q)
        elif name in ("HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1"):
            ps = [p / 4] * 4 if name == "HERALDED_ERASE" else args
            hit = [w**0.5 * self.embed(PAULI.get(c, I2)) for c, w in zip("IXYZ", ps)]
            self.measure([[max(0.0, 1 - sum(ps)) ** 0.5 * np.eye(L)], hit], q)
        elif name in ("T", "T_DAG", "R_X", "R_Y", "R_Z"):
            angle = {"T": 0.25, "T_DAG": -0.25}.get(name, p)
            self.rotate(PAULI[name[-1] if name[-1] in "XY" else "Z"], q, angle)
        elif name in ("R_XX", "R_YY", "R_ZZ"):
            self.rotate(np.kron(PAULI[name[-1]], PAULI[name[-1]]), q, p)
        elif name == "CH" and L == 2:
            self.channel([controlled(np.array([[1, 1], [1, -1]]) / 2**0.5)], q)
        elif name == "CCZ" and L == 2:
            self.channel([np.diag([1, 1, 1, 1, 1, 1, 1, -1])], q)
        elif name == "CCX" and L == 2:
            self.channel([controlled(controlled(PAULI["X"]))], q)
        elif name in ("CH", "CCX", "CCZ"):
            # With leaked qubits the decomposition matters. This is the one that Clifft documents.
            for gate, args, on in decomposition(name, q):
                self.on_qubits(gate, None, args, on, False)
        elif name == "HERALD_LEAKAGE_EVENT":
            leaked = np.diag([0.0, 0, 1, 1, 0][:L])
            self.measure([[np.eye(L) - leaked], [leaked]], q)
        elif name == "LEAKAGE":
            self.channel(self.leak(p), q)
        elif name == "LEVEL_TRANSITION":
            t = np.zeros((L, L))
            given = self.transitions[tag]
            t[: len(given), : len(given)] = given
            kraus = [
                t[to, frm] ** 0.5 * self.level(to, frm)
                for to in range(L)
                for frm in range(L)
                if t[to, frm] > 0
            ]
            self.channel(kraus + [np.diag(np.maximum(0, 1 - t.sum(axis=0)) ** 0.5)], q)
        elif name == "LEAKAGE_INTERACTION":
            source = np.diag([0.0, 0, 1, 1, 0][:L])
            px, py, pz, spread = args
            hit = [(max(0.0, 1 - px - py - pz) ** 0.5, I2)] + [
                (w**0.5, PAULI[c]) for c, w in zip("XYZ", args)
            ]
            # The source is the first qudit, the lowest digit.
            self.channel(
                [np.kron(np.eye(L), np.eye(L) - source)]
                + [np.kron(w * self.embed(m), source) for w, m in hit if w > 0],
                q,
            )
            self.channel(
                [np.kron(np.eye(L), np.eye(L) - source)]
                + [np.kron(k, source) for k in self.leak(spread)],
                q,
            )
        else:
            self.channel([self.embed(stim_unitary(name))], q)


TWO_QUBITS = {
    "DEPOLARIZE2",
    "PAULI_CHANNEL_2",
    "R_XX",
    "R_YY",
    "R_ZZ",
    "CH",
    "LEAKAGE_INTERACTION",
    "MXX",
    "MYY",
    "MZZ",
}


def decomposition(name, q):
    if name == "CH":
        return [("R_Y", [0.25], [q[1]]), ("CX", [], q), ("R_Y", [-0.25], [q[1]])]
    a, b, c = q
    t = lambda *on: [("T", [], [x]) for x in on]
    t_dag, cx = lambda x: ("T_DAG", [], [x]), lambda x, y: ("CX", [], [x, y])
    ccz = (
        t(a, b, c)
        + [cx(a, b), t_dag(b), cx(a, b), cx(a, c), t_dag(c), cx(b, c)]
        + t(c)
        + [cx(a, c), t_dag(c), cx(b, c)]
    )
    return ccz if name == "CCZ" else [("H", [], [c])] + ccz + [("H", [], [c])]
