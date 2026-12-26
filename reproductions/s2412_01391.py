"""Transversal logical Clifford gates on rotated surface codes with reconfigurable neutral atom
arrays (Chen, Chen, Lu, Pan 2024).

The state |+> of a rotated code goes through two logical S gates, and then all data qubits are
measured in the X basis. An S gate acts in the middle of a round of checks, between the second and
the third layer of CNOT gates. At this moment data qubits and ancillas together are in a code of
distance d that is not rotated and that can be folded along its diagonal: CZ gates connect the
qubits that lie on each other, and qubits on the diagonal have a gate S or S_DAG. `Program.s` acts
between two rounds, so this study has its own circuit. The noise is that of the circuits that the
authors published.

The decoder is the plain one of the paper, two matchings one after the other: first the Z checks,
and then the X checks, with the changes that the errors found in the first step make to them.
"""

import math

import numpy as np
import pymatching
import stim
from compare import Item, Study

# from a check to its data qubits, in half units
X_ORDER, Z_ORDER = [(-1, -1), (-1, 1), (1, -1), (1, 1)], [(-1, -1), (1, -1), (-1, 1), (1, 1)]


def rounds_of(circuit, d):
    """The kinds of the rounds: I for an ordinary one, S for one with the gate."""
    pad = "I" * (d // 2 + 2)
    return {
        "memory": "I" * (2 * d + 6),
        "far apart": pad + "S" + "I" * (d + 1) + "S" + pad,
        "close": pad + "SIIS" + pad,
        "near the ends": "IIS" + "I" * (d + 1) + "SII",
    }[circuit]


def build(circuit, d, p):
    # Doubled coordinates: data qubits at even places, checks at odd ones
    data = [(x, y) for x in range(0, 2 * d, 2) for y in range(0, 2 * d, 2)]
    checks = {"X": [], "Z": []}
    for x in range(-1, 2 * d, 2):
        for y in range(-1, 2 * d, 2):
            kind = "XZ"[(x - y) // 2 % 2]
            if (0 < x < 2 * d - 1 or kind == "X") and (0 < y < 2 * d - 1 or kind == "Z"):
                checks[kind].append((x, y))
    number = {place: i for i, place in enumerate(data + checks["X"] + checks["Z"])}
    ancillas = checks["X"] + checks["Z"]
    c = stim.Circuit()

    def gates(name, pairs, noise):
        c.append(name, [number[q] for pair in pairs for q in pair])
        c.append(noise, [number[q] for pair in pairs for q in pair], p)

    def cnots(step):
        pairs = []
        for kind, order in ("X", X_ORDER), ("Z", Z_ORDER):
            for x, y in checks[kind]:
                q = x + order[step][0], y + order[step][1]
                if q in number:
                    pairs.append(((x, y), q) if kind == "X" else (q, (x, y)))
        gates("CX", pairs, "DEPOLARIZE2")
        used = {q for pair in pairs for q in pair}
        c.append("DEPOLARIZE1", [number[q] for q in data if q not in used], p)

    def fold():
        inside = [(x, y) for x, y in number if 0 <= x <= 2 * d - 2 and 0 <= y <= 2 * d - 2]
        mirror = {(x, y): (2 * d - 2 - y, 2 * d - 2 - x) for x, y in inside}
        gates("CZ", [(q, mirror[q]) for q in inside if q < mirror[q]], "DEPOLARIZE2")
        gates("S", [(q,) for q in inside if q == mirror[q] and q[0] % 2 == 0], "DEPOLARIZE1")
        gates("S_DAG", [(q,) for q in inside if q == mirror[q] and q[0] % 2], "DEPOLARIZE1")
        c.append("DEPOLARIZE1", [number[q] for q in ancillas if q not in mirror], p)

    everything = range(len(number))
    c.append("R", everything)
    c.append("X_ERROR", everything, p)
    kinds = rounds_of(circuit, d)
    for t, kind in enumerate(kinds):
        if t:
            c.append("DEPOLARIZE1", range(len(data)), p)
        gates("H", [(q,) for q in checks["X"] + data * (t == 0)], "DEPOLARIZE1")
        for step in range(4):
            c.append("TICK")
            cnots(step)
            if kind == "S" and step == 1:
                c.append("TICK")
                fold()
        c.append("TICK")
        gates("H", [(q,) for q in checks["X"]], "DEPOLARIZE1")
        c.append("X_ERROR", [number[q] for q in ancillas], p)
        c.append("MR", [number[q] for q in ancillas])
        c.append("X_ERROR", [number[q] for q in ancillas], p)
        last = {q: i - len(ancillas) for i, q in enumerate(ancillas)}  # the outcomes of this round
        for x, y in ancillas if t else checks["X"]:
            compared = [last[x, y]] + [last[x, y] - len(ancillas)] * (t > 0)
            if (x, y) in checks["X"]:  # the gate has multiplied some X checks with Z checks
                if kind == "S" and x < 2 * d - 1:
                    compared.append(last[2 * d - 2 - y, 2 * d - 4 - x])
                if t and kinds[t - 1] == "S" and x == 1:
                    compared.append(last[2 * d - 2 - y, 2 * d - 1])
            c.append(
                "DETECTOR", [stim.target_rec(i) for i in compared], (x, y, t, (x, y) in checks["Z"])
            )
        c.append("TICK")
    gates("H", [(q,) for q in data], "DEPOLARIZE1")
    c.append("X_ERROR", range(len(data)), p)
    c.append("M", range(len(data)))
    last = {q: i - len(data) for i, q in enumerate(data)}
    for i, (x, y) in enumerate(checks["X"]):
        around = [last[x + a, y + b] for a, b in X_ORDER if (x + a, y + b) in last]
        c.append(
            "DETECTOR",
            [stim.target_rec(q) for q in [i - len(data) - len(ancillas), *around]],
            (x, y, len(kinds), 0),
        )
    c.append(
        "OBSERVABLE_INCLUDE",
        [stim.target_rec(last[x, 2 * (d // 2)]) for x in range(0, 2 * d, 2)],
        0,
    )
    return c


PAIRS = ["IX", "IY", "IZ", "XI", "XX", "XY", "XZ", "YI", "YX", "YY", "YZ", "ZI", "ZX", "ZY", "ZZ"]


def only(circuit, kind):
    """The circuit with X errors alone or with Z errors alone. A Y error counts in both."""
    result = stim.Circuit()
    for op in circuit.flattened():
        if op.name == "DEPOLARIZE1":
            result.append(f"{kind}_ERROR", op.targets_copy(), 2 * op.gate_args_copy()[0] / 3)
        elif op.name == "DEPOLARIZE2":
            result.append(
                "PAULI_CHANNEL_2",
                op.targets_copy(),
                [4 * op.gate_args_copy()[0] / 15 * (set(pair) <= {"I", kind}) for pair in PAIRS],
            )
        elif op.name != "X_ERROR" or kind == "X":
            result.append(op)
    return result


def errors(circuit):
    """Of every error: its probability, its detectors, and the observables that it flips."""
    for e in circuit.detector_error_model(approximate_disjoint_errors=True).flattened():
        if e.type == "error":
            targets = e.targets_copy()
            yield (
                e.args_copy()[0],
                [t.val for t in targets if t.is_relative_detector_id()],
                tuple(t.val for t in targets if t.is_logical_observable_id()),
            )


class TwoSteps:
    """Matching of some detectors, and then of others, with the changes that the errors found in the
    first step make to them.

    Args:
        errors: (probability, detectors, observables) of every error.
        step: For every detector: 0 for the first step, 1 for the second one, -1 for neither.
        observables: How many there are.
    """

    def __init__(self, errors, step, observables):
        self.errors, self.observables = [*errors], observables
        self.step = np.asarray(step)
        self.at = [np.flatnonzero(self.step == i) for i in (0, 1)]
        # number of a detector in its step
        place = {int(d): i for at in self.at for i, d in enumerate(at)}
        first, second = {}, {}  # edge -> what else the error does -> probability
        for p, detectors, logical in self.errors:
            a, b = (tuple(place[d] for d in detectors if self.step[d] == i) for i in (0, 1))
            if len(a) <= 2 and len(b) <= 2 and (a or b):  # matching has no place for others
                edges, rest = (
                    (first.setdefault(a, {}), (b, logical))
                    if a
                    else (second.setdefault(b, {}), logical)
                )
                edges[rest] = edges.get(rest, 0) + p
        self.first = self._matching(first, [{i} for i in range(len(first))])
        self.second = self._matching(
            second, [{*max(rest, key=rest.get)} for rest in second.values()]
        )
        self.second.ensure_num_fault_ids(observables)
        # of the edges of the first step: on the second one, and on the result
        self.effect = np.zeros((len(first), len(self.at[1]) + observables), np.float32)
        for i, rest in enumerate(first.values()):
            b, logical = max(rest, key=rest.get)
            self.effect[i, [*b, *(len(self.at[1]) + k for k in logical)]] = 1

    def _matching(self, edges, ids):
        matching = pymatching.Matching()
        for (ends, rest), fault in zip(edges.items(), ids):
            p = sum(rest.values())
            weight = math.log((1 - p) / p)
            if len(ends) == 2:
                matching.add_edge(*ends, weight=weight, fault_ids=fault)
            else:
                matching.add_boundary_edge(*ends, weight=weight, fault_ids=fault)
        return matching

    def decode_batch(self, shots):
        shots = np.asarray(shots, bool)
        effect = (
            self.first.decode_batch(shots[:, self.at[0]]).astype(np.float32) @ self.effect
        ).astype(int) % 2 > 0
        n = len(self.at[1])
        return self.second.decode_batch(shots[:, self.at[1]] ^ effect[:, :n]) ^ effect[:, n:]

    def __reduce__(self):  # for other processes
        return TwoSteps, (self.errors, self.step, self.observables)


def two_steps(circuit, d, p):
    """First the Z checks and then the X checks. An error Y counts twice, as X and as Z."""
    c = build(circuit, d, p)
    return TwoSteps(
        [*errors(only(c, "X")), *errors(only(c, "Z"))],
        [op.gate_args_copy()[3] == 0 for op in c.flattened() if op.name == "DETECTOR"],
        1,
    )


study = Study(
    paper="2412.01391",
    title="Transversal logical Clifford gates on rotated surface codes with reconfigurable neutral atom arrays",
    authors="Z. Chen, M. Chen, C. Lu, J. Pan",
    journal="arXiv (2024)",
    items=[
        Item(
            "Two S gates with rounds of checks before, between and after them",
            build=build,
            decoder=two_steps,
        ),
        Item("Two S gates near the start and the end", build=build, decoder=two_steps),
        Item("The memory with as many rounds", build=build, decoder=two_steps),
    ],
)
