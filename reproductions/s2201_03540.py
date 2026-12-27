"""Erasure conversion: errors at known places raise the threshold of the surface code (Wu,
Kolkowitz, Puri and Thompson 2022).

The XZZX code on the unrotated lattice, as in Fig. 1 of the paper, with d noisy rounds and a perfect
one at the end. Only the two-qubit gates have errors, each with probability p. A fraction Re of
these are erasures: both qubits become completely mixed, which is one of all 16 pairs of Paulis, and
the place is known. The others are one of the 15 Paulis at an unknown place. A failure is a wrong
value of any of the two logical operators. A noiseless reference qubit, which is entangled with the
logical one, makes both of them measurable in the same shot.

Every gate has a flag, which is a detector. The decoder is the one of the paper, weighted
union-find. The weight of an edge comes from the likeliest single error that causes it. All of these
have probability p (1 - Re) / 15, so the weights are equal, and the edges that an erased gate can
cause belong to a cluster from the beginning. The paper does not say in which order the clusters
grow. Here all grow at the same time.
"""

from itertools import product

import stim
from compare import Choice, Item, Study

# the gate and its data qubit: below, left, right, above
STEPS = [("CZ", 1, 0), ("CX", 0, -1), ("CX", 0, 1), ("CZ", -1, 0)]


def erasure_circuit(d, p, Re):
    """Data qubits are at (row, column) with an even sum, ancillas at those with an odd sum.

    The last coordinate of a detector is 1 for a flag, and else 0.
    """
    places = list(product(range(2 * d - 1), repeat=2))
    number = {place: k for k, place in enumerate(places)}
    ancillas = [(r, c) for r, c in places if (r + c) % 2]
    reference, flags = len(places), len(places) + 1
    logicals = [
        "*".join(f"Z{number[0, c]}" for c in range(0, 2 * d, 2)) + f"*Z{reference}",
        "*".join(f"X{number[r, 0]}" for r in range(0, 2 * d, 2)) + f"*X{reference}",
    ]

    def gates(name, i, j):
        return [
            (number[a], number[a[0] + i, a[1] + j])
            for a in ancillas
            if (a[0] + i, a[1] + j) in number
        ]

    checks = [
        [f"{name[1]}{number[r + i, c + j]}" for name, i, j in STEPS if (r + i, c + j) in number]
        for r, c in ancillas
    ]
    perfect = "MPP " + " ".join("*".join(check) for check in checks)
    lines = ["MPP " + " ".join(logicals), perfect]
    measured = []  # how many results came after the last one of the checks
    for t in range(d + 1):
        after = 0
        if t < d:
            lines.append("RX " + " ".join(str(number[a]) for a in ancillas))
            for step, (name, i, j) in enumerate(STEPS):
                pairs = gates(name, i, j)
                lines += [f"{name} " + " ".join(f"{a} {b}" for a, b in pairs)]
                for k, (a, b) in enumerate(pairs):
                    lines += faulty_gate(p, Re, a, b, flags + k)
                lines.append("MR " + " ".join(str(flags + k) for k in range(len(pairs))))
                lines += [
                    f"DETECTOR({step}, {k}, {t}, 1) rec[{k - len(pairs)}]"
                    for k in range(len(pairs))
                ]
                after += len(pairs)
            lines.append("MX " + " ".join(str(number[a]) for a in ancillas))
        else:
            lines.append(perfect)
        n = len(ancillas)
        lines += [
            f"DETECTOR({r}, {c}, {t}, 0) rec[{k - n}] rec[{k - 2 * n - after}]"
            for k, (r, c) in enumerate(ancillas)
        ]
        measured.append(n + after)
    lines.append("MPP " + " ".join(logicals))
    lines += [
        f"OBSERVABLE_INCLUDE({k}) rec[{k - 2}] rec[{k - 4 - n - sum(measured)}]" for k in range(2)
    ]
    return stim.Circuit("\n".join(lines))


def faulty_gate(p, Re, a, b, flag):
    """At most one of 31 events.

    In Stim, each has its probability under the condition that none before it has happened.
    """
    pairs = list(product("IXYZ", repeat=2))
    events = [(p * Re / 16, pair, f" X{flag}") for pair in pairs if Re] + [
        (p * (1 - Re) / 15, pair, "") for pair in pairs[1:] if Re < 1
    ]
    lines, left = [], 1.0
    for probability, (x, y), flagged in events:
        name = "ELSE_CORRELATED_ERROR" if lines else "E"
        lines.append(
            f"{name}({probability / left}) "
            f"{f'{x}{a} ' * (x != 'I')}{f'{y}{b}' * (y != 'I')}{flagged}"
        )
        left -= probability
    return lines


class UnionFind:
    """The union-find decoder of Delfosse and Nickerson, with erasures.

    Odd rows and even rows of ancillas make two separate graphs, and each has its own observable.
    One more vertex, the last one, stands for all borders.
    """

    def __init__(self, d):
        circuit = erasure_circuit(d, 0.01, 1)
        places = circuit.get_detector_coordinates()
        self.flags = [k for k, place in places.items() if place[3]]
        self.checks = [k for k, place in places.items() if not place[3]]
        vertex = {k: v for v, k in enumerate(self.checks)}
        self.border = len(vertex)
        # both ends: observables; the edges of a flagged gate
        self.edges, self.erased = {}, {k: set() for k in self.flags}
        for error in circuit.detector_error_model(approximate_disjoint_errors=True).flattened():
            if error.type != "error":
                continue
            seen = [t.val for t in error.targets_copy() if t.is_relative_detector_id()]
            flipped = [t.val for t in error.targets_copy() if t.is_logical_observable_id()]
            (gate,) = (k for k in seen if places[k][3])
            for observable, odd in ((0, 1), (1, 0)):
                ends = [vertex[k] for k in seen if not places[k][3] and places[k][0] % 2 == odd]
                if ends:
                    edge = (*ends, self.border) if len(ends) == 1 else tuple(sorted(ends))
                    flips = (observable in flipped) << observable
                    if self.edges.setdefault(edge, flips) != flips or len(edge) > 2:
                        raise ValueError("this circuit does not make a graph")
                    self.erased[gate].add(edge)
        self.around = [[] for _ in range(self.border + 1)]
        for edge in self.edges:
            for end in edge:
                self.around[end].append(edge)

    def decode_batch(self, shots):
        defects, erasures = shots[:, self.checks].astype(bool), shots[:, self.flags].astype(bool)
        answers = [
            self.decode(d.nonzero()[0].tolist(), [self.flags[k] for k in e.nonzero()[0]])
            for d, e in zip(defects, erasures)
        ]
        return [[bool(answer & 1), bool(answer & 2)] for answer in answers]

    def decode(self, defects, erasures):
        """The observables that the correction flips, as an integer with two bits."""
        if not defects:
            return 0
        # a vertex: the next one on the way to its root, and what this way flips
        parent, flips, members, odd = {}, {}, {}, {}

        def find(v):
            if v not in parent:
                parent[v], flips[v], members[v], odd[v] = v, 0, [v], False
            path = 0
            while parent[v] != v:
                path ^= flips[v]
                v = parent[v]
            return v, path

        def join(edge):
            (a, along_a), (b, along_b) = find(edge[0]), find(edge[1])
            if a != b:
                if len(members[a]) < len(members[b]):
                    a, b = b, a
                parent[b], flips[b] = a, along_a ^ along_b ^ self.edges[edge]
                members[a] += members.pop(b)
                odd[a] ^= odd.pop(b)

        for v in defects:
            find(v)
            odd[v] = True
        for gate in erasures:
            for edge in self.erased[gate]:
                join(edge)
        grown = {}
        while True:
            border = find(self.border)[0]
            growing = [root for root, is_odd in odd.items() if is_odd and root != border]
            if not growing:
                break
            full = []
            for root in growing:
                for v in members[root]:
                    for edge in self.around[v]:
                        grown[edge] = grown.get(edge, 0) + 1  # half an edge
                        if grown[edge] == 2:
                            full.append(edge)
            for edge in full:
                join(edge)
        answer = 0
        for v in defects + [self.border] * odd[border]:
            answer ^= find(v)[1]
        return answer


def union_find(d):
    """A function, because `run.py` calls a class with the error model and not with the labels."""
    return UnionFind(d)


study = Study(
    paper="2201.03540",
    title="Erasure conversion for fault-tolerant quantum computing in alkaline earth Rydberg atom arrays",
    authors="Y. Wu, S. Kolkowitz, S. Puri, J. D. Thompson",
    journal="Nat. Commun. 13, 4657 (2022)",
    others=1,
    choices=[
        Choice(
            "All clusters of the union-find decoder grow at the same time.",
            "The paper does not say in which order they grow. We have no numbers for another order.",
            looked=None,
        )
    ],
    items=[
        Item("Only erasures, d = 5", build=erasure_circuit, decoder=union_find),
        Item("98 % erasures", build=erasure_circuit, decoder=union_find),
    ],
)
