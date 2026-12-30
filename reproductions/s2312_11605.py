"""A logical Hadamard gate on the rotated surface code by moving its corners (Geher et al. 2024),
next to a memory experiment.

After a transversal Hadamard gate, the X and the Z checks have changed places. The patch grows to
twice its height, its right side changes from one kind of check to the other, and it shrinks again:
now the kinds are right, but the patch is in another place. It grows and shrinks a second time, and
two rounds in which every data qubit moves by one step bring it back. All in all these are 3 d + 5
rounds. Exchanging the names X and Z on the data qubits does not change any noise here. So the
transversal gate is left out, and the first patch has the other kinds of checks from the beginning.

The hardware of the paper has the gates CZ and H, and so has the round of the memory, a program in
LogicalQ. An H gate is as noisy as a qubit that waits. So the circuit of the logical Hadamard gate has
CX gates, and a time step in which all qubits wait where the H gates are: before and behind the first
and the last of the four gates of a check.
"""

from functools import lru_cache

import stim
from compare import Item, Study
from noises import noise_of

from scalerqec import CustomNoiseModel
from scalerqec.logicalq import Trial
from scalerqec.logicalq.rounds import SurfaceRoundCZ, memory_program

PAPER = "2312.11605"
WAITS = 0, 1, 3, 4  # behind these steps of a round: 0 is the reset, 1 to 4 are the gates


def noise(p):
    wait = f"DEPOLARIZE1({p / 10})"
    after = {"two-qubit gate": f"DEPOLARIZE2({p})", "reset": wait, "measurement": wait}
    return CustomNoiseModel(after, wrong={"measurement": p}, idle=wait)


@lru_cache(maxsize=8)
def program_of(basis, d, rounds):
    """The proof is about every number of rounds."""
    return memory_program(SurfaceRoundCZ, basis)(d, rounds)


def memory(experiment, d, rounds) -> Trial:
    return program_of(experiment[0], d, rounds).trial(unproved=True)


def strength(p):
    return noise_of(PAPER)(p=p)


def hadamard(experiment, d, p):
    """Data qubits have odd coordinates (x, y) and faces even ones.

    The patch is d data qubits wide.
    """
    # of the logical operator, with the names behind the transversal gate
    basis = "Z" if experiment[0] == "X" else "X"
    stages = [  # the patch, the state of its new data qubits (0 or +), and the number of rounds
        (patch(d, 2 * d + 1, 4 * d - 1, "ZZZXX"), basis, 1),
        (patch(d, 1, 4 * d - 1, "XZZZX", missing=[(2 * d - 1, 1)]), "X", d),
        (patch(d, 1, 4 * d - 1, "XZXZX"), "Z", d),
        (patch(d, 1, 2 * d - 1, "XXXZZ"), "", 1),
        (patch(d, 1, 4 * d - 3, "XXXZZ"), "Z", d),
        (patch(d, 2 * d - 1, 4 * d - 3, "XXXZZ"), "", 1),
    ]
    writer, before = Writer(d), set()
    for i, ((data, faces), state, rounds) in enumerate(stages):
        checks = []
        for x, y in faces:
            turned = (x + y > 2 * d) if i < 2 else (y - x > 2 * d) if i == 2 else False
            name, corners = kind((x, y)), order(kind((x, y)), turned, -1 if i == 2 else 1)
            checks.append(
                (
                    name,
                    (x, y),
                    [(name, move((x, y), c)) if move((x, y), c) in data else None for c in corners],
                )
            )
        for n in range(1, rounds + 1):
            reset = [(state, q) for q in sorted(data - before)] + [
                (name, face) for name, face, _ in checks
            ]
            unused = data - stages[i + 1][0][0] if n == rounds and i < 5 else ()
            writer.round(checks, reset, "Z", sorted(unused))
            before = data

    # Two rounds in which all data qubits move by one step, to the places of the ancillas. The first
    # gate of a Z check would be a CX from a data qubit to an ancilla in the state 0. Then the data
    # can stay in the ancilla, and the data qubit is the ancilla for the other three gates; for an X
    # check likewise with all CX gates the other way round. Data qubits without a check only move.
    for shift, step in enumerate([(1, 1), (-1, 1)]):
        there = {move(q, step) for q in data}
        checks, reset = [], []
        for face in sorted({*faces, *(move(q, (-step[0], -1)) for q in data)}):
            name, ancilla = kind(move(face, (-shift, -shift))), move(face, step)
            corners = [move(ancilla, c) for c in order(name, False, step[0])]
            if face in faces:
                gates = [
                    (name if i else other(name), q) if q in there else None
                    for i, q in enumerate(corners)
                ]
                reset.append((name, corners[0] if ancilla in data else ancilla))
            else:
                name, gates = "Z", [("Z", corners[0]), None, None, None]
                reset.append(("X", corners[0]))
            checks.append((name, ancilla, gates))
        data, faces = there, [move(f, step) for f in faces]
        writer.round(checks, reset, basis, sorted(data) if shift else (), last=True)
    return noise(p).apply(writer.circuit)


def patch(d, first, last, sides, missing=()):
    """The data qubits in the rows first, first + 2, ..., last, and the faces with checks.

    `sides` are the kinds of the small checks at the left side for y <= 2 d and for y > 2 d, at the
    right side, in front of the first row and behind the last one.
    """
    data = {(x, y) for x in range(1, 2 * d, 2) for y in range(first, last + 1, 2)} - {*missing}
    faces = []
    for x in range(0, 2 * d + 1, 2):
        for y in range(first - 1, last + 2, 2):
            corners = sum(move((x, y), c) in data for c in CORNERS)
            side = (
                (0 if y <= 2 * d else 1) if x == 0 else 2 if x == 2 * d else 3 if y < first else 4
            )
            if corners > 2 or corners == 2 and kind((x, y)) == sides[side]:
                faces.append((x, y))
    return data, faces


CORNERS = (1, 1), (1, -1), (-1, 1), (-1, -1)


def move(position, step):
    return position[0] + step[0], position[1] + step[1]


def kind(face):
    """The faces are X and Z checks like the colors of a chessboard."""
    return "XZ"[sum(face) // 2 % 2]


def other(name):
    return "Z" if name == "X" else "X"


def order(name, turned, begin):
    """The corners of a face in the order of its gates.

    The second corner has the same x as the first one, or the same y.
    """
    same_x = (name == "X") != turned
    return [(begin * i, j) if same_x else (begin * j, i) for i, j in CORNERS]


class Writer:
    """Writes a circuit round by round, and finds its detectors.

    `known` are the products of X operators, and of Z operators, whose values follow from the
    measurements so far, the latest first. They are integers: the lowest bits stand for the qubits
    of the product, the higher ones for the measurements that give its value.
    """

    def __init__(self, d):
        self.circuit, self.width, self.qubits, self.records = (
            stim.Circuit(),
            2 * d + 2,
            (2 * d + 2) * (4 * d + 1),
            0,
        )
        self.known = {"X": [], "Z": []}

    def number(self, position):
        return position[0] + self.width * position[1]

    def round(self, checks, reset, basis, unused, last=False):
        """`checks` are (kind, ancilla, four gates), `reset` are (basis, qubit).

        At the end, the ancillas are measured, and then the data qubits that are not used any more,
        in the given basis.
        """
        for state in "XZ":
            qubits = [self.number(q) for name, q in reset if name == state]
            self.circuit.append("R" + state, qubits)
            self.known[state] = [1 << q for q in reversed(qubits)] + self.known[state]
        for step in range(5):
            self.circuit.append("TICK")
            if step in WAITS:
                self.circuit.append("TICK")
            for _, ancilla, gates in checks:
                if step < 4 and gates[step]:
                    self.gate(gates[step][0], self.number(ancilla), self.number(gates[step][1]))
        self.measure(
            {name: [ancilla for kind, ancilla, _ in checks if kind == name] for name in "XZ"}, reset
        )
        if unused:
            self.measure({basis: unused}, [], last)
        self.circuit.append("TICK")

    def gate(self, name, ancilla, data):
        control, target = (ancilla, data) if name == "X" else (data, ancilla)
        self.circuit.append("CX", [control, target])
        for group, here, there in (
            ("X", 1 << control, 1 << target),
            ("Z", 1 << target, 1 << control),
        ):
            self.known[group] = [v ^ there if v & here else v for v in self.known[group]]

    def measure(self, positions, reset, last=False):
        """If the measurements give a known value again, this is a detector, or the logical operator
        at the very end.
        """
        qubits = {basis: [self.number(q) for q in positions.get(basis, ())] for basis in "XZ"}
        everything, detectors = (1 << self.qubits) - 1, []
        for basis in "XZ":
            self.circuit.append("M" + basis, qubits[basis])
            for q in qubits[basis]:
                result = 1 << q | 1 << self.qubits + self.records
                self.known[basis] = [v ^ result if v >> q & 1 else v for v in self.known[basis]]
                self.records += 1
            # old products are expressed by data qubits first, and then by checks
            new = sum(name == basis for name, _ in reset)
            detectors += split(self.known[basis][:new][::-1] + self.known[basis][new:], everything)[
                0
            ]
        for i, v in enumerate(detectors, 1):
            back = [
                stim.target_rec(r - self.records)
                for r in range(self.records)
                if v >> self.qubits + r & 1
            ]
            if last and i == len(detectors):
                self.circuit.append("OBSERVABLE_INCLUDE", back, 0)
            else:
                self.circuit.append("DETECTOR", back)
        # what contains an X on a qubit whose Z was measured is lost, but not all products of such
        # operators
        for basis in "XZ":
            left = split(self.known[basis], sum(1 << q for q in qubits[other(basis)]))[0]
            self.known[basis] = split(left, everything)[1]


def split(vectors, mask):
    """Products of the vectors that are 0 on the bits of the mask, and those of the vectors that are
    independent there.
    """
    zero, independent, pivots = [], [], {}
    for vector in vectors:
        v = vector
        while (size := (v & mask).bit_length()) in pivots:
            v ^= pivots[size]
        if size:
            pivots[size] = v
            independent.append(vector)
        else:
            zero.append(v)
    return zero, independent


study = Study(
    paper=PAPER,
    title="Error-corrected Hadamard gate simulated at the circuit level",
    authors="G. P. Geher, C. McLauchlan, E. T. Campbell, A. E. Moylett, O. Crawford",
    journal="Quantum 8, 1394 (2024)",
    items=[
        Item("Quantum memory", build=memory, noise=strength, decoder="pymatching", quick={"d": 5}),
        Item("Logical Hadamard gate", build=hadamard, decoder="pymatching", quick={"d": 5}),
    ],
)
