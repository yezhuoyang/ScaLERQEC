"""Magic state distillation: not as costly as you think (Litinski 2019): factories of T states with
one and two levels.

With perfect logical gates, only the states that come in have errors: `distill` builds the whole
factory for this. The tables of the paper are for patches with their own distances for X, Z and time
errors. The paper does not simulate these patches. It takes the logical error rate p_L(p, d) = 0.1
(100 p)^((d + 1) / 2) per cycle and patch for granted, and finds the error of the output from a
model with one qubit for each patch. The same model is written here as a circuit of Pauli errors:
every rotation by a product of Z operators can go wrong, and qubits that wait have X and Z errors.

* An error of pi/2 is the product itself. One of +-pi/4 is a sum of "nothing" and the product, so
  the checks see each with probability 1/2.
* An X error turns all earlier rotations of its qubit into their inverses. This is a sum of products
  of Z operators, whose weights are found here with vectors of 32 or 128 numbers. One of them is
  then drawn (CORRELATED_ERROR and ELSE_CORRELATED_ERROR).
"""

from functools import cache

import numpy as np
import stim
from compare import Item, Ours, Study

from scalerqec import CustomNoiseModel, Program, codes, distill, logical_error_rate

# For each step: the products with the length of their ancilla patch (a, b) = a X distances + b Z
# distances, and the qubits that wait after it.
LEVEL_1 = [
    ("1Z111 11Z11 111Z1 1ZZZ1:0,3", "01110"),
    ("ZZZ11:1,2 ZZ1Z1:1,3", "11110"),
    ("Z1ZZ1:1,3 Z11ZZ:1,4 1111Z", "11111"),
    ("ZZ11Z:1,4 Z1Z1Z:1,4", "11111"),
    ("ZZZZZ:1,4 11ZZZ:0,3", "e1111"),  # e: the output is moved away after this step
    ("1Z1ZZ:0,4 1ZZ1Z:0,4", "01111"),
]
LEVEL_2 = {
    "15-to-1": [
        ("1Z111:1,1 11Z11:0,3", "01100"),
        ("111Z1:1,3 1111Z:0,1", "01111"),
        ("ZZZ11:1,2 1ZZZ1:0,4", "11111"),
        ("Z1ZZ1:1,3 ZZ1Z1:1,4", "11111"),
        ("ZZ11Z:1,4 Z11ZZ:1,4", "11111"),
        ("Z1Z1Z:1,4 ZZZZZ:1,4", "11111"),
        ("1Z1ZZ:1,4 11ZZZ:0,3", "e1111"),
        ("1ZZ1Z:0,4", "01101"),
    ],
    "20-to-4": [
        ("1111Z11:4,1 11111Z1:0,2", "0000110"),
        ("Z111ZZ1:4,2 1111ZZZ:0,3", "1000111"),
        ("Z1111ZZ:4,3 111111Z:0,1", "1000111"),
        ("Z111Z1Z:4,3 1Z11ZZ1:3,3", "1100111"),
        ("ZZZZ1Z1:4,2 1Z11Z1Z:3,3", "1111111"),
        ("ZZZZZ11:4,1 1Z111ZZ:3,3", "1111111"),
        ("ZZZZZZZ:4,3 11Z1ZZ1:2,3", "1111111"),
        ("ZZZZ11Z:4,3 11Z1Z1Z:2,3", "ee11111"),
        ("11Z11ZZ:4,3 111ZZZ1:1,3", "00e1111"),
        ("111ZZ1Z:4,3 111Z1ZZ:1,3", "000l111"),  # l: this one waits for one more step before
    ],
}


def patch(p, d):
    """The logical error rate per cycle of a patch with d x d data qubits, as the paper assumes it."""
    return 0.1 * (100 * p) ** ((d + 1) / 2)


class Rotations:
    """Qubits in the state +, noisy rotations about products of Z operators, and errors in between."""

    def __init__(self, n, outputs):
        self.n, self.outputs, self.lines, self.done = (
            n,
            outputs,
            [f"RX {' '.join(map(str, range(n)))}"],
            [],
        )

    def error(self, qubits, p):
        if p > 0:
            self.lines.append(f"CORRELATED_ERROR({p}) " + " ".join(f"Z{q}" for q in qubits))

    def rotate(self, product, p1, p2, p3):
        """With an error of pi/2, -pi/4 or +pi/4."""
        qubits = tuple(i for i, letter in enumerate(product) if letter == "Z")
        self.done.append(qubits)
        self.error(qubits, p1 + (p2 + p3) / 2)

    def x_error(self, q, p):
        left, name = 1.0, "CORRELATED_ERROR"
        for qubits, share in inverted(self.n, tuple(x for x in self.done if q in x)):
            if qubits and p > 0:
                self.lines.append(
                    f"{name}({min(1, share * p / left)}) " + " ".join(f"Z{i}" for i in qubits)
                )
                left, name = left - share * p, "ELSE_CORRELATED_ERROR"

    def circuit(self):
        n = self.n
        lines = [*self.lines, f"MX {' '.join(map(str, range(n)))}"]
        lines += [f"DETECTOR rec[{i - n}]" for i in range(self.outputs, n)] + [
            f"OBSERVABLE_INCLUDE({i}) rec[{i - n}]" for i in range(self.outputs)
        ]
        return stim.Circuit("\n".join(lines))


@cache
def inverted(n, products):
    """What it does to the state + if these rotations by pi/8 are turned into their inverses:
    products of Z operators, and their probabilities.
    """
    signs = 1 - 2 * (np.arange(2**n)[:, None] >> np.arange(n) & 1)
    state = np.exp(
        1j
        * np.pi
        / 4
        * sum((signs[:, list(x)].prod(axis=1) for x in products), start=np.zeros(2**n))
    )
    shares = [
        (
            tuple(i for i in range(n) if s >> i & 1),
            abs((state * signs[:, [i for i in range(n) if s >> i & 1]].prod(axis=1)).mean()) ** 2,
        )
        for s in range(2**n)
    ]
    return [(qubits, share) for qubits, share in shares if share > 1e-12]


def first_level(p, x, z, m, injected=None):
    """(15-to-1) with the distances x, z and m.

    ``injected`` is the error of the T measurement, by default p.
    """
    third, px, pz, pm = (injected or p) / 3, patch(p, x), patch(p, z), patch(p, m)
    f = Rotations(5, 1)
    for rotations, waiting in LEVEL_1:
        ancilla = 0
        for product, _, size in (r.partition(":") for r in rotations.split()):
            if size:
                a, b = map(int, size.split(","))
                length = a * x + b * z
                f.rotate(
                    product, third + pm * m / 2, third + pm * m / 2 + length * x / m * pm / 2, third
                )
                ancilla += length * (product[0] == "Z")
            else:
                f.rotate(product, third + m / z * pz * m / 2, third + z * pm / 2, third)
        f.error([0], ancilla / x * px * m / 2)
        store(f, waiting, m, m + 2 * x, (x, z), (px, pz))
    return f


def store(f, waiting, time, leaving, distances, rates):
    """X and then Z errors of the qubits that wait.

    The outputs are square patches with the distance x.
    """
    (x, z), (px, pz) = distances, rates
    times = {"1": time, "e": leaving, "l": time + leaving}
    wait = [(q, times[c]) for q, c in enumerate(waiting) if c != "0"]
    for q, t in wait:
        f.x_error(q, px * t / 2 if q < f.outputs else z / x * px * t / 2)
    for q, t in wait:
        f.error([q], px * t / 2 if q < f.outputs else x / z * pz * t / 2)


def second_level(p, protocol, small, factories, distances, injected=None):
    """Several small factories make the states for one with larger patches."""
    failed, e = solve(first_level(p, *small, injected))
    (x, z, m), (dx, dz, dm) = distances, small
    px, pz, pm = patch(p, x), patch(p, z), patch(p, m)
    time = max(6 * dm / (factories / 2) / (1 - failed), m)
    way = 10 * m + factories / 4 * (dx + 4 * dz)  # of the states from the first level
    outputs = 1 if protocol == "15-to-1" else 4
    f = Rotations(5 if outputs == 1 else 7, outputs)
    for step, (rotations, waiting) in enumerate(LEVEL_2[protocol]):
        ancilla = np.zeros(outputs)
        for product, _, size in (r.partition(":") for r in rotations.split()):
            a, b = map(int, size.split(","))
            length = a * x + b * z + m
            f.rotate(product, e + way * pm / 2, way * pm / 2 + length * x / m * pm / 2, 0)
            ancilla += length * np.array([letter == "Z" for letter in product[:outputs]])
        if protocol == "15-to-1" and step == 6:
            # the program of the paper has it, although no product of this step has the output
            ancilla += x + 4 * z + m
        for q in range(outputs):
            f.error([q], ancilla[q] * m / x * px / 2)
        store(f, waiting, time, m + 2 * x, (x, z), (px, pz))
    return f


def solve(f, **options):
    """The probability that the checks discard the state, and the error of the others."""
    answer = logical_error_rate(f.circuit(), postselect=range(f.n - f.outputs), **options)
    return 1 - answer.kept, answer.ler


def one_level(p, distances, injected=None, seconds=60, **_):
    answer = logical_error_rate(
        first_level(p, *distances, injected).circuit(), postselect=range(4), seconds=seconds
    )
    return Ours(answer.ler, answer.low, answer.high, answer.method)


def two_levels(p, protocol, small, factories, distances, injected=None, seconds=60, **_):
    f = second_level(p, protocol, small, factories, distances, injected)
    answer = logical_error_rate(f.circuit(), postselect=range(f.n - f.outputs), seconds=seconds)
    return Ours(*(x / f.outputs for x in (answer.ler, answer.low, answer.high)), answer.method)


def perfect_gates(p, protocol, error, seconds=60, **_):
    """The whole factory with lattice surgery.

    Only the physical qubits that bring the magic states have errors.
    """
    program = Program()
    outputs = len(distill(program, protocol, codes.surface_code(2), rounds=1))
    channel = {"Z": f"Z_ERROR({p})", "X, Y, Z": f"DEPOLARIZE1({p})"}[error]
    noise = CustomNoiseModel(
        after={"RY": channel, "reset": "", "two-qubit gate": ""}, before={"measurement": ""}
    )
    answer = logical_error_rate(program, noise=noise, seconds=seconds)
    return Ours(*(x / outputs for x in (answer.ler, answer.low, answer.high)), answer.method)


study = Study(
    paper="1905.06903",
    title="Magic state distillation: not as costly as you think",
    authors="D. Litinski",
    journal="Quantum 3, 205 (2019)",
    items=[
        Item("Perfect logical gates", measure=perfect_gates),
        Item("15-to-1 with small patches", measure=one_level),
        Item("Two levels", measure=two_levels),
    ],
    notes="The logical error rates of the patches are those that the paper assumes.",
)
