"""The planar honeycomb code (Gidney, Newman and McEwen 2022).

A patch of the honeycomb code with straight boundaries, whose pairs are measured directly (the noise
model EM3). `codes.planar_honeycomb_code` has the patch, the layers and the detectors.

A round is three layers. The observable H begins and ends with Y states, and V with X states. The
paper gives the logical error rate of a code cell, for which it takes a third of the experiment at
every distance.

The authors used a matching program of Google, and say that it agrees with PyMatching.
"""

from compare import Item, Study

from scalerqec import EM3NoiseModel, codes

STATE = {"H": "Y", "V": "X"}


def pairs(d, rounds, basis, p):
    """The pairs are measured directly: one of 31 errors on the two qubits and the result."""
    code = codes.planar_honeycomb_code(2 * d, 3 * d)
    return EM3NoiseModel(p, p_reset=p / 2, p_meas=p / 2).apply(
        code.memory(3 * rounds, STATE[basis], final=STATE[basis])
    )


class Parts:
    """The parts of such circuits, from a memory experiment without ancillas.

    A pair is measured by a gate with a qubit whose x + y is even, and then one with an odd qubit.
    """

    def __init__(self, code, memory):
        text = str(memory)
        self.places = "\n".join(x for x in text.splitlines() if x.startswith("QUBIT_COORDS"))
        # What the detectors compare is the same with ancillas: they stand behind the measurements
        # of each layer, and at the end.
        self.detectors = [
            "\n".join(x for x in part.splitlines() if x.startswith(("DETECTOR", "OBS")))
            for part in text.split("TICK\n")[1:]
        ]
        self.layers, numbers = [], {}
        for layer in code.layers:  # equal pairs have the same ancilla
            self.layers.append([(m, code.n + numbers.setdefault(m, len(numbers))) for m in layer])
        self.odd = {q for q, (x, y) in code.coordinates.items() if (x + y) % 2}
        self.data, self.everything = names(code.qubits), names(range(code.n + len(numbers)))
        self.half = names(set(code.qubits) - self.odd), names(self.odd)
        self.all_ancillas = names(range(code.n, code.n + len(numbers)))

    def layer(self, t):
        return self.layers[t % len(self.layers)]

    def ancillas(self, t):
        return names(a for _, a in self.layer(t))

    def gates(self, t, second):
        return " ".join(
            f"{q} {a}" for m, a in self.layer(t) for q, _ in m if (q in self.odd) == second
        )


def names(qubits):
    return " ".join(map(str, sorted(qubits)))


def of_a_cell(value):
    return (1 - abs(1 - 2 * value) ** (1 / 3)) / 2


study = Study(
    paper="2202.11845",
    title="Benchmarking the planar honeycomb code",
    authors="C. Gidney, M. Newman, M. McEwen",
    journal="Quantum 6, 813 (2022)",
    others=4,
    items=[
        Item("EM3, matching", build=pairs, decoder="pymatching", convert=of_a_cell),
    ],
)
