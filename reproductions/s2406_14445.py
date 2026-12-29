"""Radial codes (Scruby, Hillmann and Roffe, arXiv:2406.14445): lifted products that can be decoded
in windows of three rounds.

Measured again: the numbers of failures that the authors have published, for circuit noise and the
logical Z operators, against the noise and the number of rounds.

The X checks begin half a round after the Z checks, and in every round the ancillas of one kind are
reset or measured while those of the other kind have gates. So the circuit is written here. Its
noise is the standard one. In the experiment with the logical X operators, the last measurement of
the data qubits has no errors, because the authors' program has these after the measurement.

The decoder is min-sum belief propagation with the parallel schedule and factor 1, and then ordered
statistics decoding, in windows of three rounds, of which one is kept. The numbers of iterations and
the order are those of each point. The rates against p have the order 4 and many iterations, so
`BpOsd` with a single start decodes them, about 30 times as fast as the package ldpc of the authors.
The others have the order 0, which means no search at all in ldpc. `BpOsd` always searches, so ldpc
itself decodes them.
"""

from functools import partial

import numpy as np
import stim
from compare import Item, Study
from s2403_18901 import Windows, bp_osd, bp_osd_of_ldpc

from scalerqec import SD6NoiseModel, codes

EXPONENTS = {
    "[[90,8,10]]": (5, [[3, 2, 1], [4, 1, 4], [1, 2, 3]], [[3, 3, 0], [1, 0, 1], [4, 2, 0]]),
    "[[352,18,20]]": (
        11,
        [[10, 10, 1, 6], [4, 7, 5, 2], [8, 10, 6, 9], [1, 6, 0, 6]],
        [[9, 5, 8, 3], [5, 4, 1, 0], [0, 4, 6, 10], [2, 8, 4, 2]],
    ),
}


def radial_code(name):
    """hx = [a x 1 | 1 x b], with two matrices of cyclic shifts.

    For such groups, `lifted_product` takes the transposed matrix for b.
    """
    size, a, b = EXPONENTS[name]
    (x,) = codes.cyclic(size).generators
    return codes.lifted_product(
        [[x**k for k in row] for row in a], [[x**k for k in column] for column in zip(*b)]
    )


def memory(code, basis, rounds, p):
    size, a, _ = EXPONENTS[code]
    radius, code = len(a), radial_code(code)
    n, half = code.n, code.n // 2
    ancillas = {"Z": range(n, n + half), "X": range(n + half, 2 * n)}
    checks = {"Z": code.hz, "X": code.hx}

    def gates(kind, step):
        """The gate number `step` of all checks.

        First come those with the first half of the data qubits.
        """
        for check, (ancilla, row) in enumerate(zip(ancillas[kind], checks[kind])):
            shifts = check // (radius * size), check // size % radius
            begin = radius * (step // radius)
            data = np.flatnonzero(row)[
                begin + (step + shifts[(kind == "Z") == (begin == 0)]) % radius
            ]
            yield (data, ancilla) if kind == "Z" else (ancilla, data)

    def text(name, targets):
        return f"{name} {' '.join(map(str, np.ravel(list(targets))))}\n"

    period = 2 * radius + 2
    circuit, measured, before = text({"Z": "R", "X": "RX"}[basis], range(n)), 0, None
    for time in range(rounds * period + radius):
        for kind, begin in ("Z", 0), ("X", radius):
            cycle, step = divmod(time - begin, period)
            if not 0 <= cycle < rounds:
                continue
            if step == 0:
                circuit += text({"Z": "R", "X": "RX"}[kind], ancillas[kind])
            elif step < period - 1:
                circuit += text("CX", gates(kind, step - 1))
            else:
                circuit += text({"Z": "M", "X": "MX"}[kind], ancillas[kind])
                measured += half
                if kind == basis:
                    for i in range(half):
                        circuit += f"DETECTOR({i}, {cycle}) rec[{i - half}]" + (
                            f" rec[{before + i - measured}]\n" if cycle else "\n"
                        )
                    before = measured - half
        circuit += "TICK\n"
    end = text({"Z": "M", "X": "MX"}[basis], range(n))
    readout = ""
    for i, row in enumerate(checks[basis]):
        readout += text(
            f"DETECTOR({i}, {rounds})",
            [f"rec[{q - n}]" for q in np.flatnonzero(row)] + [f"rec[{before + i - measured - n}]"],
        )
    for i, row in enumerate(code.logicals[basis == "Z"]):
        readout += text(f"OBSERVABLE_INCLUDE({i})", [f"rec[{q - n}]" for q in np.flatnonzero(row)])
    noise = SD6NoiseModel(p)
    if basis == "Z":
        return noise.apply(stim.Circuit(circuit + end)) + stim.Circuit(readout)
    return noise.apply(stim.Circuit(circuit)) + stim.Circuit(end + readout)


def windows(iterations, order):
    return partial(Windows, 3, 1, False, bp_osd(iterations, 1.0, order))


def windows_of_ldpc(iterations, order):
    return partial(Windows, 3, 1, False, bp_osd_of_ldpc(iterations, 1.0, order))


SEARCH = (
    "BpOsd repeats its search as long as it finds a more likely solution, the package ldpc of the "
    "authors does not. On the same 4000 "
    "shots, BpOsd had 106 failures and ldpc 132."
)
study = Study(
    paper="2406.14445",
    title="High-threshold, low-overhead and single-shot decodable fault-tolerant quantum memory",
    authors="T. R. Scruby, T. Hillmann, J. Roffe",
    journal="arXiv:2406.14445 (2024)",
    others=2,
    items=[
        Item(
            "Logical error rate against p, basis Z",
            build=memory,
            decoder=windows,
            tolerance=0.2,
            why=SEARCH,
            quick=dict(code="[[90,8,10]]", basis="Z", rounds=16, p=0.005),
        ),
        Item(
            "Failures against the number of rounds",
            build=memory,
            decoder=windows_of_ldpc,
            quick=dict(code="[[90,8,10]]", basis="Z", rounds=3, p=0.002),
        ),
    ],
)
