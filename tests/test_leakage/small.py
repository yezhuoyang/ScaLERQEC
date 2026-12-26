"""Small circuits with leakage, and the exact logical error rates of small circuits.

The exact values come from the density matrices of tests/test_engine/leakage_oracle.py and
nearclifford_oracle.py, which share no code with the package.
"""

import re
from functools import cache

import numpy as np

from scalerqec.leakage import repump
from tests.test_engine import leakage_oracle, nearclifford_oracle

TRANSITIONS = {"cool": repump(0.6, 0.1)}


def leaky_repetition(p=0.01, leak=0.01, rounds=2, heralds=False):
    """A distance-3 repetition code whose qubits leak.

    Data qubits 0, 2, 4 come back only by the transition after every round.
    """
    lines, results = ["R 0 1 2 3 4"], 0
    detector = lambda *records: lines.append(
        "DETECTOR " + " ".join(f"rec[{r - results}]" for r in records)
    )
    last = {}
    for _ in range(rounds):
        lines += [f"DEPOLARIZE1({p}) 0 2 4", f"LEAKAGE({leak}) 0 2 4"]
        for pairs in ("0 1 2 3", "2 1 4 3"):
            a, b, c, d = pairs.split()
            lines += [
                f"CX {pairs}",
                f"DEPOLARIZE2({p}) {pairs}",
                f"LEAKAGE_INTERACTION(0.2, 0.2, 0.2, 0.1) {a} {b} {b} {a} {c} {d} {d} {c}",
                f"LEAKAGE({leak}) {pairs}",
            ]
        if heralds:
            lines.append("HERALD_LEAKAGE_EVENT 0 2 4")
            results += 3
            for i in range(3):
                detector(results - 3 + i)
        lines += ["LEVEL_TRANSITION[cool] 0 2 4", f"MR({p}) 1 3"]
        results += 2
        for i in (0, 1):
            detector(results - 2 + i, *([last[i]] if i in last else []))
            last[i] = results - 2 + i
    lines.append(f"M({p}) 0 2 4")
    results += 3
    for i in (0, 1):
        detector(results - 3 + i, results - 2 + i, last[i])
    lines.append("OBSERVABLE_INCLUDE(0) rec[-1]")
    return "\n".join(lines)


def scaled(text, scale):
    """The circuit with all noise rates multiplied by `scale`: leaks and Pauli errors, not what
    happens to leaked qubits.
    """

    def change(found):
        name, p = found[1], float(found[2])
        if name == "LEAKAGE":
            q = 1 - (1 - p) ** scale
        else:  # every Pauli error of the channel happens an odd number of times
            most = {"DEPOLARIZE1": 0.75, "DEPOLARIZE2": 0.9375}.get(name, 0.5)
            q = most * (1 - (1 - p / most) ** scale)
        return f"{name}({q!r})"

    return re.sub(r"\b(LEAKAGE|DEPOLARIZE[12]|[XYZ]_ERROR|MR?[XYZ]?)\(([^)]*)\)", change, text)


@cache
def leakage_law(text, leaked_one=0.5):
    """The probability of every combination of detectors and observables, relative to the noiseless
    circuit.
    """
    returns = {name: tuple(matrix[:2, 2]) for name, matrix in TRANSITIONS.items()}
    return leakage_oracle.exact_law(text, returns, leaked_one)


def rates(law, decoder, postselect=()):
    """(P(a shot is kept), logical error rate of the kept shots) for {output as an integer:
    probability} and a Decoder.
    """
    outputs, p = np.array(list(law)), np.array(list(law.values()))
    d, k = decoder.num_detectors, decoder.num_observables
    bits = lambda first, n: np.packbits(
        (outputs[:, None] >> np.arange(first, first + n) & 1).astype(bool),
        axis=1,
        bitorder="little",
    )
    kept = ~np.any([outputs >> i & 1 for i in postselect] or [0 * outputs], axis=0)
    detectors = bits(0, d) & np.packbits(decoder.sees, bitorder="little")
    return p[kept].sum(), p[kept & decoder.failures(detectors, bits(d, k))].sum() / p[kept].sum()


def near_clifford_law(text, reference=0, **options):
    """The same for a circuit with T gates; `reference` is the noiseless value of all outputs, as an
    integer.
    """
    oracle = nearclifford_oracle.Oracle(text, **options)
    outputs, law = len(oracle.detectors) + max(oracle.observables, default=-1) + 1, {}
    for bits, p in oracle.law().items():
        out = int(bits[len(bits) - outputs :][::-1] or "0", 2) ^ reference
        law[out] = law.get(out, 0.0) + p
    return law
