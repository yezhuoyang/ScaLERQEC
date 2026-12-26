"""An independent look at the detectors and observables of a circuit: Stim counts the sums of
outcomes that are certain.
"""

import itertools
from collections import Counter

import numpy as np
import stim

from scalerqec import codes, schemes

FOUR = codes.CheckMatrices(np.ones((1, 4), int), np.ones((1, 4), int))
DEPENDENT = codes.CheckMatrices(  # the third check of each kind is the product of the first two
    np.array([[1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1]]),
    np.array([[1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1], [1, 1, 0, 0, 1, 1]]),
)


def sums(circuit):
    """Detectors and observables as sets of outcomes, one bit for each."""
    detectors, observables, before = [], {}, 0
    for op in circuit.flattened():
        records = sum(
            1 << before + t.value for t in op.targets_copy() if t.is_measurement_record_target
        )
        if op.name == "DETECTOR":
            detectors.append(records)
        elif op.name == "OBSERVABLE_INCLUDE":
            number = int(op.gate_args_copy()[0])
            observables[number] = observables.get(number, 0) ^ records
        before += op.num_measurements
    return detectors, list(observables.values())


def rank(vectors):
    pivots = {}
    for v in vectors:
        while v and v.bit_length() in pivots:
            v ^= pivots[v.bit_length()]
        if v:
            pivots[v.bit_length()] = v
    return len(pivots)


def lost(circuit):
    """How many independent certain sums are neither detectors nor observables, and are not products
    of them. Qubits whose first instruction is a perfect measurement are inputs, and entangled with
    others.
    """
    detectors, observables = sums(circuit)
    assert rank(detectors + observables) == rank(detectors) + len(observables), (
        "an observable is a product of detectors"
    )
    first = {}
    for op in circuit.flattened():
        for target in op.targets_copy() if op.name != "QUBIT_COORDS" else ():
            if not target.is_measurement_record_target and not target.is_combiner:
                first.setdefault(target.value, op.name)
    inputs, size = [q for q, name in first.items() if name == "MPP"], circuit.num_qubits
    bell = stim.Circuit("\n".join(f"H {size + i}\nCX {size + i} {q}" for i, q in enumerate(inputs)))
    return (bell + circuit).count_determined_measurements() - rank(detectors + observables)


def collides(circuit):
    """Whether a qubit has two operations in one time step. Perfect measurements take no time."""
    for moment in str(circuit.flattened()).split("TICK"):
        used = Counter(
            int(q)
            for line in moment.splitlines()
            if line
            and line.split("(")[0].split()[0] in stim.gate_data()
            and "ideal" not in line
            and "rec" not in line
            and not line.startswith(("SHIFT", "QUBIT"))
            for q in line.split()[1:]
        )
        if used and max(used.values()) > 1:
            return True
    return False


# Gadgets that a user could write.


def cat_by_measurements(w):
    """A cat state in constant depth: neighbours are compared, and what they say are Pauli
    corrections that nobody does.
    """
    cat, between = [*range(w, 2 * w)], [*range(2 * w, 3 * w - 1)]
    pairs = [f"CX {a} {m}" for i, m in enumerate(between) for a in cat[i : i + 2]]
    return "\n".join(
        [
            f"RX {' '.join(map(str, cat))}",
            f"R {' '.join(map(str, between))}",
            *pairs,
            *(f"M {m}" for m in between),
            *(f"CX {a} {q}" for q, a in enumerate(cat)),
            f"MX {' '.join(map(str, cat))}",
        ]
    )


def pairs_only(w):
    """No gates at all, only measurements of pairs."""
    a = [*range(w, 2 * w)]
    return "\n".join(
        [
            f"RX {' '.join(map(str, a))}",
            *(f"MZZ {x} {y}" for x, y in itertools.pairwise(a)),
            *(f"MXX {q} {x}" for q, x in enumerate(a)),
            f"M {' '.join(map(str, a))}",
        ]
    )


def twice(w):
    """The check is measured two times, so the sum of both outcomes is certain."""
    return "\nTICK\n".join(
        f"RX {a}\nCX {' '.join(f'{a} {q}' for q in range(w))}\nMX {a}" for a in (w, w + 1)
    )


def with_cz(w):
    return (
        f"R {w}\nH {w}\n"
        + "\n".join(f"H {q}\nCZ {w} {q}\nH {q}" for q in range(w))
        + f"\nH {w}\nM {w}"
    )


SCHEMES = {
    "standard": "standard",
    "flag": "flag",
    "flag(3)": schemes.flag(3),
    "shor": "shor",
    "shor(0)": schemes.shor(0),
    "shor(2)": schemes.shor(2),
    "cat": cat_by_measurements,
    "pairs": pairs_only,
    "twice": twice,
    "cz": with_cz,
}
BLOCKS = {
    "steane": "steane",
    "knill": "knill",
    "steane(0)": schemes.steane(0),
    "knill(0)": schemes.knill(0),
    "steane(2)": schemes.steane(2, prepare="flag"),
    "knill, cat": schemes.knill(1, prepare=cat_by_measurements),
}


def random_code(rng, same=False):
    """Any CSS code with a logical qubit; with `same`, the X checks act on the same qubits as the Z
    checks.
    """
    while True:
        n = int(rng.integers(4, 9))
        hx = [
            v
            for v in (rng.random((3, n)) < 0.5).astype(int)
            if v.any() and (not same or v.sum() % 2 == 0)
        ][: rng.integers(1, 4)]
        if same:
            hx = [v for i, v in enumerate(hx) if all(v @ u % 2 == 0 for u in hx[:i])]
        hz = (
            hx
            if same
            else [
                v
                for v in (rng.random((40, n)) < 0.5).astype(int)
                if v.any() and all(v @ u % 2 == 0 for u in hx)
            ][: rng.integers(1, 4)]
        )
        if hx and hz:
            code = codes.CheckMatrices(np.array(hx), np.array(hz)[rng.permutation(len(hz))])
            if code.k:
                return code
