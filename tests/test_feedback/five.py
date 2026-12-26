"""The [[5,1,3]] code with flags (arXiv:1705.02329): four checks with one ancilla and one flag qubit.

If a check or its flag fires, all checks are measured without flags, and a table gives the correction.
"""

from itertools import product

import numpy as np
import stim

from scalerqec.feedback import dynamic

CHECKS = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
ANCILLA, FLAG = 5, 6
IDEAL = "\n".join(
    "MPP[ideal] " + "*".join(f"{x}{q}" for q, x in enumerate(c) if x != "I") for c in CHECKS
)
LOGICAL = "MPP[ideal] Z0*Z1*Z2*Z3*Z4"


def check(k, flagged):
    """The measurement of a check, one gate in each time step."""
    lines = [f"R {ANCILLA}" + f" {FLAG}" * flagged, f"H {ANCILLA}"]
    for number, (q, x) in enumerate((q, x) for q, x in enumerate(CHECKS[k]) if x != "I"):
        lines.append(f"C{x} {ANCILLA} {q}")
        if flagged and number in (0, 2):
            lines.append(f"CX {ANCILLA} {FLAG}")
    lines += [f"H {ANCILLA}", f"M {ANCILLA}" + f" {FLAG}" * flagged]
    return "\nTICK\n".join(lines)


def syndrome(error):
    return tuple(int(not stim.PauliString(c).commutes(error)) for c in CHECKS)


def flips(error):
    """The correction as bits: X on qubits 0 to 4, then Z."""
    xs, zs = stim.PauliString(error).to_numpy()
    return (*xs, *zs)


def single_faults(k):
    """What a single fault leaves on the data if the flag of check k fires."""
    ops = list(stim.Circuit(check(k, True)))
    for i, op in enumerate(ops[:-1]):
        qubits = [t.value for t in op.targets_copy()]
        for paulis in product("_XYZ", repeat=len(qubits)):
            s = stim.FlipSimulator(
                batch_size=1, num_qubits=7, disable_stabilizer_randomization=True
            )
            for number, op in enumerate(ops):
                s.do(op)
                for q, x in zip(qubits, paulis):
                    if number == i and x != "_":
                        s.broadcast_pauli_errors(pauli=x, mask=np.eye(7, 1, -q, dtype=bool))
            if s.get_measurement_flips()[1, 0]:
                yield s.peek_pauli_flips()[0][:5]


SMALL = {(0,) * 4: (0,) * 10}
for q, x in product(range(5), "XYZ"):
    one = stim.PauliString(5)
    one[q] = x
    SMALL[syndrome(one)] = flips(one)
TABLES = []
for k in range(4):
    flagged = SMALL | {syndrome(e): flips(e) for e in single_faults(k)}
    TABLES.append({(f, *s): v for f, t in enumerate((SMALL, flagged)) for s, v in t.items()})


def fix(c, table, *results):
    new = c.compute(table, *results)
    c.x(range(5), when=new[:5])
    c.z(range(5), when=new[5:])


@dynamic
def correct(c):
    """One round of error correction."""
    for k in range(4):
        fired, flag = c(check(k, True))
        if fired | flag:
            c.count("repeated")
            fix(c, TABLES[k], flag, *[c(check(j, False)) for j in range(4)])
            return


def memory(rounds, step=correct):
    """An ideal logical 0, some rounds, and an ideal decoder."""

    @dynamic
    def five_qubit_memory(c):
        c("R[ideal] 0 1 2 3 4")
        fix(c, SMALL, *c(IDEAL))
        c.observable(0, c(LOGICAL))
        for _ in range(rounds):
            step(c)
        fix(c, SMALL, *c(IDEAL))
        c.observable(0, c(LOGICAL))

    return five_qubit_memory
