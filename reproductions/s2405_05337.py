"""Characterization of errors in a CNOT between surface code patches (Domokos, Marton, Asboth 2024).

Reproduced: a measurement of ZZ by lattice surgery, from which the CNOT gate of the paper is made.
The noise is phenomenological: errors on all data qubits between two rounds of perfect gates, and
wrong outcomes of the checks. The first and the last round are perfect, and a shot fails if any
logical operator, or the outcome of the surgery, is wrong.
"""

import stim
from compare import Item, Study

from scalerqec import Program, codes


def without_gates(program, blocks, data, readout):
    """The circuit of a program of rounds and surgeries, with this channel on all data qubits before
    the first round and after every round, and with this probability that the outcome of a check is
    wrong. The gates are perfect, and so are the preparation and the measurement of data qubits.
    """
    circuit = program.circuit().flattened()
    pairs = [
        q
        for op in circuit
        if op.name == "CX"
        for q in zip(*[iter(t.value for t in op.targets_copy())] * 2)
    ]
    known, ancillas = {int(q) for block in blocks for q in block.qubits}, set()
    # a gate has a data qubit and an ancilla
    while more := {a for pair in pairs for a, b in (pair, pair[::-1]) if b in known} - ancillas:
        ancillas |= more
        known |= {a for pair in pairs for a, b in (pair, pair[::-1]) if b in ancillas}
    noisy, now = stim.Circuit(), True
    for op in circuit:
        targets = (
            [t.value for t in op.targets_copy()] if op.name in ("M", "MX", "MR", "MRX") else []
        )
        if op.name == "TICK" and now:
            noisy.append_from_stim_program_text(f"{data} {' '.join(map(str, sorted(known)))}")
            now = False
        if ancillas.isdisjoint(targets):
            noisy.append(op)
        else:
            now = True  # the round ends in this time step
            for q in targets:
                noisy.append(op.name, [q], readout if q in ancillas else 0)
    return noisy


def zz(d, h2, w, p, q):
    """Two patches are joined for h2 rounds, by a strip with w columns.

    There are only X errors, which nothing but Z checks can see.
    """
    program = Program(common_readout=True)
    a, b = program.block(codes.surface_code(d)), program.block(codes.surface_code(d))
    program.surgery("ZZ", a, b, rounds=h2, width=w)
    return without_gates(program, [a, b], f"X_ERROR({p})", q)


study = Study(
    paper="2405.05337",
    title="Characterization of errors in a CNOT between surface code patches",
    authors="B. Domokos, A. Marton, J. K. Asboth",
    journal="Quantum 8, 1577 (2024)",
    items=[
        Item("ZZ measurement by lattice surgery", build=zz, decoder="pymatching"),
        Item("ZZ measurement, patches at a distance", build=zz, decoder="pymatching"),
    ],
)
