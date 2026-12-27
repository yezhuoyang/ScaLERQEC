"""A code as two matrices of numbers, for the circuits and the decoders of ScaLERQEC."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..QEC.ldpc import CheckMatrices
from ._algebra import Word
from ._meaning import Gate, Meaning, Measure, Qubits, Tick, commands

if TYPE_CHECKING:
    from ._program import Program


def check_matrices(
    name: str, n: int, checks: tuple[Word, ...], round_: Program | None
) -> CheckMatrices:
    """The X checks and the Z checks as matrices, in their order, with the time steps of a round."""
    if any(w.x and w.z for w in checks):
        raise ValueError(f"a check of {name} has X and Z, so it is in none of the two matrices")
    both = [[w.x for w in checks if w.x], [w.z for w in checks if not w.x]]
    rows = [np.array([[r >> q & 1 for q in range(n)] for r in h], np.uint8) for h in both]
    hx, hz = (h.reshape(-1, n) for h in rows)
    if round_ is None:
        return CheckMatrices(hx, hz)
    steps = _steps(round_.cases[0], n)
    if len(steps) != len(checks) or any(
        kind != ("X" if w.x else "Z") or sum(1 << q for q in at) != w.qubits
        for w, (kind, at) in zip(checks, steps)
    ):
        raise ValueError(f"{round_.name} does not measure the checks of {name} in their order")
    times = np.zeros((len(checks), n), np.int32)
    for i, (_, at) in enumerate(steps):
        times[i, list(at)] = list(at.values())
    is_x = np.array([bool(w.x) for w in checks])
    return CheckMatrices(hx, hz, (times[is_x], times[~is_x]))


def _steps(made: Meaning, n: int) -> list[tuple[str, dict[int, int]]]:
    """For every measurement its letter, and the time step of the gate at every data qubit."""
    blocks = [v for v in made.inputs.values() if isinstance(v, Qubits)]
    if len(blocks) != 1 or len(blocks[0]) != n:
        raise ValueError(f"a round has one block with {n} qubits, and no other qubits")
    data = {q: i for i, q in enumerate(blocks[0])}
    now, first = 0, -1
    met: dict[int, tuple[str, dict[int, int]]] = {}
    found = []
    for c in commands(made.timed):
        if isinstance(c, Tick):
            now += 1
        elif isinstance(c, Gate):
            a, b = c.qubits if c.name == "CX" else (-1, -1)
            if (a in data) == (b in data):
                raise ValueError(f"{c.name} is no CX between an ancilla and a data qubit")
            first = now if first < 0 else first
            letter, ancilla, q = ("Z", b, data[a]) if a in data else ("X", a, data[b])
            kind, at = met.setdefault(ancilla, (letter, {}))
            if kind != letter or q in at:
                raise ValueError("an ancilla has CX in two directions, or twice with one qubit")
            at[q] = now - first + 1
        elif isinstance(c, Measure):
            found.append(met.pop(c.word.qubits.bit_length() - 1, ("", {})))
    return found
