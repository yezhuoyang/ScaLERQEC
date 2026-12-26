"""Code families with a distance as parameter.

* :class:`RepetitionCode` -- protects against bit flips (X errors) only.
* :class:`SurfaceCode` -- the rotated surface code.

Both are :class:`~scalerqec.QEC.qeccircuit.StabCode` objects: ``construct_circuit()``
compiles their memory experiment to Stim.
"""

from __future__ import annotations

import numpy as np

from .qeccircuit import StabCode


def _checked(distance: int) -> int:
    whole = isinstance(distance, (int, np.integer)) and not isinstance(distance, bool)
    if not whole or distance < 2:
        raise ValueError(f"The distance must be an integer >= 2, not {distance!r}.")
    return int(distance)


class RepetitionCode(StabCode):
    """Repetition code of distance d against bit flips.

    The checks ``ZZ`` on neighbouring qubits find X errors. The code has no protection
    against Z errors, so only its Z memory experiment makes sense.

    Checks: ``ZZI...``, ``IZZI...``, ..., ``...IZZ``. Logical Z: ``I...IZ`` (all single
    qubits are equivalent, and for odd d also ``ZZ...Z``). The circuit is that of Stim's
    ``repetition_code:memory``.

    Args:
        distance: Number of data qubits, at least 2.
        rounds: Rounds of syndrome extraction. Default: *distance*.
    """

    def __init__(self, distance: int, rounds: int | None = None) -> None:
        distance = _checked(distance)
        super().__init__(n=distance, k=1, d=distance)
        for i in range(distance - 1):
            self.add_stab("I" * i + "ZZ" + "I" * (distance - i - 2), order=[i, i + 1])
        self.set_logical_Z(0, "I" * (distance - 1) + "Z")
        self.rounds = distance if rounds is None else rounds


class SurfaceCode(StabCode):
    """Rotated surface code of distance d, with circuit distance d in both bases.

    The ``d * d`` data qubits form a grid; the qubit in ``(row, col)`` has the index
    ``row * d + col`` and the coordinates ``(2 col, 2 row)``. Checks are Z or X like the
    fields of a chessboard: Z where the row and column of the upper left corner have an
    even sum. The borders have checks of weight 2, Z on top and bottom, X on the sides.
    Logical Z is the left column and logical X the top row.

    Args:
        distance: Code distance, at least 2.
        rounds: Rounds of syndrome extraction. Default: *distance*.
    """

    def __init__(self, distance: int, rounds: int | None = None) -> None:
        distance = _checked(distance)
        super().__init__(n=distance * distance, k=1, d=distance)
        self._distance = distance
        for q in range(self.n):
            self._qubit_coords[q] = (2.0 * (q % distance), 2.0 * (q // distance))
        self._construct_stabilizers()
        column, row = "Z" + "I" * (distance - 1), "X" * distance
        self.set_logical_Z(0, column * distance)
        self.set_logical_X(0, row + "I" * (self.n - distance))
        self.rounds = distance if rounds is None else rounds

    def _construct_stabilizers(self) -> None:
        """Add the checks; a face ``(r, c)`` has its upper left corner in row r, column c."""
        d, inner = self._distance, range(self._distance - 1)
        faces = [(r, c) for r in inner for c in inner]
        faces += [(-1, c) for c in inner if c % 2 == 1]
        faces += [(d - 1, c) for c in inner if (d - 1 + c) % 2 == 0]
        faces += [(r, -1) for r in inner if r % 2 == 0]
        faces += [(r, d - 1) for r in inner if (r + d - 1) % 2 == 1]
        for r, c in faces:
            stab = ["I"] * self.n
            for row in range(max(r, 0), min(r + 2, d)):
                for col in range(max(c, 0), min(c + 2, d)):
                    stab[row * d + col] = "ZX"[(r + c) % 2]
            self._qubit_coords[self.n + len(self.stabilizers)] = (
                2.0 * c + 1,
                2.0 * r + 1,
            )
            self.add_stab("".join(stab))

    def _build_cx_schedule(self) -> None:
        """Four layers; in each, every ancilla meets its data qubit in one direction.

        A fault on an ancilla after two of its gates leaves an error on the last two
        qubits. This pair must lie across the logical operator of the same type, else two
        faults can do the work of three or more. X checks therefore end with the left
        column of the face (logical X is a row), Z checks with its upper row. The order is
        that of Stim's ``surface_code:rotated_memory_z``, mirrored at the diagonal.
        """
        if len(self._qubit_coords) != self.n + len(self.stabilizers):
            raise ValueError(
                "SurfaceCode has gate orders for its own checks only. Use StabCode for a "
                "code with other or additional checks."
            )
        southeast, northeast, southwest, northwest = (1, 1), (1, -1), (-1, 1), (-1, -1)
        directions = {
            "X": [southeast, northeast, southwest, northwest],
            "Z": [southeast, southwest, northeast, northwest],
        }
        self._cx_schedule = [[] for _ in range(4)]
        data = {self._qubit_coords[q]: q for q in range(self.n)}
        for s, stab in enumerate(self.stabilizers):
            ancilla = self.n + s
            x, y = self._qubit_coords[ancilla]
            kind = "X" if "X" in stab else "Z"
            for layer, (dx, dy) in zip(self._cx_schedule, directions[kind]):
                q = data.get((x + dx, y + dy))
                if q is not None:
                    layer.append((ancilla, q) if kind == "X" else (q, ancilla))
