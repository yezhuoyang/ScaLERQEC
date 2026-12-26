"""Small codes from the textbooks."""

from __future__ import annotations

from .qeccircuit import StabCode


class fivequbitCode(StabCode):
    """The five-qubit code [[5, 1, 3]] with logical Z = ZZZZZ and logical X = XXXXX.

    It has no memory experiment here: all its checks mix X and Z, so neither the
    preparation nor the final readout of the data qubits is protected, and
    ``construct_circuit()`` refuses it.

    Args:
        scheme: ``"Standard"``, ``"Flag"``, ``"Shor"`` or ``"Knill"``.
    """

    def __init__(self, scheme: str = "Standard"):
        super().__init__(5, 1, 3)
        self.scheme = scheme
        for stab in "XZZXI", "IXZZX", "XIXZZ", "ZXIXZ":
            self.add_stab(stab)
        self.set_logical_Z(0, "ZZZZZ")
        self.set_logical_X(0, "XXXXX")


class steaneCode(StabCode):
    """Steane's code [[7, 1, 3]], with logical Z = ZZZZZZZ and logical X = XXXXXXX.

    With bare ancillas (``"Standard"``) the circuit distance is 2, whatever the order of
    the gates. With ``"Flag"`` and ``"Shor"`` it is 3.

    Args:
        scheme: ``"Standard"``, ``"Flag"``, ``"Shor"`` or ``"Knill"``.
    """

    def __init__(self, scheme: str = "Standard"):
        super().__init__(7, 1, 3)
        self.scheme = scheme
        for kind in "XZ":
            for row in "0001111", "0110011", "1010101":
                self.add_stab(row.replace("0", "I").replace("1", kind))
        self.set_logical_Z(0, "Z" * 7)
        self.set_logical_X(0, "X" * 7)


class ShorCode(StabCode):
    """Shor's code [[9, 1, 3]] with logical Z = ZZZZZZZZZ and logical X = XXXXXXXXX.

    ZZ checks inside the blocks 012, 345 and 678, and XXXXXX on two blocks. An X check
    takes its qubits from the two blocks in turn: three gates in a row on one block would
    let a single fault put XXX on it, which is a logical operator.

    Args:
        scheme: ``"Standard"``, ``"Flag"``, ``"Shor"`` or ``"Knill"``.
    """

    def __init__(self, scheme: str = "Standard"):
        super().__init__(9, 1, 3)
        self.scheme = scheme
        for i in 0, 1, 3, 4, 6, 7:
            self.add_stab("I" * i + "ZZ" + "I" * (7 - i))
        self.add_stab("XXXXXXIII", order=[0, 3, 1, 4, 2, 5])
        self.add_stab("XXXIIIXXX", order=[0, 6, 1, 7, 2, 8])
        self.set_logical_Z(0, "Z" * 9)
        self.set_logical_X(0, "X" * 9)
