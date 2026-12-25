"""LogicQ: circuits of logical gates, and a parser for their text form.

A program declares code families, allocates code blocks ``[n, k, d]`` and applies logical
gates to the logical qubits of the blocks::

    Type surface
    surface q1 [13,1,3]
    surface q2 [13,1,3]
    LogicalH q1[0]
    LogicalCNOT q1[0], q2[0]
    t0 = Distill15to1_T[d=25]
    InjectT q1[0], t0
    c[0] = LogicalMeasure q1[0]
    c[1] = LogicalMeasure q2[0]

This is a data structure only: it is not compiled to physical gates. ``logicQcompiler.py``
starts one level lower, from blocks with explicit stabilizers.
"""

from __future__ import annotations

import re


class CodeBlock:
    """A block of physical qubits that holds logical qubits.

    Args:
        type: Code family, for example ``"surface"``.
        name: Name of the block in its circuit.
        n: Number of physical qubits.
        k: Number of logical qubits.
        d: Code distance.
    """

    def __init__(self, type: str, name: str, n: int, k: int, d: int):
        self._type = type
        self._name = name
        self._n = n
        self._k = k
        self._d = d

    def __repr__(self) -> str:
        return f"{self._name}[{self._n},{self._k},{self._d}]"


class LogicalGate:
    """An operation on logical qubits. ``repr`` gives its line in a program.

    Args:
        type: Kind of the operation, for example ``"H"``.
        qubits: Its logical qubits as pairs ``(block, index)``.
    """

    def __init__(self, type: str, *qubits: tuple[CodeBlock, int]):
        self._type = type
        self._qubits = qubits

    @property
    def type(self) -> str:
        """Kind of the operation."""
        return self._type

    @property
    def qubits(self) -> tuple[tuple[CodeBlock, int], ...]:
        """The logical qubits as pairs ``(block, index)``."""
        return self._qubits

    def __repr__(self) -> str:
        return f"Logical{self._type} {self._names()}"

    def _names(self) -> str:
        return ", ".join(f"{block._name}[{index}]" for block, index in self._qubits)


class LogicalH(LogicalGate):
    """Logical Hadamard gate."""

    def __init__(self, block: CodeBlock, index: int):
        super().__init__("H", (block, index))


class LogicalT(LogicalGate):
    """Logical T gate."""

    def __init__(self, block: CodeBlock, index: int):
        super().__init__("T", (block, index))


class LogicalReset(LogicalGate):
    """Reset of a logical qubit to logical 0."""

    def __init__(self, block: CodeBlock, index: int):
        super().__init__("Reset", (block, index))


class LogicalCNOT(LogicalGate):
    """Logical CNOT gate between two logical qubits, in one block or in two."""

    def __init__(
        self,
        control_block: CodeBlock,
        control_index: int,
        target_block: CodeBlock,
        target_index: int,
    ):
        super().__init__(
            "CNOT", (control_block, control_index), (target_block, target_index)
        )


class LogicalMeasure(LogicalGate):
    """Destructive measurement of logical Z. The outcome goes to classical bit *cindex*."""

    def __init__(self, block: CodeBlock, cindex: int, index: int):
        super().__init__("Measure", (block, index))
        self._cindex = cindex

    @property
    def cindex(self) -> int:
        """Index of the classical bit."""
        return self._cindex

    def __repr__(self) -> str:
        return f"c[{self._cindex}] = {super().__repr__()}"


class DistillT(LogicalGate):
    """15-to-1 distillation of a T state at distance *d*, known afterwards by its handle."""

    def __init__(self, magic_T_handle: str, d: int):
        super().__init__("Distill")
        self._magic_T_handle = magic_T_handle
        self._d = d

    def __repr__(self) -> str:
        return f"{self._magic_T_handle} = Distill15to1_T[d={self._d}]"


class InjectT(LogicalGate):
    """T gate on a logical qubit by teleportation. It uses up the T state of the handle."""

    def __init__(self, dest_block: CodeBlock, dest_index: int, magic_T_handle: str):
        super().__init__("InjectT", (dest_block, dest_index))
        self._magic_T_handle = magic_T_handle

    def __repr__(self) -> str:
        return f"InjectT {self._names()}, {self._magic_T_handle}"


class LogicalCircuit:
    """Code blocks and a list of logical gates, checked when they are added."""

    def __init__(self) -> None:
        self.gates: list[LogicalGate] = []
        self._qec_type_names: list[str] = []
        self._blocks: dict[str, CodeBlock] = {}
        self._MGT_handles: list[str] = []

    def add_qec_type(self, qec_type: str) -> None:
        """Declare a code family, for example ``"surface"``."""
        self._qec_type_names.append(qec_type)

    def add_block(self, block: CodeBlock) -> None:
        """Add a code block.

        Raises:
            ValueError: If there is a block of this name.
        """
        if block._name in self._blocks:
            raise ValueError(f"There are two blocks {block._name}.")
        self._blocks[block._name] = block

    def add_MGT_handle(self, handle: str) -> None:
        """Declare a T state from elsewhere, for one :class:`InjectT`."""
        self._MGT_handles.append(handle)

    def add_gate(self, gate: LogicalGate) -> None:
        """Append a gate.

        Raises:
            ValueError: If a logical qubit does not exist, if a CNOT has twice the same one,
                or if the T state of an ``InjectT`` does not exist or is used up.
        """
        for block, index in gate.qubits:
            if index not in range(block._k):
                raise ValueError(
                    f"Index {index} out of range for block {block._name} "
                    f"with {block._k} logical qubits."
                )
        if len(set(gate.qubits)) < len(gate.qubits):
            raise ValueError(f"{gate!r} uses the same logical qubit twice.")
        if isinstance(gate, DistillT):
            self.add_MGT_handle(gate._magic_T_handle)
        if isinstance(gate, InjectT):
            if gate._magic_T_handle not in self._MGT_handles:
                raise ValueError(
                    f"There is no T state {gate._magic_T_handle}, or it is already used."
                )
            self._MGT_handles.remove(gate._magic_T_handle)
        self.gates.append(gate)

    def __repr__(self) -> str:
        return "".join(f"{gate!r}\n" for gate in self.gates)


_QUBIT = r"(\w+)\s*\[\s*(\d+)\s*\]"
_BLOCK = re.compile(r"(\w+)\s+(\w+)\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]")
_STATEMENTS = {
    "Type": re.compile(r"Type\s+(\w+)"),
    "Gate": re.compile(rf"Logical(H|T|Reset)\s+{_QUBIT}"),
    "CNOT": re.compile(rf"LogicalCNOT\s+{_QUBIT}\s*,\s*{_QUBIT}"),
    "Measure": re.compile(rf"c\s*\[\s*(\d+)\s*\]\s*=\s*LogicalMeasure\s+{_QUBIT}"),
    "Distill": re.compile(r"(\w+)\s*=\s*Distill15to1_T\s*\[\s*d\s*=\s*(\d+)\s*\]"),
    "InjectT": re.compile(rf"InjectT\s+{_QUBIT}\s*,\s*(\w+)"),
}


class LogicalParser:
    """Reads the text form of a :class:`LogicalCircuit`. See the top of this module.

    There is one statement per line; ``#`` starts a comment. Further gates are ``LogicalT``
    and ``LogicalReset``.
    """

    def parse(self, logical_circ_string: str) -> LogicalCircuit:
        """Read a program.

        Raises:
            ValueError: With the line, if a statement is not known or not valid.
        """
        circuit = LogicalCircuit()
        for number, line in enumerate(logical_circ_string.splitlines(), 1):
            line = line.split("#")[0].strip()
            if line:
                try:
                    self._read(line, circuit)
                except ValueError as error:
                    raise ValueError(f"Line {number}, '{line}': {error}") from None
        return circuit

    def _read(self, line: str, circuit: LogicalCircuit) -> None:
        found = {
            kind: match
            for kind, r in _STATEMENTS.items()
            if (match := r.fullmatch(line))
        }
        if not found:
            block = _BLOCK.fullmatch(line)
            if block is None:
                raise ValueError("this is not a statement of LogicQ.")
            family, name, *numbers = block.groups()
            if family not in circuit._qec_type_names:
                raise ValueError(f"the code family {family} is not declared.")
            circuit.add_block(CodeBlock(family, name, *map(int, numbers)))
            return

        def qubit(name, index):
            if name not in circuit._blocks:
                raise ValueError(f"there is no block {name}.")
            return circuit._blocks[name], int(index)

        ((kind, match),) = found.items()
        words = match.groups()
        if kind == "Type":
            circuit.add_qec_type(words[0])
        elif kind == "Gate":
            gates = {"H": LogicalH, "T": LogicalT, "Reset": LogicalReset}
            circuit.add_gate(gates[words[0]](*qubit(*words[1:])))
        elif kind == "CNOT":
            circuit.add_gate(LogicalCNOT(*qubit(*words[:2]), *qubit(*words[2:])))
        elif kind == "Measure":
            block, index = qubit(*words[1:])
            circuit.add_gate(LogicalMeasure(block, int(words[0]), index))
        elif kind == "Distill":
            circuit.add_gate(DistillT(words[0], int(words[1])))
        else:
            circuit.add_gate(InjectT(*qubit(*words[:2]), words[2]))
