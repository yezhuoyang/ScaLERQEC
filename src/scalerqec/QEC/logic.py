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

``program()`` puts the circuit on real blocks of codes, and `logical_error_rate` measures how often
it fails::

    circuit = LogicalParser().parse(text)
    logical_error_rate(circuit.program(rounds=3), noise=SD6NoiseModel(0.001))

T gates can be written down, but have no program yet. ``logicQcompiler.py`` starts one level lower,
from blocks with explicit stabilizers.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..logical import Program
    from .ldpc import CheckMatrices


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
        super().__init__("CNOT", (control_block, control_index), (target_block, target_index))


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

    def program(
        self,
        rounds: int | None = None,
        families: Mapping[str, Callable[[int], CheckMatrices]] | None = None,
        **settings: Any,
    ) -> Program:
        """The circuit on real blocks of codes, for `logical_error_rate`, `diagnose` and `compare`.

        Every block begins in logical 0. The gates are transversal, and after each of them the
        checks of all blocks are measured. As in every `Program`, the detectors and the products of
        outcomes that are certain are found, the gates are proved, and a block that is not measured
        is tested at the end.

        Args:
            rounds: So often are the checks measured after every gate. By default the largest
                distance.
            families: What the code families are, as functions of the distance:
                ``{"mine": codes.color_code}``. Known are "surface" (with d^2 data qubits, or with
                d^2 + (d - 1)^2), "color" and "toric".
            settings: For `Program`, such as ``scheme="flag"``.

        Raises:
            ValueError: If a gate has no transversal form on these blocks, or if it is a T gate.
        """
        from ..logical import Program

        program = Program(**settings)
        codes = {name: _code(block, families or {}) for name, block in self._blocks.items()}
        rounds = max((b._d for b in self._blocks.values()), default=1) if rounds is None else rounds
        now = {name: program.block(code, "0", name) for name, code in codes.items()}
        fresh = set(now)
        if now:
            program.idle(rounds)
        for gate in self.gates:
            try:
                if isinstance(gate, (LogicalT, DistillT, InjectT)):
                    raise ValueError(
                        "a T gate has no program yet. docs/logical.md and docs/cultivation.md say "
                        "how T states are made and tested"
                    )
                names = [block._name for block, _ in gate.qubits]
                if many := [name for name in names if codes[name].k > 1]:
                    raise ValueError(
                        f"{many[0]} has several logical qubits, and a transversal gate acts on all "
                        "of them: write a Program for this"
                    )
                if isinstance(gate, LogicalReset):
                    if names[0] in fresh:
                        continue
                    if names[0] in now:
                        raise ValueError(f"{names[0]} is still in use: measure it before the reset")
                    now[names[0]] = program.block(codes[names[0]], "0", names[0])
                    fresh.add(names[0])
                elif gone := [name for name in names if name not in now]:
                    raise ValueError(f"{gone[0]} was measured: reset it before it is used again")
                elif isinstance(gate, LogicalMeasure):
                    program.measure(now.pop(names[0]), "Z")
                    fresh.discard(names[0])
                    continue
                elif isinstance(gate, LogicalH):
                    program.h(now[names[0]])
                    if not _same(now[names[0]].code, codes[names[0]]):
                        program.turn(now[names[0]])
                else:
                    program.cx(*(now[name] for name in names))
                fresh -= set(names) if not isinstance(gate, LogicalReset) else set()
                program.idle(rounds)
            except ValueError as error:
                raise ValueError(f"{gate!r}: {error}") from None
        return program

    def __repr__(self) -> str:
        return "".join(f"{gate!r}\n" for gate in self.gates)


def _code(
    block: CodeBlock, families: Mapping[str, Callable[[int], CheckMatrices]]
) -> CheckMatrices:
    """The code of a block: the one of its family with this distance and these numbers of qubits."""
    from .. import codes

    known = {
        "surface": (codes.surface_code, codes.planar_code),
        "color": (codes.color_code,),
        "toric": (codes.toric_code,),
    }
    makers = (families[block._type],) if block._type in families else known.get(block._type, ())
    if not makers:
        raise ValueError(
            f"the code family {block._type} is unknown: give it as "
            f"families={{{block._type!r}: a function of the distance}}"
        )
    found = [make(block._d) for make in makers]
    if same := [code for code in found if (code.n, code.k) == (block._n, block._k)]:
        return same[0]
    sizes = " or ".join(f"[{code.n},{code.k},{block._d}]" for code in found)
    raise ValueError(
        f"there is no code {block!r} in the family {block._type}: at this distance it has {sizes}"
    )


def _same(a: CheckMatrices, b: CheckMatrices) -> bool:
    return bool(a.hx.shape == b.hx.shape and (a.hx == b.hx).all() and (a.hz == b.hz).all())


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
        found = {kind: match for kind, r in _STATEMENTS.items() if (match := r.fullmatch(line))}
        if not found:
            declared = _BLOCK.fullmatch(line)
            if declared is None:
                raise ValueError("this is not a statement of LogicQ.")
            family, name, *numbers = declared.groups()
            if family not in circuit._qec_type_names:
                raise ValueError(f"the code family {family} is not declared.")
            circuit.add_block(CodeBlock(family, name, *map(int, numbers)))
            return

        def qubit(name: str, index: str) -> tuple[CodeBlock, int]:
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
