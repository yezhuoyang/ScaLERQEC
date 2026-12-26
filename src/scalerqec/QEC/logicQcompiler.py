"""From LogicQIR, logical gates on code blocks with explicit checks, to QStabIR.

A LogicQIR program defines blocks and lists operations on their logical qubits::

    [[7,1,3,'Standard']] q1 {
        IIIXXXX; IXXIIXX; XIXIXIX;
        IIIZZZZ; IZZIIZZ; ZIZIZIZ;
    }
    [[7,1,3,'Standard']] q2 { ... }

    Logical X q1[0]
    QECCycle q1
    Transversal CNOT q1[0], q2[0]
    c1 = Measure Logic Z q2[0]

QStabIR has the same operations on physical qubits. Every block gets the next ``n`` indices,
in the order of the definitions::

    X 0 , 1 , 2 , 3 , 4 , 5 , 6
    q1_s0_0 = Prop X[3]X[4]X[5]X[6]        one line for every check
    E_q1_0 = Decode q1_s0_0,q1_s0_1,...
    Correct E_q1_0
    CNOT 0->7 , 1->8 , 2->9 , 3->10 , 4->11 , 5->12 , 6->13
    c1 = Prop Z[7]Z[8]Z[9]Z[10]Z[11]Z[12]Z[13]

``Prop P`` measures the Pauli operator P. A gate is only compiled if it is a logical gate of
the codes: it must map checks to products of checks and act as named on the logical
operators, with the right signs, and leave all other logical qubits alone.
"""

from __future__ import annotations

import ast
import re
from enum import Enum

import stim

from .analyzer import IRAnalyzer, LogicalOperatorAnalyzer, gate_problem
from .qeccircuit import StabCode


class LogicQIRType(Enum):
    """The kinds of operations of LogicQIR."""

    QECCYCLE = 1
    TRANSVERSAL = 2
    LOGIC = 3
    MEASURE = 4


class LogicQIRInstruction:
    """An operation of LogicQIR. ``repr`` gives its line in a program."""

    def __init__(self, ir_type: LogicQIRType):
        self.ir_type = ir_type


class QECCycleInstruction(LogicQIRInstruction):
    """``QECCycle q1``: measure all checks of a block, decode and correct."""

    def __init__(self, block_name: str):
        super().__init__(LogicQIRType.QECCYCLE)
        self.block_name = block_name

    def __repr__(self) -> str:
        return f"QECCycle {self.block_name}"


class TransversalInstruction(LogicQIRInstruction):
    """``Transversal H q1[0]`` or ``Transversal CNOT q1[0], q2[0]``.

    The same physical gate on every qubit of a block, or on every pair of qubits with the
    same position in two blocks.
    """

    def __init__(self, gate: str, logical_qubits: list[str]):
        super().__init__(LogicQIRType.TRANSVERSAL)
        self.gate = gate
        self.logical_qubits = logical_qubits

    def __repr__(self) -> str:
        return f"Transversal {self.gate} {', '.join(self.logical_qubits)}"


class LogicInstruction(LogicQIRInstruction):
    """``Logical X q1[0]``, and the same for Z and H."""

    def __init__(self, gate: str, logical_qubits: list[str]):
        super().__init__(LogicQIRType.LOGIC)
        self.gate = gate
        self.logical_qubits = logical_qubits

    def __repr__(self) -> str:
        return f"Logical {self.gate} {', '.join(self.logical_qubits)}"


class MeasureInstruction(LogicQIRInstruction):
    """``c1 = Measure Logic Z q1[0]``."""

    def __init__(self, operator: str, logical_qubits: list[str], classical_bit: str):
        super().__init__(LogicQIRType.MEASURE)
        self.operator = operator
        self.logical_qubits = logical_qubits
        self.classical_bit = classical_bit

    def __repr__(self) -> str:
        return (
            f"{self.classical_bit} = Measure Logic {self.operator} {', '.join(self.logical_qubits)}"
        )


class QECCodeBlock:
    """A block of physical qubits with its code, a :class:`StabCode`.

    The text form has no logical operators. For k = 1, logical Z is Z on all qubits if that
    is a logical operator of the code. In other cases set it before compiling::

        program.code_blocks["q1"].code.set_logical_Z(0, "ZIIZIIZII")
    """

    def __init__(self, name: str, code: StabCode, scheme: str):
        self.name = name
        self.code = code
        self.scheme = scheme

    def __repr__(self) -> str:
        code = self.code
        checks = "".join(f"    {stab};\n" for stab in code.stabilizers)
        header = f"[[{code.n},{code.k},{code.d},{self.scheme!r}]] {self.name}"
        return f"{header} {{\n{checks}}}"


_HEADER = re.compile(r"\[\[(.*)\]\]\s*(\w+)\s*\{(.*)")
_MEASURE = re.compile(r"(\w+)\s*=\s*Measure\s+Logic\s+(\w+)\s+(.+)")
_GATE = re.compile(r"(Transversal|Logical)\s+(\w+)\s+(.+)")
_CYCLE = re.compile(r"QECCycle\s+(\w+)")
_QUBIT = re.compile(r"(\w+)(?:\s*\[\s*(\d+)\s*\])?")


class LogicQIRProgram:
    """Code blocks by name (``code_blocks``) and a list of ``instructions``."""

    def __init__(self) -> None:
        self.instructions: list[LogicQIRInstruction] = []
        self.code_blocks: dict[str, QECCodeBlock] = {}

    def parse_from_string(self, ir_string: str) -> None:
        """Add the blocks and instructions of a program in text form.

        There is one instruction per line, checks end with ``;`` or with the line, and ``#``
        starts a comment. The syntax is shown at the top of this module.

        Raises:
            ValueError: With the line, if it cannot be read.
        """
        # of the block that is being read: its parameters and its name, and its checks
        header: tuple[str, str] | None = None
        checks: list[str] = []
        for number, line in enumerate(ir_string.splitlines(), 1):
            text = line.split("#")[0].strip()
            if not text:
                continue
            try:
                if header is None and not text.startswith("[["):
                    self.add_instruction(self._read_instruction(text))
                    continue
                if header is None:
                    match = _HEADER.fullmatch(text)
                    if match is None:
                        raise ValueError("a block starts with [[n,k,d,'scheme']] name {")
                    parameters, name, text = match.groups()
                    header = parameters, name
                body, closed, rest = text.partition("}")
                if rest.strip():
                    raise ValueError("there is something after the end of the block")
                checks += [s for s in map(str.strip, body.split(";")) if s]
                if closed:
                    self._add_block(*header, checks)
                    header, checks = None, []
            except ValueError as error:
                raise ValueError(f"Line {number}, '{line.strip()}': {error}") from None
        if header is not None:
            raise ValueError(f"The block {header[1]} has no closing bracket.")

    @staticmethod
    def _read_instruction(line: str) -> LogicQIRInstruction:
        if match := _MEASURE.fullmatch(line):
            bit, operator, qubits = match.groups()
            return MeasureInstruction(operator, _split(qubits), bit)
        if match := _GATE.fullmatch(line):
            kind, gate, qubits = match.groups()
            if kind == "Logical":
                return LogicInstruction(gate, _split(qubits))
            return TransversalInstruction(gate, _split(qubits))
        if match := _CYCLE.fullmatch(line):
            return QECCycleInstruction(match.group(1))
        raise ValueError("this is not an instruction of LogicQIR")

    def _add_block(self, parameters: str, name: str, checks: list[str]) -> None:
        try:
            n, k, d, scheme = ast.literal_eval(f"[{parameters}]")
        except (SyntaxError, TypeError, ValueError):
            raise ValueError(f"[[{parameters}]] is not [[n,k,d,'scheme']]") from None
        if name in self.code_blocks:
            raise ValueError(f"there are two blocks {name}")
        code = StabCode(n, k, d)
        code.scheme = scheme
        for stab in checks:
            code.add_stab(stab)
        if k == 1 and LogicalOperatorAnalyzer(code).is_logical_operator("Z" * n):
            code.set_logical_Z(0, "Z" * n)
        self.code_blocks[name] = QECCodeBlock(name, code, scheme)

    def add_instruction(self, instruction: LogicQIRInstruction) -> None:
        """Append an operation to the program."""
        self.instructions.append(instruction)

    def __repr__(self) -> str:
        return "\n".join(map(repr, [*self.code_blocks.values(), *self.instructions]))


def _split(qubits: str) -> list[str]:
    return [label.strip() for label in qubits.split(",")]


class QStabIRType(Enum):
    """The kinds of operations of QStabIR."""

    PROP = 0
    DECODE = 1
    CORRECT = 2
    COMPOUNDPAULIS = 3
    X = 4
    Y = 5
    Z = 6
    H = 7
    CNOT = 8


class QStabIRInstruction:
    """An operation of QStabIR. ``repr`` gives its line in a program."""

    def __init__(self, ir_type: QStabIRType):
        self.ir_type = ir_type


class PropInstruction(QStabIRInstruction):
    """``c = Prop X[1]Z[4]``: measure a Pauli operator, given by physical qubits."""

    def __init__(self, pauli_string: str, classical_bit: str):
        super().__init__(QStabIRType.PROP)
        self.pauli_string = pauli_string
        self.classical_bit = classical_bit

    def __repr__(self) -> str:
        return f"{self.classical_bit} = Prop {self.pauli_string}"


class DecodeInstruction(QStabIRInstruction):
    """``E = Decode c0,c1``: find the error that explains the outcomes."""

    def __init__(self, classical_bits: list[str], error_variable: str):
        super().__init__(QStabIRType.DECODE)
        self.classical_bits = classical_bits
        self.error_variable = error_variable

    def __repr__(self) -> str:
        return f"{self.error_variable} = Decode {','.join(self.classical_bits)}"


class CorrectInstruction(QStabIRInstruction):
    """``Correct E``: undo the error that a Decode has found."""

    def __init__(self, error_variable: str):
        super().__init__(QStabIRType.CORRECT)
        self.error_variable = error_variable

    def __repr__(self) -> str:
        return f"Correct {self.error_variable}"


class CompoundPaulisInstruction(QStabIRInstruction):
    """``X[1]Z[4]``: apply a Pauli operator with different letters."""

    def __init__(self, pauli_string: str):
        super().__init__(QStabIRType.COMPOUNDPAULIS)
        self.pauli_string = pauli_string

    def __repr__(self) -> str:
        return self.pauli_string


class _OneGate(QStabIRInstruction):
    """The same one-qubit gate on several physical qubits, for example ``X 0 , 1 , 2``."""

    gate: QStabIRType

    def __init__(self, qubit_indices: list[int]):
        super().__init__(self.gate)
        self.qubit_indices = qubit_indices

    def __repr__(self) -> str:
        return f"{self.gate.name} {' , '.join(map(str, self.qubit_indices))}"


class XInstruction(_OneGate):
    """``X 0 , 1``: the gate X on physical qubits."""

    gate = QStabIRType.X


class YInstruction(_OneGate):
    """``Y 0 , 1``: the gate Y on physical qubits."""

    gate = QStabIRType.Y


class ZInstruction(_OneGate):
    """``Z 0 , 1``: the gate Z on physical qubits."""

    gate = QStabIRType.Z


class HInstruction(_OneGate):
    """``H 0 , 1``: the gate H on physical qubits."""

    gate = QStabIRType.H


class CNOTInstruction(QStabIRInstruction):
    """``CNOT 0->7 , 1->8``."""

    def __init__(self, control_target_pairs: list[tuple[int, int]]):
        super().__init__(QStabIRType.CNOT)
        self.control_target_pairs = control_target_pairs

    def __repr__(self) -> str:
        return "CNOT " + " , ".join(f"{c}->{t}" for c, t in self.control_target_pairs)


class QStabIRProgram:
    """A list of QStabIR ``instructions``."""

    def __init__(self) -> None:
        self.instructions: list[QStabIRInstruction] = []

    def add_instruction(self, instruction: QStabIRInstruction) -> None:
        """Append an operation to the program."""
        self.instructions.append(instruction)

    def __repr__(self) -> str:
        return "\n".join(map(repr, self.instructions))


class LogicQCompiler:
    """Compiles a :class:`LogicQIRProgram` to a :class:`QStabIRProgram`.

    It knows ``QECCycle``, ``Logical X/Z/H``, ``Transversal H``, ``Transversal CNOT``
    between two blocks and ``Measure Logic Z`` of one qubit.
    """

    def compile(self, logicalQIRprogram: LogicQIRProgram) -> QStabIRProgram:
        """Compile a program.

        Raises:
            ValueError: If a block is not a valid code, or if a logical qubit does not exist.
            NotImplementedError: If an operation is not one of those above, or if it is not
                a logical gate of the codes.
        """
        self._blocks, self._first, self._cycles = logicalQIRprogram.code_blocks, {}, {}
        qubits = 0
        for name, block in self._blocks.items():
            ok, problem = IRAnalyzer(block.code).verify_commutation()
            if not ok:
                raise ValueError(f"Block {name}: {problem}")
            self._first[name], self._cycles[name] = qubits, 0
            qubits += block.code.n
        self._result = QStabIRProgram()
        for instruction in logicalQIRprogram.instructions:
            try:
                if isinstance(instruction, QECCycleInstruction):
                    self._compile_qeccycle(instruction)
                elif isinstance(instruction, (TransversalInstruction, LogicInstruction)):
                    self._compile_gate(instruction)
                elif isinstance(instruction, MeasureInstruction):
                    self._compile_measure(instruction)
                else:
                    raise NotImplementedError("This is no operation of LogicQIR.")
            except (ValueError, NotImplementedError) as error:
                raise type(error)(f"'{instruction!r}': {error}") from None
        return self._result

    def _code(self, name: str) -> StabCode:
        if name not in self._blocks:
            raise ValueError(f"There is no block {name}.")
        return self._blocks[name].code

    def _logical_qubit(self, label: str) -> tuple[str, int]:
        """``"q1[0]"`` as ``("q1", 0)``; without an index it is qubit 0."""
        match = _QUBIT.fullmatch(label)
        if match is None:
            raise ValueError(f"{label!r} is not a logical qubit like q1[0].")
        name, index = match.group(1), int(match.group(2) or 0)
        if index not in range(self._code(name).k):
            raise ValueError(f"Block {name} has k = {self._code(name).k} logical qubits.")
        return name, index

    def _physical(self, name: str, pauli: str) -> str:
        """A Pauli string of a block by its physical qubits, for example ``X[8]Z[9]``."""
        first = self._first[name]
        return "".join(f"{p}[{first + q}]" for q, p in enumerate(pauli) if p != "I")

    def _logical_operators(self, name: str) -> tuple[list[str], list[str]]:
        """The logical X and the logical Z operators of a block, checked."""
        code, analyzer = self._code(name), LogicalOperatorAnalyzer(self._code(name))
        xs = [analyzer.determine_logical_X(j) for j in range(code.k)]
        return xs, [code._logicalZ[j] for j in range(code.k)]

    def _compile_qeccycle(self, instruction: QECCycleInstruction) -> None:
        name = instruction.block_name
        code, cycle = self._code(name), self._cycles[name]
        self._cycles[name] += 1
        bits = [f"{name}_s{cycle}_{s}" for s in range(len(code.stabilizers))]
        for bit, stab in zip(bits, code.stabilizers):
            self._result.add_instruction(PropInstruction(self._physical(name, stab), bit))
        error = f"E_{name}_{cycle}"
        self._result.add_instruction(DecodeInstruction(bits, error))
        self._result.add_instruction(CorrectInstruction(error))

    def _compile_measure(self, instruction: MeasureInstruction) -> None:
        if instruction.operator.upper() != "Z" or len(instruction.logical_qubits) != 1:
            raise NotImplementedError("Only logical Z of one qubit can be measured.")
        name, index = self._logical_qubit(instruction.logical_qubits[0])
        pauli = self._logical_operators(name)[1][index]
        self._result.add_instruction(
            PropInstruction(self._physical(name, pauli), instruction.classical_bit)
        )

    def _compile_gate(self, instruction: TransversalInstruction | LogicInstruction) -> None:
        gate = instruction.gate.upper()
        transversal = isinstance(instruction, TransversalInstruction)
        if gate not in (("H", "CNOT") if transversal else ("X", "Z", "H")):
            raise NotImplementedError("Known are Transversal H and CNOT and Logical X, Z and H.")
        count = 2 if gate == "CNOT" else 1
        if len(instruction.logical_qubits) != count:
            raise ValueError(f"{gate} acts on {count} logical qubit{'s' * (count > 1)}.")
        qubits = [self._logical_qubit(label) for label in instruction.logical_qubits]
        if gate == "CNOT":
            self._compile_cnot(*qubits)
            return
        ((name, index),) = qubits
        first = self._first[name]
        if gate == "H":
            analyzer = LogicalOperatorAnalyzer(self._code(name))
            circuit = analyzer.determine_logical_H(index)
            targets = [first + t.value for op in circuit for t in op.targets_copy()]
            self._result.add_instruction(HInstruction(targets))
            return
        pauli = self._logical_operators(name)["XZ".index(gate)][index]
        letters = set(pauli) - {"I"}
        if len(letters) > 1:
            compound = CompoundPaulisInstruction(self._physical(name, pauli))
            self._result.add_instruction(compound)
            return
        kinds = {"X": XInstruction, "Y": YInstruction, "Z": ZInstruction}
        targets = [first + q for q, p in enumerate(pauli) if p != "I"]
        self._result.add_instruction(kinds[letters.pop()](targets))

    def _compile_cnot(self, control: tuple[str, int], target: tuple[str, int]) -> None:
        """CNOT from every qubit of one block to the qubit in the same place of the other."""
        (a, i), (b, j) = control, target
        n, k = self._code(a).n, self._code(a).k
        if a == b or self._code(b).n != n:
            raise NotImplementedError("A transversal CNOT needs two blocks of the same size.")
        # Both blocks as one code of 2n qubits.
        none = "I" * n
        xs_a, zs_a = self._logical_operators(a)
        xs_b, zs_b = self._logical_operators(b)
        problem = gate_problem(
            stim.Circuit(f"CX {' '.join(f'{q} {n + q}' for q in range(n))}"),
            [s + none for s in self._code(a).stabilizers]
            + [none + s for s in self._code(b).stabilizers],
            [x + none for x in xs_a] + [none + x for x in xs_b],
            [z + none for z in zs_a] + [none + z for z in zs_b],
            stim.Circuit(f"CX {i} {k + j}"),
        )
        if problem:
            raise NotImplementedError(
                f"CNOT on every pair of qubits is no logical CNOT: {problem}."
            )
        pairs = [(self._first[a] + q, self._first[b] + q) for q in range(n)]
        self._result.add_instruction(CNOTInstruction(pairs))
