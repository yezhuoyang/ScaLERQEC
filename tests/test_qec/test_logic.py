"""LogicQ (logic.py) and the compiler from LogicQIR to QStabIR (logicQcompiler.py).

The compiled programs are run on a stabilizer simulator. Only their text is used, so that
it must say everything.
"""

import itertools
import re

import pytest
import stim

from scalerqec import codes
from scalerqec.logical import Program
from scalerqec.QEC.logic import (
    CodeBlock,
    InjectT,
    LogicalCircuit,
    LogicalCNOT,
    LogicalGate,
    LogicalH,
    LogicalParser,
)
from scalerqec.QEC.logicQcompiler import (
    LogicQCompiler,
    LogicQIRInstruction,
    LogicQIRProgram,
    LogicQIRType,
)
from scalerqec.QEC.small import ShorCode, fivequbitCode, steaneCode
from scalerqec.QEC.surface import SurfaceCode

LOGICQ = """
Type surface
surface q1 [13,1,3]     # a comment
surface q2 [25,2,3]

LogicalH q1[0]
LogicalReset q2[1]
LogicalT q2[1]
LogicalCNOT q1[0], q2[1]
LogicalCNOT q2[0],q2[1]
t0 = Distill15to1_T[d=25]
InjectT q1[0], t0
c[3] = LogicalMeasure q1[0]
"""


# ---------------------------------------------------------------- LogicQ


def test_every_statement_is_read():
    """T, Reset, Distill and InjectT used to vanish or crash (audit QB-25, QB-26)."""
    circuit = LogicalParser().parse(LOGICQ)
    assert repr(circuit) == (
        "LogicalH q1[0]\n"
        "LogicalReset q2[1]\n"
        "LogicalT q2[1]\n"
        "LogicalCNOT q1[0], q2[1]\n"
        "LogicalCNOT q2[0], q2[1]\n"
        "t0 = Distill15to1_T[d=25]\n"
        "InjectT q1[0], t0\n"
        "c[3] = LogicalMeasure q1[0]\n"
    )
    assert [gate.type for gate in circuit.gates[:3]] == ["H", "Reset", "T"]
    assert circuit.gates[-1].cindex == 3
    assert circuit.gates[3].qubits[1][0]._d == 3


@pytest.mark.parametrize(
    "line, problem",
    [
        ("Banana q1[0]", "not a statement"),
        ("LogicalX q1[0]", "not a statement"),
        ("LogicalCNTO q1[0], q2[0]", "not a statement"),
        ("LogicalH q1", "not a statement"),
        ("LogicalH q1[0] q2[0]", "not a statement"),
        ("c1 = LogicalMeasure q1[0]", "not a statement"),
        ("c[0] = Banana q1[0]", "not a statement"),
        ("surface q3 [13,1]", "not a statement"),
        ("surfac q3 [13,1,3]", "code family surfac is not declared"),
        ("surface q1 [13,1,3]", "two blocks q1"),
        ("LogicalH q3[0]", "no block q3"),
        ("LogicalH q1[1]", "Index 1 out of range for block q1"),
        ("LogicalCNOT q1[0], q2[2]", "Index 2 out of range for block q2"),
        ("LogicalCNOT q2[1], q2[1]", "the same logical qubit twice"),
        ("InjectT q1[0], t1", "no T state t1"),
        ("InjectT q1[0], t0", "already used"),
    ],
)
def test_other_lines_are_refused_with_their_number(line, problem):
    where = f"Line {len(LOGICQ.splitlines()) + 1}, '{line}'"
    with pytest.raises(ValueError, match=re.escape(where)) as error:
        LogicalParser().parse(LOGICQ + line)
    assert problem in str(error.value)


def test_a_parser_forgets_the_last_program():
    parser = LogicalParser()
    parser.parse(LOGICQ)
    with pytest.raises(ValueError, match="no block q1"):
        parser.parse("LogicalH q1[0]")


def test_the_same_checks_without_the_parser():
    block, circuit = CodeBlock("surface", "q", 13, 1, 3), LogicalCircuit()
    circuit.add_block(block)
    circuit.add_MGT_handle("t0")
    circuit.add_gate(InjectT(block, 0, "t0"))  # used to raise an AttributeError (QB-25)
    with pytest.raises(ValueError, match="already used"):
        circuit.add_gate(InjectT(block, 0, "t0"))
    with pytest.raises(ValueError, match="out of range"):
        circuit.add_gate(LogicalH(block, -1))
    with pytest.raises(ValueError, match="twice"):
        circuit.add_gate(LogicalCNOT(block, 0, block, 0))
    assert repr(circuit) == "InjectT q[0], t0\n" and isinstance(circuit.gates[0], LogicalGate)


BELL = """
Type {family}
{family} q1 {size}
{family} q2 {size}
LogicalReset q2[0]
LogicalH q1[0]
LogicalCNOT q1[0], q2[0]
c[0] = LogicalMeasure q1[0]
c[1] = LogicalMeasure q2[0]
"""


@pytest.mark.parametrize(
    "family, size", [("surface", "[9,1,3]"), ("surface", "[13,1,3]"), ("color", "[7,1,3]")]
)
def test_a_circuit_becomes_a_program(family, size):
    """The two outcomes of a Bell pair agree, and this is the only thing that is certain."""
    program = LogicalParser().parse(BELL.format(family=family, size=size)).program(rounds=2)
    assert program.logical == stim.Circuit("R 0 1\nH 0\nCX 0 1\nM 0 1")
    circuit = program.circuit()
    assert (
        circuit.num_observables == 1
        and not circuit.compile_detector_sampler(seed=1).sample(50, append_observables=True).any()
    )
    assert circuit.num_qubits == 2 * {"[9,1,3]": 17, "[13,1,3]": 25, "[7,1,3]": 13}[size]


def test_the_program_is_the_one_that_a_person_would_write():
    program = (
        LogicalParser()
        .parse(BELL.format(family="mine", size="[9,1,3]"))
        .program(2, families={"mine": codes.surface_code}, scheme="flag")
    )
    same = Program(scheme="flag")
    a, b = same.block(codes.surface_code(3), "0"), same.block(codes.surface_code(3), "0")
    same.idle(2)
    same.h(a)
    same.turn(a)
    same.idle(2)
    same.cx(a, b)
    same.idle(2)
    same.measure(a, "Z")
    same.measure(b, "Z")
    assert program.circuit() == same.circuit()


def test_a_block_can_be_used_again():
    text = (
        "Type color\ncolor a [7,1,3]\nLogicalH a[0]\nLogicalH a[0]\nc[0] = LogicalMeasure "
        "a[0]\nLogicalReset a[0]\nc[1] = LogicalMeasure a[0]"
    )
    program = LogicalParser().parse(text).program(1)
    assert program.circuit().num_observables == 2 and program.blocks == []
    assert LogicalCircuit().program().circuit().num_qubits == 0  # nothing at all


def test_a_block_that_was_only_measured_can_be_reset():
    start = """
        Type surface
        surface q1 [9,1,3]
        surface q2 [9,1,3]
        c[0] = LogicalMeasure q1[0]
        LogicalReset q1[0]
    """
    program = LogicalParser().parse(start).program(rounds=2)
    assert [block.name for block in program.blocks] == ["q2", "q1"]
    assert "1 -> X_q1" in LogicalParser().parse(start + "LogicalH q1[0]").program(rounds=2).flows()


@pytest.mark.parametrize(
    "lines, problem",
    [
        (["surface a [9,1,3]", "LogicalT a[0]"], r"^LogicalT a\[0\]: a T gate has no program yet"),
        (["t = Distill15to1_T[d=3]"], "Distill15to1.*no program yet"),
        (["surface a [9,1,3]", "LogicalH a[0]", "LogicalReset a[0]"], "a is still in use"),
        (["surface a [9,1,3]", "c[0] = LogicalMeasure a[0]", "LogicalH a[0]"], "a was measured"),
        (["surface a [9,1,3]", "surface b [13,1,3]", "LogicalCNOT a[0], b[0]"], "same number"),
        (["surface a [10,1,3]"], r"there is no code a\[10,1,3\].*\[9,1,3\] or \[13,1,3\]"),
        (["Type toric", "toric a [18,2,3]", "LogicalH a[1]"], "a has several logical qubits"),
        (["Type golden", "golden a [9,1,3]"], "the code family golden is unknown"),
    ],
)
def test_what_has_no_program(lines, problem):
    circuit = LogicalParser().parse("\n".join(["Type surface", *lines]))
    with pytest.raises(ValueError, match=problem):
        circuit.program(1)


# ---------------------------------------------------------------- LogicQIR to QStabIR


def block(name, code):
    checks = "".join(f"  {stab};\n" for stab in code.stabilizers)
    return f"[[{code.n},{code.k},{code.d},'Standard']] {name} {{\n{checks}}}\n"


def parse(codes, lines):
    program = LogicQIRProgram()
    program.parse_from_string("".join(block(*item) for item in codes.items()) + lines)
    return program


def compile_text(codes, lines):
    return repr(LogicQCompiler().compile(parse(codes, lines)))


def pauli(text, n):
    result = stim.PauliString(n)
    for letter, qubit in re.findall(r"([XYZ])\[(\d+)\]", text):
        result[int(qubit)] = letter
    return result


def lightest(checks, bits, n):
    """The lightest Pauli operator that anticommutes with exactly the checks with bit 1."""
    for weight in range(n):
        for qubits in itertools.combinations(range(n), weight):
            for letters in itertools.product("XZY", repeat=weight):
                error = pauli("".join(f"{p}[{q}]" for p, q in zip(letters, qubits)), n)
                if all(error.commutes(c) != bit for c, bit in zip(checks, bits)):
                    return error


def run(text, n):
    """Run QStabIR on qubits that start in 0, with a perfect decoder. Returns all bits."""
    simulator, measured, errors = stim.TableauSimulator(), {}, {}
    simulator.set_num_qubits(n)
    for line in text.splitlines():
        if match := re.fullmatch(r"(\w+) = Prop ((?:[XYZ]\[\d+\])+)", line):
            check = pauli(match[2], n)
            measured[match[1]] = check, simulator.measure_observable(check)
        elif match := re.fullmatch(r"(\w+) = Decode ([\w,]+)", line):
            errors[match[1]] = lightest(*zip(*(measured[c] for c in match[2].split(","))), n)
        elif match := re.fullmatch(r"Correct (\w+)", line):
            simulator.do(errors[match[1]])
        elif match := re.fullmatch(r"CNOT ([-> ,\d]+)", line):
            simulator.do(stim.Circuit("CX " + re.sub(r"\D+", " ", match[1])))
        elif match := re.fullmatch(r"([XYZH]) (\d+(?: , \d+)*)", line):
            simulator.do(stim.Circuit(line.replace(",", "")))
        else:
            assert re.fullmatch(r"([XYZ]\[\d+\])+", line), line
            simulator.do(pauli(line, n))
    return {name: int(bit) for name, (check, bit) in measured.items()}


STEANE = {"q1": steaneCode(), "q2": steaneCode()}


@pytest.mark.parametrize("on_q1, on_q2", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_logical_x_cnot_and_measurement_of_two_blocks(on_q1, on_q2):
    lines = "QECCycle q1\nQECCycle q2\n"
    lines += "Logical X q1[0]\n" * on_q1 + "Logical X q2[0]\n" * on_q2
    lines += "a = Measure Logic Z q1[0]\nb = Measure Logic Z q2[0]\n"
    lines += "Transversal CNOT q1[0], q2[0]\nQECCycle q1\nQECCycle q2\n"
    lines += "c = Measure Logic Z q1[0]\nd = Measure Logic Z q2[0]\n"
    bits = run(compile_text(STEANE, lines), 14)
    assert (bits["a"], bits["b"]) == (on_q1, on_q2)
    assert (bits["c"], bits["d"]) == (on_q1, on_q1 ^ on_q2)
    assert not any(bits[f"{q}_s1_{s}"] for q in STEANE for s in range(6))


def test_logical_h_turns_z_into_x():
    lines = "QECCycle q2\nLogical H q2[0]\n{}\nTransversal H q2\nc = Measure Logic Z q2"
    for gate, expected in ("Logical Z q2[0]", 1), ("QECCycle q2", 0), ("", 0):
        bits = run(compile_text(STEANE, lines.format(gate)), 14)
        assert bits["c"] == expected


@pytest.mark.parametrize("make", [steaneCode, fivequbitCode, ShorCode, lambda: SurfaceCode(3)])
def test_logical_x_flips_logical_z_and_keeps_the_checks(make):
    code = make()
    lines = "QECCycle q\na = Measure Logic Z q[0]\nLogical X q[0]\nQECCycle q\n"
    lines += "b = Measure Logic Z q[0]\nLogical Z q[0]\nQECCycle q\nc = Measure Logic Z q[0]"
    bits = run(compile_text({"q": code}, lines), code.n)
    assert bits["b"] == bits["c"] == 1 - bits["a"]
    assert not any(
        bits[f"q_s{cycle}_{s}"] for cycle in (1, 2) for s in range(len(code.stabilizers))
    )


def test_mixed_logical_operators():
    """A logical X that is not X on all qubits, in a block that does not start at 0."""
    program = parse({"q": steaneCode()}, "[[2,1,1,'Standard']] r {\nXZ\n}\nLogical X r[0]")
    program.code_blocks["r"].code.set_logical_Z(0, "IZ")
    compiled = LogicQCompiler().compile(program)
    assert repr(compiled) in ("Z[7]X[8]", "Y[7]Y[8]", "Y[7]X[8]", "Z[7]Y[8]")
    program.instructions.clear()
    program.parse_from_string("Logical Z r[0]\nc = Measure Logic Z r[0]")
    assert repr(LogicQCompiler().compile(program)) == "Z 8\nc = Prop Z[8]"


def test_the_output_names_physical_qubits():
    """Measurements of two blocks used to be the same text (audit QB-23)."""
    lines = "c1 = Measure Logic Z q1[0]\nc2 = Measure Logic Z q2[0]"
    text = compile_text({"q1": fivequbitCode(), "q2": fivequbitCode()}, lines)
    assert text == "c1 = Prop Z[0]Z[1]Z[2]Z[3]Z[4]\nc2 = Prop Z[5]Z[6]Z[7]Z[8]Z[9]"


def test_a_compiler_keeps_nothing_from_the_last_program():
    """Counters and logical operators used to survive (audit QB-23)."""
    compiler = LogicQCompiler()
    first = parse(STEANE, "Logical X q1[0]\nQECCycle q1\nQECCycle q1")
    text = repr(compiler.compile(first))
    assert repr(compiler.compile(first)) == text
    assert re.findall(r"E_\w+(?= =)", text) == ["E_q1_0", "E_q1_1"]
    other = parse({}, "[[3,1,1,'Standard']] q1 {\nZII; IZI\n}\nLogical X q1[0]")
    other.code_blocks["q1"].code.set_logical_Z(0, "IIZ")
    assert repr(compiler.compile(other)) == "X 2"


@pytest.mark.parametrize(
    "make, gate, reason",
    [
        (fivequbitCode, "Transversal H q1[0]", "maps the check XZZXI to ZXXZI"),
        (fivequbitCode, "Logical H q1[0]", "maps the check XZZXI to ZXXZI"),
        (
            fivequbitCode,
            "Transversal CNOT q1[0], q2[0]",
            "maps the check XZZXIIIIII to",
        ),
        (ShorCode, "Transversal H q1[0]", "not a product of checks"),
        (lambda: SurfaceCode(3), "Logical H q1[0]", "not a product of checks"),
    ],
)
def test_gates_that_are_not_logical_are_refused(make, gate, reason):
    """They used to be compiled for every code (audit QB-24)."""
    with pytest.raises(NotImplementedError, match=reason) as error:
        compile_text({"q1": make(), "q2": make()}, gate)
    assert str(error.value).startswith(f"'{gate}'")


@pytest.mark.parametrize("make", [ShorCode, steaneCode, lambda: SurfaceCode(3)])
def test_cnot_is_transversal_for_css_codes(make):
    n = make().n
    text = compile_text({"q1": make(), "q2": make()}, "Transversal CNOT q2[0], q1[0]")
    assert text == "CNOT " + " , ".join(f"{n + q}->{q}" for q in range(n))


def two_blocks_of_two(line):
    """Two blocks a and b with two logical qubits each, and one instruction."""
    program = parse({}, "")
    for name in "ab":
        program.parse_from_string(f"[[4,2,2,'Standard']] {name} {{ XXXX; ZZZZ }}")
        for j, z in enumerate(["ZZII", "ZIZI"]):
            program.code_blocks[name].code.set_logical_Z(j, z)
    program.parse_from_string(line)
    return program


@pytest.mark.parametrize(
    "line, compiled",
    [
        ("Logical Z b[0]", "Z 4 , 5"),
        ("Logical Z b[1]", "Z 4 , 6"),
        ("c = Measure Logic Z a[0]", "c = Prop Z[0]Z[1]"),
        ("c = Measure Logic Z b[1]", "c = Prop Z[4]Z[6]"),
    ],
)
def test_the_second_logical_qubit_of_a_block(line, compiled):
    assert repr(LogicQCompiler().compile(two_blocks_of_two(line))) == compiled


def test_a_transversal_cnot_on_two_logical_qubits_is_refused():
    program = two_blocks_of_two("Transversal CNOT a[0], b[0]")
    with pytest.raises(NotImplementedError, match="no logical CNOT: it does not map logical X1"):
        LogicQCompiler().compile(program)


@pytest.mark.parametrize(
    "line, error, problem",
    [
        ("QECCycle q3", ValueError, "no block q3"),
        ("Logical X q3[0]", ValueError, "no block q3"),
        ("Logical X q1[1]", ValueError, "k = 1"),
        ("Logical X q1[0], q2[0]", ValueError, "acts on 1 logical qubit"),
        ("Logical S q1[0]", NotImplementedError, "Known are"),
        ("Transversal T q1[0]", NotImplementedError, "Known are"),
        ("Transversal X q1[0]", NotImplementedError, "Known are"),
        ("Logical CNOT q1[0], q2[0]", NotImplementedError, "Known are"),
        ("Transversal CNOT q1[0]", ValueError, "acts on 2 logical qubits"),
        ("Transversal CNOT q1[0], q1[0]", NotImplementedError, "two blocks"),
        ("Transversal CNOT q1[0], q4[0]", NotImplementedError, "same size"),
        ("c = Measure Logic X q1[0]", NotImplementedError, "Only logical Z"),
        ("c = Measure Logic Z q1[0], q2[0]", NotImplementedError, "Only logical Z"),
        ("Logical X q1[x]", ValueError, "not a logical qubit"),
        ("Logical Z r[0]", ValueError, "Logical Z is not defined"),
    ],
)
def test_what_cannot_be_compiled_is_refused(line, error, problem):
    program = parse({**STEANE, "q4": fivequbitCode()}, "[[2,1,1,'Standard']] r {\nZX\n}\n" + line)
    with pytest.raises(error, match=problem) as raised:
        LogicQCompiler().compile(program)
    assert repr(program.instructions[0]) in str(raised.value)


def test_an_operation_of_another_kind_is_refused():
    program = parse(STEANE, "")
    program.add_instruction(LogicQIRInstruction(LogicQIRType.LOGIC))
    with pytest.raises(NotImplementedError, match="no operation of LogicQIR"):
        LogicQCompiler().compile(program)


def test_blocks_that_are_no_code_are_refused():
    program = parse({}, "[[3,1,1,'Standard']] q {\nZZI\nXII\n}\nQECCycle q")
    with pytest.raises(ValueError, match="Block q: .* do not commute"):
        LogicQCompiler().compile(program)


@pytest.mark.parametrize(
    "text, problem",
    [
        ("Logicla X q1[0]", "Line 1, 'Logicla X q1[0]': this is not an instruction"),
        ("\nQECCycle", "Line 2"),
        ("c1 = Measure Z q1[0]", "not an instruction"),
        ("[[3,1,1,'Standard']] q\nZZI", "a block starts with"),
        ("[[3,1,1]] q {\nZZI\n}", "is not [[n,k,d,'scheme']]"),
        ("[[3,1,1,'standard']] q {\nZZI\n}", "Unknown scheme"),
        ("[[3,1,1,'Standard']] q {\nZZ\n}", "'ZZ'"),
        ("[[3,1,1,'Standard']] q {\nZZI\n} QECCycle q", "after the end of the block"),
        ("[[3,1,1,'Standard']] q {\nZZI\nQECCycle q", "no closing bracket"),
        ("[[3,1,1,'Standard']] q {ZZI}\n[[3,1,1,'Standard']] q {ZZI}", "two blocks q"),
    ],
)
def test_text_that_cannot_be_read_is_refused(text, problem):
    with pytest.raises(ValueError, match=re.escape(problem)):
        LogicQIRProgram().parse_from_string(text)


def test_a_program_can_be_written_and_read_again():
    lines = (
        "Logical X q1[0]\nQECCycle q1\nTransversal CNOT q1[0], q2[0]\nc1 = Measure Logic Z q2[0]"
    )
    program = parse(STEANE, lines)
    again = LogicQIRProgram()
    again.parse_from_string(repr(program))
    assert repr(again) == repr(program)
    assert repr(program).endswith(lines) and "IIIXXXX;" in repr(program)
