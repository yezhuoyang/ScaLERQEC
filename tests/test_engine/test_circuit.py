"""The circuit parser accepts what Stim accepts, reads the same instructions, and names the line of
every error.

Stim's own parser is the oracle, and Clifft's for the instructions that Stim does not have. Stim
leaves some errors to its samplers, so "Stim accepts" means here that it parses the circuit and
draws a shot from it.
"""

import itertools
import re

import numpy as np
import pytest
import stim
from compile_oracle import WHOLE, RandomCircuit

from scalerqec import _engine

GATES = stim.gate_data()
PAIRS = {name for name, gate in GATES.items() if gate.is_two_qubit_gate}
PRODUCTS = {"MPP", "SPP", "SPP_DAG"}


def text_of(target):
    if target.is_measurement_record_target:
        return f"rec[{target.value}]"
    if target.is_sweep_bit_target:
        return f"sweep[{target.value}]"
    pauli = "" if target.pauli_type == "I" else target.pauli_type
    return "!" * target.is_inverted_result_target + pauli + str(target.value)


def stim_atoms(circuit):
    """(name, tag, arguments, targets) of every atom; blocks stay nested.

    Stim fuses equal neighbours, so whole lines cannot be compared.
    """
    for ins in circuit:
        if isinstance(ins, stim.CircuitRepeatBlock):
            yield "REPEAT", ins.tag, ins.repeat_count, list(stim_atoms(ins.body_copy()))
            continue
        for group in [ins.targets_copy()] if ins.name in WHOLE else ins.target_groups():
            yield (
                ins.name,
                ins.tag,
                ins.gate_args_copy(),
                [text_of(t) for t in group if not t.is_combiner],
            )


def our_atoms(circuit):
    for _line, name, tag, args, targets in circuit:
        if name == "REPEAT":
            yield name, tag, args, list(our_atoms(targets))
            continue
        if name in WHOLE:
            groups = [targets]
        elif name in PRODUCTS:
            ends = [i + 1 for i, t in enumerate(targets) if not t.endswith("*")]
            groups = [targets[a:b] for a, b in zip([0, *ends], ends)]
        else:
            size = 2 if name in PAIRS else 1
            groups = [targets[i : i + size] for i in range(0, len(targets), size)]
        for group in groups:
            yield name, tag, args, [t.rstrip("*") for t in group]


def names_of(circuit):
    return {name for _, name, *_ in circuit}.union(
        *(names_of(p[4]) for p in circuit if p[1] == "REPEAT")
    )


def read_by_stim(text, sample=True):
    """The circuit, or None if Stim rejects it.

    A tag that is open at the end of the text hangs Stim: end with a line.
    """
    assert text.endswith("\n")
    try:
        circuit = stim.Circuit(text)
        if sample:
            circuit.compile_detector_sampler().sample(1)
        return circuit
    except (ValueError, IndexError):
        return None


# What we reject and Stim does not: (our message, what the line must look like).
ON_PURPOSE = [
    (
        r"misplaced|expected a target but found ('\*'|'#'|the end)",
        r"(?i)^\s*(E|CORRELATED_ERROR|ELSE_CORRELATED_ERROR)\b.*\*",
    ),
    (r"expected a blank but found '\('", r"(?i)^\s*REPEAT\b.*\("),
    ("cannot act twice on the same target", r"(?i)^\s*M(XX|YY|ZZ)\b.*!"),
    ("out of range", r"(?i)e-\d{3}"),
    # usually found when Stim samples, but CZ rec[-0] rec[-1] does nothing
    (r"rec\[-0\]", r"rec\[-0+\]"),
]
# What Stim finds only when it samples.
LATE = [("not Hermitian", r"\*"), ("classical bit on this side", "rec|sweep")]


def compare(text, sample=True):
    """Compares the two readings of a text.

    Returns whether it was accepted, or None for a difference on purpose.
    """
    circuit = read_by_stim(text, sample)
    try:
        parsed = _engine.parse_circuit(text)
        if sample:
            _engine.compile_circuit(text)
    except ValueError as error:
        message = str(error)
        assert re.match(r"line \d+: ", message), (text, message)
        if circuit is None:
            return False
        assert any(
            re.search(reason, message)
            and re.search(cause, text.split("\n")[int(message.split()[1][:-1]) - 1])
            for reason, cause in (ON_PURPOSE if sample else ON_PURPOSE + LATE)
        ), (text, message)
        return None
    if circuit is None:  # damage can turn TICK into T, which only Clifft knows
        assert any(name not in GATES for name in names_of(parsed)), ("only Stim rejects", text)
        return None
    assert list(our_atoms(parsed)) == list(stim_atoms(circuit)), text
    info = _engine.circuit_info(text)
    counts = [info[key] for key in ("measurements", "detectors", "observables")]
    assert counts == [circuit.num_measurements, circuit.num_detectors, circuit.num_observables], (
        text
    )
    if info["qubits"] != circuit.num_qubits:  # Stim takes the bits of MPAD for qubits 0 and 1
        assert "MPAD" in text.upper() and info["qubits"] < circuit.num_qubits <= 2, text
    return True


ARGUMENTS = [
    "",
    "()",
    "(0)",
    "(0.25)",
    "(1.5)",
    "(-0.1)",
    "(0.1,0.2)",
    "(0.1,0.2,0.3)",
    "(0.5,0.4,0.3)",
    "(0.1,0.1,0.1,0.1)",
    "(" + ",".join(["0.01"] * 15) + ")",
    "(" + ",".join(["0.1"] * 15) + ")",
    "(2)",
    "(3,1.5,-2)",
    "(nan)",
    "(a)",
    "(0.1",
    "[tag](0.1)",
    "[tag]",
]
TARGETS = [
    "",
    "0",
    "0 1",
    "0 0",
    "0 1 2",
    "0 1 1 2",
    "!0",
    "0 !1",
    "!0 !1",
    "X0",
    "X0 Y1",
    "X0*Y1",
    "X0*Y1 Z2",
    "!X0*!Y1",
    "X0*Z0",
    "X0*X0",
    "X0*Z0*X1*Z1",
    "X0*Y0*Z0",
    "X0*",
    "*X0",
    "X0**Y1",
    "X0 * Y1",
    "rec[-1]",
    "rec[-2] rec[-1]",
    "rec[-1] rec[-1]",
    "0 rec[-1]",
    "rec[-1] 0",
    "rec[-9]",
    "rec[-9] 0",
    "rec[0]",
    "rec[-0]",
    "!rec[-1]",
    "sweep[0]",
    "sweep[3] 0",
    "0 sweep[3]",
    "rec[-1] sweep[0]",
    "rec[-1] X0",
    "0 X1",
    "0*1",
    "2",
    "-1",
    "0.5",
    "x0 y1",
    "!!X0",
    "a",
    "0,1",
    "0\t1",
]


@pytest.mark.parametrize("name", GATES)
def test_every_name_with_all_arguments_and_targets(name):
    valid = {1: "(0.25)", 3: ARGUMENTS[7], 4: ARGUMENTS[9], 15: ARGUMENTS[10]}
    few = [
        "",
        *(text for count, text in valid.items() if count in GATES[name].num_parens_arguments_range),
    ]
    accepted = 0
    for alias in GATES[name].aliases:
        for args, targets in [
            *itertools.product(ARGUMENTS, ["0", "0 1", "X0*Y1", "rec[-1]"]),
            *itertools.product(few, TARGETS),
        ]:
            accepted += compare(f"M 5 6 7\n{alias}{args} {targets}\n") or 0
    assert accepted or name == "REPEAT"


def decorate(text, rng):
    """The same circuit with other blanks, comments, tags and lower case."""
    lines = []
    for line in text.split("\n"):
        r = rng.random()
        if r < 0.1:
            line += " # comment ( { ["
        elif r < 0.2:
            line = "\t " + line.replace(" ", "  ") + " \r"
        elif r < 0.3:
            line = line.lower()
        elif r < 0.4:
            line = re.sub(r"^(\w+)", r"\1[some tag \\C\\B\\n\\r]", line)
        elif r < 0.45:
            line = "\n#x\n\x0b\x0c" + line
        lines.append(line)
    return "\n".join(lines)


PIECES = list(" \t\r\n#*!()[]{},.-+eE0123456789XYZxyzMRHrecsweep\\_\"'\x0b\x0c\xe9") + [
    "rec[-1]",
    "rec[-0]",
    "sweep[0]",
    "REPEAT 2 {",
    "}",
    "}\n",
    " {",
    "[a b]",
    "[\\n\\C\\B]",
    " # c\n",
    "(0.1)",
    "(1,2)",
    "1e-3",
    "X1",
    " * ",
    "M 0\n",
    "00",
]


def mutate(text, rng):
    for _ in range(rng.integers(1, 4)):
        i = rng.integers(len(text) + 1)
        j = i + rng.integers(0, 4)
        piece = PIECES[rng.integers(len(PIECES))]
        text = (
            text[:i]
            + (piece if rng.random() < 0.6 else "")
            + text[(j if rng.random() < 0.5 else i) :]
        )
    return text


@pytest.mark.parametrize("part", range(4))
def test_random_and_damaged_circuits(part):
    outcomes = []
    for seed in range(500 * part, 500 * (part + 1)):
        rng = np.random.default_rng(seed)
        text = decorate(RandomCircuit(rng, qubits=4).block(rng.integers(1, 6)), rng)
        assert compare(text + "\n")
        for _ in range(7):
            damaged = mutate(text, rng) + "\n"
            # Do not sample from circuits with huge numbers of qubits or repetitions.
            numbers = re.findall(r"\d+", re.sub(r"\([^)\n]*\)", "", damaged))
            outcomes.append(compare(damaged, sample=max(map(int, numbers), default=0) < 300))
    assert outcomes.count(True) > 500 and outcomes.count(False) > 1000


@pytest.mark.parametrize(
    "text",
    [
        "REPEAT 2 {\nH 0\n}",
        "repeat 2{\nH 0\n}",
        "REPEAT 2 {\nH 0\n} H 1",
        "REPEAT 2 { H 0 }",
        "REPEAT 2\n{\nH 0\n}",
        "REPEAT 0 {\nH 0\n}",
        "REPEAT 2 3 {\nH 0\n}",
        "REPEAT {\nH 0\n}",
        "REPEAT[t] 2 {\nH 0\n}",
        "REPEAT[t]2 {\nH 0\n}",
        "REPEAT[t]\t2\t{\nH 0\n}",
        "REPEAT2 {\nH 0\n}",
        "REPEAT 2 {\nREPEAT 3 {\nM 0\n}\nDETECTOR rec[-1] rec[-3]\n}",
        "REPEAT 2 {\n}",
        "REPEAT 2 {\nH 0",
        "H 0\n}",
        "REPEAT 2 {{\nH 0\n}}",
        "REPEAT 2 #x\n{\nH 0\n}",
        "REPEAT 2 { # x\nH 0 # y\n} # z",
        "REPEAT -1 {\n}",
        "REPEAT 2.0 {\n}",
        "REPEAT 02 {\nH 0\n}",
        "REPEAT X2 {\n}",
        "REPEAT rec[-1] {\n}",
        "",
        " ",
        "\n\n",
        "# only a comment",
        "H 0#c",
        "H 0 #c",
        "H #c",
        "H",
        "H 0 ",
        "H\t0",
        "  H 0",
        "H 0\r\nH 1\r\n",
        "H 0\x0b",
        "\x0bH 0",
        "H 0;",
        "H 0 H 1",
        "H, 0",
        "0",
        "H\xe90",
        "\xe9 0",
        "H 0 \xe9",
        "H_ 0",
        "HH 0",
        "h 0",
        "Cnot 0 1",
        "_ 0",
        "X_ERROR (0.1) 0",
        "X_ERROR(0.1)0",
        "X_ERROR( 0.1 ) 0",
        "X_ERROR(\t0.1) 0",
        "X_ERROR(\r0.1) 0",
        "X_ERROR(0.1\n) 0",
        "X_ERROR(.5) 0",
        "X_ERROR(5.e-1) 0",
        "X_ERROR(+0.1) 0",
        "X_ERROR(+-0.1) 0",
        "X_ERROR(++0.1) 0",
        "X_ERROR(-0) 0",
        "X_ERROR(1e-300) 0",
        "X_ERROR(1e-310) 0",
        "X_ERROR(1E-3) 0",
        "X_ERROR(0x1) 0",
        "X_ERROR(1e) 0",
        "X_ERROR(0.1.2) 0",
        "X_ERROR(1 2) 0",
        "X_ERROR(inf) 0",
        "X_ERROR(1.0000001) 0",
        "X_ERROR(1.00001) 0",
        "X_ERROR(0.1000000000000000055511151231257827) 0",
        "PAULI_CHANNEL_1(0.1,,0.2) 0",
        "PAULI_CHANNEL_1(0.4,0.3,0.30000001) 0",
        "PAULI_CHANNEL_1(0.4,0.3,0.3001) 0",
        "DETECTOR(1e308,1e309) rec[-1]",
        "DETECTOR(1,-2.5,3e5)",
        "DETECTOR(+1,-1)",
        "DETECTOR(+-1)",
        "DETECTOR(-+1)",
        "DETECTOR(--1)",
        "DETECTOR(+)",
        "DETECTOR(-)",
        "OBSERVABLE_INCLUDE(1.5) rec[-1]",
        "OBSERVABLE_INCLUDE(-1) rec[-1]",
        "OBSERVABLE_INCLUDE(2)",
        "OBSERVABLE_INCLUDE(0) X0 !Y1 rec[-1]",
        "M[a] 0",
        "M[] 0",
        "M[a 0",
        "M[a]] 0",
        "M[a\\]b] 0",
        "M[a\\qb] 0",
        "M[a\\Cb\\Bc\\nd\\re] 0",
        "M [a] 0",
        "M[a](0.1) 0",
        "M(0.1)[a] 0",
        "M[\xe9] 0",
        "MPAD 0 1 0",
        "MPAD(0.1) 1",
        "MPAD 2",
        "MPAD !0",
        "TICK 0",
        "TICK(1)",
        "SHIFT_COORDS(1,2) 0",
        "QUBIT_COORDS(1,2) 0 1",
        "QUBIT_COORDS(1) X0",
        "I_ERROR(0.5,0.6) 0",
        "I_ERROR(2) 0",
        "II_ERROR 0 1 2",
    ],
)
def test_layout_numbers_and_tags(text):
    compare("M 0 1\n" + text + "\n")


def test_large_numbers():
    limit = 2**24
    for text in (
        f"H {limit - 1}",
        f"H {limit}",
        f"H {2**32}",
        f"H {2**64}",
        f"H {10**30}",
        f"CX sweep[{limit - 1}] 0",
        f"CX sweep[{limit}] 0",
        f"DETECTOR rec[-{limit}]",
        f"MPP X{limit}",
        f"REPEAT {2**62} {{\nH 0\n}}",
        f"REPEAT {2**63} {{\nH 0\n}}",
        f"REPEAT {2**64} {{\nH 0\n}}",
    ):
        ours = theirs = True
        try:
            stim.Circuit(text + "\n")
        except ValueError:
            theirs = False
        try:
            _engine.parse_circuit(text)
        except ValueError as error:
            ours = False
            assert str(error).startswith("line 1: ")
        assert ours == theirs, text
    with pytest.raises(ValueError, match="line 1: .*observable"):  # Stim's limit is 2^32
        _engine.parse_circuit(f"OBSERVABLE_INCLUDE({limit})")
    assert _engine.circuit_info(f"REPEAT {2**27} {{\nTICK\n}}")["operations"] == 2**28
    with pytest.raises(ValueError, match="line 1: the circuit is too large"):
        _engine.circuit_info(f"REPEAT {2**27 + 1} {{\nTICK\n}}")


def test_differences_from_stim():
    """Stim leaves these to its samplers, ignores them, or does not return."""
    for text, message in [
        ("M 0\nDETECTOR rec[-0]", "line 2: rec\\[-0\\]"),
        ("M 0\nCX 0 rec[-1]", "line 2: CX cannot have a classical bit on this side"),
        ("M 0\nXCZ rec[-1] 0", "line 2: XCZ cannot have a classical bit on this side"),
        ("MPP X0*Z0", "line 1: MPP has a product that is not Hermitian"),
        ("E(0.1) X0*", "line 1: "),
        ("MXX !0 0", "line 1: MXX cannot act twice"),
        ("REPEAT(3) 2 {\n}", "line 1: "),
        ("X_ERROR(1e-400) 0", "line 1: .*out of range"),
        ("M 0\n\nM[open", "line 3: the tag is not closed"),
        ("REPEAT 2 {\n" * 101 + "}\n" * 101, "line 101: REPEAT blocks are nested too deeply"),
    ]:
        with pytest.raises(ValueError, match=message):
            _engine.parse_circuit(text)
    info = _engine.circuit_info("REPEAT 2 {\n" * 20 + "M 0\n" + "}\n" * 20)
    # 2 for every M 0, 1 for every round
    assert info["measurements"] == 2**20 and info["operations"] == 2**22 - 2
    long = "X_ERROR(0.1" + "0" * 61 + ") 0"  # Stim reads numbers of up to 63 characters
    with pytest.raises(ValueError):
        stim.Circuit(long)
    assert _engine.parse_circuit(long)[0][3] == [0.1]


def test_line_numbers():
    good = [
        "H 0",
        "",
        "# comment",
        "REPEAT 3 {",
        "    M(0.1) 0 # noisy",
        "    DETECTOR rec[-1]",
        "",
        "}",
        "TICK",
    ]
    parsed = _engine.parse_circuit("\n".join(good))
    assert [p[0] for p in parsed] == [1, 4, 9] and [p[0] for p in parsed[1][4]] == [5, 6]
    for i, newline in itertools.product(range(len(good) + 1), ["\n", "\r\n"]):
        for bad in (
            "H X0",
            "NOPE 0",
            "X_ERROR(2) 0",
            "CX 0 1 2",
            "M rec[-1]",
            "REPEAT 0 {",
            "H 0 %",
        ):
            with pytest.raises(ValueError, match=f"^line {i + 1}: "):
                _engine.parse_circuit(newline.join(good[:i] + [bad] + good[i:]))
    with pytest.raises(ValueError, match="opened on line 2 is not closed"):
        _engine.parse_circuit("H 0\nREPEAT 2 {\nREPEAT 3 {\n}\nH 0\n")


def test_unknown_characters_give_readable_messages():
    for text in ("\xe9 0", "H \u20ac", "H 0 \U0001f600", "H\xe9 0", "H \x01", "H 0\x00"):
        with pytest.raises(ValueError, match="^line 1: "):
            _engine.parse_circuit(text)


def test_clifft_dialect():
    clifft = pytest.importorskip("clifft")
    names = [
        "T",
        "T_DAG",
        "R_X",
        "R_Y",
        "R_Z",
        "R_XX",
        "R_YY",
        "R_ZZ",
        "RXX",
        "RYY",
        "RZZ",
        "TPP",
        "TPP_DAG",
        "R_PAULI",
        "CH",
        "CCX",
        "CCZ",
        "HERALD_LEAKAGE_EVENT",
        "LEAKAGE",
        "LEAKAGE_INTERACTION",
        "LEVEL_TRANSITION",
    ]
    args = [
        "",
        "(0)",
        "(0.25)",
        "(-1.75)",
        "(1.5)",
        "(0.1,0.2)",
        "(0.1,0.2,0.3)",
        "(0.1,0.2,0.3,0.9)",
        "(0.5,0.4,0.3,0)",
        "(0.1,0.2,0.3,1.1)",
        "[relax]",
        "[relax](0.1)",
    ]
    targets = [
        "",
        "0",
        "0 1",
        "0 0",
        "0 1 2",
        "0 1 0",
        "0 1 2 3 4 5",
        "0 1 1 2",
        "!0",
        "X0",
        "X0*Y1",
        "!X0*Y1",
        "X0*Y1 Z2",
        "X0*Z0",
        "X0*X0",
        "rec[-1]",
        "rec[-1] 0",
        "0 X1",
    ]
    accepted = set()
    for name, a, t in itertools.product(names, args, targets):
        text = f"M 5\n{name}{a} {t}"
        try:
            theirs, reason = clifft.parse(text), ""
        except clifft.ParseError as error:
            theirs, reason = None, str(error)
        try:
            (_, (line, ours, tag, numbers, words)) = _engine.parse_circuit(text)
        except ValueError as error:
            assert str(error).startswith("line 2: ")
            # Clifft does not look at the arguments of T, and since version 0.15 a measurement
            # result can control its H.
            arguments, feedback = (
                name in ("T", "T_DAG") and "takes 0 arguments" in str(error),
                name == "CH" and "rec" in t,
            )
            assert theirs is None or arguments or feedback, text
            continue
        # Here Stim's rules hold for all instructions: tags, no targets, repeated factors, several
        # products.
        if theirs is None:
            assert re.search(
                "Tags|requires (targets|pairs|triples|at least|a Pauli)|Duplicate|exactly one",
                reason,
            ), (text, reason)
            continue
        accepted.add(name)
        if name in ("CH", "CCX", "CCZ"):  # Clifft replaces them by other gates
            continue
        groups = [words]
        if ours in ("TPP", "TPP_DAG"):
            groups = [g.split("*") for g in " ".join(words).replace("* ", "*").split()]
        elif ours != "R_PAULI":
            size = 2 if "XX" in ours or "YY" in ours or "ZZ" in ours or "INTERACTION" in ours else 1
            groups = [words[i : i + size] for i in range(0, len(words), size)]
        want = [
            (n.gate.name, n.tag, list(n.args), [str(x) for x in n.targets], n.source_line)
            for n in theirs.nodes[1:]
        ]
        assert [(ours, tag, numbers, [w.rstrip("*") for w in g], line) for g in groups] == want, (
            text
        )
    assert accepted == set(names)
