"""The text of the Clifford layer: the parser against Lark and against Stim, the printer, messages."""

import random
import re
from pathlib import Path

import pytest
import stim

from scalerqec import codes
from scalerqec.language import LanguageError, rules
from scalerqec.language.clifford import (
    KEYWORDS,
    Bit,
    Combined,
    Decode,
    For,
    Operation,
    Program,
    Qubit,
    Record,
    Splice,
    Variable,
    parse,
    unrolled,
)
from scalerqec.sampling import for_stim

from . import reference

CAT = """# repeat until the verification of a cat state succeeds, then measure a check with it
R 0 1 2 3
LET bad = 1
WHILE bad MAX 10 THEN DISCARD {
    R 4 5 6 7 8
    H 4
    TICK
    CX 4 5 5 6 6 7
    DEPOLARIZE2(0.001) 4 5 5 6 6 7
    CX 4 8 7 8
    bad = M(0.001) 8
}
CX 4 0 5 1 6 2 7 3
a, b, c, d = MX 4 5 6 7
LET s = a ^ b ^ c ^ d
IF s & !bad {
    Z 0
} ELSE {
    TICK
}
fix = DECODE rec[-1]
IF fix ^ rec[-1] {
    X 0 1 2 3
}
M 0 1 2 3
OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]
"""
ALL = """REPEAT[some tag] $(d - 1) { # a comment with { and }
  FOR i in 0..w-1 {
    CX[t](0.5, $p,, $(p / (3 + q))) $w $(a.data[i]) !X$i*z3 * Y$(i)
    COUNT turns
  }
}
s, t = CALL steane_Fix a !b (a ^ b) rec[-1] 0 1 $x
IF ((a | b) & !c) ^ 1 {
} ELIF !(a ^ (b ^ c)) | !!a {
    FAIL IF a
}
ELSE {
    DISCARD IF a & (b | rec[-2])
}
WHILE $go MAX $(2 * n) { MPP !X0*Z1 X2
}
OBSERVABLE_INCLUDE(1) s t rec[-3] X4
SYNDROME s	rec[-02] t # not their sum
CZ sweep[5] 1 s 2 rec[-1] 3
FOR i in 0..3 {
  s[$i], t[$(i + v[0])] = M $i 7
  LET u[03] = s[$i] ^ t[2]
  h[$i] 5
  h[0]  = DECODE[mine] s[$i]  rec[-1]
  g[0]= DECODE  s[$i] # and this
}
DETECTOR s[0] rec[-1] t[$( n )]
SYNDROME s[1] a
"""
RARE = """qubit_coords(1.5,-2e-3) 0
mpp[a b] !X0*Y1 * z2 X3
MXX(0.01) 0 !1
E(0.1) X1 Y2
ELSE_CORRELATED_ERROR(0.2) Z1
repeat 2{
  REPEAT 3 {
M 0
detector(1,,2) rec[-1]
} }
SPP_DAG X0*!Y1
CX sweep[3] 1 rec[-1] 2
MPAD 0 1
HERALDED_PAULI_CHANNEL_1(.01, 0, 1e-3, 0) 3
H[a#b\\C{] 0#c
OBSERVABLE_INCLUDE(0) rec[-1] x2
"""
PROGRAMS = Path(__file__).parents[2] / "stimprograms"


def reads_as_stim(text):
    """The same circuit as Stim reads, also after printing."""
    program = parse(text)
    assert parse(str(program)) == program
    assert stim.Circuit(for_stim(str(program))) == stim.Circuit(for_stim(text))
    return program


@pytest.mark.parametrize("text", [CAT, ALL, RARE, "", "# nothing", "\n\n"])
def test_the_printed_text_has_the_same_tree(text):
    program = parse(text)
    assert parse(str(program)) == program
    assert str(parse(str(program))) == str(program)
    assert reference.read(text) == program


def test_every_circuit_of_stim_means_the_same():
    files = [p for p in PROGRAMS.rglob("*") if p.is_file() and p.suffix not in (".csv", ".md")]
    texts = [path.read_text(encoding="utf-8") for path in files]
    assert len(texts) > 50
    for task in (
        "surface_code:rotated_memory_x",
        "color_code:memory_xyz",
        "repetition_code:memory",
    ):
        options = {"after_clifford_depolarization": 0.001, "before_measure_flip_probability": 1 / 3}
        texts.append(str(stim.Circuit.generated(task, distance=3, rounds=4, **options)))
    texts.append(str(codes.surface_code(3).memory(rounds=3, scheme="flag")))
    texts.append(RARE)
    for text in texts:
        rules.check(reads_as_stim(text))


@pytest.mark.parametrize(
    "text",
    [
        "h 0",
        "cnot 0 1",
        "MZ 0",
        "REPEAT 2 {\nH 0\n} H 1",
        "REPEAT 2 {}",
        "REPEAT[] 2 {\nREPEAT 3 { H 0\n}}",
        "MPP X0  *  X1 * Z2",
        "MPP",
        "M 0 0",
        "DETECTOR( )",
        "DETECTOR(1,)",
        "DETECTOR(1E5, .5, 5., +1)",
        "H 00",
        "H\t0\r\nH 1\r\n",
        "TICK[100ns]#x",
        "I_ERROR[LEAKAGE:0.1](0.1) 0",
        "M 0\nDETECTOR rec[-01]",
    ],
)
def test_what_stim_accepts(text):
    rules.check(reads_as_stim(text))
    assert reference.read(text) == parse(text)


@pytest.mark.parametrize(
    "text",
    [
        "H 0 1,2",
        "H 0;H 1",
        "H(0) 0",
        "H 0\rH 1",
        "H\x0b0",
        "\ufeffH 0",
        "\u00a0H 0",
        "M ! 0",
        "M !!0",
        "M0",
        "CX 0 0",
        "CX 0",
        "TICK 3",
        "X_ERROR (0.1) 0",
        "X_ERROR(2) 0",
        "X_ERROR(1e) 0",
        "X_ERROR(0.1 0.2) 0",
        "H [a] 0",
        "H 0x1",
        "H 0*1",
        "MPP X0**X1",
        "MPP X0*",
        "MPP X0*rec[-1]",
        "MPAD 2",
        "REPEAT 0 {\n}",
        "REPEAT 2\n{\n}",
        "REPEAT 2 {\n} }",
        "CX rec[1] 1",
        "CX !rec[-1] 1",
        "M 0 1\nDETECTOR rec[-1]rec[-2]",
        "DETECTOR(1,2)rec[-1]",
        "FOO 0",
    ],
)
def test_what_stim_refuses(text):
    with pytest.raises(ValueError):
        stim.Circuit(text)
    with pytest.raises(LanguageError, match=r"^line 1|^line 2"):
        rules.check(parse(text))


def test_a_tag_without_end_is_refused():
    """Stim never returns for this text, so it must not see it."""
    with pytest.raises(LanguageError, match="line 2, column 2: the tag that begins here has no"):
        parse("H 0\nH[a")


@pytest.mark.parametrize("text", ["\x0bH 0", "REPEAT(2) 2 {\n}"])
def test_the_only_known_texts_that_only_stim_reads(text):
    assert stim.Circuit(text) is not None
    with pytest.raises(LanguageError):
        parse(text)


def test_a_record_that_does_not_exist_is_refused():
    for text in ("DETECTOR rec[-1]", "M 0\nDETECTOR rec[-2]", "DETECTOR rec[-0]"):
        with pytest.raises(LanguageError):
            rules.check(parse(text))


PIECES = [
    *"{}()[]*!^&|,=#$ \n0179",
    *(
        "x",
        "X",
        "rec[-1]",
        "sweep[2]",
        "a",
        "s1",
        "x1",
        "H",
        "M",
        "cx",
        "MPP",
        "0.1",
        "$w",
        "$(a(b))",
        "s[0]",
        "s[$i]",
        "h[$(a[i])]",
        "] =",
        "] ,",
    ),
    *("REPEAT", "repeat", "MAX", "THEN", "GO", "ON", "in", "if", "else", "#x", "\n", "\n\n"),
    *KEYWORDS,
]


def mutated(text, chance):
    """A text with one to three small changes."""
    for _ in range(chance.choice([1, 1, 1, 2, 3])):
        i = chance.randrange(len(text) + 1)
        j = min(len(text), i + chance.choice([0, 0, 1, 1, 2, 5]))
        new = chance.choice(["", chance.choice(PIECES), " " + chance.choice(PIECES) + " "])
        text = text[:i] + new + text[j:]
        if chance.random() < 0.2:
            lines = text.split("\n")
            a, b = chance.randrange(len(lines)), chance.randrange(len(lines))
            lines[a], lines[b] = lines[b], lines[a]
            text = "\n".join(lines)
    return text


def read(text):
    try:
        return parse(text)
    except LanguageError as error:
        assert error.place.line >= 1 and error.place.column >= 1
        return None


@pytest.mark.parametrize("start", [CAT, ALL, RARE])
def test_random_changes_are_read_as_by_the_grammar(start):
    chance, good = random.Random(1), 0
    for _ in range(700):
        text = mutated(start, chance)
        program = read(text)
        assert reference.read(text) == program, text
        if program is not None:
            good += 1
            assert parse(str(program)) == program
    assert 100 < good < 600


def test_random_changes_are_read_as_by_stim():
    chance, good = random.Random(2), 0
    for _ in range(3000):
        text = mutated(RARE, chance)
        if re.search(r"\w\[[^\]\n]*(\n|$)", text):
            continue  # Stim does not return for some of these
        try:
            circuit = stim.Circuit(text)
        except ValueError:
            circuit = None
        try:
            program = parse(text)
            rules.check(program)
        except LanguageError as error:
            # Stim looks for results that do not exist, and for rec[-0], only when a circuit runs
            late = "is not possible here" in str(error) or "a result is written" in str(error)
            assert circuit is None or late or "REPEAT(" in text.upper(), text
            continue
        if circuit is None:
            assert re.search(r"\b(IF|LET|COUNT|WHILE)\b|=|\b(a|s1)\b", text), text
            continue
        good += 1
        assert stim.Circuit(str(program)) == circuit, text
    assert good > 200


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("H 0\nM 0 1a", "line 2, column 5: expected a qubit such as 3, a Pauli such as X3"),
        ("a = ", "line 1, column 5: expected an operation, such as M, but there is the end"),
        ("IF a {\nX 0", "line 1, column 6: this block has no '}' at its end"),
        ("IF a ^ {", "line 1, column 8: expected a bit"),
        ("H 0\n}", "line 2, column 1: this '}' closes nothing"),
        ("ELSE {\n}", "line 1, column 1: there is no IF for this ELSE"),
        (
            "x1 = M 0",
            "line 1, column 1: x1 cannot be a name: in Stim it means the Pauli operator X1",
        ),
        ("Flag = M 0", "line 1, column 1: a name begins with a small letter"),
        ("WHILE a {", "line 1, column 9: expected 'MAX' and the largest number of turns"),
        ("while a MAX 3 {\n}", "line 1, column 1: 'while' is no operation: write WHILE in capital"),
        ("LET a = 2", "line 1, column 9: expected a bit"),
        (
            "LET s = a ^ b & c",
            "line 1, column 15: ^ and & need parentheses: a ^ (b & c) or (a ^ b) & c",
        ),
        (
            "IF a | !b | (c ^ d) & rec[-1] | e {",
            "line 1, column 21: | and & need parentheses: "
            "a | !b | ((c ^ d) & rec[-1]) or (a | !b | (c ^ d)) & rec[-1]",
        ),
        ("s[i] = M 0", "line 1, column 3: expected the index of the name: a number, $i or $(i"),
        ("s[ 1] = M 0", "line 1, column 3: expected the index of the name"),
        ("s[$i ] = M 0", "line 1, column 5: expected ']' after the index"),
        ("LET a = s[-1]", "line 1, column 11: expected the index of the name"),
        ("LET a = s[0][1]", "line 1, column 13: expected the end of the line"),
        ("LET a = rec[1]", "line 1, column 9: rec cannot be a name"),
        ("COUNT s[1]", "line 1, column 8: expected the end of the line, but there is '['"),
        ("FOR i[1] in 0..3 {", "line 1, column 6: expected 'in' after the name"),
        ("SYNDROME # a", "line 1, column 10: expected a result, such as rec[-1] or a name"),
        ("SYNDROME a 3", "line 1, column 12: expected a result, such as rec[-1] or a name"),
        ("SYNDROME a !b", "line 1, column 12: expected a result, such as rec[-1] or a name"),
        ("SYNDROME(1) a", "line 1, column 9: expected a result, such as rec[-1] or a name"),
        ("SYNDROME a*b", "line 1, column 11: expected a space, but there is '*'"),
        ("SYNDROME rec[-1]rec[-2]", "line 1, column 17: expected a space, but there is 'rec'"),
        ("SYNDROME a x1", "line 1, column 12: x1 cannot be a name"),
        ("syndrome a", "line 1, column 1: 'syndrome' is no operation: write SYNDROME in capital"),
        ("H 0\rH 1", "line 1, column 4: expected a space, but there is '\\r'"),
        ("LET a = (0", "line 1, column 11: expected ')' that closes the parenthesis"),
        ("CX 0 $(a", "line 1, column 6: after $ stands a name or something in parentheses"),
        ("DECODE a", "line 1, column 1: DECODE needs a name for its result"),
        ("a = DECODE", "line 1, column 11: expected"),
        ("a = DECODE[bposd]", "line 1, column 18: expected"),
        (
            "a = DECODE[bposd] 0",
            "line 1, column 19: expected a result, such as rec[-1] or a name",
        ),
        (
            "a = DECODE[2] rec[-1]",
            "line 1, column 11: expected the name of a decoder, such as [bposd], but there is '['",
        ),
        (
            "a = DECODE [bposd] rec[-1]",
            "line 1, column 12: expected a result, such as rec[-1] or a name, but there is '['",
        ),
        ("CX 0 1\nH 99999999999999999999", "line 2, column 3: this number is too large"),
        ("LET a = " + "(" * 200, "more than 100 blocks or parentheses"),
        ("WHILE a MAX 3 THEN X {\n}", "line 1, column 20: expected FAIL, DISCARD or GO ON"),
        ("WHILE a MAX 3 THEN GO {\n}", "line 1, column 23: expected 'ON' after GO"),
    ],
)
def test_messages(text, message):
    with pytest.raises(LanguageError) as error:
        parse(text)
    assert message in str(error.value)


def test_signs_of_different_kinds_need_parentheses():
    assert str(parse("LET s = ((a^b)&c)|d")) == "LET s = ((a ^ b) & c) | d"
    assert str(parse("LET s = a ^ (b ^ c) ^ d")) == "LET s = a ^ (b ^ c) ^ d"


def test_a_name_with_an_index_or_a_gate_with_a_tag():
    assert parse("h[0] 5").lines == (Operation("H", (Qubit(5),), tag="0"),)
    assert parse("h[0] = M 5").lines == (Operation("M", (Qubit(5),), results=("h[0]",)),)
    assert parse("h[$(a[i])], b[07]=M 5 6").lines[0].results == ("h[$(a[i])]", "b[7]")
    assert parse("h[$(a)] 5 6").lines == (Operation("H", (Qubit(5), Qubit(6)), tag="$(a)"),)
    assert parse("DETECTOR s[$( i )]").lines[0].targets == (Variable("s[$i]"),)


def test_a_decoder_in_the_loop():
    text = """RX 0
R 1 2 3 4 5
CX 0 1 1 2 0 5
X_ERROR(0.1) 0 1 2
CX 0 3 1 3 1 4 2 4
M 3 4
DETECTOR rec[-1]
DETECTOR rec[-2]
a = M 0
v = DECODE[bposd] a
CX v 5
M 5
OBSERVABLE_INCLUDE(0) rec[-1]"""
    program = parse(text)
    assert str(program) == text
    assert program.lines[9] == Decode(("v",), (Variable("a"),), "bposd")
    rules.check(program)
    several = parse("v = DECODE rec[-1] a s[3]").lines[0]
    assert several.bits == (Record(1), Variable("a"), Variable("s[3]"))


def test_long_sums_are_no_problem():
    text = "LET s = " + " ^ ".join(["a"] * 20_000)
    assert str(parse(text)) == text


def test_places():
    program = parse("H 0\n  a = M 5")
    assert [line.place for line in program.lines] == [(1, 1), (2, 3)]
    assert program.lines[1].targets[0].place == (2, 9)


def test_unrolled():
    program = parse(
        "FOR i in rows {\n  FOR j in 0..i {\n    X_ERROR($p) $i $(q(i, j)) X$j\n  }\n}\n"
        "WHILE $go & a MAX $n {\n  REPEAT $n {\n    H $all\n  }\n}"
    )
    values = {"rows": range(2), "p": 0.25, "go": True, "n": 3, "all": [4, 5]}

    def value(text, names):
        if text == "0..i":
            return range(names["i"] + 1)
        return 10 * names["i"] + names["j"] if text == "q(i, j)" else {**values, **names}[text]

    assert str(unrolled(program, value)) == (
        "X_ERROR(0.25) 0 0 X0\nX_ERROR(0.25) 1 10 X0\nX_ERROR(0.25) 1 11 X1\n"
        "WHILE 1 & a MAX 3 THEN FAIL {\n    REPEAT 3 {\n        H 4 5\n    }\n}"
    )


def test_the_index_of_a_name_gets_its_value():
    program = parse(
        "FOR i in 0..2 {\n  s[$i] = M $i\n  LET a[$(i+1)] = !s[$i] & s[0]\n}\n"
        "b[$n], c = CALL f s[1] a[$n]\nd[$n] = DECODE[mine] s[$n] rec[-1]\nDETECTOR s[$n] d[1]\nSYNDROME s[$n] a[1]"
    )

    def value(text, names):
        return {"0..2": range(2), "i+1": names.get("i", 0) + 1, "n": 1, **names}[text]

    plain = unrolled(program, value)
    assert str(plain) == (
        "s[0] = M 0\nLET a[1] = !s[0] & s[0]\ns[1] = M 1\nLET a[2] = !s[1] & s[0]\n"
        "b[1], c = CALL f s[1] a[1]\nd[1] = DECODE[mine] s[1] rec[-1]\nDETECTOR s[1] d[1]\nSYNDROME s[1] a[1]"
    )
    assert parse(str(plain)) == plain
    rules.check(plain)
    with pytest.raises(LanguageError, match=r"s\[2\] has no value"):
        rules.check(parse(f"{plain}\nDETECTOR s[2]"))


@pytest.mark.parametrize(
    ("text", "value", "message"),
    [
        ("H 0\ns[$w] = M 0", -1, "line 2, column 1: $w is -1, but it cannot be negative"),
        ("DETECTOR s[$w]", [1], "line 1, column 10: $w must be a whole number"),
        ("H $w", 1.5, "line 1, column 3: $w must be the number of a qubit"),
        ("H $w", "3", "must be the number of a qubit"),
        ("H $w", -1, "has the qubit -1"),
        ("LET a = $w", 2, "must be a bit, 0 or 1, not 2"),
        ("WHILE a MAX $w {\n}", -3, "it cannot be negative"),
        ("FOR i in 5 {\n}", 5, "FOR needs several values, not 5"),
        ("X_ERROR($w) 0", None, "must be a number, not None"),
    ],
)
def test_values_of_the_wrong_kind(text, value, message):
    with pytest.raises(LanguageError) as error:
        unrolled(parse(text), lambda *_: value)
    assert message in str(error.value)


def test_trees_can_be_written_by_hand():
    line = Operation("M", (Qubit(3, inverted=True),), (0.5,), results=("m",))
    loop = For("i", "0..2", (Operation("H", (Qubit(Splice("i + 1")),)),))
    program = Program((line, loop, Operation("DETECTOR", (Variable("m"),))))
    assert parse(str(program)) == program
    assert str(Combined("^", (Bit(1), Combined("^", (Bit(0), Variable("m")))))) == "1 ^ (0 ^ m)"
