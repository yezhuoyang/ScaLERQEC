"""What is refused before a program of the Clifford layer runs."""

import random

import pytest

from scalerqec.language import LanguageError, rules
from scalerqec.language.clifford import (
    Call,
    Combined,
    If,
    Let,
    Not,
    Operation,
    Record,
    Repeat,
    Stop,
    Syndrome,
    Variable,
    While,
    parse,
)
from scalerqec.language.tables import Table

RIGHT = [
    "a = M 0\nDETECTOR a",
    "a = M 0\nM 1\nSYNDROME a rec[-1] rec[-2]",
    "LET a = 1\nWHILE a MAX 3 {\n    a, b = M 0 1\n    SYNDROME b rec[-2]\n}\nM 0\nSYNDROME a rec[-1]",
    "a, b = MXX 0 1 2 3\nIF a & b {\n    X 0\n}",
    "f = MPP X0*X1*Z2",
    "IF 1 {\n    a = M 0\n} ELSE {\n    a = M 1\n}\nDETECTOR a",
    "IF 1 {\n    M 0\n} ELSE {\n    M 1\n}\nDETECTOR rec[-1]",
    "M 0 1\nIF rec[-1] {\n    X 0\n}\nDETECTOR rec[-2]",
    "M 0\nREPEAT 3 {\n    M 0\n    DETECTOR rec[-1] rec[-2]\n}\nDETECTOR rec[-4]",
    "REPEAT 1000000000000 {\n    M 0\n}\nDETECTOR rec[-1000000000000]",
    "REPEAT 2 {\n    a = M 0\n}\nDETECTOR a",
    "LET a = 1\nWHILE a MAX 3 {\n    a, b = M 0 1\n    DETECTOR rec[-1] rec[-2] b\n}\nM 0\nDETECTOR a rec[-1]",
    "LET a = 1\nLET a = a ^ 1",
    "a = M 0\nM 1\nCX a 2 rec[-1] 3\nXCZ 1 a\nCZ 1 a a 1 a rec[-1]",
    "M 0\na = DECODE rec[-1]\nb, c = CALL fix a !a (a ^ a) 1\nFAIL IF b\nCOUNT done",
    "T 0\nS[T] 0\nLEAKAGE(0.1) 0\na = M 0\nCX a 1",
    "REPEAT 1 {\n    LET a = 1\n    WHILE a MAX 2 {\n        a = M 0\n    }\n    M 0\n}\nDETECTOR rec[-1]",
]
WRONG = [
    ("DETECTOR a", "a has no value on every way"),
    ("M 0\nSYNDROME rec[-1] a", "line 2, column 18: a has no value on every way"),
    ("SYNDROME rec[-1]", "not so many results"),
    ("M 0\nIF 1 {\n    M 0\n}\nSYNDROME rec[-1]", "the ways of the IF before it have different"),
    ("M 0\nLET b = 1\nWHILE b MAX 3 {\n    SYNDROME rec[-1]\n}", "into or out of a WHILE"),
    ("LET b = 1\nWHILE b MAX 3 {\n    M 0\n}\nSYNDROME rec[-1]", "into or out of a WHILE"),
    ("a = M 0 1", "M gives 2 results here, but there is 1 name"),
    ("a, b = MPP X0*X1", "MPP gives 1 result here, but there are 2 names"),
    ("a = H 0", "H gives 0 results here"),
    ("a, a = M 0 1", "two results have the name a"),
    ("IF a {\n}\na = M 0", "line 1, column 4: a has no value"),
    ("IF 1 {\n    a = M 0\n}\nDETECTOR a", "line 4, column 10: a has no value"),
    ("IF 1 {\n    a = M 0\n} ELIF 0 {\n    LET a = 1\n}\nDETECTOR a", "a has no value"),
    ("LET b = 1\nWHILE b MAX 3 {\n    a = M 0\n}\nDETECTOR a", "a has no value"),
    ("LET b = 1\nWHILE b MAX 3 {\n    DETECTOR a\n    a = M 0\n}", "a has no value"),
    ("REPEAT 3 {\n    DETECTOR a\n    a = M 0\n}", "a has no value"),
    ("LET a = !(1 ^ b)", "b has no value"),
    ("b = CALL f a", "a has no value"),
    ("M 0\nIF 1 {\n    M 0\n}\nDETECTOR rec[-1]", "the ways of the IF before it have different"),
    ("M 0\nIF 1 {\n    M 0\n}\nM 1\nDETECTOR rec[-1] rec[-2]", "different numbers of results"),
    ("M 0\nLET b = 1\nWHILE b MAX 3 {\n    DETECTOR rec[-1]\n}", "into or out of a WHILE"),
    ("LET b = 1\nWHILE b MAX 3 {\n    M 0\n}\nDETECTOR rec[-1]", "into or out of a WHILE"),
    ("M 0\nWHILE rec[-1] MAX 3 {\n    M 0\n}", "into or out of a WHILE"),
    (
        "M 0\nREPEAT 2 {\n    DETECTOR rec[-1]\n    IF 1 {\n        M 0\n    }\n}",
        "different numbers of results",
    ),
    (
        "M 0 0 0\nREPEAT 2 {\n    DETECTOR rec[-3]\n    IF 1 {\n        M 0\n    }\n    M 0\n}",
        "different numbers of results",
    ),
    (
        "M 0\nLET a = 1\nIF a {\n} ELSE {\n    WHILE a MAX 2 {\n    }\n}\nDETECTOR rec[-1]",
        "different numbers of results",
    ),
    (
        "M 0\nLET a = 1\nREPEAT 2 {\n    DETECTOR rec[-1]\n    WHILE a MAX 2 {\n    }\n}",
        "into or out of a WHILE",
    ),
    ("M 0\nREPEAT 3 {\n    DETECTOR rec[-2]\n    M 0\n}", "not so many results"),
    ("REPEAT 3 {\n    M 0\n}\nDETECTOR rec[-4]", "not so many results"),
    ("LET a = 1\nWHILE a MAX 0 {\n}", "line 2, column 1: the largest number of turns is 0"),
    ("REPEAT 0 {\n}", "the number of times is 0"),
    ("M 0\na, b = DECODE rec[-1]", "DECODE gives one bit"),
    ("a = DECODE rec[-1]", "not so many results"),
    ("a = M 0\nb = DECODE a c", "line 2, column 14: c has no value"),
    ("a = M 0\nIF a {\n    b = M 1\n}\nc = DECODE a b", "b has no value on every way"),
    ("a = M 0\nH a", "line 2, column 1: 'H a' is not possible"),
    ("a = M 0\nMPP X0*a", "is not possible"),
    ("FOO 0", "'FOO 0' is not possible"),
    ("a = M 0\nCX 1 a", "line 2, column 6: CX would change the bit a"),
    ("M 0\nXCZ 2 rec[-1] rec[-1] 1", "line 2, column 15: XCZ would change the bit rec[-1]"),
    ("CY 1 sweep[0]", "line 1, column 6: CY would change the bit sweep[0]"),
    ("a = M 0\nCZ a a", "is not possible"),
    ("a = REPEATED 0", "is not possible"),
    ("H $w", "$w has no value yet"),
    ("a[$i] = M 0", "a[$i] has no value yet"),
    ("LET a[$i] = 1", "a[$i] has no value yet"),
    ("a = M 0\na[$i] = DECODE a", "a[$i] has no value yet"),
    ("a[$i] = CALL f 1", "a[$i] has no value yet"),
    ("M 0\nDETECTOR a[$i]", "line 2, column 10: a[$i] has no value yet"),
    ("s[1], s[01] = M 0 1", "two results have the name s[1]"),
    ("s = M 0\nDETECTOR s[0]", "s[0] has no value on every way"),
    ("X_ERROR($p) 0", "$p has no value yet"),
    ("LET a = $w", "$w has no value yet"),
    ("REPEAT $n {\n}", "$n has no value yet"),
    ("FOR i in 0..3 {\n}", "FOR has to be unrolled first"),
]


@pytest.mark.parametrize("text", RIGHT)
def test_right(text):
    rules.check(parse(text))


@pytest.mark.parametrize(("text", "message"), WRONG)
def test_wrong(text, message):
    with pytest.raises(LanguageError) as error:
        rules.check(parse(text))
    assert message in str(error.value)
    assert str(error.value).startswith("line ")


def test_functions():
    text = "a, b = M 0 1\nx, y = CALL swap a !b\nz = CALL one 1"
    functions = {
        "swap": Table.of(lambda a, b: (b, a), 2, 2),
        "one": Table.of(lambda a: a, 1, 1),
    }
    rules.check(parse(text), functions)
    rules.check(parse(text))
    for change, message in (
        (
            ("CALL one", "CALL two"),
            "line 3, column 1: no function has the name two: there is swap, one",
        ),
        (("a !b", "a"), "line 2, column 1: swap takes 2 bits, but here is 1"),
        (("CALL one 1", "CALL one 1 0"), "one takes 1 bit, but here are 2"),
        (("x, y =", "x, y, u ="), "swap gives 2 bits, but here are 3"),
    ):
        with pytest.raises(LanguageError, match=message):
            rules.check(parse(text.replace(*change)), functions)
    with pytest.raises(LanguageError, match="there is none"):
        rules.check(parse("IF 1 {\n  a = CALL f\n}"), {})


# Random programs are run along random ways, by a few lines that know nothing of `rules`


def body(chance, depth=0):
    lines = []
    for _ in range(chance.randrange(1, 5)):
        kind = chance.choice("mmmmnnllddds" + "irw" * (depth < 3))
        bit = chance.choice(["a", "b", "c", "rec[-1]", "rec[-2]", "rec[-4]", "1", "a ^ !b"])
        name = chance.choice("abc")
        if kind == "m":
            lines += [f"{name} = M 0", f"{name}, d = M 0 1", "M 0", "M 0 1"][chance.randrange(4) :][
                :1
            ]
        elif kind in "nl":
            lines.append(f"LET {name} = {bit}")
        elif kind == "d":
            lines.append(
                chance.choice(["DETECTOR ", "SYNDROME "])
                + chance.choice(["a", "b c", "rec[-1]", "rec[-3] rec[-2]", "d"])
            )
        elif kind == "s":
            lines.append(f"DISCARD IF {bit}")
        else:
            inside = body(chance, depth + 1)
            if kind == "r":
                lines += [f"REPEAT {chance.randrange(1, 4)} {{", *inside, "}"]
            elif kind == "w":
                lines += [f"WHILE {bit} MAX 3 {{", *inside, "}"]
            else:
                more = chance.choice([[], ["} ELSE {", *body(chance, depth + 1)]])
                lines += [f"IF {bit} {{", *inside, *more, "}"]
    return lines


class Failed(Exception):
    """Something was read that is not there."""


def run(lines, names, results, chance):
    """One random way through the program. `results` holds None at a place that cannot be crossed."""

    def read(what):
        match what:
            case Variable() if what.name not in names:
                raise Failed
            case Record() if what.back > len(results) or None in results[-what.back :]:
                raise Failed
            case Not():
                read(what.of)
            case Combined():
                for part in what.parts:
                    read(part)

    for line in lines:
        match line:
            case Operation():
                for target in line.targets:
                    read(target)
                if line.name == "M":
                    results += [0] * len(line.targets)
                    names |= set(line.results)
            case Let():
                read(line.value)
                names.add(line.name)
            case Stop():
                read(line.condition)
            case Syndrome():
                for check in line.checks:
                    read(check)
            case Call():
                pass
            case Repeat():
                for _ in range(line.times):
                    run(line.body, names, results, chance)
            case While():
                results.append(None)
                read(line.condition)
                for _ in range(chance.randrange(4)):
                    run(line.body, names, results, chance)
                    results.append(None)
                    read(line.condition)
            case If():
                read(line.branches[0][0])
                before = len(results)
                ways = [line.branches[0][1], line.otherwise or ()]
                run(chance.choice(ways), names, results, chance)
                if len({number(way) for way in ways}) > 1 or None in map(number, ways):
                    results.append(None)
                assert len(results) >= before


def number(lines):
    """The number of results, or None if there are several."""
    total = 0
    for line in lines:
        match line:
            case Operation():
                n = len(line.targets) if line.name == "M" else 0
            case Repeat():
                n = number(line.body)
                n = None if n is None else n * line.times
            case While():
                n = None
            case If():
                ways = {number(line.branches[0][1]), number(line.otherwise or ())}
                n = ways.pop() if len(ways) == 1 else None
            case _:
                n = 0
        total = None if None in (total, n) else total + n
    return total


def test_random_programs():
    """What is accepted never fails, and what is refused can fail."""
    chance, right, wrong = random.Random(3), 0, 0
    for _ in range(6000):
        start = chance.choice([[], ["a, b, c, d = M 0 1 2 3"], ["LET a = 1", "M 0 1 2 3"]])
        text = "\n".join(start + body(chance))
        program = parse(text)
        try:
            rules.check(program)
            accepted = True
        except LanguageError:
            accepted = False
        fails = False
        for _ in range(60 if not accepted else 15):
            try:
                run(program.lines, set(), [], chance)
            except Failed:
                fails = True
                break
        assert fails is not accepted, text
        right, wrong = right + accepted, wrong + (not accepted)
    assert right > 2000 and wrong > 2000
