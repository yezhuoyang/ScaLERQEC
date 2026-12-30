"""The picture of a proved statement has all that the statement says, and its numbers are those of its formulas."""

import json
import re
from fractions import Fraction
from importlib.resources import files
from xml.etree import ElementTree

import pytest

from scalerqec import diagram
from scalerqec.claims import memory_curve
from scalerqec.diagrams import _ends, _statement
from scalerqec.diagrams._ends import Formula, bounds, number
from scalerqec.diagrams._model import Cut, Frame, Op
from scalerqec.diagrams._statement import Claim, claim, read, short
from scalerqec.diagrams._svg import Layout

STORED = {
    x["name"]: x["says"]
    for x in json.loads((files("scalerqec") / "proved.json").read_text(encoding="utf-8"))
    if x["says"].startswith("theorem ") and "\n  ⊨ " not in x["says"]
}
GOOD = "✓ checked by Lean v4.29.1"
MEMORY = """theorem Two
0 ≤ p ≤ 1/100
{ q : Surface(3), Z̄(q) = 1 }
q, s ← Round(q)  ∥  SD6(p)
  s : 𝔹^8
no error
d, L ← Checks(q)
c ← D(d), for Blossom and every other decoder D with
  c = L(C), where ∂C = d
{ f(p) ≤ ℙ[ Z̄(q) ≠ (−1)^c ] ≤ max(F(p), 1/2·p) }
  f(p) ≔ 3·p²·(1 − p)³
  F(p) = f(p) + 2·p³"""


def walk(items):
    for x in items:
        yield x
        if isinstance(x, Frame):
            yield from walk(x.items)


def everything(picture):
    """All words of the drawing, without its colors and places."""
    root = ElementTree.fromstring(Layout(picture, "main").svg("light"))
    return " ".join("".join(x.itertext()) for x in root.iter() if x.tag.endswith(("text", "title")))


def test_there_are_many():
    assert len(STORED) > 60


@pytest.mark.parametrize("name", STORED)
def test_every_stored_statement(name):
    found = _statement.pictures(STORED[name], GOOD)
    assert found
    for one, picture in found:
        assert one.name and one.steps and one.claims
        # nothing is left out of the text beside the picture
        assert {x.line for x in one.steps} <= {line for _, line in picture.text}
        items = [*walk(picture.items)]
        cuts = {x.kind: x for x in items if isinstance(x, Cut)}
        assert cuts["after"].state == "proved" and len(cuts["after"].text) >= len(one.claims)
        heads = {m.text for x in items if isinstance(x, Op) for m in (x, *x.marks)}
        for head in one.heads:
            framed = any(isinstance(x, Frame) and head in x.label for x in items)
            assert framed or any(head in x for x in heads), head
        said = everything(picture)
        assert "proved by Lean" in said
        assert "proved by Lean" not in everything(
            _statement.Drawer(one, "NOT PROVED: nobody has asked", ()).picture()
        )
        drawing = _ends.svg(one, True)
        ElementTree.fromstring(drawing)
        assert "nan" not in drawing and "inf" not in re.sub("inf(o|inity)", "", drawing)


def test_a_statement_has_its_parts():
    (one,) = read(MEMORY)
    assert one.name == "Two" and one.range == ["0 ≤ p ≤ 1/100"]
    assert one.given == "q : Surface(3), Z̄(q) = 1" and one.types == {"q": "Surface(3)"}
    assert one.named == "Blossom" and "Round" in one.heads
    assert one.steps[0].line.startswith("q, s ← Round(q)")


@pytest.mark.parametrize(
    ("said", "found"),
    [
        ("1/7 ≤ ℙ[ c ≠ L ] ≤ 2/7", Claim("ℙ[ c ≠ L ]", "1/7", "2/7")),
        ("ℙ[ c ≠ L ] = p²", Claim("ℙ[ c ≠ L ]", "p²", "p²")),
        ("𝔼[ rounds ] ≥ 3 + p", Claim("𝔼[ rounds ]", "3 + p", "")),
        ("Z̄(q) = 1", None),
        ("ℙ[ c ≠ L ] is small", None),
    ],
)
def test_the_ends_of_a_claim(said, found):
    assert claim(said) == found


def test_long_ends_have_names():
    long = " + ".join(f"{k}·p²" for k in range(1, 20))
    said, where = short(f"{long} ≤ ℙ[ c ≠ L ] ≤ {long} + 1")
    assert said == "a(p) ≤ ℙ[ c ≠ L ] ≤ b(p)"
    assert where == [("a(p)", long), ("b(p)", f"{long} + 1")]
    assert short(f"ℙ[ c ≠ L ] ≥ {long}")[0] == "ℙ[ c ≠ L ] ≥ a(p)"
    assert short("Z̄(q) = 1") == ("Z̄(q) = 1", [])


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("24·p²·(1 − p)³", 24 * Fraction(1, 100) * Fraction(9, 10) ** 3),
        ("1/2·p − 3", Fraction(1, 20) - 3),
        ("−p + 1", Fraction(9, 10)),
        ("max(p, 1/5, p²)", Fraction(1, 5)),
        ("a(p)/2 + b′₁", Fraction(1, 200) + 7),
        ("p⁻²", Fraction(100)),
        ("0.25·p¹⁰", Fraction(1, 4) * Fraction(1, 10**10)),
    ],
)
def test_the_value_of_a_formula(text, value):
    names = {"a(p)": "p²", "b′₁": "c + 1", "c": "6"}
    assert Formula(names, Fraction(1, 10))(text) == value


@pytest.mark.parametrize("text", ["", "p +", "(p", "p)", "f(p)", "p ? 2", "max(p, 2"])
def test_what_is_no_formula(text):
    with pytest.raises(ValueError):
        Formula({}, Fraction(1, 10))(text)


def test_the_range_of_p():
    assert bounds(["d = 3", "0 ≤ p ≤ 1/500"]) == (0, Fraction(1, 500))
    assert bounds(["p = 0.01"]) == (Fraction(1, 100),) * 2
    assert bounds(["d = 3"]) is None


def test_how_a_number_is_printed():
    some = [number(x) for x in (0, 0.25, 3.5214e-4, 2e5)]
    assert some == ["0", "0.25", "3.521·10⁻⁴", "2.000·10⁵"] and number(1e-5, 1) == "10⁻⁵"


def marks(drawing):
    """How many check marks, and how many open rings."""
    return drawing.count('r="7.5"'), drawing.count('r="4"')


def statement(claims, range_=("p = 1/100",), where=()):
    return _statement.Statement("T", range=[*range_], claims=[*claims], where=[*where])


def test_only_a_proved_end_has_a_check_mark():
    said = statement(["1/9 ≤ ℙ[ c ≠ L ] ≤ 1/8"])
    good, open_ = _ends.svg(said, True), _ends.svg(said, False)
    assert marks(good) == (2, 0) and marks(open_) == (0, 2)
    assert "var(--good)" in good and "var(--good)" not in open_
    assert "What is proved about T" in good and "proved" not in open_
    assert "the upper end is 1.12 times the lower one" in good


def test_one_end_and_one_value():
    assert "1/9" in _ends.svg(statement(["ℙ[ c ≠ L ] ≥ 1/9"]), True)
    both = _ends.svg(statement(["ℙ[ c ≠ L ] = 1/8"]), True)
    assert "0.125" in both
    close = _ends.svg(statement(["0.5 ≤ ℙ[ c ≠ L ] ≤ 0.5001"]), True)
    assert "the ends differ by 0.02 %" in close


def test_curves_for_every_p():
    names = [("f(p)", "3·p²·(1 − p)³"), ("F(p)", "f(p) + 2·p³")]
    said = statement(["f(p) ≤ ℙ[ c ≠ L ] ≤ F(p)"], ["0 ≤ p ≤ 1/10"], names)
    (one,) = [claim(x) for x in said.claims]
    ends = _ends.Ends(one, said, True, [Fraction(1, 1000), Fraction(1, 100)])
    assert not ends.at_one and ends.at(Fraction(1, 10)) == (
        Fraction(2187, 100000),
        Fraction(2387, 100000),
    )
    drawing = ends.svg()[0]
    assert "<polygon" in drawing and drawing.count('class="s"') == 2
    assert "p = 1/1000" in drawing and "p = 1/100\n" in drawing
    # without published values there are marks at the largest p and below it
    assert _ends.svg(said, True).count('class="s"') == 3


def test_a_range_on_an_even_scale_and_a_constant():
    said = statement(["1 − p ≤ ℙ[ d = 0 ] ≤ 1"], ["0 ≤ p ≤ 1/10"])
    assert "0.94" in _ends.svg(said, True)
    same = statement(["1/9 ≤ ℙ[ c ≠ L ] ≤ 1/8"], ["0 ≤ p ≤ 1/10"])
    assert " for 0 ≤ p ≤ 1/10" in _ends.svg(same, True)


@pytest.mark.parametrize(
    "claims", [["Z̄(q) = 1"], ["g(p) ≤ ℙ[ c ≠ L ] ≤ 1"], ["1/p ≤ ℙ[ c ≠ L ] ≤ 1"]]
)
def test_what_has_no_numbers_has_no_picture(claims):
    assert _ends.svg(statement(claims, ["p = 0"]), True) == ""


def test_an_end_that_is_never_above_zero():
    assert _ends.svg(statement(["ℙ[ c ≠ L ] ≥ −p"], ["0 ≤ p ≤ 1/10"]), True) == ""


# Theorems for every number of rounds


@pytest.mark.parametrize(("distance", "weights"), [(3, "uneven"), (3, "near"), (7, "balanced")])
def test_a_theorem_for_every_number_of_rounds(distance, weights):
    """The curves are the best ends that the theorem has for this n: the same as `MemoryCurve.at`."""
    curve = memory_curve(distance, weights=weights)
    (said,) = read(str(curve.spec))
    claims = [one for x in said.claims if (one := claim(x))]
    assert len(claims) == 3 and [x.when[:4] for x in claims] == ["", "n ≥ ", "n ≥ "]
    some = _ends._every_n(said, claims, True, ())
    assert [x.rounds for x in some] == [1, 10, 100]
    for one in some:
        for p in Fraction(1, 1000), Fraction(1, 12345):
            if one.range[1] >= p:
                found, right = one.at(p), curve.at(p, one.rounds)
                assert [*map(float, found)] == pytest.approx([*map(float, right)], rel=1e-9)
    drawing = _ends.svg(said, True)
    assert all(f"for n = {n}<" in drawing for n in (1, 10, 100))
    # for one round the lower end is 0, so only the upper one has a mark
    assert marks(drawing) == (3 + 6 + 6, 0)
    assert "ℙ[ c ≠ L ] ≤ " in drawing


def test_a_curve_has_the_diagram_of_its_memory():
    of = diagram(memory_curve(3))
    assert [p.name for p in of.parts][:4] == ["main", "ends 0", "Memory", "code q"]
    assert "Memory(d = 3, n = 2) ∥ SD6(p = 0.001)" in of.parts[2].title and of.play["errors"]


def test_a_condition_that_cannot_be_read_is_not_used():
    where = [("m", "⌊(n + 1)/2⌋")]
    said = statement(
        ["ℙ[ c ≠ L ] ≤ m·p^m", "ℙ[ c ≠ L ] ≤ 0, if n is even", "p^(9·n) ≤ ℙ[ c ≠ L ], if n ≥ 5"],
        ["n ≥ 3, 0 ≤ p ≤ 1/10"],
        where,
    )
    said.head = "theorem T (n : ℕ) (p : ℝ)"
    claims = [one for x in said.claims if (one := claim(x))]
    first, second, _ = _ends._every_n(said, claims, True, ())
    assert first.rounds == 3 and first.at(Fraction(1, 10)) == (0, Fraction(2, 100))
    assert second.at(Fraction(1, 10)) == pytest.approx((1e-90, 5e-5))


def test_a_long_power_is_as_good_as_exact():
    x = Fraction(12345, 12355)
    assert abs(_ends._power(x, Fraction(6400)) / x**6400 - 1) < Fraction(1, 10**100)
    with pytest.raises(ValueError, match="no number of times"):
        _ends._power(x, Fraction(1, 2))


def test_many_brackets_are_read_at_once():
    """An expression with a repetition in a repetition would need years for this line."""
    assert _statement._RUN.match("x ← A(" + ")(" * 5000 + "!") is None
    assert _statement._RUN.match("x ← A(1)(2)(f(3))")["call"] == "A(1)(2)(f(3))"
