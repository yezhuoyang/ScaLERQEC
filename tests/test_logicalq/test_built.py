"""Programs that are built in Python are the same as programs that are read from a text."""

import inspect
import operator
import re
from functools import reduce

import numpy as np
import pytest

from scalerqec import codes
from scalerqec.language import LanguageError
from scalerqec.language.expressions import Apply, Binary, Index, Name, Number, Unary
from scalerqec.language.lean import Answer
from scalerqec.logicalq import (
    Code,
    Letters,
    Program,
    S,
    Surface,
    Unproved,
    X,
    Xbar,
    Y,
    Ybar,
    Z,
    Zbar,
    code,
    program,
)
from scalerqec.logicalq._meaning import choices, settled
from scalerqec.logicalq._statement import written
from scalerqec.logicalq._syntax import Bind, Do, For, If, Return, Stop
from scalerqec.logicalq.library import LIBRARY

from . import test_codes
from .examples import RIGHT, TELEPORT
from .reference import Random

pytestmark = pytest.mark.usefixtures("without_lean")

SIGNS = {"·": operator.mul, "∧": operator.and_, "∨": operator.or_, "⊕": operator.xor}
SIGNS |= {"=": operator.eq, "≠": operator.ne}
STATES = {"|0⟩": "zero", "|1⟩": "one", "|+⟩": "plus", "|−⟩": "minus"}


def value(t, e):
    """The same expression, made with the operators of Python."""
    if isinstance(e, Number):
        return e.value
    if isinstance(e, Name):
        return t[e.text]
    if isinstance(e, Index):
        return t[e.of.text][(e.at.value, e.then.value) if e.then else e.at.value]
    if isinstance(e, Apply):
        head = (
            Letters(e.head.text)
            if isinstance(e.head, Name)
            else Letters(e.head.of.text)[e.head.at.value]
        )
        return head(*(value(t, a) for a in e.arguments))
    if isinstance(e, Unary):
        inside = value(t, e.of)
        return ~inside if e.sign == "¬" else -inside
    if e.sign == "^":
        return (-1) ** value(t, e.parts[1])
    return reduce(SIGNS[e.sign], (value(t, p) for p in e.parts))


def add(t, steps, q, numbers):
    """The steps with the methods of a builder. Loops are written out."""
    for step in steps:
        if isinstance(step, For):
            for own in choices(step.over, numbers):
                add(t, step.body, q, own)
            continue
        if isinstance(step, If):
            e = settled(step.condition, numbers)
            if isinstance(e, Number):
                add(t, step.yes if e.value else step.no, q, numbers)
                continue
            with t.when(value(t, e)):
                add(t, step.yes, q, numbers)
            if step.no:
                with t.otherwise():
                    add(t, step.no, q, numbers)
        elif isinstance(step, Bind):
            names = [str(settled(n, numbers)) for n in step.names]
            what = step.value
            if isinstance(what, str):
                there = names[0] in t._known
                getattr(t, STATES[what])(
                    value(t, settled(step.names[0], numbers)) if there else names[0]
                )
                continue
            what = settled(what, numbers)
            if isinstance(what, Apply) and str(what.head) == "M":
                t.measure(value(t, what.arguments[0]), name=names[0])
            elif isinstance(what, Apply) and str(what.head) in q.library:
                given = [value(t, a) for a in what.arguments]
                t.call(q.library[str(what.head)], *given, names=names)
            else:
                t.let(names[0], value(t, what))
        elif isinstance(step, Do):
            what = settled(step.what, numbers)
            head = str(what.head).lower() if isinstance(what, Apply) else ""
            if isinstance(what, Binary) and what.sign == "^":
                t.apply(value(t, what.parts[0]), when=value(t, what.parts[1]))
            elif hasattr(t, head):
                getattr(t, head)(*(value(t, a) for a in what.arguments))
            elif head == "m":
                t.append(str(what))
            else:
                t.apply(value(t, what))
        elif isinstance(step, Stop):
            if step.word != "skip":
                getattr(t, step.word)()
        else:
            assert isinstance(step, Return)


def the_type(q, t):
    """A type as Python gives it: a number of qubits, or a code."""
    if t.name in q.library:
        found = q.library[t.name]
        return found(*(settled(a, q.numbers).value for a in t.arguments)) if t.arguments else found
    return None if t.size is None else settled(t.size, q.numbers).value


def rebuilt(q):
    """The same program, built with the methods of `Program`."""
    t = Program(q.title)
    for typed in q.definition.parameters:
        for name in typed.names if typed.type.name != "ℕ" else ():
            t.input(name, the_type(q, typed.type))
    add(t, q.definition.steps, q, q.numbers)
    last, outputs = q.definition.body[-1], q.definition.named().outputs
    names = (
        [n.text for n in last.names] if isinstance(last, Return) else [o.names[0] for o in outputs]
    )
    kinds = [the_type(q, o.type) if o.type.name in q.library else None for o in outputs]
    t.returns(*((t[n], k) if k else t[n] for n, k in zip(names, kinds)))
    for flow in q.definition.flows:
        before, after = (written(e, q.numbers) for e in (flow.before, flow.after))
        product = "∏" in str(flow)  # this is only possible as text
        t.ensures(str(flow) if product else value(t, before) >> value(t, after))
    return t


def trust(q):
    """As if Lean had accepted the codes."""
    for c in q.cases[0].codes.values():
        c.proof._answer = Answer(True, "", True, "4", "", "")
    return q


EXAMPLES = {**RIGHT, **test_codes.RIGHT}
OPEN = {"recursion", "recursion in the other branch", "recursion without a decision"}


@pytest.mark.parametrize("name", [n for n in EXAMPLES if n not in OPEN])
def test_a_program_that_is_built(name):
    q = program(EXAMPLES[name])
    t = rebuilt(q)
    assert t == program(
        str(t.definition), **{k: v for k, v in t.library.items() if v is not t and k not in LIBRARY}
    )
    assert str(t.definition.named().specification) == str(q.definition.named().specification)
    assert trust(t).proof.lean == trust(q).proof.lean
    assert str(t.compile(unproved=True).program) == str(q.compile(unproved=True).program)


def test_what_is_printed_is_read_again():
    """The text gives the same tree, also if a Python function gave the checks."""

    @code("⟦n², 1, n⟧, weight ≤ 4, assume degree ≤ 4")
    def Planar(n):
        return codes.surface_code(n)

    @code("⟦4, 2, ≥ 2⟧, X̄ = ⟨XXII, XIXI⟩, Z̄ = ⟨ZIZI, ZZII⟩, CSS")
    def Small():
        return {"S": ["XXXX", "ZZZZ"]}

    chosen = code("⟦4, 2, 2⟧")(lambda: {"S": ["XXXX", "ZZZZ"]})
    chosen.title = "Chosen"
    for c in (Planar(3), Small, chosen):
        again = code(str(c))
        assert again.sheet == c.sheet and again.claims == c.claims
        assert again.sheet.written == c.sheet.written
    for text in (test_codes.FIVE, test_codes.STEANE, test_codes.FOUR):
        assert code(str(code(text))) == code(text)
    for name, text in EXAMPLES.items():
        q = program(text)
        other = {k: v for k, v in q.library.items() if v is not q and k not in LIBRARY}
        assert program(str(q), **other) == q, name
    assert str(Surface(3)).splitlines()[-2] == "-- d = 3"
    assert code(str(Surface)) == Surface


def test_random_programs():
    rng, same = np.random.default_rng(9), 0
    for _ in range(300):
        text = Random(rng).program(int(rng.integers(3, 12)))[0]
        q = program(text)
        t = rebuilt(q)
        assert t.definition.body == q.definition.body, text
        assert t == program(str(t.definition))
        try:
            made = q.cases
        except LanguageError as error:
            with pytest.raises(LanguageError, match=re.escape(error.reason)):
                _ = t.cases
            continue
        same += 1
        assert t.cases[0].rows == made[0].rows
    assert same > 200


# As in docs/language.md


def test_teleport():
    t = Program("Teleport")
    a = t.input("a")
    b = t.zero("b")
    x = t.measure(X(a) * X(b), name="x")
    z = t.measure(Z(a), name="z")
    t.z(b, when=x)
    t.x(b, when=z)
    t.returns(b)
    t.ensures(X(a) >> X(b), Z(a) >> Z(b))
    assert t == program(TELEPORT)
    assert t.proof.lean == program(TELEPORT).proof.lean


def test_blocks():
    four = Code(
        "Four", n=4, k=2, d=2, x=["XXII", "XIXI"], z=["ZIZI", "ZZII"], checks=["XXXX", "ZZZZ"]
    )
    assert four == code(test_codes.FOUR)
    t = Program("T")
    a, c = t.input("a", four), t.input("c", Surface(2))
    t.ensures(Xbar[0](a) >> Zbar[1](a), 1 >> S[0](a), Ybar(c) >> -Ybar(c))
    assert len(a) == len(c) == 4 and len(list(a)) == 4
    t.h(a)
    m = t.measure(S[1](a))
    t.returns(a, c, m)
    text = """def T (a : Four, c : Surface(2)) : (a : Four, c : Surface(2), m1 : 𝔹)
      ⊨ X̄[0](a) ↦ Z̄[1](a), 1 ↦ S[0](a), Ȳ(c) ↦ −Ȳ(c) ≔ H(a) ; m1 ← M(S[1](a)) ; return a, c, m1"""
    assert t == program(text, Four=four) != program(text.replace("−Ȳ", "Ȳ"), Four=four)
    assert t != program(text, Four=code(test_codes.FOUR.replace("⟦4, 2, 2⟧", "⟦4, 2⟧")))


def test_every_gate():
    t = Program("T")
    a, b, c = t.input("a"), t.input("b", 3), t.input("c", 3)
    m = t.measure(-X(a))
    names = [
        "H",
        "S",
        "S_DAG",
        "SQRT_X",
        "SQRT_X_DAG",
        "SQRT_Y",
        "SQRT_Y_DAG",
        "C_XYZ",
        "C_ZYX",
        "X",
        "Y",
        "Z",
    ]
    for name in names:
        method = getattr(t, name.lower())
        method(b[1])
        method(a, when=m)
    for name in ("CX", "CY", "CZ", "SWAP"):
        getattr(t, name.lower())(b, c)
        getattr(t, name.lower())(a, c[-1], when=~m)
    t.apply(X(a) * Y(b[0]) * -Letters("ZZX")(c), when=(m == 0) & (m != 1) | m ^ 1)
    t.append("n ← M(Z(a)) ; if n { abort }")
    t.let("w", t["n"] ^ m)
    t.returns(a, b, c, t["w"])
    q = program(str(t.definition))
    assert t == q and t.cases[0].rows == q.cases[0].rows
    lines = str(t.definition).split(" ≔\n")[1].split(" ;\n  ")
    assert lines[1:3] == ["H(b[1])", "if m1 { H(a) }"]
    assert "X(b[1])" in lines and "X(a)^m1" in lines and "CX(b, c)" in lines
    assert "if ¬m1 { SWAP(a, c[2]) }" in lines
    assert "(X(a)·Y(b[0])·−ZZX(c))^((m1 = 0 ∧ m1 ≠ 1) ∨ (m1 ⊕ 1))" in lines


def test_blocks_of_steps():
    t = Program("T")
    a, b = t.input("a"), t.input("b")
    x = t.measure(Z(a), name="x")
    with t.when(x):
        m = t.measure(Z(b), name="m")
        with t.when(m):
            t.x(b)
        with t.otherwise():
            t.x(a)
    with t.otherwise():
        t.measure(X(b), name="m")
    with pytest.raises(ZeroDivisionError), t.when(m):  # as if this block had not been there
        t.y(b)
        with t.when(m):
            t.measure(Y(b), name="k")
            raise ZeroDivisionError
    with t.when(m):
        t.measure(Y(b), name="k")
        with pytest.raises(LanguageError, match="'otherwise' stands directly after"), t.otherwise():
            pass
    t.returns(a, b, m)


def built(steps):
    """A program with a qubit `a`, a result `x`, and these steps."""
    t = Program("T")
    a = t.input("a")
    x = t.measure(Z(a), name="x")
    steps(t, a, x)
    return t


def use_after_a_decision(t, a, x):
    with t.when(x):
        y = t.measure(X(a), name="y")
    t.x(a, when=y)


def use_a_qubit_that_is_gone(t, a, x):
    t.call(program(TELEPORT), a)
    t.h(a)


def two_letters(t, a, x):
    t.measure(Letters("XZ")(a))


def return_in_a_block(t, a, x):
    with t.when(x):
        t.returns(a)


# what stands behind the line of Python is what is said about the same text
AS_TEXT = {
    "a qubit as a condition": (lambda t, a, x: t.x(a, when=a), "X(a)^a"),
    "a result of one branch": (use_after_a_decision, "if x { y ← M(X(a)) } ; X(a)^y"),
    "a qubit that is gone": (use_a_qubit_that_is_gone, "b ← Teleport(a) ; H(a)"),
    "too many letters": (two_letters, "m1 ← M(XZ(a))"),
    "no observable": (lambda t, a, x: t.measure(X(a) * Z(a)), "m1 ← M(X(a)·Z(a))"),
    "a gate for two": (lambda t, a, x: t.append("CX(a)"), "CX(a)"),
    "return in a block": (return_in_a_block, "if x { return a }"),
    "a name with a meaning": (lambda t, a, x: t.zero("XY"), "XY ← |0⟩"),
}


@pytest.mark.parametrize("name", AS_TEXT)
def test_an_error_is_the_one_of_the_text_at_a_line_of_python(name):
    steps, text = AS_TEXT[name]
    start = steps.__code__.co_firstlineno
    end = max(n for _, _, n in steps.__code__.co_lines() if n)
    with pytest.raises(LanguageError) as error:
        t = built(steps)
        t.returns(t["a"])
    where, _, what = str(error.value).partition(": ")
    file, _, number = where.partition(", line ")
    assert file == "test_built.py" and start <= int(number) <= end
    with pytest.raises(LanguageError) as other:
        _ = program(TELEPORT + f"def T (a : 𝒬) : (a : 𝒬) ≔ x ← M(Z(a)) ; {text}").cases
    assert other.value.reason == what == error.value.reason


def other_program(t, a, x):
    c = Program("Other").input("c")
    t.h(c)


def value_in_python(t, a, x):
    if x:
        t.x(a)


def no_name(t, a, x):
    t.returns(a, ~x)


def twice(t, a, x):
    t.measure(X(a), name="x")


def after_return(t, a, x):
    t.returns(a)
    t.h(a)


def a_wrong_type(t, a, x):
    t.input("b", "Surfaces")


def two_programs(t, a, x):
    t.call(program(TELEPORT), a)
    t.call(program(TELEPORT.replace("X(b)^z", "X(b)^x")), a)


@pytest.mark.parametrize(
    ("steps", "error", "what"),
    [
        (other_program, LanguageError, "c belongs to the program Other, so T cannot use it"),
        (
            value_in_python,
            TypeError,
            "x has a value only when the program runs: write 'with program.when(x):'",
        ),
        (no_name, LanguageError, 'after return stand names. Give ¬x one: let("b", ¬x)'),
        (twice, LanguageError, "x is there already in T, so this needs another name"),
        (after_return, LanguageError, "nothing can stand after return"),
        (lambda t, a, x: t.append("H(a"), LanguageError, "(in 'H(a')"),
        (lambda t, a, x: t.ensures(X(a)), LanguageError, "X(a) is no line of a specification"),
        (lambda t, a, x: t.ensures("X(a)"), LanguageError, "'↦' and what it becomes"),
        (lambda t, a, x: t.measure(3.5), TypeError, "3.5 is no part of a program"),
        (lambda t, a, x: t["b"], KeyError, "there is no b in T"),
        (lambda t, a, x: a[1], IndexError, "a has 1 part"),
        (two_programs, LanguageError, "T knows another Teleport already"),
    ],
)
def test_errors_of_the_builder(steps, error, what):
    with pytest.raises(error, match=re.escape(what)) as found:
        built(steps)
    if error is LanguageError:
        assert re.match(r"test_built.py, line \d+: ", str(found.value))


ROUND = """
def Round (a : 𝒬^2) : (a : 𝒬^2, s : 𝔹) ≔ s ← M(Z(a[0])·Z(a[1])) ; return a, s
"""


def with_results():
    """A program whose results have values in Python, or only names."""
    t = Program("T", {"Round": program(ROUND)})
    t.input("a", 2)
    t.input("x", "𝔹")
    t.measure(Z(t["a"][0]), name="m")
    t.append("s[0] ← M(Z(a[0])) ; s[1] ← M(Z(a[1])) ; r[0] ← x ; p ← x")
    assert [v.size for v in (t["s[0]"], t["r"])] == [None, None]
    return t


@pytest.mark.parametrize(
    ("steps", "what"),
    [
        ("m ← m ⊕ 1", "m is a value in Python already, and it would mean the new m from here on. Take a new name, such as m1"),
        ("x ← m", "such as x1"),
        ("H(a[0]) ; if m { m ← x }", "m is a value"),
        ("for i ∈ {0..2} { m ← m ⊕ x }", "m is a value"),
        ("m ← |0⟩", "m is a value"),
        ("a, m ← Round(a)", "m is a value"),
        ("a ← M(Z(a[0]))", "a is a value"),
        ("s[0] ← x", "s[0] is a value in Python already, and it would mean the new s[0] from here on"),
        ("for i ∈ {0..1} { s[i] ← x }", "s[0] is a value"),
        ("r[0] ← m", "r is a value"),  # it is a part of a row that is a value
        ("s ← m", "s[0] is a value"),
    ],
)  # fmt: skip
def test_a_value_in_python_keeps_its_name(steps, what):
    """Else it would mean something new, and nobody would see it."""
    t = with_results()
    old = str(t)
    with pytest.raises(LanguageError, match=re.escape(what)) as error:
        t.append(steps)
    assert str(error.value).startswith("test_built.py, line ") and str(t) == old


def test_spaces_make_no_other_name():
    t = with_results()
    t.let("w ", t["x"])
    t.let("v[ 0 ]", t["x"])
    for steps in ("w ← w ⊕ 1", "v[0] ← x"):
        with pytest.raises(LanguageError, match="is a value in Python already"):
            t.append(steps)


def test_a_method_never_gives_a_name_again():
    t = with_results()
    for again in (
        lambda: t.let("m", t["m"] ^ 1),
        lambda: t.measure(Z(t["a"][1]), name="s[0]"),
        lambda: t.call(program(ROUND), t["a"], names=["a", "m"]),
        lambda: t.zero("m"),
        lambda: t.let(" s[ 0 ] ", 1),
    ):
        with pytest.raises(LanguageError, match="there already in T, so this needs another name"):
            again()


def test_names_that_are_given_again():
    """Without a value in Python, and for a qubit, which is changed by every gate, too."""
    t = with_results()
    a, m = t["a"], t["m"]
    for i in range(3):
        t.append("a, c ← Round(a) ; p ← p ⊕ c")
        t.append(f"s[{i + 1}] ← c" if i else "a[0] ← |0⟩")
    t.append("for i ∈ {2..3} { p ← p ⊕ s[i] ; s[i] ← m }")
    with t.when(m):
        t.let("y", 1)
    with t.otherwise():  # one of the two happens, so y is one name
        t.append("y ← x")
    p = t["p"]
    t.x(a[1], when=p)
    for steps in ("p ← p ⊕ m", "y ← p"):
        with pytest.raises(LanguageError, match="is a value in Python already"):
            t.append(steps)
    t.append("p1 ← p ⊕ m")
    t.returns(a, t["p1"])
    text = program(ROUND + str(t))
    assert text.cases and text == t and str(text) == str(t)


def test_what_is_forgotten():
    t = Program("T")
    first = inspect.currentframe().f_lineno - 1
    a = t.input("a")
    with pytest.raises(
        LanguageError, match=f"test_built.py, line {first}: the program has to say what it returns"
    ):
        t.proof.complete()
    t.returns(a)
    with pytest.raises(Unproved, match="there is no specification"):
        t.compile()
    t.ensures(X(a) >> X(a))
    assert not t.proof.gap and t.proof.derivations


def test_a_wrong_step_names_its_line_of_python():
    t = Program("T")
    a = t.input("a")
    t.measure(Z(a), name="m")
    line = inspect.currentframe().f_lineno - 1
    t.returns(a)
    t.ensures(X(a) >> X(a))
    what = (
        f"T, in the line 'm ← M(Z(a))' (test_built.py, line {line}): measuring Z(a) destroys X(a)"
    )
    with pytest.raises(Unproved, match=re.escape(what)):
        t.compile()


def test_a_change_makes_a_new_proof():
    t = Program("T")
    a = t.input("a")
    t.returns(a)
    t.ensures(Z(a) >> Z(a))
    old, copy = t.proof, t.copy()
    t.ensures(X(a) >> -X(a))
    assert t.proof is not old and not old.gap and t.proof.gap
    assert copy != t and not copy.proof.gap
    # a program that is used stays as it was
    flip = Program("Flip")
    c = flip.input("c")
    flip.x(c)
    u = Program("U")
    with pytest.raises(LanguageError, match="Flip has to say what it returns"):
        u.call(flip, u.input("a"))
    flip.returns(c)
    d = u.call(flip, u["a"])
    flip.ensures(X(c) >> X(c))
    assert repr(d) == "c" and not u.library["Flip"].definition.flows
    with pytest.raises(TypeError, match="<class 'int'> is no type"):
        u.input("b", int)


def test_codes_from_python():
    five = Code(
        "Five", n=5, k=1, d=3, x="XXXXX", z="ZZZZZ", checks=["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    )
    assert five == code(test_codes.FIVE)
    more = Code(
        "Four",
        n=4,
        k=2,
        d="≥ 2",
        checks=[X[0] * X[1] * X[2] * X[3], "ZZZZ"],
        weight=4,
        degree=2,
        css=True,
        assume=["distance ≤ 2"],
    )
    text = "⟦4, 2, ≥ 2⟧, weight ≤ 4, degree ≤ 2, CSS, assume distance ≤ 2 ≔ ⟨X[0]·X[1]·X[2]·X[3], ZZZZ⟩"
    assert more == code(f"code Four ⊨ {text}")
    with pytest.raises(LanguageError, match="X̄ and Z̄ are given both, or none of them"):
        Code("Five", n=5, k=1, x="XXXXX", checks=["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"])
