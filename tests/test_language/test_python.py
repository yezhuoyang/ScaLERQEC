"""The shared reader of Python functions: what it takes from the source, what it refuses, and there and back."""

import ast
import copy
import math
import pickle
import random
import re
from fractions import Fraction

import numpy as np
import pytest

from scalerqec.language import python_text, words
from scalerqec.language.python import Function, Reader, is_helper, quietly, run
from scalerqec.language.python_back import Normal, compare, filled, matches
from scalerqec.language.source import LanguageError, PythonPlace
from scalerqec.language.words import assume, ensures, requires, total, weight


class Signs(Reader[str]):
    """A small layer: it writes an expression with the signs of a text."""

    def number(self, value, node):
        return str(value)

    def name(self, name, node):
        return name

    def unary(self, sign, of, node):
        return f"{sign}{of}"

    def binary(self, sign, left, right, node):
        return f"({left} {sign} {right})"

    def call(self, called, node):
        if called is sum:
            (inside,) = node.args
            (over,) = inside.generators
            return f"Σ({self.within(inside.elt, over.target.id)})"
        self.refuse(node)


def reads(function) -> str:
    """What the small layer makes of the value of a function."""
    of = Function(function)
    return Signs(of).read(of.result)


tenth, third, count, large = 0.1, Fraction(1, 3), np.int64(7), math.inf


def twice(x):
    return 2 * x


def above(x):
    """A docstring does not matter."""
    return twice(x) + count


def endless(x):
    return endless(x)


def longer(x):
    y = x
    return y


# ---------------------------------------------------------------- expressions


@pytest.mark.parametrize(
    ("function", "text"),
    [
        ("x + 2 * y", "(x + (2 · y))"),
        ("0.1 + 0.10 + 1e-3", "((1/10 + 1/10) + 1/1000)"),  # exactly, as it stands there
        ("0.30000000000000004", "7500000000000001/25000000000000000"),
        ("1_000", "1000"),
        ("tenth", "1/10"),  # a float from outside: its shortest decimal form
        ("third + count", "(1/3 + 7)"),
        ("math.pi", str(Fraction(str(math.pi)))),
        ("x if False else y", "write if and else as statements"),
        ("0 <= x < 3", "((0 ≤ x) ∧ (x < 3))"),
        ("x and y and not x == y", "((x ∧ y) ∧ ¬(x = y))"),
        ("(-1) ** x", "(−1 ^ x)"),
        ("-(x ** 2)", "−(x ^ 2)"),
        ("-x ** 2", "−(x ^ 2)"),
        ("-1 ** x", "write (-1) ** x: -1 ** x is -(1 ** x)"),
        ("above(x + 1)", "((2 · (x + 1)) + 7)"),
        ("sum(tenth * x for x in y)", "Σ((1/10 · x))"),
        ("above(sum(x for x in y))", "((2 · Σ(x)) + 7)"),
        ("above(x, y)", "above needs 1 value, not 2"),
        ("above(x=x)", "give the values without their names"),
        ("endless(x)", "endless calls itself"),
        ("longer(x)", "longer cannot be called here: only a function that is nothing but return"),
        ("print(x)", "'print(x)' is not in the language"),
        ("nothing", "'nothing' has no value"),
        ("math.nothing", "'math.nothing' has no value"),
        ("large", "'large' is inf"),
        ("math", "'math' is not from this function"),
        ("x.y", "'x.y' is not in the language"),
        ("[x]", "'[x]' is not in the language"),
        ("'x'", "there are no texts"),
        ("f'{x}'", "there are no texts"),
        ("lambda: x", "write this function outside"),
        ("(z := x)", "write the assignment as a statement of its own"),
        ("x @ y", "'x @ y' is not in the language"),
        ("x // y", "'x // y' is not in the language"),
        ("x in y", "compare with <, <=, >, >=, ==, !="),
        ("requires(x)", "requires(...) stands at the top of the function"),
        ("bits(3)", "bits(...) cannot stand here"),
    ],
)
def test_expressions(tmp_path, function, text):
    """Each of them is exact, or it is an error that says what to write."""
    file = tmp_path / "written.py"
    file.write_text(f"def f(x, y):\n    return {function}\n", encoding="utf-8")
    names = {**vars(words), **globals()}
    exec(compile(file.read_text(encoding="utf-8"), str(file), "exec"), names)
    within = [endless.__code__.co_firstlineno + 1] if "itself" in text else []
    if text[0] in "(−Σ0123456789":
        assert reads(names["f"]) == text
    else:
        with pytest.raises(LanguageError, match=re.escape(text)) as error:
            reads(names["f"])
        assert "line" in str(error.value) and error.value.place.line in (2, *within)


@pytest.mark.parametrize(
    ("file", "said"),
    [
        ("/home/me/decoders.py", "decoders.py, line 3"),
        ("/tmp/ipykernel_12/345.py", "this cell, line 3"),
        ("<ipython-input-2-ab>", "this cell, line 3"),
    ],
)
def test_places(file, said):
    assert str(PythonPlace(3, file)) == said


def test_names_from_a_function_around_it():
    """A closure and the names of the module have the value of now."""
    here = 3

    def f(x):
        return x + here

    assert reads(f) == "(x + 3)"
    here = 4
    assert reads(f) == "(x + 4)"


def test_parts_of_a_function():
    def f(a, b: int):
        """About it.

        More.
        """
        requires(a < b, b < 3)
        ensures(a == 0, assume(b == 0))
        x = a
        x += b
        ensures(x == 1, when=a == 1)
        return x

    of = Function(f)
    assert (of.name, of.doc) == ("f", "About it.\n\nMore.")
    assert [(p.name, p.type and ast.unparse(p.type)) for p in of.parameters] == [
        ("a", None),
        ("b", "int"),
    ]
    assert [ast.unparse(q) for q in of.requires] == ["a < b", "b < 3"]
    assert [(ast.unparse(q.of), q.when and ast.unparse(q.when)) for q in of.ensures] == [
        ("a == 0", None),
        ("assume(b == 0)", None),
        ("x == 1", "a == 1"),
    ]
    assert [ast.unparse(node) for node in of.body] == ["x = a", "x += b"]
    assert [tuple(map(ast.unparse, of.assigned(node))) for node in of.body] == [
        ("x", "a"),
        ("x", "x + b"),
    ]
    assert ast.unparse(of.result) == "x" and of.local == {"a", "b", "x"}
    place = of.place(of.result)
    assert place.file == "test_python.py" and place.column == 16
    assert place.line == f.__code__.co_firstlineno + 10
    assert is_helper(f) and not is_helper(requires) and not is_helper(sum)


def test_statements_that_are_refused():
    def f(a):
        a = b = 1
        a, b = 1, 2
        a, b = f(a)
        a: int
        return a, b

    of = Function(f)
    for node, message in zip(of.body, ["one assignment for each", "one assignment for each"]):
        with pytest.raises(LanguageError, match=message):
            of.assigned(node)
    assert ast.unparse(of.assigned(of.body[2])[0]) == "(a, b)"
    with pytest.raises(LanguageError, match="write the value, too"):
        of.assigned(of.body[3])


def test_no_word_can_be_called():
    """And an error has only its own line, not the functions that read the source."""
    for call in (lambda: requires(1), lambda: ensures(1), lambda: weight(1), lambda: bool(total)):
        with pytest.raises(ValueError, match="can only stand in a function with @"):
            call()
    with pytest.raises(LanguageError) as error:
        quietly(reads, lambda_free)
    assert len(error.traceback) <= 3


def lambda_free(x):
    return x // 2


# ---------------------------------------------------------------- there and back


def same(one: str, other: str) -> bool:
    """Whether two bodies are the same function for the reader."""

    def tree(body):
        lines = "\n".join(f"    {x}" for x in body.split("\n"))
        whole = f"def f(a, b, c, r):\n{lines}"
        return ast.dump(Normal(source=whole).function(ast.parse(whole).body[0]))

    return tree(one) == tree(other)


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("a += b", "a = a + b"),
        ("a: int = b", "a = b"),
        ("return a < b < c", "return a < b and b < c"),
        ("return (a and b) and c", "return a and b and c"),
        ("return a is None", "return a == None"),
        ("return range(0, a)", "return range(a)"),
        ("return True", "return 1"),
        ("return 0.10", "return 0.1"),
        (
            "return all(a[i] for i in r if b[i] if c)",
            "return all(implies(b[i] and c, a[i]) for i in r)",
        ),
        ("return any(a[i] for i in r if b[i])", "return any(b[i] and a[i] for i in r)"),
        (
            "return sum(a[i, j] for i in r for j in b)",
            "return sum(sum(a[i, j] for j in b) for i in r)",
        ),
        ("pass\nprint(a)\nreturn a  # now", "'''text'''\nreturn a"),
        ("if a:\n  pass\nelse:\n  b = 1", "if a:\n  print(1)\nelse:\n  b = 1"),
        ("requires(a, b)\nensures(b, c)", "requires(a, b)\nensures(b)\nensures(c)"),
        ("requires(a)\na = b\nensures(c)", "requires(a)\nensures(c)\na = b"),
    ],
)
def test_two_ways_to_write_the_same(one, other):
    assert same(one, other)


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("return a - b - c", "return a - (b - c)"),
        ("return a and (b or c)", "return a and b or c"),
        ("return (a < b) < c", "return a < b < c"),
        ("return (a == b) == c", "return a == (b == c)"),
        ("return -a ** 2", "return (-a) ** 2"),
        ("return not a == b", "return (not a) == b"),
        ("a = b\nb = a", "b = a\na = b"),
        ("return sum(a for i in r)", "return any(a for i in r)"),
        ("return all(a[i, j] for i in r for j in b)", "return all(a[i, j] for j in b for i in r)"),
        ("return sum(a[i] for i in r if b)", "return sum(a[i] for i in r)"),
        ("return range(1, a)", "return range(a)"),
        ("return 0.1", "return 0.10000000000000001"),
        ("if a:\n  b = 1\nc = 1", "if a:\n  b = 1\n  c = 1"),
        ("requires(a)", "ensures(a)"),
        ("ensures(a, when=b)", "ensures(a)"),
        ("ensures(assume(a))", "ensures(a)"),
        ("for i in r:\n  a = i", "for i in range(r):\n  a = i"),
    ],
)
def test_what_is_not_the_same(one, other):
    assert not same(one, other)


def test_the_first_difference_is_named():
    def f(x):
        y = x + tenth
        return above(y) < count < 9

    of = Function(f)
    written = "def f(x):\n    y = x + 0.1\n    return 2 * y + 7 < 7 and 7 < {}\n"
    compare(of, written.format(9))
    with pytest.raises(LanguageError, match="reads '7 < 9' here and would write '7 < 8'") as error:
        compare(of, written.format(8))
    assert error.value.place.line == f.__code__.co_firstlineno + 2
    with pytest.raises(LanguageError, match="would write 'nothing'|and would write nothing|reads"):
        compare(of, "def f(x):\n    return 2 * y + 7 < 7 and 7 < 9\n")
    helped = "def above(x):\n    return 2 * x + 7\n\n" + written.format(9).replace(
        "2 * y + 7", "above(y)"
    )
    compare(of, helped)


def test_forms():
    whole = Normal().visit(ast.parse("any(f(C) == s and C[0] < 3 for C in r)", mode="eval").body)
    found = matches("any(f(_C) == _s and _rest for _C in _r)", whole)
    assert {k: ast.unparse(v) for k, v in found.items()} == {
        "_C": "C",
        "_s": "s",
        "_rest": "C[0] < 3",
        "_r": "r",
    }
    assert matches("any(f(_C) == _s and _rest for _s in _r)", whole) is None
    assert python_text.line(filled("a + _x * 2", {"_x": ast.parse("b + c").body[0].value})) == (
        "a + (b + c) * 2"
    )


# ---------------------------------------------------------------- the text of a function


def expression(r: random.Random, depth: int) -> str:
    """A random expression, with all parentheses."""
    if not depth or r.random() < 0.15:
        return r.choice(["a", "b.c", "d[1]", "12", "0.5", "'x'", "f(a, k=b)", "g()"])
    x, y, z = (expression(r, depth - 1) for _ in range(3))
    return r.choice(
        [
            *(
                f"({x} {o} {y})"
                for o in [
                    "+",
                    "-",
                    "*",
                    "/",
                    "//",
                    "%",
                    "@",
                    "**",
                    "<<",
                    ">>",
                    "&",
                    "|",
                    "^",
                    "and",
                    "or",
                    "<",
                    "<=",
                    "==",
                    "in",
                    "is",
                ]
            ),
            *(f"({x} {o} {y} {o} {z})" for o in ("and", "or", "<", "==")),
            *(f"(-{x})", f"(not {x})", f"({x}, {y})", f"[{x}, {y}]", f"{{{x}, {y}}}", f"({x},)"),
            *(f"{{{x}: {y}}}", f"f({x}, k={y})", f"({x})[{y}]", f"({x})[{y}, {z}]", f"({x}).e"),
            f"sum({x} for i in {y} if {z})",
            f"[{x} for i, j in {y} for k in {z}]",
        ]
    )


@pytest.mark.parametrize("seed", range(20))
def test_what_is_written_has_the_same_tree(seed):
    """Every expression, in one line and in several: no parenthesis is missing."""
    r = random.Random(seed)
    for _ in range(60):
        value = ast.parse(expression(r, r.randint(1, 5)), mode="eval").body
        assert ast.dump(ast.parse(python_text.line(value), mode="eval").body) == ast.dump(value)
        body = [ast.Assign([python_text.raw("x")], value), ast.Expr(value), ast.Return(value)]
        body.append(ast.For(python_text.raw("i"), value, [ast.Pass()], []))
        cases = [
            ast.match_case(ast.MatchValue(ast.Constant(0)), None, [ast.Pass()]),
            ast.match_case(ast.MatchAs(), None, [ast.Expr(value)]),
        ]
        body.append(ast.Match(value, cases))
        body.append(ast.If(value, [ast.While(value, [], [])], [ast.If(value, [], [ast.Pass()])]))
        text = python_text.function("word", "f", [("a", "int"), ("b", "")], body, 'It\'s\n"this".')
        (read,) = ast.parse(text).body
        found = [*(read.body[k].value for k in (1, 2, 3)), read.body[4].iter, read.body[6].test]
        found += [read.body[6].body[0].test, read.body[6].orelse[0].test]
        found += [read.body[5].subject, read.body[5].cases[1].body[0].value]
        if isinstance(value, ast.BinOp) and ast.dump(value.left) == ast.dump(ast.Name("x")):
            del found[0]  # x += y
        assert {*map(ast.dump, found)} == {ast.dump(value)}
        assert ast.get_docstring(read) == 'It\'s\n"this".'


def test_long_lines_are_broken():
    value = ast.parse(" and ".join(f"first[{i}] == second[{i}]" for i in range(6)), mode="eval")
    text = python_text.function("word", "f", [("a", "")], [ast.Return(value.body)])
    assert (
        text
        == """@word
def f(a):
    return (
        first[0] == second[0]
        and first[1] == second[1]
        and first[2] == second[2]
        and first[3] == second[3]
        and first[4] == second[4]
        and first[5] == second[5]
    )
"""
    )


def test_long_sums_are_broken():
    """At the signs, as ruff does it. A product in a sum stays together, if it is short enough."""
    parts = [f"first_number[{i}] * second_number[{i}]" for i in range(4)]
    value = ast.parse(f"{parts[0]} + {parts[1]} - ({parts[2]} + {parts[3]})", mode="eval").body
    text = python_text.function("", "f", [("first_number", "")], [ast.Return(value)])
    assert (
        text
        == """def f(first_number):
    return (
        first_number[0] * second_number[0]
        + first_number[1] * second_number[1]
        - (first_number[2] * second_number[2] + first_number[3] * second_number[3])
    )
"""
    )


def test_long_comparisons_are_broken():
    """One line for each side."""
    text = "ensures(10 * p**2 * (1 - p) ** 3 <= P(first(q) != (-1) ** c[0] or last(q) != (-1) ** c[1]) <= 10 * p**2)"
    value = ast.parse(text, mode="eval").body
    assert (
        python_text.function("", "f", [("p", "")], [ast.Expr(value)])
        == """def f(p):
    ensures(
        10 * p**2 * (1 - p) ** 3
        <= P(first(q) != (-1) ** c[0] or last(q) != (-1) ** c[1])
        <= 10 * p**2
    )
"""
    )


def test_a_function_without_statements():
    assert python_text.function("word", "f", [], []) == "@word\ndef f():\n    pass\n"
    assert python_text.function("", "f", [], [], "Only this.").endswith('"""Only this."""\n')


def test_a_function_that_names_itself():
    """Its name is that of the function in the outer scope, or of nothing if the language has recursion."""
    of = Function(endless)
    assert of.meaning(of.result.func) is endless
    of.recursive = True
    assert of.meaning(of.result.func) is ...


def test_a_text_that_is_run():
    """Functions in it can be read, also later, and errors have the line."""
    names = {}
    run("def f(x, y):\n    return x + y\n", "page", names)
    run("def g(x, y):\n    return f(x, y) + (y @ x)\n", "page", names)
    assert reads(names["f"]) == "(x + y)"
    with pytest.raises(LanguageError, match=r"<page \d+>, line 2: 'y @ x' is not in the language"):
        reads(names["g"])


def test_places_can_be_copied():
    place = PythonPlace(3, "/home/me/codes.py", 4)
    for same in (copy.deepcopy(place), pickle.loads(pickle.dumps(place))):
        assert (same, same.file, str(same)) == ((3, 4), "codes.py", "codes.py, line 3")
