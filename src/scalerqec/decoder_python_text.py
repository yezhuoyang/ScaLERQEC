"""Writes the tree of a decoder as a Python function, see :mod:`scalerqec.decoder_python`."""

from __future__ import annotations

import ast
from collections.abc import Iterable

from . import decoder_tree as t
from .corrects import Corrects
from .language.python_back import filled
from .language.python_text import call, function, raw
from .promises import Promise

_SOME = "answer is None or any(boundary(_C) == _s and answer == L(_C){} for _C in Errors)"
_LEAST = " and all(weight(_C) <= weight(_T){} for _T in Errors if boundary(_T) == _s)"
FORMS = {
    "explains": _SOME.format(""),
    "lightest": _SOME.format(_LEAST.format("")),
    "within": _SOME.format(_LEAST.format(" + _k")),
    "fewest": _SOME.format(" and all(size(_C) <= size(_T) for _T in Errors if boundary(_T) == _s)"),
    "first": _SOME.format(
        " and all(size(_C) < size(_T) or size(_C) == size(_T) and comes_before(_C, _T) "
        "for _T in Errors if boundary(_T) == _s)"
    ),
    "lowest": _SOME.format(
        " and all(any(_g.weight[_e] <= _g.weight[_i] for _i in _T) "
        "for _T in Errors if boundary(_T) == _s for _e in _C)"
    ),
    "likeliest": "answer is None or all(P(boundary(_T) == _s and L(_T) == _o for _T in Errors) <= "
    "P(boundary(_T) == _s and L(_T) == answer for _T in Errors) + _k / 2**30 for _o in N)",
}
"""The promises for every syndrome."""
_PLAIN = {
    "+": ast.Add,
    "−": ast.Sub,
    "·": ast.Mult,
    "&": ast.BitAnd,
    "|": ast.BitOr,
    "⊕": ast.BitXor,
    "^": ast.Pow,
    "<<": ast.LShift,
    ">>": ast.RShift,
}
_COMPARED = {"<": ast.Lt, "≤": ast.LtE, ">": ast.Gt, "≥": ast.GtE, "=": ast.Eq, "≠": ast.NotEq}
_NAMES = {"∀": "all", "∃": "any", "Σ": "sum", "⊕": "xor"}


def _and(parts: Iterable[ast.expr]) -> ast.expr:
    first, *others = parts
    return ast.BoolOp(ast.And(), [first, *others]) if others else first


def expression(e: t.Value) -> ast.expr:
    """A value or a formula in Python."""
    if isinstance(e, (t.Number, t.Name)):
        return raw(str(e).upper().replace("X", "x") if isinstance(e, t.Number) else str(e))
    if isinstance(e, t.Item):
        at = expression(e.at)
        if e.row is not None:
            at = ast.Tuple([expression(e.row), at], ast.Load())
        return ast.Subscript(raw(e.of), at, ast.Load())
    if isinstance(e, t.Field):
        whole = ast.Attribute(raw(e.graph), e.what, ast.Load())
        return whole if e.at is None else ast.Subscript(whole, expression(e.at), ast.Load())
    if isinstance(e, t.Power):
        return ast.BinOp(expression(e.of), ast.Pow(), raw(str(e.to)))
    if isinstance(e, t.Not):
        return ast.UnaryOp(ast.Not(), expression(e.of))
    if isinstance(e, t.Old):
        return call("old", expression(e.of))
    if isinstance(e, t.Length):
        return call("size", expression(e.of))
    if isinstance(e, t.Flipped):
        return call("boundary", expression(e.of))
    if isinstance(e, t.Weight):
        return call("weight", expression(e.of))
    if isinstance(e, t.Braces):
        return ast.Set([*map(expression, e.of)]) if e.of else call("set")
    if isinstance(e, t.Big):
        of, ifs = e.of, list[ast.expr]()
        if e.sign == "∀" and isinstance(of, t.Binary) and of.sign == "→":
            ifs = [expression(of.left)]
            of = of.right
        over = ast.comprehension(raw(e.over.name), _range(e.over), ifs, 0)
        return call(_NAMES[e.sign], ast.GeneratorExp(expression(of), [over]))
    assert isinstance(e, t.Binary)
    left, right, sign = expression(e.left), expression(e.right), e.sign
    if sign in ("→", "min"):
        return call("implies" if sign == "→" else sign, left, right)
    if sign in "∧∨":
        op = ast.And() if sign == "∧" else ast.Or()
        first = (
            left.values if isinstance(left, ast.BoolOp) and type(left.op) is type(op) else [left]
        )
        return ast.BoolOp(op, [*first, right])
    if sign.endswith("±"):
        left, sign = call("signed", left), sign[:-1]
        right = right if sign == ">>" else call("signed", right)
    if sign in _PLAIN:
        return ast.BinOp(left, _PLAIN[sign](), right)
    return ast.Compare(left, [_COMPARED[sign]()], [right])


def _range(over: t.Range) -> ast.expr:
    if isinstance(over, t.Among):
        return expression(over.of)
    first = [] if over.first == t.Number(0) else [expression(over.first)]
    return call("range", *first, expression(over.end))


class _Writer:
    """Writes the statements of a decoder or of a part."""

    def __init__(self) -> None:
        self.ghosts: set[str] = set()

    def block(self, steps: t.Steps) -> list[ast.stmt]:
        """Statements."""
        return [self.step(s) for s in steps] or [ast.Pass()]

    def step(self, s: t.Step) -> ast.stmt:
        """One statement."""
        if isinstance(s, t.Array):
            of = s.size
            rows = [of.left, of.right] if isinstance(of, t.Binary) and of.sign == "×" else [of]
            made: ast.expr = call(s.kind, *map(expression, rows))
            return ast.Assign([raw(s.name)], self.hidden(made, s.name) if s.ghost else made)
        if isinstance(s, t.Assign):
            value = _call(s.value) if isinstance(s.value, t.Call) else expression(s.value)
            if s.ghost and isinstance(s.to, t.Name):
                value = self.hidden(value, s.to.text)
            return ast.Assign([expression(s.to)], value)
        if isinstance(s, t.Call):
            return ast.Expr(_call(s))
        if isinstance(s, t.Require):
            return ast.Expr(call("require", expression(s.condition)))
        if isinstance(s, t.Choice):
            other = self.block(s.other) if s.other else []
            return ast.If(expression(s.condition), self.block(s.then), other)
        head = list[ast.stmt]()
        if s.most is not None:
            head.append(ast.Expr(call("at_most", expression(s.most))))
        head += [ast.Expr(call("invariant", expression(f))) for f in s.invariants]
        inside = [*head, *self.block(s.body)] if s.body or not head else head
        if isinstance(s, t.Repeat):
            return ast.While(expression(s.condition), inside, [])
        return ast.For(raw(s.over.name), _range(s.over), inside, [])

    def hidden(self, value: ast.expr, name: str) -> ast.expr:
        """``ghost(x)`` where a ghost gets its first value."""
        if name in self.ghosts:
            return value
        self.ghosts.add(name)
        return call("ghost", value)


def _call(of: t.Call) -> ast.Call:
    return call(of.name, *map(expression, of.given))


def part_in_python(of: t.Part) -> str:
    """The function with ``@part``."""
    body = [*(_Writer().block(of.body) if of.body else []), ast.Return(expression(of.answer))]
    return function("part", of.name, [(n, "") for n in of.parameters], body)


def in_python(of: t.Program, doc: str = "") -> str:
    """The decoder as a function, and above it the function that says what its promises need of the graph. Without its parts."""
    helper, conditions = "", dict[str, list[ast.expr]]()
    for q in of.promises:
        if not q.errors:
            continue
        each = [*t.parts(q.number)]
        about = Corrects(q, of.graph).about
        first: list[ast.expr] = [
            ast.Compare(raw(of.syndrome), [ast.Eq()], [call("boundary", raw(q.errors))])
        ]
        if len(about) > 1 and tuple(each[-len(about) :]) == tuple(about):
            told = function("", "G", [(of.graph, "")], [ast.Return(_and(map(expression, about)))])
            if helper in ("", told):
                helper, each = told, each[: -len(about)]
                first = [*first, *map(expression, each), call("G", raw(of.graph))]
                each = []
        conditions[str(q)] = [*first, *map(expression, each)]
    alone = len(conditions) == 1 and not any(q.name in FORMS for q in of.promises)
    body: list[ast.stmt] = []
    if alone:
        body.append(ast.Expr(call("requires", *next(iter(conditions.values())))))
    together: list[ast.expr] = []
    for q in of.promises:
        said = _promise(q, of)
        if q.errors and not alone:
            if together:
                body.append(ast.Expr(call("ensures", *together)))
                together = []
            body.append(ast.Expr(call("ensures", said, when=_and(conditions[str(q)]))))
        else:
            together.append(said)
    if together:
        body.append(ast.Expr(call("ensures", *together)))
    body += _Writer().block(of.body) if of.body else []
    sets = dict.fromkeys(q.errors for q in of.promises if q.errors)
    parameters = [
        (of.graph, "Graph2" if of.pairs else "Graph"),
        (of.syndrome, "Syndrome"),
        *((T, "Errors") for T in sets),
    ]
    whole = function(
        "decoder", of.name, parameters, [*body, ast.Return(expression(of.answer))], doc
    )
    return f"{helper}\n\n{whole}" if helper else whole


def _promise(of: Promise, program: t.Program) -> ast.expr:
    """A promise in Python, without its condition."""
    if of.name == "total":
        said: ast.expr = raw("total")
    elif of.name == "steps":
        said = ast.Compare(raw("steps"), [ast.LtE()], [expression(of.number)])
    elif of.name == "answers":
        said = ast.Compare(raw("answer"), [ast.IsNot()], [raw("None")])
    elif of.errors:
        said = ast.Compare(raw("answer"), [ast.Eq()], [call("L", raw(of.errors))])
    else:
        number, _, loud = str(of.number).partition(" ")
        given = {f"_{name}": raw(name) for name in "CTeio"}
        given |= {"_s": raw(program.syndrome), "_g": raw(program.graph)}
        given |= {"P": raw("ℙ"), "N": raw("ℕ")}
        if of.name == "likeliest":
            given["_k"] = expression(of.number)
        else:
            given["_k"] = call("dB", raw(number)) if loud else raw(number)
        said = filled(FORMS[of.name], given)
    return call("assume", said) if of.assumed else said


__all__ = ["FORMS", "expression", "in_python", "part_in_python"]
