"""Writes Python functions, in the style of ruff and with lines that are not too long."""

from __future__ import annotations

import ast
import json
import re
import textwrap
from collections.abc import Iterable, Iterator, Sequence

from .python import SPELLED, Keywords

WIDE = 88
"""How long a line can be that `function` writes."""

_BINDS: dict[type, int] = {
    ast.Or: 3,
    ast.And: 4,
    ast.Not: 5,
    ast.Compare: 6,
    ast.BitOr: 7,
    ast.BitXor: 8,
    ast.BitAnd: 9,
    ast.LShift: 10,
    ast.RShift: 10,
    ast.Add: 11,
    ast.Sub: 11,
    ast.Mult: 12,
    ast.Div: 12,
    ast.FloorDiv: 12,
    ast.Mod: 12,
    ast.MatMult: 12,
    ast.USub: 13,
    ast.Pow: 14,
}
"""How strongly the operations of Python bind."""
_OPERATORS: dict[type, str] = {
    ast.BitOr: "|",
    ast.BitXor: "^",
    ast.BitAnd: "&",
    ast.LShift: "<<",
    ast.RShift: ">>",
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.MatMult: "@",
    ast.Pow: "**",
}


def raw(text: str) -> ast.expr:
    """An expression that is written as this text, such as ``0xffffffff`` or ``0.10``."""
    return ast.Name(text, ast.Load())


def call(name: str, *values: ast.expr, **named: ast.expr) -> ast.Call:
    """``name(value, key=value)``."""
    return ast.Call(raw(name), [*values], [ast.keyword(k, v) for k, v in named.items()])


def line(node: ast.expr) -> str:
    """An expression in one line, in the style of ruff."""
    return _text(node, 0)


def _text(node: ast.expr, level: int) -> str:
    """An expression, in parentheses if it does not bind so strongly."""
    own, text = 20, ""
    if isinstance(node, ast.Name):
        text = node.id
    elif isinstance(node, ast.Constant):
        text = json.dumps(node.value) if isinstance(node.value, str) else repr(node.value)
        own = 18 if type(node.value) is int else own  # 12.e is no attribute of 12
    elif isinstance(node, ast.Attribute):
        text = f"{_text(node.value, 19)}.{node.attr}"
    elif isinstance(node, ast.Subscript):
        text = f"{_text(node.value, 19)}[{_bare(node.slice)}]"
    elif isinstance(node, ast.Call):
        named = [f"{k.arg}={line(k.value)}" for k in node.keywords]
        if len(node.args) == 1 and not named and isinstance(node.args[0], ast.GeneratorExp):
            text = f"{_text(node.func, 19)}{line(node.args[0])}"
        else:
            text = f"{_text(node.func, 19)}({', '.join([*map(line, node.args), *named])})"
    elif isinstance(node, ast.BoolOp):
        own = _BINDS[type(node.op)]
        sign = " and " if isinstance(node.op, ast.And) else " or "
        text = sign.join(_text(v, own + 1) for v in node.values)
    elif isinstance(node, ast.UnaryOp):
        own = _BINDS[type(node.op)]
        text = f"{'not ' if isinstance(node.op, ast.Not) else '-'}{_text(node.operand, own)}"
    elif isinstance(node, ast.Compare):
        own = _BINDS[ast.Compare]
        parts = [
            f" {SPELLED[type(op)]} {_text(c, own + 1)}" for op, c in zip(node.ops, node.comparators)
        ]
        text = _text(node.left, own + 1) + "".join(parts)
    elif isinstance(node, ast.BinOp):
        own, power = _BINDS[type(node.op)], isinstance(node.op, ast.Pow)
        left, right = _text(node.left, own + power), _text(node.right, own + (not power))
        near = power and all(re.fullmatch(r"-?[\w.]+", x) for x in (left, right))
        text = f"{left}{'' if near else ' '}{_OPERATORS[type(node.op)]}{'' if near else ' '}{right}"
    elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        text = {ast.Tuple: "({})", ast.List: "[{}]", ast.Set: "{{{}}}"}[type(node)].format(
            _many(node.elts) if isinstance(node, ast.Tuple) else ", ".join(map(line, node.elts))
        )
    elif isinstance(node, ast.Dict):
        text = (
            "{"
            + ", ".join(f"{line(k)}: {line(v)}" for k, v in zip(node.keys, node.values) if k)
            + "}"
        )
    elif isinstance(node, (ast.GeneratorExp, ast.ListComp, ast.SetComp)):
        text = " ".join([line(node.elt), *(x for g in node.generators for x in _over(g))])
        around = {ast.GeneratorExp: "()", ast.ListComp: "[]", ast.SetComp: "{}"}[type(node)]
        text = f"{around[0]}{text}{around[1]}"
    elif isinstance(node, ast.Starred):
        text = f"*{_text(node.value, 7)}"
    else:
        raise TypeError(f"{type(node)} cannot be written")
    return text if own >= level else f"({text})"


def _many(parts: Sequence[ast.expr]) -> str:
    """``a, b``, and ``a,`` for one."""
    return ", ".join(map(line, parts)) + "," * (len(parts) == 1)


def _bare(node: ast.expr) -> str:
    """An expression, and a tuple without parentheses."""
    return _many(node.elts) if isinstance(node, ast.Tuple) and node.elts else line(node)


def _over(of: ast.comprehension) -> list[str]:
    """``for x in y`` and ``if z``."""
    to = _bare(of.target)
    return [f"for {to} in {_text(of.iter, 4)}", *(f"if {_text(c, 4)}" for c in of.ifs)]


def function(
    decorator: str,
    name: str,
    parameters: Sequence[tuple[str, str]],
    body: Iterable[ast.stmt],
    doc: str = "",
) -> str:
    """The text of a function. A parameter has a name and a type, or "" for none."""
    allowed = Keywords(back=True)
    inside = [f"{allowed.name(n)}: {t}" if t else allowed.name(n) for n, t in parameters]
    head = f"def {name}({', '.join(inside)}):"
    if len(head) > WIDE:
        head = f"def {name}(\n" + "".join(f"    {p},\n" for p in inside) + "):"
    lines = [f"@{decorator}"] if decorator else []
    lines.append(head)
    if doc:
        said = doc.replace("\\", "\\\\").replace('"""', "'''").split("\n")
        end = '"""' if len(said) == 1 else '\n"""'
        lines.append(textwrap.indent('"""' + "\n".join(said) + end, "    "))
    rows = [text for node in body for text in _statement(allowed.visit(node), "    ")]
    lines += rows or ([] if doc else ["    pass"])
    return "\n".join(lines) + "\n"


def _statement(node: ast.stmt, space: str) -> Iterator[str]:
    """The lines of a statement."""
    deeper = space + "    "
    if isinstance(node, ast.If):
        yield from _lines("if ", node.test, ":", space)
        yield from _inside(node.body, deeper)
        other = node.orelse
        while len(other) == 1 and isinstance(other[0], ast.If):
            yield from _lines("elif ", other[0].test, ":", space)
            yield from _inside(other[0].body, deeper)
            other = other[0].orelse
        if other:
            yield f"{space}else:"
            yield from _inside(other, deeper)
    elif isinstance(node, ast.While):
        yield from _lines("while ", node.test, ":", space)
        yield from _inside(node.body, deeper)
    elif isinstance(node, ast.For):
        yield from _lines(f"for {_bare(node.target)} in ", node.iter, ":", space)
        yield from _inside(node.body, deeper)
    elif isinstance(node, ast.Match):
        yield from _lines("match ", node.subject, ":", space)
        for case in node.cases:
            value = case.pattern.value if isinstance(case.pattern, ast.MatchValue) else raw("_")
            yield f"{deeper}case {line(value)}:"
            yield from _inside(case.body, deeper + "    ")
    elif isinstance(node, ast.With):
        yield f"{space}with {', '.join(line(i.context_expr) for i in node.items)}:"
        yield from _inside(node.body, deeper)
    elif isinstance(node, ast.Assign):
        to, sign, value = _bare(node.targets[0]), "=", node.value
        if (
            isinstance(value, ast.BinOp)
            and not isinstance(value.op, ast.Pow)
            and line(value.left) == to
        ):
            sign, value = f"{_OPERATORS[type(value.op)]}=", value.right
        yield from _lines(f"{to} {sign} ", value, "", space)
    elif isinstance(node, ast.Return) and node.value is not None:
        yield from _lines("return ", node.value, "", space)
    elif isinstance(node, ast.Expr):
        yield from _lines("", node.value, "", space)
    else:
        assert isinstance(node, ast.Pass)
        yield f"{space}pass"


def _inside(body: Sequence[ast.stmt], space: str) -> Iterator[str]:
    for node in body or [ast.Pass()]:
        yield from _statement(node, space)


def _lines(before: str, of: ast.expr, after: str, space: str) -> Iterator[str]:
    text = "\n".join(_broken(of, len(space) + len(before) + len(after), len(space)))
    if before.startswith(("return", "for")) or before.endswith("= "):
        text = text if "\n" in text else _bare(of)
    first, *more = (before + text + after).split("\n")
    yield space + first
    yield from (space + x for x in more)


def _broken(of: ast.expr, used: int, space: int, open_: bool = False) -> list[str]:
    """An expression in one line, or in several if it is too long.

    Args:
        of: The expression.
        used: How much of the line is taken.
        space: The space before the line.
        open_: Whether there are parentheses around it.
    """
    text = line(of)
    if used + len(text) <= WIDE:
        return [text]

    def rows(parts: Sequence[ast.AST], end: str = ",") -> list[str]:
        out, several = [], len(parts) > 1 or isinstance(of, ast.Tuple)
        for p in parts:
            name = f"{p.arg}=" if isinstance(p, ast.keyword) else ""
            value = p.value if isinstance(p, ast.keyword) else p
            assert isinstance(value, ast.expr)
            inner = _broken(value, space + 5 + len(name), space + 4, open_=not name)
            inner[0] = name + inner[0]
            inner[-1] += end * several
            out += [f"    {x}" for x in inner]
        return out

    if isinstance(of, ast.Call):
        if len(of.args) == 1 and not of.keywords and isinstance(g := of.args[0], ast.GeneratorExp):
            inside = text[len(line(of.func)) + 1 : -1]
            if space + 4 + len(inside) <= WIDE:
                return [f"{line(of.func)}(", f"    {inside}", ")"]
            return [f"{line(of.func)}(", *(f"    {x}" for x in _comprehension(g, space)), ")"]
        if of.args or of.keywords:
            return [f"{line(of.func)}(", *rows([*of.args, *of.keywords]), ")"]
    if isinstance(of, (ast.Tuple, ast.List, ast.Set)) and of.elts:
        around = {ast.Tuple: "()", ast.List: "[]", ast.Set: "{}"}[type(of)]
        return [around[0], *rows(of.elts), around[1]]
    if isinstance(of, ast.ListComp):
        whole = [text[1:-1]] if space + 2 + len(text) <= WIDE else _comprehension(of, space)
        return ["[", *(f"    {x}" for x in whole), "]"]
    if isinstance(of, ast.Dict):
        out = ["{"]
        for k, v in zip(of.keys, of.values):
            assert k is not None
            key = line(k)
            inner = _broken(v, space + 7 + len(key), space + 4)
            inner[0] = f"{key}: {inner[0]}"
            inner[-1] += ","
            out += [f"    {x}" for x in inner]
        return [*out, "}"]
    if isinstance(of, ast.BoolOp):
        sign, out = "and " if isinstance(of.op, ast.And) else "or ", []
        for p in of.values:
            signs = 2 * isinstance(p, ast.BoolOp)
            own = _broken(p, space + 8 + signs, space + 4)
            own = [_text(p, 5)] if len(own) == 1 else own
            out += [(sign if out else "") + own[0], *own[1:]]
        return out if open_ else ["(", *(f"    {x}" for x in out), ")"]
    if isinstance(of, ast.BinOp) and not isinstance(of.op, ast.Pow):
        out, level = list[str](), _BINDS[type(of.op)]
        lists = [p for _, p in _row(of, level) if isinstance(p, (ast.List, ast.ListComp))]
        if len(lists) == 2 and isinstance(of.op, ast.Add) and [of.left, of.right] == lists:
            first, second = (_broken(p, WIDE, space) for p in lists)
            return [*first[:-1], f"{first[-1]} + {second[0]}", *second[1:]]
        for op, p in _row(of, level):
            before = f"{_OPERATORS[type(op)]} " if op else ""
            close = _binds(p) <= level - (not op)
            rows_ = [f"({line(p)})"] if close else _broken(p, space + 4 + len(before), space + 4)
            out += [before + rows_[0], *rows_[1:]]
        return out if open_ else ["(", *(f"    {x}" for x in out), ")"]
    if isinstance(of, ast.Compare):
        out = [_text(of.left, _BINDS[ast.Compare] + 1)]
        for sign_of, p in zip(of.ops, of.comparators):
            sign, rows_ = SPELLED[type(sign_of)], [_text(p, _BINDS[ast.Compare] + 1)]
            if _binds(p) > _BINDS[ast.Compare]:
                rows_ = _broken(p, space + 5 + len(sign), space + 4, open_=True)
            out += [f"{sign} {rows_[0]}", *rows_[1:]]
        return out if open_ else ["(", *(f"    {x}" for x in out), ")"]
    return [text]


def _binds(of: ast.expr) -> int:
    """How strongly an expression binds, as far as parentheses in a sum or a product need it."""
    if isinstance(of, (ast.BinOp, ast.UnaryOp, ast.BoolOp)):
        return _BINDS[type(of.op)]
    return _BINDS[ast.Compare] if isinstance(of, ast.Compare) else 20


def _row(of: ast.expr, level: int) -> Iterator[tuple[ast.operator | None, ast.expr]]:
    """The parts of ``a + b - c``, each with the sign before it."""
    if isinstance(of, ast.BinOp) and _BINDS[type(of.op)] == level:
        yield from _row(of.left, level)
        yield of.op, of.right
    else:
        yield None, of


def _comprehension(of: ast.GeneratorExp | ast.ListComp, space: int) -> list[str]:
    """``value``, ``for x in y`` and ``if z``, each with its own line."""
    out = _broken(of.elt, space + 4, space + 4, open_=True)
    return [*out, *(x for g in of.generators for x in _over(g))]


__all__ = ["call", "function", "line", "raw"]
