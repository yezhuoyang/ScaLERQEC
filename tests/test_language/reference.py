"""The Clifford layer, read by Lark from `clifford.lark`: a second parser to compare with."""

import re
from functools import cache
from pathlib import Path

import pytest
import stim

import scalerqec.language
from scalerqec.language import clifford as c

lark = pytest.importorskip("lark")
GRAMMAR = Path(scalerqec.language.__file__).parent / "clifford.lark"


@cache
def parser():
    text = GRAMMAR.read_text(encoding="utf-8")
    short = dict(re.findall(r"(?m)^//   (_[A-Z]+_) *= (\S+(?: \S+)*?)(?:   .*)?$", text))
    assert short.keys() == {"_ARG_", "_SPLICE_", "_NAME_", "_INDEX_"}
    for name in ("_ARG_", "_INDEX_"):
        short[name] = short[name].replace("_SPLICE_", f"(?:{short['_SPLICE_']})")
    for name, meaning in short.items():
        text = text.replace(name, f"(?:{meaning})")
    return lark.Lark(text, start="program", parser="lalr")


def read(text):
    """The tree, or None if the grammar refuses the text."""
    try:
        return Build().transform(parser().parse(text.rstrip("\r\n") + "\n"))
    except lark.exceptions.UnexpectedInput:
        return None


def splice(text):
    inside = text[1:]
    return c.Splice(inside[1:-1].strip() if inside[0] == "(" else inside)


def named(text):
    name, bracket, index = str(text).partition("[")
    if not bracket:
        return name
    index = index[:-1]
    return f"{name}[{splice(index) if index[0] == '$' else int(index)}]"


def target(text):
    if text == "*":
        return c.Star()
    if found := re.fullmatch(r"rec\[-(\d+)\]", text):
        return c.Record(int(found[1]))
    if found := re.fullmatch(r"sweep\[(\d+)\]", text):
        return c.Sweep(int(found[1]))
    found = re.fullmatch(r"(!?)([XYZxyz]?)(\d+|\$.*)", text)
    if not found:
        return c.Variable(named(text))
    number = splice(found[3]) if found[3][0] == "$" else int(found[3])
    return c.Qubit(number, found[2].upper(), bool(found[1]))


def head(text):
    name, tag, arguments = re.fullmatch(r"(\w+)(?:\[(.*?)\])?(?:\((.*)\))?", text).groups()
    values, depth, part = [], 0, ""
    for sign in (arguments or "") + ",":
        depth += (sign == "(") - (sign == ")")
        if sign == "," and depth == 0:
            values.append(part.strip())
            part = ""
        else:
            part += sign
    values = [splice(v) if v[:1] == "$" else float(v or 0) for v in values]
    try:
        name = stim.gate_data(name).name
    except IndexError:
        name = name.upper()
    return name, tag or "", tuple(values) if arguments is not None else ()


class Build(lark.Transformer):
    def program(self, lines):
        return c.Program(tuple(x for x in lines if x is not None))

    def operation(self, parts):
        results = parts.pop(0) if isinstance(parts[0], tuple) else ()
        name, tag, arguments = head(str(parts[0]))
        return c.Operation(name, tuple(target(str(t)) for t in parts[1:]), arguments, tag, results)

    def names(self, parts):
        return tuple(map(named, parts))

    def block(self, lines):
        return [tuple(lines)]  # a list: not to be taken for a line

    def repeat(self, parts):
        return c.Repeat(parts[1], tuple(parts[2:]), str(parts[0])[7:-1])

    def for_(self, parts):
        return c.For(str(parts[0]), str(parts[1]).strip(), tuple(parts[2:]))

    def if_(self, parts):
        last = parts.pop()[0] if len(parts) % 2 else None
        pairs = zip(parts[::2], parts[1::2])
        return c.If(tuple((condition, body) for condition, (body,) in pairs), last)

    def while_(self, parts):
        condition, most, *body = parts
        then = str(body.pop(0)) if body and isinstance(body[0], lark.Token) else "FAIL"
        return c.While(condition, most, tuple(body), " ".join(then.split()))

    def stop(self, parts):
        return c.Stop(str(parts[0]), parts[1])

    def let(self, parts):
        return c.Let(named(parts[0]), parts[1])

    def decode(self, parts):
        results, *bits = parts
        given = isinstance(bits[0], lark.Token) and bits[0].type == "DECODER"
        decoder = str(bits.pop(0))[1:-1] if given else ""
        return c.Decode(results, tuple(target(str(t)) for t in bits), decoder)

    def call(self, parts):
        return c.Call(parts[0], str(parts[1]), tuple(parts[2:]))

    def count(self, parts):
        return c.Count(str(parts[0]))

    def syndrome(self, parts):
        return c.Syndrome(tuple(target(str(t)) for t in parts))

    def any(self, parts):
        return c.Combined("|", tuple(parts))

    def all(self, parts):
        return c.Combined("&", tuple(parts))

    def parity(self, parts):
        return c.Combined("^", tuple(parts))

    def not_(self, parts):
        return c.Not(parts[0])

    def RECORD(self, token):
        return target(str(token))

    def NAME(self, token):
        return c.Variable(named(token))

    def SPLICE(self, token):
        return splice(str(token))

    def BIT(self, token):
        return c.Bit(int(token))

    def INT(self, token):
        return int(token)
