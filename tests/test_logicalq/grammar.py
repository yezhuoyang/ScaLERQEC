"""LogicalQ, read by Lark from `logicalq.lark`: a second parser to compare with."""

from functools import cache
from pathlib import Path
from types import SimpleNamespace

import pytest

import scalerqec.logicalq
from scalerqec.language import expressions, reader
from scalerqec.logicalq import _matrices, _syntax

s = SimpleNamespace(**{**vars(reader), **vars(expressions), **vars(_matrices), **vars(_syntax)})

lark = pytest.importorskip("lark")
GRAMMAR = Path(scalerqec.logicalq.__file__).parent / "logicalq.lark"


@cache
def parser(**options):
    text, end = GRAMMAR.read_text(encoding="utf-8").split("//   _END_ = ")
    text = text.replace("_END_", end.strip())
    return lark.Lark(text, start="file", parser="earley", lexer="basic", **options)


def read(text):
    """The tree, or None if the grammar refuses the text."""
    try:
        return Build().transform(parser().parse(text))
    except (lark.exceptions.UnexpectedInput, lark.exceptions.VisitError):
        return None


def sign(token):
    return s.ASCII.get(str(token), str(token))


def number(token):
    """The number of a subscript or a superscript."""
    return s.Number(int(token.translate(s.SUBSCRIPTS).translate(s.SUPERSCRIPTS)))


def chain(of):
    return lambda self, parts: s.Binary(of, tuple(parts))


def make(kind):
    return lambda self, parts: kind(*parts)


class Build(lark.Transformer):
    def __default__(self, rule, parts, meta):
        return tuple(parts)

    # Expressions

    def index(self, parts):
        (of,) = parts
        return number(of) if isinstance(of, lark.Token) else of

    def name(self, parts):
        name = s.Name(sign(parts[0]))
        return s.Index(name, parts[1]) if parts[1:] else name

    target = name

    def number(self, parts):
        return s.Number(int(parts[0]))

    def power(self, parts):
        base, exponent = parts
        exponent = number(exponent) if isinstance(exponent, lark.Token) else exponent
        return s.Binary("^", (base, exponent))

    def unary(self, parts):
        return s.Unary(sign(parts[0]), parts[1])

    def binary(self, parts):
        found, before = parts[0], ""
        for own, right in zip(map(sign, parts[1::2]), parts[2::2]):
            left = found.parts if own == before else (found,)
            found, before = s.Binary(own, (*left, right)), own
        return found

    or_, and_, xor = map(chain, "∨∧⊕")
    equal, different, at_most, at_least = map(chain, "=≠≤≥")
    twice = chain("·")
    apply, prod = make(s.Apply), make(s.Product)

    def range(self, parts):
        return s.Range(str(parts[0]), *parts[1:])

    # Steps

    def bind(self, parts):
        *names, value = parts
        return s.Bind(tuple(names), sign(value) if isinstance(value, lark.Token) else value)

    def if_(self, parts):
        condition, (yes,), *no = parts
        last = no[0] if no else ((),)
        return s.If(condition, yes, (last,) if isinstance(last, s.If) else last[0])

    def for_(self, parts):
        return s.For(parts[0], parts[1][0])

    def match(self, parts):
        name, _, zero, again, _, _, more = parts
        assert name == again
        return s.Match(str(name), zero, more)

    def return_(self, parts):
        return s.Return(tuple(s.Name(str(p)) for p in parts))

    def stop(self, parts):
        return s.Stop(str(parts[0]))

    do = make(s.Do)

    # Programs and codes

    def type(self, parts):
        name, *more = parts
        arguments = more.pop(0) if more and isinstance(more[0], tuple) else ()
        size = more[0] if more else None
        size = number(size) if isinstance(size, lark.Token) else size
        return s.Type(sign(name), size, arguments)

    def typed(self, parts):
        *names, type_ = parts
        return s.Typed(tuple(map(str, names)), type_)

    def results(self, parts):
        return tuple(s.Typed((), t) if isinstance(t, s.Type) else t for t in parts)

    flow = make(s.Flow)

    def program(self, parts):
        name, *more, steps = parts
        flows = [p for p in more if isinstance(p, s.Flow)]
        *given, results = more[: len(more) - len(flows)]
        given = tuple(t for row in given for t in row)
        return s.Def(str(name), given, results, tuple(flows), steps)

    def each(self, parts):
        of, *over = parts
        return s.Each(of, tuple(over))

    single = each

    # Matrices

    def letter(self, parts):
        return s.Rows(str(parts[0]), parts[1])

    def rows(self, parts):
        assert [p.letter for p in parts] in (["X"], ["Z"], ["X", "Z"])
        return tuple(parts)

    def where(self, parts):
        return s.Where(str(parts[0]), parts[1])

    def plus(self, parts):
        return s.Plus(tuple(parts[::2]))

    def generators(self, parts):
        sizes = [p for p in parts if isinstance(p, s.Node)]
        names = [str(p) for p in parts if isinstance(p, lark.Token) and p.type == "NAME"]
        return s.Generators(tuple(names), tuple(sizes))

    def cyclic(self, parts):
        (size,) = parts
        return size

    def kron(self, parts):
        return s.Kron(tuple(parts))

    def times(self, parts):
        return s.Times(tuple(parts[::2]))

    def turned(self, parts):
        return s.Turned(parts[0])

    def raised(self, parts):
        of, n = parts
        if n == s.Name("T"):
            return s.Turned(of)
        if isinstance(n, lark.Token):
            n = s.Number(int(n.translate(s.SUPERSCRIPTS)))
        return s.Power(of, n)

    def named_matrix(self, parts):
        (of,) = parts
        return s.Name(str(of)) if isinstance(of, lark.Token) else of

    def one(self, parts):
        return s.One(parts[1] if parts[1:] else None)

    def bits(self, parts):
        assert not set("".join(parts)) - {"0", "1"}
        return s.Bits(tuple(map(str, parts)))

    def beside(self, parts):
        return s.Beside(tuple(parts))

    def x(self, parts):
        return {"x": parts[1]}

    def z(self, parts):
        return {"z": parts[1]}

    def end(self, parts):
        return sign(parts[0])

    sign = end

    def size(self, parts):
        n, k, *last = parts
        return s.Size(n, k, *last[::-1])

    def promise(self, parts):
        assumed = parts[0] == "assume"
        name, *more = parts[assumed:]
        of = s.Name(str(name))
        signs = s.PROMISES[of.text]
        assert more[0] in tuple(signs) if signs else not more
        return s.Promise(s.Binary(more[0], (of, more[1])) if more else of, assumed)

    def code(self, parts):
        names = [p for p in parts if isinstance(p, s.Where | s.Generators)]
        name, *more, checks = parts[: len(parts) - len(names)]
        given = [p for p in more if isinstance(p, tuple)]
        size, *claims = more[len(given) :]
        logical = [c for c in claims if isinstance(c, dict)]
        rows = {key: row for c in logical for key, row in c.items()}
        assert len(rows) == len(logical) in (0, 2)
        promises = tuple(c for c in claims if isinstance(c, s.Promise))
        given = tuple(t for row in given for t in row)
        return s.CodeDef(
            str(name), given, s.Claims(size, promises=promises, **rows), checks, tuple(names)
        )
