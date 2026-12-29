"""LogicalQ, read by Lark from `logicalq.lark`: a second parser to compare with."""

from dataclasses import replace
from fractions import Fraction
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import pytest

import scalerqec.logicalq
from scalerqec.language import expressions, reader
from scalerqec.logicalq import _matrices, _noise_syntax, _syntax

n = _noise_syntax
s = SimpleNamespace(**{**vars(reader), **vars(expressions), **vars(_matrices), **vars(_syntax)})

lark = pytest.importorskip("lark")
GRAMMAR = Path(scalerqec.logicalq.__file__).parent / "logicalq.lark"


@cache
def parser(**options):
    text, end = GRAMMAR.read_text(encoding="utf-8").split("//   _END_ = ")
    text = text.replace("_END_", end.strip())
    return lark.Lark(text, start="file", parser="earley", lexer="basic", postlex=Words(), **options)


class Words:
    """In a noise model, and only there, some words are no names. The same is true for others in the head of a while."""

    always_accept = ()

    def process(self, tokens):
        inside = head = False
        for token in tokens:
            head = token.type == "WHILE" or head and token != "{"
            if head and token in ("max", "then", "go", "on", "discard"):
                token = lark.Token.new_borrow_pos(token.upper(), token, token)
            inside = token.type == "NOISE" or inside and token.type not in ("DEF", "CODE")
            if inside and token.type == "NAME" and token in n.SIGNS:
                token = lark.Token.new_borrow_pos(token.upper(), token, token)
            yield token


def read(text):
    """The tree, or None if the grammar refuses the text."""
    try:
        tree = Build().transform(parser().parse(text))
    except (lark.exceptions.UnexpectedInput, lark.exceptions.VisitError):
        return None
    return None if any(only_noise(d) for d in tree if not isinstance(d, n.NoiseDef)) else tree


def only_noise(part):
    """Whether something stands here that only noise models can have."""
    if isinstance(part, tuple) and not hasattr(part, "_fields"):
        return any(map(only_noise, part))
    if isinstance(part, n.Pair) or isinstance(getattr(part, "value", 0), Fraction):
        return True
    if getattr(part, "sign", "") in s.SETS or getattr(part, "head", "") == s.Name("√"):
        return True
    return hasattr(part, "__dataclass_fields__") and any(map(only_noise, vars(part).values()))


def sign(token):
    return s.ASCII.get(str(token), str(token))


def number(token):
    """The number of a subscript or a superscript."""
    return s.Number(int(token.translate(s.SUBSCRIPTS).translate(s.SUPERSCRIPTS)))


def named(part):
    """In a noise model, T₁ and T1 are one name. It is no entry of a table."""
    if isinstance(part, tuple):
        return tuple(map(named, part))
    if isinstance(part, s.Index) and isinstance(part.at, s.Number) and part.then is None:
        part = s.Name(f"{part.of}{part.at}")
    if isinstance(part, s.Name):
        return s.Name(n.with_subscript(part.text))
    if not hasattr(part, "__dataclass_fields__"):
        return part
    return replace(part, **{k: named(v) for k, v in vars(part).items() if k != "place"})


def chain(of):
    return lambda self, parts: s.Binary(of, tuple(parts))


def make(kind):
    return lambda self, parts: kind(*parts)


class Build(lark.Transformer):
    def __default__(self, rule, parts, meta):
        return tuple(parts)

    # Expressions

    def index(self, parts):
        return [number(p) if isinstance(p, lark.Token) else p for p in parts]

    def name(self, parts):
        name = s.Name(sign(parts[0]))
        return s.Index(name, *parts[1]) if parts[1:] else name

    target = name

    def number(self, parts):
        return s.Number(Fraction(parts[0]) if "." in parts[0] else int(parts[0]))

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
    element, no_element = map(chain, "∈∉")
    twice = chain("·")

    def pair(self, parts):
        return n.Pair(tuple(parts))

    def root(self, parts):
        return s.Apply(s.Name("√"), tuple(parts))

    apply, prod = make(s.Apply), make(s.Product)

    def range(self, parts):
        return s.Range(str(parts[0]), *parts[1:])

    def within(self, parts):
        code, *given, head, arguments = parts
        return s.Within(s.Type(str(code), None, *given), s.Apply(head, arguments))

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

    def while_(self, parts):
        condition, _, most, *then, (body,) = parts
        return s.While(condition, most, body, " ".join(map(str, then[1:])) or "go on")

    def counted(self, parts):
        (of,) = parts
        if not (isinstance(of, s.Binary) and of.sign in "≤="):
            raise ValueError(of)
        return of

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
        signs = (
            more.pop(0)
            if more and isinstance(more[0], str) and not isinstance(more[0], lark.Token)
            else ""
        )
        size = more[0] if more else None
        size, columns = size if isinstance(size, list) else (size, None)
        size = number(size) if isinstance(size, lark.Token) else size
        return s.Type(sign(name), size, arguments, signs, columns)

    def table(self, parts):
        return [parts[0], parts[2]]

    def signs(self, parts):
        return str(parts[0]) if parts else "?"

    def typed(self, parts):
        *names, type_ = parts
        return s.Typed(tuple(map(str, names)), type_)

    def results(self, parts):
        return tuple(s.Typed((), t) if isinstance(t, s.Type) else t for t in parts)

    def flow(self, parts):
        before, after, *over = parts
        return s.Flow(before, after, *over)

    def program(self, parts):
        name, *more, steps = parts
        flows = [p for p in more if isinstance(p, s.Flow)]
        bounds = [p for p in more if isinstance(p, s.Binary)]
        *given, results = more[: len(more) - len(flows) - len(bounds)]
        given = tuple(t for row in given for t in row)
        return s.Def(str(name), given, results, tuple(flows), steps, tuple(bounds))

    def each(self, parts):
        of, *over = parts
        return s.Each(of, *over)

    single = each

    # Matrices

    def letter(self, parts):
        return s.Rows(str(parts[0]), parts[1])

    def rows(self, parts):
        assert [p.letter for p in parts] in (["X"], ["Z"], ["X", "Z"])
        return tuple(parts)

    def matrix_is(self, parts):
        return s.Where(str(parts[0]), parts[1])

    def plus(self, parts):
        return s.Plus(tuple(parts[::2]))

    def generators(self, parts):
        sizes = [p for p in parts if isinstance(p, s.Node)]
        names = [str(p) for p in parts if isinstance(p, lark.Token) and p.type == "NAME"]
        return s.Generators(tuple(names), tuple(sizes))

    def cyclic(self, parts):
        ((size,),) = parts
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
        if not parts[1:]:
            return s.One(None)
        (size,) = parts[1]
        return s.One(size)

    def bits(self, parts):
        assert not set("".join(parts)) - {"0", "1"}
        return s.Bits(tuple(map(str, parts)))

    def side_by_side(self, parts):
        return s.Beside(tuple(parts))

    def one_row(self, parts):
        return parts[0]

    def above(self, parts):
        return s.Above(tuple(parts))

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

    def inside(self, parts):
        return s.Inside(*parts)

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

    # Noise models

    def values_type(self, parts):
        kinds = [sign(p) for p in parts]
        of, *to = kinds[1:] if kinds[0] == "Set" else kinds
        pair = to[0] in "·×" if to else False
        rest = to[2:] if pair else to
        assert {of, *to[1:2] * pair} == {"𝒬"} or kinds == ["ℝ"]
        of = "𝒬 × 𝒬" if pair else of
        name = " → ".join([of, *rest])
        if kinds[0] == "Set":
            name = f"Set ({of})" if pair else f"Set {of}"
            assert not rest
        assert name in n.TYPES
        return s.Type(name)

    @staticmethod
    def own(*names):
        assert not {*names} & {*n.WORDS}
        return tuple(map(str, names))

    def short(self, parts):
        self.own(parts[0])
        return n.with_subscript("".join(parts).translate(s.SUBSCRIPTS))

    def values(self, parts):
        *names, type_ = parts
        return s.Typed(self.own(*names), type_)

    def law(self, parts):
        return s.Promise(s.Name(str(parts[-1])), parts[0] == "assume")

    def at_most_e(self, parts):
        of = s.Binary("≤", (s.Name(str(parts[-2])), parts[-1]))
        return s.Promise(of, parts[0] == "assume")

    def ideal(self, parts):
        when = named(parts[-1])
        for part in when.parts if getattr(when, "sign", "") == "∧" else (when,):
            name, zero = part.parts
            assert part.sign == "=" and isinstance(name, s.Name) and zero == s.Number(0)
        return s.Promise(n.Ideal(when), parts[0] == "assume")

    def bound(self, parts):
        return s.Promise(s.Binary("≤", tuple(parts)))

    def exactly(self, parts):
        places, right = parts
        return s.Promise(n.Equal(places if isinstance(places, tuple) else (places,), right))

    def both(self, parts):
        return tuple(self.alone([kind, *parts[2:]]) for kind in parts[:2])

    def let(self, parts):
        return n.Let(*self.own(parts[0]), parts[1])

    def op(self, parts):
        found = n.operation("".join(parts).translate(s.SUBSCRIPTS))
        assert found
        return found

    def names(self, parts):
        assert len({*parts}) == len(parts)
        return "names", self.own(*parts)

    def beside(self, parts):
        return "beside", (parts[0], parts[1][1])

    def during(self, parts):
        return "during", tuple(parts[1:])

    def condition(self, parts):
        return "condition", parts[0]

    @staticmethod
    def where(kind, names, parts):
        given = dict(p for p in parts if p[0] != "names")
        qubits = dict([p for p in parts if p[0] == "names"][:1]).get("names", ())
        return n.Where(kind, names, qubits, **given)

    def operation(self, parts):
        names, *rest = parts
        found = self.where("operation", names, rest)
        if found.beside:
            assert found.qubits and not {*found.qubits} & {*found.beside[1]}
        return found

    def alone(self, parts):
        kind, *rest = parts
        during = [p[1] for p in rest if p[0] == "during"]
        found = self.where(
            str(kind), during[0] if during else (), [p for p in rest if p[0] != "during"]
        )
        assert len(found.qubits) < 2
        return found

    def mark(self, parts):
        _, name, *rest = parts
        found = self.where("at", self.own(name), rest)
        assert len(found.qubits) < 3
        return found

    def side(self, parts):
        return "side", str(parts[0])

    def channel(self, parts):
        side = dict(p for p in parts if isinstance(p, tuple))
        parts = [p for p in parts if not isinstance(p, tuple)]
        *kind, rate = parts
        kind = "".join(kind).translate(s.SUBSCRIPTS)
        kind = {"depolarize1": "depolarize", "depolarize2": "depolarize₂"}.get(kind, kind)
        assert kind in n.CHANNELS
        return n.Channel(kind, rate, **side)

    def tag(self, parts):
        return "tag", " ".join(parts)

    def chance(self, parts):
        assert n.paulis(parts[0]) is not None
        return tuple(parts)

    def others(self, parts):
        return "others", parts[1]

    def erased(self, parts):
        return "erased", parts[1]

    def choice(self, parts):
        words = ("side", "others", "erased", "tag")
        named = dict(p for p in parts if p[0] in words)
        return n.Choice(tuple(p for p in parts if p[0] not in words), **named)

    def rule(self, parts):
        where, *channels = parts
        nothing = isinstance(channels[0], lark.Token)
        return n.Rule(where, () if nothing else tuple(channels))

    def noise(self, parts):
        name, *more, body = parts
        given = tuple(t for row in more if isinstance(row, tuple) for t in row)
        promises = tuple(p for p in more if isinstance(p, s.Promise))
        lets = tuple(p for p in body if isinstance(p, n.Let))
        rules = tuple(p for p in body if isinstance(p, n.Rule))
        return n.NoiseDef(*self.own(name), given, *named((promises, lets, rules)))
