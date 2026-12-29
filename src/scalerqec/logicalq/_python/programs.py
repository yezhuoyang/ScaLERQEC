"""Programs as Python functions: how they are read."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import fields, replace
from typing import Any

from ...language.expressions import (
    Apply,
    Binary,
    Expression,
    Index,
    Name,
    Number,
    Range,
    Type,
    Typed,
    Within,
)
from ...language.python import Function
from ...language.shown import listed, many
from ...language.source import LanguageError, Node
from ...language.words import (
    Thing,
    bits,
)
from .._built import Builder
from .._meaning import GATES
from .._syntax import (
    Bind,
    Def,
    Do,
    Each,
    Flow,
    For,
    If,
    Match,
    Return,
    Step,
    Stop,
    While,
    counters,
    grouped,
)
from . import words
from .expressions import Expressions, among, one_more

STATES = {
    id(words.zero): "|0⟩",
    id(words.one): "|1⟩",
    id(words.plus): "|+⟩",
    id(words.minus): "|−⟩",
}
STOPS = {id(words.abort): "abort", id(words.tick): "tick", id(words.skip): "skip"}


class ProgramReader(Expressions):
    """Reads a function with ``@program``.

    Attributes:
        most: How often each ``while`` runs at most, from ``@program(most=3)``.
        then: What happens then, one of `LIMITS`.
        numbers: The names of numbers: the parameters of the type ℕ, and those after ``for``.
        declared: The names that ``bits(n)`` and ``qubits(n)`` give, with their types. The size can be missing.
        said: The names of results whose type or size the function says.
        blocks: The names of blocks of a code, with this code. A name that is a block of two codes is not there.
    """

    def __init__(self, of: Function, most: int | None = None, then: str = "go on"):
        super().__init__(of)
        of.recursive = True
        self.most, self.then = most, then
        self.numbers: frozenset[str] = frozenset()
        self.declared: dict[str, tuple[Type, ast.expr]] = {}
        self.said: set[str] = set()
        self.blocks: dict[str, Type] = {}

    def definition(self) -> Def:
        """The whole program."""
        of = self.of
        if of.name in of.local:
            of.fail(f"{of.name} is the name of the program, so nothing else can have it", of.tree)
        parameters = self.parameters()
        self.numbers = frozenset(n for n, t in parameters.items() if t.type.name == "ℕ")
        body = self.steps(of.body)
        flows, bounds, types = list[Flow](), list[Expression](), dict[str, Type]()
        for promise in of.ensures:
            if promise.when is not None:
                of.fail(
                    "a program has no when= here: write the sign, such as X(a) >> (-1) ** m * X(b)",
                    promise.when,
                )
            if new := self.typed(promise.of):
                types[new[0]] = new[1]
            elif isinstance(promise.of, ast.Compare) and any(
                isinstance(x, ast.Name) for x in (promise.of.left, *promise.of.comparators)
            ):
                bounds.append(self.read(promise.of))
            else:
                flows.append(self.flow(promise.of))
        names = self.returned()
        known, several = kinds(parameters.values(), body, self.library, of.name)
        self.blocks = {
            name: replace(t, signs="")
            for name, t in known.items()
            if t and t.name not in ("ℕ", "𝔹", "𝒬") and name not in several
        }
        flows, body = [self.short(f) for f in flows], self.short(body)
        results = tuple(
            Typed((n.text,), self.result(n, types, known, node), place=n.place) for n, node in names
        )
        if late := set(types) - {n.text for n, _ in names}:
            of.fail(f"{min(late)} is not returned", of.tree)
        for name, (t, node) in self.declared.items():
            if t.size and name not in {n.text for n, _ in names}:
                of.fail(
                    f"{name} is not returned, so nothing checks its size: write {name} = {_plain(t)}()",
                    node,
                )
        last = (Return(tuple(n for n, _ in names), place=of.place(of.tree)),) if names else ()
        return Def(
            of.name,
            grouped(parameters.values()),
            grouped(results),
            tuple(flows),
            (*body, *last),
            tuple(bounds),
            place=of.place(of.tree),
        )

    def short(self, tree: Any) -> Any:
        """The same steps with ``S[0](q)`` for ``Rep3.S[0](q)``, if q is a block of Rep3."""
        if isinstance(tree, (tuple, list)):
            return type(tree)(map(self.short, tree))
        if not isinstance(tree, Node):
            return tree
        if isinstance(tree, Within) and isinstance(of := tree.of.arguments[0], Name):
            if (code := self.blocks.get(of.text)) == tree.code:
                return tree.of
            if code:
                raise LanguageError(f"{of} is a block of {code}: write {tree.of}", tree.place)
        return replace(
            tree,
            **{
                f.name: self.short(getattr(tree, f.name)) for f in fields(tree) if f.name != "place"
            },
        )

    def returned(self) -> list[tuple[Name, ast.expr]]:
        """The names after ``return``."""
        node = self.of.result
        if node is None:
            return []
        found = [*node.elts] if isinstance(node, (ast.Tuple, ast.List)) else [node]
        for x in found:
            if not isinstance(x, ast.Name) or x.id not in {*self.of.local, *self.declared}:
                self.of.fail(
                    "after return stand names of this program. Give this one a name first: b = ...",
                    x,
                )
        return [(Name(x.id, place=self.of.place(x)), x) for x in found if isinstance(x, ast.Name)]

    def result(
        self,
        name: Name,
        types: Mapping[str, Type],
        known: Mapping[str, Type | None],
        node: ast.expr,
    ) -> Type:
        """The type of a result."""
        said, declared = types.get(name.text), self.declared.get(name.text)
        if said or declared and declared[0].size:
            self.said.add(name.text)
        if said and declared and declared[0].size and said != declared[0]:
            self.of.fail(f"{name} is {said} and {declared[0]}", node)
        if found := said or (
            declared[0] if declared and declared[0].size else known.get(name.text)
        ):
            return found
        how = f"{name} = {_plain(declared[0])}(n), or ensures" if declared else "ensures"
        self.of.fail(f"say what {name} is: {how}({name} in 𝔹**n), directly above return", node)

    def flow(self, node: ast.expr) -> Flow:
        """``P >> Q``, or ``all(P >> Q for i in range(n))``."""
        inner = node.value if isinstance(node, ast.Starred) else self.of.argument(node, all)
        if inner is not None:
            if not isinstance(inner, ast.GeneratorExp):
                self.of.fail("write all(P >> Q for i in range(n))", node)
            over, made = self.ranges(inner.generators, lambda: self.flow(inner.elt))
            if made.over:
                self.of.fail("write one all(...) with several for", node)
            return replace(made, over=over, place=self.of.place(node))
        if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.RShift)):
            self.of.fail(
                "a line of the specification is P >> Q, which is P ↦ Q in the text, or 1 <= rounds <= 3 for a counter",
                node,
            )
        return Flow(self.read(node.left), self.read(node.right), place=self.of.place(node))

    def call(self, called: Any, node: ast.Call) -> Expression:
        """An expression. Operations of Stim have other names here."""
        if isinstance(called, Thing) and called.name in words.OPERATIONS:
            self.of.fail(self.no_gate(called.name, node), node)
        return super().call(called, node)

    def no_gate(self, name: str, node: ast.Call) -> str:
        """What to write in the place of an operation of Stim."""
        if name.startswith("M"):
            return "a measurement is m = measure(P), such as m = measure(Z(a))"
        if name in ("RX", "RY"):
            return "a new qubit is b = zero(), one(), plus() or minus()"
        if name in GATES:
            return f"{name}(...) does something, so it stands alone"
        return f"a program has the gates {', '.join(GATES)}, X, Y and Z"

    # -------- statements

    def steps(self, body: Sequence[ast.stmt]) -> tuple[Step, ...]:
        """The steps of a block."""
        return tuple(step for node in body if (step := self.step(node)))

    def step(self, node: ast.stmt) -> Step | None:
        """One statement. None if it is only for Python."""
        place = self.of.place(node)
        if isinstance(node, ast.Pass):
            return None
        if isinstance(node, ast.Expr):
            return self.does(node.value)
        if isinstance(node, ast.If):
            return If(
                self.read(node.test), self.steps(node.body), self.steps(node.orelse), place=place
            )
        if isinstance(node, ast.For):
            return self.loop(node)
        if isinstance(node, ast.While):
            return self.while_(node)
        if isinstance(node, ast.Match):
            return self.match(node)
        if (both := self.of.assigned(node)) is None:
            return self.refuse(node)
        return self.bind(*both, node)

    def does(self, node: ast.expr) -> Step:
        """A call that stands alone."""
        place = self.of.place(node)
        if not isinstance(node, ast.Call):
            self.of.fail("this does nothing. A Pauli operator is a gate with apply(P)", node)
        called = self.of.called(node)
        if word := STOPS.get(id(called)):
            self.values(node, 0)
            return Stop(word, place=place)
        plain, when = self.when(node)
        if called is words.apply:
            what: Expression | None = self.read(self.values(plain, 1, "P")[0])
        elif what := self.operator(plain):
            pass
        elif when is not None:
            self.of.fail("only a Pauli operator has when=. Write if x: and the gate below it", node)
        elif isinstance(called, Thing) and called.name in GATES:
            what = Apply(Name(called.name, place=place), self.given(node), place=place)
        else:
            what = self.effect(node)
        if what is None:
            if isinstance(called, Thing) and called.name in words.OPERATIONS:
                self.of.fail(self.no_gate(called.name, node), node)
            return self.refuse(node)
        if when is not None:
            what = Binary("^", (what, self.read(when)), place=place)
        return Do(what, place=place)

    def when(self, node: ast.Call) -> tuple[ast.Call, ast.expr | None]:
        """The call without ``when=x``, and x."""
        late = [k for k in node.keywords if k.arg == "when"]
        if not late:
            return node, None
        rest = [k for k in node.keywords if k.arg != "when"]
        return ast.copy_location(ast.Call(node.func, node.args, rest), node), late[0].value

    def effect(self, node: ast.expr) -> Expression | None:
        """``measure(P)`` or another program, or None if this is something else."""
        place = self.of.place(node)
        if not isinstance(node, ast.Call):
            return None
        called = self.of.called(node) if not self.own(node) else ...
        if called is words.measure:
            return Apply(
                Name("M", place=place), (self.read(self.values(node, 1, "P")[0]),), place=place
            )
        if self.own(node):
            name = self.of.name
        elif isinstance(called, Builder):
            if called.numbers:
                self.of.fail(
                    f"give the numbers here: {called.title}({', '.join(map(str, called.numbers.values()))}, ...)",
                    node,
                )
            self.use(called, node)
            name = called.title
        else:
            return None
        given = self.given(node)
        head = Name(name, place=place)
        return Apply(head, given, place=place) if given else head

    def own(self, node: ast.Call) -> bool:
        """Whether the program calls itself."""
        return isinstance(node.func, ast.Name) and node.func.id == self.of.name

    def bind(self, to: ast.expr, value: ast.expr, node: ast.stmt) -> Step | None:
        """``m = ...``."""
        place, called = self.of.place(node), self.of.called(value)
        if among(called, bits, words.qubits):
            if not any(node is x for x in self.of.body):
                self.of.fail(
                    f"{ast.unparse(node)} stands at the top of the function, not inside of a block",
                    node,
                )
            self.declare(to, value)
            return None
        targets = tuple(
            map(self.target, to.elts if isinstance(to, (ast.Tuple, ast.List)) else [to])
        )
        made: Expression | str | tuple[Each, ...]
        if state := STATES.get(id(called)):
            assert isinstance(value, ast.Call)
            self.values(value, 0)
            made = state
        elif _is_list(value):
            made = self.family(value, self.measured)
        else:
            made = self.effect(value) or self.read(value)
            self.counted(targets, made, value)
        return Bind(targets, made, place=place)

    def measured(self, node: ast.expr) -> Expression:
        """An entry of a list."""
        if self.of.called(node) is not words.measure:
            self.of.fail("a list has measurements only: [measure(P) for i in range(n)]", node)
        found = self.effect(node)
        assert found
        return found

    def counted(self, targets: tuple[Name | Index, ...], made: Expression, node: ast.expr) -> None:
        """The number of names has to be that of the results."""
        other = self.library.get(str(getattr(made, "head", made))) if self.effect(node) else None
        if other is None:
            if len(targets) > 1 and not (isinstance(node, ast.Call) and self.own(node)):
                self.of.fail("write one assignment for each name", node)
            return
        results = [t.names[0] for t in other.definition.outputs]
        if len(results) != len(targets):
            said = f"returns {listed(results)}" if results else "returns nothing"
            self.of.fail(
                f"{other.title} {said}, and here {'is' if len(targets) == 1 else 'are'} {many(len(targets), 'name')}",
                node,
            )

    def declare(self, to: ast.expr, value: ast.expr) -> None:
        """``d = bits(2)`` or ``z = qubits()``."""
        if not isinstance(to, ast.Name) or to.id in self.declared:
            self.of.fail("write d = bits(n), once for each name", to)
        assert isinstance(value, ast.Call)
        sizes = self.given(value)
        name = "𝔹" if self.of.called(value) is bits else "𝒬"
        if len(sizes) > (2 if name == "𝔹" else 1):
            self.of.fail("write bits(n), or bits(n, m) for a table, or qubits(n)", value)
        size, columns = (*sizes, None, None)[:2]
        self.declared[to.id] = Type(name, size, (), "", columns, place=self.of.place(value)), value

    def target(self, node: ast.expr) -> Name | Index:
        """What stands left of ``=``."""
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            if node.value.id not in self.of.local:
                name = node.value.id
                self.of.fail(
                    f"say first what {name} is: {name} = bits(n), or {name} = qubits(n)", node
                )
            found = self.other(node)
        elif isinstance(node, ast.Name):
            if node.id in self.numbers:
                self.of.fail(f"{node.id} is a number, and keeps its value", node)
            found = Name(node.id, place=self.of.place(node))
        else:
            self.of.fail("left of = stand names, such as m or s[0]", node)
        assert isinstance(found, (Name, Index))
        return found

    def loop(self, node: ast.For) -> For:
        """``for r in range(a):`` with another ``for`` or an ``if`` as its only statement is one loop in the text."""
        kept, over, place = self.numbers, list[Range](), self.of.place(node)
        try:
            while True:
                if node.orelse:
                    self.of.fail("a loop has no else here", node)
                name = self.new(node.target)
                if name in self.numbers:
                    self.of.fail(f"{name} is there already", node.target)
                (first, last), where = self.span(node.iter), None
                self.numbers |= {name}
                body = node.body
                if len(body) == 1 and isinstance(only := body[0], ast.If) and self.fixed(only):
                    where, body = self.read(only.test), only.body
                over.append(Range(name, first, last, where, place=self.of.place(node.target)))
                if len(body) == 1 and isinstance(inner := body[0], ast.For):
                    node = inner
                    continue
                return For(tuple(over), self.steps(body), place=place)
        finally:
            self.numbers = kept

    def while_(self, node: ast.While) -> While:
        """``while again:``"""
        if node.orelse:
            self.of.fail("a loop has no else here", node)
        if self.most is None:
            self.of.fail("say how often this loop runs at most: @program(most=3)", node)
        condition = self.read(node.test)
        if isinstance(condition, (Name, Index)):
            condition = Binary("=", (condition, Number(1)), place=condition.place)
        body = self.steps(node.body)
        return While(condition, Number(self.most), body, self.then, place=self.of.place(node))

    def fixed(self, node: ast.If) -> bool:
        """Whether the condition is about numbers only, and there is no ``else``."""
        names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
        return not node.orelse and not (names & {*self.of.local, *self.declared}) - self.numbers

    def match(self, node: ast.Match) -> Match:
        """``match n:`` with ``case 0:`` and ``case _:``."""
        how = "write match n: with case 0: and case _: below it, for a parameter n: ℕ"
        cases, of = node.cases, node.subject
        if not (
            isinstance(of, ast.Name) and of.id in self.numbers and len(cases) == 2 and not self.over
        ):
            self.of.fail(how, node)
        first, second = (c.pattern for c in cases)
        zero = isinstance(first, ast.MatchValue) and ast.unparse(first.value) == "0"
        rest = isinstance(second, ast.MatchAs) and second.name is None and second.pattern is None
        if not zero or not rest or cases[0].guard or cases[1].guard:
            self.of.fail(how, node)
        none = self.steps(cases[0].body)
        self.over = of.id
        try:
            return Match(of.id, none, self.steps(cases[1].body), place=self.of.place(node))
        finally:
            self.over = None


def _is_list(node: ast.expr) -> bool:
    """``[measure(P), measure(Q)]``, or a sum with such a list."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _is_list(node.left) or _is_list(node.right)
    return isinstance(node, (ast.List, ast.ListComp))


def _plain(t: Type) -> str:
    return "bits" if t.name == "𝔹" else "qubits"


def kinds(
    parameters: Iterable[Typed], body: Iterable[Step], library: Mapping[str, Any], own: str
) -> tuple[dict[str, Type | None], set[str]]:
    """The types of the names after these steps, as far as they follow, and the names that can have had another type before.
    The length of ``[measure(P) for i in range(n)]`` is n.
    """
    found: dict[str, Type | None] = {n: t.type for t in parameters for n in t.names}
    several = set[str]()

    def look(steps: Iterable[Step]) -> None:
        for step in steps:
            if isinstance(step, If):
                look((*step.yes, *step.no))
            elif isinstance(step, (For, While)):
                look(step.body)
            elif isinstance(step, Match):
                look((*step.zero, *step.more))
            elif isinstance(step, Bind):
                for i, name in enumerate(step.names):
                    if isinstance(name, Name):
                        before, now = found.get(name.text), _kind(step, i, library, own)
                        if isinstance(step.value, Name):  # another name for the same bits
                            now = found.get(step.value.text) or now
                        if before and (now is None or replace(now, signs=before.signs) != before):
                            several.add(name.text)
                        found[name.text] = now or before

    body = tuple(body)
    look(body)
    for name in counters(body):
        found[name] = Type("ℕ")
    return found, several


def _kind(step: Bind, i: int, library: Mapping[str, Any], own: str) -> Type | None:
    """The type of the name number i of this step."""
    value = step.value
    if isinstance(value, str):
        return Type("𝒬")
    if isinstance(value, tuple):
        if not any(e.over for e in value):
            return Type("𝔹", Number(len(value)))
        over = value[0].over
        alone = len(value) == len(over) == 1 and over[0].first == Number(0) and not over[0].where
        return Type("𝔹", one_more(over[0].last)) if alone else None
    head = value.head if isinstance(value, Apply) else value
    if str(head) == own:
        return None
    other = getattr(library.get(str(head)), "definition", None)
    if not isinstance(other, Def):
        return Type("𝔹")
    given = value.arguments if isinstance(value, Apply) else ()
    inside: dict[str, Any] = dict(zip((n for t in other.parameters for n in t.names), given))
    outputs = other.outputs
    if i >= len(outputs):
        return None
    inside |= {t.names[0]: name for t, name in zip(outputs, step.names)}
    t: Type = put(outputs[i].type, inside)
    if t.signs not in ("", "?"):
        bits_ = inside.get(t.signs)
        return replace(t, signs=bits_.text) if isinstance(bits_, Name) else None
    return t


def put(tree: Any, given: Mapping[str, Any]) -> Any:
    """The tree with these parts in the place of names."""
    if isinstance(tree, tuple):
        return tuple(put(x, given) for x in tree)
    if isinstance(tree, Name):
        return given.get(tree.text, tree)
    if not isinstance(tree, Node):
        return tree
    return replace(
        tree,
        **{f.name: put(getattr(tree, f.name), given) for f in fields(tree) if f.name != "place"},
    )


__all__ = ["ProgramReader", "kinds", "put"]
