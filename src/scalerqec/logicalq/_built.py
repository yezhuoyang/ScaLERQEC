"""Programs that are built in Python, step by step. The tree is the one of the text."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, suppress
from dataclasses import fields, replace
from functools import cached_property
from itertools import count
from operator import methodcaller
from typing import TYPE_CHECKING, Any, TypeVar

from ..language.expressions import (
    Apply,
    Binary,
    Expression,
    Index,
    Name,
    Number,
    Type,
    Typed,
    Unary,
    Within,
)
from ..language.reader import part as part_of
from ..language.source import LanguageError, Node, here, placed
from ._meaning import COMPARED, GATES, choices, is_code, settled, types
from ._syntax import (
    Bind,
    Claims,
    CodeDef,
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
    _Reader,
    grouped,
)

if TYPE_CHECKING:
    from ._code import Code
    from ._program import Program

T = TypeVar("T")

BITS = ("𝔹", "ℕ")
"""The types of things that are no qubits."""


class Value:
    """What a program knows by a name, such as a qubit or a result, and what is made of names: a condition such as
    ``x ^ y``, or an operator such as ``X(a)·Z(b)``.

    ``a[0]`` is a part of a register or of a block, and ``x[1, 2]`` a part of a table, or a qubit whose name has two numbers. ``^``, ``&``, ``|``, ``~``, ``==`` and ``!=`` make conditions, ``·`` and ``−``
    operators, and ``(-1)**x`` is a sign. ``P >> Q`` is the line P ↦ Q of a specification.
    """

    def __init__(self, tree: Node, of: Program | None = None, size: int | None = None) -> None:
        self.tree, self.of, self.size = tree, of, size

    def __repr__(self) -> str:
        return str(self.tree)

    def _with(self, sign: str, other: Any, turned: bool = False) -> Value:
        values = [self, _value(other)][:: -1 if turned else 1]
        left, right = (v.tree for v in values)
        parts: tuple[Node, ...] = (left, right)
        if isinstance(left, Binary) and left.sign == sign and sign not in COMPARED:
            parts = (*left.parts, right)
        return Value(Binary(sign, parts), _owner(values))  # type: ignore[arg-type]

    # Parts of a register

    def __getitem__(self, at: int | tuple[int, int]) -> Value:
        if isinstance(at, tuple):
            return Value(Index(self.tree, *map(Number, at)), self.of, 1)  # type: ignore[arg-type]
        if self.size is not None and not -self.size <= at < self.size:
            raise IndexError(f"{self} has {self.size} parts")
        if at < 0:
            if self.size is None:
                raise IndexError(f"it is not known how many parts {self} has")
            at += self.size
        tree = Index(self.tree, Number(at))  # type: ignore[arg-type]
        if isinstance(self.tree, Index) and self.tree.then is None:  # a part of a row
            tree = replace(self.tree, then=Number(at))
        return Value(tree, self.of, None if self.size is None else 1)

    def __len__(self) -> int:
        if self.size is None:
            raise TypeError(f"it is not known how many parts {self} has")
        return self.size

    def __iter__(self) -> Iterator[Value]:
        return (self[i] for i in range(len(self)))

    # Conditions

    def __xor__(self, other: Any) -> Value:
        return self._with("⊕", other)

    def __rxor__(self, other: Any) -> Value:
        return self._with("⊕", other, turned=True)

    def __and__(self, other: Any) -> Value:
        return self._with("∧", other)

    def __rand__(self, other: Any) -> Value:
        return self._with("∧", other, turned=True)

    def __or__(self, other: Any) -> Value:
        return self._with("∨", other)

    def __ror__(self, other: Any) -> Value:
        return self._with("∨", other, turned=True)

    def __invert__(self) -> Value:
        return Value(Unary("¬", self.tree), self.of)  # type: ignore[arg-type]

    def __eq__(self, other: object) -> Value:  # type: ignore[override]
        return self._with("=", other)

    def __ne__(self, other: object) -> Value:  # type: ignore[override]
        return self._with("≠", other)

    __hash__ = None  # type: ignore[assignment]

    def __bool__(self) -> bool:
        raise TypeError(
            f"{self} has a value only when the program runs: write 'with program.when({self}):', and ^, &, | and ~ for "
            "conditions"
        )

    # Operators

    def __mul__(self, other: Any) -> Value:
        return self._with("·", other)

    def __rmul__(self, other: Any) -> Value:
        return self._with("·", other, turned=True)

    def __neg__(self) -> Value:
        return Value(Unary("−", self.tree), self.of)  # type: ignore[arg-type]

    def __rpow__(self, base: Any) -> Value:
        return self._with("^", base, turned=True)

    def __rshift__(self, after: Any) -> Value:
        return _flow(self, _value(after))

    def __rrshift__(self, before: Any) -> Value:
        return _flow(_value(before), self)


def _flow(before: Value, after: Value) -> Value:
    return Value(Flow(before.tree, after.tree), _owner([before, after]))  # type: ignore[arg-type]


class Letters(Value):
    """Letters of an operator: ``X(a)``, ``Letters("XZZXI")(a)``. `Xbar`, `Ybar`, `Zbar` and `S` are the operators of a block:
    ``Xbar(a)``, ``Xbar[1](a)``, ``S[0](a)``. In a code, ``X[3]`` is X on the qubit 3.
    """

    def __init__(self, tree: str | Index) -> None:
        super().__init__(Name(tree) if isinstance(tree, str) else tree)

    def __call__(self, *places: Any) -> Value:
        values = list(map(_value, places))
        head, inside = self.tree, tuple(v.tree for v in values)
        return Value(Apply(head, inside), _owner(values))  # type: ignore[arg-type]

    def __getitem__(self, at: int | tuple[int, int]) -> Letters:
        return Letters(Index(self.tree, _value(at).tree))  # type: ignore[arg-type]


class OfCode(Letters):
    """``Surface(3).S[0]``: an operator of a code, for the results of its qubits."""

    def __init__(self, code: Code, tree: str | Index) -> None:
        super().__init__(tree)
        self.code = code

    def __call__(self, *places: Any) -> Value:
        made = super().__call__(*places)
        if made.of is None:
            raise TypeError(f"{self.code.name}.{self} is for the results of a program: {self}(m)")
        made.of._use(self.code)
        return Value(Within(self.code.type, made.tree), made.of)  # type: ignore[arg-type]

    def __getitem__(self, at: int | tuple[int, int]) -> OfCode:
        return OfCode(self.code, super().__getitem__(at).tree)  # type: ignore[arg-type]


X, Y, Z = map(Letters, "XYZ")
Xbar, Ybar, Zbar = map(Letters, ("X̄", "Ȳ", "Z̄"))
S = Letters("S")


def _value(of: Any) -> Value:
    """Something from Python as a part of a program: a number, a text such as ``"X(a)·X(b)"``, or a `Value`."""
    if isinstance(of, Value):
        return of
    if isinstance(of, str):
        return Value(read(of, "expression", "the expression"))
    if isinstance(of, int):  # True is 1
        return Value(Number(int(of)) if of >= 0 else Unary("−", Number(-of)))
    raise TypeError(f"{of!r} is no part of a program")


def read(text: str, part: str, what: str) -> Any:
    """A part of a text in Python, by the method of the parser with this name."""
    return part_of(_Reader, text, methodcaller(part), what)


def _owner(values: Iterable[Value]) -> Program | None:
    """The program of these values, if they have one. It can only be one."""
    found: Program | None = None
    for v in values:
        if v.of is not None and found is not None and v.of is not found:
            raise _foreign(v, found)
        found = found or v.of
    return found


def _foreign(value: Value, program: Builder) -> LanguageError:
    other = value.of.title if value.of is not None else ""
    return LanguageError(
        f"{value} belongs to the program {other}, so {program.title} cannot use it", here()
    )


def code_of(
    name: str,
    n: int,
    k: int,
    d: int | str | None,
    checks: Any,
    x: Any,
    z: Any,
    promises: Iterable[str],
) -> CodeDef:
    """The tree of a code that is built in Python."""
    place = here()

    def family(given: Any) -> tuple[Each, ...]:
        rows = given if isinstance(given, (list, tuple)) else [given]
        return tuple(Each(placed(_value(p).tree, place), place=place) for p in rows)  # type: ignore[arg-type]

    if (x is None) != (z is None):
        raise LanguageError("X̄ and Z̄ are given both, or none of them", place)
    size = read(f"⟦{n}, {k}{'' if d is None else f', {d}'}⟧", "size", "the size")
    row = tuple(read(p, "promised", "the promise") for p in promises)
    xs, zs = (None if bar is None else family(bar) for bar in (x, z))
    return CodeDef(name, (), Claims(size, xs, zs, row, place=place), family(checks), place=place)


def used(part: Any) -> set[str]:
    """The words of a tree that can be names of programs or of codes."""
    if isinstance(part, tuple):
        return set().union(*map(used, part))
    if not isinstance(part, Node):
        return set()
    own = (
        {part.name}
        if isinstance(part, Type)
        else {str(part)}
        if isinstance(part, Name)
        else set[str]()
    )
    return own.union(*(used(getattr(part, f.name)) for f in fields(part)))


def _given(
    steps: Iterable[Step], numbers: Mapping[str, Any]
) -> Iterator[tuple[Name | Index, Bind, int]]:
    """The names that some steps give, each with its step and its place there. A part such as ``s[i]`` has its number, if
    this is known.
    """
    for step in steps:
        if isinstance(step, Bind):
            for i, name in enumerate(step.names):
                if isinstance(name, Index):
                    with suppress(LanguageError):
                        name = replace(settled(name, numbers), place=name.place)  # type: ignore[assignment]
                yield name, step, i
        elif isinstance(step, If):
            yield from _given((*step.yes, *step.no), numbers)
        elif isinstance(step, For):
            try:
                cases = list(choices(step.over, numbers))
            except LanguageError:  # it goes to a number that has no value yet
                cases = [dict(numbers)]
            for own in cases:
                yield from _given(step.body, own)
        elif isinstance(step, Match):
            yield from _given((*step.zero, *step.more), numbers)


class Builder:
    """The methods that add something to a `Program`. They have the names that Stim has. A `Value` stands for each name.

    A text can stand for every part, such as ``measure("X(a)·X(b)")``, and `append` adds steps as text. A change forgets the proof and
    the circuit, and they are made again when they are needed. A mistake in the program is an error then, with the line of Python where the
    step was added.
    """

    definition: Def
    library: dict[str, Any]
    numbers: dict[str, int]
    title: str

    def _set(self, definition: Def, ended: bool) -> None:
        self.definition, self.ended = definition, ended
        self._open: list[list[Step]] = []  # the steps of the blocks that are open
        self._last: tuple[If | None, dict[str, bool]] = None, {}  # the last 'when', its new names
        self._held = set[str]()  # the names for which Python has a `Value`

    @cached_property
    def _known(self) -> dict[str, bool]:
        """The names that are there, and whether they are qubits."""
        have = {n: t.type.name not in BITS for t in self.definition.parameters for n in t.names}
        return {**have, **self._names(self.definition.body)}

    def _names(self, steps: Iterable[Step]) -> dict[str, bool]:
        """The names that these steps give, and whether they are qubits."""
        return {str(name): self._qubit(step, i) for name, step, i in _given(steps, self.numbers)}

    def _qubit(self, step: Bind, i: int) -> bool:
        """Whether the name number i of this step is a qubit, or a register or a block of them."""
        if isinstance(step.value, str):
            return True
        other = self.library.get(str(getattr(step.value, "head", step.value)))
        definition = getattr(other, "definition", None)
        if not isinstance(definition, Def):
            return False
        with suppress(LanguageError, IndexError):  # else it is a mistake, and people read it later
            return definition.outputs[i].type.name not in BITS
        return False

    def _change(self, **parts: Any) -> None:
        raise NotImplementedError

    def _add(self, step: Step) -> None:
        block = self._open[-1] if self._open else self.definition.body
        if block and isinstance(block[-1], Return):
            raise LanguageError("nothing can stand after return", step.place)
        self._last = None, {}
        if self._open:
            self._open[-1].append(step)
        else:
            self._change(body=(*self.definition.body, step))

    def _tree(self, of: Any) -> Expression:
        """The tree of a value of this program."""
        value = _value(of)
        if value.of is not None and value.of is not self:
            raise _foreign(value, self)
        return value.tree  # type: ignore[return-value]

    def _new(self, name: str, qubit: bool) -> Name | Index:
        """A name that is not there yet. Python gets a `Value` for it."""
        found = read(name, "target", "the name")
        name = str(found)  # without the spaces of this text
        if name in self._known:
            raise LanguageError(
                f"{name} is there already in {self.title}, so this needs another name", here()
            )
        self._known[name] = qubit
        self._held.add(name)
        return found

    def _free(self, name: str) -> str:
        """The first of ``m1``, ``m2``, … that is not there yet, if the name is ``m``."""
        return next(n for i in count(1) if (n := f"{name}{i}") not in self._known)

    def _keep(self, steps: Iterable[Step]) -> None:
        """Looks whether these steps give a name to something else that a `Value` in Python has already.

        A `Value` is a name, so it would mean the new thing. A qubit can get its name again, for instance after a round of checks: every gate
        changes it, too, and its `Value` always means what it is now.
        """
        for name, step, i in _given(steps, self.numbers):
            text = str(name)
            base = name.of.text if isinstance(name, Index) else text
            if isinstance(name, Index) and {type(name.at), type(name.then)} <= {Number, type(None)}:
                hit = self._held & ({text, base} if text in self._known else {text})
            else:  # all of its parts, or one whose number is not known yet
                hit = {h for h in self._held if h.partition("[")[0] == base}
            old = self._known.get(text, self._known.get(base, False))
            if hit and not (old and self._qubit(step, i)):
                raise LanguageError(
                    f"{min(hit)} is a value in Python already, and it would mean the new {text} from here on. Take a new name, "
                    f"such as {self._free(base)}",
                    step.place,
                )

    def _type(self, of: Any) -> tuple[Type, int | None]:
        """A type, and how many parts it has, if this is known."""
        if of is None or isinstance(of, int):
            return Type("𝒬", None if of is None else Number(of)), of or 1
        if isinstance(of, str):
            return read(of, "type", "the type"), None
        if signs := getattr(of, "signs", ""):
            self._use(of.code)
            return read(f"{of.code.type}[{signs}]", "type", "the type"), of.code.sheet.n
        if not is_code(of):
            raise TypeError(
                f"{of!r} is no type: give a number of qubits, a code, or a text such as '𝔹'"
            )
        self._use(of)
        return of.type, of.sheet.n

    def _use(self, other: Any) -> None:
        """A program or a code that this program needs. What is changed in it later changes nothing here."""
        new, have = other._with({}), self.library.get(other.title)
        if have is not None and have != new:
            raise LanguageError(f"{self.title} knows another {other.title} already", here())
        self.library[other.title] = new

    # The first line

    def input(self, name: str, kind: Any = None) -> Value:
        """A new input.

        Args:
            name: Its name.
            kind: The number of its qubits, if it is a register. A code such as ``Surface(3)`` for a block whose checks are 1,
                ``Surface(3)["?"]`` if they can have every value, or ``Surface(3)["s"]`` if check i is ``(−1)^s[i]`` with an input
                ``s``. Or a type as text, such as ``"𝔹"`` or ``"𝔹^8"``.
        """
        kind, size = self._type(kind)
        self._new(name, kind.name not in BITS)
        self._change(
            parameters=grouped([*self.definition.parameters, Typed((name,), kind, place=here())])
        )
        return Value(Name(name), self, size)  # type: ignore[arg-type]

    def returns(self, *values: Any) -> None:
        """What the program returns. This is the last step.

        Args:
            values: Its values. Write ``(a, Steane)`` if the qubits ``a`` are a block of a code at the end, and were none before, and
                ``(a, Steane[s])`` if check i of this block has the value ``(−1)^s[i]``.
        """
        place, names, kinds = here(), list[Name](), list[Type | None]()
        for value in values:
            value, kind = value if isinstance(value, tuple) else (value, None)
            tree = self._tree(value)
            if not isinstance(tree, Name):
                raise LanguageError(
                    f'after return stand names. Give {tree} one: let("b", {tree})', place
                )
            names.append(replace(tree, place=place))
            kinds.append(None if kind is None else self._type(kind)[0])
        self._add(Return(tuple(names), place=place))
        if self._open:
            return
        try:
            found = iter(
                types(self.definition, self.library, [n for n, k in zip(names, kinds) if k is None])
            )
        except LanguageError:
            self._change(body=self.definition.body[:-1])
            raise
        have = [k or read(next(found), "type", "the type") for k in kinds]
        self.ended = True
        self._change(
            results=grouped([Typed((n.text,), k, place=place) for n, k in zip(names, have)])
        )

    def ensures(self, *flows: Any) -> None:
        """Lines of the specification: ``ensures(X(a) >> X(b), "Z(a) ↦ Z(b)")``. It does not matter when they are given."""
        place, new = here(), []
        for flow in flows:
            tree = read(flow, "flow", "the line") if isinstance(flow, str) else self._tree(flow)
            if not isinstance(tree, Flow):
                raise LanguageError(
                    f"{tree} is no line of a specification: write P >> Q for P ↦ Q", place
                )
            new.append(placed(tree, place))
        self._change(flows=(*self.definition.flows, *new))

    # Steps

    def _prepare(self, qubit: str | Value, state: str) -> Value:
        old = isinstance(qubit, Value)
        tree = self._tree(qubit) if old else self._new(qubit, True)  # type: ignore[arg-type]
        self._add(Bind((placed(tree, here()),), state, place=here()))  # type: ignore[arg-type]
        return Value(tree, self, 1)  # type: ignore[arg-type]

    def zero(self, qubit: str | Value) -> Value:
        """``b ← |0⟩``: a new qubit with this name, or one that is there."""
        return self._prepare(qubit, "|0⟩")

    def one(self, qubit: str | Value) -> Value:
        """``b ← |1⟩``"""
        return self._prepare(qubit, "|1⟩")

    def plus(self, qubit: str | Value) -> Value:
        """``b ← |+⟩``"""
        return self._prepare(qubit, "|+⟩")

    def minus(self, qubit: str | Value) -> Value:
        """``b ← |−⟩``"""
        return self._prepare(qubit, "|−⟩")

    def measure(self, operator: Any, name: str | None = None) -> Value:
        """``m ← M(P)``: measures a Pauli operator. Without a name, the result is m1, m2, …"""
        if name is None:
            name = self._free("m")
        return self._named(name, Apply(Name("M"), (self._tree(operator),)))

    def let(self, name: str, value: Any) -> Value:
        """``w ← x ⊕ y``: a name for a condition on bits."""
        return self._named(name, self._tree(value))

    def _named(self, name: str, value: Expression) -> Value:
        place, target = here(), self._new(name, False)
        self._add(Bind((target,), placed(value, place), place=place))
        return Value(target, self, 1)  # type: ignore[arg-type]

    def _do(self, what: Expression, when: Any = None) -> None:
        place = here()
        step: Step = Do(placed(what, place), place=place)
        if when is not None:
            condition = self._tree(when)
            if isinstance(what, Apply) and str(what.head) in GATES:
                step = If(placed(condition, place), (step,), place=place)
            else:
                step = Do(placed(Binary("^", (what, condition)), place), place=place)
        self._add(step)

    def _gate(self, name: str, on: Sequence[Any], when: Any) -> None:
        self._do(Apply(Name(name), tuple(map(self._tree, on))), when)

    def apply(self, operator: Any, when: Any = None) -> None:
        """A Pauli operator as a gate, such as ``X(a)*X(b)``. With `when`, only if this bit is 1."""
        self._do(self._tree(operator), when)

    def x(self, a: Any, when: Any = None) -> None:
        """X, or ``X(a)^when``. The same as ``apply(X(a), when)``."""
        self._gate("X", [a], when)

    def y(self, a: Any, when: Any = None) -> None:
        """Y, or ``Y(a)^when``"""
        self._gate("Y", [a], when)

    def z(self, a: Any, when: Any = None) -> None:
        """Z, or ``Z(a)^when``"""
        self._gate("Z", [a], when)

    def h(self, a: Any, when: Any = None) -> None:
        """H: X becomes Z, and Z becomes X. All gates act on each qubit of a register or of a block."""
        self._gate("H", [a], when)

    def s(self, a: Any, when: Any = None) -> None:
        """S: X becomes Y."""
        self._gate("S", [a], when)

    def s_dag(self, a: Any, when: Any = None) -> None:
        """S†: X becomes −Y."""
        self._gate("S_DAG", [a], when)

    def sqrt_x(self, a: Any, when: Any = None) -> None:
        """√X: Z becomes −Y."""
        self._gate("SQRT_X", [a], when)

    def sqrt_x_dag(self, a: Any, when: Any = None) -> None:
        """√X†: Z becomes Y."""
        self._gate("SQRT_X_DAG", [a], when)

    def sqrt_y(self, a: Any, when: Any = None) -> None:
        """√Y: X becomes −Z, and Z becomes X."""
        self._gate("SQRT_Y", [a], when)

    def sqrt_y_dag(self, a: Any, when: Any = None) -> None:
        """√Y†: X becomes Z, and Z becomes −X."""
        self._gate("SQRT_Y_DAG", [a], when)

    def c_xyz(self, a: Any, when: Any = None) -> None:
        """X becomes Y, Y becomes Z, and Z becomes X."""
        self._gate("C_XYZ", [a], when)

    def c_zyx(self, a: Any, when: Any = None) -> None:
        """Z becomes Y, Y becomes X, and X becomes Z."""
        self._gate("C_ZYX", [a], when)

    def cx(self, a: Any, b: Any, when: Any = None) -> None:
        """CX: X on b, if a is 1."""
        self._gate("CX", [a, b], when)

    def cy(self, a: Any, b: Any, when: Any = None) -> None:
        """CY: Y on b, if a is 1."""
        self._gate("CY", [a, b], when)

    def cz(self, a: Any, b: Any, when: Any = None) -> None:
        """CZ: Z on b, if a is 1."""
        self._gate("CZ", [a, b], when)

    def swap(self, a: Any, b: Any, when: Any = None) -> None:
        """SWAP: the two qubits change places."""
        self._gate("SWAP", [a, b], when)

    def abort(self) -> None:
        """Discards the shot."""
        self._add(Stop("abort", place=here()))

    def tick(self) -> None:
        """A time step is over. In the circuit this is TICK."""
        self._add(Stop("tick", place=here()))

    def call(self, other: Program, *given: Any, names: Sequence[str] = ()) -> Any:
        """Another program, such as ``b = t.call(teleport, a)``. It takes the qubits that it gets.

        Args:
            other: The program. If it is changed later, this changes nothing here.
            given: Its inputs.
            names: Names for what it returns. Without them, they are the names that it has there, or m1, m2, … if there is such a name already.

        Returns:
            What it returns: nothing, one `Value`, or several.
        """
        place = here()
        if not isinstance(other, Builder):
            raise TypeError(f"{other!r} is no program")
        if not other.ended:
            raise LanguageError(f"{other.title} has to say what it returns", place)
        self._use(other)
        inputs = [(n, t.type.name) for t in other.definition.parameters for n in t.names]
        trees, rest = list[Expression](), list(map(self._tree, given))
        for name, kind in inputs:
            if name in other.numbers:
                trees.append(Number(other.numbers[name]))
            elif rest:
                trees.append(rest.pop(0))
                if kind not in BITS:
                    self._known.pop(str(trees[-1]), None)  # the other program has it now
        name_, arguments = Name(other.title), (*trees, *rest)
        what = placed(Apply(name_, arguments) if arguments else name_, place)
        outputs = [(t.names[0], t.type.name not in BITS) for t in other.definition.outputs]
        if not outputs:
            self._add(Do(what, place=place))
            return None
        found = []
        for i, (own, qubit) in enumerate(outputs):
            name = names[i] if i < len(names) else own
            if i >= len(names) and name in self._known:
                name = self._free(own)
            found.append(self._new(name, qubit))
        self._add(Bind(tuple(found), what, place=place))
        values = tuple(Value(n, self) for n in found)  # type: ignore[arg-type]
        return values if len(values) > 1 else values[0]

    def append(self, steps: str) -> None:
        """Steps as text, such as ``"Z(b)^x ; X(b)^z"``. `program["x"]` gives the values of new names.

        A bit that Python has as a `Value` keeps its name: ``"m ← m ⊕ 1"`` is an error then, because this value would mean the new m.
        Without one, a name can be given again, and also in a loop such as ``"p ← 0 ; for i ∈ {0..4} { p ← p ⊕ s[i] }"``.
        """
        found = read(steps, "steps", "the steps")
        self._keep(found)
        for step in found:
            if isinstance(step, Return):
                self.returns(*(Value(name) for name in step.names))
            else:
                self._add(step)
                self._known.update(self._names([step]))

    def __getitem__(self, name: str) -> Value:
        """The value with this name."""
        there = {*self._known, *(n for t in self.definition.parameters for n in t.names)}
        if name not in there and name not in {n.split("[")[0] for n in there}:
            raise KeyError(f"there is no {name} in {self.title}")
        self._held.add(name)
        return Value(read(name, "target", "the name"), self)  # type: ignore[arg-type]

    # Blocks

    def when(self, condition: Any) -> AbstractContextManager[None]:
        """``with t.when(x):`` begins steps that happen only if this bit is 1."""
        place = here()
        return self._block(If(placed(self._tree(condition), place), (), place=place), "yes", {})

    def otherwise(self) -> AbstractContextManager[None]:
        """``with t.otherwise():`` stands directly after a block of `when`, and has the steps for the bit 0."""
        step, new = self._last
        if step is None:
            raise LanguageError("'otherwise' stands directly after a block of 'when'", here())
        return self._block(step, "no", new)

    @contextmanager
    def _block(self, step: If, branch: str, new: dict[str, bool]) -> Iterator[None]:
        """The steps of one branch of `step`. The other one has `new` names, which this one can have, too."""
        before, last, depth = dict(self._known), self._last, len(self._open)
        held = set(self._held)
        for name in new:
            self._known.pop(name, None)
        self._held -= set(new)
        self._open.append([])
        try:
            yield
        except BaseException:  # then it is as if this block had not been there
            del self._open[depth:]
            self._known, self._held, self._last = before, held, last
            raise
        steps = tuple(self._open.pop())
        own = {n: q for n, q in self._known.items() if n not in before}
        self._known |= new
        self._held |= held
        if branch == "no":  # it stands in the place of the step with one branch
            if self._open:
                self._open[-1].pop()
            else:
                self._change(body=self.definition.body[:-1])
        done = replace(step, **{branch: steps})  # type: ignore[arg-type]
        self._add(done)
        if branch == "yes":
            self._last = done, own
