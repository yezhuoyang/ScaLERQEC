"""Checks a proof once more, line by line, from its text alone.

Lean has the last word about a proof. This is a second, small checker in Python, which refuses what Lean refuses. It
knows only what stands in the text for Lean (`scalerqec.logicalq._proof_text`), the products of Pauli operators, and the
conditions of the rules, which are the ones in ``Derivation.lean``. It shares nothing with the search for proofs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial, reduce
from typing import TypeAlias, TypeVar

from ._proof_text import (
    Abort,
    All,
    And,
    Anything,
    Assertion,
    Back,
    Bar,
    Bit,
    Bits,
    Cases,
    Certain,
    CheckOf,
    CircuitProof,
    CodeRows,
    Command,
    Cond,
    Const,
    Either,
    Fail,
    Fix,
    Fork,
    Gate,
    HAbort,
    HCases,
    HGate,
    HIf,
    HInit,
    HMeas,
    HNever,
    HPauli,
    HSeq,
    HShort,
    HSkip,
    Init,
    Is,
    Item,
    Known,
    Letters,
    Line,
    Lines,
    Meas,
    Minus,
    Negated,
    No,
    One,
    Op,
    Or,
    Part,
    Pauli,
    Place,
    Port,
    ProgramProof,
    Proof,
    Qubits,
    RecursiveProof,
    SharedProof,
    Sign,
    Signed,
    Statement,
    Step,
    Sum,
    Term,
    Tree,
    Two,
    Xor,
    size,
)

V = TypeVar("V")


class Refused(ValueError):
    """Something in the text is not right."""


def _ask(right: bool, what: str) -> None:
    if not right:
        raise Refused(what)


# Pauli operators

UNIT = Op(0, 0, 0)


def odd(bits: int) -> bool:
    return bits.bit_count() % 2 == 1


def mul(p: Op, q: Op) -> Op:
    """The product: Z and X on the same qubit change places with a sign."""
    return Op((p.a + q.a + 2 * odd(p.z & q.x)) % 4, p.x ^ q.x, p.z ^ q.z)


def commute(p: Op, q: Op) -> bool:
    return odd(p.x & q.z) == odd(p.z & q.x)


def minus(p: Op, yes: bool = True) -> Op:
    """−p, or p if not `yes`."""
    return Op((p.a + 2 * yes) % 4, p.x, p.z)


def product(some: Sequence[Op], which: int) -> Op:
    """The product of those whose digit in `which` is 1, in their order."""
    _ask(which < 1 << len(some), "a check is used that is not there")
    return reduce(mul, (p for i, p in enumerate(some) if which >> i & 1), UNIT)


def letter(kind: str, q: int) -> Op:
    return {"I": UNIT, "X": Op(0, 1 << q, 0), "Y": Op(1, 1 << q, 1 << q), "Z": Op(0, 0, 1 << q)}[
        kind
    ]


# Every gate is some quarter turns (1 − i·p)/√2, as in Gates.lean

_ONE_QUBIT = {
    "S": ["Z"],
    "SQRT_X": ["X"],
    "SQRT_Y": ["Y"],
    "S_DAG": ["−Z"],
    "SQRT_X_DAG": ["−X"],
    "SQRT_Y_DAG": ["−Y"],
    "H": ["Z", "X", "Z"],
    "C_XYZ": ["X", "Z"],
    "C_ZYX": ["−Z", "−X"],
}


def turns(gate: Gate) -> list[Op]:
    """The quarter turns of a gate, the first one first."""
    if gate.name in _ONE_QUBIT:
        (at,), signs = gate.qubits, _ONE_QUBIT[gate.name]
        return [minus(letter(s[-1], at), s[0] == "−") for s in signs]
    a, b = gate.qubits
    _ask(a != b, f"{gate.name} needs two qubits")
    if gate.name == "SWAP":
        return [t for pair in ((a, b), (b, a), (a, b)) for t in turns(Gate("CX", pair))]
    _ask(gate.name in ("CX", "CY", "CZ"), f"there is no gate {gate.name}")
    p, q = letter("Z", a), letter(gate.name[1], b)
    return [p, q, minus(mul(p, q))]


def turned(p: Op, b: Op) -> Op:
    """What `b` was before the quarter turn around `p`."""
    if commute(p, b):
        return b
    q = mul(p, b)
    return Op((q.a + 1) % 4, q.x, q.z)


def good(p: Op) -> bool:
    return mul(p, p) == UNIT


# Assertions. A sum of results is a number: its digit i is for the result i.


Wanted: TypeAlias = Assertion
Facts: TypeAlias = tuple[tuple[int, bool], ...]  # known sums, the newest one first


def put(a: Wanted, f: Callable[[int], tuple[bool, int]]) -> Wanted:
    """Every sum becomes a constant and another sum."""
    if isinstance(a, Is):
        yes, sign = f(a.sign)
        return Is(minus(a.op, yes), sign)
    if isinstance(a, Cases):
        yes, of = f(a.of)
        if not of:
            return put(a.yes if yes else a.no, f)
        parts = put(a.yes, f), put(a.no, f)
        return Cases(of, *(parts[::-1] if yes else parts))
    return a


def last(a: Wanted, N: int, value: bool) -> Wanted:
    """The result N, after which there is no other one, has this value."""
    return put(a, lambda m: (value and bool(m >> N & 1), m & ((1 << N) - 1)))


def known(a: Wanted, of: int, value: bool) -> Wanted:
    """The sum `of` has this value."""
    top = of.bit_length() - 1
    return put(a, lambda m: (value, m ^ of) if top >= 0 and m >> top & 1 else (False, m))


def split(of: int, a: Wanted, b: Wanted) -> Wanted:
    """`a` if the sum is 1, else `b`. As one operator, if that is possible."""
    if of == 0:
        return b
    a, b = known(a, of, True), known(b, of, False)
    if a == b:
        return a
    if isinstance(a, Is) and isinstance(b, Is) and a.sign == b.sign and a.op == minus(b.op):
        return Is(b.op, b.sign ^ of)
    return Cases(of, a, b)


def parity(N: int, on: Cond) -> tuple[bool, int] | None:
    """A condition about the first N results as a constant and one sum, if it is no more than that."""
    if isinstance(on, Sum):
        return False, on.of
    if isinstance(on, Back):
        return False, 1 << (N - 1 - on.k) if on.k < N else 0
    if isinstance(on, Negated):
        one = parity(N, on.of)
        return one and (not one[0], one[1])
    if isinstance(on, Xor) and (one := parity(N, on.a)) and (two := parity(N, on.b)):
        return one[0] ^ two[0], one[1] ^ two[1]
    return None


def branch(N: int, on: Cond, a: Wanted, b: Wanted) -> Wanted:
    """`a` if the condition is true for the first N results, else `b`."""
    if one := parity(N, on):
        return split(one[1], b, a) if one[0] else split(one[1], a, b)
    if isinstance(on, Negated):
        return branch(N, on.of, b, a)
    if isinstance(on, And):
        return branch(N, on.a, branch(N, on.b, a, b), b)
    if isinstance(on, Or):
        return branch(N, on.a, a, branch(N, on.b, a, b))
    assert isinstance(on, Xor)
    return branch(N, on.a, branch(N, on.b, b, a), branch(N, on.b, a, b))


def only(N: int, on: Cond, a: Wanted) -> Wanted:
    """`a` where the condition is true for the first N results. There is nothing to prove for all others."""

    def early(e: Cond) -> Cond:
        if isinstance(e, Sum):
            return Sum(e.of & ((1 << N) - 1))
        if isinstance(e, Back):
            return Sum(1 << (N - 1 - e.k) if e.k < N else 0)
        if isinstance(e, Negated):
            return Negated(early(e.of))
        return type(e)(early(e.a), early(e.b))

    return branch(0, early(on), a, Anything())


def under(facts: Facts, m: int) -> tuple[bool, int]:
    """With what is known, a sum is a constant and a sum about which nothing is known."""
    flip = False
    for of, value in reversed(facts):
        if m >> (of.bit_length() - 1) & 1:
            flip, m = flip ^ value, m ^ of
    return flip, m


def both(right: Callable[[Op, Op], bool], a: Wanted, w: Wanted, facts: Facts = ()) -> bool:
    """Whether `right` is true for the two operators, whatever the results are. Where `w` wants nothing, nothing is
    asked.
    """
    for one, other in ((a, None), (w, a)):
        if isinstance(one, Cases):
            yes, of = under(facts, one.of)
            parts = [(one.yes, True), (one.no, False)]
            if not of:
                parts = parts[not yes :][:1]
            return all(
                both(
                    right,
                    part if other is None else other,
                    w if other is None else part,
                    ((of, value ^ yes), *facts) if of else facts,
                )
                for part, value in parts
            )
    if isinstance(w, Anything):
        return True
    if not isinstance(a, Is) or not isinstance(w, Is):
        return False
    (f, i), (g, j) = under(facts, a.sign), under(facts, w.sign)
    return i == j and right(minus(a.op, f), minus(w.op, g))


def same(a: Wanted, w: Wanted) -> bool:
    return both(lambda p, q: p == q, a, w)


def seen(p: Op, value: bool, a: Op, b: Op) -> bool:
    """`p` is measured with this value: is `b` afterwards the same as `a` before?"""
    return commute(p, a) and b in (a, minus(mul(p, a), value))


def join(p: Op, u: Wanted, w: Wanted) -> Wanted:
    """What has to hold before `p` is measured: for `u` after the result 0, and `w` after the result 1."""
    if isinstance(u, Cases):
        yes, no = known(w, u.of, True), known(w, u.of, False)
        return split(u.of, join(p, u.yes, yes), join(p, u.no, no))
    if isinstance(w, Cases):
        return split(
            w.of,
            join(p, known(u, w.of, True), w.yes),
            join(p, known(u, w.of, False), w.no),
        )
    if isinstance(u, Fail) or isinstance(w, Fail):
        return Fail()
    if isinstance(u, Anything) and isinstance(w, Anything):
        return u
    if isinstance(u, Anything) or isinstance(w, Anything):  # one result is discarded
        value, only_ = isinstance(u, Anything), w if isinstance(u, Anything) else u
        assert isinstance(only_, Is)
        if seen(p, value, UNIT, only_.op):
            return Is(UNIT, only_.sign)
        return only_ if commute(p, only_.op) else Fail()

    def pick(b: Op, c: Op, sign: int) -> Wanted:
        for a in (b, mul(p, b)):
            if seen(p, False, a, b) and seen(p, True, a, c):
                return Is(a, sign)
        return Fail()

    return split(u.sign ^ w.sign, pick(minus(u.op), w.op, w.sign), pick(u.op, w.op, w.sign))


# Commands


def results(items: Iterable[Item]) -> int:
    return sum(map(size, items))


def padded(a: Wanted, N: int, k: int) -> Wanted:
    """The last k results after the first N are 0: they belong to the other branch."""
    for i in reversed(range(N, N + k)):
        a = last(a, i, False)
    return a


def back(c: Command, N: int, w: Wanted) -> Wanted:
    """What has to hold before the command, where N results are there, so that `w` holds afterwards."""
    if isinstance(c, Abort):
        return Anything()
    if isinstance(c, Gate):
        for p in reversed(turns(c)):
            w = each(w, partial(turned, p))
        return w
    if isinstance(c, Pauli):
        return each(w, lambda b: minus(b, not commute(c.op, b))) if good(c.op) else Fail()
    if isinstance(c, Fix):
        return branch(N, c.on, back(Pauli(c.op), N, w), w)
    if isinstance(c, Init):
        x = back(Fix(Back(0), letter("X", c.q)), N + 1, w)
        return back(Meas(letter("Z", c.q)), N, x)
    if isinstance(c, Meas):
        return join(c.op, last(w, N, False), last(w, N, True)) if good(c.op) else Fail()
    parts, wide = [], size(c)
    for on, commands in ((c.on, c.yes), (Negated(c.on), c.no)):
        own = sum(map(size, commands))
        parts.append(through(commands, N, padded(only(N, on, w), N + own, wide - own)))
    return branch(N, c.on, *parts)


def through(commands: Sequence[Command], N: int, w: Wanted) -> Wanted:
    """The same for several commands."""
    N += size(tuple(commands))
    for c in reversed(commands):
        N -= size(c)
        w = back(c, N, w)
    return w


def each(a: Wanted, f: Callable[[Op], Op]) -> Wanted:
    if isinstance(a, Is):
        return Is(f(a.op), a.sign)
    return Cases(a.of, each(a.yes, f), each(a.no, f)) if isinstance(a, Cases) else a


# Derivations


def item(step: Step) -> Item:
    """The commands of a line."""
    r = step.rule
    if isinstance(r, HInit):
        return (Init(r.q),)
    if isinstance(r, HMeas):
        return (Meas(r.op),)
    if isinstance(r, HPauli):
        return (Fix(r.on, r.op),)
    if isinstance(r, HAbort):
        return (Abort(),)
    if isinstance(r, HSkip):
        return ()
    if isinstance(r, HIf):
        return Fork(r.on, tuple(map(item, r.yes)), tuple(map(item, r.no)))
    return r.gates if isinstance(r, HGate) else r.commands


def lines(steps: Sequence[Step], N: int, after: Wanted) -> None:
    """Every line has to be right, from the first one, with N results before it, to `after` at the end."""
    for i, s in enumerate(steps):
        r, next_ = s.rule, steps[i + 1].rule.before if i + 1 < len(steps) else after
        own = item(s)
        if isinstance(r, HIf):
            assert isinstance(own, Fork)
            wide, starts = size(own), []
            for on, branch_, items in ((r.on, r.yes, own.yes), (Negated(r.on), r.no, own.no)):
                k = results(items)
                wanted = padded(only(N, on, next_), N + k, wide - k)
                lines(branch_, N, wanted)
                starts.append(branch_[0].rule.before if branch_ else wanted)
            right = same(r.before, branch(N, r.on, *starts))
            N += wide
        elif isinstance(r, HMeas):
            right = good(r.op) and all(
                both(partial(seen, r.op, v), r.before, last(next_, N, v)) for v in (False, True)
            )
            N += 1
        else:
            assert not isinstance(own, Fork)
            if isinstance(r, HGate):
                gates = bool(own) and all(isinstance(c, (Gate, Pauli)) for c in own)
                _ask(gates, "H-gate is only for gates")
            elif isinstance(r, HSeq):
                _ask(len(own) > 1, "H-seq is for several commands")
                gates = all(isinstance(c, (Gate, Pauli)) for c in own)
                _ask(not gates, "a line with nothing but gates is H-gate")
            right = same(r.before, through(own, N, next_))
            N += sum(map(size, own))
        _ask(right, f"this line is not right: {s.note}")


def within(a: Wanted, when: Sequence[Known]) -> Wanted:
    """`a` where these sums have these values."""
    for k in reversed(when):
        a = Cases(k.of, a, Anything()) if k.value else Cases(k.of, Anything(), a)
    return a


def definite(a: Wanted) -> bool:
    """Whether it says something for all results."""
    if isinstance(a, Cases):
        return definite(a.yes) and definite(a.no)
    return isinstance(a, Is)


@dataclass(frozen=True)
class Goal:
    """A ↦ B, for the results with `when`."""

    before: Op
    after: Assertion
    when: tuple[Known, ...] = ()


class Checker:
    """What is known while the theorems of a text are checked, one after the other."""

    def __init__(self, p: ProgramProof | SharedProof) -> None:
        self.p, self.circuit, self.free = p, whole(p), p.free
        self.lines: dict[str, Lines] = {}
        self.certain: dict[str, Certain] = {}
        self.flows: dict[str, Goal] = {}

    def new(self, name: str) -> None:
        """No name is there twice."""
        _ask(name not in {*self.lines, *self.certain, *self.flows}, f"{name} is there twice")

    def tree(self, t: Tree, goal: Goal) -> None:
        """One proof for all results, or one for each case."""
        given = self.p.given
        if isinstance(t, HCases):
            for value, part in ((True, t.yes), (False, t.no)):
                self.tree(part, replace(goal, when=(Known(t.of, value), *goal.when)))
            return
        _ask(definite(goal.after), "it says nothing for some results")
        if isinstance(t, HNever):
            _ask(t.by in self.certain, f"{t.by} is not there")
            c = self.certain[t.by]
            _ask({Known(c.of, not c.value), *c.when} <= {*goal.when}, f"{t.by} is about others")
            _ask(all(commute(s, goal.before) for s in given), "a check of the input is destroyed")
            return
        start, end = mul(goal.before, product(given, t.used)), within(goal.after, goal.when)
        _ask(t.start == start, "it does not begin with the operator of the specification")
        if isinstance(t, HShort):
            first = everything(self.circuit, self.free, end)
        else:
            _ask(t.name in self.lines, f"{t.name} is not there")
            steps = self.lines[t.name].steps
            _ask(tuple(map(item, steps)) == self.circuit, f"{t.name} is about another circuit")
            lines(steps, self.free, end)
            first = steps[0].rule.before if steps else end
        _ask(same(Is(start, 0), first), "the first line does not follow from the specification")


def everything(items: Sequence[Item], N: int, w: Wanted) -> Wanted:
    """What has to hold before a whole circuit."""
    N += results(items)
    for i in reversed(items):
        N -= size(i)
        if not isinstance(i, Fork):
            w = through(i, N, w)
            continue
        parts, wide = [], size(i)
        for on, inside in ((i.on, i.yes), (Negated(i.on), i.no)):
            k = results(inside)
            parts.append(everything(inside, N, padded(only(N, on, w), N + k, wide - k)))
        w = branch(N, i.on, *parts)
    return w


# What the specification says


def named(kind: type[V], port: int, ports: Sequence[Port]) -> V:
    """What has this number, if it is a name for qubits, or for bits."""
    found = ports[port]
    if not isinstance(found, kind):
        raise Refused("this name is for something else")
    return found


def part(p: Place, every: Sequence[V]) -> Sequence[V]:
    """All qubits or bits of a name, or one of them."""
    return every if isinstance(p, All) else [every[p.at]]


def moved(p: Op, qubits: Sequence[int]) -> Op:
    """An operator of a code, on the qubits of a block."""

    def spread(bits: int) -> int:
        return sum(1 << q for i, q in enumerate(qubits) if bits >> i & 1)

    return Op(p.a, spread(p.x), spread(p.z))


class Meaning:
    """What the terms of a specification are: operators, and conditions for their signs."""

    def __init__(self, ports: Sequence[Port], codes: Mapping[int, CodeRows]) -> None:
        self.ports, self.codes = ports, codes

    def bit(self, e: Term) -> Cond:
        if isinstance(e, Const):
            return Negated(Sum(0)) if e.value else Sum(0)
        if isinstance(e, Bit):
            some = part(e.of, named(Bits, e.of.of, self.ports).bits)
            _ask(len(some) == 1, "a place in a condition is one bit")
            return some[0]
        if isinstance(e, No):
            return Negated(self.bit(e.of))
        assert isinstance(e, Two)
        a, b = self.bit(e.a), self.bit(e.b)
        if e.sign in ("and", "or"):
            return And(a, b) if e.sign == "and" else Or(a, b)
        _ask(e.sign in ("xor", "eq", "ne"), "this is no condition")
        return Negated(Xor(a, b)) if e.sign == "eq" else Xor(a, b)

    def rows(self, port: int) -> tuple[CodeRows, tuple[int, ...]]:
        of = named(Qubits, port, self.ports)
        if of.code is None:
            raise Refused(f"{of.name} is no block of a code")
        return self.codes[of.code], of.qubits

    def term(self, e: Term) -> tuple[Op, Cond]:
        """The operator, and the condition for a minus sign."""
        if isinstance(e, One):
            return UNIT, Sum(0)
        if isinstance(e, Sign):
            return UNIT, self.bit(e.on)
        if isinstance(e, Minus):
            p, sign = self.term(e.of)
            return minus(p), sign
        if isinstance(e, Letters):
            at = [q for p in e.places for q in part(p, named(Qubits, p.of, self.ports).qubits)]
            _ask(len(at) == len(e.letters), "there is one letter for each qubit")
            each_ = (letter(p, q) for p, q in zip(e.letters, at))
            return reduce(mul, each_, UNIT), Sum(0)
        if isinstance(e, Bar):
            code, qubits = self.rows(e.port)
            x, z = (moved(row[e.number or 0], qubits) for row in (code.X, code.Z))
            y = mul(x, z)
            return {"x": x, "z": z, "y": Op((y.a + 1) % 4, y.x, y.z)}[e.letter], Sum(0)
        if isinstance(e, CheckOf):
            code, qubits = self.rows(e.port)
            return moved(code.S[e.number], qubits), Sum(0)
        assert isinstance(e, Two)
        _ask(e.sign == "mul", "this is no operator")
        (p, f), (q, g) = self.term(e.a), self.term(e.b)
        return mul(p, q), Xor(f, g)

    @property
    def checks(self) -> list[Op]:
        """The checks of all blocks, if the type says that they are 1."""
        return [
            moved(p, port.qubits)
            for port in self.ports
            if isinstance(port, Qubits) and port.code is not None and port.signs == ""
            for p in self.codes[port.code].S
        ]

    @property
    def signed(self) -> list[Term]:
        """What the types say about all others: ``(−1)^s[i]·S[i](q)``, where the name s has one bit for each check."""
        found = list[Term]()
        for q, port in enumerate(self.ports):
            if isinstance(port, Qubits) and port.code is not None and isinstance(port.signs, int):
                number = len(self.codes[port.code].S)
                _ask(
                    len(named(Bits, port.signs, self.ports).bits) == number,
                    "one bit for each check",
                )
                found += [
                    Two("mul", Sign(Bit(Part(port.signs, i))), CheckOf(i, q)) for i in range(number)
                ]
        return found


def promised(p: Statement, N: int, t: Term) -> Goal:
    """``1 ↦ t`` as a flow, for a circuit with N results."""
    b, on = Meaning(p.outputs, {c.number: c for c in p.codes}).term(t)
    return Goal(UNIT, branch(N, on, Is(minus(b), 0), Is(b, 0)))


def told(p: Statement) -> list[Op]:
    """The checks of the blocks at the beginning whose signs go in: the sign of the check i is the bit i."""
    before = Meaning(p.inputs, {c.number: c for c in p.codes})
    bits = [b for port in p.inputs if isinstance(port, Bits) for b in port.bits]
    checks = [before.term(t) for t in before.signed]
    every = [Sum(1 << i) for i in range(p.known)]
    _ask(
        [_only(sign) for _, sign in checks] == every[len(every) - len(checks) :],
        "the sign of a check is another bit",
    )
    _ask(sorted(_only(b).of for b in bits) == [s.of for s in every], "a bit has two names, or none")
    return [op for op, _ in checks]


def _only(e: Cond) -> Sum:
    """A condition that is one result."""
    if isinstance(e, Xor) and e.b == Sum(0):
        return _only(e.a)
    if not isinstance(e, Sum):
        raise Refused("this is not one bit")
    return e


def whole(p: CircuitProof) -> tuple[Item, ...]:
    """The circuit after the measurements of these checks."""
    return (*((Meas(s),) for s in told(p)), *p.circuit)


def specified(p: Statement, N: int) -> dict[int, Goal]:
    """The lines of the specification as flows, by their numbers, for a circuit with N results. If bits go in, the sign of
    the left side is a part of the right side.
    """
    codes = {c.number: c for c in p.codes}
    before, after = Meaning(p.inputs, codes), Meaning(p.outputs, codes)
    found = {}
    for line in p.lines:
        a, sign = before.term(line.before)
        turn = _zero(sign)
        b, on = after.term(line.after)
        if p.known:
            on = Xor(on, Negated(sign) if turn else sign)
        found[line.number] = Goal(minus(a, turn), branch(N, on, Is(minus(b), 0), Is(b, 0)))
    _ask(p.spec == tuple(f"line{line.number}" for line in p.lines), "a line is missing in `spec`")
    _ask(len(codes) == len(p.codes) and len(found) == len(p.lines), "a name is there twice")
    every = [product(p.wanted, m) for m in p.products]
    _ask(every == after.checks, "a check of the result is missing")
    return found


def _zero(e: Cond) -> bool:
    """The value of a condition if all bits are 0."""
    if isinstance(e, (Sum, Back)):
        return False
    if isinstance(e, Negated):
        return not _zero(e.of)
    a, b = _zero(e.a), _zero(e.b)
    return a and b if isinstance(e, And) else a or b if isinstance(e, Or) else a != b


def check(p: Proof) -> dict[str, Goal]:
    """Checks every line and every rule, and that all of it together is about the program and its specification.

    Returns:
        What each theorem says, by its name.

    Raises:
        Refused: If something is not right.
    """
    try:
        if isinstance(p, RecursiveProof):
            found = _every(p)
        else:
            found = _one(p) if isinstance(p, ProgramProof) else _shared(p)
            # the checks of the input are those of its blocks, in their order
            every = iter(Meaning(p.inputs, {c.number: c for c in p.codes}).checks)
            _ask(all(s in every for s in p.given), "`given` has something that is no check")
            _ask(p.free == p.known - len(told(p)), "another number of bits is there before")
        printed(p)
    except Refused:
        raise
    except (LookupError, ValueError):
        raise Refused("something is used that is not there") from None
    return found


def _one(p: ProgramProof) -> dict[str, Goal]:
    N = p.free + results(whole(p))
    checker, sides = Checker(p), specified(p, N)
    _ask(list(p.start) == told(p), "other checks are measured first")
    _stay(p, sides)
    for t in p.theorems:
        checker.new(t.name)
        if isinstance(t, Lines):
            checker.lines[t.name] = t
            continue
        if isinstance(t, Certain):
            goal = Goal(minus(UNIT, t.value), Is(UNIT, t.of), t.when)
        elif isinstance(t.ends, Line):
            _ask(t.ends.before == t.ends.after, "two sides that do not belong together")
            goal = sides[t.ends.before]
        elif isinstance(t.ends, Signed):
            goal = promised(p, N, t.ends.after)
        else:
            goal = Goal(UNIT, t.ends.after)
        checker.tree(t.proof, goal)
        if isinstance(t, Certain):
            checker.certain[t.name] = t
        else:
            checker.flows[t.name] = goal
    for names, goals in (
        (p.checks, [Goal(UNIT, Is(s, 0)) for s in p.wanted]),
        (p.signs, [promised(p, N, t) for t in _signed(p)]),
        (p.flows, [sides[line.number] for line in p.lines]),
    ):
        _ask([checker.flows.get(n) for n in names] == goals, "a proof is missing")
    return checker.flows


def _stay(p: Statement, sides: Mapping[int, Goal]) -> None:
    """No left side changes a check whose sign goes in."""
    some = [commute(s, goal.before) for s in told(p) for goal in sides.values()]
    _ask(all(some), "a line changes the sign of a check that goes in")


def _signed(p: Statement) -> list[Term]:
    """The checks of the result that have a sign."""
    return Meaning(p.outputs, {c.number: c for c in p.codes}).signed


def _shared(p: SharedProof) -> dict[str, Goal]:
    """The lines that go through the circuit together. Here it is one after the other."""
    circuit = whole(p)
    N = p.free + results(circuit)
    sides = specified(p, N)
    _ask(p.plan == circuit, "the plan is about another circuit")
    _stay(p, sides)
    for ports, firsts in ((p.inputs, p.first), (p.outputs, p.last)):
        _ask(firsts == tuple(map(_first, ports)), "a block begins with another qubit")
    goals = {f"check{k}": Goal(UNIT, Is(s, 0)) for k, s in enumerate(p.wanted, 1)}
    goals |= {f"sign{k}": promised(p, N, t) for k, t in enumerate(_signed(p), 1)}
    goals |= {f"flow{k}": sides[line.number] for k, line in enumerate(p.lines, 1)}
    _ask(len(goals) == len(p.rows) == len(p.used), "a line is missing")
    for (name, goal), row, used in zip(goals.items(), p.rows, p.used):
        after = Is(row.after, row.sign)
        _ask(same(goal.after, after), f"{name} ends with something else")
        _ask(
            row.before == mul(goal.before, product(p.given, used)),
            f"{name} begins with something else",
        )
        _ask(same(Is(row.before, 0), everything(circuit, p.free, after)), f"{name} is not right")
    return goals


def _first(p: Port) -> int | None:
    """The first qubit of a block, if the others follow it."""
    if isinstance(p, Bits) or p.code is None:
        return None
    first = p.qubits[0]
    return first if p.qubits == tuple(range(first, first + len(p.qubits))) else None


# Recursion


def own(items: Iterable[Item | Command], N: int) -> bool:
    """Whether all conditions use only results of this turn. N of them are there before."""

    def cond(e: Cond, k: int) -> bool:
        if isinstance(e, Sum):
            return e.of == 0
        if isinstance(e, Back):
            return e.k < k
        return cond(e.of, k) if isinstance(e, Negated) else cond(e.a, k) and cond(e.b, k)

    for i in items:
        if isinstance(i, tuple):
            if not own(i, N):
                return False
            N += results([i])
            continue
        if isinstance(i, (Fix, Either, Fork)) and not cond(i.on, N):
            return False
        if isinstance(i, (Either, Fork)) and not (own(i.yes, N) and own(i.no, N)):
            return False
        N += size(i)
    return True


def _every(p: RecursiveProof) -> dict[str, Goal]:
    """H-rec: the lines for 0, and one turn that uses the flow itself for the number before."""
    sides, found = specified(p, 0), {}
    zero = [Goal(UNIT, Is(s, 0)) for s in p.wanted]
    wanted = [*sides.values(), *zero]
    _ask([t.k for t in p.theorems] == [*range(1, len(wanted) + 1)], "a proof is missing")
    _ask(p.flows == tuple(sides) == tuple(range(1, len(sides) + 1)), "a proof is missing")
    _ask(p.checks == tuple(range(len(sides) + 1, len(wanted) + 1)), "a proof is missing")
    codes = {c.number: c for c in p.codes}
    _ask(not Meaning(p.inputs, codes).checks and not _signed(p), "a block with known checks")
    _ask(not told(p), "bits go in")
    N = results(p.first)
    _ask(own(p.zero, 0) and own(p.first, 0), "a condition uses other results")
    _ask(own([Fork(p.on, p.more, p.rest)], N), "a condition uses other results")
    for t, goal in zip(p.theorems, wanted):
        a, b = Is(goal.before, 0), goal.after
        _ask(Goal(t.before, t.after) == goal and isinstance(b, Is) and not b.sign, "another flow")
        for steps, items in (
            (t.base, p.zero),
            (t.first, p.first),
            (t.more, p.more),
            (t.rest, p.rest),
        ):
            _ask(tuple(map(item, steps)) == items, "this is about another circuit")
        _ask(t.on == p.on, "this is about another circuit")
        for steps, start, end in ((t.base, a, b), (t.first, a, t.middle)):
            lines(steps, 0, end)
            _ask((steps[0].rule.before if steps else end) == start, "it begins with something else")
        starts = []
        for on, steps, end in ((p.on, t.more, a), (Negated(p.on), t.rest, b)):
            end = only(N, on, end)
            lines(steps, N, end)
            starts.append(steps[0].rule.before if steps else end)
        _ask(same(t.middle, branch(N, p.on, *starts)), f"this line is not right: {t.note}")
        found[f"flow{t.k}"] = goal
    return found


# What people get, printed again from what is proved. The rules are the ones in Text.lean.


class Printer:
    """Prints a circuit in the language of Stim, with the names of the results."""

    def __init__(self, names: Mapping[int, str]) -> None:
        self.names = names

    def sum(self, some: Iterable[int]) -> tuple[str, str]:
        found = [self.names.get(i, "?") for i in some]
        return " ^ ".join(found) or "0", "^" * (len(found) > 1)

    def condition(self, e: Cond, N: int) -> tuple[str, str]:
        """A condition where N results are there, and the sign between its parts."""
        if isinstance(e, Sum):
            return self.sum(i for i in range(e.of.bit_length()) if e.of >> i & 1)
        if isinstance(e, Back):
            return self.sum([N - 1 - e.k])
        if isinstance(e, Negated):
            text, sign = self.condition(e.of, N)
            return f"!({text})" if sign else f"!{text}", ""
        own = {And: "&", Or: "|", Xor: "^"}[type(e)]
        parts = [self.condition(x, N) for x in (e.a, e.b)]
        return f" {own} ".join(f"({x})" if s not in ("", own) else x for x, s in parts), own

    def measure(self, p: Op, result: int) -> list[str]:
        name = self.names.get(result)
        front, on = f"{name} = " if name else "", letters(p)
        minus_ = (p.a - sum(x == "Y" for x, _ in on)) % 4
        _ask(minus_ in (0, 2), "this is not measured")
        sign = "!" * (minus_ == 2)
        if not on:
            return [f"LET {name} = {minus_ // 2}"] if name else []
        if len(on) == 1:
            ((kind, q),) = on
            return [f"{front}M{kind.replace('Z', '')} {sign}{q}"]
        return [f"{front}MPP {sign}{'*'.join(f'{x}{q}' for x, q in on)}"]

    def lines(self, items: Sequence[Item | Command], N: int) -> list[str]:
        out: list[str] = []
        for i in items:
            if isinstance(i, tuple):
                out += self.lines(i, N)
                N += results([i])
                continue
            out += self.line(i, N)
            N += size(i)
        return out

    def line(self, c: Command | Fork, N: int) -> list[str]:
        if isinstance(c, Gate):
            return [" ".join([c.name, *map(str, c.qubits)])]
        if isinstance(c, Pauli):
            return [f"{x} {q}" for x, q in letters(c.op)]
        if isinstance(c, Meas):
            return self.measure(c.op, N)
        if isinstance(c, Init):
            _ask(N not in self.names, "the result of a reset has a name")
            return [f"R {c.q}"]
        if isinstance(c, Abort):
            return ["DISCARD IF 1"]
        yes, no = ((Pauli(c.op),), ()) if isinstance(c, Fix) else (c.yes, c.no)
        sides = []
        for own in (yes, no):
            k = sum(size(i) if not isinstance(i, tuple) else results([i]) for i in own)
            zeros = (self.names.get(i) for i in range(N + k, N + size(c)))
            sides.append([*self.lines(own, N), *(f"LET {name} = 0" for name in zeros if name)])
        inside = [[f"    {row}" for row in side] for side in sides]
        head = f"IF {self.condition(c.on, N)[0]} {{"
        return [head, *inside[0], *(["} ELSE {", *inside[1]] if inside[1] else []), "}"]

    def port(self, p: Port, codes: Mapping[int, CodeRows], ports: Sequence[Port]) -> str:
        """``b = 1``, or ``c : Five = 2, 3, 4, 5, 6``. In ``c : Five[s]``, s is one of the ports."""
        if isinstance(p, Bits):
            wide = f" ({p.columns} columns)" * bool(p.columns)
            return f"{p.name}{wide} = {', '.join(self.condition(b, 0)[0] for b in p.bits)}"
        kind = "" if p.code is None else f" : {codes[p.code].name}"
        if p.signs != "":
            kind += f"[{ports[p.signs].name if isinstance(p.signs, int) else '?'}]"
        return f"{p.name}{kind} = {', '.join(map(str, p.qubits))}"


def letters(p: Op) -> list[tuple[str, int]]:
    """The letters of an operator, and their qubits."""
    kinds = [None, "X", "Z", "Y"]
    rows = (
        (kinds[(p.x >> q & 1) + 2 * (p.z >> q & 1)], q) for q in range((p.x | p.z).bit_length())
    )
    return [(x, q) for x, q in rows if x]


def spelled(e: Term, names: Sequence[str], columns: Sequence[int] = ()) -> tuple[str, str, int]:
    """A term as people read it, the sign between its parts, and how strongly this sign binds. `columns` has the number of
    columns for every name that is a table, and 0 for the others.
    """

    def place(p: Place) -> str:
        if isinstance(p, All):
            return names[p.of]
        wide = columns[p.of] if columns else 0
        return f"{names[p.of]}[{f'{p.at // wide}, {p.at % wide}' if wide else p.at}]"

    def inside(x: Term, level: int, same_sign: str = "") -> str:
        text, sign, own = spelled(x, names, columns)
        return text if own >= level or same_sign and sign == same_sign else f"({text})"

    if isinstance(e, One):
        return "1", "", 9
    if isinstance(e, Const):
        return str(int(e.value)), "", 9
    if isinstance(e, Bit):
        return place(e.of), "", 9
    if isinstance(e, (No, Minus)):
        return f"{'¬' if isinstance(e, No) else '−'}{inside(e.of, 7)}", "", 7
    if isinstance(e, Sign):
        if isinstance(e.on, Const):
            return f"(−1){'¹' if e.on.value else '⁰'}", "", 8
        return f"(−1)^{inside(e.on, 9)}", "", 8
    if isinstance(e, Letters):
        return f"{''.join(e.letters)}({', '.join(map(place, e.places))})", "", 9
    if isinstance(e, Bar):
        number = "" if e.number is None else f"[{e.number}]"
        return f"{ {'x': 'X̄', 'y': 'Ȳ', 'z': 'Z̄'}[e.letter] }{number}({names[e.port]})", "", 9
    if isinstance(e, CheckOf):
        return f"S[{e.number}]({names[e.port]})", "", 9
    sign, level = {
        "mul": ("·", 6),
        "and": (" ∧ ", 2),
        "or": (" ∨ ", 2),
        "xor": (" ⊕ ", 2),
        "eq": (" = ", 4),
        "ne": (" ≠ ", 4),
    }[e.sign]
    left = inside(e.a, level + (level != 6), sign)
    return f"{left}{sign}{inside(e.b, level + 1)}", sign, level


def printed(p: Proof) -> None:
    """The circuit, the names and the specification that people get are the ones in the proof."""
    names = {r.number: r.name for r in p.results}
    _ask(len(set(names.values())) == len(names) == len(p.results), "a name is there twice")
    printer, codes = Printer(names), {c.number: c for c in p.codes}
    if not isinstance(p, RecursiveProof):
        _ask(tuple(printer.lines(p.circuit, p.known)) == p.reads, "this is another circuit")
    for ports, texts in ((p.inputs, p.ins), (p.outputs, p.outs)):
        _ask(tuple(printer.port(x, codes, ports) for x in ports) == texts, "these are other names")
        qubits = [q for x in ports if isinstance(x, Qubits) for q in x.qubits]
        _ask(len(set(qubits)) == len(qubits), "a qubit is there twice")
    sides = [
        ([x.name for x in ports], [x.columns if isinstance(x, Bits) else 0 for x in ports])
        for ports in (p.inputs, p.outputs)
    ]
    rows = zip(p.lines, p.says, strict=len(p.lines) == len(p.says))
    _ask(len(p.lines) == len(p.says), "a line of the specification is missing")
    for line, text in rows:
        both_ = (spelled(e, *side)[0] for e, side in zip((line.before, line.after), sides))
        _ask(" ↦ ".join(both_) == text, "this is another specification")


__all__ = ["Refused", "check"]
