"""DecoderIR: the language of the proved decoders, and its compiler to RV32IM machine code.

A program has 23 variables and a memory, all of them words of 32 bits. Its meaning is defined in
``written/lean/DecoderProof/IR.lean``, and the compiler is proved in ``Compile.lean``. This module has
the same programs, the same compiler and the same checks, so that a program can run without Lean.
The tests compare the machine code of both.

A program also has a text form, which :func:`parse` reads and :func:`show` writes::

    x3 ← mem[x4 + 1] ;
    while x3 < 10 {
      mem[x3] ← x3 · 2 ;
      x3 ← x3 + 1
    } ;
    check x3

``check`` ends the program without an answer if its value is zero. Every symbol has a second
spelling in ASCII, such as ``<-`` for ``←``. Between different operators there are parentheses.
Operators with ``±`` read words as numbers with a sign.

:mod:`scalerqec.decoder_text` adds names and parts for long programs.
:mod:`scalerqec.decoder_language` has a language for people, in which a decoder does not have to know
where something is in the memory.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import NoReturn

import numpy as np

from .language import reader as language
from .language.reader import ASCII, Signs, Token
from .language.source import LanguageError

SIZE = 1 << 32
"""Words are the numbers below this one."""
ANSWER = 15
"""The variable with the answer at the end. The compiler puts it into the register ``x24``."""
VARIABLES = 23
_HIGH, _LOW, _BOUND = (
    20,
    21,
    22,
)  # variables of `sandbox`: the turns that are left in two words, and the size of the memory

# operations by their names in Lean: the symbol, `funct3` and `funct7`
OPERATIONS = {
    "add": ("+", 0, 0),
    "sub": ("−", 0, 32),
    "mul": ("·", 0, 1),
    "and": ("&", 7, 0),
    "or": ("|", 6, 0),
    "xor": ("⊕", 4, 0),
    "sll": ("<<", 1, 0),
    "srl": (">>", 5, 0),
    "sra": (">>±", 5, 32),
    "ltu": ("<", 3, 0),
    "lt": ("<±", 2, 0),
}
SYMBOLS = {symbol: name for name, (symbol, _, _) in OPERATIONS.items()}


# ---------------------------------------------------------------- programs


@dataclass(frozen=True)
class Num:
    """A constant."""

    value: int


@dataclass(frozen=True)
class Var:
    """A variable."""

    number: int


@dataclass(frozen=True)
class At:
    """The word at an address."""

    address: Exp


@dataclass(frozen=True)
class Op:
    """An operation of :data:`OPERATIONS` on two words."""

    name: str
    left: Exp
    right: Exp


Exp = Num | Var | At | Op


@dataclass(frozen=True)
class Set:
    """Give a variable a value."""

    variable: int
    value: Exp


@dataclass(frozen=True)
class Store:
    """Write a value to an address."""

    address: Exp
    value: Exp


@dataclass(frozen=True)
class If:
    """The first block if the condition is not zero, otherwise the second one."""

    condition: Exp
    then: Block
    other: Block = ()


@dataclass(frozen=True)
class Loop:
    """The block again and again, as long as the condition is not zero."""

    condition: Exp
    body: Block


@dataclass(frozen=True)
class Check:
    """End the program without an answer if the condition is zero."""

    condition: Exp


Stmt = Set | Store | If | Loop | Check
Block = tuple[Stmt, ...]
"""Statements one after the other. In Lean this is ``p₁ ;; (p₂ ;; ...)``, and ``skip`` if empty."""


def value(name: str, a: int, b: int) -> int:
    """What an operation makes of two words: ``Op.eval`` in ``Machine.lean``."""
    a_, b_ = (x - SIZE if x >> 31 else x for x in (a, b))
    return {
        "add": lambda: a + b,
        "sub": lambda: a - b,
        "mul": lambda: a * b,
        "and": lambda: a & b,
        "or": lambda: a | b,
        "xor": lambda: a ^ b,
        "sll": lambda: a << b % 32,
        "srl": lambda: a >> b % 32,
        "sra": lambda: a_ >> b % 32,
        "ltu": lambda: int(a < b),
        "lt": lambda: int(a_ < b_),
    }[name]() % SIZE


# ---------------------------------------------------------------- text


SIGNS = Signs(
    re.compile(
        r"(?P<space>\s+|--[^\n]*)"
        r"|(?P<sign><-|->|\|->|:=|\|=|(?:>>|<=|>=|[≤≥<>])[~±]|<<|>>|<=|>=|!=|\.\."
        r"|[-−+^*·×&|⊕<>≤≥=≠≼←≔⊨∈∧∨¬.,;:/(){}\[\]→↦∀∃Σ∅∂⊥])"
        r"|(?P<number>0x[0-9a-fA-F]+|[0-9]+)"
        r"|(?P<superscript>[⁰¹²³⁴-⁹]+)"
        r"|(?P<word>(?:(?![⁰¹²³⁴-⁹])[^\W\d])(?:(?![⁰¹²³⁴-⁹])[\w'])*)"
    ),
    {
        **{second: sign for second, sign in ASCII.items() if second not in ("<", ">")},
        "->": "→",
        "forall": "∀",
        "exists": "∃",
        "Sum": "Σ",
        **{
            f"{second}{end}": f"{sign}±"
            for second, sign in (*zip("<>≤≥", "<>≤≥"), ("<=", "≤"), (">=", "≥"), (">>", ">>"))
            for end in "~±"
        },
    },
    (
        *("decoder", "def", "return", "if", "else", "while", "for", "max", "require", "check"),
        *("array", "bits", "names", "words", "numbers", "sandbox", "Graph", "Syndrome", "Memory"),
        *("assume", "ghost", "invariant"),
    ),
)
"""The signs of DecoderIR and of :mod:`scalerqec.decoder_language`. Only here ``<`` compares."""


class Reader(language.Reader):
    """What the readers of both languages have in common."""

    signs = SIGNS

    def fail(self, reason: str, token: Token | None = None) -> NoReturn:
        """An error at the next token, or at another one."""
        raise LanguageError(reason, (token or self.now).place)

    def one_of(self, *signs: str) -> str:
        """Goes on if one of these signs is there. Which one, or ""."""
        return next((sign for sign in signs if self.take(sign)), "")

    def constant(self) -> int:
        """A number, which must be a word of 32 bits."""
        token = self.now
        found = int(self.kind("number", "a number"), 0)
        if found >= SIZE:
            self.fail(f"{found} has more than 32 bits", token)
        return found

    def variable(self) -> Var:
        """``x0`` to ``x22``."""
        token = self.now
        name = self.kind("word", "a value")
        number = int(name[1:]) if re.fullmatch(r"x\d{1,2}", name) else VARIABLES
        if number >= VARIABLES:
            self.fail(f"the variables are x0 to x{VARIABLES - 1}, not {name!r}", token)
        return Var(number)


class _Plain(Reader):
    """Reads a program without names."""

    def block(self, end: str) -> Block:
        """Statements up to this sign, or up to the end of the text."""
        out: list[Stmt] = []
        while not (self.take(end) if end else self.now.kind == "end"):
            out.append(self.statement())
            if not self.take(";") and self.now.text != end:
                raise self.expected("';'")
        return tuple(out)

    def braces(self) -> Block:
        """Statements in braces."""
        self.need("{", "before the statements")
        return self.nested(lambda: self.block("}"))

    def statement(self) -> Stmt:
        """One statement."""
        if self.take("if"):
            condition, then = self.expression(), self.braces()
            return If(condition, then, self.braces() if self.take("else") else ())
        if self.take("while"):
            return Loop(self.expression(), self.braces())
        if self.take("check"):
            return Check(self.expression())
        start, place = self.now, self.atom()
        if not isinstance(place, (Var, At)):
            self.fail("only a variable or a word in the memory can get a value", start)
        self.need("←", "and the value")
        given = self.expression()
        return Set(place.number, given) if isinstance(place, Var) else Store(place.address, given)

    def expression(self) -> Exp:
        """One value, or an operation on two."""
        left = self.nested(self.atom)
        while sign := self.one_of(*SYMBOLS):
            left = Op(SYMBOLS[sign], left, self.nested(self.atom))
            if self.now.text in SYMBOLS:
                self.fail("write parentheses to say which operation comes first")
        return left

    def atom(self) -> Exp:
        """A number, a variable, a word in the memory, or something in parentheses."""
        if self.take("("):
            inner = self.expression()
            self.need(")", "that closes the parenthesis")
            return inner
        if self.now.kind == "number":
            return Num(self.constant())
        if self.take("mem"):
            self.need("[", "and an address")
            inner = self.expression()
            self.need("]", "after the address")
            return At(inner)
        return self.variable()


def parse(text: str) -> Block:
    """Read a program in the text form.

    Raises:
        LanguageError: if it is no program. The message has the line and the column.
    """
    return _Plain(text).block("")


def show_expression(e: Exp) -> str:
    """The text of an expression."""
    if isinstance(e, Num):
        return str(e.value) if e.value < 1 << 16 else hex(e.value)
    if isinstance(e, Var):
        return f"x{e.number}"
    if isinstance(e, At):
        return f"mem[{show_expression(e.address)}]"
    parts = [
        f"({show_expression(x)})" if isinstance(x, Op) else show_expression(x)
        for x in (e.left, e.right)
    ]
    return f"{parts[0]} {OPERATIONS[e.name][0]} {parts[1]}"


def show(p: Block, indent: str = "") -> str:
    """The text of a program, which :func:`parse` reads."""

    def block(q: Block) -> str:
        return f"{{\n{show(q, indent + '  ')}\n{indent}}}" if q else "{ }"

    lines = []
    for s in p:
        if isinstance(s, Set):
            lines.append(f"x{s.variable} ← {show_expression(s.value)}")
        elif isinstance(s, Store):
            lines.append(f"mem[{show_expression(s.address)}] ← {show_expression(s.value)}")
        elif isinstance(s, If):
            other = f" else {block(s.other)}" if s.other else ""
            lines.append(f"if {show_expression(s.condition)} {block(s.then)}{other}")
        elif isinstance(s, Loop):
            lines.append(f"while {show_expression(s.condition)} {block(s.body)}")
        else:
            lines.append(f"check {show_expression(s.condition)}")
    return " ;\n".join(indent + line for line in lines)


def lean(p: Block) -> str:
    """The program as a term of the type ``IR.Stmt``."""

    def exp(e: Exp) -> str:
        if isinstance(e, Num):
            return f"(.num {e.value})"
        if isinstance(e, Var):
            return f"(.var {e.number})"
        if isinstance(e, At):
            return f"(.at {exp(e.address)})"
        name = f"«{e.name}»" if e.name in ("and", "or", "xor") else e.name
        return f"(.op .{name} {exp(e.left)} {exp(e.right)})"

    def one(s: Stmt) -> str:
        if isinstance(s, Set):
            return f"(.set {s.variable} {exp(s.value)})"
        if isinstance(s, Store):
            return f"(.store {exp(s.address)} {exp(s.value)})"
        if isinstance(s, If):
            return f"(.ite {exp(s.condition)} {lean(s.then)} {lean(s.other)})"
        if isinstance(s, Loop):
            return f"(.loop {exp(s.condition)} {lean(s.body)})"
        return f"(.check {exp(s.condition)})"

    if not p:
        return ".skip"
    return "".join(f"(.seq {one(s)}\n" for s in p[:-1]) + one(p[-1]) + ")" * (len(p) - 1)


# ---------------------------------------------------------------- checks


def _reads(e: Exp) -> Iterator[Exp]:
    if isinstance(e, At):
        yield from _reads(e.address)
        yield e.address
    elif isinstance(e, Op):
        yield from _reads(e.left)
        yield from _reads(e.right)


def _inside(low: int, addresses: Iterator[Exp]) -> Block:
    """Checks that the addresses are inside the memory, which has at least ``low`` words."""
    return tuple(
        Check(Op("ltu", a, Var(_BOUND)))
        for a in addresses
        if not (isinstance(a, Num) and a.value < low)
    )


def _less(v: int) -> Set:
    return Set(v, Op("sub", Var(v), Num(1)))


_PAY = If(Var(_LOW), (), (Check(Var(_HIGH)), _less(_HIGH))), _less(_LOW)
"""Take one from the turns that are left, or refuse if there are none: ``pay`` in ``Safe.lean``."""


def _safe(p: Block, low: int) -> Block:
    out: list[Stmt] = []
    for s in p:
        if isinstance(s, Set):
            out += [*_inside(low, _reads(s.value)), s]
        elif isinstance(s, Store):
            out += [*_inside(low, _reads(s.address)), *_inside(low, _reads(s.value))]
            out += [*_inside(low, iter([s.address])), s]
        elif isinstance(s, If):
            out += _inside(low, _reads(s.condition))
            out.append(If(s.condition, _safe(s.then, low), _safe(s.other, low)))
        elif isinstance(s, Loop):
            again = _inside(low, _reads(s.condition))
            out += [*again, Loop(s.condition, (*_PAY, *_safe(s.body, low), *again))]
        else:
            out += [*_inside(low, _reads(s.condition)), s]
    return tuple(out)


def sandbox(p: Block, low: int, turns: int, total: int) -> Block:
    """The program with checks: it refuses instead of leaving its memory, and instead of taking too
    many turns in its loops. So it always ends: ``Stmt.sandbox`` and ``sandbox_runs`` in
    ``Safe.lean``.

    Args:
        p: The program. It must not use the variables 20, 21 and 22.
        low: The memory has at least so many words, so constant addresses below need no check.
        turns: The address of the number of turns that all loops may take together: its low word is there, and its high word
            comes next. So it is less than ``2^64``.
        total: The address of the number of words in the memory.
    """
    numbers = {_LOW: turns, _HIGH: turns + 1, _BOUND: total}
    return *(Set(v, At(Num(a))) for v, a in numbers.items()), *_safe(p, low)


# ---------------------------------------------------------------- the compiler


Ins = tuple  # an instruction: its name, then its registers and constants, as in `Machine.lean`


def _constant(d: int, n: int) -> list[Ins]:
    if n < 2048:
        return [("addi", d, 0, n)]
    low = n % 4096
    return [
        ("lui", d, (n + 2048) // 4096 * 4096 % SIZE),
        ("addi", d, d, low if low < 2048 else low + SIZE - 4096),
    ]


def _direct(e: Exp) -> bool:
    return isinstance(e, Var) or e == Num(0)


def _place(e: Exp, t: int) -> int:
    return 9 + e.number if isinstance(e, Var) else 0 if e == Num(0) else 1 + t


def _short(name: str, e: Exp) -> tuple[str, int] | None:
    """The form of an operation with a constant, if there is an instruction for it."""
    if not isinstance(e, Num) or name == "mul":
        return None
    k = e.value
    if name == "sub":
        return ("add", SIZE - k) if 0 < k <= 2048 else None
    return (name, k) if k < (32 if name in ("sll", "srl", "sra") else 2048) else None


def _near(e: Exp) -> int | None:
    return 4 * e.value if isinstance(e, Num) and e.value < 512 else None


def _code(e: Exp, d: int, t: int) -> list[Ins]:
    """Put a value into the register ``d``, with help of the registers from ``1 + t`` on."""
    if isinstance(e, Num):
        return _constant(d, e.value)
    if isinstance(e, Var):
        return [("or", d, 9 + e.number, 0)]
    if isinstance(e, At):
        near = _near(e.address)
        if near is not None:
            return [("lw", d, 0, near)]
        shift = ("slli", 1 + t, _place(e.address, t), 2)
        return [*_load(e.address, t), shift, ("lw", d, 1 + t, 0)]
    first, short = _load(e.left, t), _short(e.name, e.right)
    if short is not None:
        return [*first, (short[0] + "i", d, _place(e.left, t), short[1])]
    last = [] if _direct(e.right) else _code(e.right, 2 + t, 1 + t)
    return [*first, *last, (e.name, d, _place(e.left, t), _place(e.right, 1 + t))]


def _load(e: Exp, t: int) -> list[Ins]:
    return [] if _direct(e) else _code(e, 1 + t, t)


def _leave(far: bool, r: int, m: int) -> list[Ins]:
    """Skip the next ``m`` instructions if the register ``r`` is zero."""
    return [("beq", r, 0, 2), ("jump", 2), ("jump", m + 1)] if far else [("beq", r, 0, m + 1)]


def _translate(p: Block, far: bool) -> list[Ins]:
    """The instructions of a block. A check that fails becomes ``("stop",)`` or, if the end of the
    program can be far away, a jump there.
    """
    out: list[Ins] = []
    for s in p:
        if isinstance(s, Set):
            out += _code(s.value, 9 + s.variable, 0)
        elif isinstance(s, Store):
            near = _near(s.address)
            if near is not None:
                out += [*_load(s.value, 1), ("sw", 0, _place(s.value, 1), near)]
            else:
                out += [*_load(s.address, 0), ("slli", 1, _place(s.address, 0), 2)]
                out += [*_load(s.value, 1), ("sw", 1, _place(s.value, 1), 0)]
        elif isinstance(s, Check):
            r = _place(s.condition, 0)
            out += _load(s.condition, 0)
            out += [("beq", r, 0, 2), ("jump", 2), ("stop",)] if far else [("stop if zero", r)]
        else:
            first, r = _load(s.condition, 0), _place(s.condition, 0)
            body = _translate(s.then if isinstance(s, If) else s.body, far)
            first += _leave(len(body) >= 1000, r, len(body) + 1)
            if isinstance(s, If):
                other = _translate(s.other, far)
                out += [*first, *body, ("jump", len(other) + 1), *other]
            else:
                out += [*first, *body, ("jump", -len(first) - len(body))]
    return out


def instructions(p: Block) -> list[Ins]:
    """The instructions of a program: ``Stmt.instructions`` in ``Compile.lean``."""
    code = _translate(p, False)
    if len(code) >= 1000:
        code = _translate(p, True)
    stop = len(code) + 2
    for at, i in enumerate(code):
        if i[0] == "stop":
            code[at] = ("jump", stop - at)
        elif i[0] == "stop if zero":
            code[at] = ("beq", i[1], 0, stop - at)
    return [*code, ("addi", 1, 0, 1), ("ebreak",), ("addi", 1, 0, 0), ("ebreak",)]


def _registers(e: Exp) -> int:
    """How many registers a value needs while it is computed: ``Exp.fits`` in Lean."""
    if isinstance(e, Op):
        return max(1, _registers(e.left), 1 + _registers(e.right))
    if isinstance(e, At):
        return max(1, _registers(e.address))
    return 0 if isinstance(e, Var) else 1


def too_deep(s: Stmt) -> bool:
    """Whether the registers for values are not enough for this statement, without the blocks in it."""
    if isinstance(s, Store):
        return _registers(s.address) > 8 or _registers(s.value) > 7
    return _registers(s.value if isinstance(s, Set) else s.condition) > 8


TOO_DEEP = "an expression is too deep: give a part of it to a variable first"


def _fits(p: Block) -> None:
    """Check what ``Stmt.fits`` in Lean checks: there are enough registers, and no jump is too long."""

    def words(e: Exp) -> None:
        if isinstance(e, Var) and not 0 <= e.number < VARIABLES:
            raise ValueError(f"the variables are x0 to x{VARIABLES - 1}, not x{e.number}")
        if isinstance(e, Num) and not 0 <= e.value < SIZE:
            raise ValueError(f"{e.value} is no word of 32 bits")
        if isinstance(e, At):
            words(e.address)
        elif isinstance(e, Op):
            words(e.left)
            words(e.right)

    for s in p:
        if too_deep(s):
            raise ValueError(TOO_DEEP)
        if isinstance(s, Set):
            words(Var(s.variable))
            words(s.value)
        elif isinstance(s, Store):
            words(s.address)
            words(s.value)
        else:
            words(s.condition)
            if isinstance(s, If):
                _fits(s.then)
                _fits(s.other)
            elif isinstance(s, Loop):
                _fits(s.body)


def _encode(i: Ins) -> int:
    """The word of an instruction: ``encode`` in ``Machine.lean``."""
    name, *x = i
    if name == "ebreak":
        return 0x00100073
    if name == "lui":
        return 55 | x[0] << 7 | x[1]
    if name == "lw":
        return 3 | x[0] << 7 | 2 << 12 | x[1] << 15 | x[2] % 4096 << 20
    if name == "sw":
        k = x[2]
        return 35 | k % 32 << 7 | 2 << 12 | x[0] << 15 | x[1] << 20 | k % 4096 // 32 << 25
    if name == "beq":
        if not -1024 <= x[2] < 1024:
            raise ValueError("the program is too large: a branch would be too long")
        k = 4 * x[2] % 8192
        low, high = k >> 11 & 1 | (k >> 1 & 15) << 1, k >> 5 & 63 | k >> 12 << 6
        return 99 | low << 7 | x[0] << 15 | x[1] << 20 | high << 25
    if name == "jump":
        if not -262144 <= x[0] < 262144:
            raise ValueError("the program is too large: a jump would be too long")
        k = 4 * x[0] % 2097152
        return (
            111 | (k >> 12 & 255) << 12 | (k >> 11 & 1 | (k >> 1 & 1023) << 1 | k >> 20 << 11) << 20
        )
    constant = name.endswith("i")
    _, f, u = OPERATIONS[name.removesuffix("i")]
    d, a, b = x
    return (19 if constant else 51) | d << 7 | f << 12 | a << 15 | b % 4096 << 20 | u << 25


def compile_program(p: Block) -> np.ndarray:
    """The RV32IM machine code of a program, as 32-bit words: ``Stmt.words`` in ``Compile.lean``.

    Raises:
        ValueError: if the program needs too many registers, or if it is too large.
    """
    _fits(p)
    return np.array([_encode(i) for i in instructions(p)], dtype=np.uint32)


# ---------------------------------------------------------------- how long it takes


@dataclass(frozen=True)
class Pace:
    """How long a program of :func:`sandbox` takes at most: ``turn`` instructions for each turn of a
    loop, and ``first`` others.

    ``list`` has for each instruction how many follow at most up to the end or to the next turn, and what is known there
    about the turns that are left: ``Paces.mark`` in ``Paced.lean``. Lean checks this list with ``Paces.paced``. The theorem
    is ``sandbox_in_time``.
    """

    turn: int
    first: int
    list: list[tuple[int, int]] = field(repr=False)

    def steps(self, turns: int) -> int:
        """The largest number of instructions if all loops may take so many turns together."""
        return self.turn * turns + self.first


def pace(p: Block) -> Pace:
    """The pace of a program that comes from :func:`sandbox`."""
    code = instructions(p)
    high, low = 9 + _HIGH, 9 + _LOW
    takes = [i[0] == "addi" and i[1] == low for i in code]
    after: list[list[int]] = []
    for h, (name, *x) in enumerate(code):
        follow = [] if name == "ebreak" else [h + x[0]] if name == "jump" else [h + 1]
        after.append(follow + [h + x[2]] if name == "beq" else follow)

    def weights(turn: int) -> list[int] | None:
        """How many instructions follow, if this number is enough for each turn."""
        w = [0] * len(code)
        # each sweep gets the ways right that go backwards once more
        for _ in range(sum(takes) + 2):
            old = w[:]
            for h in range(len(code) - 1, 0, -1):
                most = 1 + max((w[t] for t in after[h]), default=0)
                w[h] = max(most - turn, 1) if takes[h] else most
            if w == old:
                return w
        return None

    turn, most = 1, len(code) + 1
    while turn < most:
        middle = (turn + most) // 2
        if weights(middle) is None:
            turn = middle + 1
        else:
            most = middle
    w = weights(turn)
    assert w is not None

    # what is known at each instruction, if all ways to it say the same: 1 where the low word is not 0, or one has been taken
    # from the high word for it, 2 where the low word is 0, 3 where the high one is not 0 then, and 0 for nothing
    marks: dict[int, int] = {2: 0}
    open_ = [2]
    while open_:
        h = open_.pop()
        name, *x = code[h]
        known = [marks[h]] * len(after[h])
        if name == "beq" and x[:2] == [low, 0]:
            known = [1, 2]
        elif name == "beq" and x[:2] == [high, 0] and marks[h] == 2:
            known = [3, 2]
        elif name == "addi" and x[0] in (low, high):
            known = [0 if x[0] == low else 1]
        for t, m in zip(after[h], known, strict=True):
            m = m if marks.get(t, m) == m else 0
            if marks.get(t) != m:
                marks[t] = m
                open_.append(t)
    return Pace(turn, w[2] + 2, [(x, marks.get(h, 0)) for h, x in enumerate(w)])
