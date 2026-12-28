"""Decoders as programs whose answers and running time Lean can prove.

A program is a list of branch-free instructions on 32-bit registers. Register 0 holds the syndrome
at the start, and the last bit of one register is the answer. Its running time is the number of
RV32I instructions if every register lives in memory: operands are loaded, the result is computed
and stored. Minimum-weight matching, belief propagation with ordered statistics decoding, and
Relay-BP are available. The first keeps the matching contract, and Lean proves it. The other two
compute with fixed-point numbers. With 14 fraction bits they gave the same answers as the packages
``ldpc`` and ``relay-bp`` with the same settings in all cases that were tried; settings whose
numbers might not fit into 32 bits are refused.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

TIME = {"imm": 3, "srl": 3, "sra": 3, "sel": 9}  # all others: 4


@dataclass
class WordProgram:
    """A straight-line program: ``(operation, target, operands...)``, and the register with the
    answer.
    """

    inputs: int
    code: list[tuple]
    out: int
    registers: int

    @property
    def time(self) -> int:
        """RV32I instructions per syndrome, for every syndrome."""
        return sum(TIME.get(i[0], 4) for i in self.code)

    def text(self) -> str:
        """The file for ``word_decoder``."""
        head = f"{self.inputs} {self.registers} {self.out}"
        return "\n".join([head, *(" ".join(map(str, i)) for i in self.code)]) + "\n"

    def __call__(self, syndromes: np.ndarray) -> np.ndarray:
        """Run the program on many syndromes, given as rows of bits."""
        x = np.asarray(syndromes, dtype=np.uint32) @ (
            np.uint32(1) << np.arange(self.inputs, dtype=np.uint32)
        )
        zero = np.zeros(len(x), dtype=np.uint32)
        r = {0: x.astype(np.uint32)}
        for op, d, *args in self.code:
            if op == "imm":
                r[d] = np.full(len(x), args[0], dtype=np.uint32)
                continue
            a = r.get(args[0], zero)
            if op in ("srl", "sra"):
                r[d] = (
                    a >> np.uint32(args[1])
                    if op == "srl"
                    else (a.astype(np.int32) >> args[1]).astype(np.uint32)
                )
                continue
            b = r.get(args[1], zero)
            if op == "add":
                r[d] = a + b
            elif op == "sub":
                r[d] = a - b
            elif op == "xor":
                r[d] = a ^ b
            elif op == "or":
                r[d] = a | b
            elif op == "and":
                r[d] = a & b
            elif op == "ltu":
                r[d] = (a < b).astype(np.uint32)
            elif op == "lt":
                r[d] = (a.astype(np.int32) < b.astype(np.int32)).astype(np.uint32)
            else:  # sel
                r[d] = np.where(a & 1, b, r.get(args[2], zero))
        return (r.get(self.out, zero) & 1).astype(np.uint8)


class Assembler:
    """Builds a program in single-assignment form. Value 0 is the syndrome."""

    def __init__(self) -> None:
        self.code: list[tuple] = [("input",)]
        self.constants: dict[int, int] = {}

    def put(self, *instruction) -> int:
        """Add an instruction. Returns the number of its value."""
        self.code.append(instruction)
        return len(self.code) - 1

    def imm(self, c: int) -> int:
        """The constant ``c``."""
        c &= 0xFFFFFFFF
        if c not in self.constants:
            self.constants[c] = self.put("imm", c)
        return self.constants[c]

    def add(self, a: int, b: int) -> int:
        """``a + b`` modulo 2^32."""
        return self.put("add", a, b)

    def sub(self, a: int, b: int) -> int:
        """``a - b`` modulo 2^32."""
        return self.put("sub", a, b)

    def xor(self, a: int, b: int) -> int:
        """Bitwise exclusive or."""
        return self.put("xor", a, b)

    def either(self, a: int, b: int) -> int:
        """Bitwise or."""
        return self.put("or", a, b)

    def both(self, a: int, b: int) -> int:
        """Bitwise and."""
        return self.put("and", a, b)

    def below(self, a: int, b: int, signed: bool = True) -> int:
        """1 if ``a < b``, else 0."""
        return self.put("lt" if signed else "ltu", a, b)

    def right(self, a: int, k: int, signed: bool = False) -> int:
        """Shift right by the constant ``k``."""
        return a if k == 0 else self.put("sra" if signed else "srl", a, ("k", k))

    def choose(self, c: int, a: int, b: int) -> int:
        """``a`` if the last bit of ``c`` is set, else ``b``."""
        return self.put("sel", c, a, b)

    def least(self, a: int, b: int) -> int:
        """The smaller one of two signed numbers."""
        return self.choose(self.below(a, b), a, b)

    def negate(self, a: int) -> int:
        """``-a`` modulo 2^32."""
        return self.sub(self.imm(0), a)

    def times(self, a: int, c: int) -> int:
        """``a * c`` for a small constant ``c``."""
        if c == 0:
            return self.imm(0)
        n, x, out = abs(c), a, None
        while n:
            if n & 1:
                out = x if out is None else self.add(out, x)
            n >>= 1
            if n:
                x = self.add(x, x)
        assert out is not None
        return self.negate(out) if c < 0 else out

    def parity(self, values: Sequence[int], start: int | None = None) -> int:
        """The exclusive or of all values, and of ``start`` if it is given."""
        out = start
        for x in values:
            out = x if out is None else self.xor(out, x)
        return self.imm(0) if out is None else out

    def finish(self, inputs: int, answer: int) -> WordProgram:
        """Drop dead code and give the values registers."""

        def reads(c: tuple) -> list[int]:
            return (
                [] if c[0] in ("imm", "input") else [a for a in c[1:] if not isinstance(a, tuple)]
            )

        live = [False] * len(self.code)
        live[answer] = True
        for i in range(len(self.code) - 1, -1, -1):
            if live[i]:
                for a in reads(self.code[i]):
                    live[a] = True
        last = {a: i for i, c in enumerate(self.code) if live[i] for a in reads(c)}
        last[answer] = len(self.code)
        register, top = {0: 0}, 1
        free = [] if 0 in last else [0]
        code = []
        for i, c in enumerate(self.code):
            if i == 0 or not live[i]:
                continue
            if c[0] == "imm":
                args = [c[1]]
            else:
                args = [a[1] if isinstance(a, tuple) else register[a] for a in c[1:]]
                free += [register[a] for a in set(reads(c)) if last[a] == i]
            if free:
                d = free.pop()
            else:
                d, top = top, top + 1
            register[i] = d
            code.append((c[0], d, *args))
            if i not in last:
                free.append(d)
        return WordProgram(inputs, code, register[answer], top)


@dataclass
class Checks:
    """A decoding problem: each column is a fault with the checks it flips, the observable, its
    probability, and the integer weight that PyMatching gives it.
    """

    checks: int
    columns: list[int]
    flips: list[int]
    probability: list[float]
    weight: list[int] = field(default_factory=list)


def _fits(size: int) -> int:
    """Refuse numbers that do not fit into a register."""
    if size >= 1 << 31:
        raise ValueError(
            "the numbers do not fit into 32 bits: use fewer fraction bits or iterations"
        )
    return size


class _MinSum:
    """Min-sum message passing in fixed-point arithmetic. ``size`` and ``room`` bound the absolute
    values of the messages and of the last posteriors.
    """

    def __init__(
        self, asm: Assembler, problem: Checks, factor: tuple[int, int], fraction_bits: int
    ):
        self.asm, self.problem, self.factor = asm, problem, factor
        self.rows = [
            [j for j, c in enumerate(problem.columns) if c >> i & 1] for i in range(problem.checks)
        ]
        self.at = [[i for i in range(problem.checks) if c >> i & 1] for c in problem.columns]
        self.one, zero = asm.imm(1), asm.imm(0)
        self.syndrome = [asm.right(0, i) for i in range(problem.checks)]
        self.odds = [round(math.log((1 - p) / p) * 2**fraction_bits) for p in problem.probability]
        self.prior = [asm.imm(x) for x in self.odds]
        self.done = self.answer = zero
        self.message: dict[tuple[int, int], int] = {}
        self.size: dict[tuple[int, int], int] = {}
        self.room = [_fits(abs(x)) for x in self.odds]

    def restart(self) -> None:
        self.message = {(i, j): self.prior[j] for i, row in enumerate(self.rows) for j in row}
        self.size = {(i, j): abs(self.odds[j]) for i, row in enumerate(self.rows) for j in row}

    def _measure(self, room: list[int]) -> None:
        """Update the bounds for a round with biases of at most ``room``."""
        a, b = self.factor
        to = {
            (i, j): (_fits(a * min((self.size[i, k] for k in row if k != j), default=1 << 24)) >> b)
            + 1
            for i, row in enumerate(self.rows)
            for j in row
        }
        self.room = [
            _fits(x + sum(to[i, j] for i in at)) for j, (x, at) in enumerate(zip(room, self.at))
        ]
        self.size = {(i, j): self.room[j] - x for (i, j), x in to.items()}

    def round(self, base: list[int], room: list[int]) -> list[int]:
        """One round with the biases ``base``, which are bounded by ``room``. Returns the posteriors
        and records the first solution.
        """
        self._measure(room)
        asm, to_column = self.asm, {}
        for i, row in enumerate(self.rows):
            negative = {j: asm.below(self.message[i, j], self.one) for j in row}
            size = {
                j: asm.choose(negative[j], asm.negate(self.message[i, j]), self.message[i, j])
                for j in row
            }
            sign = asm.parity([negative[j] for j in row], self.syndrome[i])
            ahead: list[int | None] = [None]
            for j in row:
                ahead.append(size[j] if ahead[-1] is None else asm.least(ahead[-1], size[j]))
            behind: list[int | None] = [None]
            for j in reversed(row):
                behind.append(size[j] if behind[-1] is None else asm.least(behind[-1], size[j]))
            behind.reverse()
            for k, j in enumerate(row):
                a, b = ahead[k], behind[k + 1]
                x = asm.least(a, b) if a is not None and b is not None else a if b is None else b
                if x is None:
                    x = asm.imm(1 << 24)
                if self.factor != (1, 0):
                    x = asm.right(asm.times(x, self.factor[0]), self.factor[1])
                to_column[i, j] = asm.choose(asm.xor(sign, negative[j]), asm.negate(x), x)
        posterior = []
        for j, at in enumerate(self.at):
            t = base[j]
            for i in at:
                t = asm.add(t, to_column[i, j])
            posterior.append(t)
            for i in at:
                self.message[i, j] = asm.sub(t, to_column[i, j])
        guess = [asm.below(x, self.one) for x in posterior]
        wrong = None
        for i, row in enumerate(self.rows):
            d = asm.parity([guess[j] for j in row], self.syndrome[i])
            wrong = d if wrong is None else asm.either(wrong, d)
        assert wrong is not None
        solved = asm.xor(asm.both(wrong, self.one), self.one)
        mine = asm.parity([g for g, f in zip(guess, self.problem.flips) if f])
        self.answer = asm.choose(self.done, self.answer, mine)
        self.done = asm.either(self.done, solved)
        return posterior


def _merge_sort(n: int) -> list[tuple[int, int]]:
    """The comparators of Batcher's odd-even merge sort."""
    out, p = [], 1
    while p < n:
        k = p
        while k >= 1:
            for j in range(k % p, n - k, 2 * k):
                for i in range(min(k, n - j - k)):
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        out.append((i + j, i + j + k))
            k //= 2
        p *= 2
    return out


def _ordered_statistics(
    asm: Assembler, problem: Checks, posterior: list[int], room: list[int]
) -> int:
    """The observable of the solution on the first independent columns, the least reliable ones
    first.
    """
    m, n = problem.checks, len(problem.columns)
    bits = max(1, (n - 1).bit_length())
    _fits((max(room) + 1) << bits)
    if m >= 31:
        raise ValueError("this program is for at most 30 checks")
    key = []
    for j, x in enumerate(posterior):  # ties are broken by the number of the column
        for _ in range(bits):
            x = asm.add(x, x)
        key.append(asm.add(x, asm.imm(j)))
    column = [asm.imm(c | f << m) for c, f in zip(problem.columns, problem.flips)]
    for a, b in _merge_sort(n):
        swap = asm.below(key[b], key[a])
        low = asm.choose(swap, key[b], key[a])
        key[a], key[b] = low, asm.sub(asm.add(key[a], key[b]), low)
        first = asm.choose(swap, column[b], column[a])
        column[a], column[b] = first, asm.xor(asm.xor(column[a], column[b]), first)
    one = asm.imm(1)
    basis: list[int | None] = [None] * m
    for c in column:
        for r in range(m):
            has = asm.right(c, r)
            old = basis[r]
            if old is None:
                new = asm.choose(has, c, asm.imm(0))
            else:
                new = asm.choose(asm.both(has, asm.below(old, one, signed=False)), c, old)
            basis[r] = new
            c = asm.choose(has, asm.xor(c, new), c)
    rest = 0
    for r in range(m):
        pivot = basis[r]
        assert pivot is not None
        rest = asm.choose(asm.right(rest, r), asm.xor(rest, pivot), rest)
    return asm.right(rest, m)


@dataclass(frozen=True)
class BpOsdProgram:
    """Belief propagation (parallel min-sum with the factor ``a / 2^b``), then ordered statistics
    decoding of order 0 if no iteration satisfied all checks. Like ``ldpc.BpOsdDecoder`` with
    ``ms_scaling_factor=0.625``.
    """

    iterations: int = 4
    factor: tuple[int, int] = (5, 3)
    fraction_bits: int = 14

    def program(self, problem: Checks) -> WordProgram:
        """The decoder for this problem, as a program."""
        asm = Assembler()
        bp = _MinSum(asm, problem, self.factor, self.fraction_bits)
        bp.restart()
        posterior: list[int] = []
        for _ in range(self.iterations):
            posterior = bp.round(bp.prior, [abs(x) for x in bp.odds])
        answer = asm.choose(
            bp.done, bp.answer, _ordered_statistics(asm, problem, posterior, bp.room)
        )
        return asm.finish(problem.checks, answer)


@dataclass(frozen=True)
class RelayBpProgram:
    """Relay belief propagation: legs of min-sum iterations with a memory of the last posterior.

    ``memory[r][j]`` is the memory strength of column ``j`` in leg ``r`` in units of ``1/8``; by
    default the first leg uses 1/8 everywhere and the others draw strengths between -2/8 and 5/8. If
    no leg converges, the answer of the first leg is returned, as ``relay-bp`` does.
    """

    iterations: tuple[int, ...] = (8, 8)
    memory: tuple[tuple[int, ...], ...] | None = None
    seed: int = 1
    fraction_bits: int = 14
    unit: int = field(default=3, repr=False)

    def strengths(self, columns: int) -> list[tuple[int, ...]]:
        """The memory strength of every column, one row for each leg."""
        if self.memory is not None:
            return list(self.memory)
        rng = np.random.default_rng(self.seed)
        others = [tuple(int(y) for y in rng.integers(-2, 6, columns)) for _ in self.iterations[1:]]
        return [(1,) * columns, *others]

    def program(self, problem: Checks) -> WordProgram:
        """The decoder for this problem, as a program."""
        asm = Assembler()
        bp = _MinSum(asm, problem, (1, 0), self.fraction_bits)
        memory = bp.prior
        bp.room = prior = [abs(x) for x in bp.odds]
        first = 0
        for leg, (iterations, strength) in enumerate(
            zip(self.iterations, self.strengths(len(problem.columns)))
        ):
            bp.restart()
            for _ in range(iterations):
                base = [
                    x
                    if y == 0 or m == x
                    else asm.add(x, asm.right(asm.times(asm.sub(m, x), y), self.unit, signed=True))
                    for x, m, y in zip(bp.prior, memory, strength)
                ]
                room = [
                    x + (_fits((m + x) * abs(y)) >> self.unit) + 1
                    for x, m, y in zip(prior, bp.room, strength)
                ]
                memory = bp.round(base, [_fits(x) for x in room])
            if leg == 0:
                first = bp.answer
        return asm.finish(problem.checks, asm.choose(bp.done, bp.answer, first))


def _sweep_order(checks: int, columns: list[int]) -> list[int]:
    """An order of the checks in which few of them are open at the same time: begun, but not
    finished.
    """
    near = [0] * checks
    for c in columns:
        for i in range(checks):
            if c >> i & 1:
                near[i] |= c
    best, order = None, []
    for first in range(checks):
        mine, done, open_, cost, d = [], 0, 0, 0, first
        while True:
            mine.append(d)
            cost += 2 ** (open_ | near[d] | 1 << d).bit_count()
            done |= 1 << d
            open_ = (open_ | near[d]) & ~done
            left = [i for i in range(checks) if not done >> i & 1]
            if not left:
                break
            d = min(
                left,
                key=lambda i: (((open_ | near[i] | 1 << i).bit_count(), not open_ >> i & 1, i)),
            )
        if best is None or cost < best:
            best, order = cost, mine
    return order


@dataclass(frozen=True)
class ViterbiProgram:
    """Minimum-weight decoding by dynamic programming.

    The program goes through the checks and keeps, for each parity of the checks that are still open
    and each value of the observable, the least weight of a correction. It keeps the matching
    contract, with the weights of PyMatching. The table doubles with each open check, so this is a
    decoder for small circuits.
    """

    def program(self, problem: Checks) -> WordProgram:
        """The decoder for this problem, as a program."""
        asm, m = Assembler(), problem.checks
        flip = 1 << m
        far = asm.imm(1 << 30)  # more than any correction weighs
        if len(problem.weight) != len(problem.columns) or 2 * sum(problem.weight) >= 1 << 32:
            raise ValueError("this program needs small integer weights")
        todo = [(c | f << m, w) for c, f, w in zip(problem.columns, problem.flips, problem.weight)]
        # what is flipped, and the weight; missing entries cannot be reached
        table: dict[int, int] = {0: asm.imm(0)}
        for d in _sweep_order(m, problem.columns):
            mine = [e for e in todo if e[0] >> d & 1]
            todo = [e for e in todo if not e[0] >> d & 1]
            for mask, w in sorted(mine, key=lambda e: e[0].bit_count()):
                more = {x ^ mask: asm.add(v, asm.imm(w)) for x, v in table.items()}
                table = {
                    x: asm.choose(asm.below(more[x], table[x], signed=False), more[x], table[x])
                    if x in table and x in more
                    else table.get(x, more.get(x, far))
                    for x in table | more
                }
            fired = asm.right(0, d)
            keys = {x & ~(1 << d) for x in table}
            table = {
                x: asm.choose(fired, table.get(x | 1 << d, far), table.get(x, far)) for x in keys
            }
        return asm.finish(m, asm.below(table.get(flip, far), table.get(0, far), signed=False))
