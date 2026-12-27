"""What has to hold before a command, so that something holds afterwards.

The same calculation as ``Derivation.lean``, in Python: it finds the lines of a derivation, or says
where there are none. Nothing here has to be trusted, because Lean checks the lines that it finds.

An `Assertion` says what holds at a place in a program: a Pauli operator with a sign that depends on
results (`Is`), something else in each of two cases (`Cases`), nothing because the shot will be discarded
(`ANY`), or that nothing can help (`Fail`). Results have the numbers 0, 1, 2, ..., and a sum (XOR) of
results is the number with these bits.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import TypeAlias


@dataclass(frozen=True)
class Word:
    """The Pauli operator i^a X^x Z^z. Bit q of `x` and `z` belongs to the qubit q."""

    a: int = 0
    x: int = 0
    z: int = 0

    def __mul__(self, other: Word) -> Word:
        turned = 2 * ((self.z & other.x).bit_count() % 2)
        return Word((self.a + other.a + turned) % 4, self.x ^ other.x, self.z ^ other.z)

    def times(self, turns: int) -> Word:
        """i^turns times this operator."""
        return replace(self, a=(self.a + turns) % 4)

    def __neg__(self) -> Word:
        return self.times(2)

    def commutes(self, other: Word) -> bool:
        return ((self.z & other.x).bit_count() + (other.z & self.x).bit_count()) % 2 == 0

    @property
    def observable(self) -> bool:
        """Whether its square is 1. If not, it cannot be measured."""
        return self * self == Word()

    @property
    def qubits(self) -> int:
        """The qubits where it does something, as the bits of a number."""
        return self.x | self.z

    def letter(self, qubit: int) -> str:
        return "IXZY"[(self.x >> qubit & 1) + 2 * (self.z >> qubit & 1)]


def bits(number: int) -> Iterator[int]:
    """The places of the ones in a number, from the lowest to the highest."""
    while number:
        low = number & -number
        yield low.bit_length() - 1
        number ^= low


class Crossings:
    """Which of many words anticommute with a word. This is for words on few qubits each: it looks only at those that share one."""

    def __init__(self, words: Iterable[Word] = ()) -> None:
        self.x: dict[int, int] = {}  # for a qubit, which words have X or Y there
        self.z: dict[int, int] = {}
        for i, word in enumerate(words):
            self.times(1 << i, word)

    def times(self, which: int, word: Word) -> None:
        """The words with these numbers are multiplied by a word. A new word is 1 before."""
        for found, places in ((self.x, word.x), (self.z, word.z)):
            for q in bits(places):
                found[q] = found.get(q, 0) ^ which

    def of(self, word: Word) -> int:
        """The numbers of the words that anticommute with this one, as the bits of a number."""
        found = 0
        for q in bits(word.z):
            found ^= self.x.get(q, 0)
        for q in bits(word.x):
            found ^= self.z.get(q, 0)
        return found


# Conditions on results


@dataclass(frozen=True)
class Sum:
    """The XOR of the results whose bits are set in `of`."""

    of: int


@dataclass(frozen=True)
class Not:
    of: Condition


@dataclass(frozen=True)
class Both:
    """`sign` is ∧, ∨ or ⊕."""

    sign: str
    left: Condition
    right: Condition


Condition: TypeAlias = Sum | Not | Both
FALSE = Sum(0)
TRUE = Not(FALSE)


def xor(left: Condition, right: Condition) -> Condition:
    if isinstance(left, Sum) and isinstance(right, Sum):
        return Sum(left.of ^ right.of)
    if left == FALSE or right == FALSE:
        return right if left == FALSE else left
    if left == TRUE or right == TRUE:
        return negated(right if left == TRUE else left)
    return Both("⊕", left, right)


def negated(of: Condition) -> Condition:
    if of in (TRUE, FALSE):
        return FALSE if of == TRUE else TRUE
    return of.of if isinstance(of, Not) else Not(of)


def both(sign: str, left: Condition, right: Condition) -> Condition:
    """Left ∧ right, or left ∨ right."""
    idle, last = (TRUE, FALSE) if sign == "∧" else (FALSE, TRUE)
    if last in (left, right):
        return last
    if idle in (left, right):
        return right if left == idle else left
    return Both(sign, left, right)


def choose(condition: Condition, yes: Condition, no: Condition) -> Condition:
    if yes == no:
        return yes
    return xor(Both("∧", condition, yes), Both("∧", Not(condition), no))


# Assertions


@dataclass(frozen=True)
class Any:
    """Who comes here is discarded later, so nothing has to hold."""


@dataclass(frozen=True)
class Fail:
    reason: str


@dataclass(frozen=True)
class Is:
    """The operator (−1)^sign · word."""

    word: Word
    sign: int = 0


@dataclass(frozen=True)
class Cases:
    """`yes` if the sum `of` of results is 1, else `no`."""

    of: int
    yes: Assertion
    no: Assertion


Assertion: TypeAlias = Any | Fail | Is | Cases
ANY = Any()


def each(of: Assertion, leaf: Callable[[Is], Assertion]) -> Assertion:
    if isinstance(of, Is):
        return leaf(of)
    if isinstance(of, Cases):
        return split(of.of, each(of.yes, leaf), each(of.no, leaf))
    return of


def split(of: int, yes: Assertion, no: Assertion) -> Assertion:
    """`yes` if the sum `of` is 1, else `no`: as short as possible."""
    if of == 0 or yes == no:
        return no
    if isinstance(yes, Is) and isinstance(no, Is):
        if yes.word == no.word and yes.sign == no.sign ^ of:
            return yes
        if yes.word == -no.word and yes.sign == no.sign:
            return Is(no.word, no.sign ^ of)
        if yes.word == -no.word and yes.sign == no.sign ^ of:
            return no
    return Cases(of, yes, no)


def known(of: Assertion, sum_: int, value: bool) -> Assertion:
    """`of`, where the sum `sum_` is known to have this value. Its highest result disappears."""
    top = 1 << (sum_.bit_length() - 1) if sum_ else 0

    def short(sign: int) -> tuple[int, bool]:
        return (sign ^ sum_, value) if sign & top else (sign, False)

    if isinstance(of, Is):
        sign, minus = short(of.sign)
        return Is(-of.word if minus else of.word, sign)
    if isinstance(of, Cases):
        sum_of, turned = short(of.of)
        yes, no = known(of.yes, sum_, value), known(of.no, sum_, value)
        return split(sum_of, no, yes) if turned else split(sum_of, yes, no)
    return of


def branch(condition: Condition, yes: Assertion, no: Assertion) -> Assertion:
    """`yes` if the condition holds, else `no`."""
    if isinstance(condition, Sum):
        s = condition.of
        return split(s, known(yes, s, True), known(no, s, False)) if s else no
    if isinstance(condition, Not):
        return branch(condition.of, no, yes)
    left, right = condition.left, condition.right
    if condition.sign == "∧":
        return branch(left, branch(right, yes, no), no)
    if condition.sign == "∨":
        return branch(left, yes, branch(right, yes, no))
    return branch(left, branch(right, no, yes), branch(right, yes, no))


def only(condition: Condition, after: Assertion) -> Assertion:
    """`after` where the condition holds. For other results nothing has to hold."""
    return branch(condition, after, ANY)


def taken(condition: Condition, after: Assertion, strict: bool) -> Assertion:
    """What a branch has to give, so that `after` holds after it. It is taken only if the condition holds.

    If the condition says the values of some sums, they are used to make `after` shorter. If not, `after` has to hold for
    all results, except if the answer is `strict`.
    """
    found = _values(condition)
    if found is None:
        return only(condition, after) if strict else after
    used: list[tuple[int, bool]] = []
    for of, value in found:
        for other, own in used:  # what is known already
            if of >> (other.bit_length() - 1) & 1:
                of, value = of ^ other, value ^ own
        if of:
            used.append((of, value))
            after = known(after, of, value)
        elif value:  # both cannot be true, so nobody comes here
            return ANY
    return after


def _values(condition: Condition, value: bool = True) -> list[tuple[int, bool]] | None:
    """The values of sums that say the same as this condition, if there are some."""
    if isinstance(condition, Sum):
        return [(condition.of, value)]
    if isinstance(condition, Not):
        return _values(condition.of, not value)
    if condition.sign != ("∧" if value else "∨"):
        return None
    left, right = _values(condition.left, value), _values(condition.right, value)
    return None if left is None or right is None else left + right


When: TypeAlias = tuple[tuple[int, bool], ...]
"""Some sums of results, each with its value. The first one was added last."""


def within(after: Assertion, when: When) -> Assertion:
    """`after` where all of these sums have their values."""
    for of, value in when:
        after = only(Sum(of) if value else Not(Sum(of)), after)
    return after


# Commands


def rotated(p: Word, after: Assertion) -> Assertion:
    """Before the gate (1 − i p)/√2."""
    return each(after, lambda b: b if p.commutes(b.word) else Is((p * b.word).times(1), b.sign))


Choice: TypeAlias = Callable[[], bool]


def measured(
    p: Word, result: int, after: Assertion, names: Callable[[Word], str], choice: Choice
) -> Assertion:
    """Before the measurement of `p`, whose result has the number `result`.

    If the shot is discarded for one of the two results, two assertions are right. The first of them is
    taken, or the second one if `choice` says so.
    """

    def leaf(b: Assertion, c: Assertion) -> Assertion:
        """`b` has to hold after the result 0, `c` after the result 1."""
        if isinstance(b, Fail) or isinstance(c, Fail):
            return b if isinstance(b, Fail) else c
        s = 0  # a sum of results that matters here
        if isinstance(b, Cases) or isinstance(c, Cases):
            s = b.of if isinstance(b, Cases) else c.of  # type: ignore[union-attr]
        elif isinstance(b, Is) and isinstance(c, Is):
            s = b.sign ^ c.sign
        if s:
            return split(
                s,
                leaf(known(b, s, True), known(c, s, True)),
                leaf(known(b, s, False), known(c, s, False)),
            )
        if isinstance(b, Is) and isinstance(c, Is):
            q = p * b.word
            if not p.commutes(b.word):
                return destroyed(b)
            if c.word in (b.word, -q):
                return b
            if c.word in (-b.word, q):
                return Is(q, b.sign)
            return Fail(
                f"no operator becomes {names(b.word)} or {names(c.word)}, as the result says"
            )
        if isinstance(b, Any) and isinstance(c, Any):
            return ANY
        kept = b if isinstance(b, Is) else c
        assert isinstance(kept, Is)
        if not p.commutes(kept.word):
            return destroyed(kept)
        other = Is(p * kept.word if kept is b else -(p * kept.word), kept.sign)
        first, second = (other, kept) if other.word == Word() else (kept, other)
        return second if choice() else first

    def destroyed(b: Is) -> Fail:
        return Fail(f"measuring {names(p)} destroys {names(b.word)}")

    bit = 1 << result
    return leaf(known(after, bit, False), known(after, bit, True))


def without(after: Assertion, first: int, last: int) -> Assertion:
    """The results `first`, ..., `last` − 1 were not measured in this branch: they are 0."""
    for result in range(last - 1, first - 1, -1):
        after = known(after, 1 << result, False)
    return after


# Groups of commuting operators


FEW = 16


class Group:
    """All products of some words on `n` qubits."""

    def __init__(self, n: int, words: Iterable[Word] = ()) -> None:
        self.n = n
        self.words: list[Word] = []
        self._basis: list[tuple[int, int, int]] = []  # highest bit, bits, which words
        self._place: dict[int, int] = {}  # of a highest bit: the number of its row in the basis
        self._tops = 0  # all highest bits
        for word in words:
            self.add(word)

    def add(self, word: Word) -> int | None:
        """One more word. If it is a product of the others up to a factor, it is left out, and the answer says
        of which ones.
        """
        row, used = self._reduced(word)
        if not row:
            return used
        top = row.bit_length() - 1
        self._place[top], self._tops = len(self._basis), self._tops | 1 << top
        self._basis.append((top, row, used | 1 << len(self.words)))
        self.words.append(word)
        return None

    def copy(self) -> Group:
        """The same group. What is added to one of them is not added to the other."""
        return Group(self.n, self.words)

    def _reduced(self, word: Word) -> tuple[int, int]:
        """What is left of a word after the rows of the basis, one after the other, and of which words these are products."""
        row, used, begin = word.x | word.z << self.n, 0, 0
        while (left := row & self._tops).bit_count() <= FEW:  # few rows have something to do
            if not left:
                return row, used
            begin = min(
                self._place[top] for top in bits(left)
            )  # a row has no highest bit of an earlier one
            _, other, own = self._basis[begin]
            row, used = row ^ other, used ^ own
        for top, other, own in self._basis[begin:]:
            if row >> top & 1:
                row, used = row ^ other, used ^ own
        return row, used

    def product(self, used: int) -> Word:
        """The product of the words whose bit is set."""
        found = Word()
        for i in bits(used):
            found *= self.words[i]
        return found

    def parts(self, word: Word) -> int | None:
        """Of which words this one is the product, up to a factor."""
        row, used = self._reduced(word)
        return None if row else used

    def find(self, word: Word) -> int | None:
        """Whether this word is a product, with exactly this sign, and of which words."""
        used = self.parts(word)
        return used if used is not None and self.product(used) == word else None


def _eliminated(words: Sequence[Word], n: int) -> list[tuple[int, int, int]]:
    """Gauss and Jordan: for every word a pivot, its bits, and which words were added up."""
    rows: list[tuple[int, int, int]] = []
    for i, w in enumerate(words):
        row, used = w.x | w.z << n, 1 << i
        for pivot, other, own in rows:
            if row >> pivot & 1:
                row, used = row ^ other, used ^ own
        if not row:
            raise ValueError("the words are not independent")
        new = row.bit_length() - 1
        rows = [(p, r ^ row, u ^ used) if r >> new & 1 else (p, r, u) for p, r, u in rows]
        rows.append((new, row, used))
    return rows


def _turned(row: int, n: int) -> Word:
    """The word that anticommutes with exactly the words that have an odd number of bits in common with `row`."""
    return plain(Word(0, row >> n, row & (1 << n) - 1))


def plain(p: Word) -> Word:
    """The same letters, without a sign."""
    return Word((p.x & p.z).bit_count() % 4, p.x, p.z)


def witnesses(words: Sequence[Word], n: int) -> list[Word]:
    """For every word an operator that anticommutes with it, and with no other one."""
    rows = _eliminated(words, n)
    return [
        _turned(sum(1 << pivot for pivot, _, used in rows if used >> i & 1), n)
        for i in range(len(words))
    ]


def logicals(checks: Sequence[Word], n: int) -> tuple[list[Word], list[Word]]:
    """Logical operators X̄ and Z̄ for a code with these independent checks."""
    rows = _eliminated(checks, n)
    pivots = {pivot for pivot, _, _ in rows}
    free = [
        _turned(1 << f | sum(1 << pivot for pivot, row, _ in rows if row >> f & 1), n)
        for f in range(2 * n)
        if f not in pivots
    ]
    xs, zs = list[Word](), list[Word]()
    while free:
        a = free.pop(0)
        i = next((i for i, b in enumerate(free) if not a.commutes(b)), None)
        if i is None:
            continue  # a product of checks
        b = free.pop(i)
        rest = []
        for c in free:
            with_a, with_b = c.commutes(a), c.commutes(b)
            rest.append(
                plain((c if with_b else c * a) if with_a else (c * b if with_b else c * a * b))
            )
        free = rest
        first, second = (b, a) if a.z and not a.x else (a, b)
        xs.append(plain(lighter(first, checks)))
        zs.append(plain(lighter(second, checks)))
    return xs, zs


def lighter(p: Word, checks: Sequence[Word]) -> Word:
    """`p` times some checks, as long as each one makes it act on fewer qubits."""
    while True:
        best = min((p * s for s in checks), key=weight, default=p)
        if weight(best) >= weight(p):
            return p
        p = best


def weight(p: Word) -> int:
    return p.qubits.bit_count()
