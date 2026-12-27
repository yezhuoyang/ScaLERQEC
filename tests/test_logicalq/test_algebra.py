"""What assertions mean, for every record of results: compared with a calculation that knows nothing of `_algebra`."""

import itertools
import random

from scalerqec.logicalq import _algebra as algebra
from scalerqec.logicalq import program
from scalerqec.logicalq._algebra import Both, Cases, Is, Sum, Word

X, Y, Z = Word(x=1), Word(1, 1, 1), Word(z=1)
NAMES = "xyz"
RECORDS = list(itertools.product((False, True), repeat=len(NAMES)))


def total(of, record):
    return sum(r for i, r in enumerate(record) if of >> i & 1) % 2 == 1


def at(a, record):
    """The operator that an assertion wants for this record."""
    while isinstance(a, Cases):
        a = a.yes if total(a.of, record) else a.no
    return -a.word if total(a.sign, record) else a.word


def a_condition(rng, depth):
    """A condition, its text, and its value as a function of the record."""
    kind = rng.randrange(6) if depth else 0
    if kind < 2:
        i = rng.randrange(len(NAMES))
        return Sum(1 << i), NAMES[i], lambda record: record[i]
    left, text, f = a_condition(rng, depth - 1)
    if kind == 2:
        return algebra.negated(left), f"¬({text})", lambda record: not f(record)
    sign = "∧∨⊕"[kind - 3]
    right, more, g = a_condition(rng, depth - 1)
    both = algebra.xor(left, right) if sign == "⊕" else Both(sign, left, right)
    values = {"∧": lambda a, b: a and b, "∨": lambda a, b: a or b, "⊕": lambda a, b: a != b}[sign]
    return both, f"({text} {sign} {more})", lambda record: values(f(record), g(record))


def an_assertion(rng, depth):
    if not depth:
        a = Is(rng.choice([X, -X, Z, Y]), rng.randrange(8))
        return a, lambda record: at(a, record)
    e, _, f = a_condition(rng, 2)
    (a, yes), (b, no) = an_assertion(rng, depth - 1), an_assertion(rng, depth - 1)
    return algebra.branch(e, a, b), lambda record: yes(record) if f(record) else no(record)


def test_assertions_keep_their_meaning():
    rng = random.Random(1)
    for _ in range(4000):
        a, means = an_assertion(rng, rng.randrange(1, 4))
        assert all(at(a, r) == means(r) for r in RECORDS)
        of, value = rng.randrange(1, 8), rng.random() < 0.5
        short = algebra.known(a, of, value)
        assert all(at(short, r) == means(r) for r in RECORDS if total(of, r) == value)


def three(condition):
    """A program with three results, and a sign that depends on them."""
    return (
        f"def Three (a b c : 𝒬) : (a b c : 𝒬, x y z : 𝔹) ⊨ X(a) ↦ (−1)^({condition})·X(a) ≔ "
        "x ← M(Z(b)) ; y ← M(Z(c)) ; z ← M(X(b)) ; return a, b, c, x, y, z"
    )


def test_the_sign_of_a_specification_keeps_its_meaning():
    """However the condition is written: what is proved is what stands there."""
    rng = random.Random(2)
    for _ in range(300):
        _, text, f = a_condition(rng, 4)
        _, after = program(three(text)).flows[0]
        assert all(at(after, r) == (-X if f(r) else X) for r in RECORDS), text
