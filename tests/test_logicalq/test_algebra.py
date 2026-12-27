"""What assertions mean, for every record of results: compared with a calculation that knows nothing of `_algebra`."""

import itertools
import random

import pytest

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


def some_words(rng, n, many, letters):
    """Random observables on `n` qubits, each with this number of letters."""
    words = []
    for _ in range(many):
        word = Word()
        for q in rng.sample(range(n), letters):
            one = rng.choice([X, Y, Z])
            word *= Word(one.a, one.x << q, one.z << q)
        words.append(-word if rng.random() < 0.5 else word)
    return words


@pytest.mark.parametrize("letters", [1, 3, 40])
def test_which_words_anticommute(letters):
    rng = random.Random(letters)
    words = some_words(rng, 60, 80, letters)
    crossings = algebra.Crossings(words)
    for word in some_words(rng, 60, 80, 4):
        which = rng.getrandbits(len(words))
        words = [word * w if which >> i & 1 else w for i, w in enumerate(words)]
        crossings.times(which, word)
    for word in some_words(rng, 60, 80, 4):
        assert crossings.of(word) == sum(
            1 << i for i, w in enumerate(words) if not w.commutes(word)
        )


@pytest.mark.parametrize("letters", [2, 3, 60])
def test_a_large_group_knows_its_products(letters):
    """Of independent words, each product has only one list of factors. A word with another sign or letter is no product."""
    rng = random.Random(letters)
    group = algebra.Group(150)
    for word in some_words(rng, 150, 140, letters):
        group.add(word)
    many = len(group.words)
    assert many > 100
    outside = 0
    for _ in range(300):
        used = sum(1 << j for j in rng.sample(range(many), rng.choice([0, 1, 2, 5, many // 2])))
        word = group.product(used)
        assert group.parts(word) == used and group.find(word) == used
        assert group.parts(-word) == used and group.find(-word) is None
        q = rng.randrange(150)
        other = word * Word(0, 1 << q, 0)
        found = group.parts(other)
        # the answer is right if it is one, and X on this qubit is in the group for both or for none of them
        assert found is None or algebra.plain(group.product(found)) == algebra.plain(other)
        assert (found is None) == (group.parts(Word(0, 1 << q, 0)) is None)
        outside += found is None
    assert outside
