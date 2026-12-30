"""What `_few.py` finds for Lean, against all cases of small examples."""

import random
from itertools import combinations

import pytest

from scalerqec.certify import _few

seeds = pytest.mark.parametrize("seed", range(20))


def _series(places):
    """The coefficients of 1, p and p² of the probability to flip each value, divided by the probability that nothing happens."""
    out = {0: (1, 0, 0)}
    for place in places:
        whole = sum(share for _, share in place)
        one = [(0, (1, 0, 0))] + [(flips, (0, share, share * whole)) for flips, share in place]
        new = {}
        for a, (x0, x1, x2) in out.items():
            for b, (y0, y1, y2) in one:
                z0, z1, z2 = new.get(a ^ b, (0, 0, 0))
                new[a ^ b] = (
                    z0 + x0 * y0,
                    z1 + x0 * y1 + x1 * y0,
                    z2 + x0 * y2 + x1 * y1 + x2 * y0,
                )
        out = new
    return out


def _places(some, bits):
    return [
        [(some.randrange(1 << bits), some.randrange(1, 9)) for _ in range(some.randrange(1, 5))]
        for _ in range(7)
    ]


@seeds
def test_the_numbers_for_one_and_two_errors(seed):
    some = random.Random(seed)
    bits, first = 5, some.randrange(4)
    places = _few.merged(_places(some, bits))
    event = {v for v in range(1, 1 << bits) if some.random() < 0.5}
    few, series = _few.Few(places, first), _series(places)
    counted = [v for v in series if v % (1 << first) == 0 and v in event]
    one, two = few.numbers(lambda v: v in event)
    assert one == sum(series[v][1] for v in counted)
    assert two == sum(series[v][2] for v in counted)
    assert {v for v in counted if any(series[v][1:])} <= {*few.values}


def test_errors_that_flip_the_same_are_one():
    assert _few.merged([[(3, 1), (0, 5), (3, 2), (1, 4)], [(0, 7)]]) == [[(1, 4), (3, 3)]]


def _edges(some, detectors=3):
    """Edges with random weights. Each bit has one that flips it alone, so every value has a set."""
    masks = [1 << b for b in range(detectors + 1)]
    masks += [some.randrange(1, 2 << detectors) for _ in range(5)]
    lows = [some.randrange(20, 60) for _ in masks]
    return _few.Edges(
        tuple(masks),
        tuple((x, x + some.randrange(4)) for x in lows),
        some.randrange(6),
        detectors,
        some.randrange(detectors + 1),
    )


def _sets(edges, v):
    """All sets of edges that flip v, as their numbers."""
    every = range(len(edges.masks))
    for size in range(len(edges.masks) + 1):
        for of in combinations(every, size):
            flips = 0
            for i in of:
                flips ^= edges.masks[i]
            if flips == v:
                yield of


@seeds
def test_an_answer_is_the_one_of_every_decoder_close_to_a_lightest_set(seed):
    """Whatever the weights are between their two numbers, and whatever is added to all of them: a set with the other answer is too heavy."""
    edges = _edges(random.Random(seed))
    other, found = 1 << edges.detectors, 0
    for v in range(1, other):
        sure = edges.sure(v)
        if sure is None:
            continue
        found += 1
        answer, some = sure
        flips = 0
        for i in some:
            flips ^= edges.masks[i]
        assert flips == v | other * answer
        most = sum(edges.between[i][0] for i in some) + len(some) * edges.gap
        for of in _sets(edges, v | other * (1 - answer)):
            assert len(of) >= len(some)
            assert sum(edges.between[i][0] for i in of) > most + edges.near
    assert found


@seeds
def test_the_lightest_set(seed):
    edges = _edges(random.Random(seed))
    for v in range(1, 2 << edges.detectors):
        weights = [sum(edges.between[i][0] for i in of) for of in _sets(edges, v)]
        found = edges.lightest(v, 300)
        assert (found and found[0]) == min(weights, default=None)


def test_no_bit_gets_lost():
    edges = _few.Edges((), (), 0, 5, 3)
    assert [edges.turn(1 << b) for b in range(6)] == [8, 16, 32, 1, 2, 4]


def test_the_code_of_a_set_names_its_edges():
    edges = _edges(random.Random(1))
    _, some = next(x for v in range(1, 8) if (x := edges.sure(v)) and len(x[1]) > 1)
    code, back = edges.code(some), []
    while code:
        b, j = divmod(code % _few.DIGIT - 1, _few.ROOM)
        back.append(edges.rows[b][j])
        code //= _few.DIGIT
    assert back == [(edges.between[i][0], edges.turn(edges.masks[i])) for i in some]


def test_the_order_of_the_bits_changes_no_answer():
    """With more than 64 detectors, the order is the one that is best for the kernel. The first 70 detectors stand in no value."""
    some, detectors = random.Random(2), 75
    masks = [1 << b for b in range(detectors + 1)]
    masks += [1 << some.randrange(66, 76) | 1 << some.randrange(66, 76) for _ in range(8)]
    between = tuple((x := some.randrange(20, 60), x + 1) for _ in masks)
    plain = _few.Edges(tuple(masks), between, 3, detectors)
    answers = {w << 70: x for w in range(32) if (x := plain.sure(w << 70)) is not None}
    best = plain.ordered(answers)
    assert best.first > 10 and len(answers) > 10
    cases = [(v | (1 - a) << detectors, some) for v, (a, some) in answers.items()]
    assert best.cost(cases) < plain.cost(cases) / 5
    for v, (answer, _) in answers.items():
        assert best.sure(v)[0] == answer
    few = _few.Edges((1, 2, 4), ((1, 1),) * 3, 0, 2)
    assert few.ordered({}) is few


def test_a_tree_has_its_keys_in_order():
    assert _few.tree([]) == ".leaf"
    assert _few.tree([(1, 5), (2, 6), (3, 7)]) == (
        ".node (.node .leaf 1 5 .leaf) 2 6 (.node .leaf 3 7 .leaf)"
    )
