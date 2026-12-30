"""How likely an event about some outputs is, for every p: the first numbers, against all sets of places."""

import math
import random

import pytest

from scalerqec.certify import Unsupported, _events

SHARE = 15


def place(rng, outputs):
    """The errors of a gate with two qubits, or one flip. They flip some of the outputs, and what is left for no error is in the list."""
    if rng.random() < 0.3:
        errors = [(rng.randrange(1 << outputs), 4)]
    else:
        flips = [rng.randrange(1 << outputs) & rng.randrange(1 << outputs) for _ in range(4)]
        errors = []
        for some in range(1, 16):
            v = 0
            for i, flip in enumerate(flips):
                v ^= flip * (some >> i & 1)
            errors.append((v, 1))
    shares = {0: SHARE - sum(k for _, k in errors)}
    for v, k in errors:
        shares[v] = shares.get(v, 0) + k
    return tuple(sorted((v, k) for v, k in shares.items() if k))


def counted(rows, event, most):
    """The same numbers from the definition: for each set of k places the products of the shares of all errors there that make the event."""
    found = {0: [1] + [0] * most}
    for row in rows:
        now = {v: [*numbers] for v, numbers in found.items()}
        for v, numbers in found.items():
            for flips, share in row:
                to = now.setdefault(v ^ flips, [0] * (most + 1))
                for k in range(most):
                    to[k + 1] += share * numbers[k]
        found = now
    return tuple(
        sum(numbers[k] for v, numbers in found.items() if event(v)) for k in range(most + 1)
    )


@pytest.mark.parametrize("seed", range(12))
def test_the_numbers_against_all_sets_of_places(seed):
    rng = random.Random(seed)
    outputs, size = rng.randint(2, 7), rng.randint(1, 9)
    rows = [place(rng, outputs) for _ in range(size)]
    about = sorted(rng.sample(range(outputs), rng.randint(1, min(4, outputs))))
    some = {x for x in range(1 << len(about)) if rng.random() < 0.5}

    def event(v):
        others = any(v >> b & 1 for b in range(outputs) if b not in about)
        return not others and sum((v >> b & 1) << i for i, b in enumerate(about)) in some

    most = min(size, 4)
    found = _events.event(rows, outputs, about, some.__contains__, most + 1)
    assert found.numbers == counted(rows, event, most)
    assert found.rest == math.comb(size, most + 1)


def test_places_where_nothing_happens_change_only_the_powers():
    rng = random.Random(3)
    rows = [place(rng, 4) for _ in range(6)]
    idle = [((0, SHARE),)] * 2
    found = _events.event(rows + idle, 4, (0, 2), lambda y: y == 1, 5)
    assert found.numbers == counted(rows + idle, lambda v: v == 1, 4)


def test_the_table_gets_shorter_after_each_output():
    """Each output has two places of its own, so its slot is empty after them. The last slot is always the first one that is empty."""
    rows = [((0, 11), (1 << i, 4)) for i in range(5) for _ in range(2)]
    found = _events.event(rows, 5, range(5), lambda y: y in (1, 6), 4)
    kinds = [step[0] for part in found.parts for step in part]
    assert kinds == ["times", "times", "drop"] * 5 or kinds == ["times", "drop"] * 5
    assert sorted(found.about) == [0, 1, 2, 3, 4]
    assert found.numbers == counted(rows, lambda v: v in (1, 6), 3)


def test_too_many_outputs_at_a_time():
    rows = [((0, 14), (1 << i | 1 << j, 1)) for i in range(20) for j in range(i)]
    with pytest.raises(Unsupported, match="at most 18 are practical"):
        _events.event(rows, 20, range(20), lambda y: y == 0, 2)
