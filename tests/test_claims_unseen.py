"""Searches for small sets of errors: those that no detector sees, compared with trying every set, and the lightest edges."""

from itertools import combinations

import numpy as np
import pytest

from scalerqec.claims.schemes import unseen as module
from scalerqec.claims.schemes.few import _Lightest

DETECTORS, OBSERVABLES = 70, 2  # more detectors than bits in a word


def by_trying(values, size):
    """Every set that flips an observable and no detector, and of which no smaller part does."""
    found = []
    for k in range(1, size + 1):
        for some in combinations(range(len(values)), k):
            flips = 0
            for i in some:
                flips ^= values[i]
            if flips and not flips & ((1 << DETECTORS) - 1):
                found.append(some)
    return sorted(found)


def errors(seed):
    """Fourteen errors with at most three detectors, of which some are far apart."""
    rng = np.random.default_rng(seed)
    places = [0, 1, 2, 63, 64, 69]
    return [
        sum(1 << int(d) for d in rng.choice(places, rng.integers(1, 4), replace=False))
        | int(rng.integers(4)) << DETECTORS
        for _ in range(14)
    ]


def without_unseen_parts(sets, values):
    """The search goes on from the first detector that is lit, so it never passes a part that no detector sees."""
    low = (1 << DETECTORS) - 1

    def dark(some):
        flips = 0
        for i in some:
            flips ^= values[i]
        return not flips & low

    return [
        some
        for some in sets
        if not any(dark(part) for k in range(1, len(some)) for part in combinations(some, k))
    ]


@pytest.mark.parametrize("seed", range(4))
def test_as_by_trying_every_set(seed, monkeypatch):
    pytest.importorskip("numba")
    values = errors(seed)
    wanted = without_unseen_parts(by_trying(values, 4), values)
    assert wanted
    found = module.unseen(values, DETECTORS, OBSERVABLES, 4)
    assert set(wanted) <= set(found) <= set(by_trying(values, 4))
    monkeypatch.setattr(module, "ROOM", 1)  # some have no room at first, and are looked for again
    assert module.unseen(values, DETECTORS, OBSERVABLES, 4) == found
    # the same functions, not compiled
    for name in ("_ones", "_unseen", "_all"):
        monkeypatch.setattr(module, name, getattr(module, name).py_func)
    with np.errstate(over="ignore"):
        assert module.unseen(values, DETECTORS, OBSERVABLES, 4) == found


def test_at_most_64_observables():
    with pytest.raises(ValueError, match="65 observables"):
        module.unseen([1], 1, 65, 1)


def test_the_lightest_edges_of_a_long_way():
    """More edges than calls may stand in each other."""
    way = [[(1, 1 << b | (1 << b >> 1))] for b in range(3000)]
    assert _Lightest(way)(1 << 2999, 10**4) == 3000
    assert _Lightest(way)(1 << 2999, 2998) == 2999  # it is more than the limit
