"""The question that other tests ask about one interval."""

from types import SimpleNamespace

import numpy as np

from tests.fair import covers


def interval(low, high):
    return SimpleNamespace(low=low, high=high)


def test_wider_on_the_logarithmic_scale():
    given = interval(1e-6, 4e-6)
    assert covers(given, 0.51e-6, times=2) and covers(given, 7.9e-6, times=2)
    assert not covers(given, 0.49e-6, times=2) and not covers(given, 8.1e-6, times=2)
    assert covers(given, 0.36e-6) and not covers(given, 0.35e-6)
    assert covers(given, 0.99e-6, times=1.1) and not covers(given, 0.9e-6, times=1.1)
    assert covers({"low": 1e-6, "high": 4e-6}, 2e-6)


def test_no_failure_and_an_exact_answer():
    assert covers(interval(0.0, 1e-3), 0) and covers(interval(0.0, 1e-3), 3.9e-3)
    assert not covers(interval(0.0, 1e-3), 4e-3)
    assert covers(interval(0.3, 0.3), 0.1 + 0.2) and not covers(interval(0.3, 0.3), 0.3001)


def test_right_intervals_hardly_ever_fail_and_wrong_ones_do():
    errors = np.random.default_rng(5).normal(size=20_000) * 0.1
    ends = [interval(np.exp(e - 0.196), np.exp(e + 0.196)) for e in errors]
    assert 0.04 < np.mean([not x.low < 1 < x.high for x in ends]) < 0.06
    assert np.mean([not covers(x, 1) for x in ends]) < 1e-4
    assert np.mean([not covers(x, np.exp(0.7)) for x in ends]) > 0.97
