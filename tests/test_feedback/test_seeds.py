"""The numbers 0, 1, 2, ... are good seeds, although the results of a shot come from its seed."""

from functools import cache

import numpy as np
import pytest

from scalerqec import logical_error_rate
from scalerqec.feedback import PathSum, dynamic, run
from scalerqec.feedback.fast import Counting


def turns(coins, before, p=0.0):
    """A loop that goes on if all its coins are 1. There are more coins before it."""

    @dynamic(most=60)
    def f(c):
        c("R 1")
        c("RX 0\nM 0\n" * before)
        again = True
        while again:
            c.count("turns")
            c(f"X_ERROR({p}) 1")
            again = all(c("RX 0\nM 0") for _ in range(coins))
        c.observable(0, c("M 1"))

    return f


def one_by_one(f, seed):
    return 20, run(f, 20, seed=seed).counts["turns"]


def first_shot(f, seed):
    return 1, counting(f).run(1, seed).counts["turns"]


counting = cache(Counting)


def in_the_engine(f, seed):
    answer = logical_error_rate(f, method="monte_carlo", rel_err=None, seconds=0.05, seed=seed)
    program = answer.details["program"]
    return program["shots"], program["counts"]["turns"]


@pytest.mark.parametrize("coins, before", [(1, 0), (2, 0), (1, 70), (2, 70)])
@pytest.mark.parametrize("way, seeds", [(one_by_one, 30), (first_shot, 5000), (in_the_engine, 10)])
def test_number_of_turns(way, seeds, coins, before):
    f, on = turns(coins, before), 0.5**coins
    shots, means = np.transpose([way(f, seed) for seed in range(seeds)])
    error = (on / shots.sum()) ** 0.5 / (1 - on)
    assert abs(shots @ means / shots.sum() - 1 / (1 - on)) < 4.5 * error


@pytest.mark.parametrize("method", ["importance", "ladder"])
@pytest.mark.parametrize("before", [0, 70])
def test_faults_in_every_turn(method, before):
    """The methods for rare failures have as many turns."""
    f = turns(1, before, 1e-4)
    answers = [logical_error_rate(f, method=method, seconds=None, seed=seed) for seed in range(4)]
    error = np.mean([a.std_err**2 for a in answers]) ** 0.5 / 4**0.5
    right = PathSum(turns(1, 0, 1e-4)).ler
    assert right == pytest.approx(2e-4, rel=1e-3)
    assert abs(np.mean([a.ler for a in answers]) - right) < 4.5 * error
    assert error < 0.04 * right


def test_two_seeds_have_no_shot_in_common():
    rows = []

    @dynamic
    def f(c):
        rows.append(tuple(map(bool, c("RX 0\nM 0\n" * 80))))

    for seed in range(3):
        run(f, 100, seed=seed)
    assert len(set(rows)) == len(rows) >= 300
    # a fair coin has 150 +- 9 among so many
    assert abs(np.mean(rows, axis=0) - 0.5).max() < 4.5 * 0.5 / len(rows) ** 0.5
    again = rows[:]
    rows.clear()
    run(f, 100, seed=0)
    assert rows == again[: len(rows)]
