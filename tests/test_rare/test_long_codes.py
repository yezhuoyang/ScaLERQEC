"""Long repetition codes, where failures need 15 to 26 faults: the ladder and `min_weight` against an
exact sum that uses nothing of this package.
"""

import sys

import numpy as np
import pytest
import stim

from scalerqec.inputs import experiment
from scalerqec.rare import Exact, ladder, min_weight
from scalerqec.rare.estimate import CARRIERS, Spectrum, unmeasured
from scalerqec.rare.strata import Run, TooFewShots
from tests.fair import covers

ladder_module = sys.modules["scalerqec.rare.ladder"]
DATA, CHECK = 3, 2  # weights: odd and even, so that no two corrections weigh the same


def probabilities(p, scale=1.0):
    """Of a flipped data qubit (p at scale 1) and of a wrong check, for these weights."""
    q = 1 / (1 + ((1 - p) / p) ** (CHECK / DATA))
    return [(1 - (1 - 2 * x) ** scale) / 2 for x in (p, q)]


def two_layers(d, p):
    """A repetition code whose checks are measured twice: data qubits flip before each time, and
    the first results can be wrong.
    """
    data, check = probabilities(p)
    lines = []
    for layer in range(2):
        for qubit in range(d):
            ends = [layer * (d - 1) + i for i in (qubit - 1, qubit) if 0 <= i < d - 1]
            text = " ".join(f"D{i}" for i in ends) + " L0" * (qubit == 0)
            lines.append(f"error({data!r}) {text}")
    lines += [f"error({check!r}) D{i} D{d - 1 + i}" for i in range(d - 1)]
    return stim.DetectorErrorModel("\n".join(lines))


def truth(d, p, scale=1.0):
    """The logical error rate of minimum-weight matching for `two_layers` as an exact sum.

    A correction differs from the faults by closed ways, and by ways from one end of the code to the
    other. Let c(s) be the least that such ways can add to the weight on the left of a cut, if they
    cross it in the layers s. Matching fails if in the end an odd s is lighter than all even ones.
    Every column of qubits or checks changes c, so the probabilities of all c are carried from cut
    to cut.
    """
    data, check = probabilities(p, scale)
    flips, layers = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]), np.arange(4)
    cross = np.array([DATA * (layer * (1 - 2 * flips)).sum(axis=1) for layer in flips]).T
    chance = np.prod(np.where(flips, data, 1 - data), axis=1)

    def merged(costs, weights):
        costs, same = np.unique(costs - costs[:, :1], axis=0, return_inverse=True)
        return costs, np.bincount(same.ravel(), weights)

    costs, weights = merged(cross, chance)
    for _ in range(d - 1):
        # a way changes the layer at a check, and gains its weight if its result was wrong
        costs, weights = merged(
            np.concatenate(
                [np.minimum(costs, costs[:, layers ^ 3] + sign * CHECK) for sign in (1, -1)]
            ),
            np.concatenate([weights * (1 - check), weights * check]),
        )
        costs, weights = merged(
            (costs[:, None] + cross).reshape(-1, 4), (weights[:, None] * chance).ravel()
        )
    return weights[costs[:, 1:3].min(axis=1) < costs[:, [0, 3]].min(axis=1)].sum()


def test_the_exact_sum():
    """It is what the exact method of this package finds, for codes that are small enough for that."""
    for d in (3, 5, 7):
        small = Exact(experiment(two_layers(d, 0.05)))
        for scale in (1.0, 0.1):
            assert small.ler(scale) == pytest.approx(truth(d, 0.05, scale), rel=1e-9)
    result = min_weight(experiment(two_layers(31, 0.02)), shots=20_000, seed=1)
    assert covers(result, truth(31, 0.02)) and result.rel_err < 0.2


def test_the_ladder_refuses_if_failures_need_too_many_faults():
    """With d = 41 a failure needs 21 faults. 100,000 shots are too few for that, and the ladder says
    so. It used to give 0.3 times the logical error rate (median), and 3 of 8 intervals were wrong.
    """
    code = experiment(two_layers(41, 0.02))
    for seed in range(3):
        with pytest.raises(TooFewShots) as refusal:
            ladder(code, shots=100_000, seed=seed)
        assert 2e5 < refusal.value.shots < 1e6


def test_the_ladder_is_right_if_failures_need_many_faults():
    """A little more than the shots that it asks for: in 60 such runs the mean was 1.0 times the
    exact value, and 58 intervals contained it.
    """
    right = truth(31, 0.02)
    result = ladder(experiment(two_layers(31, 0.02)), shots=250_000, seed=2)
    assert covers(result, right)
    assert result.ler == pytest.approx(right, rel=0.6)


def test_steps_are_short_where_few_lists_survive():
    """The longer a chain that is needed, the fewer lists still fail without a seventh of their
    faults. With such steps, most of the islands died out before they came to lists of 21 faults,
    the shortest ones that can fail here.
    """
    code, sweeps = experiment(two_layers(41, 0.02)), ladder_module._Sweeps
    pilot = sweeps(Run(code, 1), 60, 0.026, (1.0,), learn=True)
    pilot.run([(4, 20)] * 2)
    fixed, main = (
        sweeps(Run(code, 2), 60, 0.026, (1.0,), survival=survival)
        for survival in (None, pilot.survival())
    )
    for sweep, least, most in ((fixed, 0, 0.03), (main, 0.1, 0.4)):
        sweep.run([(4, 20)] * 2)
        stops = [n - k for n, k in sweep.steps if n - k >= 30]
        assert least < (sweep.counts[1, stops] / sweep.counts[0, stops]).min() < most
    assert np.count_nonzero(fixed.ratios[:, 26]) <= 5 and main.ratios[:, 26].all()
    assert len(fixed.steps) == 24 and 35 < len(main.steps) < 50


def test_steps_stay_long_where_enough_lists_survive():
    for logs in (np.zeros(51), np.full(51, np.log(0.8))):
        assert list(ladder_module._lengths(50, logs)) == list(ladder_module._lengths(50))
    never = list(ladder_module._lengths(50, np.full(51, -np.inf)))
    assert never == [(n, 1) for n in range(50, 0, -1)]
    # half of the lists survive one deletion: 0.5^2 > SURVIVE > 0.5^3
    assert {k for n, k in ladder_module._lengths(50, np.full(51, np.log(0.5))) if n >= 14} == {2}


def test_islands_that_differ_by_large_factors_are_worth_a_warning():
    logs = np.random.default_rng(1).normal(size=(200, 16))
    logs /= logs.std(axis=1, ddof=1)[:, None]
    for deviation, groups, warned in ((1.0, 16, False), (1.6, 16, True), (1.6, 200, False)):
        sums = np.exp(deviation * logs.T[:, : groups // 16 + 1].ravel()[:groups])[:, None]
        known = Spectrum(0.0, sums.sum(axis=0), np.eye(1), np.zeros(1), 14, groups=sums)
        assert (known.carriers() < CARRIERS) == warned
        said = " ".join(unmeasured(known, (1.0,)))
        assert ("more likely too low than too high" in said) == warned
        # nothing depends on them if nearly all of the value is exact
        known = Spectrum(0.0, 100 * sums.sum(axis=0), np.eye(1), np.zeros(1), 14, groups=sums)
        assert known.carriers() == np.inf
