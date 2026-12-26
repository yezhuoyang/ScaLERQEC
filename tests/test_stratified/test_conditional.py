"""The law of the random histories with at least `need` faults and a given Pauli weight, against
every history.
"""

import math

import numpy as np
import pytest
import stim
from scipy.special import gammaln
from scipy.stats import chi2

from scalerqec.Stratified import LinearNoiseModel, conditional
from scalerqec.Stratified.conditional import ConditionalTable

from .history_referee import problem


def parity_model(n, p):
    c = stim.Circuit("R 0")
    c.append("X_ERROR", [0] * n, p)
    c += stim.Circuit("M 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    return LinearNoiseModel(c, p)


def assert_same_law(observed, probabilities):
    """Chi-square test; the rarest outcomes are taken together, so that every number is expected to
    be at least 5.
    """
    assert not observed[probabilities == 0].any()
    order = np.argsort(probabilities)
    observed, expected = observed[order], probabilities[order] * observed.sum()
    rare = max(np.count_nonzero(expected < 5), np.searchsorted(np.cumsum(expected), 5) + 1)
    observed, expected = (np.append(x[rare:], x[:rare].sum()) for x in (observed, expected))
    if len(expected) > 1:
        assert chi2.sf(((observed - expected) ** 2 / expected).sum(), len(expected) - 1) > 1e-5


@pytest.mark.parametrize("seed", range(20))
def test_histories_have_the_conditional_law(seed):
    p = problem(seed, most=600)
    h, model, rng = p.histories, LinearNoiseModel(p.circuit, 0.01), np.random.default_rng(seed)
    sizes = [len(f.weights) for f in model._factors]
    number = np.full(math.prod(sizes), -1)
    number[np.ravel_multi_index(h.outcomes.T, sizes)] = np.arange(len(h.outcomes))
    limit, tested = int(h.weight.max()), 0
    ps = np.array([0.01, 0.002, model.max_p / 2, model.max_p])
    for need in (0, 1, 2):
        free, by_weight = (
            ConditionalTable(model, ps, need),
            ConditionalTable(model, ps, need, limit),
        )
        for w in (None, *range(limit + 1)):
            table = free if w is None else by_weight
            laws = [
                h.probabilities(p) * (h.faults >= need) * (True if w is None else h.weight == w)
                for p in ps
            ]
            for i, law in enumerate(laws):
                if law.sum() >= 1e-13:
                    assert table.logs[0, i, w or 0, need] == pytest.approx(
                        math.log(law.sum()), abs=1e-11
                    )
                elif law.sum() == 0:
                    # impossible, up to rounding at the largest p
                    assert table.logs[0, i, w or 0, need] < -30
            # all p at the same time
            which = rng.permutation(
                np.repeat([i for i, law in enumerate(laws) if law.sum() >= 1e-13], 3000)
            )
            histories = table.sample(which, rng, w or 0)
            found = number[np.ravel_multi_index(model._outcomes(histories).T, sizes)]
            # nothing is lost in between
            np.testing.assert_array_equal((histories > 0).sum(axis=1), h.faults[found])
            for i in np.unique(which):
                assert_same_law(
                    np.bincount(found[which == i], minlength=len(h.faults)), laws[i] / laws[i].sum()
                )
                tested += 1
    assert tested > 20


@pytest.mark.parametrize("need, weight", [(1, 1), (0, 0), (2, 2)])
def test_the_first_fault_on_a_grid_of_random_numbers(need, weight):
    """Without noise in the test: equally spaced numbers must find every location in proportion to
    its probability.
    """

    class Grid:
        def __init__(self):
            self.rng, self.first = np.random.default_rng(3), True

        def random(self, shape):
            if self.first:
                self.first = False
                return (np.arange(shape) + 0.5) / shape
            return self.rng.random(shape)

    model = LinearNoiseModel(
        "R 0\nX_ERROR(0.3) 0\nM(0.02) 0\nZ_ERROR(0.1) 0\nX_ERROR(0) 0\nDEPOLARIZE1(0.2) "
        "0\nM(0.05) 0\nOBSERVABLE_INCLUDE(0) rec[-1]",
        0.1,
    )
    n, q = 200_000, 0.07
    first = ConditionalTable(model, q, need, 3).sample(n, Grid(), weight)[:, :1]
    found = np.bincount(np.where(first > 0, model._owner[first], 6).ravel(), minlength=7)
    chances = np.array([0.21, 0.014, 0.07, 0, 0.14, 0.035])
    heavy = np.array([1, 0, 1, 0, 1, 0])
    law = np.zeros((7, 4, 7))  # first fault, weight, number of faults
    for faulty in np.ndindex(*[2] * 6):
        faulty = np.array(faulty)
        law[np.argmax(faulty) if faulty.any() else 6, (faulty * heavy).sum(), faulty.sum()] += (
            np.prod(np.where(faulty, chances, 1 - chances))
        )
    expected = law[:, weight, need:].sum(axis=1)
    np.testing.assert_allclose(found / n, expected / expected.sum(), atol=1.1 / n)


@pytest.mark.parametrize("weight", [None, 1, 2])
def test_the_outcomes_on_a_grid_of_random_numbers(weight):
    """All fifteen errors of a pair, in proportion to their probabilities, and with a given weight
    only those that have it.
    """

    class Grid:
        def random(self, shape):
            return (
                (np.arange(shape[0])[:, None] + 0.5) / shape[0]
                if isinstance(shape, tuple)
                else np.full(shape, 0.5)
            )

    shares, n = np.arange(1, 16) / 1000, 100_000
    model = LinearNoiseModel(
        f"R 0 1\nPAULI_CHANNEL_2({','.join(map(str, shares))}) 0 1\nM 0 1\nOBSERVABLE_INCLUDE(0) "
        "rec[-1]",
        0.1,
    )
    expected = np.append(
        0,
        shares * [weight in (None, (a > 0) + (b > 0)) for a in range(4) for b in range(4) if a + b],
    )
    table = ConditionalTable(model, 0.05, 1, weight)
    assert table.logs[0, 0, weight or 0, 1] == pytest.approx(
        math.log(expected.sum() / 2), abs=1e-13
    )
    found = model._outcomes(table.sample(n, Grid(), weight or 0))[:, 0]
    np.testing.assert_allclose(
        np.bincount(found, minlength=16) / n, expected / expected.sum(), atol=1.1 / n
    )


@pytest.mark.parametrize("n, w", [(1070, 1), (3000, 3), (3000, 0)])
def test_strata_that_floating_point_numbers_cannot_hold(n, w):
    """n flips of probability 1/2: a stratum has the probability comb(n, w) / 2^n, down to 1e-903."""
    model = parity_model(n, 0.5)
    table = ConditionalTable(model, 0.5, 0, w)
    assert table.logs[0, 0, w, 0] == pytest.approx(
        gammaln(n + 1) - gammaln(w + 1) - gammaln(n - w + 1) - n * math.log(2), abs=2e-10
    )
    histories = table.sample(4096, np.random.default_rng(19), w)
    outcomes = model._outcomes(histories)
    assert (outcomes.sum(axis=1) == w).all()
    np.testing.assert_array_equal(model._flips(histories)[:, 0], w % 2)
    keys = model._keys(histories)
    assert (keys[:, :2] == w).all() and (model._misses(keys) == n - w).all()
    if w:  # all places are alike: so many of the faults are in the first half
        variance = w * 0.25 * (n - w) / (n - 1)
        assert abs(outcomes[:, : n // 2].sum(axis=1).mean() - w / 2) < 5 * math.sqrt(
            variance / len(outcomes)
        )


def test_tiny_probabilities():
    model = LinearNoiseModel(
        "R 0\nX_ERROR(1e-310) 0 0 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 1e-310
    )
    table = ConditionalTable(model, 1e-310, 3)
    assert table.logs[0, 0, 0, 3] == pytest.approx(3 * math.log(1e-310), rel=1e-13)
    np.testing.assert_array_equal(table.sample(5, np.random.default_rng(1)), [[1, 2, 3]] * 5)


@pytest.mark.parametrize("extreme", [0.0, 1 - 2**-53])
@pytest.mark.parametrize("weight", [0, 1])
def test_extreme_random_numbers_do_not_lead_to_impossible_histories(weight, extreme):
    class Rng:
        def random(self, shape):
            return np.full(shape, extreme)

    model = LinearNoiseModel(
        "R 0\nX_ERROR(0) 0\nX_ERROR(.2) 0\nX_ERROR(0) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.2
    )
    outcomes = model._outcomes(ConditionalTable(model, 0.2, 0, 1).sample(3, Rng(), weight))
    np.testing.assert_array_equal(outcomes, [[0, weight, 0]] * 3)
    for seed in range(20):  # the logarithms of many different probabilities, added up in two orders
        noise = "\n".join(f"X_ERROR({q}) 0" for q in np.random.default_rng(seed).random(40) / 3)
        model = LinearNoiseModel(f"R 0\n{noise}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.2)
        assert (
            model._outcomes(ConditionalTable(model, 0.2, 0, 1).sample(3, Rng(), weight)).sum(axis=1)
            == weight
        ).all()


def test_impossible_weight_is_rejected():
    model = parity_model(2, 0.5)
    with pytest.raises(ValueError, match="impossible"):
        ConditionalTable(model, 0.0, 0, 1).sample(2, np.random.default_rng(0), 1)
    with pytest.raises(ValueError, match="impossible"):
        ConditionalTable(model, 0.5, 3).sample(2, np.random.default_rng(0))


def test_a_table_that_does_not_fit_into_memory_is_refused(monkeypatch):
    monkeypatch.setattr(conditional, "MOST_CELLS", 1000)
    model = parity_model(100, 0.1)
    ConditionalTable(model, 0.1, 1, 3)
    with pytest.raises(ValueError, match="smaller max_weight"):
        ConditionalTable(model, 0.1, 1, 5)


def test_locations_that_must_fire_do():
    """At the largest p one channel is certain, and nothing may skip it."""
    model = LinearNoiseModel(
        "R 0 1\nX_ERROR(0.1) 0\nDEPOLARIZE1(0.2) 1\nX_ERROR(0.1) 0\nM 0 1\nOBSERVABLE_INCLUDE(0) "
        "rec[-1]",
        0.1,
    )
    assert model.max_p == pytest.approx(0.5)
    outcomes = model._outcomes(
        ConditionalTable(model, model.max_p, 1).sample(4000, np.random.default_rng(5))
    )
    assert (outcomes[:, 1] > 0).all()
    assert_same_law(np.bincount(outcomes[:, 0] * 2 + outcomes[:, 2]), np.full(4, 0.25))


@pytest.mark.parametrize("method", ["forced", "auto"])
def test_a_long_chain_keeps_its_last_outcome(method):
    """69 trials of probability 0.99999, then one that matters: its probability at the reference p
    is 1e-345.
    """
    c = stim.Circuit("R 0 1")
    c.append("E", [stim.target_z(0)], 0.99999)
    for _ in range(68):
        c.append("ELSE_CORRELATED_ERROR", [stim.target_z(0)], 0.99999)
    c.append("ELSE_CORRELATED_ERROR", [stim.target_x(0), stim.target_x(1)], 0.99999)
    c += stim.Circuit("M 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]")
    model = LinearNoiseModel(c, 0.99999, compile_responses=False)
    assert model._factors[0].probabilities(model.reference_p)[-1] == 0
    model.compile_responses(method=method)
    assert model._responses[0][-1, 0]

    def never(det):
        return np.zeros((len(det), 1), bool)

    sampled = model.sample_profile(never, shots_per_weight=2, seed=23, exact_budget=0)
    exact = model.sample_profile(never, shots_per_weight=2)
    assert exact.few.complete and not sampled.few.complete
    for profile in (sampled, exact):
        assert profile.to_polynomial()(0.1, extrapolate=True) == pytest.approx(
            0.1 * 0.9**69, rel=2e-11
        )
