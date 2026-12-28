"""`sample_until_accuracy`: rates with intervals that hold when the sampling stops."""

import dataclasses
import itertools
import math
import time
import warnings

import numpy as np
import pytest
import stim
from scipy.stats import binom

from benchmark.general_noise_oracles import FAMILIES, LookupDecoder, circuit_at, exact_joint
from scalerqec.decoding import Decoder
from scalerqec.QEC.noisemodel import NoiseModel, SI1000NoiseModel
from scalerqec.Stratified import (
    AccuracyControlledProfile,
    CertifiedProfile,
    GeneralNoiseProfile,
    LERPolynomial,
    LinearNoiseModel,
    certified,
    few_faults,
    general_noise,
)
from scalerqec.Stratified.certified import _Rest
from scalerqec.Stratified.conditional import ConditionalTable
from scalerqec.Stratified.confidence import bounded_interval

from .history_referee import problem


@pytest.fixture(autouse=True)
def own_time(monkeypatch):
    """The time limits count the processor time of this process: other work on the computer does not
    change the results.
    """
    for module in (certified, few_faults):
        monkeypatch.setattr(module, "perf_counter", time.process_time)


def never(det):
    return np.zeros((len(det), 1), bool)


def always(det):
    return np.ones((len(det), 1), bool)


def readout(p=0.2):
    """The logical error rate is p."""
    return LinearNoiseModel(f"R 0\nM({p}) 0\nOBSERVABLE_INCLUDE(0) rec[-1]", p)


def parity(n, p):
    """n equal errors, and a failure if an odd number of them happens."""
    return LinearNoiseModel(
        f"R 0\nREPEAT {n} {{\nX_ERROR({p}) 0\n}}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", p
    )


def surface(d, p=0.001):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        after_reset_flip_probability=p,
        before_measure_flip_probability=p,
        before_round_data_depolarization=p,
    )


def rows_of(histories, model, outcomes):
    """The rows of the referee's table in which these outcomes stand."""
    sizes = [len(f.weights) for f in model._factors]
    number = np.full(math.prod(sizes), -1)
    number[np.ravel_multi_index(histories.outcomes.T, sizes)] = np.arange(len(histories.outcomes))
    return number[np.ravel_multi_index(outcomes.T, sizes)]


def largest_weight(h, live, p, anchors, shares):
    """The bound on P_p(h) / q(h) that the anchors a >= p give, from q(h) >= share P_a(h) /
    P_a(live).
    """
    bounds, chance = [], h.probabilities(p)
    for a, share in zip(anchors, shares):
        if a >= p:
            there, ok = h.probabilities(a), live & (chance > 0)
            bounds.append(
                there[live].sum()
                / share
                * (math.inf if (there[ok] == 0).any() else (chance[ok] / there[ok]).max())
            )
    return min(bounds)


# The random histories: density of the mixture, and the largest weight


@pytest.mark.parametrize("seed", range(25))
def test_weights_and_their_bounds_against_every_history(seed):
    p, rng = problem(seed), np.random.default_rng(seed)
    h, model = p.histories, LinearNoiseModel(p.circuit, 0.01)
    keys = model._keys(np.where(h.outcomes > 0, model._first[:-1] + h.outcomes - 1, 0))
    for ps in (
        [0.003],
        [0, 1e-6, 0.002, 0.01, model.max_p / 3],
        [0.01, model.max_p],
        np.linspace(0.001, model.max_p, 12),
    ):
        for need in (0, 1, 2):
            rest, live = _Rest(model, None, np.array(ps), need), h.faults >= need
            rest.share(10 ** rng.uniform(0, 4, len(rest.at)))
            chances = np.array([h.probabilities(x) for x in ps]).T
            masses = chances[live].sum(axis=0)
            np.testing.assert_allclose(rest.mass, masses, rtol=1e-11, atol=1e-15)
            ps_, anchors, shares = np.array(ps)[rest.at], rest.mixture.anchors, rest.mixture.shares
            assert (
                set(anchors) <= set(ps_)
                and shares.sum() == pytest.approx(1)
                and shares.min() > 0.09 / len(shares)
            )
            np.testing.assert_allclose(
                rest.beyond(),
                chances[h.faults > need].sum(axis=0)[rest.at] / masses[rest.at],
                rtol=1e-9,
                atol=1e-13,
            )
            q = shares @ [h.probabilities(a) / h.probabilities(a)[live].sum() for a in anchors]
            drawn = live & (q > 0)
            assert not chances[live & ~drawn][:, rest.at].any()  # all that can happen can be drawn
            weights = chances[drawn][:, rest.at] / q[drawn, None]
            with np.errstate(divide="ignore"):
                np.testing.assert_allclose(
                    np.exp(rest.mixture.log_weights(keys[drawn], ps_)), weights, rtol=1e-10
                )
            bound = np.exp(rest.log_scale)
            assert (weights <= bound * (1 + 1e-10)).all()
            np.testing.assert_allclose(
                bound, [largest_weight(h, live, x, anchors, shares) for x in ps_], rtol=1e-10
            )
            if len(anchors) == 1:  # then the bound cannot be better
                np.testing.assert_allclose(bound, weights.max(axis=0), rtol=1e-10)
            top = int(h.faults.max())
            largest = np.exp(rest.mixture.largest(ps_, top))
            for k in range(need, top + 1):
                of_k = h.faults[drawn] >= k if k == top else h.faults[drawn] == k
                assert (weights[of_k] <= largest[:, k] * (1 + 1e-10)).all()
                if len(anchors) == 1 and 0 < anchors[0] < model.max_p and of_k.any():
                    np.testing.assert_allclose(largest[:, k], weights[of_k].max(axis=0), rtol=1e-10)


@pytest.mark.parametrize("seed", range(20))
def test_the_cheapest_plan(seed):
    """Against all ways to cut the p into groups, each of which is drawn at its largest p."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 9))
    steep = -np.sort(rng.uniform(0, [1, 5, 1000][seed % 3], n))
    if seed % 4 == 0:
        steep[-1] = -math.inf  # at the largest possible p some histories cannot happen
    needs, fee, best = 10 ** rng.uniform(0, 4, n), [0.0, 500.0][seed % 2], (math.inf, [], [])
    for cuts in itertools.product([False, True], repeat=n - 1):
        anchors, costs, begin = np.flatnonzero([*cuts, True]).tolist(), [], 0
        for a in anchors:
            costs.append(
                max(
                    needs[i]
                    * (
                        1
                        if i == a
                        else math.inf
                        if steep[i] - steep[a] > 700
                        else math.exp(steep[i] - steep[a])
                    )
                    for i in range(begin, a + 1)
                )
            )
            begin = a + 1
        best = min(best, (sum(costs) + fee * len(costs), anchors, costs))
    total, anchors, costs = certified._cheapest_plan(steep, needs, fee)
    assert (
        total == pytest.approx(best[0]) and anchors == best[1] and costs == pytest.approx(best[2])
    )


def test_failures_of_classes_that_are_never_drawn_are_not_forgotten():
    """At the largest p qubit 0 flips for certain.

    A sample taken there says nothing about histories without this flip.
    """
    model = LinearNoiseModel(
        "R 0 1 2\nX_ERROR(.5) 0\nX_ERROR(.05) 1\nX_ERROR(.05) 2\nM 0 1 2\nOBSERVABLE_INCLUDE(0) "
        "rec[-3] rec[-2] rec[-1]",
        0.1,
    )
    run = model.sample_until_accuracy(
        never, [model.max_p], exact_budget=0, seed=1, relative_error=0.05
    )
    assert run.converged and run.proposal_probabilities == (0.2,)
    here, elsewhere = run.curve([0.2, 0.19])
    assert here.reliable and here.unseen_failure_bound < 0.01
    assert not elsewhere.reliable and elsewhere.unseen_failure_bound > 0.05
    assert run.to_polynomial().covered == ((0.2, 0.2),)


# The run as a whole


@pytest.mark.parametrize("seed", range(10))
def test_a_run_step_by_step_against_the_referee(seed, monkeypatch):
    """The same histories, with the probabilities of the referee and with the rules of the
    certificate written out. GN-4: a failure counts P_p(h) / q(h) for the history h itself, not for
    a hidden number of trials that led to it.
    """
    p = problem(seed)
    h, model, histories = p.histories, LinearNoiseModel(p.circuit, 0.01), []
    sample = ConditionalTable.sample
    monkeypatch.setattr(
        ConditionalTable,
        "sample",
        lambda self, *a: histories.append(sample(self, *a)) or histories[-1],
    )
    ps = [[0, 0.004], [0.02], [0.002, 0.005, 0.01], [0.01, model.max_p]][seed % 4]
    budget, confidence, relative, absolute, max_shots = (
        [0, 1, 12][seed % 3],
        [0.9, 0.99][seed % 2],
        0.15,
        1e-4,
        6000,
    )
    run = model.sample_until_accuracy(
        p.decoder,
        ps,
        exact_budget=budget,
        confidence=confidence,
        relative_error=relative,
        absolute_error=absolute,
        max_shots=max_shots,
        max_seconds=None,
        batch_size=100,
        seed=seed,
    )
    need, chances = run.exact_faults + 1, np.array([h.probabilities(x) for x in ps]).T
    live = h.faults >= need
    exact, left = chances[~live & p.failed].sum(axis=0), chances[live].sum(axis=0)
    width = max((part.shape[1] for part in histories), default=1)
    outcomes = model._outcomes(
        np.concatenate(
            [
                np.zeros((0, width), int),
                *(np.pad(part, ((0, 0), (0, width - part.shape[1]))) for part in histories),
            ]
        )
    )
    # those of the pilot came first, and do not count
    rows = rows_of(h, model, outcomes)[-run.shots or len(outcomes) :]

    open_, anchors, shares = left > 0, run.proposal_probabilities, np.array(run.proposal_shares)
    assert len(rows) == run.shots and (len(outcomes) > run.shots) == (
        run.shots > 0 and open_.sum() > 1
    )
    q = (
        shares @ [h.probabilities(a) / h.probabilities(a)[live].sum() for a in anchors]
        if anchors
        else np.ones(len(live))
    )
    scale = np.array(
        [
            largest_weight(h, live, x, anchors, shares) if s and anchors else 0
            for x, s in zip(ps, left)
        ]
    )
    looks = [32]
    while looks[-1] < max_shots:
        looks.append(min(max_shots, math.ceil(looks[-1] * 1.25)))
    delta = (1 - confidence) / (open_.sum() * len(looks))
    low, high, ended = np.zeros(len(ps)), left.copy(), False
    for n in [0, *looks]:
        assert not ended
        if n:
            y = (p.failed[rows[:n], None] * chances[rows[:n]] / q[rows[:n], None])[
                :, open_
            ] / scale[open_]
            assert (y <= 1 + 1e-12).all()
            mean, variance = np.zeros(len(ps)), np.zeros(len(ps))
            mean[open_], variance[open_] = y.mean(axis=0).clip(0, 1), y.var(axis=0, ddof=1)
            a, b = bounded_interval(mean[open_], variance[open_], n, delta)
            low[open_], high[open_] = (
                np.maximum(low[open_], a * scale[open_]),
                np.minimum(high[open_], b * scale[open_]),
            )
            raw = exact + mean * scale
        else:
            raw, variance = exact, np.zeros(len(ps))
        met = np.maximum(raw - exact - low, exact + high - raw) <= absolute + relative * (
            exact + low
        )
        ended = met.all() or n == max_shots
        if n == run.shots:
            break
    assert (
        ended
        and run.converged == met.all()
        and [e.accuracy_met for e in run.estimates] == met.tolist()
    )
    value = np.clip(raw, exact + low, exact + high)
    error = np.maximum(value - exact - low, exact + high - value)
    for i, e in enumerate(run.estimates):
        assert (e.p, e.ler, e.lower, e.upper, e.error_bound) == pytest.approx(
            (ps[i], value[i], exact[i] + low[i], min(1, exact[i] + high[i]), error[i]),
            rel=1e-8,
            abs=2e-11,
        )
        # not if failures that were missed could add more than a tenth
        known = not open_[i] or n and 3 * scale[i] / n <= 0.1 * value[i]
        assert e.standard_error == pytest.approx(
            scale[i] * math.sqrt(variance[i] / max(n, 1)) if known else math.nan,
            rel=1e-7,
            abs=1e-15,
            nan_ok=True,
        )
        assert e.lower <= p.rate(e.p) <= e.upper
    for x in (ps[-1] / 2, ps[-1]) if n else ():  # `curve` at any p, from the same histories
        chance, top = h.probabilities(x), int(h.faults[rows].max()) + 1
        weights, failed = chance[rows] / q[rows], p.failed[rows]
        unseen = 0.0
        for k in range(need, top + 1):
            of_k = live & (h.faults == k if k < top else h.faults >= top)
            if not of_k.any() or k == 0 and (h.faults[rows] == 0).any():
                continue
            bounds = [math.inf]
            for a, share in zip(anchors, shares):
                if a == x or 0 < a < model.max_p:
                    bounds.append(
                        h.probabilities(a)[live].sum()
                        / share
                        * (1 if a == x else (chance[of_k] / h.probabilities(a)[of_k]).max())
                    )
            largest, found = min(bounds), weights[failed & (h.faults[rows] == k)]
            if not len(found) or found.mean() < 0.3333333 * largest:
                unseen += min(chance[of_k].sum(), 3 / n * largest)
        if failed.all():
            unseen += 3 / n * weights.mean()
        (e,) = run.curve(x)
        assert e.ler == pytest.approx(
            chance[~live & p.failed].sum() + (weights * failed).mean(), rel=1e-8, abs=1e-15
        )
        assert e.standard_error == pytest.approx(
            (weights * failed).std(ddof=1) / math.sqrt(n), rel=1e-7, abs=1e-15
        )
        assert e.minimum_ess == pytest.approx(weights.sum() ** 2 / (weights @ weights), rel=1e-8)
        assert e.missing_probability_mass == 0 and e.unseen_failure_bound == pytest.approx(
            unseen, rel=1e-8, abs=1e-15
        )
    counts = {}
    for row in rows:
        key = int(h.faults[row]), int(h.weight[row])
        counts[key] = counts.get(key, np.zeros(2, int)) + [1, p.failed[row]]
    assert run.joint_counts == tuple((*key, *counts[key].tolist()) for key in sorted(counts))
    assert run.sample_counts == {
        w: sum(n[0] for (_, v), n in counts.items() if v == w)
        for w in sorted({w for _, w in counts})
    }
    assert run.exact_histories == (~live).sum()


@pytest.mark.parametrize("budget", [0, 40, 2_000_000])
def test_the_truth_is_in_all_intervals(budget):
    """30 random circuits with all kinds of noise, at four p each."""
    sampled = 0
    for seed in range(30):
        p = problem(seed)
        model = LinearNoiseModel(p.circuit, 0.01)
        ps = [0.0, 0.003, 0.02, model.max_p]
        run = model.sample_until_accuracy(
            p.decoder, ps, exact_budget=budget, max_shots=2000, seed=seed
        )
        for e in run.estimates:
            truth = p.rate(e.p)
            assert (
                e.lower <= truth <= e.upper
                and e.lower <= e.ler <= e.upper
                and abs(e.ler - truth) <= e.error_bound * (1 + 1e-9) + 1e-300
            )
            assert not e.accuracy_met or abs(e.ler - truth) <= 0.1 * truth * (1 + 1e-9)
        sampled += run.shots > 0
        if budget == 2_000_000:
            assert run.converged and run.shots == 0 and run.exact_histories == len(p.failed)
            polynomial = run.to_polynomial()
            assert polynomial.covered is None
            for q in (1e-5, 0.007, model.max_p / 2):
                assert polynomial(q) == pytest.approx(p.rate(q), rel=1e-11)
    assert (sampled > 20) == (budget < 2_000_000)


@pytest.mark.parametrize(
    "confidence, p, max_shots", [(0.05, 0.05, 40), (0.5, 0.05, 63), (0.05, 0.4, 79)]
)
def test_exact_coverage_of_a_whole_run(confidence, p, max_shots):
    """One trial fails with probability p.

    All sequences of shots, by the number of failures at every look.
    """
    looks = [n for n in (32, 40, 50, 63, 79) if n < max_shots] + [max_shots]
    # failures and interval so far, and the probability of this
    state, before = {(0, 0.0, 1.0): 1.0}, 0
    for n in looks:
        share, after = np.arange(n + 1) / n, {}
        a, b = bounded_interval(
            share, share * (1 - share) * n / (n - 1), n, (1 - confidence) / len(looks)
        )
        chances = binom.pmf(np.arange(n - before + 1), n - before, p)
        for (failures, low, high), chance in state.items():
            for f, more in enumerate(chances, failures):
                key = f, max(low, a[f]), min(high, b[f])
                after[key] = after.get(key, 0) + chance * more
        state, before = after, n
    missed = sum(chance for (_, low, high), chance in state.items() if not low <= p <= high)
    assert sum(state.values()) == pytest.approx(1) and 0 < missed < 1 - confidence
    for seed in range(5):  # and the program has these intervals
        run = readout(p).sample_until_accuracy(
            never,
            [p],
            confidence=confidence,
            exact_budget=0,
            relative_error=1e-6,
            max_shots=max_shots,
            seed=seed,
        )
        (e,), n = run.estimates, run.shots
        assert n == max_shots and any(
            f == round(e.ler * n) and (e.lower, e.upper) == pytest.approx((low, high), rel=1e-9)
            for f, low, high in state
        )


def test_coverage_over_many_runs():
    """A low confidence and several p: the intervals must still hold together in more runs than
    promised.
    """
    p = problem(3)
    model, ps = LinearNoiseModel(p.circuit, 0.01), [0.002, 0.01, 0.05]
    truth, wrong, stops = [p.rate(x) for x in ps], 0, set()
    for seed in range(40):
        run = model.sample_until_accuracy(
            p.decoder,
            ps,
            exact_budget=1,
            confidence=0.3,
            relative_error=0.6,
            max_shots=20_000,
            seed=seed,
        )
        assert run.converged
        outside = any(not e.lower <= t <= e.upper for e, t in zip(run.estimates, truth))
        assert outside or all(abs(e.ler - t) <= 0.6 * t for e, t in zip(run.estimates, truth))
        wrong += outside
        stops.add(run.shots)
    assert len(stops) > 2 and wrong < 0.7 * 40  # the data decide when it ends


# What a run promises (version 1.1.0 did, too)


@pytest.mark.parametrize("family", FAMILIES)
def test_complete_enumeration_against_the_pauli_algebra(family):
    decoder = LookupDecoder(exact_joint("repetition_3", family, 0.05))
    model = LinearNoiseModel(
        circuit_at("repetition_3", family, 0.05), 0.05, compile_responses=False
    )
    ps = [0, 0.001, 0.05, 0.2, model.max_p]
    run = model.sample_until_accuracy(
        decoder,
        ps[::-1] + ps,
        relative_error=1e-10,
        max_shots=0,
        exact_budget=100_000,
        max_seconds=None,
    )
    assert run.converged and run.shots == 0 and [e.p for e in run.estimates] == ps
    polynomial = run.to_polynomial()
    for p in ps + [0.007, 0.13]:
        assert polynomial(p) == pytest.approx(
            decoder.failure_mass(exact_joint("repetition_3", family, p)).sum(), rel=1e-10, abs=2e-14
        )
    control = polynomial.metadata["accuracy_control"]
    assert control["certified_p_values"] == ps and control["exact_histories"] == run.exact_histories


@pytest.mark.parametrize("family", ["nonuniform_single", "heralded_pauli"])
def test_rare_failures(family):
    """Weights and effective sample sizes looked harmless here, although the failures had been
    missed.
    """
    decoder = LookupDecoder(exact_joint("repetition_7", family, 0.05))
    model = LinearNoiseModel(circuit_at("repetition_7", family, 0.05), 0.05)
    for budget in (300, 2_000_000):
        run = model.sample_until_accuracy(
            decoder,
            [0.001, 0.01, 0.05],
            seed=130927,
            max_seconds=None,
            exact_budget=budget,
            max_shots=100_000,
        )
        assert run.converged or budget == 300
        for e in run.estimates:
            truth = decoder.failure_mass(exact_joint("repetition_7", family, e.p)).sum()
            assert e.lower <= truth <= e.upper and abs(e.ler - truth) <= (
                0.1 * truth if e.accuracy_met else e.error_bound
            )


def test_the_polynomial_of_a_run(tmp_path):
    model, grid = parity(8, 0.2), np.array([0, 0.03, 0.05, 0.13, 0.25, 0.4])
    run = model.sample_until_accuracy(
        never,
        [0, 0.05, 0.25, 0.45],
        relative_error=0.2,
        absolute_error=0.005,
        exact_budget=4,
        max_shots=100_000,
        seed=17,
    )
    assert run.converged and run.shots and run.exact_faults == 3
    assert type(run) is AccuracyControlledProfile is CertifiedProfile  # which is the older name
    polynomial = run.to_polynomial()
    assert polynomial.degree == 8
    np.testing.assert_allclose(polynomial(grid), (1 - (1 - 2 * grid) ** 8) / 2, atol=0.035)
    for e, c in zip(run.estimates, run.curve([e.p for e in run.estimates])):
        assert polynomial(e.p) == pytest.approx(
            e.ler, rel=2e-12, abs=1e-15
        ) and c.ler == pytest.approx(e.ler, rel=2e-12, abs=1e-15)
        assert c.standard_error == pytest.approx(e.standard_error, rel=1e-9, abs=1e-15)
    parts = [run.weight_polynomial(w) for w in range(9)]
    np.testing.assert_allclose(
        sum(x(grid) for x in parts), polynomial(grid), rtol=1e-12, atol=1e-15
    )
    # judged one by one
    assert parts[3](0.1) == pytest.approx(math.comb(8, 3) * 0.1**3 * 0.9**5, rel=1e-12)
    assert (
        parts[1].metadata["pauli_weight"] == 1
        and not parts[1].metadata["accuracy_reached"]
        and polynomial.metadata["accuracy_reached"]
    )
    for one in (parts[1], polynomial):  # the older names of the same
        assert one.metadata["accuracy_certified"] == one.metadata["accuracy_reached"]
    polynomial.save(tmp_path / "polynomial")
    loaded = LERPolynomial.load(tmp_path / "polynomial")
    np.testing.assert_array_equal(loaded(grid), polynomial(grid))
    assert loaded.metadata == polynomial.metadata and loaded.covered == polynomial.covered
    assert len(polynomial.covered) > 1 and all(
        b < c for (_, b), (c, _) in zip(polynomial.covered, polynomial.covered[1:])
    )
    with pytest.raises(ValueError, match="weight must be an integer"):
        run.weight_polynomial(-1)


def test_the_polynomial_is_as_accurate_as_the_estimates():
    """If any of 12 errors is a failure, nearly all histories fail, and the interval ends at 1.

    The estimate is cut off there, the polynomial is not.
    """
    circuit = (
        "R 0\nM(0.1)"
        + " 0" * 12
        + "".join(f"\nDETECTOR rec[-{k}]" for k in range(1, 13))
        + "\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    model, ps, cut = LinearNoiseModel(circuit, 0.1), [0.2, 0.3, 0.5], 0
    for seed in (0, 3, 11, 12, 13):
        run = model.sample_until_accuracy(
            lambda det: (det[:, 0] ^ det.any(axis=1))[:, None],
            ps,
            relative_error=0.2,
            exact_budget=0,
            seed=seed,
        )
        assert run.converged
        for e, value in zip(run.estimates, run.to_polynomial()(ps)):
            assert max(value - e.lower, e.upper - value) <= 0.2 * e.lower * (
                1 + 1e-9
            ) and e.ler == pytest.approx(min(value, e.upper), rel=1e-9)
            cut += value > e.upper
    assert cut


def test_a_polynomial_is_covered_where_it_was_certified_even_if_modestly():
    run = readout(0.001).sample_until_accuracy(
        never, [0.001], relative_error=0, absolute_error=0.1, exact_budget=0, seed=2
    )
    assert run.converged and run.shots < 2000
    polynomial = run.to_polynomial()
    assert polynomial.covered == ((0, 0), (0.001, 0.001)) and polynomial(0.001) == pytest.approx(
        run.estimates[0].ler, rel=1e-12
    )


def test_failures_that_were_not_seen_do_not_certify_zero():
    run = readout(1e-8).sample_until_accuracy(
        never, [1e-8], exact_budget=0, max_shots=256, seed=3, max_seconds=None
    )
    (e,) = run.estimates
    assert (
        run.status == "budget_exhausted"
        and run.shots == 256
        and "Maximum sample count" in run.reason
    )
    assert e.ler == e.lower == 0 and e.upper > 1e-8 and not e.accuracy_met
    with pytest.raises(RuntimeError, match="Accuracy target was not met"):
        run.to_polynomial()
    with pytest.raises(RuntimeError, match="Accuracy target was not met"):
        run.weight_polynomial(0)
    polynomial = run.to_polynomial(allow_unconverged=True)
    assert (
        polynomial.metadata["accuracy_control"]["certified_p_values"] == []
        and not polynomial.metadata["accuracy_reached"]
    )
    with pytest.raises(ValueError, match="do not determine"):
        polynomial(1e-8)


def test_stricter_requests_take_more_shots_and_seeds_reproduce():
    model, ps = readout(), np.linspace(0.02, 0.3, 11)

    def run(relative, seed=4):
        return model.sample_until_accuracy(
            never, ps, relative_error=relative, exact_budget=0, seed=seed, max_seconds=None
        )

    loose, strict = run(0.3), run(0.08)
    assert loose.converged and strict.converged and strict.shots > 3 * loose.shots
    assert len(loose.proposal_probabilities) < len(ps)  # the other p are bounded by these
    for r, tolerance in ((loose, 0.3), (strict, 0.08)):
        assert all(
            e.lower <= e.p <= e.upper and abs(e.ler - e.p) <= tolerance * e.p for e in r.estimates
        )
    assert run(0.3).estimates == loose.estimates and run(0.3).joint_counts == loose.joint_counts
    assert run(0.3, seed=5).estimates != loose.estimates


@pytest.mark.filterwarnings("ignore:The circuit contains no noise")
def test_a_history_without_faults_may_fail():
    model = LinearNoiseModel("R 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1)
    run = model.sample_until_accuracy(always, [0, 0.1])
    assert (
        run.converged
        and run.exact_histories == 1
        and all(e.ler == e.upper == 1 for e in run.estimates)
    )
    # without noise every p is possible
    run = model.sample_until_accuracy(always, [0, 0.1, 5], exact_budget=0, seed=1)
    assert run.converged and all(
        (e.ler, e.upper) == (1, 1) and e.lower > 0.9 for e in run.estimates
    )
    for budget in (0, 1):
        (at_zero, other) = (
            readout()
            .sample_until_accuracy(
                always, [0, 0.2], exact_budget=budget, seed=1, relative_error=0.05
            )
            .estimates
        )
        assert at_zero.ler > 0.95 and at_zero.upper == 1 and other.lower <= 0.8 <= other.upper


def test_no_noise_at_all():
    for circuit in (
        "R 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]",
        "R 0\nX_ERROR(0) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]",
    ):
        with pytest.warns(UserWarning, match="no noise"):  # perhaps it was forgotten
            model = LinearNoiseModel(circuit, 0.1)
        run = model.sample_until_accuracy(never, [0.1, 70])  # a zero that was proved
        assert (
            run.converged
            and run.shots == 0
            and [(e.lower, e.upper) for e in run.estimates] == [(0, 0)] * 2
        )
        assert run.to_polynomial()([0.2, 1e6]).tolist() == [0, 0]
        run = model.sample_until_accuracy(never, [0.1], absolute_error=0.05, exact_budget=0, seed=1)
        assert (
            run.converged
            and [x[:2] for x in run.joint_counts] == [(0, 0)]
            and run.to_polynomial()(0.2) == 0
        )


def test_most_histories_have_many_faults():
    run = parity(20, 0.9).sample_until_accuracy(
        never, [0.9], relative_error=0.2, exact_budget=0, seed=4
    )
    (e,), truth = run.estimates, (1 - (-0.8) ** 20) / 2
    assert run.converged and max(run.sample_counts) > 16
    assert e.lower <= truth <= e.upper and abs(e.ler - truth) <= 0.2 * truth


def test_two_trials():
    model = LinearNoiseModel(
        "R 0 1\nM(.1) 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1
    )
    # wrong if both flip
    run = model.sample_until_accuracy(lambda det: (det[:, 1] & ~det[:, 0])[:, None], [0.01, 0.1])
    assert run.converged and run.shots == 0 and run.exact_histories == 4 and run.exact_faults == 2
    assert run.to_polynomial()(0.01) == pytest.approx(1e-4, rel=1e-12)


def test_the_order_of_the_probabilities():
    a, b = (
        readout().sample_until_accuracy(never, ps).estimates
        for ps in ([0.3, 0.1, 0.3], (p for p in (0.1, 0.3)))
    )
    assert a == b and [e.p for e in a] == [0.1, 0.3]
    for one in (0.3, np.float64(0.3), np.array(0.3), np.array([0.3])):
        assert readout().sample_until_accuracy(never, one).estimates == a[1:]


def test_distant_p_are_served_by_the_same_shots():
    run = readout(0.1).sample_until_accuracy(
        never, [0.01, 0.49, 1.0], relative_error=0.1, exact_budget=0, seed=8
    )
    assert run.converged and len(run.proposal_probabilities) == 3
    assert all(e.lower <= e.p <= e.upper for e in run.estimates)


def test_several_p_together_do_not_take_more_shots_than_one_after_the_other():
    """Most shots are drawn at the p that needs most of them.

    In equal shares the five p would take five times as many.
    """
    model, decoder, ps = (
        LinearNoiseModel(surface(3), 0.001),
        Decoder(surface(3)),
        [1e-3, 0.01, 0.02, 0.05, 0.1],
    )
    options = dict(exact_budget=300, relative_error=0.2, seed=1)
    single = [model.sample_until_accuracy(decoder, [p], **options) for p in ps]
    run = model.sample_until_accuracy(decoder, ps, **options)
    assert (
        run.converged
        and run.exact_faults == 1
        and all(r.converged and r.exact_faults == 1 for r in single)
    )
    assert run.shots < 1.8 * sum(r.shots for r in single) < 0.7 * len(ps) * single[0].shots


def test_a_curve_with_many_p():
    """40 p up to 0.1, where a shot has 40 faults.

    An anchor bounds only the p below it, and not those far away.
    """
    circuit = SI1000NoiseModel(0.002).apply(
        stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3)
    )
    model, decoder, ps = (
        LinearNoiseModel(circuit, 0.002),
        Decoder(circuit),
        np.geomspace(1e-4, 0.1, 40),
    )
    run = model.sample_until_accuracy(decoder, ps, relative_error=0.2, max_shots=300_000, seed=1)
    assert run.converged and len(run.proposal_probabilities) > 10
    for i in (22, 32, 39):
        det, obs = (
            model.circuit_at(ps[i])
            .compile_detector_sampler(seed=i)
            .sample(20_000, separate_observables=True, bit_packed=True)
        )
        rate = decoder.failures(det, obs).mean()
        sigma, e = math.sqrt(rate / 20_000), run.estimates[i]
        assert e.lower - 4 * sigma < rate < e.upper + 4 * sigma


def test_the_plan_for_many_p_on_a_larger_circuit():
    """40 p between 1e-5 and 0.03 at distance 5.

    If each of them needs 1000 shots of its own, 17,000 of the mixture do for all: so few anchors
    are enough, and none of them is too far away from the p that it serves.
    """
    circuit = SI1000NoiseModel(0.001).apply(
        stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=5)
    )
    rest = _Rest(
        LinearNoiseModel(circuit, 0.001, compile_responses=False),
        never,
        np.geomspace(1e-5, 0.03, 40),
        3,
    )
    needs = np.full(40, 1000.0)
    rest.share(needs)
    assert (needs * np.exp(rest.log_scale - np.log(rest.mass))).max() < 18_000 and len(
        rest.mixture.anchors
    ) < 20


def test_a_large_circuit_is_ready_in_time():
    """102,948 faults, with 25,000 different effects.

    To sort these out once took four times as long as to read the circuit, whatever max_seconds was.
    """
    circuit = SI1000NoiseModel(0.001).apply(
        stim.Circuit.generated("surface_code:rotated_memory_z", distance=11, rounds=11)
    )
    start = time.process_time()
    model = LinearNoiseModel(circuit, 0.001)
    unit = time.process_time() - start  # a slow computer gets more time
    run = model.sample_until_accuracy(
        never, [1e-3], relative_error=0.01, max_seconds=3 * unit, seed=1
    )
    assert time.process_time() - start < 5 * unit and run.shots > 1000 and run.exact_faults >= 0


# What is not known


def test_a_standard_error_that_says_nothing_is_not_given():
    """Without a single failure it would be 0, as if the estimate were exact.

    With ten failures it is given only by `curve`, which looks at the failures that were seen: here
    none can count more than they do.
    """
    for shots, error in ((300, math.nan), (10_000, math.nan), (100_000, 1e-4)):
        run = readout(0.001).sample_until_accuracy(
            never,
            [0.001],
            relative_error=0.01,
            exact_budget=0,
            max_shots=shots,
            max_seconds=None,
            seed=1,
        )
        (e,) = run.estimates
        assert e.lower <= 0.001 <= e.upper and e.standard_error == pytest.approx(
            error, rel=0.2, nan_ok=True
        )
        assert run.curve(0.001)[0].reliable == (shots > 300)


def test_a_curve_looks_at_few_shots_without_failures(monkeypatch):
    """If every place has a rate of its own, nearly every shot is a record.

    A curve, and with it the ranges of a polynomial, took longer than the run. Only the effective
    number of samples may change if most records without failures are left out.
    """
    rates = np.linspace(0.1, 0.5, 14)
    rates[1] = rates[0]  # so that some records have shots of both kinds
    noise = "\n".join(f"X_ERROR({r}) {q}\nM {q}\nDETECTOR rec[-1]" for q, r in enumerate(rates))
    model, ps = (
        LinearNoiseModel(f"{noise}\nM 14\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1),
        [0.04, 0.1, 0.12],
    )

    def decoder(det):
        return (np.isin(det.sum(axis=1), [4, 5]) & (det[:, 0] >= det[:, 1]))[:, None]

    ratio, sizes = LinearNoiseModel._log_ratio, []
    monkeypatch.setattr(
        LinearNoiseModel,
        "_log_ratio",
        lambda self, keys, ps: sizes.append(len(keys)) or ratio(self, keys, ps),
    )
    profile = model.sample_profile(decoder, shots_per_weight=800, exact_budget=0, seed=1)
    for judged in (
        lambda: model.sample_until_accuracy(
            decoder, [0.05, 0.1], max_shots=5000, relative_error=1e-3, exact_budget=0, seed=1
        ),
        lambda: GeneralNoiseProfile(
            model, profile.few, profile.keys, profile.shots, profile.failures
        ),
    ):
        curves, looked = [], []
        for most in (10**6, 100):
            monkeypatch.setattr(general_noise, "MOST_QUIET", most)
            result = judged()
            sizes.clear()
            curves.append(result.curve(ps))
            looked.append(sum(sizes))
        assert looked[1] < looked[0] - 500 > 500
        for e, a in zip(*curves):
            assert a.minimum_ess == pytest.approx(e.minimum_ess, rel=0.2)
            assert dataclasses.astuple(dataclasses.replace(a, minimum_ess=0)) == pytest.approx(
                dataclasses.astuple(dataclasses.replace(e, minimum_ess=0)), rel=1e-12
            )


def test_the_memory_of_a_run_does_not_grow_with_every_shot(monkeypatch):
    """If every place has a rate of its own, nearly every shot is a record.

    Ten million of them, of a surface code of distance 5, took more than 3 GB, and the run ended
    with a MemoryError after all the work. Now most records without a failure are left out again and
    again, and nothing else changes.
    """
    noise = "".join(
        f"X_ERROR({r}) {q}\nM {q}\nDETECTOR rec[-1]\n"
        for q, r in enumerate(np.linspace(0.1, 0.5, 12))
    )
    model, kept, together = (
        LinearNoiseModel(f"{noise}M 12\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1),
        [],
        general_noise.group,
    )
    monkeypatch.setattr(
        general_noise,
        "group",
        lambda parts, *args: kept.append(sum(map(len, parts))) or together(parts, *args),
    )

    def run(quiet, loose):
        monkeypatch.setattr(general_noise, "MOST_QUIET", quiet)
        monkeypatch.setattr(general_noise, "MOST_LOOSE", loose)
        kept.clear()
        result = model.sample_until_accuracy(
            lambda det: det.sum(axis=1, keepdims=True) == 7,
            [0.1],
            max_shots=30_000,
            relative_error=1e-3,
            exact_budget=0,
            batch_size=200,
            seed=1,
        )
        return result, max(kept)

    (all_, most), (few, less) = run(10**9, 10**9), run(50, 10_000)
    assert (
        less < most / 3 and len(few._records[0]) < len(all_._records[0]) / 2 and few.shots == 30_000
    )
    assert (
        few.estimates == all_.estimates
        and few.joint_counts == all_.joint_counts
        and few._records[1].sum() == few.shots
    )
    ps = np.array([0.03, 0.1, 0.15])
    assert (
        few.to_polynomial(allow_unconverged=True)(ps, extrapolate=True).tolist()
        == all_.to_polynomial(allow_unconverged=True)(ps, extrapolate=True).tolist()
    )


def test_the_pilot_does_not_use_the_random_numbers_of_the_shots_that_count(monkeypatch):
    """Else the mixture, which must be fixed before them, would depend on them."""
    model, draw, seen = LinearNoiseModel(surface(3), 0.005), _Rest.draw, []
    monkeypatch.setattr(
        _Rest,
        "draw",
        lambda self, shots, rng: (
            seen.append(rng.bit_generator.state["state"]["state"]) or draw(self, shots, rng)
        ),
    )
    run = model.sample_until_accuracy(
        Decoder(model.circuit), [0.001, 0.005], exact_budget=100, max_shots=500, seed=1
    )
    assert run.shots == 500 and len(set(seen)) == len(seen) > 14  # 13 looks, and the pilot


def test_records_are_put_together_in_between(monkeypatch):
    """So the memory that they take grows with the number of different histories, not with the
    number of shots.
    """
    monkeypatch.setattr(general_noise, "MOST_LOOSE", 1_000_000)
    records, shots, failures = (
        general_noise.Records(9),
        np.zeros(90_000, int),
        np.zeros(90_000, int),
    )
    for first in range(0, 30_000, 2_000):
        numbers = np.arange(first, first + 60_000)
        failed = (numbers + first // 2_000) % 7 == 0
        records.add(np.column_stack([numbers // 300, numbers % 300]), failed)
        shots[numbers] += 1
        failures[numbers] += failed
    assert len(records._parts) < 10  # and not 15
    keys, n, f = records.merged()
    seen = np.flatnonzero(shots)
    np.testing.assert_array_equal(300 * keys[:, 0] + keys[:, 1], seen)
    np.testing.assert_array_equal(n, shots[seen])
    np.testing.assert_array_equal(f, failures[seen])


def test_a_value_that_is_no_probability_is_not_reliable():
    """Eight errors of probability p / 2, and two are too many.

    Shots for p = 1.98 hardly ever have only two of them: if one does, it counts millions at p =
    1.2. No other shot can count more, so nothing that was not seen makes this value doubtful.
    """
    qubits = " 0 1 2 3 4 5 6 7"
    model = LinearNoiseModel(
        f"R{qubits}\nX_ERROR(0.005){qubits}\nM{qubits}\n"
        + "\n".join(f"DETECTOR rec[-{8 - i}]" for i in range(8))
        + "\nOBSERVABLE_INCLUDE(0) rec[-1]",
        0.01,
    )

    def decoder(det):  # wrong if two or more errors happen
        return (det[:, -1] ^ (det.sum(axis=1) > 1))[:, None]

    run = model.sample_until_accuracy(decoder, [1.98], exact_budget=0, seed=1)
    for lucky in (0, 1):
        k = np.array([2, 7, 8])
        keys = np.column_stack([k, k, *(np.where(k > i, 0, 1) for i in range(8))])
        e = dataclasses.replace(
            run, _records=(keys, np.array([lucky, 4, 120]), np.array([lucky, 4, 120]))
        ).curve(1.2)[0]
        assert (e.ler > 1.1) == (lucky == 1) and not (e.ler > 1.1 and e.reliable), e


# Limits of floating-point numbers


def test_a_tiny_reference_and_the_ends_of_the_domain():
    run = readout(1e-310).sample_until_accuracy(
        never, [0, 0.5, 1], relative_error=0.2, absolute_error=0.02, exact_budget=0, seed=4
    )
    assert run.converged and all(e.lower <= e.p <= e.upper for e in run.estimates)
    run = readout(1e-310).sample_until_accuracy(never, [0, 0.5, 1])
    assert run.converged and [e.ler for e in run.estimates] == pytest.approx([0, 0.5, 1], rel=1e-10)


def test_rates_that_floating_point_numbers_cannot_hold():
    two = LinearNoiseModel(
        "R 0 1\nM(.1) 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1
    )

    def decoder(det):
        return (det[:, 1] & ~det[:, 0])[:, None]

    for budget in (0, 1, 2_000_000):
        run = two.sample_until_accuracy(
            decoder, [1e-200, 0.1], exact_budget=budget, seed=1, max_shots=300_000
        )
        tiny, other = run.estimates
        if budget == 2_000_000:
            assert (
                run.status == "numerical_limit"
                and "too small" in run.reason
                and tiny.upper == 1
                and math.isnan(tiny.standard_error)
            )
        else:  # a random sample does not know how small the rate is
            assert run.status == "budget_exhausted" and 0 < tiny.upper < (1e-4, 1e-204)[budget]
        assert (
            tiny.lower == 0
            and not tiny.accuracy_met
            and other.accuracy_met
            and other.lower <= 0.01 <= other.upper
        )
    # that is good enough
    run = two.sample_until_accuracy(decoder, [1e-200, 0.1], absolute_error=1e-6)
    assert run.converged and run.estimates[0].upper < 1e-280
    # All single faults are judged, and what is left has a probability of 1e-400.
    run = two.sample_until_accuracy(decoder, [1e-200], exact_budget=3)
    assert run.status == "numerical_limit" and run.exact_faults == 1 and run.shots == 0
    for budget in (1, 3):  # but a rate of 1e-200 can be found, by random histories, too
        run = two.sample_until_accuracy(never, [1e-200], exact_budget=budget, seed=1)
        assert (
            run.converged
            and (run.shots > 0) == (budget == 1)
            and run.estimates[0].ler == pytest.approx(1e-200, rel=0.1, abs=0)
        )


def test_a_tiny_exact_part_is_not_a_tiny_rate():
    """At p = 0.99 the histories with one or two of 200 errors have a probability of 1e-392, and
    some of them fail.
    """
    run = parity(200, 0.3).sample_until_accuracy(never, [0.99], relative_error=0.4, seed=1)
    (e,), truth = run.estimates, (1 - 0.98**200) / 2
    assert run.converged and run.exact_faults == 2 and e.lower <= truth <= e.upper


def test_a_tolerance_below_the_resolution():
    run = readout().sample_until_accuracy(never, [0.1, 0.2], relative_error=1e-30)
    assert (
        run.status == "numerical_limit"
        and "Floating-point resolution" in run.reason
        and run.shots == 0
    )
    assert all(0 < e.p - e.lower < 1e-11 and 0 < e.upper - e.p < 1e-11 for e in run.estimates)


@pytest.mark.parametrize(
    "options",
    [
        {"relative_error": 1e-200},
        {"relative_error": 0, "absolute_error": 5e-324},
        {"absolute_error": 1e300},
    ],
)
def test_absurd_tolerances(options):
    """They ask for more shots than there are numbers, or for none."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run = readout().sample_until_accuracy(
            never, [1e-200, 0.1, 0.2], exact_budget=0, max_shots=100, seed=1, **options
        )
    assert (
        run.converged == ("relative_error" not in options)
        and run.shots in (0, 100)
        and all(e.lower <= e.p <= e.upper for e in run.estimates)
    )


def test_a_single_shot():
    run = readout().sample_until_accuracy(never, [0.1], exact_budget=0, max_shots=1, seed=1)
    (e,) = run.estimates
    assert run.shots == 1 and math.isnan(e.standard_error) and e.lower <= 0.1 <= e.upper
    run = readout().sample_until_accuracy(never, [0.1], exact_budget=0, max_shots=0)
    assert (
        run.status == "budget_exhausted"
        and run.shots == 0
        and (run.estimates[0].lower, run.estimates[0].upper) == pytest.approx((0, 1))
    )
    assert not run.curve([0.1])[0].reliable and run.curve([0.1])[
        0
    ].missing_probability_mass == pytest.approx(1)


# Wrong use


def test_a_decoder_that_changes_its_mind():
    """The interval that is returned has the two in it that contradict each other.

    (It used to end before it began.)
    """
    model, calls = (
        LinearNoiseModel("R 0\nM(0.5) 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.5),
        0,
    )

    def decoder(det):  # always wrong, later always right
        nonlocal calls
        calls += len(det)
        return ~det if calls < 20_000 else det

    # 1e-9 needs no shots, but the accuracy is worth nothing there, too
    for ps, budget in (([0.25, 0.5], 0), ([1e-9, 0.5], 1)):
        calls = 0
        run = model.sample_until_accuracy(
            decoder, ps, exact_budget=budget, relative_error=1e-4, max_seconds=None, seed=1
        )
        assert (
            run.status == "inconsistent_bounds"
            and "deterministic" in run.reason
            and not run.converged
        )
        assert run.estimates[-1].lower < 0.95 and run.estimates[-1].upper > 0.99
        assert all(e.lower <= e.ler <= e.upper and not e.accuracy_met for e in run.estimates)


@pytest.mark.parametrize(
    "options, match",
    [
        ({"relative_error": -1}, "tolerances"),
        ({"relative_error": 0}, "tolerances"),
        ({"absolute_error": math.nan}, "tolerances"),
        ({"absolute_error": -1e-9}, "tolerances"),
        ({"relative_error": 10}, "0.1 means 10 %"),
        ({"absolute_error": math.inf}, "tolerances"),
        ({"confidence": 1}, "confidence"),
        ({"confidence": 0}, "confidence"),
        ({"confidence": math.nan}, "confidence"),
        ({"max_shots": True}, "max_shots"),
        ({"max_shots": -1}, "max_shots"),
        ({"exact_budget": 1.5}, "exact_budget"),
        ({"exact_budget": -1}, "exact_budget"),
        ({"max_seconds": 0}, "max_seconds"),
        ({"max_seconds": math.inf}, "max_seconds"),
        ({"batch_size": 0}, "batch_size"),
    ],
)
def test_wrong_options(options, match):
    with pytest.raises(ValueError, match=match):
        readout().sample_until_accuracy(never, [0.1], **options)


@pytest.mark.parametrize("ps", [[], [[0.1]], [0.1] * 1025, [-0.1], [math.nan], [1.1]])
def test_wrong_probabilities(ps):
    with pytest.raises(ValueError, match="p must be|p values"):
        readout().sample_until_accuracy(never, ps)


# How far the exact part goes, and the time


class Counting(Decoder):
    calls = 0

    def failures(self, det, obs):
        self.calls += len(det)
        return super().failures(det, obs)


def readme():
    ideal = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3)
    return NoiseModel(
        0.001, p_1q=0.001 / 5, p_2q=0.001, p_meas=5 * 0.001, p_reset=0, p_idle=0
    ).apply(ideal)


@pytest.mark.parametrize(
    "circuit, ps",
    [
        (surface(3), [1e-3]),
        (surface(3), [1e-2, 1e-3, 1e-4]),
        (surface(3), [1e-4]),
        (readme(), [1e-4, 3e-4, 1e-3]),
    ],
)
def test_the_exact_part_goes_as_far_as_it_pays(circuit, ps, monkeypatch):
    """Not much more work than with the best fixed budget; a level that is not worth it is not
    begun.
    """
    model, work = LinearNoiseModel(circuit, 0.001), {}
    for budget in (2_000_000, 300, 30_000):
        decoder = Counting(circuit)
        run = model.sample_until_accuracy(
            decoder, ps, seed=1, exact_budget=budget, max_shots=300_000
        )
        if budget == 2_000_000:
            assert run.converged
            # Two pilots, each at most a fifth of the work that it decides about, and some failures
            # that are judged again
            assert (
                0
                <= decoder.calls - run._few.decoded - run.shots
                <= 300 + (run._few.decoded + 3 * run.shots) / 5
            )
            monkeypatch.setattr(few_faults, "CHEAP", 10**9)  # from here on without pilots
        work[budget] = decoder.calls if run.converged else math.inf
    assert work[2_000_000] <= 2 * min(work.values()) + 3000


def test_the_exact_part_goes_on_if_random_shots_cannot_do_it():
    """GN-3.

    Failure needs 4 of 40 faults. At p = 0.001 that has the probability 9e-8: 2e10 shots, with the
    old bound also.
    """
    circuit = (
        "R 0\nM(0.08)"
        + " 0" * 40
        + "".join(f"\nDETECTOR rec[-{k}]" for k in range(1, 41))
        + "\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    model, truth = LinearNoiseModel(circuit, 0.08), binom.sf(3, 40, 0.001)

    def decoder(det):  # right if fewer than 4 records are flipped
        return (det[:, 0] ^ (det.sum(axis=1) > 3))[:, None]

    for budget, most in ((2_000_000, 3), (100, 1), (0, -1)):
        run = model.sample_until_accuracy(
            decoder, [0.001], exact_budget=budget, seed=1, max_shots=200_000
        )
        (e,) = run.estimates
        assert e.lower <= truth <= e.upper
        assert run.converged == (budget == 2_000_000)
        assert run.exact_faults >= most if run.converged else run.exact_faults == most
    assert truth == pytest.approx(8.88e-8, rel=0.01)


def test_no_pilot_if_the_exact_part_suffices(monkeypatch):
    """At p = 1e-5 three faults are too rare to matter: neither all 9,880 triples of the 40 faults
    are judged, nor random histories.
    """
    monkeypatch.setattr(_Rest, "draw", None)
    circuit = (
        "R 0\nM(0.08)"
        + " 0" * 40
        + "".join(f"\nDETECTOR rec[-{k}]" for k in range(1, 41))
        + "\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    run = LinearNoiseModel(circuit, 0.08).sample_until_accuracy(never, [1e-5])
    assert (
        run.converged
        and run.shots == 0
        and run.exact_faults == 2
        and run.estimates[0].lower <= 1e-5 <= run.estimates[0].upper
    )


def test_a_level_that_does_not_pay_but_is_the_only_way():
    """Random shots would take fewer calls of the decoder than the 15,504 histories with 5 of 20
    faults, but only 100 are allowed.
    """
    circuit = (
        "R 0\nM(0.3)"
        + " 0" * 20
        + "".join(f"\nDETECTOR rec[-{k}]" for k in range(1, 21))
        + "\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    model, truth = LinearNoiseModel(circuit, 0.3), binom.sf(9, 20, 0.3)

    def decoder(det):  # right if fewer than 10 records are flipped
        return (det[:, 0] ^ (det.sum(axis=1) > 9))[:, None]

    for max_shots, most in ((200_000, 4), (100, 5)):
        run = model.sample_until_accuracy(
            decoder, [0.3], exact_budget=60_000, max_shots=max_shots, seed=1
        )
        (e,) = run.estimates
        assert (
            run.exact_faults == most
            and run.converged == (max_shots > 100)
            and e.lower <= truth <= e.upper
        )


def test_the_readme_example_needs_no_options():
    """GN-12. The rates of a plain simulation with Stim are the referee."""
    model, decoder = LinearNoiseModel(readme(), 0.001), Decoder(readme())
    run = model.sample_until_accuracy(decoder, [1e-4, 3e-4, 1e-3], seed=2)
    assert run.converged and run.seconds < 60
    polynomial = run.to_polynomial()
    circuit = model.circuit_at(0.003)
    det, obs = circuit.compile_detector_sampler(seed=5).sample(
        100_000, separate_observables=True, bit_packed=True
    )
    failures = int(decoder.failures(det, obs).sum())
    assert (
        abs(polynomial(0.003, extrapolate=True) - failures / 100_000)
        < 5 * math.sqrt(failures) / 100_000 + 0.1 * failures / 100_000
    )


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    for module in (certified, few_faults):
        monkeypatch.setattr(module, "perf_counter", clock)
    return clock


class Slow(Decoder):
    """Every call takes `overhead` seconds, and every syndrome `cost` seconds, on a clock that
    nothing else moves.
    """

    def __init__(self, circuit, clock, overhead, cost):
        super().__init__(circuit)
        self.clock, self.overhead, self.cost = clock, overhead, cost

    def failures(self, det, obs):
        self.clock.now += self.overhead + self.cost * len(det)
        return super().failures(det, obs)


@pytest.mark.parametrize(
    "overhead, cost, limit",
    [(0, 0.1, 60), (0, 0.01, 60), (0, 1e-3, 5), (0.5, 0, 20), (0, 3, 60), (100, 0, 60)],
)
@pytest.mark.parametrize("cheap", [10, 5000])
def test_the_time_limit_holds_for_slow_decoders(clock, monkeypatch, overhead, cost, limit, cheap):
    """GN-11: also for the pilot, and for the shot that measures the time."""
    monkeypatch.setattr(few_faults, "CHEAP", cheap)
    model = LinearNoiseModel(surface(3), 0.001)
    run = model.sample_until_accuracy(
        Slow(surface(3), clock, overhead, cost),
        [1e-3],
        relative_error=0.02,
        max_seconds=limit,
        seed=1,
    )
    assert clock.now <= 1.1 * limit + 2 * overhead + cost
    assert (
        run.status == "budget_exhausted"
        and "Time budget" in run.reason
        and run.seconds == clock.now
    )
    (e,) = run.estimates
    assert e.lower <= 7.66e-4 <= e.upper  # 7,655 failures in 10^7 shots of Stim and PyMatching


def test_a_delay_does_not_mean_that_the_decoder_is_slow(clock, monkeypatch):
    """Tables that take five seconds, and a computer that is busy with something else for two
    seconds now and then.
    """
    init, delays = ConditionalTable.__init__, iter([2, 0, 2, 0, 0, 2] + [0] * 1000)

    def slow(self, *args):
        clock.now += 5
        init(self, *args)

    def decoder(det):
        clock.now += next(delays)
        return never(det)

    monkeypatch.setattr(ConditionalTable, "__init__", slow)
    run = readout().sample_until_accuracy(decoder, [0.2], exact_budget=0, max_seconds=20, seed=1)
    assert run.converged and run.seconds == 11


def test_the_speed_does_not_matter_if_there_is_time(clock):
    """A decoder that takes a third of the time limit: the same seed gives the same numbers."""
    model, runs = LinearNoiseModel(surface(3), 0.001), []
    for cost in (0, 5e-4):
        clock.now = 0.0
        runs.append(
            model.sample_until_accuracy(Slow(surface(3), clock, 0, cost), [1e-3, 1e-2], seed=1)
        )
    assert (
        runs[0].estimates == runs[1].estimates and runs[1].converged and 15 < runs[1].seconds < 30
    )


def test_an_anchor_that_says_nothing_about_a_small_p(monkeypatch):
    """At p = 0.9 about 225 of 250 errors happen.

    So few as at p = 0.001 never do: 1e249 shots would be needed.
    """
    monkeypatch.setattr(certified, "MOST_ANCHORS", 1)
    run = parity(250, 0.3).sample_until_accuracy(
        never, [0.001, 0.9], exact_budget=0, max_shots=100, seed=1
    )
    small, large = run.estimates
    assert run.proposal_probabilities == (0.9,) and run.status == "budget_exhausted"
    assert (small.ler, small.lower, small.upper) == (
        0,
        0,
        1,
    ) and 0 < large.lower <= 0.5 <= large.upper < 1


def test_at_most_100_anchors():
    """300 p up to 0.4, where 160 of 400 errors happen."""
    rest = _Rest(parity(400, 0.3), None, np.linspace(0.01, 0.4, 300), 0)
    assert len(certified._cheapest_plan(rest._steep, np.full(300, 2000), 0)[1]) > 100
    rest.share(np.full(300, 2000))
    assert 50 < len(rest.mixture.anchors) <= 100


def test_shares_for_any_number_of_shots():
    """0.9 c / c + 0.1 can be 1 + 2e-16, which the generator of random numbers refuses."""
    rest, rng = _Rest(readout(), never, np.array([0.1]), 0), np.random.default_rng(1)
    for needs in rng.uniform(1, 1e6, (100, 1)):
        rest.share(needs)
        rest.draw(1, rng)


def test_shots_after_the_last_look_are_not_used(clock):
    """The time is over in the middle of a look, because the decoder has become a hundred times
    slower.
    """
    decoder, total = Slow(surface(3), clock, 0, 0.01), 0
    decode = decoder.failures

    def failures(det, obs):
        nonlocal total
        total += len(det)
        decoder.cost = 0.01 if total <= 600 else 1.0
        return decode(det, obs)

    decoder.failures = failures
    run = LinearNoiseModel(surface(3), 0.001).sample_until_accuracy(
        decoder, [0.01], relative_error=0.01, exact_budget=0, max_seconds=60, batch_size=16, seed=1
    )
    assert run.status == "budget_exhausted" and "Time budget" in run.reason and clock.now < 60 + 17
    assert run.shots == sum(run.sample_counts.values()) == 594 < total


def test_the_decoder_never_gets_more_than_a_batch():
    model, sizes = LinearNoiseModel(surface(3), 0.001), []

    class Sizes(Decoder):
        def failures(self, det, obs):
            sizes.append(len(det))
            return super().failures(det, obs)

    decoder = Sizes(surface(3))
    run = model.sample_until_accuracy(decoder, [1e-2], relative_error=0.3, batch_size=100, seed=1)
    assert run.converged and run.shots > 1000 and run.exact_faults >= 1 and max(sizes) == 100
    sizes.clear()
    model.sample_profile(decoder, shots_per_weight=250, max_weight=3, batch_size=70, seed=1)
    assert max(sizes) == 70


def test_a_time_limit_that_is_over_at_once(monkeypatch):
    tick = itertools.count().__next__  # whoever looks at the clock loses a second
    for module in (certified, few_faults):
        monkeypatch.setattr(module, "perf_counter", tick)
    run = readout().sample_until_accuracy(never, [0.1], max_seconds=1)
    assert run.status == "budget_exhausted" and "Time budget" in run.reason and run.shots == 0
