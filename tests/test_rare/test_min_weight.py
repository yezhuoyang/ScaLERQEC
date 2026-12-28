"""The smallest failing sets of matching: the proof in chains.py, and shots that are built around
chains.
"""

import gc
import pickle
import sys
import time
from math import comb, factorial
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import pytest
import stim

from scalerqec import _engine, codes
from scalerqec.rare import Exact, Experiment, min_weight, stratified
from scalerqec.rare.chains import PATIENCE, chains_of
from scalerqec.rare.estimate import poisson_weights
from scalerqec.rare.strata import TooLittleTime
from tests.fair import covers

from .small import (
    ORDER,
    Hidden,
    Quiet,
    RandomCase,
    SlowComputer,
    burst,
    coin_toss,
    exclusive,
    failing_sets,
    faulty_checks,
    generated,
    loops,
    repetition,
    surface,
    toric,
)

module, chains_module = (sys.modules[f"scalerqec.rare.{name}"] for name in ("min_weight", "chains"))


def own_rates(circuit, seed):
    """The circuit with a strength of its own for every single noise channel, from a tenth of the
    given one up to this.
    """
    rng, new = np.random.default_rng(seed), stim.Circuit()
    for i in circuit.flattened():
        if (
            stim.gate_data(i.name).is_noisy_gate
            and not stim.gate_data(i.name).produces_measurements
        ):
            for group in i.target_groups():
                new.append(i.name, group, i.gate_args_copy()[0] * 10 ** -rng.random())
        else:
            new.append(i)
    return new


def two_codes(distance, p):
    """Two repetition codes with perfect checks.

    Faults flip a qubit of one of them, or of both, as Y errors do in codes that correct X and Z
    apart. The observable is the parity of both.
    """
    text = [f"R {' '.join(map(str, range(2 * distance)))}"]
    text += [
        f"PAULI_CHANNEL_2({p},0,0,{p},{p},0,0,0,0,0,0,0,0,0,0) {i} {i + distance}"
        for i in range(distance)
    ]
    text += [f"M {' '.join(map(str, range(2 * distance)))}"]
    text += [
        f"DETECTOR rec[{i - 2 * distance}] rec[{i + 1 - 2 * distance}]"
        for i in range(2 * distance - 1)
        if i != distance - 1
    ]
    return stim.Circuit(
        "\n".join([*text, f"OBSERVABLE_INCLUDE(0) rec[{-2 * distance}] rec[{-distance}]"])
    )


CIRCUITS = {
    "repetition 3": repetition(3, 3, 1e-2),
    "repetition 5": repetition(5, 1, 1e-3),
    "surface 3": surface(3, 2, 1e-3),
    "exclusive": exclusive(3, 2, 1e-2),
    "unrotated": generated("surface_code:unrotated_memory_z", 3, 1, 3e-3),
    "toric": toric(3, 4, 1e-2),
    "own rates": own_rates(surface(3, 2, 1e-2), 1),
    "uneven torus": own_rates(toric(3, 4, 1e-2), 1),
    "two codes": two_codes(5, 1e-2),
}


def tables_of(experiment, longest):
    """Tables for chains of up to `longest` faults, one for every observable."""
    return module._tables(
        chains_of(experiment), longest, longest, time.perf_counter(), np.inf, np.inf, 1
    )


@pytest.mark.parametrize("name", CIRCUITS)
def test_proof_and_candidates_against_all_sets(name):
    experiment = Experiment(CIRCUITS[name])
    bound = chains_of(experiment).bound()
    assert all(len(failing_sets(experiment, n)) == 0 for n in range(bound))
    tables = tables_of(experiment, bound)
    found, candidates = (
        failing_sets(experiment, bound),
        {tuple(s) for t in tables for s in t.sets(bound, 10**6).tolist()},
    )
    assert len(found) and {tuple(s) for s in found.tolist()} <= candidates
    assert len(candidates) < 0.5 * comb(len(experiment.rates), bound) or name == "toric"
    assert any(t.sets(bound, 1) is None for t in tables)


@pytest.mark.parametrize("name", ["surface 3", "exclusive", "toric", "own rates", "two codes"])
def test_every_failing_shot_contains_a_chain(name):
    """The statement on which the method rests, for random shots with equal faults and exclusive
    ones.
    """
    experiment, rng = Experiment(CIRCUITS[name]), np.random.default_rng(1)
    first = chains_of(experiment).bound()
    tables = tables_of(experiment, first + 3)
    for n in range(first, first + 4):
        x = experiment.draw(rng, (4000, n))
        x = x[experiment.fails(x.ravel(), np.full(len(x), n))]
        assert len(x) and (sum(t.shortest(x, n)[0] for t in tables) > 0).all()


@pytest.mark.parametrize(
    "name, m", [("toric", 2), ("uneven torus", 3), ("exclusive", 3), ("own rates", 3)]
)
def test_chains_are_drawn_with_the_claimed_probability(name, m):
    """Here also from several starts together.

    `sets` tells between which faults there are chains, and `shortest` how many.
    """
    experiment, rng, size, parts, power, branch = (
        Experiment(CIRCUITS[name]),
        np.random.default_rng(2),
        1_000_000,
        50,
        0.2,
        np.array([1.7, 0.8])[: m - 1],
    )
    q = experiment.rates / experiment.total_rate
    for tables in tables_of(experiment, m):
        sets = tables.sets(m, 10**6)
        length, number, _ = tables.shortest(sets, m)
        sets, number = sets[length == m], number[length == m]
        expected = size * branch.prod() / tables.mass(m, power) * number * q[sets].prod(axis=1)
        drawn, tries, times, arrived, _ = tables.draw(rng, m, size, power, branch)
        assert (
            drawn.shape == (len(tries), m)
            and (np.diff(tries) >= 0).all()
            and tries[-1] < size
            and (times == 1).all()
            and len(np.unique(tries)) <= arrived <= size
        )
        drawn = np.sort(drawn, axis=1)
        assert not tables.shortest(drawn, m - 1)[0].any()
        use = (np.diff(drawn, axis=1) > 0).all(axis=1)  # `sets` has no chains with equal faults
        number_of = {tuple(s): i for i, s in enumerate(sets.tolist())}
        rows, which = np.unique(drawn[use], axis=0, return_inverse=True)
        # a KeyError: no chain leads through these faults
        which = np.array([number_of[tuple(s)] for s in rows.tolist()])[which.ravel()]
        # successive tries begin at the same node
        seen = np.bincount(
            tries[use] % parts * len(sets) + which, minlength=parts * len(sets)
        ).reshape(parts, len(sets))
        # above 1, because chains of one try resemble each other
        spread, often = seen.var(axis=0, ddof=1) * parts / expected, expected > 100
        z = (seen.sum(axis=0) - expected)[often] / np.sqrt(
            np.maximum(spread, np.median(spread[often])) * expected
        )[often]
        assert len(z) > 10 and np.abs(z).max() < 5 and np.mean(z**2) < 1 + 5 * np.sqrt(2 / len(z))
        # none is missing
        assert abs(seen.sum() - expected.sum()) < 4.5 * np.sqrt(parts) * seen.sum(axis=1).std(
            ddof=1
        )
        assert tables.draw(rng, m, 0, power, branch)[0].shape == (0, m)


def majority(bits: int, p: float) -> tuple[stim.Circuit, float]:
    """Fails if more than half of the bits flip: with n flips, a shot has as many chains as there
    are ways to choose bits // 2 + 1 of them.
    """
    circuit = stim.Circuit(
        f"X_ERROR({p}) "
        + " ".join(map(str, range(bits)))
        + "\nM "
        + " ".join(map(str, range(bits)))
    )
    circuit += stim.Circuit(
        "\n".join(f"DETECTOR rec[-{i}] rec[-{i + 1}]" for i in range(1, bits))
        + "\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    return circuit, sum(
        comb(bits, k) * p**k * (1 - p) ** (bits - k) for k in range(bits // 2 + 1, bits + 1)
    )


@pytest.mark.parametrize("bits, p", [(15, 1e-20), (25, 1e-9), (61, 1e-2)])
def test_shots_with_very_many_chains(bits, p):
    """Where a shot has too many chains to count them, ordinary shots take over."""
    circuit, exact = majority(bits, p)
    experiment = Experiment(circuit)
    result = min_weight(experiment, shots=3000)
    assert (
        result.low * (1 - 1e-9) <= exact <= result.high * (1 + 1e-9)
        and result.rel_err < 0.15
        and result.details["onset"] == bits // 2 + 1
    )
    assert (
        result.details["failing sets"]
        == pytest.approx(
            comb(bits, bits // 2 + 1), rel=5 * result.details["failing sets error"] + 1e-9
        )
        and result.details["failing sets error"] < 0.5
    )
    start = time.process_time()
    # the time decides how many shots there are, so chance is not under control here
    result = min_weight(experiment, seconds=2)
    assert time.process_time() - start < 3 and result.low * 0.8 <= exact <= result.high * 1.2


@pytest.mark.parametrize(
    "circuit",
    [
        stim.Circuit("X_ERROR(0) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"),
        stim.Circuit("X_ERROR(0.01) 0\nM 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"),
    ],
)
def test_circuits_in_which_nothing_can_fail(circuit):
    result = min_weight(Experiment(circuit), seconds=5)
    assert (result.ler, result.low, result.high, result.warnings) == (0, 0, 0, ())


@pytest.mark.parametrize(
    "circuit", [repetition(5, 2, 1e-2), surface(3, 3, 1e-3), exclusive(5, 2, 5e-3)]
)
def test_onset_and_number_of_failing_sets(circuit):
    experiment = Experiment(circuit)
    details, exact = min_weight(experiment, shots=10_000).details, Exact(experiment)
    onset = next(n for n in range(5) if len(failing_sets(experiment, n)))
    assert (details["onset"], details["failing sets"], details["failing sets error"]) == (
        onset,
        len(failing_sets(experiment, onset)),
        0,
    )
    assert details["never fail below"] == details["proven"] == onset  # and the older name
    assert details["leading term"] == pytest.approx(
        exact.f(onset)[onset] * experiment.total_rate**onset / factorial(onset), rel=1e-6
    )
    assert details["leading term"] == pytest.approx(exact.ler(1e-3) / 1e-3**onset, rel=0.01)


@pytest.fixture
def nothing_enumerated(monkeypatch):
    """So that all strata come from shots around chains."""
    strata = sys.modules["scalerqec.rare.strata"]
    enumerate_strata = strata.enumerate_strata
    monkeypatch.setattr(strata, "enumerate_strata", lambda e, budget: enumerate_strata(e, 1))
    monkeypatch.setattr(module, "SEARCH", 0)


@pytest.mark.parametrize(
    "circuit, first",
    [
        (repetition(7, 1, 2e-3), 4),
        (toric(3, 5, 1e-2), 2),
        (toric(4, 4, 1e-2), 2),
        (exclusive(5, 2, 5e-3), 3),
        (two_codes(7, 3e-3), 4),
    ],
)
def test_shots_around_chains_are_unbiased(circuit, first, nothing_enumerated):
    experiment = Experiment(circuit)
    exact, runs = Exact(experiment), 8
    f, count, z = exact.f(first + 1), len(failing_sets(experiment, first)), []
    for seed in range(runs):
        result = min_weight(experiment, shots=4000, scales=(1.0, 0.1), seed=seed)
        strata = {s.n: s for s in result.strata}
        assert (
            not result.warnings
            and result.details["onset"] == first == result.details["never fail below"]
            and strata[first].source == "chains"
        )
        z.append([(result.at(s).ler - exact.ler(s)) / result.at(s).std_err for s in (1.0, 0.1)])
        z[-1].append(
            (result.details["failing sets"] / count - 1) / result.details["failing sets error"]
        )
        assert sum(s.low <= f[s.n] <= s.high for s in (strata[first], strata[first + 1])) >= 1
        assert result.rel_err < 0.05
    assert (np.abs(np.mean(z, axis=0)) < 3.5 / np.sqrt(runs)).all() and np.abs(z).max() < 4.5


@pytest.fixture
def short_chains(monkeypatch, request):
    """Without the longer chains, which `min_weight` would use for these small codes, many failing
    shots contain none of those that are left: for large codes at strong noise that is so in any
    case. The parameter is the number of lengths that are left.
    """
    kinds, lengths = module._kinds, getattr(request, "param", 2)

    def fewer(experiment, *rest):
        all_ = kinds(experiment, *rest)
        return all_[:1] + [kind for kind in all_[1:] if kind.faults < all_[1].faults + lengths]

    monkeypatch.setattr(module, "_kinds", fewer)


def z_of(experiment, exact, shots, runs):
    results = [min_weight(experiment, shots=shots, seed=seed) for seed in range(runs)]
    assert not any(result.warnings for result in results)
    assert sum(result.low <= exact <= result.high for result in results) >= 0.85 * runs - 1
    return np.array([(result.ler - exact) / result.std_err for result in results])


@pytest.mark.parametrize(
    "circuit, exact, shots, runs, short_chains",
    [(repetition(7, 7, 5e-3), 1.6955e-5, 1000, 12, lengths) for lengths in (1, 2)]
    + [
        (circuit, None, 3000, 40, lengths)
        for circuit in (toric(3, 5, 1e-2), exclusive(5, 2, 2e-2))
        for lengths in (1, 2, 3)
    ],
    indirect=["short_chains"],
)
def test_failures_without_a_chain_are_in_the_error(circuit, exact, shots, runs, short_chains):
    """With the shortest chains alone, 6 % of the failures are missing in the first case, and most
    runs find next to none of these.
    """
    experiment = Experiment(circuit)
    z = z_of(experiment, exact or Exact(experiment).ler(), shots, runs)
    assert abs(z.mean()) < 4 / np.sqrt(runs) and 0.2 < z.std() < 1.4


@pytest.mark.parametrize("factor", [1 / 30, 30])
def test_a_wrong_expectation_does_little_harm(factor, short_chains, monkeypatch):
    """The rule for failures without a chain is only a rule: what is found corrects it."""
    rule = module._smooth

    def wrong(count, *rest):
        logs = rule(count, *rest)
        logs[:, count.shape[1] :] += np.log(factor)
        return logs

    monkeypatch.setattr(module, "_smooth", wrong)
    experiment, runs = Experiment(toric(3, 5, 1e-2)), 20
    z = z_of(experiment, Exact(experiment).ler(), 3000, runs)
    assert abs(z.mean()) < 4 / np.sqrt(runs) and 0.3 < z.std() < 1.5


def test_failures_that_nobody_expects_to_see():
    """The number of failures without a chain is small in every stratum and often in all together,
    and some strata get far more ordinary shots than others. The claimed error is right on average,
    and where most runs see none it covers what they miss.
    """
    rng, n = np.random.default_rng(1), np.arange(80, 161)
    weight = np.exp(-0.5 * ((n - 120) / 11) ** 2)
    weight /= weight.sum()
    chance, shots = 1e-4 * (n / 120) ** 6, 10 ** rng.uniform(-1, 1, len(n))
    # failures of this sort in all strata, and by which factor the expectation is wrong
    for total, belief in ((0.03, 1), (0.3, 1), (3, 1), (30, 1), (30, 0.1), (30, 10)):
        size = shots * total / (chance @ shots)
        z, claimed = [], []
        for _ in range(2000):
            found = rng.poisson(size * chance)
            _, more, few = module._unseen(n, belief * size * chance, found)
            claimed.append(
                np.hypot(
                    np.sqrt(weight**2 @ (np.maximum(found + more, 0) / size**2)),
                    weight @ (few / size),
                )
            )
            z.append((weight @ (found / size) - weight @ chance) / claimed[-1])
        spread = np.sqrt(weight**2 @ (chance / size))
        assert (
            (np.abs(z) < 2).mean() > 0.92
            and np.median(claimed) < 1.5 * spread
            and np.median(claimed) < 3 * weight @ chance
        )


def test_the_errors_of_single_strata(short_chains, monkeypatch):
    """They contain the largest weight of a try that was seen, or that could have been seen, and
    what failures without a chain may add.
    """
    experiment, shots, last, empty = Experiment(surface(5, 5, 1e-3)), module._shots, {}, 0

    def spy(run, kinds, blocks, *rest, **options):
        last.clear()
        for block in shots(run, kinds, blocks, *rest, **options):
            size, most, lonely = last.get(block.n, (0, 0.0, 0))
            last[block.n] = (
                size + block.size,
                max(most, np.bincount(block.which, block.weight).max(initial=0)),
                lonely + np.count_nonzero(block.length == 0),
            )
            yield block

    monkeypatch.setattr(module, "_shots", spy)
    for seed in range(5):
        result = min_weight(experiment, shots=50, seed=seed)
        for s in result.strata:
            if s.source == "chains":
                size, most, _ = last[s.n]
                assert (
                    s.shots == size
                    and (
                        result.spectrum.more[s.n] == pytest.approx(most / size)
                        if s.failures
                        else 0 < result.spectrum.more[s.n] < 1
                    )
                    and s.low <= s.f < s.high
                )
                tops = result.spectrum.tops[:, s.n]
                assert (
                    np.count_nonzero(tops) == s.failures
                    and (np.diff(tops) <= 0).all()
                    and (tops[0] == result.spectrum.more[s.n] if s.failures else True)
                    and tops.sum() == pytest.approx(s.f)
                )
                empty += s.failures == 0
        assert result.spectrum.tries == sum(s.failures for s in result.strata)
    assert empty > 0
    unseen, found = module._unseen, []

    def uncertain(n, expected, lonely):
        """As if the number of failures without a chain in every stratum were uncertain by 5."""
        assert lonely.tolist() == [last[i][2] for i in n]
        found.append(lonely.sum())
        alone, sums, few = unseen(n, expected, lonely)
        return alone + 25, sums + 25, few

    monkeypatch.setattr(module, "_unseen", uncertain)
    min_weight(experiment, shots=100_000)
    assert found.pop() > 0
    again = min_weight(experiment, shots=50, seed=seed)
    assert again.ler == result.ler and again.std_err > 2 * result.std_err
    pairs = [(a, b) for a, b in zip(result.strata, again.strata) if a.source == "chains"]
    # there are chains of 3 and 4 faults here
    assert {a.n for a, _ in pairs} >= {4, 5} and all(
        (b.high > a.high) == (a.n > 4 and a.high < 1) for a, b in pairs
    )


def as_expected(size: int, begins: int = 0) -> np.ndarray:
    """The logarithms of the shares of the chains that lead to a failure without a shorter one,
    exactly as `_smooth` expects them.
    """
    bends = np.array([-2, -0.5, -0.1] + size * [0.0])[: size - 2]
    steps = np.cumsum(np.append(0, bends))
    logs = np.append(0, np.cumsum(steps - steps[-1] + module.SHARE[0]))
    return logs - logs[1] - 2.5


def smooth(count, expected, number, *, others=None, searched=None, faults=None):
    """`_smooth`, by default without ordinary shots that failed; `number`: the logarithms of the
    numbers of chains, the same in all strata.
    """
    n, known = count.shape
    others, searched = (
        np.zeros(n) if others is None else others,
        np.zeros((n, len(number) - known)) if searched is None else searched,
    )
    return module._smooth(
        count.astype(float),
        expected.astype(float),
        others,
        searched.astype(float),
        np.tile(number, (n, 1)),
        np.arange(1, len(number) + 1) if faults is None else faults,
    )


def test_probabilities_are_smoothed_over_the_length_of_the_chains():
    m = np.arange(15)
    number = -4 + 1.5 * m - 0.04 * m**2
    logs = number + as_expected(15)
    p, enough = np.exp(logs)[None], np.full((1, 5), 1e9)
    found = smooth(enough * p[:, :5], enough, number)[0]
    np.testing.assert_allclose(found[:5], logs[:5], atol=0.01)
    # every bend by 0.12. The first ones are known a little better, because the step to the first of
    # these lengths is expected, too
    uncertain = 0.12**2 * np.cumsum(np.arange(1, 11) ** 2)
    more = found[5:] - logs[5:]
    # half the variance is what the mean has more than the most likely value, 1 at most
    assert (
        (more > 0).all() and (more < np.minimum(uncertain / 2, 1) + 0.03).all() and more[-1] > 0.95
    )
    some = enough * np.array([1, 1, 0, 1, 0])  # two lengths that no shot was built for
    np.testing.assert_allclose(smooth(some * p[:, :5], some, number)[0, :5], logs[:5], atol=0.35)
    # so many longer lengths are possible, and ordinary shots were searched for them
    for room in (10, 2):
        ordinary = 1e6 * (np.arange(10)[None] < room)
        longer = smooth(
            enough * p[:, :5], enough, number, others=1e7 * p[:, 5:].sum(axis=1), searched=ordinary
        )[0, 5:]
        assert np.exp(longer)[ordinary[0] > 0].sum() == pytest.approx(10 * p[:, 5:].sum(), rel=0.02)
    # a handful of shots
    rng, expected = np.random.default_rng(2), 3 / p[:, :5].max() * np.ones((1000, 5))
    found = smooth(rng.poisson(expected * p[:, :5]), expected, number)[:, :5]
    assert 0.8 < np.exp(found).sum(axis=1).mean() / p[:, :5].sum() < 1.6
    # before the first shot: only what is expected, and this is not known well
    nothing = np.exp(smooth(np.zeros((1, 5)), np.zeros((1, 5)), number)[0] - logs)
    assert (0.7 < nothing).all() and (nothing < 6).all()


def test_a_kind_of_chains_says_nothing_about_others():
    """A surface code with d = 25 has 1e9 times fewer chains of 11 faults than of 12, and a rare
    burst can fail alone where all other failures need nine faults. That such failures were met, or
    none of them, says nothing about the lengths where the many begin.
    """
    many = as_expected(14)
    step = np.array([-20, *(0.8 * np.arange(14) - 0.05 * np.arange(14) ** 2)])
    logs = step + np.append(many[1], many)
    expected = 100 / np.exp(logs[2]) * np.ones((1000, 5))
    found = np.random.default_rng(3).poisson(expected * np.exp(logs[:5]))
    assert not found[:, 0].any()
    after = smooth(found, expected, step)
    np.testing.assert_allclose(np.exp(after).mean(axis=0)[1:5], np.exp(logs)[1:5], rtol=0.1)
    assert (np.exp(after[:, 0]) < 1e-3 * np.exp(after[:, 1])).all()
    assert 0.7 < np.median(np.exp(after[:, 5:]).sum(axis=1)) / np.exp(logs[5:]).sum() < 3
    # The burst: 1e9 of 1e10 shots with it fail, so its share is known. After the gap nothing was
    # tried yet.
    faults, number = np.array([1, *range(9, 23)]), np.append(0, 0.8 * np.arange(14))
    count, expected = np.zeros((1, 5)), np.zeros((1, 5))
    count[0, 0], expected[0, 0] = 1e9, 1e10
    after = smooth(count, expected, number, faults=faults)[0]
    assert np.exp(after[0]) == pytest.approx(0.1, rel=0.01)
    alone = smooth(np.zeros((1, 4)), np.zeros((1, 4)), number[1:], faults=faults[1:])[0]
    np.testing.assert_allclose(after[1:], alone, atol=0.02)
    # Small codes with little noise beside large ones with much noise: from the sixth length on
    # nearly all chains are those of the large ones.
    number = np.append(0, np.cumsum(np.append(np.linspace(-1, -2, 4), 3 - 0.1 * np.arange(10))))
    logs, expected = (
        number + np.append(as_expected(14)[:5] - 3, as_expected(14)[:10]),
        np.full((1, 7), 1e9),
    )
    expected[0, 5:] = 0  # these lengths were not tried yet
    after = smooth(np.exp(logs[:7]) * expected, expected, number)[0]
    np.testing.assert_allclose(after[:5], logs[:5], atol=0.05)
    np.testing.assert_allclose(
        after[5:], smooth(np.zeros((1, 2)), np.zeros((1, 2)), number[5:])[0], atol=0.02
    )


def test_the_rule_knows_the_number_of_chains(monkeypatch):
    rule, numbers = module._smooth, []

    def spy(count, expected, others, searched, often, faults):
        assert (
            often.shape == (len(count), len(faults))
            and len(faults) == count.shape[1] + searched.shape[1]
            and (np.diff(faults) > 0).all()
        )
        numbers.append((often, faults))
        return rule(count, expected, others, searched, often, faults)

    monkeypatch.setattr(module, "_smooth", spy)
    experiment = Experiment(surface(7, 7, 1e-3))
    min_weight(experiment, shots=2000)
    tables, n = experiment._kinds[1].tables, 20
    for often, faults in numbers:
        # in a shot with 20 events
        known = np.array(
            [
                np.log(tables.total[m]) + np.log(np.arange(n, n - m, -1.0)).sum()
                for m in faults[:-10]
            ]
        )
        np.testing.assert_allclose(often[n, :-10], known, rtol=1e-9)
        beyond = (
            np.diff(often[n, -13:] - np.log(np.cumprod(np.arange(n, 0, -1.0)))[faults[-13:] - 1], 2)
            if faults[-1] <= n
            else np.zeros(1)
        )
        assert (beyond <= 0).all()  # further on, the logarithm goes on to bend down
    # there are 1804 failing sets of three faults, and millions of four
    assert numbers and known[1] - known[0] > 5


@pytest.mark.parametrize(
    "circuit, runs",
    [(toric(3, 5, 1e-2), 24), (repetition(5, 3, 5e-3), 24), (exclusive(5, 3, 5e-3), 24)],
)
def test_failures_with_expensive_chains_are_left_to_ordinary_shots(circuit, runs, monkeypatch):
    """Here every fault more makes chains ten times more expensive.

    So in most strata only the shortest are used, of those that there are tables for.
    """
    sample, unseen, reach, numbers = module._sample, module._unseen, [], []

    def compare(n, expected, found):
        numbers.append((expected.sum(), found.sum()))
        return unseen(n, expected, found)

    def with_price(experiment, seed, n, size, share, kinds, patience):
        block = sample(experiment, seed, n, size, share, kinds, patience)
        if share[1:].any() and share[0] < 1:
            reach.append(max(kind.faults for kind, x in zip(kinds, share) if x) - kinds[1].faults)
        return block._replace(
            cost=block.cost
            * 10.0 ** np.maximum(np.array([kind.faults for kind in kinds]) - kinds[1].faults, 0)
        )

    monkeypatch.setattr(module, "_sample", with_price)
    monkeypatch.setattr(module, "_unseen", compare)
    experiment = Experiment(circuit)
    z = z_of(experiment, Exact(experiment).ler(), 4000, runs)
    assert abs(z.mean()) < 3.5 / np.sqrt(runs) and 0.5 < z.std() < 1.4
    expected, found = np.sum(numbers, axis=0)
    assert min(reach) <= 1 and found > 20 and 0.3 < expected / found < 3


def test_ordinary_shots_tell_the_lengths_of_their_shortest_chains():
    experiment, size = Experiment(toric(3, 4, 2e-2)), 4000
    kinds = kinds_of(experiment)
    faults = np.array([kind.faults for kind in kinds])
    for reach in (2, 3, faults[-1]):
        n, share = (
            max(6, reach),
            np.where(faults == 0, 0.9, 0.1 * (faults == reach) / (faults == reach).sum()),
        )
        block, rng = (
            module._sample(experiment, (5,), n, size, share, kinds),
            np.random.default_rng([5, 0x3A1]),
        )
        tried = rng.multinomial(size, share)
        x = experiment.draw(rng, (tried[0], n))
        x = x[experiment.fails(x.ravel(), np.full(len(x), n, np.uint32))]
        # one row for each observable, 0: longer
        length = np.array(
            [
                tables.shortest(x, reach)[0]
                for tables in dict.fromkeys(kind.tables for kind in kinds[1:])
            ]
        )
        length[length == 0] = 1000
        shortest = length.min(axis=0)
        assert (block.tried == tried).all() and len(x) > 100
        assert (
            block.sought
            == tried[0] * ((faults <= reach) & (faults > 0) | (faults == 0) & (faults[-1] <= reach))
        ).all()
        rows = dict(zip(dict.fromkeys(kind.tables for kind in kinds[1:]), length))
        for kind, met in zip(kinds[1:], block.met[1:]):
            assert met == np.count_nonzero(
                (rows[kind.tables] == kind.faults) & (shortest == kind.faults)
            )
        assert block.met[0] == np.count_nonzero(shortest == 1000) * (reach == faults[-1])


def kinds_of(experiment):
    return module._kinds(experiment)


def sample(experiment, kind, n, size, seed):
    """Shots of one kind, and what each try gives: the sum of 1 / (number of the shortest chains)
    over the shots that count.
    """
    block = module._sample(
        experiment, seed, n, size, np.array([0.0, 1.0]), [module._Kind(None, 0), kind]
    )
    return block, np.append(
        np.bincount(block.which, block.y), np.zeros(size - len(np.unique(block.which)))
    )


def test_every_try_has_a_number_of_its_own():
    """Also if the tries are divided among many nodes at which walks begin.

    None of the shortest chains contains a shorter one, so every try that arrived has some.
    """
    tables = tables_of(Experiment(toric(4, 4, 1e-2)), 4)[0]
    assert len(tables.starts) > 3
    _chains, tries, _times, arrived, _ = tables.draw(
        np.random.default_rng(1), 2, 2000, 0.0, np.array([0.6])
    )
    assert (
        (np.diff(tries) >= 0).all()
        and 500 < len(np.unique(tries)) == arrived < 1500
        and tries.max() > 0.95 * 2000
    )


def test_exclusive_faults_come_in_random_order():
    """The first event of a group decides.

    If the faults of the chain always came first, these numbers would be 25 to 30 % too large.
    """
    experiment = Experiment(ORDER)
    kinds, exact, runs = kinds_of(experiment), Exact(experiment).f(5), 20
    for n in (2, 3, 5):
        share = np.array([float(kind.faults <= n) for kind in kinds])
        blocks = [
            module._sample(experiment, (1, i), n, 2000, share / share.sum(), kinds)
            for i in range(runs)
        ]
        values = np.array([block.weight.sum() / block.size for block in blocks])
        error = values.std(ddof=1) / np.sqrt(runs)
        assert abs(values.mean() - exact[n]) < 4 * error < 0.05 * exact[n]


def test_the_chains_of_a_try_are_one_sample(nothing_enumerated, monkeypatch):
    """They are much alike.

    Here every walk that has all faults but one goes on in 20 times as many ways as it should, and
    the claimed error is still right.
    """
    branched = module._branched

    def many(*args):
        return [
            kind._replace(
                branch=kind.branch * np.append(np.ones(kind.faults - 2), 20), often=20 * kind.often
            )
            if kind.faults > 1
            else kind
            for kind in branched(*args)
        ]

    monkeypatch.setattr(module, "_branched", many)
    experiment, runs = Experiment(surface(5, 5, 1e-3)), 24
    spectra = [
        min_weight(experiment, shots=5000, scales=(0.1,), seed=seed).spectrum
        for seed in range(runs)
    ]
    # from the 27,136 sets of 3 faults that fail
    z = np.array(
        [(spectrum.f[3] - 0.005147022) / np.sqrt(spectrum.cov[3, 3]) for spectrum in spectra]
    )
    assert abs(z.mean()) < 4 / np.sqrt(runs) and 0.6 < z.std() < 1.5


def test_the_number_of_shots(monkeypatch):
    """A try can give no shot or many. The budget and the result are about shots."""
    shots, judged, before = module._shots, [], []

    def spy(run, *args, **options):
        before.append(run.shots)
        for block in shots(run, *args, **options):
            assert len(np.unique(block.which)) <= block.size and (block.judged >= 0).all()
            judged.append((block.size, block.judged.sum()))
            yield block

    monkeypatch.setattr(module, "_shots", spy)
    monkeypatch.setattr(module, "SEARCH", 0)  # no sets of faults are tried one by one
    experiment = Experiment(surface(7, 7, 1e-3))
    result = min_weight(experiment, shots=30_000)
    tries, made = np.sum(judged, axis=0)
    # `before`: the sets of up to two faults
    assert (
        result.shots == before[0] + made
        and 0.7 * 30_000 < made < 1.4 * 30_000
        and abs(tries / made - 1) > 0.1
    )


def test_strata_with_few_shots():
    """Where all shots fail, the next one need not.

    And a stratum that may matter has a hundred shots even if the wanted precision is reached with
    one.
    """
    experiment = Experiment(toric(3, 4, 3e-3))
    exact, results = (
        Exact(experiment).ler(),
        [min_weight(experiment, rel_err=0.1, seed=seed) for seed in range(16)],
    )
    f = Exact(experiment).f(30)
    share = module.poisson_weights(experiment.total_rate, 30) * f / exact
    here = [
        (share[s.n], s.shots)
        for result in results
        for s in result.strata
        if s.source == "sampled" and s.n <= 30
    ]
    # a hundred times 5e-4 is half of the error
    assert all(shots >= 100 for part, shots in here if part > 5e-4) and any(
        shots < 50 for part, shots in here if part < 1e-6
    )
    assert sum(result.low <= exact <= result.high for result in results) >= 13
    wrong = 0
    for seed in range(5):
        few = min_weight(experiment, shots=20, seed=seed)
        wrong += not few.low <= exact <= few.high
        assert all(s.low < 0.99 and s.high > 0.3 for s in few.strata if 0 < s.shots < 5)
        assert all(
            few.spectrum.cov[s.n, s.n] >= (s.f / s.failures) ** 2 * (1 - 1e-9)
            for s in few.strata
            if s.shots and s.failures == s.shots
        )
    assert wrong <= 1


@pytest.mark.parametrize("j", [1, 2, 4])
def test_the_numbers_of_ways_in_which_walks_go_on(j):
    """More or fewer of them would not be much better: variance times cost, relative to the chosen
    numbers. For long chains it hardly matters.
    """
    experiment = Experiment(surface(5, 5, 1e-3))
    kind, merits, means = kinds_of(experiment)[j], [], []
    for change in (1, 1 / 4, 4):
        branch = kind.branch * np.append(change, np.ones(len(kind.branch) - 1))
        blocks, y = zip(
            *(
                sample(
                    experiment, kind._replace(branch=branch), kind.faults + 1, 1000, (change > 1, i)
                )
                for i in range(20)
            )
        )
        y, cost = np.concatenate(y), sum(block.cost.sum() for block in blocks)
        merits.append((y**2).mean() / y.mean() ** 2 * cost)
        means.append((y.mean() / change, y.std() / change / np.sqrt(len(y))))
    assert merits[0] < 1.25 * min(merits) and (j == 4 or merits[0] < 0.92 * max(merits))
    assert all(abs(m - means[0][0]) < 4.5 * np.hypot(e, means[0][1]) for m, e in means[1:])


def test_walks_are_not_given_up_without_need():
    """In this circuit every walk becomes a chain.

    Judging a shot costs far more than a chain, but the way out is to make fewer tries, not to throw
    most walks away.
    """
    for kind in kinds_of(Experiment(majority(25, 1e-3)[0]))[1:3]:
        assert (kind.branch >= 1 - 1e-9).all()


def test_the_price_of_a_shot_around_a_chain():
    """The plan for a given time needs it.

    A shot around a chain of 3 faults took about 3 times as long as an ordinary shot here when it
    was measured.
    """
    experiment = Experiment(surface(5, 5, 1e-3))
    kinds, size = [kind for kind in kinds_of(experiment) if kind.faults <= 6], 500
    ordinary = module._sample(experiment, (1,), 6, size, np.eye(len(kinds))[0], kinds)
    assert ordinary.cost.tolist() == [[0] * len(kinds), [size * 7] + [0] * (len(kinds) - 1)]
    around = module._sample(experiment, (1,), 6, size, np.eye(len(kinds))[1], kinds)
    price = around.cost.sum(axis=0)
    assert (
        price[1] == price.sum()
        and 1.5 < price[1] / around.judged[1] / 7 < 6
        and (around.cost[:, 1] > 0).all()
    )
    mixed = module._sample(experiment, (1,), 6, size, np.full(len(kinds), 1 / len(kinds)), kinds)
    assert (
        mixed.cost[:, 1].sum() / mixed.tried[1] == pytest.approx(price[1] / size, rel=0.4)
        and (mixed.cost.sum(axis=0) > 0).all()
        and mixed.tried.sum() == size
    )


def test_the_pilot_runs_decide_whether_chains_pay(monkeypatch):
    """If finding chains took far longer, ordinary shots would be better."""
    sample, shots, around, shares = module._sample, module._shots, {}, []

    def spy(run, kinds, blocks, *rest, **options):
        shares.append({n: share for n, _, share in blocks})
        return shots(run, kinds, blocks, *rest, **options)

    monkeypatch.setattr(module, "_shots", spy)
    for factor in (1, 1e6):

        def with_price(*job):
            block, kinds_ = sample(*job), job[-2]
            return block._replace(cost=block.cost * np.append(1, np.full(len(kinds_) - 1, factor)))

        monkeypatch.setattr(module, "_sample", with_price)
        result = min_weight(Experiment(surface(5, 5, 3e-3)), shots=30_000)
        around[factor] = [s.n for s in result.strata if s.source == "chains"]
        # no chains at all then
        assert all(shares[-1][s.n][0] == 1 for s in result.strata if s.source == "sampled")
        assert result.ler == pytest.approx(3.32e-3, rel=0.15)
    assert around[1][:2] == [4, 5] and around[1e6] == []  # 3 is enumerated


def test_what_the_pilot_runs_cost(monkeypatch):
    """A tenth of the shots, not all at once, and most of them where they are needed."""
    rounds, shots = [], module._shots

    def spy(run, kinds, blocks, *rest, **options):
        rounds.append([])
        for block in shots(run, kinds, blocks, *rest, **options):
            rounds[-1].append((block.n, block.cost.sum(), block.judged.sum()))
            yield block

    monkeypatch.setattr(module, "_shots", spy)
    min_weight(Experiment(surface(5, 5, 1e-3)), shots=100_000)
    *pilots, final = [np.array(r).T for r in rounds]
    cost = np.array([p[1].sum() for p in pilots])
    assert len(pilots) >= 3 and (cost[1:] < 6 * np.cumsum(cost)[:-1]).all()
    # the rest were sets that were tried one by one
    assert (
        0.05 < cost.sum() / final[1].sum() < 0.25
        and 0.4 < sum(r[2].sum() for r in [*pilots, final]) / 100_000 < 1.1
    )


def test_the_error_does_not_hang_on_a_few_shots(monkeypatch):
    """What the pilot runs have not seen may exist.

    Without this caution the final run drew some kinds of failing shots so rarely that single ones
    with large weights decided, and most runs claimed too small an error.
    """
    experiment, plans, shots = Experiment(repetition(9, 3, 1e-2)), [], module._shots

    class Planned(Exception):
        pass

    def spy(run, kinds, blocks, *rest, **options):
        if not options:  # of the pilots
            return shots(run, kinds, blocks, *rest)
        plans.append(
            (
                kinds,
                {
                    n: (sum(size for m, size, _ in blocks if m == n), share)
                    for n, _, share in blocks
                },
            )
        )
        raise Planned

    monkeypatch.setattr(module, "_shots", spy)
    for seed in range(8):
        with pytest.raises(Planned):
            min_weight(experiment, shots=50_000, seed=seed)
    for n in (6, 7):
        for kinds, plan in plans:
            size, share = plan[n]
            faults, density = (
                np.array([k.faults for k in kinds]),
                np.array([k.density(n) if k.faults <= n else 0 for k in kinds]),
            )
            blocks = [
                module._sample(
                    experiment, (1, j), n, 2000, (density > 0) / (density > 0).sum(), kinds
                )
                for j in range(4)
            ]
            # P(a failing shot like this one | n events)
            length, chance = (
                np.concatenate([b.length for b in blocks]),
                np.concatenate([b.weight for b in blocks]) / 8000,
            )
            # their number, times the density
            chains = (1 / (8000 * chance) - 1 / (density > 0).sum()) * (density > 0).sum()
            weight = 1 / (
                share[0]
                + share[[np.argmax(faults == m) if m else 0 for m in length.tolist()]]
                * chains
                * (length > 0)
            )
            # so many shots carry the variance
            assert size * (chance @ weight) ** 2 / (chance @ weight**3) > 30


def test_a_code_of_distance_5_at_low_noise():
    """Far beyond any direct sampling; the ladder gives 1.358e-7 +- 1 % at a tenth of this noise.
    27,136 sets of three faults fail.
    """
    result = min_weight(Experiment(surface(5, 5, 1e-3)), shots=30_000, scales=(1.0, 0.1))
    assert (
        result.details["onset"] == result.details["never fail below"] == 3
        and result.details["failing sets"] == 27136
    )
    assert result.at(0.1).ler == pytest.approx(1.358e-7, rel=0.02) and result.at(0.1).rel_err < 0.01
    assert result.ler == pytest.approx(1.32e-4, rel=0.05)


@pytest.fixture
def clock(monkeypatch):
    """A clock that goes on only if it is told to."""
    now = [100.0]
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])
    return now


def test_the_time_decides_how_long_the_chains_are(clock, monkeypatch):
    monkeypatch.setattr(module, "STEP", 1.0)  # second
    experiment = Experiment(surface(3, 2, 1e-3))
    first = chains_of(experiment).bound()
    with pytest.raises(
        TooLittleTime, match=f"tables for chains of up to {first + module.LEAST} faults"
    ) as refusal:
        module._kinds(experiment, 101)
    least, needed = first + module.LEAST, refusal.value.seconds
    kinds = module._kinds(experiment, 100 + 1.001 * needed)  # what it asked for is enough
    assert [kind.faults for kind in kinds] == [0, *range(first, least + 1)]
    assert module._kinds(experiment, 100 + 1.001 * needed, rate=1e3) is kinds  # they are kept
    ways = kinds[1].tables.ways
    # now there is more time, but at so weak noise longer chains do not matter
    assert module._kinds(experiment, 100 + 4 * needed, rate=1e-3) is kinds
    longer = module._kinds(experiment, 100 + 4 * needed, rate=1e3)
    assert least < longer[-1].faults < first + module.BEYOND and longer[1].tables.ways is ways
    longest = module._kinds(experiment, rate=1e3)
    assert (
        longest[-1].faults == first + module.BEYOND == ways.longest
        and module._kinds(experiment, rate=1e3) is longest
    )
    fresh, twice = Experiment(surface(3, 2, 1e-3)), Experiment(surface(3, 2, 1e-3), workers=2)
    assert (module._kinds(fresh)[-1].tables.total == longest[-1].tables.total).all()
    with pytest.raises(TooLittleTime) as refusal:
        module._kinds(twice, 101)
    assert refusal.value.seconds == pytest.approx(needed / 2)
    # Without the first of them nothing works. So these may take until a later time, and only these.
    with pytest.raises(TooLittleTime):
        module._kinds(twice, 101, 100 + 0.499 * needed)
    assert module._kinds(twice, 101, 100 + 0.501 * needed)[-1].faults == least


def test_the_time_that_a_refusal_names_is_enough(monkeypatch):
    """The tables may take only a part of the time, and some of it was over before they were begun."""
    limits = []

    def refuse(experiment, deadline, last, rate):
        limits.append((deadline - time.perf_counter(), last - time.perf_counter(), rate))
        raise TooLittleTime("min_weight", 3.0)

    monkeypatch.setattr(module, "_kinds", refuse)
    experiment = Experiment(surface(3, 2, 1e-3))
    with pytest.raises(TooLittleTime) as refusal:
        min_weight(experiment, seconds=10, scales=(0.1, 2.0))
    deadline, last, rate = limits[0]
    before = 6 - last
    assert (
        0 < before < 1
        and deadline == pytest.approx(10 / 3 - before, abs=0.01)
        and rate == 2 * experiment.total_rate
    )
    assert refusal.value.seconds == pytest.approx((3 + before) / 0.6, abs=0.05)


def test_a_computer_that_is_slower_than_expected(clock, monkeypatch):
    monkeypatch.setattr(module, "STEP", 1.0)
    grow = _engine.Walks.grow

    def slowly(walks, threads=1):
        grow(walks, threads)
        clock[0] += slower * walks.work()[walks.ready]

    monkeypatch.setattr(_engine.Walks, "grow", slowly)
    slower, experiment = 1, Experiment(surface(3, 2, 1e-3))
    first = chains_of(experiment).bound()
    module._kinds(experiment)
    needed, slower, clock[0], experiment = clock[0] - 100, 1.5, 100, Experiment(surface(3, 2, 1e-3))
    kinds = module._kinds(experiment, 100 + needed)
    assert (
        first + module.LEAST <= kinds[-1].faults < first + module.BEYOND
        and clock[0] < 100 + 1.2 * needed
    )
    slower, clock[0], experiment = 40, 100, Experiment(surface(3, 2, 1e-3))
    with pytest.raises(TooLittleTime) as refusal:
        module._kinds(experiment, 100 + needed)
    asked, clock[0] = refusal.value.seconds, 100
    assert module._kinds(experiment, 100 + 1.3 * asked)[-1].faults >= first + module.LEAST


def test_the_memory_is_limited(monkeypatch):
    experiment = Experiment(surface(3, 2, 1e-3))
    first = chains_of(experiment).bound()
    least, most = (
        sum(
            t.ways.bytes + sum(w.bytes for w in t.walks)
            for t in tables_of(experiment, first + more)
        )
        for more in (module.LEAST, module.BEYOND)
    )
    monkeypatch.setattr(module, "MEMORY", (least + most) / 2)
    kinds = module._kinds(experiment)
    assert first + module.LEAST < kinds[-1].faults < first + module.BEYOND
    for memory, what in (
        (0.9 * least, f"tables for chains of up to {first + module.LEAST} faults"),
        (500, "the distances between all detectors"),
    ):
        monkeypatch.setattr(module, "MEMORY", memory)
        with pytest.raises(
            ValueError,
            match=f"min_weight needs {what}, which take more than .* GB here \\(12 detectors\\). Use `ladder`",
        ):
            min_weight(Experiment(surface(3, 2, 1e-3)), shots=1000)


def test_tables_that_are_ready_are_used_if_there_is_no_memory_for_longer_ones(clock, monkeypatch):
    """At distance 31, where tables for longer chains would have needed more than 1.5 GB,
    `min_weight` was refused although it had tables.
    """
    monkeypatch.setattr(module, "STEP", 1.0)
    experiment = Experiment(surface(3, 2, 1e-3))
    with pytest.raises(TooLittleTime) as refusal:
        module._kinds(experiment, 101)
    kinds = module._kinds(experiment, 100 + 1.001 * refusal.value.seconds)
    monkeypatch.setattr(
        module,
        "MEMORY",
        kinds[1].tables.ways.bytes + sum(walks.bytes for walks in kinds[1].tables.walks),
    )
    assert module._kinds(experiment, rate=1e3) is kinds
    monkeypatch.undo()
    assert module._kinds(experiment, rate=1e3)[-1].faults > kinds[-1].faults


def test_large_codes_are_refused_at_once():
    start = time.process_time()
    with pytest.raises(TooLittleTime, match="give it more time or use `ladder`") as refusal:
        min_weight(Experiment(surface(17, 17, 1e-3)), seconds=0.5)
    assert time.process_time() - start < 4 and 0.5 < refusal.value.seconds < 30


def test_a_search_for_chains_does_not_last_long():
    """In long lists of faults it could take minutes for a single shot.

    It gives up after about a hundredth of a second.
    """
    experiment = Experiment(majority(61, 1e-2)[0])
    (tables,), rng = tables_of(experiment, 39), np.random.default_rng(3)
    # each has 2 * 38! / (31! 7!) shortest chains
    x = np.sort(np.argsort(rng.random((50, 61)), axis=1)[:, :38], axis=1).astype(np.uint32)
    start = time.process_time()
    length, number, steps = tables.shortest(x, 39)
    assert (
        not length.any()
        and (number > 1000).all()
        and 0.9 * PATIENCE < steps / len(x) < 1.1 * PATIENCE
        and time.process_time() - start < 10
    )
    length, number, steps = tables.shortest(x, 39, counted=32)  # one is found soon
    assert (length == 31).all() and (number == 1).all() and steps / len(x) < 0.1 * PATIENCE
    start = time.process_time()
    result = min_weight(Experiment(surface(7, 7, 1e-2)), seconds=3)  # 27 faults in every shot
    assert time.process_time() - start < 4 and result.rel_err < 0.1


def test_worker_processes_use_the_same_tables():
    """They get the names of the memory, not a copy. When nobody needs it any longer, it is gone."""
    circuit = surface(3, 2, 1e-3)
    alone = min_weight(Experiment(circuit), shots=20_000, seed=1)
    with Experiment(circuit, workers=2) as team:
        both = min_weight(team, shots=20_000, seed=1)
        assert (both.ler, both.low, both.high, both.shots) == (
            alone.ler,
            alone.low,
            alone.high,
            alone.shots,
        )
        tables = team._kinds[1].tables
        assert len(pickle.dumps(tables)) < 1000
        copy = pickle.loads(pickle.dumps(tables))
        assert copy is not tables and all(
            np.array_equal(x, y)
            for x, y in zip(
                *(
                    t.draw(np.random.default_rng(1), 3, 1000, 0.1, np.ones(2))
                    for t in (tables, copy)
                )
            )
        )
        names = [
            block.name for block in (tables.ways.memory, *(walks.memory for walks in tables.walks))
        ]
        for name in names:
            SharedMemory(name).close()  # it is there
    del team, tables, copy
    chains_module._attach.cache_clear()
    gc.collect()
    for name in names:
        with pytest.raises(FileNotFoundError):
            SharedMemory(name)


def test_a_job_that_nobody_waits_for_does_not_end_its_process():
    """`min_weight` may stop while jobs wait in the queue, and make longer tables in its next run.

    The jobs may then name tables that are gone.
    """
    kinds = module._kinds(Experiment(surface(3, 2, 1e-3), workers=2))
    job = pickle.dumps(kinds[1].tables)
    del kinds
    gc.collect()
    assert pickle.loads(job) is None


def test_an_observable_that_nothing_flips():
    """Its tables are of no use, so their memory was given back.

    But the other processes looked for it, and ended.
    """
    circuit = surface(3, 2, 1e-3)
    with Experiment(
        circuit + stim.Circuit("M 100\nOBSERVABLE_INCLUDE(1) rec[-1]"), workers=2
    ) as team:
        assert (
            min_weight(team, shots=20_000, seed=1).ler
            == min_weight(Experiment(circuit), shots=20_000, seed=1).ler
        )


def test_tables_that_are_made_again_belong_to_the_same_observables():
    """The second code fails with fewer faults than the first one, so its chains come first.

    When there was time for longer ones, the tables of the two were taken for each other: the
    shortest chains were lost, and with them the failures of the small code.
    """
    large, small = repetition(9, 1, 0.02), repetition(5, 1, 0.003)
    circuit = large.flattened()
    for i in small.flattened():
        if i.name != "TICK":
            targets = [
                t if t.is_measurement_record_target else t.value + large.num_qubits
                for t in i.targets_copy()
            ]
            circuit.append(
                i.name,
                targets,
                [1]
                if i.name == "OBSERVABLE_INCLUDE"
                else i.gate_args_copy()
                if stim.gate_data(i.name).is_noisy_gate
                else [],
            )
    at_once, again = Experiment(circuit), Experiment(circuit)
    first = module._kinds(again, 0.0, np.inf)
    assert first[1].tables.longest < first[1].tables.ways.longest  # there was no time for more
    assert [kind.faults for kind in module._kinds(again)] == [
        kind.faults for kind in module._kinds(at_once)
    ]
    exact = 1 - np.prod([1 - Exact(Experiment(code)).ler() for code in (large, small)])
    # without the failures of the small code, a tenth, it would be 5
    assert abs(z_of(again, exact, 20_000, 4).mean()) < 3.5 / 2


def test_too_little_memory_for_several_processes(monkeypatch):
    def full(*_, **options):
        raise OSError("The paging file is too small for this operation to complete")

    monkeypatch.setattr(chains_module, "SharedMemory", full)
    with pytest.raises(MemoryError, match="GB of memory for tables that several processes share"):
        module._kinds(Experiment(surface(3, 2, 1e-3), workers=2))


def test_a_precision_ends_the_run(monkeypatch):
    experiment, results = Experiment(surface(5, 3, 3e-3)), []
    for rel_err in (0.02, 0.005):
        results.append(min_weight(experiment, rel_err=rel_err))
        assert 0.7 * rel_err < results[-1].rel_err < 1.3 * rel_err and not results[-1].warnings
    final = [sum(s.shots for s in result.strata) for result in results]
    assert final[0] < 0.2 * final[1] < 20_000
    # If the pilot runs see only a tenth of the variance, the final run goes on until the precision
    # is there.
    plan = module._Pilots.plan

    def too_few(pilots, pilot=False):
        tries, further, goal = plan(pilots, pilot)
        return (tries if pilot else tries / 10), further / 10, goal

    monkeypatch.setattr(module._Pilots, "plan", too_few)
    again = min_weight(experiment, rel_err=0.005)
    assert (
        again.rel_err < 1.3 * 0.005
        and 0.5 * final[1] < sum(s.shots for s in again.strata) < 1.5 * final[1]
    )


def test_no_shots_where_they_cannot_matter(monkeypatch):
    """Every number of events has a hundred shots, in case the pilot runs misjudged it: but once,
    and not where failures would not matter if they were a hundred times as frequent. In older
    versions these took more than half of the time if a precision was asked for, and were made again
    in every further round.
    """
    experiment = Experiment(surface(9, 9, 1e-3))
    pilots = pilots_of(experiment, 20_000)
    pilots.budget, pilots.rel_err, pilots.weights = (
        1e8,
        0.05,
        np.array(
            [
                module.poisson_weights(scale * experiment.total_rate, len(pilots.f) - 1)
                for scale in (3, 0.1)
            ]
        ),
    )
    tries, further, goal = pilots.plan()
    # of all failures, at the scale where this is largest
    part = (pilots.weights * pilots.f / (pilots.weights @ pilots.f)[:, None]).max(axis=0)
    shots, more = ((x * pilots.judged).sum(axis=1) for x in (tries, further))
    assert 0.8 * 0.05**2 < goal < 0.05**2
    assert (
        (shots[part > 1e-4] > 99).all()
        and (shots[part < 1e-6] < 10).all()
        and np.count_nonzero(part > 1e-4) > 10
        and np.count_nonzero((part < 1e-6) & (part > 0)) > 5
    )
    assert (
        (more <= shots * (1 + 1e-9)).all()
        and (more[part < 1e-3] < 50).all()
        and (more == shots)[more > 100].all()
        and np.count_nonzero(more > 100) >= 3
    )
    assert (further * pilots.price).sum() < 0.8 * (tries * pilots.price).sum()
    # but pilot runs look everywhere
    assert (
        (pilots.plan(pilot=True)[0] * pilots.judged).sum(axis=1)[
            pilots.needed().any(axis=0) & (part > 0)
        ]
        > 10
    ).all()
    pilots.weights = pilots.weights[::-1]
    np.testing.assert_allclose(pilots.plan()[0], tries)  # whatever the order of the scales
    # The run makes the whole first plan once, and then the second one again and again.
    plan, inner, planned, blocks, made, parts = (
        module._Pilots.plan,
        module._shots,
        [],
        [],
        [],
        [1 / 50, 1 / 100],
    )

    def changed(pilots, pilot=False):
        tries, further, goal = plan(pilots, pilot)
        planned[:] = (tries, further) if pilot else (tries * parts[0], further * parts[1])
        return *planned, goal

    def spy(run, kinds, first, *rest, **options):
        for block in inner(run, kinds, first, *rest, **options):
            if options:
                blocks[:] = first, options["again"]
                made.append((block.n, block.size))
            yield block

    monkeypatch.setattr(module, "_shots", spy)
    monkeypatch.setattr(module._Pilots, "plan", changed)
    result = min_weight(experiment, rel_err=0.05)
    first, again = ([(n, size) for n, size, _ in part] for part in blocks)
    for part, wanted in ((first, planned[0]), (again, planned[1])):
        n, size = np.array(part).T
        np.testing.assert_array_equal(
            np.bincount(n, size, len(wanted)), np.ceil(wanted.sum(axis=1))
        )
    assert (
        len(made) > len(first) + 3 * len(again)
        and made == (first + 100 * again)[: len(made)]
        and result.rel_err < 0.055
    )
    made[:], parts[:] = [], [5, 5]
    assert min_weight(experiment, rel_err=0.05).rel_err < 0.035 and made == [
        (n, size) for n, size, _ in blocks[0]
    ]


def test_the_precision_is_that_of_the_result(monkeypatch):
    """If the pilot runs saw more variance than the final run, the result reports what they saw.

    The run must go on until this is small enough (older versions ended with an error of up to 24 %
    where 5 % were asked for).
    """
    expect = module._Pilots.expect

    def more(pilots, share):
        left, spread = expect(pilots, share)
        return left, 9 * spread

    experiment, usual = (
        Experiment(surface(5, 3, 3e-3)),
        min_weight(Experiment(surface(5, 3, 3e-3)), rel_err=0.02),
    )
    monkeypatch.setattr(module._Pilots, "expect", more)
    result = min_weight(experiment, rel_err=0.02)
    assert (
        0.8 * 0.02 < result.rel_err < 1.05 * 0.02
        and not result.warnings
        and sum(s.shots for s in result.strata) > 4 * sum(s.shots for s in usual.strata)
    )


def test_a_run_whose_time_is_over_after_the_pilot_runs(monkeypatch):
    """It takes half as long again, and has a result.

    On this computer every shot takes a millisecond.
    """
    computer, exact = SlowComputer(monkeypatch, repetition(5, 2, 5e-3)), 7.542e-5
    result, used = computer.seconds(min_weight, seconds=0.5)
    assert used < 2 and covers(result, exact) and result.rel_err < 0.3


@pytest.mark.filterwarnings("error")
def test_the_number_of_failing_sets_from_a_few_tries(nothing_enumerated):
    """If all tries count the same, rounding must not make their variance negative."""
    for seed in range(30):
        details = min_weight(Experiment(majority(9, 1e-3)[0]), shots=30, seed=seed).details
        assert details["onset"] == 5 and 0 <= details["failing sets error"] < 1
    z = []
    for seed in range(24):
        details = min_weight(Experiment(majority(25, 1e-3)[0]), shots=2000, seed=seed).details
        z.append((details["failing sets"] / comb(25, 13) - 1) / details["failing sets error"])
    assert abs(np.mean(z)) < 3.5 / np.sqrt(24) and 0.5 < np.std(z) < 1.5


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("often, weight", [(1e-7, 1), (1e-161, 1), (1e-310, 1), (1, 1e-310)])
def test_strata_in_which_no_try_finds_a_chain(often, weight, monkeypatch):
    """It happens in a repetition code with 1000 rounds: near some n no pilot try met a chain, and
    the tries for 30 shots there would be 1e160, or not even a number. And with 700 faults per shot,
    few events are next to impossible.
    """
    learn, plan, plans = module._Pilots._learn, module._Pilots.plan, []

    def unlucky(self):
        learn(self)
        self.judged[5, 1:] = often * self.judged[5, 1:]
        self.variance[5, 0] = 0  # ordinary shots are not wanted there
        self.weights[:, 5] = weight * module.poisson_weights(experiment.total_rate, 5)[5]

    def checked(self, pilot=False):
        plans.append(plan(self, pilot))
        assert (
            np.isfinite(plans[-1][0]).all()
            and plans[-1][0][5].sum() < 1e5
            and plans[-1][0][6].sum() >= (0 if pilot else 30)
        )
        return plans[-1]

    monkeypatch.setattr(module._Pilots, "_learn", unlucky)
    monkeypatch.setattr(module._Pilots, "plan", checked)
    experiment = Experiment(surface(5, 5, 1e-3))
    result = min_weight(experiment, shots=20_000)
    assert len(plans) > 2 and result.ler == pytest.approx(1.32e-4, rel=0.2)


@pytest.mark.filterwarnings("error")
def test_hundreds_of_faults_in_a_shot():
    """The factorial of their number is no longer a number for the computer."""
    experiment = Experiment(repetition(3, 60, 3e-2))
    for scale, faults in ((3.0, 80), (8.0, 171)):  # the square of 80! is infinite, too
        result, plain = (
            min_weight(experiment, shots=3000, scales=(scale,)),
            stratified(experiment, shots=20_000, scales=(scale,)),
        )
        assert result.strata[-1].n > faults and abs(result.ler - plain.ler) < 4 * np.hypot(
            result.std_err, plain.std_err
        )


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("case", [(3, 5, 1e-5, 1e-2), (5, 2, 1e-4, 1e-2), (5, 3, 1e-4, 1e-2)])
def test_failures_that_need_rare_faults(case):
    """Data errors are a hundred to a thousand times rarer than wrong results of the checks.

    So the number of faults says little about how probable a chain is, and failures whose shortest
    chain is long are not much rarer than the others.
    """
    experiment = Experiment(faulty_checks(*case))
    exact, results = (
        Exact(experiment),
        [min_weight(experiment, shots=3000, scales=(1.0, 0.1), seed=seed) for seed in range(12)],
    )
    for scale in (1.0, 0.1):
        here = [result.at(scale) for result in results]
        assert all(
            r.rel_err < 0.05
            and 0.8 * exact.ler(scale) < r.low
            and r.high < 1.2 * exact.ler(scale)
            and r.low <= r.ler <= r.high
            for r in here
        )
        assert sum(r.low <= exact.ler(scale) <= r.high for r in here) >= 9
    assert all(s.low <= s.f <= s.high for result in results for s in result.strata)


def test_tables_begin_where_chains_are_frequent(monkeypatch):
    """Two data errors fail, but one with half of all checks wrong in a column is a thousand times
    more probable. So the tables must go on from there.
    """
    monkeypatch.setattr(module, "BEYOND", 3)
    kinds = module._kinds(Experiment(faulty_checks(3, 5, 1e-7, 1e-2)))
    assert [kind.faults for kind in kinds] == [0, *range(2, 9)]


def test_the_longest_chains_are_left_out_if_shots_hardly_ever_contain_them():
    class Tables:
        total = np.array([0, 0, 1.0, 1.0, 1.0, 0.0])

    kinds = [module._Kind(None, 0), *(module._Kind(Tables, m) for m in (2, 3, 4))]
    # a shot contains rate^m chains of m faults
    for rates, last in (([1.0], 4), ([1e-3], 3), ([1e-6], 2), ([1e-6, 1.0], 4)):
        assert [kind.faults for kind in module._frequent(kinds, np.array(rates))] == [
            0,
            *range(2, last + 1),
        ]
    assert module._frequent(kinds[:1], np.array([1.0])) == kinds[:1]


def test_other_decoders_need_an_enumeration():
    case = RandomCase(1)
    result = min_weight(Experiment(case.circuit, case.decoder), shots=5000)
    assert result.details["onset"] is not None and covers(
        result, Exact(Experiment(case.circuit, case.decoder)).ler()
    )
    circuit = surface(5, 3, 1e-3)
    with pytest.raises(ValueError, match="the decoder is not plain minimum-weight matching"):
        min_weight(Experiment(circuit, Hidden(circuit)))


class Majority:
    """Decodes two repetition codes side by side, each by majority: the best possible decoder."""

    def __init__(self, bits):
        self.bits = bits  # of the first code

    def decode_batch(self, det):
        flipped = np.zeros(len(det), bool)
        for part in (det[:, : self.bits - 1], det[:, self.bits - 1 :]):
            errors = np.concatenate([np.zeros((len(det), 1), int), np.cumsum(part, axis=1) % 2], 1)
            flipped ^= 2 * errors.sum(axis=1) > errors.shape[1]
        return flipped[:, None]


def quiet_and_loud(quiet, p, loud, q):
    """A repetition code of `quiet` bits with little noise and one of `loud` bits with much, and one
    observable for both. Also returns the logical error rate with `Majority`.
    """
    size, bits = quiet + loud, [range(quiet), range(quiet, quiet + loud)]
    lines = [f"X_ERROR({x}) {' '.join(map(str, some))}" for x, some in zip((p, q), bits)]
    lines.append("M " + " ".join(map(str, range(size))))
    lines += [f"DETECTOR rec[{i - size}] rec[{i + 1 - size}]" for some in bits for i in some[:-1]]
    lines.append(f"OBSERVABLE_INCLUDE(0) rec[{-size}] rec[{-loud}]")
    a, b = (
        sum(comb(n, k) * x**k * (1 - x) ** (n - k) for k in range(n // 2 + 1, n + 1))
        for n, x in ((quiet, p), (loud, q))
    )
    return stim.Circuit("\n".join(lines)), a * (1 - b) + b * (1 - a)


@pytest.mark.parametrize(
    "sizes, shots", [((5, 1e-4, 31, 0.06), 100_000), ((7, 0.004, 25, 0.05), 500_000)]
)
def test_strata_without_a_failure_count_if_the_decoder_is_not_matching(sizes, shots):
    """The smallest sets of faults that fail are those of the quiet code, and all of them are tried.
    Failures of both codes with a few faults more decide, but no shot meets them. They counted as
    impossible: the first circuit has the logical error rate 1.355e-11, and the answer was 1.38e-12
    [1.38e-12, 1.43e-12] without a warning.
    """
    circuit, exact = quiet_and_loud(*sizes)
    experiment = Experiment(circuit, Majority(sizes[0]))
    for seed in range(3):
        result = min_weight(experiment, shots=shots, seed=seed)
        assert covers(result, exact)
        unseen = [s for s in result.strata if s.shots and not s.failures]
        # what is in the interval is the limit of these strata, with their probabilities
        most = max(s.high * poisson_weights(experiment.total_rate, s.n)[-1] for s in unseen)
        assert 0.5 * most < result.high < 2 * most and result.rel_err > 1
        assert "kinds of failure that were not met may decide" in "".join(result.warnings)
    # with matching, the chains limit what can be missing
    result = min_weight(Experiment(circuit), shots=20_000)
    assert covers(result, exact) and result.high < 1.5 * exact and not result.warnings


def test_a_refusal_names_its_reason():
    """These decoders do match with minimum weight.

    That a Y error flips three detectors of a graph that has lost its two halves was called "without
    minimum-weight matching".
    """
    circuit = stim.Circuit(str(surface(5, 5, 1e-3).flattened()).replace("DEPOLARIZE1", "Y_ERROR"))
    with pytest.raises(
        ValueError,
        match=r"which sets of faults to try \(a fault flips more than two detectors in one part of the decoding graph\), and all \d+ sets of 2 are too many",
    ):
        min_weight(Experiment(circuit, "pymatching"), shots=100_000)


def test_what_is_proven_ends_where_failures_begin():
    """Here the exact values go on after the first number of faults that can fail."""
    details = min_weight(
        Experiment(codes.toric_code(4).code_capacity("Z_ERROR(0.01)", basis="X")), shots=20_000
    ).details
    assert details["onset"] == details["never fail below"] == 2


def test_circuits_and_decoders_for_which_nothing_is_proven():
    circuit = repetition(3, 2, 1e-2)
    leaky = Experiment(circuit)
    leaky.cancels = False
    certain = stim.Circuit(str(circuit).replace("TICK", "X_ERROR(1) 0\nTICK", 1))
    for experiment in (
        Experiment(coin_toss(3, 2, 1e-2)),
        leaky,
        Experiment(circuit, Quiet()),
        Experiment(certain, Hidden(circuit)),
    ):
        assert chains_of(experiment) is None
    with pytest.raises(ValueError, match="no smallest failing set"):
        min_weight(Experiment(coin_toss(3, 2, 1e-2)))


def test_every_observable_takes_its_time():
    """Each of them has a graph of its own."""
    # 0.15 s for 300 graphs
    experiment = Experiment("R 0\nX_ERROR(0.1) 0\nM 0\nOBSERVABLE_INCLUDE(299) rec[-1]")
    assert chains_of(experiment, 0.1) is None and chains_of(experiment, 10) is not None


def test_loops_of_different_size_and_noise():
    """Codes with 5 to 17 qubits side by side, the longer ones with more noise, so that failures
    with chains of 3 to 9 faults matter. Chains must not wander from one code to the next, and a
    length at which few tries succeed must not count as one without failures. The older version of
    this method gave 0.8 of the right value.
    """
    circuit, exact = loops((20, (5, 2e-3)), (20, (9, 0.012)), (20, (13, 0.03)), (20, (17, 0.045)))
    experiment, runs, scales = Experiment(circuit), 8, (1.0, 0.1)
    results = [min_weight(experiment, shots=5000, scales=scales, seed=seed) for seed in range(runs)]
    for scale in scales:
        here = [result.at(scale) for result in results]
        z = np.array([(r.ler - exact(scale)) / r.std_err for r in here])
        assert (
            abs(z.mean()) < 3.5 / np.sqrt(runs)
            and sum(r.low <= exact(scale) <= r.high for r in here) >= runs - 1
            and max(r.rel_err for r in here) < 0.06
        )


def test_a_rare_burst_that_no_detector_sees():
    """One fault flips the whole code.

    It fails alone, all other failures need four faults or more, and there is nothing in between.
    How often it fails says nothing about them.
    """
    experiment = Experiment(burst(repetition(7, 2, 3e-3), 1e-7, range(0, 13, 2)))
    exact, results = (
        Exact(experiment),
        [min_weight(experiment, shots=5000, scales=(1.0, 0.1), seed=seed) for seed in range(8)],
    )
    for scale in (1.0, 0.1):
        here = [result.at(scale) for result in results]
        assert (
            all(
                r.rel_err < 0.05 and r.ler == pytest.approx(exact.ler(scale), rel=0.12)
                for r in here
            )
            and sum(r.low <= exact.ler(scale) <= r.high for r in here) >= 7
        )


def test_a_try_that_branches_far_too_much(monkeypatch):
    """Three rates in every code: most walks are useless, and now and then one goes on in millions
    of ways. The time limit must hold nevertheless, and the result be right (older versions took 10
    s of 3, and gave a tenth).
    """
    # the time of this process: the computer may be busy
    monkeypatch.setattr(time, "perf_counter", time.process_time)
    circuit, exact = loops((40, (5, 3e-4), (6, 3e-3), (20, 0.1)))
    errors = []
    for seed in range(4):
        start = time.process_time()
        result = min_weight(Experiment(circuit), seconds=3, seed=seed)
        assert (
            time.process_time() - start < 3.6
            # the time decides about the shots, so no seed makes the interval always right
            and covers(result, exact())
        )
        errors.append(result.rel_err)
    # nearly always 0.1 to 0.3, but once in thirty times more than 1
    assert min(errors) < 1


@pytest.mark.parametrize(
    "circuit", [surface(3, 2, 1e-3), surface(5, 5, 1e-3), surface(7, 7, 1e-3), toric(3, 4, 1e-2)]
)
def test_a_try_that_adds_very_much_says_nothing_about_other_chains(circuit):
    """Where a kind has few hits or none, a hit of the usual size is assumed.

    One try around the shortest chains that added 800 instead of about 1 made pilot runs for
    distance 25 expect an error of 500 %, though their values were right.
    """
    experiment = Experiment(circuit)
    kinds, top = kinds_of(experiment), module.longest(experiment.total_rate, (1.0,), np.zeros(1))
    pilots = module._Pilots(
        module.Run(experiment, 1),
        kinds,
        module.poisson_weights(experiment.total_rate, top)[None],
        np.zeros(top + 1),
        np.zeros(top + 1, bool),
        20_000,
        None,
        np.inf,
    )
    row = np.argmin(np.abs(pilots.grid - kinds[-1].faults - 2))
    n = pilots.grid[row]  # all kinds are possible

    def sizes():
        chance, second, _ = pilots.means()
        return second[n, 1:] / chance[n, 1:] * pilots.density[n, 1:]

    assert (sizes() < 5).all()
    pilots.books[4:6, row, 1] += 800, 800**2
    assert sizes()[0] > 700 and (sizes()[1:] < 30).all()  # sqrt(800), if no other hit was seen


def test_failures_far_below_1e_30():
    """All shots with so many faults that they are less probable than 1e-30 together must not be
    left out if failures are rarer than that.
    """
    circuit, exact = loops((100, (25, 5e-4)))
    result = min_weight(Experiment(circuit), shots=3000)
    assert (
        exact() < 1e-33
        and covers(result, exact())
        and result.high < 1.5 * exact()
        and not result.warnings
    )


def blind(monkeypatch, hidden):
    """The walks never find chains with so many faults, although the tables have some."""
    draw = chains_module.Tables.draw

    def nothing(tables, rng, m, size, *rest):
        return (
            draw(tables, rng, m, size, *rest)
            if m != hidden
            else (np.zeros((0, m), np.uint32), np.zeros(0, np.int64), np.zeros(0), 0, size)
        )

    monkeypatch.setattr(chains_module.Tables, "draw", nothing)


def test_chains_that_the_walks_do_not_find(monkeypatch):
    """That none is found is no proof that there are none.

    Ordinary shots must look for such failures: the results are right on average, and if there are
    too few of these shots to find any, `high` says so.
    """
    blind(monkeypatch, 4)
    pilots, plan = [], module._Pilots.plan
    monkeypatch.setattr(
        module._Pilots, "plan", lambda self, pilot=False: pilots.append(self) or plan(self, pilot)
    )
    experiment, runs = Experiment(repetition(5, 3, 2e-2)), 24
    z = z_of(experiment, Exact(experiment).ler(), 4000, runs)
    assert abs(z.mean()) < 3.5 / np.sqrt(runs) and 0.5 < z.std() < 1.4
    assert len(pilots) >= runs and all(
        4 in p.faults[p.barren] and 3 not in p.faults[p.barren] for p in pilots
    )
    experiment = Experiment(surface(5, 5, 1e-3))
    # so many chains of 4 faults a shot contains on average
    most = experiment.total_rate**4 * module._kinds(experiment)[1].tables.total[4]
    for seed in range(4):
        result = min_weight(experiment, shots=5000, seed=seed)
        assert 1.32e-4 < result.high < 1.32e-4 + 3.7 * most and (
            result.ler > 1e-4 or "not met may decide" in result.warnings[0]
        )


def test_the_upper_limit_for_chains_that_the_walks_do_not_find(monkeypatch):
    """At low noise the ordinary shots never contain such chains.

    Then all of them may lead to failures, and `high` says so. The more ordinary shots
    there are the fewer of the chains can do that.
    """
    experiment, all_found = Experiment(surface(7, 7, 2e-4)), Experiment(surface(7, 7, 2e-4))
    top = module.longest(experiment.total_rate, (1.0,), np.zeros(1))
    weights = module.poisson_weights(experiment.total_rate, top)

    def pilots_of(which):
        return module._Pilots(
            module.Run(which, 1),
            kinds_of(which),
            weights[None],
            np.zeros(top + 1),
            np.zeros(top + 1, bool),
            20_000,
            None,
            np.inf,
        )

    usual = pilots_of(all_found)
    i = usual.faults.tolist().index(4)
    blind(monkeypatch, 4)
    pilots, n = pilots_of(experiment), np.arange(5, top + 1)
    assert pilots.barren[i] and not usual.barren.any()
    ratio = (pilots.longer - usual.longer)[n] / usual.means()[0][n, i]
    # the other lengths tell roughly how many failures are missing
    assert (ratio > 0.1).all() and (ratio < 10).all()
    chains, some = pilots.walks[:, i] * pilots.valid[i], np.zeros(top + 1)
    np.testing.assert_allclose(
        pilots.never(some)[n], (pilots.walks[n] * pilots.valid)[:, pilots.barren].sum(axis=1) / 3
    )
    some[8] = 1000 / chains[8]  # so many shots with 8 events have 1000 of these chains
    assert (
        pilots.never(some)[n] < 0.02 * pilots.never(np.zeros(top + 1))[n] + 1e-2 * chains[n]
    ).all() and (pilots.never(some)[n] > 0).all()
    pilots.valid[i] = 1e-6  # if so few of the walks were chains there would be no more failures
    assert (pilots.means()[0][n, i] <= 1e-6 * pilots.walks[n, i]).all()
    never, shots, asked, made = module._Pilots.never, module._shots, [], np.zeros(top + 1)

    def count(run, kinds, blocks, *rest, **options):
        ordinary = {n: share[0] for n, _, share in blocks}
        made[:] = 0  # in the end, those of the final run
        for block in shots(run, kinds, blocks, *rest, **options):
            made[block.n] += block.size * ordinary[block.n]
            yield block

    monkeypatch.setattr(
        module._Pilots,
        "never",
        lambda self, ordinary: asked.append(ordinary) or never(self, ordinary),
    )
    monkeypatch.setattr(module, "_shots", count)
    for seed in range(4):
        result = min_weight(experiment, shots=300, seed=seed)
        counted = asked.pop()
        assert counted.any()  # so many ordinary shots saw no failure with such a chain
        np.testing.assert_allclose(counted[counted > 0], made[: len(counted)][counted > 0])
        assert (
            result.ler < 5e-9
            and 2.79e-8 < 1.2 * weights @ chains < result.high < 6 * weights @ chains
        )
        assert any(
            "not met may decide" in warning or "no failure was seen" in warning
            for warning in result.warnings
        )


def test_no_shots_for_failures_that_all_of_them_would_not_find(nothing_enumerated, monkeypatch):
    """The shortest chain, of 3 faults, needs one of probability 1e-13, and the walks never find it.

    Ordinary shots would not, either. What such failures may be worth is known, so all shots can go
    where the others are (older versions spent 25,000 of 30,000 on n = 3, with ten times the error;
    so it was with chains of 11 faults in a surface code of distance 25).
    """
    blind(monkeypatch, 3)
    experiment = Experiment(burst(repetition(9, 1, 1e-3), 1e-13, (0, 2, 4)))
    exact = Exact(experiment)
    for seed in range(4):
        result = min_weight(experiment, shots=20_000, scales=(1.0, 0.1), seed=seed)
        assert (
            not result.warnings and {s.n: s.shots for s in result.strata}[3] < 0.02 * result.shots
        )
        assert all(
            r.rel_err < 0.02 and abs(r.ler / exact.ler(scale) - 1) < 4.5 * r.rel_err
            for scale in (1.0, 0.1)
            for r in [result.at(scale)]
        )


def pilots_of(experiment, shots, scale=1.0, deadline=np.inf):
    """Pilot runs for so many shots, and nothing after them."""
    top = module.longest(scale * experiment.total_rate, (1.0,), np.zeros(1))
    weights = module.poisson_weights(scale * experiment.total_rate, top)
    return module._Pilots(
        module.Run(experiment, 1),
        kinds_of(experiment),
        weights[None],
        np.zeros(top + 1),
        np.zeros(top + 1, bool),
        shots,
        None,
        deadline,
    )


def test_long_chains_are_tried_if_there_are_shots_enough_to_notice_them():
    """Failures that are left out are a part of the error, twice what they are worth.

    For few shots this is little, for many it would be most of the error.
    """
    pilots, reach = pilots_of(Experiment(surface(9, 9, 1e-3)), 20_000), []
    for budget in (1e2, 1e3, 1e4, 1e10):
        pilots.budget = budget
        pilots._learn()
        # shots with more faults fail so often that ordinary ones are better
        reach.append(pilots.reach[4:21].copy())
    length = np.sum(reach, axis=1)
    assert (
        (np.diff(length) >= 0).all()
        and length[-1] > length[0] + 20
        and all((few <= reach[-1]).all() for few in reach)
    )
    # all chains that fit into the shot, or that the tables have
    assert (reach[-1] == np.minimum(np.arange(4, 21), pilots.faults[-1])).all()


def test_how_many_ordinary_shots_can_still_be_made(monkeypatch):
    """As many as were asked for, or as there is time for.

    The final run takes at least half as long as the pilot runs, also if the time is over.
    """
    now = time.perf_counter()
    monkeypatch.setattr(time, "perf_counter", lambda: now)
    pilots = pilots_of(Experiment(surface(5, 5, 1e-3)), 20_000)
    # an ordinary shot costs n + 1, and these are means for similar n
    np.testing.assert_allclose(pilots.price[4:, 0], np.arange(4, len(pilots.f)) + 1, rtol=0.4)
    left = 20_000 - pilots.run.shots
    assert 15_000 < left < 20_000 and (pilots.ordinary() == left).all()
    pilots.run.shots = 19_999
    assert (pilots.ordinary() == 10_000).all()  # there is always a final run
    pilots.took, pilots.unit = 2.0, 1e-3  # seconds of all processes together, and for a price of 1
    for after, workers, seconds in (
        (5, 1, 0.95 * 5),
        (5, 4, 0.95 * 20),
        (0.5, 1, 1),
        (0.5, 4, 0.95 * 2),
        (-7, 1, 1),
        (-7, 4, 1),
    ):
        pilots.deadline, pilots.run.experiment.workers = now + after, workers
        np.testing.assert_allclose(
            pilots.ordinary(), np.minimum(10_000, seconds / 1e-3 / pilots.price[:, 0])
        )


def test_there_are_never_more_failures_than_chains():
    """Where hardly any shot contains a chain, a few shots without a failure tell less than the
    number of chains.
    """
    pilots = pilots_of(Experiment(surface(7, 7, 2e-4)), 3000)
    chance, _, longer = pilots.means()
    chains, tried = pilots.walks @ pilots.valid + longer, (pilots.near @ pilots.books[0])[:, 0]
    assert (
        (chance[:, 0] <= chains * (1 + 1e-9)).all()
        and chance[4, 0] == pytest.approx(chains[4])
        and chance[4, 0] < 0.2 * 0.5 / tried[4]
    )
    # if no shot had a chain that the tables know, all failures would have longer ones
    pilots.walks = 0 * pilots.walks
    np.testing.assert_allclose(pilots.means()[0][:, 0], np.minimum(longer, chance[:, 0]))
    assert np.count_nonzero(longer) > 3


@pytest.mark.parametrize(
    "circuit, exact", [(surface(5, 5, 1e-3), 1.32e-4), (surface(9, 9, 1e-3), 2.085e-6)]
)
def test_what_long_chains_are_worth(circuit, exact):
    """A rough estimate before the first shot, never too high.

    It decides whether longer tables are worth their time, and how many faults a shot can have.
    """
    experiment = Experiment(circuit)
    kinds, rate = kinds_of(experiment), experiment.total_rate
    assert exact / 1000 < module._worth(kinds, rate).sum() < exact
    loud, quiet = (module._worth(kinds, r) for r in (rate, 0.1 * rate))
    np.testing.assert_allclose(quiet, loud * 0.1 ** np.arange(len(loud)))


def test_how_many_chains_a_shot_contains():
    """No kind of failure is more frequent than its chains: this is `high` where nothing
    was found. The tables count walks, and `valid` tells which part of them are chains.
    """
    experiment = Experiment(toric(3, 5, 2e-2))
    kinds = kinds_of(experiment)
    run, top = module.Run(experiment, 1), 12
    pilots = module._Pilots(
        run,
        kinds,
        module.poisson_weights(experiment.total_rate, top)[None],
        np.zeros(top + 1),
        np.zeros(top + 1, bool),
        20_000,
        None,
        np.inf,
    )
    first = [
        i for i, kind in enumerate(kinds) if kind.faults == kinds[1].faults or kind.faults == 3
    ]
    x = experiment.draw(np.random.default_rng(1), (100_000, 8))
    for i in first:
        length, number, _ = kinds[i].tables.shortest(x, kinds[i].faults)
        found = np.where(length == kinds[i].faults, number, 0)
        # with shorter chains in the shot the longer ones are not counted
        assert (
            0 < pilots.valid[i] <= 1
            and pilots.walks[8, i] * pilots.valid[i] > (1 - 0.1) * found.mean()
        )
        if kinds[i].faults == min(
            kind.faults for kind in kinds[1:] if kind.tables is kinds[i].tables
        ):
            assert pilots.walks[8, i] * pilots.valid[i] == pytest.approx(found.mean(), rel=0.1)
    assert (pilots.most() >= pilots.longer).all() and (np.diff(pilots.most()[2:]) > 0).all()


def test_shots_with_too_many_chains_to_count_them(monkeypatch):
    """Then it is not known how much they count.

    Ordinary shots stand for them, and what they could count at most is expected there.
    """
    shortest, sample, lost = chains_module.Tables.shortest, module._sample, []
    monkeypatch.setattr(
        chains_module.Tables,
        "shortest",
        lambda tables, x, longest, most=0, counted=0: shortest(tables, x, longest, 1500, counted),
    )

    def spy(*job):
        block = sample(*job)
        faults = np.array([kind.faults for kind in job[5]])
        assert (
            (block.lost[faults == 0] == 0).all()
            and (block.lost >= 0).all()
            and (block.lost <= block.judged).all()
        )
        lost.append(block.lost.sum())
        return block

    monkeypatch.setattr(module, "_sample", spy)
    circuit, exact = majority(15, 0.12)
    z = z_of(Experiment(circuit), exact, 3000, 24)
    assert sum(lost) > 0 and abs(z.mean()) < 3.5 / np.sqrt(24) and 0.5 < z.std() < 1.4


def test_tries_that_are_thinned_out(monkeypatch):
    """After a hundredth of a millisecond a try goes on with half of its walks, and what comes later
    counts twice. On average nothing changes.
    """
    monkeypatch.setattr(module, "LONG", (100, 100))
    draw, often = chains_module.Tables.draw, []

    def spy(*job):
        found = draw(*job)
        often.append(found[2])
        return found

    monkeypatch.setattr(chains_module.Tables, "draw", spy)
    circuit, exact = loops((10, (3, 3e-4), (4, 3e-3), (8, 0.1)))
    z = z_of(Experiment(circuit), exact(), 4000, 24)
    assert (
        np.mean(np.concatenate(often) > 1) > 0.3
        and abs(z.mean()) < 3.5 / np.sqrt(24)
        and 0.5 < z.std() < 1.4
    )


def test_a_try_may_take_a_part_of_the_time_only(monkeypatch):
    """A thousandth of it, but not more than a tenth of a second."""
    sample, seen = module._sample, set()

    def spy(experiment, seed, n, size, share, kinds, patience):
        seen.add(patience)
        return sample(experiment, seed, n, size, share, kinds, patience)

    monkeypatch.setattr(module, "_sample", spy)
    experiment = Experiment(repetition(5, 2, 1e-3))
    for limit, patience in (({"seconds": 0.5}, 5000), ({"shots": 1000}, 10**6)):
        min_weight(experiment, **limit)
        assert seen == {patience}
        seen.clear()


def test_a_round_of_pilot_runs_that_costs_too_much_ends(monkeypatch):
    """From the second round on every shot costs 100 times as much as before.

    Then this round must not go on to its end, 100 times as late as planned.
    """
    shots, rounds = module._shots, []

    def spy(run, kinds, blocks, *rest, **options):
        rounds.append([len(blocks), 0])
        for block in shots(run, kinds, blocks, *rest, **options):
            rounds[-1][1] += 1
            yield block._replace(cost=block.cost * (100 if len(rounds) > 1 else 1))

    monkeypatch.setattr(module, "_shots", spy)
    experiment = Experiment(surface(7, 7, 1e-3))
    kinds, top = kinds_of(experiment), 40
    module._Pilots(
        module.Run(experiment, 1),
        kinds,
        module.poisson_weights(experiment.total_rate, top)[None],
        np.zeros(top + 1),
        np.zeros(top + 1, bool),
        1e6,
        None,
        time.perf_counter() + 1000,
    )
    assert (
        rounds[0][0] == rounds[0][1]
        and len(rounds) > 1
        and all(made < 0.2 * planned for planned, made in rounds[1:2])
    )


def test_the_final_run_can_end_at_any_time(monkeypatch):
    """Every number of events comes first with a small block, then all go on side by side."""
    shots, jobs = module._shots, []

    def spy(run, kinds, blocks, *rest, **options):
        if options:  # the final run
            jobs.append(blocks)
        return shots(run, kinds, blocks, *rest, **options)

    monkeypatch.setattr(module, "_shots", spy)
    min_weight(Experiment(surface(5, 5, 3e-3)), shots=100_000)
    blocks = [(n, size) for n, size, _ in jobs[0]]
    plan = np.bincount([n for n, _ in blocks], [size for _, size in blocks])
    first = dict(blocks[: np.count_nonzero(plan)])
    assert len(first) == np.count_nonzero(plan) > 10 and all(
        size <= max(10, plan[n] / 12) for n, size in first.items()
    )
    done = np.zeros(len(plan))
    for n, size in blocks[len(first) :]:
        assert done[n] / plan[n] <= np.min((done / np.maximum(plan, 1))[plan > 1000]) + 0.3
        done[n] += size
    assert max(size for _, size in blocks) <= plan.max() / 4 + 1
