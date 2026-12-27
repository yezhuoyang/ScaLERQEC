"""Programs with the methods that choose the faults themselves."""

import pickle
import warnings
from collections import Counter

import numpy as np
import pytest

from scalerqec import NoiseModel, _engine, decoding, logical_error_rate
from scalerqec.feedback import PathSum, dynamic
from scalerqec.feedback.experiment import NONE, ProgramExperiment
from scalerqec.feedback.fast import Counting, Sampler
from scalerqec.feedback.reading import Reading
from scalerqec.inputs import experiment
from scalerqec.rare import importance, ladder, monte_carlo, splitting, stratified
from scalerqec.rare.experiment import Draws
from scalerqec.rare.strata import enumerate_strata
from tests.fair import covers

from .decoded import Likely
from .five import memory
from .programs import program
from .test_exact import flat
from .test_fast import NOISES, exact_law, fit


def given(f, seed, shots=100_000):
    """The ends of shots with given faults. For each kind of faults, some places have a column, and
    the faults at all others happen by chance.
    """
    rng, sampler = np.random.default_rng(seed), Sampler(Reading(f))
    seeds = rng.integers(0, 2**64, shots, np.uint64)
    few = seeds[:5000], np.zeros(5000, np.uint32), NONE, [0]
    passed = sampler.play(_engine.PathRun.given(*few, passed=True)).passed
    most = [int(rng.integers(0, n + 3)) for n in passed.max(axis=0, initial=0)]
    rates = np.repeat([rate for rate, _ in sampler.engine.kinds[: len(most)]], most)
    counts = rng.poisson(rates.sum(), shots)
    events = Draws(rates)(rng, int(counts.sum())) if len(rates) else NONE
    starts = np.append(0, np.cumsum(most)).astype(np.uint64)
    run = sampler.play(_engine.PathRun.given(seeds, counts, events, starts))
    each = Counter(zip(*(x.tolist() for x in run.each)))
    assert each == {(_engine.ENDS.index(how), *end): n for how, *end, n in run.outcomes}
    return run.outcomes


@pytest.mark.parametrize("first", range(0, 40, 10))
def test_random_programs(first, tmp_path):
    """Their paths have different numbers of faults, and some shots are discarded."""
    for seed in range(first, first + 10):
        for f in (program(seed), flat(seed, tmp_path)):
            assert fit(given(f, seed), exact_law(f)) > 1e-5, seed


@pytest.mark.parametrize("noise", NOISES)
def test_strong_noise(noise):
    """Of exclusive faults the first one counts, wherever it comes from."""

    @dynamic
    def f(c):
        c("RX 0\nR 1\n" + noise)
        a, b = c("MX 0\nM 1")
        if a:
            c(noise)
        for k, r in enumerate((a, b, *c("MX 0\nM 1"))):
            c.observable(k, r)

    law = exact_law(f)
    assert min(fit(given(f, seed), law) for seed in range(3)) > 1e-5


def cat(p, then="discard"):
    """A cat state with a check, prepared again until this is 0, and at most four times."""
    flip = f"DEPOLARIZE1({p}) "

    @dynamic(most=4, then=then)
    def f(c):
        bad = True
        while bad:
            c.count("tries")
            c(f"R 0 1 2 3\n{flip} 0 1 2 3\nH 0\n{flip} 0\nCX 0 1 1 2\n{flip} 0 1 2")
            bad = c(f"CX 0 3 2 3\n{flip} 0 2 3\nM({p}) 3")
        a, b, d = c(f"M({p}) 0 1 2")
        c.x(1, when=a ^ b)
        if a ^ d:
            b = c(f"X_ERROR({p}) 1\nM 1")
            c.observable(0, a, b, a ^ b, True)
        else:
            c.observable(0, b, a)

    return f


@pytest.mark.parametrize("then", ["discard", "fail"])
@pytest.mark.parametrize("method", [monte_carlo, stratified, ladder, importance, splitting])
def test_all_methods(method, then):
    p, few = 2e-3, 0.3
    right = {p * s: PathSum(cat(p * s, then)) for s in (1, few)}
    e = ProgramExperiment(cat(p, then))
    assert bool(e.postselect) == (then == "discard")
    assert e.sees.sum() == 0
    options = {"seconds": 20, "scales": (1.0, few), "rel_err": 0.02}
    found = method(e, seed=5, **({"shots": 1_000_000} if method is monte_carlo else options))
    assert abs(found.ler - right[p].ler) < 4.5 * found.std_err
    assert covers(found, right[p].ler)
    if found.kept:
        assert float(found.kept) == pytest.approx(1 - right[p].discarded, abs=2e-3)
    if method is not monte_carlo:  # X_ERROR and DEPOLARIZE1 follow the scale almost exactly
        low = found.at(few)
        assert abs(low.ler - right[p * few].ler) < 4.5 * low.std_err + 0.01 * low.ler


def test_other_strengths():
    """All rates times the same number: DEPOLARIZE1(q) is then DEPOLARIZE1 of another q."""

    def louder(p, scale):
        return 0.75 * (1 - (1 - 4 * p / 3) ** scale)

    @dynamic
    def f(c, q):
        r = c(f"R 0 1\nDEPOLARIZE1({q}) 0 1\nM 0")
        while r:
            r = c(f"X 0\nDEPOLARIZE1({q}) 0\nM 0")
        c.observable(0, c("M 1"))

    counting = Counting(dynamic(lambda c: f(c, 0.1)))
    for scale in (0.3, 1.0, 5.0):
        exact = PathSum(dynamic(lambda c: f(c, louder(0.1, scale))))
        found = counting.run(200_000, 3, scale=scale)
        for number, p in ((found.wrong, exact.wrong), (found.limit, exact.limit)):
            assert abs(number - 2e5 * p) < 4.5 * (2e5 * p) ** 0.5 + 1e-6
    e = ProgramExperiment(dynamic(lambda c: f(c, 0.1)))
    exact = PathSum(dynamic(lambda c: f(c, louder(0.1, 5))))
    failed, kept = e.failures_at(5.0, 100_000, 1)
    assert kept == 100_000 and abs(failed - 1e5 * exact.ler) < 4.5 * (1e5 * exact.ler) ** 0.5


def test_few_faults_are_tried_with_all_results():
    """Then it is certain that no single fault makes the shot fail, whatever the random results are."""
    p = 1e-3
    e = ProgramExperiment(memory(1), NoiseModel(p))
    assert e.sets and 0 < e.coins <= 6
    f, sets, _ = enumerate_strata(e, 1e6)
    assert f.tolist() == [0, 0] and sets == [0, 0]
    exact = PathSum(memory(1), NoiseModel(p)).ler
    answer = stratified(e, seed=1, rel_err=0.02, seconds=20)
    assert abs(answer.ler - exact) < 4.5 * answer.std_err
    assert not answer.warnings  # as that failures with fewer faults may be missing


def test_the_only_fault_that_matters():
    """One that matters for one of four random results is found."""

    @dynamic
    def f(c):
        c("R 9\nX_ERROR(0.001) 8 8 8 8")
        if c("RX 0\nM 0") and c("RX 0\nM 0"):
            c("X_ERROR(0.00001) 9")
        c.observable(0, c("M 9"))

    e = ProgramExperiment(f)
    assert (e.coins, e.sets, len(e.worlds(4)[0]), e.worlds(3)) == (2, True, 4, None)
    f, sets, _ = enumerate_strata(e, 1e5)
    # the share of its rate times the chance of its results; 9 is not flipped by two of them
    assert f[1] == pytest.approx(0.25 * e.rates.min() / e.rates.sum(), rel=1e-9)
    assert sets[:2] == [0, 1]


def test_more_coins_than_expected():
    """The methods then stop to believe that they have seen all results."""

    @dynamic
    def f(c):
        c("R 1\nX_ERROR(0.0001) 1 1")
        if c("M 1"):
            c("RX 0 2\nM 0 2")
        c.observable(0, c("R 3\nX_ERROR(0.0001) 3\nM 3"))

    e = ProgramExperiment(f)
    assert e.sets and e.coins == 2
    e.coins = 0
    exact, sets, _ = enumerate_strata(e, 1e5)
    assert not e.sets
    assert exact.tolist() == [0] and sets == [0]


def test_random_lengths():
    """A path that has no longest length: with two results 1 in a row the preparation is done."""

    @dynamic(most=60)
    def f(c):
        c("R 1")
        while not (c("RX 0\nM 0") and c("RX 0\nM 0")):
            c("X_ERROR(0.0001) 1")
        c.observable(0, c("M 1"))

    e = ProgramExperiment(f)
    # there is noise in the turn n if the n turns until then have failed, each with the chance 3/4
    turns = 0.75 ** np.arange(1, 61)
    places, clean = e._passed(1 << 14, 5, 1.0)
    assert abs(places.mean() - turns.sum()) < 4.5 * 12**0.5 / 128 and clean.mean() > 0.99
    # twice as many places as on the longest of 2^16 paths, and about 49 of them have 25 turns or more
    assert not e.sets and 50 <= len(e.rates) <= 120
    seeds, weights = e.worlds(100)
    assert len(seeds) == 1 and weights == [1]
    answer = ladder(e, seconds=5)
    assert abs(answer.ler - PathSum(f).ler) < 4.5 * answer.std_err
    e.starts = np.array([0, 5], np.uint64)  # as if nearly all paths were short
    e.rates, e.total_rate = e.rates[:5], float(e.rates[:5].sum())
    e._draws = Draws(e.rates)
    failed, kept = drawn_failures(e, 200_000)
    assert abs(failed / kept - PathSum(f).ler) < 4.5 * (PathSum(f).ler / kept) ** 0.5


def drawn_failures(e, shots):
    """Shots whose faults are drawn as the methods do it."""
    rng = np.random.default_rng(7)
    counts = rng.poisson(e.total_rate, shots)
    seeds = rng.integers(0, 2**64, shots, np.uint64)
    return int(e.fails(e.draw(rng, int(counts.sum())), counts, seeds).sum()), shots


def test_loud_paths_are_longer(monkeypatch):
    """The answer says it if many faults have no column."""

    @dynamic
    def f(c):
        r = c("R 0\nX_ERROR(0.0001) 0\nM 0")
        c.observable(0, r)
        if r:
            c.observable(0, *c("R 1\n" + "X_ERROR(0.0001) 1\nMR 1\n" * 50))

    assert not ProgramExperiment(f).unscaled
    passed = ProgramExperiment._passed

    def as_if_all_were_short(self, shots, seed, scale):
        found, clean = passed(self, shots, seed, scale)
        return np.minimum(found, 1) if seed < 2 else found, clean

    monkeypatch.setattr(ProgramExperiment, "_passed", as_if_all_were_short)
    e = ProgramExperiment(f)
    assert len(e.rates) == 1 and "some faults, about" in e.unscaled
    answer = logical_error_rate(e, method="stratified", seconds=60, rel_err=0.1, scales=(1, 0.5))
    assert "as likely as at scale 1" in str(answer.at(0.5))


@pytest.mark.parametrize(("method", "limit"), [(ladder, "PIECES"), (importance, "PLAYED")])
def test_few_shots_tell_how_many_faults_there_are(method, limit, monkeypatch):
    """If there are very many places or faults, fewer shots look for the longest path. The result stays
    right.
    """
    exact = PathSum(cat(0.002)).ler
    monkeypatch.setattr(f"scalerqec.feedback.experiment.{limit}", 1)
    passed, shots = ProgramExperiment._passed, []

    def counted(self, number, *rest):
        shots.append(number)
        return passed(self, number, *rest)

    monkeypatch.setattr(ProgramExperiment, "_passed", counted)
    e = ProgramExperiment(cat(0.002))
    assert sum(shots) < 1000
    found = method(e, seconds=5, seed=2)
    assert abs(found.ler - exact) < 4.5 * found.std_err


def lookup(c, decoder=None):
    """The bit flip code: two rounds of checks, and a decoder at the end."""
    c("R 0 1 2")
    for _ in range(2):
        c.syndrome(*c("X_ERROR(0.02) 0 1 2\nR 3 4\nCX 0 3 1 3 1 4 2 4\nM(0.01) 3 4"))
    a, b, d = c("M 0 1 2")
    c.syndrome(a ^ b, b ^ d)
    if a ^ b:
        c("I 0")
    c.observable(0, a)


def test_a_decoder_for_each_path():
    f = dynamic(lookup)
    exact = PathSum(f).ler
    e = ProgramExperiment(f)
    assert e.slow_to_keep and e.sees.sum() == 6
    answer = stratified(e, seconds=10, rel_err=0.02)
    assert abs(answer.ler - exact) < 4.5 * answer.std_err
    answer = logical_error_rate(f, seconds=10, method="stratified")
    assert covers(answer, exact)
    assert "PyMatching" in answer.decoder
    assert answer.decoder_reason.startswith("a decoder of its own for each of 2 paths, with 6")
    assert "a decoder of its own for each of 2 paths" in str(answer)


def test_the_front_door():
    f = memory(1)
    exact = PathSum(f, NoiseModel(1e-4)).ler
    known = logical_error_rate(f, noise=NoiseModel(1e-4), method="exact", seconds=60)
    assert known.ler == known.high == exact and known.method == "exact"
    assert known.details["program"]["counts"]["repeated"] > 0
    answer = logical_error_rate(f, noise=NoiseModel(1e-4), seconds=5, scales=(1, 0.5))
    assert covers(answer, exact)
    assert (answer.decoder, answer.decoder_reason) == ("none", "the program corrects itself")
    assert "decoder: none (the program corrects itself)" in str(answer)
    assert answer.noise == "NoiseModel, p = 0.0001"
    again = logical_error_rate(f, 1e-2, seconds=5, workers=2, method="monte_carlo")
    assert "INSTEAD" not in again.noise and again.method == "monte_carlo"
    assert again.details["program"]["ends"]["wrong"] > 0.01
    assert again.details["program"]["counts"]["repeated"] > 0
    noisy = dynamic(lambda c: c.observable(0, c("R 0\nX_ERROR(0.1) 0\nM 0")))
    assert logical_error_rate(noisy, seconds=5).noise == "the noise in the program"
    said = logical_error_rate(noisy, 0.01, seconds=5).noise
    assert said == "SIDNoiseModel, p = 0.01, INSTEAD of the noise in the program"
    e = experiment(f, noise=NoiseModel(1e-2))
    assert isinstance(e, ProgramExperiment) and experiment(e) is e


def test_exact_answers():
    @dynamic
    def f(c, size, then="fail"):
        bits = c("RX " + " ".join(map(str, range(size))) + "\nM " + " ".join(map(str, range(size))))
        for q, bit in enumerate(bits):
            c.x(q, when=bit)
        if c(f"X_ERROR(0.0001) 0\nM {' '.join(map(str, range(size)))}")[0]:
            getattr(c, then)()
        c.observable(0, bits[0], c("M 0"), *bits[:1])

    small, large, none = (dynamic(lambda c, a=a: f(c, *a)) for a in ((3,), (40,), (3, "discard")))
    answer = logical_error_rate(small)
    assert answer.method == "exact" and answer.ler == pytest.approx(1e-4, rel=1e-12)
    assert "there is no statistical error" in answer.reason and answer.kept == 1
    assert logical_error_rate(large, seconds=5).method != "exact"
    with pytest.raises(ValueError, match="the exact sum is for small programs"):
        logical_error_rate(large, method="exact")
    with pytest.raises(ValueError, match="the exact sum needs about"):
        PathSum(small, seconds=0)
    answer = logical_error_rate(none)
    assert answer.ler == 0 and answer.kept == pytest.approx(1 - 1e-4)

    @dynamic
    def never(c):
        c.observable(0, c("R 0\nX_ERROR(0.1) 0\nM 0"))
        c.discard()

    with pytest.raises(ValueError, match="every shot is discarded"):
        logical_error_rate(never)


def test_decoders_of_the_user():
    """Nobody knows whether they guess, so there is no exact answer if nobody asks for it."""
    f = dynamic(lookup)
    assert logical_error_rate(f, seconds=100).method == "exact"
    answer = logical_error_rate(f, decoder=Likely, seconds=5)
    assert answer.method != "exact" and "Likely" in answer.decoder
    asked = logical_error_rate(f, decoder=Likely, method="exact", seconds=60)
    assert asked.ler == pytest.approx(PathSum(f, None, Likely).ler, rel=1e-12)


def test_texts(tmp_path):
    text = "R 0\nX_ERROR(0.1) 0\nM 0\nIF rec[-1] {\nX 0\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    assert logical_error_rate(text, seconds=5).ler == 0
    path = tmp_path / "corrected.stim"
    path.write_text(text.replace("X 0\n}", "X 0\nX_ERROR(0.25) 0\n}"))
    assert logical_error_rate(path, seconds=5).ler == pytest.approx(0.025, rel=0.2)
    assert logical_error_rate(str(path), 0.0001, seconds=5).ler < 1e-3
    named = (
        "R 0\nX_ERROR(0.1) 0\na = M 0\nb = CALL off a\nCX b 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    off = {"off": lambda rows: rows[:, 0]}
    assert logical_error_rate(named, functions=off, seconds=5).ler == 0
    with pytest.raises(TypeError, match="unknown option 'function'"):
        logical_error_rate(named, function=off)


def test_what_is_refused():
    f = dynamic(lambda c: c.observable(0, c("R 0\nM 0")))
    with pytest.raises(ValueError, match="the program contains no noise: give p"):
        logical_error_rate(f)
    with pytest.raises(ValueError, match="says itself which shots do not count, with c.discard"):
        logical_error_rate(f, 0.01, postselect=[0])
    with pytest.raises(TypeError, match="unknown option 'most'"):
        logical_error_rate(f, 0.01, most=3)
    with pytest.raises(ValueError, match="either p or noise"):
        logical_error_rate(f, 0.01, noise=NoiseModel(0.1))
    e = ProgramExperiment(f, NoiseModel(0.01))
    with pytest.raises(ValueError, match="pass one seed per shot"):
        e.fails(NONE, np.zeros(3, np.uint32))
    with pytest.raises(TypeError, match="stays in its process"):
        pickle.dumps(e)
    assert e.keeps_quiet
    for method, message in {
        "min_weight": "no smallest failing set",
        "ansatz": "no S-curve",
        "sectors": "circuits with T gates",
    }.items():
        with pytest.raises(ValueError, match=message):
            logical_error_rate(f, 0.01, method=method, check=False, seconds=5)


def test_noise_that_changes_nothing():
    f = dynamic(lambda c: c.observable(0, c("Z_ERROR(0.1) 0\nM 0")))
    assert logical_error_rate(f).ler == 0


def test_loops_without_end():
    @dynamic(most=5)
    def f(c):
        c("R 0 1\nX_ERROR(0.01) 0\nX_ERROR(0.001) 1")
        while c("M 0"):
            pass
        c.observable(0, c("M 1"))

    answer = logical_error_rate(f, seconds=5, method="monte_carlo")
    assert answer.ler == pytest.approx(0.011, rel=0.3)
    assert any(
        "failing shots that were looked at ended because a loop" in w for w in answer.warnings
    )
    assert answer.details["program"]["ends"]["limit"] > 0


def test_a_decoder_that_is_asked_on_a_rare_path():
    """It comes into the program when the methods are already at work."""

    @dynamic
    def f(c):
        c("R 0 1 2")
        a, b = c("X_ERROR(0.02) 0 1 2\nM 0 1")
        c.syndrome(a ^ b)
        if a & b:
            c.x(2, when=c.decode(c("M 2")))
        c.observable(0, c("M 2"))

    exact = PathSum(f).ler
    e = ProgramExperiment(f)
    assert e.counting.inside  # the loud shots have found it
    e.counting = Counting(f)
    for kind in e.kinds:
        e.counting.sampler.engine.kind(*kind)
    failed, _ = drawn_failures(e, 100_000)
    assert e.counting.inside
    assert abs(failed - 1e5 * exact) < 4.5 * (1e5 * exact) ** 0.5


class Guesses:
    """Decides by chance."""

    def __init__(self, model):
        self.rng, self.size = np.random.default_rng(0), model.num_observables

    def decode_batch(self, shots):
        return self.rng.random((len(shots), self.size)) < 0.5


def test_decoders_that_guess():
    f = dynamic(lookup)
    with pytest.raises(decoding.Guesses):
        stratified(ProgramExperiment(f, None, Guesses), seconds=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        answer = logical_error_rate(f, decoder=Guesses, seconds=5)
    assert answer.method == "monte_carlo" and 0.05 < answer.ler < 0.5
