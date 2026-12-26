"""Shots with prescribed faults, ordinary shots, worker processes."""

import gc
import pickle
import weakref
from itertools import chain, repeat

import numpy as np
import pytest

from scalerqec.decoding import Decoder
from scalerqec.rare import (
    Experiment,
    ansatz,
    cross_check,
    exact,
    importance,
    ladder,
    min_weight,
    monte_carlo,
    splitting,
    stratified,
)
from scalerqec.rare.experiment import Draws

from .small import Lookup, Quiet, RandomCase, SlowTeam, burst, repetition, spectrum, surface


def test_draws_follow_the_rates():
    """Every rare-event method gets its faults from here.

    One of rate 0 never happens, neighbours are independent, and any shape can be asked for.
    """
    rates, rng = np.array([0.0, 3e-3, 1e-3, 0.0, 2e-6, 6e-3]), np.random.default_rng(1)
    draws, p = Draws(rates), rates / rates.sum()
    x = draws(rng, (1000, 2003))
    pairs = np.bincount((6 * x[:, :-1] + x[:, 1:]).ravel(), minlength=36).reshape(6, 6)
    assert x.dtype == np.uint32 and (pairs[:, p == 0] == 0).all() and (pairs[p == 0] == 0).all()
    for found, share in ((np.bincount(x.ravel(), minlength=6), p), (pairs, np.outer(p, p))):
        mean = found.sum() * share
        assert (np.abs(found - mean) <= 5 * np.sqrt(mean) + 3).all()
    assert [draws(rng, size).shape for size in (5, 64, 65, 0, (3, 7), (0, 4))] == [
        (5,),
        (64,),
        (65,),
        (0,),
        (3, 7),
        (0, 4),
    ]
    again = [Draws(rates)(np.random.default_rng(seed), 100) for seed in (1, 1, 2)]
    assert (again[0] == again[1]).all() and (again[0] != again[2]).any()


def test_shots_with_given_faults_and_ordinary_shots_follow_the_exact_law():
    rng, shots, z = np.random.default_rng(3), 20_000, []
    for seed in range(300, 400):
        case = RandomCase(
            seed, coins=seed % 2 == 0, postselect=seed % 3 == 0, conditions=seed % 5 < 2
        )
        experiment = Experiment(case.circuit, case.decoder, postselect=case.postselect)
        if len(experiment.rates) > 7:
            continue
        failed = experiment.fails(
            experiment.draw(rng, 3 * shots),
            np.full(shots, 3),
            rng.integers(0, 2**64, shots, np.uint64),
        )
        kept, fails = (case.law()[which].sum() for which in case.outcomes())
        failures, survivors = experiment.failures(shots, seed)
        for count, probability in (
            (failed.sum(), spectrum(case, experiment.table, 3)[3]),
            (failures, fails),
            (survivors, kept),
        ):
            if 1e-9 < probability < 1 - 1e-9:
                z.append(
                    (count / shots - probability) / np.sqrt(probability * (1 - probability) / shots)
                )
            else:
                assert count == round(probability) * shots
    assert len(z) > 150 and np.abs(z).max() < 4.5 and 0.8 < np.std(z) < 1.2


def test_a_shot_fails_if_the_decoder_is_wrong_and_the_shot_is_kept():
    rng, shots, discarded, counts = np.random.default_rng(4), 2000, 0, np.full(2000, 3)
    for seed in range(300, 340):
        case = RandomCase(seed, coins=seed % 2 == 0, postselect=True, conditions=seed % 3 == 0)
        experiment = Experiment(case.circuit, case.decoder, postselect=case.postselect)
        shot = experiment.draw(rng, 3 * shots), counts, rng.integers(0, 2**64, shots, np.uint64)
        wrong, alarms = experiment.judge(*shot)
        np.testing.assert_array_equal(wrong & (alarms == 0), experiment.fails(*shot))
        np.testing.assert_array_equal(
            alarms,
            sum(
                ~Experiment(case.circuit, case.decoder, postselect=(d,)).accepts(*shot)
                for d in case.postselect
            )
            + 0 * counts,
        )
        others = tuple(x for x in case.postselect if isinstance(x, str))
        np.testing.assert_array_equal(
            wrong,
            Experiment(case.circuit, case.decoder).judge(*shot)[0]
            if not others
            else _wrong_without(case, others, shot),
        )
        discarded += np.count_nonzero(wrong & (alarms > 0))
    assert discarded > 5000


def _wrong_without(case, names, shot):
    """Whether the decoder is wrong about an observable that is not named, from a circuit that has
    only this one.
    """
    (left,) = {0, 1} - {int(name[1:]) for name in names}
    text = [
        line.replace(f"({left})", "(0)")
        for line in str(case.circuit).split("\n")
        if f"INCLUDE({1 - left})" not in line
    ]
    decoder = Lookup(case.detectors, 1, 0)
    decoder.answer = case.decoder.answer[:, [left]]
    alone, whole = Experiment("\n".join(text), decoder), Experiment(case.circuit, case.decoder)
    det, obs = whole._split(whole._render(*shot))
    return alone.decoder.failures(det, obs >> left & 1)


def test_logical_outcomes_that_discard_a_shot():
    """Three bits with two parity checks each, the first two of them known beforehand: only a wrong
    third one counts, and only if the others are right.
    """
    text = (
        "R 0 1 2\nX_ERROR(0.1) 0\nX_ERROR(0.2) 1\nE(0.3) X1 X2\nX_ERROR(0.05) 2\nM 0 1 2\nDETECTOR "
        "rec[-3]\n" + "".join(f"OBSERVABLE_INCLUDE({i}) rec[{i - 3}]\n" for i in range(3))
    )
    kept, fails = 0, 0
    for a, b, c, d in np.ndindex(2, 2, 2, 2):
        chance = np.prod([p if x else 1 - p for x, p in ((a, 0.1), (b, 0.2), (c, 0.3), (d, 0.05))])
        # the decoder sees the first bit and corrects it
        kept, fails = kept + chance * (b == c), fails + chance * (b == c) * (c != d)
    for experiment in (
        Experiment(text, "bposd", postselect=("L0", "L1")),
        Experiment(text, "bposd", postselect=["L1"]),
    ):
        assert exact(experiment).ler == pytest.approx(fails / kept) and exact(experiment).at(
            1
        ).ler == pytest.approx(fails / kept)
        failures, survivors = experiment.failures(1 << 17, 1)
        assert survivors / 2**17 == pytest.approx(
            kept, abs=0.01
        ) and failures / survivors == pytest.approx(fails / kept, abs=0.01)
        assert pickle.loads(pickle.dumps(experiment)).failures(1 << 17, 1) == (failures, survivors)
    for wrong, sentence in (
        (("L3",), "an observable"),
        (("D0",), "an observable"),
        (("L0", "L1", "L2"), "none is left"),
        ((1,), "a detector"),
    ):
        with pytest.raises(ValueError, match=sentence):
            Experiment(text, "bposd", postselect=wrong)


def test_a_decoder_may_refuse_shots_that_are_discarded():
    """Matching refuses detection events that no error of its model explains.

    Such shots count as failures, one by one.
    """

    class Picky(Quiet):
        def decode_batch(self, det):
            if (det[:, 0] & det[:, 1]).any():
                raise ValueError("impossible syndrome")
            return super().decode_batch(det)

    text = (
        "R 0 1 2\nX_ERROR(0.2) 0 1 2\nM 0 1 2\nDETECTOR rec[-3]\nDETECTOR "
        "rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    experiment, rng, shots = (
        Experiment(text, Picky(), postselect=(0,)),
        np.random.default_rng(5),
        3000,
    )
    events = experiment.draw(rng, 3 * shots)
    # which of the three bits are flipped
    odd = [(events == column).reshape(shots, 3).sum(axis=1) % 2 == 1 for column in range(3)]
    order = [
        next(c for c in range(3) if experiment.table.bits[experiment.table.start[c]] == bit)
        for bit in range(3)
    ]
    first, second, output = (odd[c] for c in order)
    wrong, alarms = experiment.judge(events, np.full(shots, 3))
    np.testing.assert_array_equal(alarms, first)
    np.testing.assert_array_equal(wrong, output | first & second)
    assert 100 < np.count_nonzero(first & second) < 1500
    with pytest.raises(ValueError, match="impossible syndrome"):  # it may not refuse what is kept
        Experiment(text, Picky()).fails(events, np.full(shots, 3))


def test_random_detectors_need_a_seed():
    case = RandomCase(0, coins=True)
    experiment = Experiment(case.circuit, case.decoder)
    assert experiment.seeded
    events, counts = experiment.draw(np.random.default_rng(1), 1000), np.ones(1000, int)
    with pytest.raises(ValueError, match="pass one seed per shot"):
        experiment.fails(events, counts)
    seeds = np.arange(1000, dtype=np.uint64)
    np.testing.assert_array_equal(
        experiment.fails(events, counts, seeds), experiment.fails(events, counts, seeds)
    )


def test_every_outcome_of_the_coins_has_one_seed():
    for coins in (1, 5, 12):
        every = " ".join(map(str, range(coins)))
        checks = "".join(f"DETECTOR rec[{-i}]\n" for i in range(1, coins + 1))
        experiment = Experiment(
            f"R {every}\nX_ERROR(0.5) {every}\nM {every}\n{checks}OBSERVABLE_INCLUDE(0) rec[-1]",
            Quiet(),
        )
        seeds, chances = experiment.worlds(4096)
        rows = experiment._render(np.zeros(0, np.uint32), np.zeros(len(seeds), np.uint32), seeds)
        assert (
            len(seeds) == len(np.unique(rows, axis=0)) == 2**coins and (chances == 0.5**coins).all()
        )
    assert experiment.worlds(4095) is None
    # as with leakage, where a seed decides more than coins: a coin makes even f(0) a random matter
    experiment.cancels = False
    assert experiment.worlds(4096) is None


@pytest.mark.parametrize("decoder", ["pymatching", "bposd"])
def test_an_error_that_is_certain(decoder):
    """A shot in which nothing fires is impossible here, and nothing explains it: PyMatching refuses
    it. So the decoder must not be asked about it.
    """
    circuit = (
        "X_ERROR(1) 0\nE(0.1) X0 X1\nX_ERROR(0.01) 1\nM 0 1\nDETECTOR rec[-2]\nDETECTOR "
        "rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    experiment = Experiment(circuit, decoder)
    assert (
        monte_carlo(experiment, shots=10_000).ler == exact(experiment).ler == 0
        and stratified(experiment, shots=2_000).ler == 0
    )


def test_results_do_not_depend_on_the_number_of_workers():
    # with a rare fault, which gets shots of its own
    circuit = burst(surface(3, 3, 5e-3), 1e-5, (1, 8, 15))
    methods = {
        monte_carlo: {"failures": 1000},
        stratified: {"shots": 30_000},
        ladder: {"shots": 30_000},
        splitting: {"shots": 1},
        importance: {"shots": 30_000},
        min_weight: {"shots": 10_000},
    }
    alone = Experiment(circuit)
    with Experiment(circuit, workers=2) as team:
        for method, budget in methods.items():
            one, two = method(alone, seed=4, **budget), method(team, seed=4, **budget)
            assert (one.ler, one.low, one.high, one.shots, one.decodes) == (
                two.ler,
                two.low,
                two.high,
                two.shots,
                two.decodes,
            ), method.__name__


def test_a_run_with_few_islands_does_not_depend_on_the_number_of_workers(monkeypatch):
    """The ladder has one job for several islands, and must not divide sixteen of them in another
    way because there are more processes.
    """
    one, two = (
        ladder(
            SlowTeam(monkeypatch, repetition(25, 1, 1e-2), workers).experiment, shots=30_000, seed=4
        )
        for workers in (1, 4)
    )
    assert one.details["islands"] < 30 and (one.ler, one.low, one.high, one.shots) == (
        two.ler,
        two.low,
        two.high,
        two.shots,
    )


@pytest.mark.parametrize("workers", [1, 4])
def test_no_job_is_begun_too_late(workers, monkeypatch):
    """Of the last job, at least half has to be done before the deadline, but some jobs are done in
    any case. A job that is not done is not drawn.
    """
    computer, drawn = SlowTeam(monkeypatch, repetition(3, 1, 1e-2), workers), []

    def work(experiment, seconds):
        computer.now += seconds
        return seconds

    def jobs():
        for seconds in repeat(1.0):
            drawn.append(seconds)
            yield (seconds,)

    for limit, least, rounds in (
        (9.4, 1, 9),
        (9.6, 1, 10),
        (9.4, 60, 60 / workers),
        (-1.0, 6, 6 / workers),
    ):
        computer.now, computer.free = np.ceil(computer.now), []
        begun, before = computer.now, len(drawn)
        results = list(computer.experiment.map(work, jobs(), begun + limit, least))
        # Several processes are taken to have done half of their work, but here they have just begun
        # all at the same time.
        assert (
            len(drawn) - before == len(results)
            and abs(len(results) - workers * rounds) <= (workers > 1) * workers / 2
        )
        assert np.ceil(rounds) <= computer.now - begun <= max(10, np.ceil(rounds))
    assert (
        list(computer.experiment.map(work, []))
        == list(computer.experiment.map(work, [], computer.now - 1))
        == []
    )


@pytest.mark.parametrize("workers", [1, 4])
def test_short_jobs_do_not_hide_how_long_the_others_take(workers, monkeypatch):
    """Many methods begin with a few shots for every number of faults.

    The next job is not as short as those are on average.
    """
    computer = SlowTeam(monkeypatch, repetition(3, 1, 1e-2), workers)

    def work(experiment, seconds):
        computer.now += seconds

    jobs = chain([(0.01,)] * 20 * workers, repeat((4.0,)))
    done = sum(1 for _ in computer.experiment.map(work, jobs, computer.now + 9.0))
    assert 22 * workers <= done <= 22 * workers + (workers > 1) * workers / 2  # see above


@pytest.mark.parametrize(
    "method", [ansatz, importance, min_weight, monte_carlo, splitting, stratified]
)
@pytest.mark.parametrize(
    "circuit", [surface(5, 5, 2e-3), burst(surface(5, 5, 2e-3), 1e-5, (1, 12, 23))]
)
def test_all_processes_end_in_time(method, circuit, monkeypatch):
    """There are always two jobs for each of them, begun or waiting.

    These used to take up to 65 % more time than there was. (The jobs of `splitting` are long.)
    """
    # which nobody reaches in this time
    precise = {} if method in (ansatz, monte_carlo) else {"rel_err": 1e-5}
    for limit, options in ((20, {}), (60, {}), (20, precise)):
        result, used = SlowTeam(monkeypatch, circuit, 4).seconds(method, seconds=limit, **options)
        assert (
            0.8 if options or method is splitting else 0.9
        ) * limit < used < 1.1 * limit and result.ler > 0


def test_copy_in_another_process():
    experiment = Experiment(repetition(3, 2, 1e-2), postselect=(1,))
    assert pickle.loads(pickle.dumps(experiment)).failures(100_000, 7) == experiment.failures(
        100_000, 7
    )


@pytest.mark.parametrize(
    "circuit", [surface(3, 2, 1e-3), burst(surface(3, 2, 1e-3), 1e-8, range(2, 9))]
)
def test_an_experiment_that_nobody_needs_gives_its_memory_back(circuit):
    """The tables of large codes take up to 1.5 GB.

    An experiment contained itself, and its parts with rare faults contained it. So it stayed until
    Python looked for such circles, and the next large code found no memory.
    """
    experiment = Experiment(circuit)
    seen = weakref.ref(experiment)
    gc.disable()
    try:
        assert ladder(experiment, seconds=0.5).ler > 0
        del experiment
        assert seen() is None
    finally:
        gc.enable()


def test_a_closed_experiment_keeps_no_tables_and_still_works():
    with Experiment(surface(3, 2, 1e-3)) as experiment:
        assert min_weight(experiment, seconds=0.2).ler > 0 and vars(experiment).keys() >= {
            "_chains",
            "_kinds",
        }
    assert (
        vars(experiment).keys().isdisjoint({"_chains", "_kinds", "_parts"})
        and min_weight(experiment, seconds=0.2).ler > 0
    )


def test_what_an_experiment_refuses():
    circuit = repetition(3, 2, 1e-2)
    with pytest.raises(ValueError, match="no observable"):
        Experiment(str(circuit).replace("OBSERVABLE_INCLUDE(0) rec[-1]", ""))
    with pytest.raises(ValueError, match="postselect names a detector that does not exist"):
        Experiment(circuit, postselect=(circuit.num_detectors,))
    with pytest.raises(ValueError, match="other detectors or observables"):
        Experiment(circuit, Decoder(repetition(5, 2, 1e-2)))


@pytest.mark.parametrize(
    "method",
    [ansatz, cross_check, importance, ladder, min_weight, monte_carlo, splitting, stratified],
)
def test_arguments_that_make_no_sense(method):
    """A time that is not a number is never over, and no factor makes a scale of 0 larger, so some
    methods did not come back.
    """
    wrong = [{"seconds": x} for x in (0, -1, np.nan)]
    wrong += [{"shots": x} for x in (0, -5)] if method is not cross_check else []
    wrong += (
        [{"scales": x} for x in ((), (-1,), (0.0,), (1, 0), (1, np.nan), (np.inf,))]
        if method is not monte_carlo
        else []
    )
    for options in wrong:
        with pytest.raises(ValueError, match="must be positive"):
            method(Experiment(repetition(3, 1, 1e-2)), **options)
