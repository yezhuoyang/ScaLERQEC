"""Ordinary sampling, and stopping at a number of failures without a bias."""

import itertools
import sys
import time

import numpy as np
import pytest

from scalerqec.rare import Exact, Experiment, cross_check, monte_carlo
from scalerqec.rare.cross_check import METHODS
from tests.fair import covers

from .small import Quiet, repetition

CIRCUIT = repetition(3, 2, 2e-2)


def test_stopping_at_the_kth_failure_is_unbiased():
    """Failures / shots would be 11 % too high here."""
    experiment = Experiment(CIRCUIT)
    exact, runs = Exact(experiment).ler(), 400
    results = [monte_carlo(experiment, failures=10, seed=seed) for seed in range(runs)]
    ratio = np.array([r.ler for r in results]) / exact
    assert abs(ratio.mean() - 1) < 3.5 * ratio.std() / np.sqrt(runs) < 0.07
    assert 0.92 < np.mean([r.low <= exact <= r.high for r in results]) < 0.99
    assert all(r.ler == 9 / (r.details["stopped_at"] - 1) for r in results)


def test_the_details_say_what_the_result_rests_on():
    """The other shots of the last batch do not count."""
    result = monte_carlo(Experiment(CIRCUIT), failures=10, seed=3)
    d = result.details
    assert d["stopped_after"] == 10 < d["failures"] and d["stopped_at"] < result.shots
    assert result.ler == (d["stopped_after"] - 1) / (d["stopped_at"] - 1)
    assert "stopped_after" not in monte_carlo(Experiment(CIRCUIT), shots=1000).details


def test_an_endless_time_is_no_limit():
    experiment = Experiment(CIRCUIT)
    endless, none = (
        monte_carlo(experiment, shots=10_000, seconds=seconds, seed=1) for seconds in (np.inf, None)
    )
    assert endless.shots == 10_000 and endless.ler == none.ler


@pytest.mark.parametrize("method", [monte_carlo, *METHODS.values(), cross_check])
@pytest.mark.parametrize("seed", [-1, 2.5])
def test_seeds_that_no_generator_takes(method, seed):
    with pytest.raises(
        ValueError, match=f"seed must be an integer that is not negative, not {seed}"
    ):
        method(Experiment(CIRCUIT), seconds=1, seed=seed)


@pytest.mark.parametrize("workers", [0, -1, 1.5])
def test_an_experiment_needs_a_process(workers):
    with pytest.raises(ValueError, match="workers must be a number of processes, at least 1"):
        Experiment(CIRCUIT, workers=workers)


def test_fixed_number_of_shots():
    experiment = Experiment(CIRCUIT)
    result, exact = monte_carlo(experiment, shots=200_000, seed=5), Exact(experiment).ler()
    assert result.shots == result.details["kept"] == 200_000
    assert result.ler == result.details["failures"] / 200_000
    assert abs(result.ler - exact) < 4 * result.std_err


@pytest.mark.parametrize("budget", [{"shots": 1_000_000}, {"failures": 2000}, {"seconds": 0.3}])
def test_no_shot_is_used_twice(budget, monkeypatch):
    module, used = sys.modules["scalerqec.rare.monte_carlo"], []
    batch = module._batch

    def recorded(experiment, shots, seed, first):
        used.append((first, first + shots))
        return batch(experiment, shots, seed, first)

    monkeypatch.setattr(module, "_batch", recorded)
    experiment = Experiment(CIRCUIT)
    result = monte_carlo(experiment, **budget)
    used.sort()
    assert len(used) > 3 and all(end <= start for (_, end), (start, _) in itertools.pairwise(used))
    assert all(start % experiment.chunk_shots == 0 for start, _ in used)
    assert sum(end - start for start, end in used) >= result.shots >= budget.get("shots", 0)


def test_circuit_without_noise():
    result = monte_carlo(Experiment(CIRCUIT.without_noise(), Quiet()), shots=10_000)
    assert (result.ler, result.low) == (0, 0) and result.high == pytest.approx(
        3.69 / 10_000, rel=0.01
    )
    assert "probably below `high`" in result.warnings[0]


@pytest.mark.parametrize(
    "each, call, first, draw, seconds, least",
    [
        (1e-3, 0, 0, 0, 0.6, 600),
        (5, 0, 0, 0, 30, 6),
        (2e-5, 0.5, 0, 0, 30, 700_000),
        (1e-4, 0, 5, 0, 20, 140_000),
        (0, 0, 0, 0.01, 30, 800),
    ],
)
def test_a_slow_decoder_keeps_the_time_limit_and_gets_enough_work(
    each, call, first, draw, seconds, least, monkeypatch
):
    """It needs so many seconds for each syndrome, for a call, because it writes files, or for the
    first call, because it is compiled then. Or it takes long to draw a shot, as with many T gates.
    The clock goes by that alone, so the load of the machine does not matter.
    """
    now, calls, rows = 0.0, 0, Experiment._nonzero_rows

    def drawn(self, shots, *given):
        nonlocal now
        now += draw * shots
        return rows(self, shots, *given)

    class Slow(Quiet):
        def decode_batch(self, det):
            nonlocal now, calls
            now, calls = now + each * len(det) + call + (first if calls == 0 else 0), calls + 1
            return super().decode_batch(det)

    monkeypatch.setattr(time, "perf_counter", lambda: now)
    monkeypatch.setattr(Experiment, "_nonzero_rows", drawn)
    experiment = Experiment(CIRCUIT, Slow())
    experiment.decoder._memory = None
    now, calls = 0.0, 0
    result = monte_carlo(experiment, seconds=seconds)
    assert seconds <= now < 1.05 * seconds + 1.5 * each + 2 * call and least <= result.decodes
    assert covers(result, Exact(experiment).ler())


@pytest.mark.parametrize("seconds, first", [(0.5, 0.0), (5.0, 0.0), (5.0, 2.0)])
def test_the_speed_is_not_that_of_a_few_shots(seconds, first, monkeypatch):
    """Near the end of the time the batches get smaller.

    They say little about how long a million shots take: every call costs 10 ms here, and a shot 0.1
    ms. And some decoders need a while for their `first` call.
    """
    now, begin, failures = 0.0, first, Experiment.failures

    def counted(self, shots, *given):
        nonlocal now, begin
        now, begin = now + begin + 0.01 + 1e-4 * shots, 0.0
        return failures(self, shots, *given)

    monkeypatch.setattr(time, "perf_counter", lambda: now)
    monkeypatch.setattr(Experiment, "failures", counted)
    result = monte_carlo(Experiment(CIRCUIT), seconds=seconds)
    assert 0.95 * result.shots / (result.seconds - first) < result.details["speed"] < 1e4


def test_every_shot_fails():
    """The next one need not."""
    result = monte_carlo(
        Experiment("X_ERROR(0.99) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", Quiet()),
        failures=3,
        seed=1,
    )
    assert (
        result.details["stopped_at"] == 3
        and covers(result, 0.99)
        and result.high == 1
        and result.std_err > 0
    )


def test_too_few_failures_are_refused():
    with pytest.raises(ValueError, match="3 or more failures"):
        monte_carlo(Experiment(CIRCUIT), failures=2)
