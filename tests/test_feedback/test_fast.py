"""The fast engine against the exact sum."""

import warnings
from collections import Counter

import numpy as np
import pytest
from scipy.stats import chi2

from scalerqec import NoiseModel, _engine
from scalerqec.feedback import PathSum, dynamic
from scalerqec.feedback.exact import Walk
from scalerqec.feedback.fast import Counting, Sampler, values
from scalerqec.feedback.reading import Reading

from .five import memory
from .programs import program
from .test_exact import flat


def exact_law(f, ideal=False):
    """The probabilities of all ends."""
    walk = Walk(Reading(f), ideal=ideal)
    law = Counter({"fail": walk.failed, "discard": walk.discarded})
    for v, p in walk.values:
        law[tuple(sorted(v.items()))] += p
    law.walk = walk
    return law


def fit(outcomes, law):
    """The probability that right shots fit no better than these to the law."""
    found, limit, walk = Counter(), 0, law.walk
    for how, _, there, ones, number in outcomes:
        end = tuple(sorted(values(there, ones).items())) if how == "return" else how.split()[0]
        found[end] += number
        limit += number * ("limit" in how)
    shots = found.total()
    assert all(law[end] > 1e-15 for end in found)
    assert abs(limit - shots * walk.limit) < 5 * (shots * walk.limit) ** 0.5 + 1e-6
    often = [(found[end], shots * p) for end, p in law.items() if shots * p > 5]
    rest = shots - np.sum(often, axis=0)
    often += [tuple(rest)] if rest[1] > 5 else []
    return chi2.sf(sum((n - m) ** 2 / m for n, m in often), max(len(often) - 1, 1))


def misfit(f, shots=100_000, seed=1, ideal=False):
    """The same for the engine and the exact law."""
    law = exact_law(f, ideal)
    sampler = Sampler(Reading(f), ideal=ideal)
    runs = list(sampler.batches(seed, 0, shots))
    for name, mean in law.walk.counts.items():
        total = sum(sampler.counts(run.visits).get(name, 0) for run in runs)
        assert total / shots == pytest.approx(mean, rel=0.05, abs=0.01)
    return fit((end for run in runs for end in run.outcomes), law)


@pytest.mark.parametrize("first", range(0, 40, 10))
def test_random_programs(first):
    for seed in range(first, first + 10):
        assert misfit(program(seed)) > 1e-5, seed
        assert misfit(program(seed), 20_000, ideal=True) > 1e-5, seed


@pytest.mark.parametrize("first", range(0, 60, 20))
def test_random_sources(first, tmp_path):
    assert min(misfit(flat(seed, tmp_path)) for seed in range(first, first + 20)) > 1e-5


NOISES = (
    "PAULI_CHANNEL_1(0.3,0.05,0.4) 0 1",
    "PAULI_CHANNEL_2(0.1,0,0,0,0.3,0,0,0.05,0,0,0,0.2,0,0,0.3) 0 1",
    "DEPOLARIZE1(0.74) 0 1",
    "E(0.4) X0\nELSE_CORRELATED_ERROR(0.5) Z0 Y1\nELSE_CORRELATED_ERROR(0.9) X1",
    "X_ERROR(0.5) 0 1",
    "Y_ERROR(0.8) 0\nZ_ERROR(1) 1",
    "HERALDED_PAULI_CHANNEL_1(0.2,0.3,0.1,0.3) 0",
    "HERALDED_ERASE(0.9) 1",
)


@pytest.mark.parametrize("noise", NOISES)
def test_strong_noise(noise):
    """Things of which at most one happens, and noise that is always there."""

    @dynamic
    def f(c):
        c("RX 0\nR 1\n" + noise)
        a, b = c("MX 0\nM 1")
        if a:
            c(noise)
        for k, r in enumerate((a, b, *c("MX 0\nM 1"))):
            c.observable(k, r)

    assert misfit(f, 400_000) > 1e-5


def test_five_qubit_code():
    noise = NoiseModel(3e-3)
    exact = PathSum(memory(3), noise)
    found = Counting(memory(3), noise).run(1_000_000, seed=3)
    assert abs(found.wrong - 1e6 * exact.wrong) < 4 * (1e6 * exact.wrong) ** 0.5
    assert found.counts["repeated"] == pytest.approx(exact.counts["repeated"], rel=0.02)
    assert found.failed == found.discarded == found.limit == 0


def test_shots_depend_on_their_numbers_only():
    """Not on threads, on what else is played, or on what was known before."""

    def ends(sampler, *shots):
        found = Counter()
        for run in sampler.batches(5, *shots):
            for *end, number in run.outcomes:
                found[tuple(end)] += number
        return found

    one, other = (Sampler(Reading(memory(2), NoiseModel(0.01))) for _ in range(2))
    list(other.batches(6, 0, 3000))
    parts = [ends(other, first, 2000, 2) for first in (4000, 0, 2000)]
    assert ends(one, 0, 6000, 1) == sum(parts, Counter())


def test_long_rows():
    """More bits than one word has, for the state, the program, a function, and a called program."""
    n = 70

    @dynamic
    def turned(c, bits, *more):
        extra = c("RX 0\nM 0")
        if extra:
            c.count("extra")
        return [*reversed(bits), extra, *more]

    @dynamic
    def f(c):
        everything = " ".join(map(str, range(n)))
        bits = c(f"RX {everything}\nX_ERROR(0.001) 3\nM {everything}")
        c.x(range(n), when=bits)
        if c("M 1"):
            c.fail()
        back = turned(c, bits, bits[5])
        out = c.compute(lambda rows: np.roll(rows, 1, axis=1), *back[:n])
        c.observable(0, back[-1], bits[5])
        for i in range(n):
            c.observable(1, out[(i + 1) % n], bits[n - 1 - i])
        # all qubits are 0 again, but for the one that the other program has measured
        c.observable(2, back[n], *c(f"M(0.001) {everything}"))
        c.observable(3, back[n], c("M 0"))

    shots = 20_000
    found = Counting(f).run(shots, seed=2)
    assert (found.failed, found.discarded) == (0, 0)
    # only the last measurements can be wrong: an error before the first ones is undone
    p = (1 - (1 - 0.002) ** n) / 2
    assert abs(found.wrong - shots * p) < 5 * (shots * p) ** 0.5
    assert found.counts["extra"] == pytest.approx(0.5, abs=0.02)


def test_same_round_on_many_paths():
    """The engine has it only once, and goes on in the right way after each."""

    @dynamic
    def f(c):
        kept = []  # makes all paths different
        for _ in range(6):
            fired = c("R 1\nDEPOLARIZE1(0.3) 0\nCX 0 1\nM(0.1) 1")
            kept.append(bool(fired))
            c.x(0, when=fired)
            if len(kept) > 2 and all(kept[-3:]):
                c.fail()
        c.observable(0, c("M 0"))

    assert misfit(f) > 1e-5
    counting = Counting(f)
    counting.run(100_000)
    assert len(counting.sampler.pieces) > 80 > 40 > len(counting.sampler.known)


def test_many_places(monkeypatch):
    """A list that grows keeps all paths apart, and there is a hint."""
    monkeypatch.setattr("scalerqec.feedback.fast.PIECES", 100)

    def remembers(last):
        @dynamic
        def f(c):
            answers = []
            for _ in range(8):
                answers = [*answers, bool(c("R 0\nX_ERROR(0.3) 0\nM 0"))][-last:]
            c.fail(when=all(answers[-2:]))

        return f

    with pytest.warns(UserWarning, match="more than 100 different places"):
        long = Counting(remembers(8)).run(20_000)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert Counting(remembers(2)).run(20_000) == long


def test_observables_that_are_not_always_right():
    """Shots without faults tell this, however rare it is."""

    @dynamic
    def f(c):
        bits = c("RX " + " ".join(map(str, range(14))) + "\nM " + " ".join(map(str, range(14))))
        c.observable(0, c.compute(lambda rows: rows.all(axis=1), *bits))

    counting = Counting(f)
    assert counting.right == {0: 0}
    with pytest.raises(ValueError, match="observable 0 is not the same in all shots without"):
        counting.run(200_000)


def test_engine_refuses_nonsense():
    engine = _engine.PathSampler()
    run = _engine.PathRun(1, 0, 10)
    with pytest.raises(ValueError, match="first piece is missing"):
        run.go_on(engine)
    first, second = engine.add(), engine.add()
    assert len(engine) == 2
    table = _engine.compile_circuit("M(0.1) 0\nOBSERVABLE_INCLUDE(3) rec[-1]", merge=False)
    given = {"table": table, "inputs": [], "constant": [], "end": "next", "signs": 0, "carried": 4}
    for change, message in [
        ({"number": 7}, "no piece with this number"),
        ({"constant": [64]}, "a bit is not in the row"),
        ({"signs": 5}, "impossible piece"),
        ({"end": "ask"}, "impossible piece"),
        ({"end": "sleep"}, "cannot end with sleep"),
        ({"next": [0, 2]}, "the next piece does not exist"),
        ({"inputs": [1]}, "no such column"),
    ]:
        with pytest.raises(ValueError, match=message):
            engine.define(**({"number": first} | given | change))
    engine.define(number=first, next=[second, second], **given)
    with pytest.raises(ValueError, match="defined already"):
        engine.define(number=first, **given)
    with pytest.raises(ValueError, match="defined already"):
        engine.repeat(first, first, "next")
    with pytest.raises(ValueError, match="the other piece is not defined yet"):
        engine.repeat(second, second, "next")
    with pytest.raises(ValueError, match="no entry for the table"):
        engine.learn(first, [0], [0])
    with pytest.raises(ValueError, match="no way back to a caller"):
        engine.link(first, 0, second)
    run.go_on(engine)
    ((piece, row),) = run.questions(engine)
    assert piece == second and not len(row) and not run.outcomes
    engine.repeat(second, first, "fail")
    run.go_on(engine)
    assert {end for end, *_ in run.outcomes} == {"fail"} and sum(x[-1] for x in run.outcomes) == 10
