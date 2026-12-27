"""A decoder for every path: what it sees, and what it gets wrong."""

import random
import warnings
from collections import Counter
from functools import reduce
from itertools import pairwise
from operator import xor

import numpy as np
import pytest
import scipy.stats
import stim

from scalerqec import NoiseModel, SD6NoiseModel
from scalerqec.feedback import dynamic, run
from scalerqec.feedback.anchor import anchored
from scalerqec.feedback.exact import PathSum, Walk
from scalerqec.feedback.fast import Counting
from scalerqec.feedback.inside import Judges, Log
from scalerqec.feedback.paths import Certain
from scalerqec.feedback.program import Bit, numbers
from scalerqec.feedback.reading import Reading

from . import five
from .decoded import Likely, random_memory
from .programs import text

START = "R 0 1 2\nX_ERROR(0.1) 0 1 2\n"
PARITIES = "MPP(0.05) Z0*Z1 Z1*Z2"


def sums(circuit):
    """The results of each detector."""
    found, count = [], 0
    for op in circuit.flattened():
        if op.name == "DETECTOR":
            found.append(tuple(sorted(count + t.value for t in op.targets_copy())))
        count += op.num_measurements
    return found


@pytest.mark.parametrize(
    ("task", "distance", "rounds"),
    [
        ("surface_code:rotated_memory_x", 3, 4),
        ("surface_code:unrotated_memory_z", 3, 3),
        ("color_code:memory_xyz", 3, 4),
        ("repetition_code:memory", 5, 5),
    ],
)
def test_detectors_like_those_written_by_hand(task, distance, rounds):
    names = ["after_clifford_depolarization", "before_measure_flip_probability"]
    names += ["after_reset_flip_probability", "before_round_data_depolarization"]
    circuit = stim.Circuit.generated(
        task, distance=distance, rounds=rounds, **dict.fromkeys(names, 0.004)
    )
    parts = str(circuit.flattened()).splitlines()
    bare = "\n".join(x for x in parts if not x.startswith(("DETECTOR", "SHIFT")))
    data = [op for op in circuit.flattened() if op.name.startswith("M")][-1].num_measurements
    inside = circuit.num_measurements - data

    @dynamic
    def by_hand(c):
        c(circuit)

    @dynamic
    def found(c):
        results = c(bare)
        c.syndrome(*results[:inside])
        for row in sums(circuit):
            if row[-1] >= inside:  # a check that is calculated from the data qubits
                c.syndrome(reduce(xor, (results[r] for r in row if r >= inside)))

    one, other = Counting(by_hand), Counting(found)
    assert one.run(20_000, 1).ler == other.run(20_000, 1).ler
    assert sorted(sums(other.judge(()).circuit)) == sorted(sums(circuit))
    number = circuit.num_detectors
    assert other.decoding == f"one decoder, with {number} detectors"


def test_random_programs_have_the_exact_rate():
    chances = []
    for seed in {*range(20)} - {9}:  # where no shot without faults comes to the end
        exact = PathSum(random_memory(seed), None, Likely)
        found = Counting(random_memory(seed), None, Likely)
        shots = found.run(40_000, seed)
        failures, counted = shots.failed + shots.wrong, shots.shots - shots.discarded
        chances.append(scipy.stats.binomtest(failures, counted, exact.ler).pvalue)
        # the detectors that the program could name itself, which are other sums of the same
        named = Counting(random_memory(seed, named=True), None, Likely).run(40_000, seed)
        assert named == shots
    assert min(chances) > 1e-3
    assert scipy.stats.kstest(chances, "uniform").pvalue > 1e-3


@dynamic
def adaptive(c):
    """The [[5,1,3]] code with flags, and a decoder at the end."""
    c("R[ideal] 0 1 2 3 4")
    first = c(five.IDEAL)
    five.fix(c, five.SMALL, *first)
    c.observable(0, c(five.LOGICAL))
    c.syndrome(*first)
    for k in range(4):
        found = c(five.check(k, True))
        c.syndrome(*found)
        if found[0] | found[1]:
            c.syndrome(*[c(five.check(j, False)) for j in range(4)])
            break
    c.syndrome(*c(five.IDEAL))
    c.observable(0, c(five.LOGICAL))


def test_flags_with_a_decoder():
    plain = Counting(five.memory(1), NoiseModel(0.003)).run(200_000, 1)
    counting = Counting(adaptive, NoiseModel(0.003))
    decoded = counting.run(200_000, 1)
    # the table knows only the last results
    assert decoded.ler < 0.7 * plain.ler
    assert counting.decoding == (
        "a decoder of its own for each of 5 paths, with 10 to 16 detectors"
    )
    assert sum(shots for shots, _ in counting.paths.values()) == 200_000


def test_a_program_that_corrects_itself_says_so():
    counting = Counting(five.memory(1), NoiseModel(0.003))
    assert counting.decoding == "no decoder: the program corrects itself"


def test_no_detectors_on_a_path():
    @dynamic
    def f(c):
        a = c("H 1\nM 1\nR 0\nX_ERROR(0.25) 0")
        if a:
            c.syndrome(c("M(0.01) 0"))
        c.observable(0, c("M 0"))

    counting = Counting(f, None, "bposd")
    shots = counting.run(10_000)
    assert shots.ler == pytest.approx(0.125 + 0.005, abs=0.02)
    none = next(shots for shots, detectors in counting.paths.values() if not detectors)
    assert counting.decoding == (
        f"one decoder, with 1 detector; 1 path ({none} shots) without detectors, where an observable "
        "counts as it is"
    )


def test_only_the_last_decoders_are_kept(monkeypatch):
    monkeypatch.setattr("scalerqec.feedback.fast.KEPT", 2)
    counting = Counting(adaptive, NoiseModel(0.01))
    first = counting.run(20_000, 1)
    assert len(counting.judges) == 2
    assert len(counting.paths) == 5
    monkeypatch.undo()
    assert Counting(adaptive, NoiseModel(0.01)).run(20_000, 1) == first


@pytest.mark.parametrize("rounds, many", [(12, True), (3, False)])
def test_many_paths_give_a_warning(rounds, many, monkeypatch):
    """Of 4096 or 8 paths, all are about as likely."""
    monkeypatch.setattr("scalerqec.feedback.fast.MANY", 500)

    @dynamic
    def f(c):
        c("R 0 1")
        for _ in range(rounds):
            changed = c("X_ERROR(0.4) 0\nCX 0 1\nMR 1")
            c.syndrome(changed)
            if changed:
                c("TICK")
        c.observable(0, c("M 0"))

    counting = Counting(f)
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        counting.run(1200, 1)
    assert len(found) == many
    if many:
        words = str(found[0].message).split()
        assert int(words[0]) + int(words[words.index("about") + 1]) <= 1200
        assert "decoder of its own" in str(found[0].message)
    assert (len(counting.paths) > 500) == many


def test_the_decoder_knows_the_answers():
    @dynamic
    def f(c):
        c(START)
        a, b = c(PARITIES)
        if a:
            c.detector(a)  # known here, so it is no sum of results
        c.detector(b, coordinates=(1, 2), tag="b")
        c.observable(0, c("M 0"))

    counting = Counting(f, None, Likely)
    counting.run(1000)
    assert [sums(counting.judge([x]).circuit) for x in (0, 1)] == [[(1,), (0,)]] * 2
    assert "DETECTOR[b](1, 2) rec[-2]" in str(counting.judge([1]).circuit)


def test_a_detector_that_an_answer_makes_certain():
    @dynamic
    def f(c):
        c("H 0\nCX 0 1\nX_ERROR(0.1) 0 1 2")
        a, b = c("M 0\nM 1")
        if b:
            c.detector(a, b)
        c.observable(0, c("M 2"))

    counting = Counting(f, None, Likely)
    counting.run(1000)
    assert sums(counting.judge([1]).circuit) == [(0, 1)]


def table(c, wrong):
    """A check that is random, a table that corrects it, and the same check again."""
    a, b = c("R 0 1 2\nMPP X0*X1 X1*X2\nDEPOLARIZE1(0.01) 0 1 2")
    fix = c.compute({(0, 0): (0, 0), (0, 1): (0, 1), (1, 0): (1, 0), (1, 1): (1, not wrong)}, a, b)
    c.z([0, 2], when=fix)
    new = c("MPP X0*X1 X1*X2")
    c.detector(new[0])
    c.detector(new[1])
    c.observable(0, c("MPP Z0*Z1*Z2"))


def test_a_detector_after_a_table():
    counting = Counting(dynamic(lambda c: table(c, False)), None, Likely)
    assert counting.run(2000).ler < 0.1
    assert [len(x) for x in sums(counting.judge([]).circuit)] == [3, 3]
    with pytest.raises(ValueError, match=r"the detector in line \d+ of test_paths.py is random"):
        Counting(dynamic(lambda c: table(c, True)), None, Likely).run(2000)


def test_refused():
    @dynamic
    def coin(c):
        c("R 0 1")
        c.detector(c("H 0\nX_ERROR(0.1) 1\nM 0"))
        c.observable(0, c("M 1"))

    @dynamic
    def text(c):
        c("R 1\nH 0\nM 0\nDETECTOR(1) rec[-1]\nM 1\nOBSERVABLE_INCLUDE(0) rec[-1]")

    @dynamic
    def both(c):
        c(START)
        a = c("M 0")
        c.syndrome(a)
        c.observable(0, a)

    @dynamic
    def nothing(c):
        c.syndrome(c(START + "M 0"))

    @dynamic
    def rare(c):
        a = c(START + "M 0")
        if a:
            c.syndrome(c("M 1"))
        c.observable(0, c("M 2"))

    for f, options, message in [
        (coin, {}, r"the detector in line \d+ of test_paths.py is random. A detector is a sum of"),
        (
            text,
            {},
            r"the detector in 'DETECTOR\(1\) rec\[-1\]' in the text at line \d+ of test_paths.py is rand",
        ),
        (both, {}, "the decoder would see observable 0 itself"),
        (nothing, {}, "there is nothing to decode"),
        (rare, {}, "names a syndrome or a detector on a rare path"),
        (five.memory(1), {"decoder": "bposd"}, "what may the decoder see"),
        (adaptive, {"decoder": Likely(stim.DetectorErrorModel())}, "Likely is made for one circ"),
    ]:
        with pytest.raises(ValueError, match=message):
            Counting(f, None, **options).run(3000)


def test_an_observable_that_is_random_on_a_rare_path():
    @dynamic
    def f(c):
        a = c("R 0 1\nX_ERROR(0.1) 0\nM 0")
        c.syndrome(a)
        if a:
            c("H 1")
        c.observable(0, c("M 1"))

    with pytest.raises(ValueError, match="observable 0 is random on a path"):
        Counting(f).run(1000)


def test_long_records():
    """More than 64 results, and checks that are repeated: the newest ones are compared."""

    @dynamic
    def f(c):
        c("R 0 1 2")
        for _ in range(40):
            a, b = c("X_ERROR(0.0005) 0 1 2\n" + PARITIES)
            c.syndrome(a, b)
            if a & b:
                c.syndrome(*c(PARITIES))
        last = c("M 0 1 2")
        c.syndrome(*(x ^ y for x, y in pairwise(last)))
        c.observable(0, last[0])

    counting = Counting(f, None, "pymatching")
    shots = counting.run(3000, 1)
    assert shots.ler < 0.003  # 0.02 without a decoder
    assert max(judge.circuit.num_measurements for judge in counting.judges.values()) > 85
    assert np.mean([n for _, n in counting.paths.values()]) > 82


class Shown(Log):
    """Makes all that a decoder may know an observable, and the answers."""

    answers = ()

    def _value(self, bit):
        self.answers = (*self.answers, super()._value(bit))
        return self.answers[-1]

    def show(self):
        for i, s in enumerate(self.trail.syndrome + self.trail.used):
            self.machine._observe(100 + i, self._outer(Bit(self, s & ~1, s & 1)))
        for i, answer in enumerate(self.answers):
            self.machine._observe(1000 + i, self.machine._bit(answer))
        for k, s in self.trail.observables.items():
            self.machine._observe(k, self._outer(Bit(self, s & ~1, s & 1)))


def least(program, noise=None):
    """The probability of a wrong guess for observable 0, if one knows how likely everything is."""

    judges = Judges(noise, Likely)

    @dynamic(most=2)
    def shown(c):
        log = Shown(c, judges)
        program(log)
        log.show()

    chances = Counter()
    for values, p in Walk(Reading(shown, join=False)).values:
        logical = values.pop(0)
        chances[(*values.items(), logical)] += p
    pairs = {known[:-1] for known in chances}
    return sum(min(chances[(*known, 0)], chances[(*known, 1)]) for known in pairs)


def test_no_decoder_could_be_better():
    """The detectors tell all that the syndrome and the decisions can tell."""
    for seed in {*range(20)} - {9}:
        f = random_memory(seed, twice=seed in (0, 2, 4))
        assert PathSum(f, None, Likely).wrong == pytest.approx(least(f), rel=1e-9)
    assert PathSum(adaptive, NoiseModel(0.01), Likely).wrong == pytest.approx(
        least(adaptive, NoiseModel(0.01)), rel=1e-9
    )


def teleported(p, inside, rounds=1):
    """A logical qubit of the repetition code controls X on qubit 3, by a measurement of it."""

    @dynamic
    def f(c):
        c("R 0 1 2 3\nH 0\nCX 0 1 0 2 0 3")
        for _ in range(rounds):
            c.syndrome(*c(f"X_ERROR({p}) 0 1 2\nMPP({p}) Z0*Z1 Z1*Z2"))
        a, b, d = c(f"M({p}) 0 1 2")
        c.syndrome(a ^ b, b ^ d)
        if inside == "if":
            if c.decode(a):
                c("X 3")
        elif inside:
            c.x(3, when=c.decode(a))
        else:
            c.observable(0, a)
        c.observable(0, c("M 3"))

    return f


def test_a_decoder_in_the_loop():
    """The program is as good as with a correction that is only calculated in the end."""
    p = 0.05
    for rounds in (1, 2):
        in_the_end = PathSum(teleported(p, "", rounds), None, Likely)
        for inside in ("if", "when"):
            f = teleported(p, inside, rounds)
            exact = PathSum(f, None, Likely)
            assert exact.ler == pytest.approx(in_the_end.ler, rel=1e-9)
            counting = Counting(f, None, Likely)
            shots = counting.run(200_000, 1)
            assert scipy.stats.binomtest(shots.wrong, 200_000, exact.ler).pvalue > 1e-3
        one_by_one = run(f, 2000, None, Likely, seed=1)
        assert scipy.stats.binomtest(one_by_one.wrong, 2000, exact.ler).pvalue > 1e-3
    assert counting.decoding == ("1 decoder in the program; one decoder, with 6 detectors")


ROUND = "R 3 4 5\nTICK\nCX 0 3 1 4\nTICK\nCX 1 3 2 4 0 5\nTICK\nM 3 4 5"  # Z0 Z1, Z1 Z2, and Z0


def measured_three_times(how, start="R[ideal] 0 1 2\nH[ideal] 0\nCX[ideal] 0 1 0 2"):
    """A logical measurement, compared with what perfect results say afterwards."""

    @dynamic
    def f(c):
        c(start)
        old = ()
        for _ in range(3):
            new = *checks, z = c(ROUND)
            if how == "by hand":  # the differences, and no value of z itself
                c.syndrome(*((a ^ b for a, b in zip(old, new)) if old else checks))
                old = new
            else:
                c.syndrome(*new)
        answer = z if how == "last" else c.decode(z)
        a, b, d = c("M[ideal] 0 1 2")
        if start == "RX 0 1 2":  # the checks were random, so only a decoder can say it
            c.syndrome(a ^ b, b ^ d)
            c.fail(when=answer ^ c.decode(a))
        else:
            c.fail(when=answer ^ (a & b | b & d | a & d))

    return f


@pytest.mark.parametrize("start", ["RX 0 1 2", None])
def test_one_fault_is_no_wrong_answer(start):
    """The first value of a logical operator is random, and it can be wrong like all others."""

    def ler(how, p):
        f = measured_three_times(how, start) if start else measured_three_times(how)
        return PathSum(f, SD6NoiseModel(p)).ler

    few, many = ler("decode", 1e-4), ler("decode", 1e-3)
    assert 90 < many / few < 110 and few < 3e-6
    assert 9 < ler("last", 1e-3) / ler("last", 1e-4) < 11
    if not start:
        assert ler("by hand", 1e-3) == pytest.approx(many, rel=1e-9)


class Contrary:
    """Says that everything has flipped."""

    def __init__(self, model):
        self.size = model.num_observables

    def decode_batch(self, shots):
        return np.ones((len(shots), self.size), bool)


def test_a_wrong_pauli_is_undone_at_the_end():
    def zero(decoder):
        @dynamic
        def f(c):
            c("RX 0 1 2")
            for _ in range(2):
                c.syndrome(*c(ROUND))
            *checks, z = c(ROUND)
            c.syndrome(*checks, z)
            if c.decode(z, decoder=decoder):
                c("X[ideal] 0 1 2")
            for _ in range(2):
                c.syndrome(*c(ROUND))
            a, b, d = c("M 0 1 2")
            c.syndrome(a ^ b, b ^ d)
            c.observable(0, a)

        return Counting(f, SD6NoiseModel(0.01)).run(400_000, 1).wrong

    right, wrong = zero(None), zero(Contrary)
    assert abs(right - wrong) < 4.5 * (right + wrong) ** 0.5 and 100 < right < 8000


def test_things_from_outside():
    """A program that is defined in a function may use anything of that function."""

    class Local:
        pass

    def wrong(*things):
        @dynamic
        def f(c):
            assert len(things)
            c("R 0 1 2")
            *checks, z = c(ROUND)
            c.syndrome(*checks, z)
            c.observable(0, *c("M 0 1 2"))

        return Counting(f, SD6NoiseModel(0.01)).run(1000, 1).wrong

    things = [
        Local,
        Local(),
        Contrary,
        min,
        np.add,
        np.linalg.norm,
        np.True_,
        np.ones(3),
        stim,
        [1],
    ]
    assert wrong(*things) == wrong(1) > 0
    for x in things:
        assert wrong(x) == wrong(1)


def test_a_wrong_decision_stays_wrong():
    """What the decoder says in the middle is not known better than from the results until then."""

    @dynamic
    def f(c):
        c("R 0 1")
        a = c("X_ERROR(0.1) 0\nM(0.2) 0")
        c.syndrome(a)
        if c.decode(a):  # is certain, so faults have flipped it if it is 1
            c.fail()
        c.observable(0, c("M 1"))

    assert PathSum(f).failed == 0
    assert Counting(f).run(1000).failed == 0

    @dynamic
    def g(c):
        a, b = c("R 0 1\nX_ERROR(0.1) 0\nM 0\nM(0.2) 0")
        c.syndrome(a ^ b)
        c.fail(c.decode(b))
        c.observable(0, c("M 1"))

    # b is wrong with the probability 0.2, the detector fires then, and a is wrong with 0.1
    assert PathSum(g).failed == pytest.approx(0.1)


def test_a_decoder_on_a_rare_path():
    @dynamic
    def f(c):
        a = c("R 0 1\nX_ERROR(0.001) 0\nM 0")
        if a:
            c.syndrome(a)
            c.fail(c.decode(c("H 1\nM 1")))
        c.observable(0, c("R 1\nM 1"))

    exact = PathSum(f)
    assert exact.failed == pytest.approx(0.0005)
    counting = Counting(f)
    assert counting.inside is None
    shots = counting.run(100_000, 5)
    assert shots.failed == pytest.approx(50, abs=30)
    assert counting.inside is not None
    assert counting.decoding.startswith("1 decoder in the program; ")


def test_decode_without_a_syndrome():
    @dynamic
    def f(c):
        c.observable(0, c.decode(c("R 0\nX_ERROR(0.1) 0\nM 0")))

    assert PathSum(f).ler == pytest.approx(0.1)


def test_what_the_program_calculates_from_the_syndrome_is_known():
    @dynamic
    def f(c):
        a, b, d = c(f"{START}M 0 1 2")
        c.syndrome(a ^ b, b ^ d)
        flip = c.compute({(0, 0): 0, (0, 1): 0, (1, 0): 1, (1, 1): 0}, a ^ b, b ^ d)
        c.observable(0, a, flip)

    @dynamic
    def g(c):
        a, b, d = c(f"{START}M 0 1 2")
        c.syndrome(a ^ b)
        c.observable(0, c.compute(lambda x: x.sum(axis=1) > 1, a, b, d))

    assert PathSum(f, None, Likely).ler == pytest.approx(3 * 0.1**2 * 0.9 + 0.1**3)
    with pytest.raises(ValueError, match="random for a decoder that sees only what c.syndrome"):
        PathSum(g, None, Likely)


@pytest.mark.parametrize("seed", range(40))
def test_anchored(seed):
    """Every sum of results is certain after its random parts are in it, and the others are free."""
    rng = random.Random(seed)
    circuit = stim.Circuit("\n".join(text(rng, rng.randint(1, 3)) for _ in range(5)))
    circuit.append_from_stim_program_text(
        "CX rec[-1] 0\nXCZ 1 rec[-2]\nSPP X0*Z1\nMPP X0*Y1*Z2 !Z0\nMPAD 1"
    )
    count = circuit.num_measurements
    for _ in range(5):
        s = rng.randrange(1, 1 << count) << 1
        targets = [stim.target_rec(r - 1 - count) for r in numbers(s)]
        new = anchored(circuit, 0, s)
        added = str(new).count("OBSERVABLE_INCLUDE")
        assert (added == 0) == (Certain(circuit).coin(s) == 0)
        new.append("OBSERVABLE_INCLUDE", targets, 0)
        new.without_noise().detector_error_model()  # is refused if it is random
        assert sum(op.num_measurements for op in new) == count
