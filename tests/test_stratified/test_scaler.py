"""Scaler and its relatives: the logical error rate, the time, the S-curve next to it, and
everything that they accept.

The numbers SC-01 ... are those of the bugs in version 1.1 that a test keeps away.
"""

import copy
import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import stim
from matplotlib.figure import Figure

from scalerqec import auto
from scalerqec.decoding import Decoder
from scalerqec.QEC import (
    EM3NoiseModel,
    NoiseModel,
    RepetitionCode,
    SD6NoiseModel,
    SI1000NoiseModel,
    SIDNoiseModel,
    StabCode,
    bicycle_code,
)
from scalerqec.rare import Exact, Experiment, monte_carlo
from scalerqec.rare.estimate import (
    Z95,
    Estimate,
    Spectrum,
    Stratum,
    binomial_interval,
    poisson_weights,
)
from scalerqec.rare.strata import TooLittleTime, allow_for_possible
from scalerqec.Stratified import (
    Scaler,
    ScalerLDPC,
    ScalerOptimized,
    StratifiedLERcalc,
    StratifiedScurveLERcalc,
)
from scalerqec.Stratified.figures import draw_scurve
from scalerqec.Stratified.fitting import Strata, mean_of, sample_strata
from scalerqec.Stratified.scurve import ScurveModel

from ..test_rare.small import Quiet, burst, coin_toss, exclusive, repetition, surface
from .scurves import CASES

# of numpy: division by zero, overflow
pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")
CODES = Path(__file__).parents[2] / "stimprograms"


@pytest.fixture
def clock(monkeypatch):
    """All clocks count work instead of time: `cost` seconds for every shot that is judged.

    So a run is the same on every machine, however busy it is.
    """
    return fake_clock(monkeypatch)


def fake_clock(monkeypatch):
    clock, mistakes = SimpleNamespace(now=0.0, cost=1e-3), Decoder.mistakes

    def slow(self, det, obs, **options):
        clock.now += clock.cost * max(1, len(det))
        return mistakes(self, det, obs, **options)

    monkeypatch.setattr(Decoder, "mistakes", slow)  # what `failures` calls, too
    monkeypatch.setattr(time, "perf_counter", lambda: clock.now)
    return clock


@pytest.fixture
def no_exact_answers(monkeypatch):
    monkeypatch.setattr(auto._Decision, "free", lambda decision, wanted: None)


def z(estimate, truth, error=0.0):
    """How many standard errors the estimate is too large.

    `error` is the relative standard error of the truth.
    """
    side = (
        np.log(
            estimate.ler / estimate.low if estimate.ler > truth else estimate.high / estimate.ler
        )
        / Z95
    )
    return np.log(estimate.ler / truth) / np.hypot(side, error)


# The logical error rate


@pytest.mark.parametrize(
    "name,p,distance,ler,error,budget",
    [
        ("surface/surface3", 1e-3, 3, 2.248e-3, 0.008, 6),  # by Stim and PyMatching
        # the old Scaler gave 0.26 to 0.34 times this
        ("surface/surface5", 1e-4, 5, 5.58e-7, 0.014, 8),
        ("square/square3", 1e-4, 3, 2.96e-4, 0.02, 6),  # single faults can fail, although d = 3
        ("hexagon/hexagon3", 1e-3, 3, 7.12e-3, 0.006, 6),
    ],
)
def test_bundled_codes(name, p, distance, ler, error, budget, clock, capsys):
    """SC-01, SC-02, TB-07: against independent references, with an error bar that means something."""
    clock.cost = 2e-4
    scaler = Scaler(time_budget=budget, seed=1)
    assert scaler.calculate_LER_from_file(CODES / name, p, distance) == scaler.estimate.ler
    assert (
        abs(z(scaler.estimate, ler, error)) < 3.5
        and scaler.estimate.high / scaler.estimate.low < 1.4
    ), scaler.estimate
    said = capsys.readouterr().out
    assert ("1 fault can cause a failure" in said) == (name == "square/square3"), said


def test_the_declared_distance_is_never_used_for_the_number(clock):
    """SC-02, SC-20: a distance that was too large made all failures with few faults disappear."""
    found = []
    for distance in (None, 1, 9):
        clock.now, scaler = 0.0, Scaler(time_budget=2, seed=1)
        scaler.calculate_LER_from_file(CODES / "square/square3", 1e-4, distance)
        found.append((scaler.estimate.ler, scaler.estimate.low, scaler.estimate.high))
        scaler.calculate_LER_from_file(repetition(5, 3, 1e-3), codedistance=distance)
        # the curve begins at n = 3, because f(1) and f(2) are known to be zero, and f(3) is not
        assert scaler.get_model().t == 2 and scaler.get_model().rivals == ()
    assert len(set(found)) == 1


PLAIN = repetition(3, 3, 0.01).without_noise()
PAIRS = stim.Circuit("""R 0 1 2
TICK
MPP Z0*Z1
TICK
MPP Z1*Z2
DETECTOR rec[-2]
DETECTOR rec[-1]
REPEAT 2 {
  TICK
  MPP Z0*Z1
  TICK
  MPP Z1*Z2
  DETECTOR rec[-2] rec[-4]
  DETECTOR rec[-1] rec[-3]
}
TICK
M 0 1 2
DETECTOR rec[-3] rec[-2] rec[-5]
DETECTOR rec[-2] rec[-1] rec[-4]
OBSERVABLE_INCLUDE(0) rec[-1]""")
ERASURE = stim.Circuit("""R 0 1 2 3 4
REPEAT 3 {
  HERALDED_ERASE(0.02) 0 2 4
  DETECTOR rec[-3]
  DETECTOR rec[-2]
  DETECTOR rec[-1]
  X_ERROR(0.01) 0 2 4
  CX 0 1 2 3
  CX 2 1 4 3
  MR(0.01) 1 3
}
M 0 2 4
DETECTOR rec[-9]
DETECTOR rec[-8]
DETECTOR rec[-3] rec[-2] rec[-5]
DETECTOR rec[-2] rec[-1] rec[-4]
OBSERVABLE_INCLUDE(0) rec[-1]""")
NOISES = {
    "uniform": SIDNoiseModel(0.005).apply(PLAIN),
    "SD6": SD6NoiseModel(0.003).apply(PLAIN),
    "SI1000": SI1000NoiseModel(0.002).apply(PLAIN),
    "EM3": EM3NoiseModel(0.003).apply(PAIRS),
    "heralded erasure": ERASURE,
    "correlated errors": burst(exclusive(3, 3, 0.005), 1e-3, (0, 2, 4)),
    "a random measurement": coin_toss(3, 2, 0.005),
}


def test_every_kind_of_noise(clock, no_exact_answers):
    """Against exact results: z has mean 0 and spread 1, and nine of ten 95 % intervals or more
    contain the truth. Plain Monte Carlo agrees with the exact results, too, so all three simulate
    the same noise.
    """
    found = {}
    for name, circuit in NOISES.items():
        e = Experiment(circuit)
        truth, check = Exact(e).ler(), monte_carlo(e, shots=100_000, seed=1)
        assert abs(z(check, truth)) < 4, name
        for seed in range(4):
            scaler = Scaler(time_budget=4, seed=seed)
            scaler.calculate_LER_from_file(e)
            assert scaler.estimate.method != "exact" and abs(z(scaler.estimate, truth)) < 4.5, (
                name,
                scaler.estimate,
            )
            found[name, seed] = (
                z(scaler.estimate, truth),
                scaler.estimate.low <= truth <= scaler.estimate.high,
            )
    deviation, inside = np.array(list(found.values())).T
    assert (
        abs(deviation.mean()) < 3 / np.sqrt(len(deviation))
        and 0.6 < deviation.std() < 1.25
        and inside.mean() >= 0.9
    ), found


SAME = [  # a repetition code in several spellings
    "R 0 1 2 3 4\nCX 0 3\nCX 1 4\nCX 1 3\nCX 2 4\nM 3\nM 4\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nM "
    "0\nM 1\nM 2\nDETECTOR rec[-3] rec[-2] rec[-5]\nDETECTOR rec[-2] rec[-1] "
    "rec[-4]\nOBSERVABLE_INCLUDE(0) rec[-1]",
    "R 0 1 2 3 4\nCX 0 3 1 4\nCX 1 3 2 4\nM 3 4\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nM 0 1 "
    "2\nDETECTOR rec[-3] rec[-2] rec[-5]\nDETECTOR rec[-2] rec[-1] rec[-4]\nOBSERVABLE_INCLUDE(0) "
    "rec[-1]",
    "RZ 0 1 2 3 4\nREPEAT 1 {\n CNOT 0 3 1 4\n ZCX 1 3 2 4\n MZ 3 4\n}\nDETECTOR "
    "rec[-2]\nDETECTOR rec[-1]\nM 0 1 2\nDETECTOR rec[-3] rec[-2] rec[-5]\nDETECTOR rec[-2] "
    "rec[-1] rec[-4]\nOBSERVABLE_INCLUDE(0) rec[-1]",
]
CLASSES = {
    "Scaler": lambda **more: Scaler(time_budget=2, seed=1, **more),
    "StratifiedLERcalc": lambda **more: StratifiedLERcalc(sampleBudget=5000, seed=1, **more),
    "StratifiedScurveLERcalc": lambda **more: StratifiedScurveLERcalc(
        sampleBudget=5000, seed=1, **more
    ),
}
classes = pytest.mark.parametrize("make", CLASSES.values(), ids=CLASSES)


def agrees(calculator, truth):
    e = calculator.estimate
    return e.low == truth == e.high or np.isclose(e.ler, truth, rtol=1e-9) or abs(z(e, truth)) < 4


@classes
def test_the_spelling_of_a_circuit_does_not_matter(make, tmp_path):
    """SC-15: some classes read only the first pair of "CX 0 3 1 4", and ignored "CNOT"."""
    truth = Exact(Experiment(SIDNoiseModel(0.01).apply(stim.Circuit(SAME[0])))).ler()
    for i, text in enumerate(SAME):
        calculator, path = make(), tmp_path / f"{i}.stim"
        path.write_text(text)
        calculator.calculate_LER_from_file(path, pvalue=0.01)
        assert agrees(calculator, truth), (calculator.estimate, truth)
        assert (
            getattr(calculator.estimate, "noise", "SIDNoiseModel, p = 0.01")
            == "SIDNoiseModel, p = 0.01"
        )
    assert not hasattr(calculator, "_num_noise") or calculator._num_noise == 13


OTHER = SD6NoiseModel(0.1)  # attached to the code, but not used


def two_qubits():
    """It says that its distance is 3, but a single fault can make it fail."""
    code = StabCode(n=2, k=1, d=3)
    code.add_stab("ZZ")
    code.set_logical_Z(0, "ZI")
    code.rounds = 2
    return code


@classes
@pytest.mark.parametrize(
    "code", [lambda: RepetitionCode(3, 2), two_qubits], ids=["distance 3", "distance 1"]
)
@pytest.mark.parametrize(
    "noise,attached",
    [
        (NoiseModel(1e-3, p_meas=0.05), None),
        (SI1000NoiseModel(0.005), OTHER),
        (NoiseModel(0.01, p_meas=0, p_reset=0), OTHER),
        (SIDNoiseModel(0.01), None),
    ],
    ids=lambda n: type(n).__name__,
)
def test_a_code_gets_exactly_the_noise_that_is_given(make, noise, attached, code, monkeypatch):
    """SC-16, QB-02, QB-03, QB-05: the old classes sampled uniform noise whatever they were given,
    with a wrong number of places, left out all failures with fewer faults than the declared
    distance needs, and applied a model that was also attached to the code twice.
    """
    code = code()
    code.construct_circuit()
    truth = Exact(Experiment(noise.apply(code.stimcirc))).ler()
    # the older class shows pictures, which take most of its time
    monkeypatch.setattr(Scaler, "_draw", lambda *_: [])
    code.noisemodel, calculator = attached, make()
    ler = calculator.calculate_LER_from_StabCode(code, noise)
    assert ler == calculator.estimate.ler and agrees(calculator, truth), (
        calculator.estimate,
        truth,
    )
    calculator.calculate_LER_from_StabCode(code.stimcirc, noise)  # a circuit will do, too
    assert agrees(calculator, truth), (calculator.estimate, truth)


def test_which_noise_is_simulated(capsys):
    noisy = repetition(3, 2, 0.02)
    uniform = {
        p: Exact(Experiment(SIDNoiseModel(p).apply(noisy.without_noise()))).ler()
        for p in (1e-3, 0.05)
    }
    own = Exact(Experiment(noisy)).ler()
    for options, arguments, truth, said in (
        ({}, {}, own, "noise: the noise in the circuit;"),
        (
            {"error_rate": 0.05},
            {},
            uniform[0.05],
            "noise: SIDNoiseModel, p = 0.05, INSTEAD of the noise in the circuit;",
        ),
        # SC-18: the decoder is also that for 0.001
        ({"error_rate": 0.05}, {"pvalue": 1e-3}, uniform[1e-3], "p = 0.001, INSTEAD"),
        (
            {"error_rate": 0.05},
            {"noise": SIDNoiseModel(1e-3)},
            uniform[1e-3],
            "noise: SIDNoiseModel, p = 0.001, INSTEAD",
        ),
        ({"error_rate": 0.05}, {"pvalue": 0.0}, 0.0, "p = 0, INSTEAD"),  # SC-24
    ):
        scaler = Scaler(**options)
        assert (
            scaler.calculate_LER_from_file(noisy, **arguments) == pytest.approx(truth, rel=1e-9)
            and said in capsys.readouterr().out
        )
    with pytest.raises(ValueError, match="no noise"):
        Scaler().calculate_LER_from_file(noisy.without_noise())


def test_circuits_that_never_fail_or_only_guess(clock, capsys):
    """SC-23: they ended in "No successful fit"."""
    scaler = Scaler(0.01, time_budget=2, seed=1)
    assert scaler.calculate_LER_from_file(CODES / "small/cnoth01") == 0 == scaler.estimate.high
    assert (
        not scaler.get_model().is_fitted
        and scaler.extrapolation is None
        and "no S-curve: no failure was seen" in capsys.readouterr().out
    )
    assert scaler.calculate_LER_from_file(CODES / "surface/surface3", 0.3) == pytest.approx(
        0.5, abs=0.05
    )
    assert scaler.estimate.low < 0.5 < scaler.estimate.high


def test_no_time_for_strata(clock, no_exact_answers, capsys):
    """If the logical error rate took all of the time, nothing is known about f(n).

    Then there is no profile that says "0 failures".
    """
    clock.cost, scaler = 0.02, Scaler(time_budget=0.2, seed=1)
    scaler.calculate_LER_from_file(ONE.format("X_ERROR(0.4) 0"))
    assert scaler._more is None and "no S-curve: f(n) was not measured" in capsys.readouterr().out
    with pytest.raises(ValueError, match="monte_carlo does not measure f"):
        scaler.get_profile()


def test_circuits_that_guess_after_one_fault(clock, no_exact_answers):
    """With heralded erasure f(1) is 0.46 if the decoder does not use the heralds, and with EM3 f(2)
    is 0.28 and f(3) 0.46, so there is hardly an S-shape. For some random numbers the fit ran away.
    """
    for name, decoder in (("heralded erasure", "pymatching"), ("EM3", None)):
        for seed in range(1020, 1028):
            scaler = Scaler(time_budget=2, decoder=decoder, seed=seed)
            scaler.calculate_LER_from_file(NOISES[name])
            curve, e = scaler.get_model(), scaler.extrapolation
            assert not curve.is_fitted or name == "EM3"
            assert e is None or 0 < e.low <= e.ler <= e.high < 0.1


class Wrong:
    """Predicts that every observable is flipped."""

    def decode_batch(self, det):
        return np.ones((len(det), 1), np.uint8)


class Misled:
    """Takes the majority vote of three bits, but turns it around if three random detectors are all
    1. So one in eight shots without faults fails.
    """

    def decode_batch(self, det):
        return (det[:, 3] & (1 - det[:, 4]) ^ det[:, :3].all(axis=1)).astype(np.uint8)[:, None]


ONE = "R 0\n{}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"  # a qubit without protection
VOTE = (
    "R 0 1 2\nX_ERROR({}) 0 1 2\nM 0 1 2\nDETECTOR rec[-1] rec[-2]\nDETECTOR rec[-2] "
    "rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]"
)
MISLEADING = "X_ERROR(0.5) 3 4 5\nM 3 4 5\nDETECTOR rec[-1]\nDETECTOR rec[-2]\nDETECTOR rec[-3]\n"
GRADUALLY = "as far as it was measured, with [0-9]+ shots, f"
INPUTS = {  # source, decoder, exact answer, the reason if there is no S-curve
    "no fault": (ONE.format("X_ERROR(0) 0"), None, 0.0, "no failure was seen"),
    "one certain fault": (
        ONE.format("X_ERROR(1) 0"),
        None,
        1.0,
        "shots without any fault fail, too",
    ),
    "p above 1/2": (VOTE.format(0.9), None, 0.028, ""),  # f(n) goes up and down
    "three observables": (
        "X_ERROR(0.01) 0 1 2\nM 0 1 2\n"
        + "\n".join(f"OBSERVABLE_INCLUDE({i}) rec[{i - 3}]" for i in range(3)),
        None,
        1 - 0.99**3,
        "",
    ),
    "an error model": (
        stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.1) D0 D1\nerror(0.1) D1"),
        None,
        0.028,
        "",
    ),
    "50,000 faults in a shot": (
        ONE.format("REPEAT 100000 {\n X_ERROR(0.3) 0\n}"),
        None,
        0.5,
        r"f\(n\) was not measured",
    ),
    # a leaked qubit reads 1 in half of the shots
    "leakage": (ONE.format("LEAKAGE(0.2) 0\nX_ERROR(0.1) 0"), None, 0.18, GRADUALLY),
    "T gates": (ONE.format("H 0\nT 0\nZ_ERROR(0.1) 0\nT_DAG 0\nH 0"), None, 0.1, GRADUALLY),
    "a decoder that is always wrong": (
        VOTE.format(1e-3),
        Wrong(),
        1 - 1e-3,
        "shots without any fault fail, too",
    ),
    "a decoder that is misled": (
        MISLEADING + VOTE.format(0.1),
        Misled(),
        0.875 * 0.028 + 0.125 * 0.972,
        "shots without any fault fail, too",
    ),
}


@pytest.mark.parametrize("name", INPUTS)
def test_unusual_inputs(name, clock, capsys):
    """The right number, figures, a profile, and either the comparison of the forms or the reason
    why there is none.
    """
    source, decoder, truth, reason = INPUTS[name]
    many = name.startswith("50,000")
    for scaler in (
        Scaler(time_budget=2, decoder=decoder, seed=1),
        StratifiedScurveLERcalc(sampleBudget=3000, decoder=decoder, seed=1),
    ):
        if many and isinstance(scaler, StratifiedScurveLERcalc):
            for refuses in (scaler, StratifiedLERcalc(sampleBudget=100)):
                with pytest.raises(ValueError, match="too many for strata: use Scaler"):
                    refuses.calculate_LER_from_file(source)
            break
        scaler.calculate_LER_from_file(source)
        assert agrees(scaler, truth) and scaler._draw(Figure, None), (scaler.estimate, truth)
        # then f(n) is known, too, or there are too many faults for it
        if scaler.estimate.method == "exact":
            assert [step["step"] for step in scaler.get_iteration_log()] == [
                "logical error rate",
                "fit",
            ]
        if name == "three observables":
            assert scaler.get_model().saturation == 7 / 8  # of all guesses are wrong
        if reason:
            assert (
                re.search(f"no S-curve: {reason}", capsys.readouterr().out)
                and not scaler.get_model().is_fitted
            )
        if many:
            with pytest.raises(ValueError, match="does not measure f"):
                scaler.get_profile()
        else:
            curve = scaler.get_profile().curve(scale=1)
            # 4 standard errors
            assert (
                truth == curve.ler
                or abs(np.log(curve.ler / truth)) < 2 * np.log(curve.high / curve.low) + 0.02
            )


def test_what_a_result_is_worth_is_said(clock, no_exact_answers, capsys):
    """SC-08, SC-09: a single run claimed the error 0.00, and strata without failures counted as
    zero.
    """
    circuit, truth = surface(3, 3, 3e-3), Exact(Experiment(surface(3, 3, 3e-3))).ler()
    for clock.cost, budget, warning in (
        (1e-3, 0.03, "no failure was seen: only the upper limit means something"),
        (1.0, 100, "hardly more than the order of magnitude is known"),
    ):
        scaler = Scaler(time_budget=budget, seed=1)
        scaler.calculate_LER_from_file(circuit)
        assert (
            scaler.estimate.low < truth < scaler.estimate.high
            and scaler.estimate.high > 3 * scaler.estimate.low
        )
        assert re.match(
            r"LER = \d\.\d+e[-+]\d\d, 95 % interval \[(0|\d\.\d+e[-+]\d\d), \d\.\d+e[-+]\d\d\]\n  warning: "
            + warning,
            capsys.readouterr().out,
        )


def test_observables_that_nothing_flips_are_mentioned(capsys):
    """SC-26: the bundled LDPC codes only define one of their logical observables."""
    text = str(repetition(3, 2, 0.01)) + "\nOBSERVABLE_INCLUDE(2) rec[-1]"
    scaler = Scaler()
    assert scaler.calculate_LER_from_file(text) == pytest.approx(
        Exact(Experiment(repetition(3, 2, 0.01))).ler()
    )
    said = "no fault can flip 1 of the 3 observables: this is the error rate of the others only"
    assert said in scaler.estimate.warnings and said in capsys.readouterr().out


def test_strata_that_are_missing_are_mentioned(clock, no_exact_answers, monkeypatch, capsys):
    """As if the computer had been busy with something else when f(3), f(4), ... should have been
    measured.
    """
    choose, truth = Scaler._measure, Exact(Experiment(surface(3, 1, 0.03))).ler(1)

    def interrupted(self, seconds):
        run = choose(self, seconds, method="stratified")
        spectrum = replace(
            run.spectrum, f=np.where(np.arange(len(run.spectrum.f)) < 3, run.spectrum.f, np.nan)
        )
        return replace(
            run, spectrum=spectrum, **dict(zip(("ler", "low", "high"), spectrum.interval()))
        )

    scaler = Scaler(time_budget=10, seed=1)
    scaler.calculate_LER_from_file(surface(3, 1, 0.03))
    assert "the time was over" not in capsys.readouterr().out
    monkeypatch.setattr(Scaler, "_measure", interrupted)
    scaler.calculate_LER_from_file(surface(3, 1, 0.03))
    assert (
        "the time was over before all strata were measured" in capsys.readouterr().out
        and scaler.estimate.ler < 0.9 * truth < scaler.estimate.high
    )
    with pytest.warns(
        UserWarning,
        match="much of the logical error rate comes from numbers of faults that were not measured",
    ):
        # from the curve
        assert scaler.get_profile().evaluate(scale=1) == pytest.approx(truth, rel=0.2)


def test_an_experiment_with_post_selection(clock, no_exact_answers, tmp_path, capsys):
    with Experiment(surface(3, 2, 3e-3), postselect=(0, 1, 2)) as e:
        scaler = Scaler(time_budget=3, seed=1)
        scaler.calculate_LER_from_file(e, figname=str(tmp_path / "x"))
        assert abs(z(scaler.estimate, Exact(e).ler())) < 4
    assert (
        "no S-curve: with post-selection" in capsys.readouterr().out
        and (tmp_path / "xfinal.pdf").exists()
    )
    with pytest.raises(ValueError, match="post-selection"):
        scaler.get_profile()


@pytest.mark.parametrize(
    "wrong",
    [
        {"error_rate": -0.1},
        {"error_rate": 2},
        {"error_rate": None},
        {"time_budget": 0},
        {"time_budget": np.inf},
        {"gamma": 0},
        {"num_subspaces_phase2": 0},
    ],
)
def test_wrong_settings(wrong):
    with pytest.raises(ValueError):
        Scaler(**wrong)


@classes
def test_wrong_arguments(make, tmp_path):
    calculator, circuit = make(), repetition(3, 2, 0.01)
    for arguments in ({"repeat": 0}, {"pvalue": 1.5}):
        with pytest.raises(ValueError):
            calculator.calculate_LER_from_file(circuit, **arguments)
    with pytest.raises(FileNotFoundError):
        calculator.calculate_LER_from_file(tmp_path / "missing.stim")
    for wrong, message in (
        ("X_ERROR(0.1) 0\nM 0", "no logical observable"),
        ("R 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", "no noise"),
    ):
        with pytest.raises(ValueError, match=message):
            calculator.calculate_LER_from_file(wrong)


def test_a_name_for_figures_that_does_not_work_is_refused_before_the_measurement(
    tmp_path, monkeypatch
):
    scaler, circuit = Scaler(time_budget=1), repetition(3, 2, 0.01)
    scaler.calculate_LER_from_file(circuit, figname=tmp_path / "new" / "run")
    assert {path.name for path in (tmp_path / "new").iterdir()} == {
        "runfinal.pdf",
        "runfinal_Scurve.pdf",
        "runiteration_log.json",
    }
    monkeypatch.setattr(Scaler, "_run_once", None)
    for wrong, error in ((3, TypeError), (tmp_path / "empty" / ("x" * 300), OSError)):
        with pytest.raises(error):
            scaler.calculate_LER_from_file(circuit, figname=wrong)
    monkeypatch.setattr(Scaler, "_run_once", lambda *given: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        scaler.calculate_LER_from_file(circuit, figname=tmp_path / "empty" / "run")
    assert not any((tmp_path / "empty").iterdir())


# Time


@pytest.mark.parametrize(
    "cost,budget", [(1e-4, 1), (1e-3, 10), (1e-2, 10), (1e-2, 100), (1.0, 100)]
)
def test_the_time_is_kept_and_used(cost, budget, clock, no_exact_answers):
    """SC-04 to SC-07, SC-19: the speed was measured with too few faults, the limit was not
    enforced, and most of a long budget was not used.
    """
    for circuit in (surface(3, 3, 3e-3), repetition(5, 3, 1e-3)):
        clock.cost, start = cost, clock.now
        scaler = Scaler(time_budget=budget, seed=1)
        scaler.calculate_LER_from_file(circuit)
        used = clock.now - start
        assert 0.6 * budget < used < 1.1 * budget
        log = scaler.get_iteration_log()
        assert [step["step"] for step in log] == [
            "logical error rate",
            "strata for the curve",
            "fit",
        ]
        assert (
            log[0]["seconds"] + log[1]["seconds"] == pytest.approx(used, abs=2 * cost)
            and 0 < log[1]["seconds"] < 0.15 * budget
        )
        assert 0 < log[0]["seconds_for_pilots"] < 0.6 * budget


def test_more_time_gives_a_smaller_interval(clock, no_exact_answers):
    """SC-07."""
    width, circuit, clock.cost = [], repetition(5, 3, 2e-3), 2e-3
    truth = Exact(Experiment(circuit)).ler()
    for budget in (3, 9, 27):
        scaler = Scaler(time_budget=budget, seed=1)
        scaler.calculate_LER_from_file(circuit)
        assert abs(z(scaler.estimate, truth)) < 4
        width.append(np.log(scaler.estimate.high / scaler.estimate.low))
    assert width[0] > 1.3 * width[1] > 1.7 * width[2]


@pytest.mark.parametrize("distance", [0, -3, 2.5, "3"])
def test_a_wrong_code_distance_is_refused_before_the_measurement(distance, monkeypatch):
    monkeypatch.setattr(Decoder, "mistakes", None)
    for call in ("calculate_LER_from_file", "profile_from_file"):
        with pytest.raises(ValueError, match="codedistance must be a positive integer"):
            getattr(Scaler(), call)(repetition(3, 2, 0.01), codedistance=distance)


def test_worker_processes_end_with_the_call(monkeypatch):
    """Those of an Experiment that the caller has made are his business.

    (Here one process does all jobs: to start others takes seconds.)
    """
    circuit, closed = repetition(3, 2, 0.01), []
    monkeypatch.setattr(
        Experiment, "map", lambda e, function, jobs, *limits: (function(e, *job) for job in jobs)
    )
    monkeypatch.setattr(Experiment, "close", lambda e: closed.append(e.workers))
    monkeypatch.setattr(auto, "_first_shot", lambda *_: None)
    scaler = Scaler(time_budget=0.1, workers=2)
    scaler.calculate_LER_from_file(circuit)
    scaler.profile_from_file(circuit)
    scaler.parse_from_file(circuit)
    scaler.calc_logical_error_rate_with_fixed_w(1, 0)
    assert closed == [2, 2, 2] and ScalerLDPC(workers=2)._workers == 2
    Scaler(time_budget=0.1).calculate_LER_from_file(Experiment(circuit))
    assert len(closed) == 3


def test_several_runs_share_the_time(clock, no_exact_answers, capsys):
    circuit, start = repetition(3, 3, 5e-3), clock.now
    truth, scaler = Exact(Experiment(circuit)).ler(), Scaler(time_budget=20, seed=1)
    ler = scaler.calculate_LER_from_file(circuit, repeat=4)
    runs = scaler.estimate.details["runs"]
    assert (
        12 < clock.now - start < 22 and len(set(runs)) == 4 and ler == pytest.approx(np.mean(runs))
    )
    assert (
        abs(z(scaler.estimate, truth)) < 4
        and f"4 runs, standard deviation {np.std(runs, ddof=1):.2g}" in capsys.readouterr().out
    )
    assert np.std(runs, ddof=1) / 2 < 3 * scaler.estimate.std_err < 20 * np.std(runs, ddof=1)
    assert scaler.get_model().is_fitted and scaler.estimate.seconds == pytest.approx(
        clock.now - start, rel=0.15
    )


def test_the_curve_and_the_profile_are_those_of_the_first_run_with_strata(
    clock, no_exact_answers, monkeypatch
):
    """Not those of the most precise run: this is often one that met too many failures."""
    runs, methods, measure = [], iter(["monte_carlo", *["stratified"] * 5]), Scaler._measure
    monkeypatch.setattr(
        Scaler,
        "_measure",
        lambda self, seconds: (
            runs.append(
                measure(self, seconds / 2 if len(runs) == 1 else seconds, method=next(methods))
            )
            or runs[-1]
        ),
    )
    scaler = Scaler(time_budget=30, seed=1)
    scaler.calculate_LER_from_file(repetition(5, 3, 5e-3), repeat=6)
    assert scaler.estimate.method == "monte_carlo and stratified" and runs[1].rel_err > 1.05 * min(
        run.rel_err for run in runs
    )
    assert scaler.get_profile().evaluate(scale=1) == pytest.approx(runs[1].ler, rel=1e-12)


def counted(failures, shots=1000):
    return Estimate(
        failures / shots,
        *binomial_interval(failures, shots),
        "monte_carlo",
        np.sqrt(failures + 1) / shots,
        shots,
    )


@pytest.mark.parametrize(
    "failures,wider",
    [
        ([1, 1, 1, 1, 1], 1.5),
        ([0, 0, 0, 0, 0], 2.3),
        ([0, 0, 3, 1, 0], 1.5),
        ([100, 90, 110], 1.05),
        ([1000, 1000], 1.5),
    ],
    ids=str,
)
def test_the_mean_of_several_results(failures, wider):
    """Its interval contains the exact one for all shots together, and is not much wider."""
    runs, shots = [counted(k) for k in failures], 1000 * len(failures)
    mean, (low, high) = mean_of(runs), binomial_interval(sum(failures), shots)
    assert (
        mean.ler == pytest.approx(sum(failures) / shots, rel=1e-12, abs=0) and mean.shots == shots
    )
    assert mean.low <= low < high <= mean.high and mean.high - mean.low < wider * (high - low)
    assert mean.std_err == pytest.approx(np.sqrt(sum(failures) + len(failures)) / shots)
    names = "ler", "low", "high", "std_err"
    tiny = mean_of(
        [replace(run, **{name: 1e-200 * getattr(run, name) for name in names}) for run in runs]
    )
    assert [getattr(tiny, name) for name in names] == pytest.approx(
        [1e-200 * getattr(mean, name) for name in names], rel=1e-9, abs=0
    )


@pytest.mark.parametrize("failures", [0.3, 1, 3, 10])
def test_the_interval_of_a_mean_is_right_with_few_failures(failures):
    rng, runs = np.random.default_rng(1), [counted(k) for k in range(40)]
    means = [mean_of([runs[k] for k in rng.poisson(failures, 5)]) for _ in range(500)]
    assert (
        np.mean([mean.low > failures / 1000 for mean in means]) < 0.025
        and np.mean([mean.high < failures / 1000 for mean in means]) < 0.025
    )


def test_what_no_run_has_measured_stays_in_the_interval_of_the_mean():
    spectrum = Spectrum(
        0.5, np.array([0, 0.01, np.nan]), np.diag([0, 1e-6, 0]), np.array([0, 1e-3, 0])
    )
    accepted = Spectrum(0.5, np.append(1, np.full(60, 0.5)), np.zeros((61, 61)), np.zeros(61))
    p = poisson_weights(0.5, 60)
    most = 0.01 * p[1] + p[2:].sum()  # if all shots with two and more faults fail
    for acceptance, kept in ((None, 1), (accepted, p @ accepted.f)):
        run = Estimate(0, 0, 1, "stratified", spectrum=spectrum, acceptance=acceptance).at(1)
        assert most / kept < run.high < 1 and most / kept < mean_of([run] * 9).high < run.high


def test_runs_together_exclude_more_than_each_of_them():
    """Failures with fewer faults than all that were met: the mean of three runs repeated three
    warnings with three numbers, all of them too large.
    """
    plain = counted(100)  # 0.1

    def mean(*possible):
        return mean_of(
            [
                allow_for_possible(
                    replace(plain, possible=x, warnings=(f"the relative error is {x}",))
                )
                for x in possible
            ]
        )

    result = mean(0.3, 0.6, 0.6)
    # 1 / 0.3 + 2 / 0.6 = 1 / 0.15
    assert result.possible == pytest.approx(0.15) and result.high == mean(0, 0, 0).high
    assert [w[:46] for w in result.warnings] == [
        "the relative error is 0.6",
        "nothing excludes failures with fewer faults th",
    ] and "1.5e-01" in result.warnings[1]
    # Monte Carlo sees them: only two thirds of the mean can miss something
    assert mean(0.3, 0.3, 0).possible == pytest.approx(0.1)
    for one in (0.027, 0.009):  # only the second one is in the upper limits of the runs
        few = mean(one, one, one)
        assert (
            few.high == pytest.approx(mean(0, 0, 0).high + one / 3)
            and few.possible == pytest.approx(one / 3)
            and len(few.warnings) == 1
        )


def test_a_seed_makes_runs_reproducible_and_calls_independent(clock, no_exact_answers):
    circuit, found = repetition(3, 3, 5e-3), []
    for _ in range(2):
        clock.now, scaler = 0.0, Scaler(time_budget=2, seed=7)
        found.append([scaler.calculate_LER_from_file(circuit) for _ in range(2)])
    assert found[0] == found[1] and found[0][0] != found[0][1]


# The S-curve


@pytest.fixture(scope="module")
def one_run():
    with pytest.MonkeyPatch.context() as patch:
        clock, scaler = fake_clock(patch), Scaler(time_budget=20, seed=1)
        clock.cost = 1e-3
        scaler.calculate_LER_from_file(CODES / "surface/surface5", 1e-3, 5)
    return scaler


@pytest.fixture
def surface5(one_run):
    """Every test gets its own copy of one result.

    To change the curve replaces attributes, and what they contain is not touched.
    """
    return copy.copy(one_run)


def test_the_curve_describes_all_strata_down_to_the_onset(surface5):
    """SC-01, SC-10: it is fitted to them, and its interval is that of a fit without bounds."""
    curve, reference = surface5.get_model(), CASES["surface5"]
    # strata of 30 shots count in it as much as the others
    assert curve.is_fitted and curve.t == 2 and curve.r_squared > 0.9
    n, f, low, high = np.array(reference["strata"])[:7].T
    assert (
        n.tolist() == list(range(3, 10))
        and surface5._sweet_spot == curve.calculate_sweet_spot() > 5
    )
    np.testing.assert_allclose(curve.predict(n), f, rtol=0.2)
    least, most = curve.interval(n)
    assert np.mean((least < high) & (low < most)) > 0.8 and (most / least < 1.5).all()
    strata = {s.n for s in surface5._strata.strata if s.f > 0}
    # the ladder or min_weight below, sampled ones up to saturation
    assert strata >= {3, 4, 5} and max(strata) > 25


def test_the_curve_is_only_a_picture(surface5, monkeypatch):
    """SC-12: changing the curve changed the result."""
    before, spot = surface5.estimate, surface5._sweet_spot
    text = str(before)
    monkeypatch.setattr(Decoder, "mistakes", None)  # no more shots
    surface5.set_gamma(0.2)
    assert (
        surface5.get_model().gamma == 0.2 and surface5._sweet_spot > spot and surface5._start() > 5
    )
    assert surface5.estimate is before and str(before) == text


def test_a_curve_if_all_failing_strata_are_frequent():
    """Nothing was measured below the sweet spot, because f(2) is 0.09 and f(1) is 0."""
    scaler = Scaler(time_budget=1, seed=1)
    scaler.calculate_LER_from_file(NOISES["uniform"])
    assert (
        scaler._start() == 2
        and scaler.get_model().is_fitted
        and scaler.extrapolation.low < scaler.estimate.ler < scaler.extrapolation.high
    )


def test_where_failures_begin_is_not_guessed(clock, no_exact_answers, monkeypatch, capsys):
    """A classical code of 20 bits and distance 6.

    Every bit is in three checks, so no graph tells the distance, and there are few shots: the
    smallest n that failed says little about the smallest one that can. So the curve may begin with
    any n up to that one.
    """
    choose, clock.cost = Scaler._measure, 0.05
    monkeypatch.setattr(
        Scaler, "_measure", lambda self, seconds: choose(self, seconds, method="monte_carlo")
    )
    rng, bits = np.random.default_rng(0), " ".join(map(str, range(20)))
    checks = [
        f"DETECTOR {' '.join(f'rec[{bit - 20}]' for bit in check)}"
        for _ in range(3)
        for check in rng.permutation(20).reshape(5, 4)
    ]
    circuit = "\n".join(
        [f"R {bits}", f"X_ERROR(0.1) {bits}", f"M {bits}", *checks, "OBSERVABLE_INCLUDE(0) rec[-1]"]
    )
    truth = Exact(Experiment(circuit, decoder="bposd"))
    assert truth.f(3)[2] < 1e-12 < 0.02 < truth.f(3)[3]
    found = []
    # 60 is not true: fewer than 30 faults were seen to fail
    for seed, distance in ((6, None), (7, None), (10, None), (6, 60), (6, 6)):
        clock.now, scaler = 0.0, Scaler(time_budget=150, seed=seed)
        scaler.calculate_LER_from_file(circuit, codedistance=distance)
        curve = scaler.get_model()
        found.append(min(scaler._strata.failing))
        last = 3 if distance == 6 else found[-1]
        assert scaler._onsets[-1] == last and 3 in {x.t + 1 for x in (curve, *curve.rivals)}, (
            seed,
            scaler._onsets,
        )
        assert " are possible), sweet spot" in capsys.readouterr().out
        assert scaler.extrapolation.low < truth.ler(1) < scaler.extrapolation.high
        profile, right = scaler.get_profile().curve(scale=[1, 0.5]), [truth.ler(1), truth.ler(0.5)]
        assert (profile.low < right).all() and (profile.high > right).all()
    assert max(found) > 3


def test_an_extrapolation_that_is_wrong_is_called_so(clock, capsys, monkeypatch):
    """All f(n) are exact here, so only the curve can be wrong.

    It is right within 7 %, unless somebody claims that f(3) is 10 times larger.
    """
    clock.cost, scaler = 1e-6, Scaler(time_budget=5, gamma=0.2)
    ler = scaler.calculate_LER_from_file(repetition(5, 3, 1e-3))
    assert (
        scaler.estimate.method == "exact"
        and scaler.extrapolation.low < ler < scaler.extrapolation.high
        and scaler.extrapolation.ler == pytest.approx(ler, rel=0.1)
        and "NOT" not in capsys.readouterr().out
    )
    module = sys.modules[Scaler.__module__]
    monkeypatch.setattr(module, "count_chains", lambda *_: (0.2, 0.01))
    assert scaler.calculate_LER_from_file(repetition(5, 3, 1e-3)) == ler < scaler.extrapolation.low
    assert re.search(
        r"for comparison only, extrapolated from the strata with n >= 4: .*; it is NOT consistent with the measured value 9.01e-07",
        capsys.readouterr().out,
    )


def test_an_extrapolation_says_if_the_smallest_sets_were_not_counted(clock, capsys):
    """In the square code, a fault can flip more than two detectors."""
    clock.cost, circuit = 1e-5, CODES / "square" / "square5"
    for source, expected in ((circuit, True), (surface(5, 5, 1e-3), False)):
        scaler = Scaler(time_budget=1, seed=1)
        scaler.calculate_LER_from_file(source, pvalue=1e-3 if expected else None)
        assert scaler.extrapolation is not None
        assert (
            "sets of faults that can fail were not counted" in capsys.readouterr().out
        ) == expected


def test_strata_for_the_curve(clock):
    """They reach from the first n that fails often enough to saturation, they keep the time, and
    nothing before the first failures is lost.
    """
    e, start = Experiment(surface(3, 3, 1e-3)), clock.now
    found = sample_strata(
        e, 8, 0.01, 0.5, seconds=20, seed=1, known=Estimate(0.3, 0, 1, "monte_carlo")
    )
    assert clock.now - start < 21
    sampled = [s for s in found.strata if s.shots]
    exact = [s for s in found.strata if not s.shots]
    assert (
        {s.source for s in exact} == {"enumerated"}
        and [s.n for s in exact][:2] == [0, 1]
        and exact[1].f == 0
    )
    np.testing.assert_array_equal(found.spectrum.f[: len(exact)], [s.f for s in exact])
    assert len(exact) + len(sampled) >= 7 and sampled[0].n <= len(exact) + 1 and sampled[-1].f > 0.4
    assert max(s.failures for s in sampled) < 5 * min(s.failures for s in sampled)
    assert np.isnan(found.ler) and len(found.spectrum.f) > sampled[-1].n
    known = Estimate(
        1e-4,
        0,
        1,
        "ladder",
        strata=tuple(
            Stratum(n, f, f / 2, 2 * f, source="ladder")
            for n, f in ((2, 0.005), (3, 0.02), (4, 0.05), (90, 0.5))
        ),
    )
    points = [s.n for s in sample_strata(e, 8, 0.01, 0.5, 5, 1, known).strata]
    # f(6) = 0.47, and more of it would only show that 0.5 is the limit
    assert points[0] == 3 and 6 <= points[-1] < 20


@pytest.mark.parametrize(
    "p,ler,cost", [(0.02, 0.22, 0.05), (0.0022, 0.0018, 0.05), (0.02, 0.22, 0.4)]
)
def test_strata_for_the_curve_with_a_slow_decoder(p, ler, cost, clock):
    """There is time for 120 shots, which are enough for a curve if they are not wasted on rare
    failures. With 15 shots there is none, but the time is kept.
    """
    e, clock.cost, fitted, counts = Experiment(surface(5, 5, p)), cost, 0, []
    for seed in range(5):
        start = clock.now
        found = Strata.collect(
            sample_strata(e, 12, 0.01, 0.5, 6, seed, Estimate(ler, 0, 1, "monte_carlo"))
        )
        assert clock.now - start < 1.1 * 6 + 4 * cost
        sampled = found.direct_from(1)
        counts.append(
            [sum(s.shots for s in sampled.strata), sum(s.failures for s in sampled.strata)]
        )
        fitted += sampled.fit([3], 1, 0.5).is_fitted
    shots, failures = np.median(counts, axis=0)
    assert shots > 60 and failures >= 10 and fitted >= 3 if cost < 0.1 else fitted == 0


@pytest.mark.parametrize("call", [3, 8, 13])
def test_a_pause_does_not_spoil_the_strata_for_the_curve(call, clock, monkeypatch):
    """The computer does something else for 4 of the 6 seconds, just when we look for the range of
    n.
    """
    mistakes, calls = Decoder.mistakes, []

    def pause(self, *shots, **options):
        calls.append(shots)
        clock.now += 4 * (len(calls) == call)
        return mistakes(self, *shots, **options)

    monkeypatch.setattr(Decoder, "mistakes", pause)
    found = [
        s
        for s in sample_strata(
            Experiment(surface(5, 5, 0.02)),
            12,
            0.01,
            0.5,
            6,
            1,
            Estimate(0.22, 0, 1, "monte_carlo"),
        ).strata
        if s.shots
    ]
    assert (
        found[0].n <= 4
        and found[-1].n >= 12
        and len(found) >= 8
        and min(s.shots for s in found) >= 10
    )


def test_strata_for_the_curve_if_failures_never_get_more_frequent(clock):
    """Two faults that exclude each other: only the first event counts, so f(n) = 0.3 for all n > 0,
    and it makes no sense to look for 0.5.
    """
    e = Experiment(
        "R 0 1\nE(0.03) X0\nELSE_CORRELATED_ERROR(0.07) X1\nM 0 1\nOBSERVABLE_INCLUDE(0) "
        "rec[-2]\nDETECTOR rec[-1]"
    )
    found = [
        s
        for s in sample_strata(e, 12, 0.01, 0.5, 20, 1, Estimate(0.3, 0, 1, "monte_carlo")).strata
        if s.n
    ]
    assert 6 < found[-1].n < 20 and all(abs(s.f - 0.3) < 0.1 for s in found)


def test_leading_zeros_and_two_measurements_of_one_stratum():
    more = [
        Stratum(2, 0.3, 0.1, 0.5, 20, 6, "sampled"),
        Stratum(3, 0.3, 0.1, 0.5, 20, 6, "sampled"),
    ]
    run = Estimate(
        0.1,
        0.0,
        1.0,
        "stratified",
        strata=(
            Stratum(1, 0.0, 0.0, 0.0),
            Stratum(2, 0.1, 0.05, 0.2, 100, 10, "sampled"),
            Stratum(3, 0.2, 0.19, 0.21, source="ladder"),
        ),
    )
    both = Strata.collect(run, more).strata
    assert [(s.n, s.shots, s.failures, s.source) for s in both] == [
        (1, 0, 0, ""),
        (2, 120, 16, "sampled"),
        (3, 0, 0, "ladder"),
        (3, 20, 6, "sampled"),
    ]
    assert both[1].f == 16 / 120 and (both[1].low, both[1].high) == binomial_interval(16, 120)
    zero = Stratum(0, 0.0, 0.0, 0.0, source="enumerated")
    other = [
        Stratum(1, 0.0, 0.0, 0.1, 30, 0, "sampled"),
        Stratum(2, 0.1, 0.05, 0.2, 100, 10, "sampled"),
        Stratum(2, 0.12, 0.1, 0.14, source="ladder"),
    ]
    strata = Strata((zero, *other))
    assert (
        strata.zeros == 1
        and strata.failing == [2]
        and strata.best == {0: zero, 1: other[0], 2: other[2]}
        and strata.first_with(0.05) == 2
        and strata.first_with(0.5) is None
    )
    assert strata.onset is None  # one fault may fail, too
    # hardly
    assert Strata((zero, Stratum(1, 0.0, 0.0, 0.01, 370, 0, "sampled"), *other[1:])).onset == 2
    assert Strata((zero, Stratum(1, 0.0, 0.0, 0.0), other[1])).zeros == 2 and Strata(()).zeros == 0
    assert strata.direct_from(1).strata == tuple(other[:2])


# Figures and the log


def texts(ax):
    return [text.get_text() for text in ax.get_legend().get_texts()]


def test_figures(surface5):
    logarithmic, plain = (figure.axes[0] for figure in surface5._draw(Figure, "A title"))
    for ax in (logarithmic, plain):
        assert (
            ax.figure.get_suptitle() == "A title"
            and f"{surface5.estimate.ler:.3g} [" in ax.get_title(loc="left")
            and ax.get_xlabel() == "number of faults n"
        )
        # points with error bars: sampled ones, and those of the method for rare failures
        assert len(ax.containers) == 2
        assert {"95 % of the logical errors", "fitted curve", "sampled"} < set(
            texts(ax)
        ) and "extrapolated" not in texts(ax)
    assert logarithmic.get_ylabel() == "log(0.5 / f - 1)" and plain.get_ylim()[0] == 0
    assert surface5._draw(Figure, None)[0].get_suptitle() == "d = 5"


def test_a_figure_without_a_curve():
    ax = Figure().subplots()
    draw_scurve(ax, [], ScurveModel(), logarithmic=False)
    stratum = Stratum(4, 0.2, 0.1, 0.3, 100, 20, "sampled")
    # the picture ends before these n
    draw_scurve(ax, [stratum], ScurveModel(), logarithmic=True, critical=(9, 12))
    assert len(ax.containers) == 1 and texts(ax) == ["sampled"]
    never, exact = (
        Stratum(3, 0.0, 0.0, 0.1, 35, 0, "sampled"),
        Stratum(1, 0.0, 0.0, 0.0, source="enumerated"),
    )
    # no failure in 35 shots says something, too
    for logarithmic, limit in ((False, 0.1), (True, np.log(0.5 / 0.1 - 1))):
        ax = Figure().subplots()
        draw_scurve(ax, [exact, never, stratum], ScurveModel(), logarithmic=logarithmic)
        (bars,) = ax.containers[0].lines[2]
        three, four = (np.array(bar) for bar in bars.get_segments())
        low, high = sorted(ax.get_ylim())
        assert (
            three[0, 0] == 3
            and four[0, 0] == 4
            and three[:, 1].max() >= (high if logarithmic else 0.1)
            and three[:, 1].min() == pytest.approx(limit if logarithmic else 0)
            and low <= limit <= high
        )
    ax = Figure().subplots()
    single, often = (
        Stratum(5, 1.0, 0.025, 1.0, 1, 1, "sampled"),
        Stratum(9, 0.4, 0.35, 0.45, 400, 160, "sampled"),
    )
    # one shot says nearly nothing: it is not shown, and the picture does not end there
    draw_scurve(ax, [stratum, single, often], ScurveModel(), logarithmic=False)
    assert (
        ax.containers[0].lines[0].get_xdata().tolist() == [4, 9]
        and texts(ax) == ["sampled"]
        and ax.get_xlim()[1] > 9
    )
    ax = Figure().subplots()
    # there is nothing better
    draw_scurve(
        ax, [Stratum(5, 0.5, 0.01, 0.99, 2, 1, "sampled")], ScurveModel(), logarithmic=False
    )
    assert ax.containers[0].lines[0].get_xdata().tolist() == [5] and texts(ax) == ["sampled"]
    curve, n = ScurveModel(t=5), np.array([8, 12, 20])
    curve.fit(n, [0.01, 0.1, 0.3], [1000] * 3, [10, 100, 300])
    assert curve.is_fitted
    draw_scurve(ax, [stratum], curve, logarithmic=False)  # it begins where the data end
    assert "fitted curve" not in texts(ax)


def test_the_figure_reaches_down_to_the_faults_that_matter():
    """Most of the logical errors come from n = 4 to 9, and nothing was measured below 12."""
    curve, n, f = ScurveModel(t=2), np.array([12, 15, 20]), np.array([0.01, 0.03, 0.12])
    curve.fit(n, f, [1000] * 3, (1000 * f).astype(int))
    ax = Figure().subplots()
    draw_scurve(
        ax,
        [
            Stratum(int(i), x, 0.8 * x, 1.2 * x, 1000, int(1000 * x), "sampled")
            for i, x in zip(n, f)
        ],
        curve,
        logarithmic=True,
        critical=(4, 9),
    )
    dashed, solid = (
        next(line.get_xdata() for line in ax.lines if line.get_label() == name)
        for name in ("extrapolated", "fitted curve")
    )
    assert dashed.tolist() == list(range(3, 13)) and solid[0] == 12
    assert (
        ax.get_ylim()[1] == pytest.approx(np.log(0.5 / curve.predict(4) - 1) + 2)
        and ax.get_ylim()[1] > np.log(0.5 / 0.01 - 1) + 3
    )


def test_a_figure_of_hundreds_of_strata():
    """They do not hide each other, nor the curve, nor those that were sampled."""
    f = 0.5 / (1 + np.exp(-(np.arange(401) - 200) / 20))
    strata = [
        Stratum(
            n,
            x,
            0.9 * x,
            1.1 * x,
            *((1000, round(1000 * x), "sampled") if n > 150 and n % 25 == 0 else (0, 0, "ladder")),
        )
        for n, x in enumerate(f)
        if n >= 9
    ]
    ax = Figure().subplots()
    draw_scurve(ax, strata, ScurveModel(), logarithmic=True)
    sampled, ladder = (bars.lines[0].get_xdata().tolist() for bars in ax.containers)
    assert (
        sampled == [175, 200, 225, 250, 275]
        and ladder[0] == 9
        and 270 < ladder[-1] <= 278
        and ax.get_xlim()[1] == 279
    )
    assert 40 < len(ladder) <= 50 and max(np.diff(ladder)) < 10


def test_the_files(clock, tmp_path, capsys):
    """TB-21: they go where the caller wants, and the log contains the same numbers as the result."""
    scaler = Scaler(time_budget=2, seed=1)
    name = str(tmp_path / "new folder" / "run_")
    scaler.calculate_LER_from_file(CODES / "surface/surface3", 1e-3, 3, name, "Surface code")
    assert sorted(path.name for path in (tmp_path / "new folder").iterdir()) == [
        "run_final.pdf",
        "run_final_Scurve.pdf",
        "run_iteration_log.json",
    ]
    assert (
        all(
            (tmp_path / "new folder" / name).read_bytes().startswith(b"%PDF")
            for name in ("run_final.pdf", "run_final_Scurve.pdf")
        )
        and "run_final.pdf" in capsys.readouterr().out
    )
    log = json.loads(Path(name + "iteration_log.json").read_text())
    assert set(log) == {
        "circuit_info",
        "model_info",
        "final_results",
        "final_weight_distribution",
        "iterations",
    }
    info, final = log["circuit_info"], log["final_results"]
    assert (
        info["code_distance"],
        info["error_rate"],
        info["num_noise"],
        info["num_detector"],
        info["t"],
    ) == (3, 1e-3, 585, scaler._num_detector, 1)
    assert info["w_err"] == info["w_min"] == 2 < info["w_max"] < info["w_sat"] < 30
    assert (final["ler"], final["low"], final["high"]) == (
        scaler.estimate.ler,
        scaler.estimate.low,
        scaler.estimate.high,
    ) and final["extrapolated_ler"] == scaler.extrapolation.ler
    strata = log["final_weight_distribution"]
    assert (
        strata["0"]["p_w"] == 0 and strata["2"]["low"] <= strata["2"]["p_w"] <= strata["2"]["high"]
    )
    assert (
        log["iterations"] == json.loads(json.dumps(scaler.get_iteration_log()))
        and log["model_info"]["parameters"] == scaler.get_model().get_params()
    )


def test_the_files_have_the_best_value_of_a_stratum_that_was_measured_twice(surface5, tmp_path):
    known = surface5._strata
    surface5._strata = Strata(
        (*known.strata, Stratum(5, 0.1, 0.01, 0.19, 10, 1, "sampled")), known.spectrum
    )
    surface5._save(str(tmp_path / "x_"), None)
    log = json.loads((tmp_path / "x_iteration_log.json").read_text())["final_weight_distribution"]
    assert log["5"]["p_w"] == known.best[5].f < 0.02 and list(log) == [str(n) for n in known.best]
    points = [
        xy
        for bars in surface5._draw(Figure, None)[1].axes[0].containers
        for xy in bars.lines[0].get_xydata().tolist()
    ]
    assert [f for n, f in points if n == 5] == [known.best[5].f]


# Single strata, profiles


def test_shots_with_a_given_number_of_faults():
    scaler = Scaler(error_rate=0.01, seed=1)
    with pytest.raises(RuntimeError, match="parse_from_file"):
        scaler.calc_logical_error_rate_with_fixed_w(10, 1)
    scaler.parse_from_file(
        "R 0 1 2\nREPEAT 2 {\n H 0 1\n}\nM 0 1 2\nDETECTOR rec[-3] rec[-2]\nOBSERVABLE_INCLUDE(0) "
        "rec[-3]"
    )
    # places of uniform noise: four gates and three measurements
    assert (scaler._num_noise, scaler._num_detector) == (7, 1)
    assert scaler.calc_logical_error_rate_with_fixed_w(1, 0) == 0
    for shots, w in ((0, 1), (10, -1), (10.0, 1), (10, 1.5), ("10", 1)):
        with pytest.raises(ValueError, match="positive integer"):
            scaler.calc_logical_error_rate_with_fixed_w(shots, w)
    f = Exact(scaler._experiment).f(3)
    for n in (1, 2, 3):
        assert scaler.calc_logical_error_rate_with_fixed_w(20_000, n) == pytest.approx(
            f[n], abs=0.02
        )


def test_a_circuit_that_is_refused_leaves_nothing_of_the_last_one(tmp_path):
    scaler = Scaler(error_rate=0.01)
    scaler.calculate_LER_from_file(repetition(3, 2, 0.01))
    scaler.get_profile()
    with pytest.raises(FileNotFoundError):
        scaler.parse_from_file(tmp_path / "missing.stim")
    assert (
        scaler.estimate is None
        and scaler.get_iteration_log() == []
        and not scaler.get_model().is_fitted
    )
    with pytest.raises(RuntimeError):
        scaler.get_profile()


def test_a_decoder_that_was_made_for_other_noise():
    """SC-03: made for p = 0.1, it misjudges rare faults, and one fault can cause a failure.

    The profile used to say that this never happens.
    """
    circuit = stim.Circuit.from_file(CODES / "small/surface3r1")
    decoder = Decoder(SIDNoiseModel(0.1).apply(circuit))
    truth = [
        Exact(Experiment(SIDNoiseModel(p).apply(circuit), decoder)).ler() for p in (1e-4, 1e-2)
    ]
    curve = Scaler(time_budget=2, seed=1).calculate_LER_curve_from_file(
        circuit, [1e-4, 1e-2], 3, decoder_reference_p=0.1
    )
    np.testing.assert_allclose(curve.ler, truth, rtol=1e-6)


@pytest.mark.parametrize("name", ["uniform", "SI1000"])
def test_profiles_that_were_sampled(name, clock, no_exact_answers, monkeypatch):
    """From a hundredth to twenty times the noise, 95 % intervals contain the truth, and nothing is
    taken from the curve.
    """
    monkeypatch.setattr(sys.modules[Scaler.__module__], "SMALL", 0)
    model = {"uniform": SIDNoiseModel, "SI1000": SI1000NoiseModel}[name](2e-3)
    referee, scales, inside = (
        Exact(Experiment(model.apply(PLAIN))),
        np.array([0.01, 0.1, 1, 10]),
        [],
    )
    for seed in range(4):
        profile = Scaler(time_budget=10, seed=seed).profile_from_file(
            PLAIN, **({"decoder_reference_p": 2e-3} if name == "uniform" else {"noise": model})
        )
        assert profile.metadata["method"] in ("ladder", "stratified") and profile.max_scale >= 20
        curve = profile.curve(scale=scales)
        assert (curve.modeled_ler < 1e-3 * curve.ler).all()
        inside.append(
            [low <= referee.ler(s) <= high for s, low, high in zip(scales, curve.low, curve.high)]
        )
    assert np.mean(inside) >= 0.85, inside


def test_profiles_of_unusual_circuits(monkeypatch):
    """With leakage there is no ladder, so the strata are sampled one by one.

    Post-selection and 50,000 faults in a shot are refused.
    """
    scaler, at = StratifiedScurveLERcalc(sampleBudget=20_000, seed=1), np.array([1.0, 0.1])
    curve = scaler.profile_from_file(INPUTS["leakage"][0], decoder_reference_p=None).curve(scale=at)
    # at s times the noise nothing leaks with probability 0.8^s, and the bit flips with (1 - 0.8^s)
    # / 2
    truth = (1 - 0.64**at) / 2
    assert (
        scaler.estimate.method == "stratified"
        and (np.abs(np.log(curve.ler / truth)) < 2 * np.log(curve.high / curve.low)).all()
        and (curve.high < 1.2 * curve.low).all()
    )
    for refuses in (scaler, Scaler(time_budget=0.1)):
        with pytest.raises(ValueError, match="too many for strata"):
            refuses.profile_from_file(
                INPUTS["50,000 faults in a shot"][0], decoder_reference_p=None
            )
    with pytest.raises(ValueError, match="post-selection"):
        scaler.profile_from_file(
            Experiment(repetition(3, 2, 0.01), postselect=(0,)), decoder_reference_p=None
        )
    # instead of 4000: as if this small circuit were large
    monkeypatch.setattr(sys.modules[Scaler.__module__], "MANY", 5)
    scaler.profile_from_file(PLAIN, decoder_reference_p=0.005)
    assert scaler.estimate.max_scale == pytest.approx(0.99 * 5)


def test_a_profile_without_a_ladder(clock, monkeypatch):
    """If the ladder refuses, the strata are sampled one by one."""
    measure, tried = Scaler._measure, []

    def refuse(self, seconds, method, **options):
        tried.append(method)
        if method == "ladder":
            raise ValueError("no ladder here")
        return measure(self, seconds, method=method, **options)

    monkeypatch.setattr(Scaler, "_measure", refuse)
    monkeypatch.setattr(sys.modules[Scaler.__module__], "SMALL", 0)  # no exact answers
    profile = Scaler(time_budget=10, seed=1).profile_from_file(PLAIN, decoder_reference_p=2e-3)
    assert tried == ["ladder", "stratified"] and profile.metadata["method"] == "stratified"
    curve = profile.curve(2e-3)
    assert curve.low < Exact(Experiment(SIDNoiseModel(2e-3).apply(PLAIN))).ler() < curve.high


def test_a_profile_needs_time(clock, monkeypatch):
    """For a large code and a short time there is no ladder, and the strata may not show a single
    failure. Then an error says how much time it takes.
    """

    def refuse(*_, **__):
        raise TooLittleTime("the ladder", 100)

    monkeypatch.setitem(auto.METHODS, "ladder", refuse)
    clock.cost, rare, common = 3e-3, repetition(15, 2, 1e-5), repetition(5, 2, 0.005)
    with pytest.raises(ValueError, match="no failure was seen in this time.* 130 s"):
        Scaler(time_budget=30, seed=1).profile_from_file(rare, decoder_reference_p=None)
    with pytest.raises(
        ValueError,
        match=r"no profile was measured: the ladder needs about \d+ s .*; stratified sampling needs about \d+ s",
    ):
        Scaler(time_budget=0.3, seed=1).profile_from_file(rare, decoder_reference_p=None)
    profile = Scaler(time_budget=30, seed=1).profile_from_file(common, decoder_reference_p=None)
    assert profile.metadata["method"] == "stratified" and profile.failure_counts.any()


def test_the_profile_behind_a_result(surface5):
    """For the noise of the measurement it repeats the result, and its interval."""
    curve, e = surface5.get_profile().curve(1e-3), surface5.estimate
    assert curve.scale == 1 and (curve.ler, curve.low, curve.high) == pytest.approx(
        (e.ler, e.low, e.high), rel=1e-6
    )


def test_the_profile_behind_monte_carlo(clock, monkeypatch):
    """Then f(n) comes from the strata for the curve, and the rest is marked as modeled."""
    choose = Scaler._measure
    monkeypatch.setattr(
        Scaler, "_measure", lambda self, seconds: choose(self, seconds, method="monte_carlo")
    )
    circuit, scaler = surface(3, 1, 0.05).without_noise(), Scaler(time_budget=20, seed=1)
    scaler.calculate_LER_from_StabCode(
        SimpleNamespace(stimcirc=circuit, construct_circuit=lambda: None, d=3), SIDNoiseModel(0.05)
    )
    assert scaler.estimate.method == "monte_carlo"
    profile, truth = scaler.get_profile(), Exact(Experiment(SIDNoiseModel(0.05).apply(circuit)))
    # SIDNoiseModel is the uniform noise with a p
    assert (
        profile.reference_p == 0.05
        and profile.metadata["code_distance"] == 3
        and profile.modeled_weights.any()
    )
    curve = profile.curve([0.05, 0.02])
    for ler, low, high, s in zip(curve.ler, curve.low, curve.high, curve.scale):
        assert low < truth.ler(s) < high and ler == pytest.approx(truth.ler(s), rel=0.15)


# Relatives


def test_another_decoder(tmp_path):
    """SC-13, SC-14: ScalerLDPC ignored the argument `decoder`, and used the decoder of the first
    circuit for all others.
    """
    circuits = [repetition(3, 2, 0.01), repetition(3, 3, 0.02)]
    for make in (Scaler, ScalerLDPC, StratifiedLERcalc, StratifiedScurveLERcalc):
        calculator = make(decoder=Quiet(), seed=1)
        for circuit in circuits:
            calculator.calculate_LER_from_file(circuit)
            assert agrees(calculator, Exact(Experiment(circuit, Quiet())).ler())
    with pytest.raises(ValueError, match="only the decoder BP\\+OSD has this setting"):
        ScalerLDPC(decoder="pymatching", max_bp_iters=5)


def test_belief_propagation(clock):
    pytest.importorskip("stimbposd")
    circuits = [repetition(3, 2, 0.01), repetition(3, 3, 0.02)]
    for options, name in ({}, "BP+OSD"), ({"max_bp_iters": 5}, "BPOSD"):
        scaler = ScalerLDPC(time_budget=2, seed=1, **options)
        for circuit in circuits:
            scaler.calculate_LER_from_file(circuit)
            assert scaler.estimate.decoder == name
            # as good as matching, or nearly so
            assert scaler.estimate.ler == pytest.approx(Exact(Experiment(circuit)).ler(), rel=0.2)
        assert scaler.get_decoder_params() == (
            {"max_bp_iters": 5, "bp_method": "product_sum", "osd_method": "osd0", "osd_order": 0}
            if options
            else {}
        )
    scaler.set_decoder_params(osd_method="osd_cs", osd_order=7)
    assert (
        scaler.get_decoder_params()
        == {"max_bp_iters": 5, "bp_method": "product_sum", "osd_method": "osd_cs", "osd_order": 7}
        == scaler._decoder.keywords
    )


def test_circuits_that_matching_cannot_decode(clock):
    """SC-25, SC-26: the color code with d = 7 and the bicycle code of the README ended in "No
    successful fit". This is a small bicycle code, [[18,4,4]].
    """
    circuit = SIDNoiseModel(1e-3).apply(bicycle_code(3, 3, "1 + x + y", "1 + y + x^2 y").memory(2))
    for scaler in Scaler(time_budget=10, seed=1), ScalerLDPC(time_budget=10, seed=2):
        scaler.calculate_LER_from_file(circuit)
        # from 6 10^7 ordinary shots
        assert (
            scaler.estimate.decoder == "BP+OSD" and abs(z(scaler.estimate, 1.740e-3, 0.003)) < 3.5
        )
        # from only 10^4
        assert (
            scaler.get_model().is_fitted
            and scaler.get_model().saturation == 15 / 16
            and 1 / 3 < scaler.extrapolation.ler / 1.740e-3 < 3
        )


def test_the_older_name():
    assert (
        issubclass(ScalerOptimized, Scaler)
        and ScalerOptimized(0.01, seed=1).calculate_LER_from_file(
            repetition(3, 2, 0.01).without_noise()
        )
        > 0
    )


def test_the_names_of_older_scripts():
    """The classes are in modules of the same name. Both ways to import them give the class."""
    import scalerqec.Stratified.Scaler
    from scalerqec.Stratified.ScalerLDPC import ScalerLDPC as ldpc
    from scalerqec.Stratified.ScalerOptimized import ScalerOptimized as optimized

    assert (
        scalerqec.Stratified.Scaler is Scaler
        and ldpc is ScalerLDPC
        and optimized is ScalerOptimized
    )
    assert issubclass(ldpc, Scaler) and issubclass(optimized, Scaler)


def test_options_that_do_nothing_any_more_say_so():
    with pytest.warns(DeprecationWarning, match="num_subspace has no effect"):
        StratifiedLERcalc(num_subspace=5)
    with pytest.warns(DeprecationWarning) as said:
        StratifiedScurveLERcalc(k_range=3, beta=4)
    assert [str(w.message).split()[0] for w in said] == ["k_range", "beta"]
    for make in (StratifiedLERcalc, StratifiedScurveLERcalc):
        with pytest.raises(ValueError, match="sampleBudget"):
            make(sampleBudget=0)
        with pytest.raises(ValueError, match="error_rate must be a probability"):
            make("surface3.stim")


def test_a_given_number_of_shots(tmp_path, capsys):
    """SC-17, SC-19: the older class for S-curves left out all strata outside of three standard
    deviations, and its budget was a rough hint.
    """
    truth = 2.248e-3
    scaler = StratifiedScurveLERcalc(1e-3, sampleBudget=30_000, seed=1)
    scaler.calculate_LER_from_file(
        CODES / "surface/surface3", codedistance=3, figname=str(tmp_path / "x")
    )
    assert (
        abs(z(scaler.estimate, truth, 0.008)) < 4
        and scaler.get_model().is_fitted
        and (tmp_path / "xfinal.pdf").exists()
    )
    assert (
        18_000 < scaler.estimate.shots < 33_000
        and f"It took {scaler.estimate.shots} shots, and 30000 were allowed"
        in capsys.readouterr().out
    )
    calculator = StratifiedLERcalc(1e-3, sampleBudget=10_000, seed=1)
    calculator.calculate_LER_from_file(CODES / "surface/surface3", repeat=3)
    assert (
        abs(z(calculator.estimate, truth, 0.008)) < 4
        and 25_000 < calculator.estimate.shots < 40_000
    )
    assert "3 x 10000 shots" in capsys.readouterr().out


def test_figures_on_the_screen(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    shown, before = [], plt.get_fignums()
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.get_fignums()))
    scaler, code = StratifiedScurveLERcalc(sampleBudget=3000, seed=1), RepetitionCode(3, 2)
    scaler.calculate_LER_from_StabCode(code, SIDNoiseModel(0.01))
    assert len(shown[0]) == len(before) + 2 and plt.get_fignums() == before
    scaler.calculate_LER_from_StabCode(
        code, SIDNoiseModel(0.01), str(tmp_path / "x"), savefigure=True
    )
    assert len(shown) == 1 and (tmp_path / "xfinal.pdf").exists()
    with pytest.raises(ValueError, match="figname"):
        scaler.calculate_LER_from_StabCode(code, SIDNoiseModel(0.01), savefigure=True)
