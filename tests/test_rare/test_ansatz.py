"""S-curves through measured strata: the fits must find the parameters, and the result must say what
it extrapolates.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec import SD6NoiseModel, SIDNoiseModel
from scalerqec.inputs import experiment as from_file
from scalerqec.leakage import experiment as leaking
from scalerqec.QEC.ldpc import bicycle_code
from scalerqec.rare import Exact, Experiment, ansatz, min_weight
from scalerqec.rare.ansatz import FORMS, Fit, fit
from scalerqec.rare.strata import Run

from .small import Quiet, SlowComputer, generated, repetition, surface

ansatz_module = sys.modules["scalerqec.rare.ansatz"]
TRUE = {"f2": [np.log(1e-4)], "f3": [np.log(1e-4), 2.6], "f5": [np.log(1e-4), 4.5, 1.5]}


@pytest.mark.parametrize("form", FORMS)
def test_fits_find_the_true_parameters(form):
    """100 samples with about 1000 failures per stratum: no bias, and the fit describes the data."""
    n, truth = (
        np.array([5, 6, 8, 11, 15, 20, 27, 36]),
        Fit(form, 3, 0.5, np.array(TRUE[form]), np.array(14.0), np.array(0.0), 0),
    )
    f = truth.f(n)
    shots = np.ceil(1000 / f).astype(int)
    failures = np.random.default_rng(1).binomial(shots, f, (100, len(n)))
    many = fit(n, shots, failures, form, onset=3)
    assert many.deviance.mean() == pytest.approx(many.freedom, rel=0.35)
    low = np.array([3, 4])  # where nothing was measured
    ratio = many.f(low) / truth.f(low)
    assert np.abs(np.median(ratio, axis=0) - 1).max() < (0.15 if form == "f5" else 0.04)
    one = fit(n, shots, failures[0], form, onset=3)
    np.testing.assert_allclose(one.f(n), many.f(n)[0], rtol=1e-6)
    assert one.quality > 1e-3 and (one.f(np.array([0, 1, 2])) == 0).all() and one.f(5000) <= 0.5


def test_forms_as_published():
    """Equation 10 of arXiv:2511.15177 with a = 1/2: below saturation f is a power law, above it is
    1/2.
    """
    log_f0, onset = np.log(1e-6), 4
    simple = Fit("f2", onset, 0.5, np.array([log_f0]), np.array(1.0), np.array(0.0), 0)
    n = np.array([3, 4, 8, 1000])
    np.testing.assert_allclose(
        simple.f(n),
        [0, 0.5 * (1 - np.exp(-2e-6)), 0.5 * (1 - np.exp(-2e-6 * 2**4)), 0.5],
        rtol=1e-9,
    )


def test_wrong_form_is_noticed():
    n = np.arange(4, 30, 2)
    f = 0.5 * (1 - np.exp(-2e-4 * n**1.5 * np.where(n > 14, 5, 1)))
    shots = np.ceil(3000 / f).astype(int)
    assert all(fit(n, shots, np.round(shots * f), form, onset=2).quality < 1e-3 for form in FORMS)


def test_the_result_and_the_published_forms():
    experiment = Experiment(surface(5, 5, 1e-3))
    result = ansatz(experiment, shots=60_000, scales=(1.0, 0.1), seed=1)
    assert (
        "it was fitted to all numbers of faults that matter" in result.warnings[0]
        and "not looked for" not in result.warnings[0]
        and min(x.n for x in result.strata if x.f) == 3
    )
    assert (
        result.details["onset"] == 3
        and set(result.details["forms"]) == {"onset", *FORMS}
        and result.spectrum is None
    )
    # from the other methods
    assert (
        result.low < 1.32e-4 < result.high and result.at(0.1).low < 1.358e-7 < result.at(0.1).high
    )
    assert result.details["forms"]["onset"] == [
        (scale, *[getattr(result.at(scale), x) for x in ("ler", "low", "high")])
        for scale in (1.0, 0.1)
    ]
    f2, onset = (
        {scale: ler for scale, ler, *_ in result.details["forms"][form]} for form in ("f2", "onset")
    )
    # the published power law is too high there
    assert f2[0.1] > 1.4 * 1.357e-7 and 0.8 < onset[0.1] / 1.357e-7 < 1.25


@pytest.mark.parametrize(
    ("circuit", "truth", "half"),
    [
        # 1 % of the shots fail with 13 faults
        (lambda: surface(9, 9, 1e-3), (2.089e-6, 1.906e-11), 5),
        # nothing tells here how many faults can fail
        (
            lambda: SIDNoiseModel(1e-3).apply(bicycle_code("[[72,12,6]]").memory(6, detectors="Z")),
            (1.97e-4, 1.25e-7),
            None,
        ),
    ],
    ids=["surface code", "bicycle code"],
)
def test_the_curve_is_right_about_strata_that_it_does_not_see(circuit, truth, half):
    """The truth comes from `monte_carlo`, `ladder`, `splitting` and `min_weight`.

    (An earlier version took the smallest number of faults with which failures were seen for the
    onset. For a bicycle code it gave 0.05 times the truth, with an interval of 8 %.)
    """
    result = ansatz(Experiment(circuit()), shots=100_000, scales=(1.0, 0.1), seed=2)
    assert all(
        result.at(scale).low < x < result.at(scale).high for scale, x in zip((1.0, 0.1), truth)
    )
    assert 0.5 < result.ler / truth[0] < 2 and result.high < 4 * result.low
    assert all("this is an extrapolation" in result.at(scale).warnings[0] for scale in (1.0, 0.1))
    assert result.details["onset"] == (half or result.details["onset"]) and bool(
        result.details["curve"].rivals
    ) == (half is None)
    # failures were seen for the last number of faults that was tried, too: it got 30 % of the shots
    first, *others = [x for x in result.strata if x.shots]
    assert first.n == others[0].n - 1 and first.shots == pytest.approx(
        0.3 / 0.7 * sum(x.shots for x in others), rel=0.01
    )


@pytest.mark.parametrize(
    "circuit",
    [repetition(17, 17, 1e-3), generated("surface_code:unrotated_memory_z", 7, 7, 1e-3)],
    ids=["repetition code", "unrotated surface code"],
)
def test_the_first_strata_of_codes_with_few_shortest_chains(circuit):
    """An earlier version was too high by a factor of 12 to 15 for the repetition code, and its
    interval began at 5 times the truth.
    """
    experiment, scales = Experiment(circuit), (1.0, 0.1, 0.01)
    result = ansatz(experiment, shots=60_000, scales=scales, seed=1)
    truth = min_weight(experiment, shots=20_000, scales=scales, seed=1)
    for scale in scales:
        here, right = result.at(scale), truth.at(scale).ler
        assert here.low < right < here.high and 0.4 < here.ler / right < 2.5
    assert not any("were not counted" in w for w in result.warnings)


def test_a_curve_says_if_the_smallest_sets_were_not_counted():
    """In the square code, a fault can flip more than two detectors."""
    square = Path(__file__).parents[2] / "stimprograms" / "square" / "square5"
    result = ansatz(from_file(square, 1e-3), shots=30_000, seed=1)
    assert any(
        "smallest sets of faults that can fail were not counted" in w for w in result.warnings
    )


def test_failures_before_the_curve_begins():
    """An error that no detector sees fails alone, but it is rare.

    The curve begins with two faults, and what is known about one fault is added.
    """
    hidden = "X_ERROR(2e-4) 99\nM 99\nOBSERVABLE_INCLUDE(0) rec[-1]"
    experiment = Experiment(f"{surface(3, 2, 1e-3)}\n{hidden}")
    result, exact = ansatz(experiment, shots=100_000, scales=(1.0, 0.1), seed=1), Exact(experiment)
    assert result.details["onset"] == 2 and result.strata[0].n == 1 and result.strata[0].f > 0
    for at, truth in ((result.at(s), exact.ler(s)) for s in (1.0, 0.1)):
        assert at.low < truth < at.high < 1.2 * at.ler and at.ler == pytest.approx(truth, rel=0.05)


def test_pairs_of_faults_that_correlated_matching_gets_wrong():
    """With d = 5 the curve begins with three faults. But this decoder fails for one of 24,000 pairs,
    and at a hundredth of the noise these are 90 % of the logical error rate. The samples have none.
    """
    circuit = SD6NoiseModel(1e-3).apply(surface(5, 5, 1e-3).without_noise())
    result = ansatz(
        Experiment(circuit, "correlated"), shots=60_000, scales=(1.0, 0.1, 0.01), seed=1
    )
    # `ladder`, within 2, 10 and 20 %
    for scale, truth in ((1.0, 3.38e-4), (0.1, 6.48e-7), (0.01, 3.88e-9)):
        here = result.at(scale)
        assert here.low < truth < here.high
        assert "Failures of 2 faults were not looked for" in here.warnings[0]
        assert "all numbers of faults that matter" not in here.warnings[0]


def test_a_rare_fault_does_not_tell_where_the_curve_begins():
    """In this code, a rare error fails alone.

    The others fail four at a time, and only shots with more of them are frequent enough to be
    counted.
    """
    hidden = "X_ERROR(1e-6) 999\nM 999\nOBSERVABLE_INCLUDE(0) rec[-1]"
    for seed in (1, 7):  # failures with four faults are seen for one of them, and not for the other
        result = ansatz(
            Experiment(f"{surface(7, 7, 1e-3)}\n{hidden}"),
            shots=300_000,
            scales=(1.0, 0.1),
            seed=seed,
        )
        (first, second, *_), curve = [x.n for x in result.strata if x.f], result.details["curve"]
        assert (
            curve.t == 3
            and curve.misfit < 2
            and first == 1
            and second == {1: 4, 7: 5}[seed]
            and "some faults are much rarer" in result.warnings[-1]
        )
        assert (
            f"it comes from fewer than {second} faults"
            if second > 4
            else "fitted to 4 faults and more. Failures of 2 to 3 faults were not looked for"
        ) in result.warnings[0]
        # `ladder`
        assert (
            result.low < 1.87e-5 < result.high
            and result.at(0.1).low < 1.017e-7 < result.at(0.1).high
        )


def test_a_code_that_leaks():
    """There is no table of the faults in a circuit with leakage.

    So nothing is computed beforehand, and the curve may begin anywhere.
    """
    lines = str(surface(3, 3, 1e-3).flattened()).split("\n")
    for i, (name, *q) in enumerate(line.split(" ") for line in lines):
        if name == "CX":  # the partner of a leaked qubit becomes completely random
            pairs = " ".join(f"{a} {b} {b} {a}" for a, b in zip(q[::2], q[1::2]))
            lines[i] += (
                f"\nLEAKAGE_INTERACTION(0.25, 0.25, 0.25, 0) {pairs}\nLEAKAGE(1e-4) {' '.join(q)}"
            )
    result = ansatz(leaking("\n".join(lines)), shots=400_000, scales=(1.0, 0.3), seed=1)
    # one leaked qubit is enough
    assert (
        result.details["onset"] == 2 and result.strata[0].n == 1 and result.strata[0].failures > 100
    )
    # `stratified`, 0.3 %
    for at, truth in ((result.at(1.0), 1.523e-3), (result.at(0.3), 2.699e-4)):
        assert at.low < truth < at.high < 1.2 * at.ler and at.ler == pytest.approx(truth, rel=0.08)


def test_most_of_the_time_goes_into_the_final_shots(monkeypatch):
    result, used = SlowComputer(monkeypatch, surface(5, 5, 2e-3)).seconds(ansatz, seconds=60)
    sampled = [x for x in result.strata if x.shots]
    assert (
        57 < used < 63
        and min(x.n for x in sampled) == 3
        and 0.8 < sum(x.shots for x in sampled) / result.shots < 0.95
    )


def test_a_busy_computer_is_no_property_of_the_code(monkeypatch):
    """The time is over before the numbers of faults that often fail are found: once this was
    "failures stay rare, however many faults there are".
    """
    computer, affordable = SlowComputer(monkeypatch, surface(5, 5, 2e-3)), Run.affordable

    def busy(run, seconds):
        possible = affordable(run, seconds)
        computer.now += seconds
        return possible

    monkeypatch.setattr(Run, "affordable", busy)
    with pytest.raises(ValueError, match="more time"):
        ansatz(computer.experiment, seconds=60)


class ThreeOfFive:
    """Nine rows of five bits: wrong if three bits of a row are flipped."""

    def decode_batch(self, det):
        return (
            (det.reshape(len(det), 9, 5).sum(axis=2) >= 3)
            .any(axis=1, keepdims=True)
            .astype(np.uint8)
        )


def test_a_decoder_that_fails_without_any_help():
    """No fault flips the observable, so for matching there is no fault at all."""
    p, bits = 0.01, "".join(f"DETECTOR rec[{q - 46}]\n" for q in range(45))
    circuit = stim.Circuit(
        f"X_ERROR({p}) {' '.join(map(str, range(45)))}\nM "
        f"{' '.join(map(str, range(46)))}\n{bits}OBSERVABLE_INCLUDE(0) rec[-1]"
    )
    row = 10 * p**3 * (1 - p) ** 2 + 5 * p**4 * (1 - p) + p**5
    result = ansatz(Experiment(circuit, ThreeOfFive()), shots=20_000, seed=1)
    assert result.low <= 1 - (1 - row) ** 9 <= result.high


def test_what_the_ansatz_refuses():
    with pytest.raises(ValueError, match="with post-selection"):
        ansatz(Experiment(surface(3, 2, 1e-2), postselect=(0,)))
    with pytest.raises(
        ValueError, match="f\\(n\\) was measured for 1, 3 faults, and that is no S-curve"
    ):
        ansatz(Experiment("X_ERROR(0.02) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"), shots=5000)
    # only one of 100,000 faults flips the observable without a trace
    with pytest.raises(ValueError, match="failures stay rare"):
        ansatz(
            Experiment(
                "E(0.01) X0 X1\nX_ERROR(1e-7) 1\nM 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) "
                "rec[-1]"
            ),
            shots=5000,
        )
    with pytest.raises(ValueError, match="the onset must lie between 1 and 3"):
        ansatz(Experiment(surface(5, 2, 2e-3)), shots=20_000, onset=4)
    with pytest.raises(ValueError, match="nothing to fit"):
        ansatz(Experiment(repetition(3, 2, 1e-2).without_noise(), Quiet()))
    n, shots = np.arange(3, 9), np.full(6, 1000)
    with pytest.raises(ValueError, match="unknown form"):
        fit(n, shots, n, "S-curve")
    with pytest.raises(ValueError, match="the onset must lie between 1 and 3"):
        fit(n, shots, n, "f3", onset=4)
    with pytest.raises(ValueError, match="nothing to fit"):
        fit(n, shots, 0 * n)


def test_the_curve_of_a_small_code():
    """The drift changes fast here. An earlier version could not follow it, and was 10 % too low."""
    experiment = Experiment(repetition(7, 1, 2e-2))
    result, exact = ansatz(experiment, shots=60_000, scales=(1.0, 0.1), seed=3), Exact(experiment)
    for scale in (1.0, 0.1):
        here, truth = result.at(scale), exact.ler(scale)
        assert here.low < truth < here.high and here.ler == pytest.approx(truth, rel=0.06)
        assert not any("does not describe the data" in warning for warning in here.warnings)


def test_a_curve_says_if_it_does_not_describe_the_data():
    """A long repetition code with few rounds. The interval contains the truth nevertheless."""
    experiment = Experiment(repetition(20, 5, 1e-3))
    result = ansatz(experiment, shots=60_000, seed=1)
    assert any("the curve does not describe the data" in warning for warning in result.warnings)
    assert result.low < min_weight(experiment, shots=20_000, seed=1).ler < result.high


def test_what_is_known_already_is_not_sampled():
    """f(1), f(2), ... are computed by trying all faults if there are only few of them.

    These strata have no shots.
    """
    result = ansatz(Experiment(repetition(5, 2, 1e-2)), shots=20_000, seed=1)
    known = [x.n for x in result.strata if x.source == "enumerated"]
    assert (
        known == list(range(1, known[-1] + 1))
        and len(known) >= 2
        and all(x.shots == 0 for x in result.strata if x.n in known)
    )
    assert len({x.n for x in result.strata}) == len(result.strata) and all(
        x.shots for x in result.strata if x.n not in known
    )
