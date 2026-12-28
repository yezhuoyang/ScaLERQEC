"""MonteLERcalc and MonteLDPC: the right noise and decoder, unbiased estimates, honest intervals,
budgets.

exact_law computes the exact answers from Stim's error model. A comparison uses 4000 logical errors
and allows 4 standard deviations, which is 6 percent; a bias of 10 percent fails with probability
0.99. All seeds are fixed.
"""

import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pymatching
import pytest
import sinter
import stim
from scipy import stats

from scalerqec.bp_osd import BpOsd
from scalerqec.Monte import MonteLDPC, MonteLERcalc
from scalerqec.Monte.monteLER import count_logical_errors, with_noise
from scalerqec.QEC import NoiseModel, SD6NoiseModel, SI1000NoiseModel, SIDNoiseModel, StabCode
from tests.fair import covers

from .exact_law import exact_ler

PROGRAMS = Path(__file__).parents[2] / "stimprograms"
ERRORS = 4000


def calculator(kind=MonteLERcalc, *, seed=1, **options):
    return kind(**{"samplebudget": 10**9, "MIN_NUM_LE_EVENT": ERRORS, **options}, seed=seed)


def agrees(ler, exact, errors=ERRORS):
    return abs(ler / exact - 1) < 5 / errors**0.5


@pytest.fixture
def file(tmp_path):
    def write(text, name="circuit.stim"):
        (tmp_path / name).write_text(text)
        return str(tmp_path / name)

    return write


# A bit-flip code on qubits 0, 1, 2 with ancillas 3 and 4, one operation per line.
START = "R 0\nR 1\nR 2\nR 3\nR 4\n"
CHECKS = "CX 0 3\nCX 1 3\nCX 1 4\nCX 2 4\nM 3\nM 4\n"
END = (
    "M 0\nM 1\nM 2\nDETECTOR rec[-3] rec[-2] rec[-5]\nDETECTOR rec[-2] rec[-1] "
    "rec[-4]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
)
ONE_ROUND = START + CHECKS + "DETECTOR rec[-2]\nDETECTOR rec[-1]\n" + END
MORE = "R 3\nR 4\n" + CHECKS + "DETECTOR rec[-2] rec[-4]\nDETECTOR rec[-1] rec[-3]\n"
WITH_CZ = ONE_ROUND.replace(
    "CX 0 3\nCX 1 3\nCX 1 4\nCX 2 4", "H 3\nH 4\nCZ 0 3\nCZ 1 3\nCZ 1 4\nCZ 2 4\nH 3\nH 4"
)


def with_depolarizing(text, p):
    """DEPOLARIZE1(p) in front of every operation, written out by hand.

    The text must have one operation per line.
    """
    lines = []
    for line in text.splitlines():
        name, *qubits = line.split()
        if name in ("R", "H", "CX", "CZ", "M"):
            lines.append(f"DEPOLARIZE1({p}) " + " ".join(qubits))
        lines.append(line)
    return "\n".join(lines) + "\n"


SPELLINGS = {
    # (circuit, the same with one operation per line, p, exact logical error rate from two
    # independent programs)
    "one operation per line": (ONE_ROUND, ONE_ROUND, 0.02, 0.002688),
    "several pairs on a line": (
        ONE_ROUND.replace("CX 0 3\nCX 1 3\nCX 1 4\nCX 2 4", "CX 0 3 1 3 1 4 2 4"),
        ONE_ROUND,
        0.02,
        0.002688,
    ),
    "as Stim prints it": (str(stim.Circuit(ONE_ROUND)), ONE_ROUND, 0.02, 0.002688),
    "aliases": (
        re.sub("^([MR]) ", r"\1Z ", ONE_ROUND.replace("CX", "CNOT"), flags=re.MULTILINE),
        ONE_ROUND,
        0.02,
        0.002688,
    ),
    "tags and comments": (
        ONE_ROUND.replace("CX", "CX[a tag] ").replace("M 3\n", "M 3 # an ancilla\n"),
        ONE_ROUND,
        0.02,
        0.002688,
    ),
    "measure and reset": (ONE_ROUND.replace("M 3\nM 4", "MR 3 4"), ONE_ROUND, 0.02, 0.002688),
    "CZ data ancilla": (WITH_CZ, WITH_CZ, 0.01, 0.000691),
    "CZ ancilla data": (
        WITH_CZ.replace("CZ 0 3\nCZ 1 3\nCZ 1 4\nCZ 2 4", "CZ 3 0 3 1 4 1 4 2"),
        WITH_CZ,
        0.01,
        0.000691,
    ),
    "REPEAT": (
        ONE_ROUND.replace(END, "REPEAT 3 {\n" + MORE + "}\n" + END),
        ONE_ROUND.replace(END, 3 * MORE + END),
        0.02,
        None,
    ),
}


@pytest.mark.parametrize("text, spelled_out, p, expected", SPELLINGS.values(), ids=SPELLINGS)
def test_uniform_noise_is_put_into_the_circuit_as_written(text, spelled_out, p, expected, file):
    exact = exact_ler(with_depolarizing(spelled_out, p))
    assert expected is None or exact == pytest.approx(expected, abs=1e-6)
    path = file(text)
    assert agrees(calculator().calculate_LER_from_file(None, path, p), exact)
    assert agrees(calculator(seed=2).calculate_LER_from_my_random_sampler(10**9, path, p), exact)
    assert agrees(calculator(seed=3).calculate_LER_with_time_budget(60, path, p)["ler"], exact)
    assert agrees(
        calculator(seed=4).calculate_LER_from_stim_circuit(str(with_noise(text, p)[0])), exact
    )


def test_noise_in_the_circuit_is_used_or_replaced_but_never_mixed(file, capsys):
    own = ONE_ROUND.replace("CX 0 3", "X_ERROR(0.1) 0 1 2\nM(0.05) 3\nCX 0 3")
    path = file(own)
    calc = calculator()
    assert agrees(calc.calculate_LER_from_file(None, path), exact_ler(own))
    assert agrees(calc.calculate_LER_from_stim_circuit(own), exact_ler(own))
    assert agrees(calc.calculate_LER_from_stim_circuit(stim.Circuit(own)), exact_ler(own))
    assert capsys.readouterr().out.count("Monte Carlo of the noise in the circuit") == 3
    replaced = ONE_ROUND.replace("CX 0 3", "M 3\nCX 0 3")
    assert agrees(
        calc.calculate_LER_from_file(None, path, 0.02), exact_ler(with_depolarizing(replaced, 0.02))
    )
    assert "SIDNoiseModel, p = 0.02, INSTEAD of the noise in the circuit" in capsys.readouterr().out
    assert calc.estimate.details["noise"].endswith("INSTEAD of the noise in the circuit")
    calc.calculate_LER_from_file(None, file(ONE_ROUND), 0.02)
    assert "INSTEAD" not in capsys.readouterr().out
    for method in (
        calc.calculate_LER_from_stim_circuit,
        lambda text: calc.calculate_LER_from_file(None, file(text)),
    ):
        with pytest.raises(ValueError, match="contains no noise: give a pvalue"):
            method(ONE_ROUND)


def bit_flip_code(rounds=2):
    code = StabCode(3, 1, 3)
    code.add_stab("ZZI")
    code.add_stab("IZZ")
    code.set_logical_Z(0, "ZZZ")
    code.rounds = rounds
    return code


@pytest.mark.parametrize(
    "model, audited",
    [
        (SIDNoiseModel(0.01), 0.001379),
        (NoiseModel(0.01), 0.002574),
        (NoiseModel(0.01, p_meas=0.2), 0.117662),
        (SD6NoiseModel(0.01), None),
        (SI1000NoiseModel(0.01), None),
    ],
    ids=["SID", "gates", "bad measurements", "SD6", "SI1000"],
)
def test_a_stabilizer_code_gets_the_noise_model_it_is_given(model, audited):
    code = bit_flip_code()
    code.construct_circuit()
    exact = exact_ler(model.apply(code.stimcirc))
    if audited:
        assert exact == pytest.approx(audited, abs=1e-6)
    ler = calculator().calculate_LER_from_StabCode(bit_flip_code(), model)
    assert type(ler) is float and agrees(ler, exact)
    # A model that belongs to the code is the default, and it is never added to another one.
    code.noisemodel = model
    assert agrees(calculator(seed=2).calculate_LER_from_StabCode(code), exact)
    code.noisemodel = NoiseModel(0.05)
    assert agrees(calculator(seed=3).calculate_LER_from_StabCode(code, model, repeat=2), exact)
    assert code.noisemodel.error_rate == 0.05


def test_a_stabilizer_code_needs_a_noise_model():
    with pytest.raises(ValueError, match="noise_model"):
        MonteLERcalc().calculate_LER_from_StabCode(bit_flip_code())


class Wrapped:
    """The predictions of PyMatching in another shape, or all wrong."""

    def __init__(self, circuit, change):
        self.matching = pymatching.Matching.from_detector_error_model(
            stim.Circuit(circuit).detector_error_model()
        )
        self.change = change

    def decode_batch(self, det):
        return self.change(self.matching.decode_batch(det))


def test_every_method_uses_the_given_decoder(file):
    noisy = with_depolarizing(ONE_ROUND, 0.02)
    path, exact = file(ONE_ROUND), exact_ler(noisy)
    for change, expected in [(np.ravel, exact), (lambda x: 1 - x, 1 - exact)]:
        for kind in (MonteLERcalc, MonteLDPC):
            calc = calculator(kind, decoder=Wrapped(noisy, change))
            for ler in (
                calc.calculate_LER_from_file(None, path, 0.02),
                calc.calculate_LER_from_stim_circuit(noisy),
                calc.calculate_LER_with_time_budget(60, path, 0.02)["ler"],
                calc.calculate_LER_from_StabCode(StandIn(noisy), StandIn(noisy)),
            ):
                assert agrees(ler, expected)


class StandIn:
    """A code and a noise model in one, for a circuit that is known already."""

    noisemodel, error_rate = None, 0.02

    def __init__(self, noisy):
        self.stimcirc = stim.Circuit(noisy)

    def construct_circuit(self):
        pass

    def apply(self, circuit):
        assert circuit == self.stimcirc.without_noise()
        return self.stimcirc


def test_sinter_uses_the_given_decoder_and_the_same_circuit(file):
    path, noisy = file(ONE_ROUND), with_depolarizing(ONE_ROUND, 0.02)
    exact = exact_ler(noisy, NoDecoder())
    assert exact > 5 * exact_ler(noisy)
    calc = calculator(decoder=NoDecoder(), workers=2)
    assert agrees(
        calc.calculate_LER_from_file_sinter(20_000, path, 0.02, repeat=2), exact, 40_000 * exact
    )
    assert (
        calc.get_sample_used() == 40_000
        and calc.estimate.method == "sinter"
        and len(calc.estimate.details["runs"]) == 2
    )
    with pytest.raises(ValueError, match="no time limit"):
        MonteLERcalc(time_budget=1).calculate_LER_from_file_sinter(None, path, 0.02)


class NoDecoder:
    """Never predicts a flip."""

    def decode_batch(self, det):
        return np.zeros((len(det), 1), bool)


@pytest.mark.parametrize("wanted", [3, 20])
def test_sinter_gets_a_number_of_shots_that_does_not_depend_on_its_result(
    wanted, file, monkeypatch
):
    path, exact, asked = file(ONE_ROUND), exact_ler(with_depolarizing(ONE_ROUND, 0.1)), []

    def collect(*, tasks, max_shots, **_):
        asked.append(max_shots)
        return [
            SimpleNamespace(errors=int(rng.binomial(max_shots, exact)), shots=max_shots, discards=0)
            for _ in tasks
        ]

    rng = np.random.default_rng(1)
    monkeypatch.setattr(sinter, "collect", collect)
    lers = [
        MonteLERcalc(MIN_NUM_LE_EVENT=wanted, seed=s).calculate_LER_from_file_sinter(
            None, path, 0.1
        )
        for s in range(500)
    ]
    assert abs(np.mean(lers) / exact - 1) < 4 * np.std(lers) / exact / 500**0.5 < 0.25 / wanted**0.5
    assert 0.8 < np.median(asked) * exact / wanted < 1.6


def always_wrong(dem):
    matching = pymatching.Matching.from_detector_error_model(dem)
    return type(
        "AlwaysWrong", (), {"decode_batch": lambda self, det: 1 - matching.decode_batch(det)}
    )()


@pytest.mark.parametrize("kind", [MonteLERcalc, MonteLDPC])
def test_the_decoder_is_built_for_every_circuit_anew(kind, file):
    """The second circuit has the same number of detectors, but its observable is another qubit."""
    first, second = (
        ONE_ROUND,
        ONE_ROUND.replace("OBSERVABLE_INCLUDE(0) rec[-1]", "OBSERVABLE_INCLUDE(0) rec[-3]"),
    )
    calc = calculator(kind)
    for p, text in ((0.03, first), (0.03, second), (0.1, second)):
        noisy = with_depolarizing(text, p)
        exact = exact_ler(
            noisy,
            None if kind is MonteLERcalc else BpOsd(stim.Circuit(noisy).detector_error_model()),
        )
        assert p > 0.03 or exact == pytest.approx(0.00588, abs=2e-5)
        assert agrees(calc.calculate_LER_from_file(None, file(text), p), exact)


def bposd_for(circuit, **options):
    options = {
        **dict(max_bp_iters=20, bp_method="product_sum", osd_method="osd0", osd_order=0),
        **options,
    }
    return pytest.importorskip("stimbposd").BPOSD(
        stim.Circuit(circuit).detector_error_model(), **options
    )


# no detectors: every flip is a logical error
COIN = "R 0\nX_ERROR({}) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n"


@pytest.mark.parametrize(
    "q, wanted, budget",
    [(0.03, 5, 10**6), (0.03, 20, 10**6), (0.2, 3, 10**6), (0.03, 5, 150), (0.03, 3, 60)],
    ids=["5 errors", "20 errors", "3 errors", "5 errors or 150 shots", "3 errors or 60 shots"],
)
def test_the_estimate_is_unbiased_whatever_ends_the_runs(q, wanted, budget):
    """errors / shots would be too large by 16 percent for 5 errors and by 3.5 percent for 20
    errors.
    """
    calc = MonteLERcalc(None, budget, wanted, seed=5)
    repeat = 4000
    ler = calc.calculate_LER_from_stim_circuit(COIN.format(q), repeat=repeat)
    spread = calc.estimate.details["spread"]
    assert spread / repeat**0.5 < 0.035 * q
    assert abs(ler - q) < 4 * spread / repeat**0.5
    assert calc.get_sample_used() <= repeat * budget


def is_exact(e, errors_were_fixed):
    """Both limits leave a probability of 0.025 for a result as extreme as this one or more."""
    k, n = e.details["failures"], e.details["kept"]
    if errors_were_fixed:  # to k; then n is random
        tails = stats.nbinom.cdf(n - k, k, e.low), stats.nbinom.sf(n - k - 1, k, e.high)
    else:
        tails = stats.binom.sf(k - 1, n, e.low) if k else 0.025, stats.binom.cdf(k, n, e.high)
    return tails == pytest.approx((0.025, 0.025), rel=1e-6)


@pytest.mark.parametrize(
    "wanted, budget, repeat",
    [(20, 10**6, 1), (3, 10**6, 1), (3, 10**6, 3), (5, 200, 2), (20, 300, 1)],
)
def test_the_interval_contains_the_truth(wanted, budget, repeat):
    q, lers, hits, widths = 0.03, [], [], []
    for seed in range(400):
        calc = MonteLERcalc(None, budget, wanted, seed=seed)
        lers.append(calc.calculate_LER_from_stim_circuit(COIN.format(q), repeat=repeat))
        e = calc.estimate
        assert covers(e, lers[-1])
        error = (e.high - e.low) / 3.92
        # the mean of runs with few errors each scatters more
        if e.details["failures"] == repeat * wanted:
            error = max(error, lers[-1] * ((1 - lers[-1]) / (repeat * (wanted - 2))) ** 0.5)
        assert calc.calculate_standard_error() == pytest.approx(error, rel=1e-3)
        assert repeat > 1 or is_exact(e, e.details["failures"] == wanted)
        hits.append(e.low <= q <= e.high)
        widths.append(e.high - e.low)
    assert np.mean(hits) > 0.95 - 3 * (0.95 * 0.05 / 400) ** 0.5
    assert abs(np.mean(lers) - q) < 4 * np.std(lers) / 400**0.5  # also if several runs are combined
    errors = min(wanted, q * budget) * repeat
    assert np.median(widths) < 1.5 * 3.92 * q / errors**0.5  # and it is not wide without need


def test_the_standard_error_is_that_of_the_estimate(file):
    path = file(ONE_ROUND)
    calc = calculator()
    for repeat in (1, 4):
        ler = calc.calculate_LER_from_file(None, path, 0.1, repeat=repeat)
        shots = calc.get_sample_used()
        assert shots == calc.estimate.details["kept"] and ler == pytest.approx(
            repeat * ERRORS / shots, rel=1e-3
        )
        assert calc.calculate_standard_error() == pytest.approx(
            (ler * (1 - ler) / shots) ** 0.5, rel=0.01
        )
        assert calc.estimate.ler == ler  # asking for the error does not change the result
    # of 4 runs
    assert calc.estimate.details["spread"] == pytest.approx(
        2 * calc.calculate_standard_error(), rel=0.9
    )
    # The mean of runs with three errors each scatters 1.6 times as much as the rate of all shots
    # together, whose error was given.
    calc = MonteLERcalc(MIN_NUM_LE_EVENT=3, seed=1)
    lers, errors = [], []
    for seed in range(200):
        calc = MonteLERcalc(MIN_NUM_LE_EVENT=3, seed=seed)
        lers.append(calc.calculate_LER_from_file(None, path, 0.1, repeat=5))
        errors.append(calc.calculate_standard_error())
    assert 0.8 < np.std(lers) / np.mean(errors) < 1.15


def test_without_errors_there_is_an_upper_bound(file, capsys):
    calc = MonteLERcalc(None, 5000)
    assert calc.calculate_LER_from_file(None, file(ONE_ROUND), 1e-7, repeat=2) == 0
    assert calc.estimate.low == 0 and calc.estimate.high == pytest.approx(
        1 - 0.025 ** (1 / 10_000), rel=1e-9
    )
    assert calc.calculate_standard_error() > 0
    assert (
        "no logical error was seen: the rate is probably below `high`, and more is not known"
        in calc.estimate.warnings
    )
    out = capsys.readouterr().out
    assert (
        "95 % interval [0.00e+00, 3.69e-04]: 0 logical errors in 10000 shots" in out
        and "warning: no logical error was seen" in out
    )


@pytest.mark.parametrize("sinter", [False, True])
def test_the_estimate_is_complete(file, sinter):
    calc = MonteLERcalc(None, 20_000, 10**6, seed=1, workers=1)
    start = time.perf_counter()
    ler = (calc.calculate_LER_from_file_sinter if sinter else calc.calculate_LER_from_file)(
        None, file(ONE_ROUND), 0.01, repeat=2
    )
    e = calc.estimate
    assert 0 < e.seconds < time.perf_counter() - start
    assert (e.ler, e.method, e.shots, e.details["kept"]) == (
        ler,
        "sinter" if sinter else "monte_carlo",
        40_000,
        40_000,
    )
    assert 0 < e.decodes <= e.shots and e.std_err == calc.calculate_standard_error()


def test_what_is_printed(file, capsys):
    calc = MonteLERcalc(MIN_NUM_LE_EVENT=50, seed=1)
    ler = calc.calculate_LER_from_file(20_000, file(ONE_ROUND), 0.1, repeat=3)
    first, second, third = capsys.readouterr().out.splitlines()
    assert (
        first
        == "Monte Carlo of SIDNoiseModel, p = 0.1, decoder PyMatching: 3 runs, each up to 50 logical errors or 20000 shots"
    )
    e = calc.estimate
    shots = calc.get_sample_used()
    assert second.startswith(
        f"  LER = {ler:.3e}, 95 % interval [{e.low:.2e}, {e.high:.2e}]: 150 logical errors in "
        f"{shots} shots, "
    )
    assert (
        third == f"  standard deviation of the single runs: {np.std(e.details['runs'], ddof=1):.2e}"
    )
    assert ler == np.mean(e.details["runs"])


def test_the_sample_budget_is_used_and_not_exceeded(file):
    path = file(ONE_ROUND)
    noisy = with_depolarizing(ONE_ROUND, 1e-7)
    calc = MonteLERcalc(samplebudget=5001)
    calc.calculate_LER_from_file(None, path, 1e-7)
    assert calc.get_sample_used() == 5001
    calc.calculate_LER_from_file(300, path, 1e-7)
    assert calc.get_sample_used() == 300
    calc.calculate_LER_from_stim_circuit(noisy)
    assert calc.get_sample_used() == 5001
    calc.calculate_LER_from_stim_circuit(noisy, 1030, repeat=2)
    assert calc.get_sample_used() == 2060
    calc.calculate_LER_from_StabCode(bit_flip_code(), SIDNoiseModel(1e-7))
    assert calc.get_sample_used() == 5001


def test_the_time_budget_ends_every_method(file):
    path = file(ONE_ROUND)
    # else about 20 s
    calc = MonteLERcalc(time_budget=0.4, samplebudget=3 * 10**8, MIN_NUM_LE_EVENT=10**9, seed=1)
    noisy = with_depolarizing(ONE_ROUND, 0.02)
    exact = exact_ler(noisy)
    for run in (
        lambda: calc.calculate_LER_from_file(None, path, 0.02, repeat=2),
        lambda: calc.calculate_LER_from_stim_circuit(noisy),
        lambda: calc.calculate_LER_from_StabCode(StandIn(noisy), StandIn(noisy)),
    ):
        start = time.perf_counter()
        ler = run()
        assert time.perf_counter() - start < 5
        assert agrees(ler, exact, 100)
    assert calc.estimate.seconds >= 0.35

    result = calc.calculate_LER_with_time_budget(0.2, path, 0.02)
    # the last batch is planned to end at the limit
    assert result["budget_exhausted"] and 0.17 <= result["time_elapsed"] < 5
    assert (
        result["low"]
        < result["ler"]
        == result["le_count"] / result["samples_used"]
        < result["high"]
    )
    result = MonteLERcalc(MIN_NUM_LE_EVENT=50).calculate_LER_with_time_budget(60, path, 0.1)
    assert (
        not result["budget_exhausted"] and result["le_count"] == 50 and result["time_elapsed"] < 5
    )


def test_seeds(file):
    path = file(ONE_ROUND)
    calc = MonteLERcalc(seed=8)
    ler = calc.calculate_LER_from_file(None, path, 0.1, repeat=3)
    assert len(set(calc.estimate.details["runs"])) == 3
    assert MonteLERcalc(seed=8).calculate_LER_from_file(None, path, 0.1, repeat=3) == ler
    others = [MonteLERcalc(seed=s) for s in (9, 10, None, None, None)]
    for other in others:
        other.calculate_LER_from_file(None, path, 0.1, repeat=3)
    assert len({tuple(other.estimate.details["runs"]) for other in others}) == 5
    assert MonteLERcalc(seed=8, workers=2).calculate_LER_from_file(None, path, 0.1, repeat=3) == ler


def blocks(p, number):
    """Separate three-bit codes with one observable each: LER = 1 - (1 - q)^number with q = 3 p^2 -
    2 p^3.
    """
    one = (
        f"R 0 1 2\nX_ERROR({p}) 0 1 2\nM 0 1 2\nDETECTOR rec[-3] rec[-2]\nDETECTOR rec[-2] "
        "rec[-1]\n"
    )
    return "".join(one + f"OBSERVABLE_INCLUDE({k}) rec[-1]\n" for k in range(number))


def test_any_wrong_observable_is_one_logical_error(capsys):
    q = 3 * 0.1**2 - 2 * 0.1**3
    assert agrees(calculator().calculate_LER_from_stim_circuit(blocks(0.1, 4)), 1 - (1 - q) ** 4)
    assert "warning" not in capsys.readouterr().out
    calc = calculator()
    calc.calculate_LER_from_stim_circuit(blocks(0.1, 1) + "R 0\nM 0\nOBSERVABLE_INCLUDE(2) rec[-1]")
    assert calc.estimate.warnings == (
        "no fault can flip 2 of the 3 observables: this is the error rate of the others only",
    )
    assert "warning: no fault can flip 2 of the 3 observables" in capsys.readouterr().out
    calc = MonteLERcalc()
    assert (
        calc.calculate_LER_from_stim_circuit(
            "X_ERROR(0.1) 0\nM 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"
        )
        == 0
    )
    assert calc.estimate.warnings[-1] == "no fault can flip an observable"
    with pytest.raises(ValueError, match="no observable"):
        calc.calculate_LER_from_stim_circuit("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]")


def test_count_logical_errors():
    noisy, shots = with_depolarizing(ONE_ROUND, 0.02), 2_000_000
    exact = exact_ler(noisy)
    for decoder, expected in ((None, exact), (always_wrong, 1 - exact)):
        count = count_logical_errors(stim.Circuit(noisy), shots, decoder, seed=3)
        assert type(count) is int and abs(count / shots - expected) < 4 * (exact / shots) ** 0.5
    assert count_logical_errors(noisy, 5000, seed=4) == count_logical_errors(noisy, 5000, seed=4)
    assert count_logical_errors(noisy, 0) == 0
    for wrong in (-1, 2.5, np.nan, "1000"):
        with pytest.raises(ValueError, match="num_shots must be a whole number"):
            count_logical_errors(noisy, wrong)


def stim_failures(circuit, shots, seed):
    matching = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True)
    )
    det, obs = circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    return int((matching.decode_batch(det) != obs).any(axis=1).sum())


def test_larger_circuits_against_stim():
    noise = dict(
        after_clifford_depolarization=0.004,
        before_measure_flip_probability=0.004,
        after_reset_flip_probability=0.004,
    )
    long = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=30, **noise)
    path = PROGRAMS / "surface" / "surface3"
    from_file = SIDNoiseModel(0.004).apply(stim.Circuit.from_file(path))
    shots = 200_000
    for circuit, run in [
        (long, lambda calc: calc.calculate_LER_from_stim_circuit(str(long))),
        (from_file, lambda calc: calc.calculate_LER_from_file(None, path, 0.004)),
    ]:
        theirs = stim_failures(circuit, shots, seed=1) / shots
        assert abs(run(calculator()) / theirs - 1) < 5 * (1 / (shots * theirs) + 1 / ERRORS) ** 0.5


def fano_code(p):
    """Seven bits and seven checks; every bit is in three checks, so matching cannot decode it.

    Distance 4.
    """
    text = f"R 0 1 2 3 4 5 6\nX_ERROR({p}) 0 1 2 3 4 5 6\nM 0 1 2 3 4 5 6\n"
    text += "".join(
        "DETECTOR " + " ".join(f"rec[{(k + i) % 7 - 7}]" for i in (0, 1, 3)) + "\n"
        for k in range(7)
    )
    return text + "".join(f"OBSERVABLE_INCLUDE({k}) rec[{k - 7}]\n" for k in range(3))


def test_ldpc_codes_need_no_matching(monkeypatch):
    noisy = fano_code(0.1)
    with pytest.raises(ValueError, match="more than two detectors"):
        MonteLERcalc(decoder="pymatching").calculate_LER_from_stim_circuit(noisy)
    default = BpOsd(stim.Circuit(noisy).detector_error_model())  # taken where matching cannot work
    assert agrees(calculator().calculate_LER_from_stim_circuit(noisy), exact_ler(noisy, default))
    assert agrees(
        calculator(MonteLDPC).calculate_LER_from_stim_circuit(noisy), exact_ler(noisy, default)
    )
    exact = []
    # with an option, stimbposd is the decoder
    for options in (dict(max_bp_iters=20), dict(max_bp_iters=1)):
        exact.append(exact_ler(noisy, bposd_for(noisy, **options)))
        calc = calculator(MonteLDPC, **options)
        assert agrees(calc.calculate_LER_from_stim_circuit(noisy), exact[-1])
        assert calc.get_estimated_LER() == calc.estimate.ler
    # one iteration is better for this code; so the option had an effect
    assert exact[1] < 0.8 * exact[0]

    calc = MonteLDPC(samplebudget=60, seed=1)
    calc.calculate_LER_from_file(None, PROGRAMS / "ldpc" / "bbcode_72_12_6_rounds18", 0.001)
    assert calc.get_sample_used() == 60
    # the file defines only one
    assert "no fault can flip 11 of the 12 observables" in " ".join(calc.estimate.warnings)

    options, seen = dict(max_bp_iters=7, bp_method="min_sum", osd_method="osd_cs", osd_order=3), []
    monkeypatch.setattr(
        "stimbposd.BPOSD", lambda dem, **options: seen.append(options) or always_wrong(dem)
    )
    MonteLDPC(**options).calculate_LER_from_stim_circuit(blocks(0.1, 1))
    MonteLDPC(osd_order=0).calculate_LER_from_stim_circuit(blocks(0.1, 1))
    MonteLDPC().calculate_LER_from_stim_circuit(blocks(0.1, 1))
    assert seen == [
        options,
        dict(max_bp_iters=20, bp_method="product_sum", osd_method="osd0", osd_order=0),
    ]


def test_errors(file):
    for options in (
        dict(MIN_NUM_LE_EVENT=2),
        dict(MIN_NUM_LE_EVENT=3.5),
        dict(time_budget=0),
        dict(time_budget=np.nan),
        dict(samplebudget=0),
        dict(samplebudget=2.7),
        dict(samplebudget=np.nan),
    ):
        for kind in (MonteLERcalc, MonteLDPC):
            with pytest.raises(ValueError, match=next(iter(options))):
                kind(**options)
    calc, path = MonteLERcalc(), file(ONE_ROUND)
    for unasked in (
        calc.calculate_standard_error,
        calc.get_sample_used,
        MonteLDPC().get_estimated_LER,
    ):
        with pytest.raises(RuntimeError, match="nothing has been sampled"):
            unasked()
    for budget in (0, 2.7, np.inf, "9"):
        with pytest.raises(ValueError, match="samplebudget must be a whole number"):
            calc.calculate_LER_from_file(budget, path, 0.1)
    # many people write it like this
    assert calc.calculate_LER_from_file(1e3, path, 1e-9) == 0 and calc.get_sample_used() == 1000
    with pytest.raises(ValueError, match="repeat"):
        calc.calculate_LER_from_file(None, path, 0.1, repeat=0)
    for seconds in (0, np.nan):
        with pytest.raises(ValueError, match="time_budget"):
            calc.calculate_LER_with_time_budget(seconds, path, 0.1)
    with pytest.raises(FileNotFoundError):
        calc.calculate_LER_from_file(None, path + ".missing", 0.1)
