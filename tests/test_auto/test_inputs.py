"""Every input gets the right answer, or one sentence that says what is wrong and what to do."""

import re
from pathlib import Path

import numpy as np
import pytest
import stim
from scipy.stats import binom

from examples.leakage_factory import closed_form, factory
from scalerqec import RepetitionCode, SD6NoiseModel, SI1000NoiseModel, SIDNoiseModel, auto, leakage
from scalerqec.auto import experiment, logical_error_rate
from scalerqec.decoding import Decoder, _in_percent, error_model_circuit
from scalerqec.postselection import gap_below, more_than
from scalerqec.QEC import hypergraph_product
from scalerqec.rare import Exact, Experiment, monte_carlo
from scalerqec.sampling import circuit_text, for_stim
from tests.fair import covers

from ..test_rare.small import Quiet, repetition
from .test_decision import agrees

NOISY = repetition(3, 2, 0.02)
EXACT = Exact(Experiment(NOISY)).ler()


def bit(noise="", more=""):
    """One qubit without protection: every flip is a logical error."""
    return f"R 0 1\n{noise}\nM 0\n{more}\nOBSERVABLE_INCLUDE(0) rec[-1]"


def either(*flips):
    """The probability that an odd number of independent flips happen."""
    return (1 - np.prod([1 - 2 * p for p in flips])) / 2


def majority(n, p):
    """A bit is copied n times, and each copy is flipped with probability p; the exact answer is a
    sum of binomials.
    """
    every = " ".join(map(str, range(n)))
    return "\n".join(
        [
            f"X_ERROR({p}) {every}",
            f"M {every}",
            *(f"DETECTOR rec[{-i}] rec[{-i - 1}]" for i in range(1, n)),
            "OBSERVABLE_INCLUDE(0) rec[-1]",
        ]
    )


def test_every_kind_of_source(tmp_path):
    circuit, model, plain, wide = (
        tmp_path / name for name in ("circuit.stim", "model.dem", "no_suffix", "wide.stim")
    )
    dem = NOISY.detector_error_model(decompose_errors=True)
    # `stim gen ... > wide.stim` in the Windows PowerShell writes UTF-16, and some editors put a
    # mark before UTF-8.
    for path, content, encoding in (
        (circuit, NOISY, "utf-8"),
        (model, dem, "utf-8-sig"),
        (plain, NOISY, "utf-8"),
        (wide, NOISY, "utf-16"),
    ):
        path.write_text(str(content), encoding=encoding)
    noise = {
        "the noise in the circuit": (NOISY, str(NOISY), circuit, str(circuit), str(plain), wide),
        "that of the experiment": (Experiment(NOISY),),
        "the errors of the model": (dem, str(dem), model, str(model)),
    }
    for said, sources in noise.items():
        for source in sources:  # Stim can write depolarizing noise exactly as independent errors
            answer = logical_error_rate(source)
            assert answer.ler == answer.low == answer.high == pytest.approx(EXACT, rel=1e-9)
            assert (
                answer.method,
                answer.decoder,
                answer.noise,
                answer.checks,
                answer.warnings,
            ) == ("exact", "PyMatching", said, (), ())


def test_the_noise_that_was_asked_for_is_applied_once():
    # SI1000: a reset fails with 2 p, and a measurement result is wrong with 5 p
    once = either(0.02, 0.05)
    for own in ("", "X_ERROR(0.3) 0"):  # the noise in the circuit makes room for the model
        answer = logical_error_rate(bit(own), noise=SI1000NoiseModel(0.01))
        # the circuit has no TICKs
        assert answer.ler == pytest.approx(once, rel=1e-9) and "too little of it" in str(answer)
        assert answer.noise.startswith("SI1000NoiseModel, p = 0.01") and (
            "INSTEAD" in answer.noise
        ) == bool(own)
        assert logical_error_rate(bit(own), 0.01, noise=SI1000NoiseModel).ler == pytest.approx(
            once, rel=1e-9
        )
    assert logical_error_rate(bit("X_ERROR(0.3) 0")).noise == "the noise in the circuit"
    assert logical_error_rate(NOISY, 0.0).ler == 0

    class Mine:  # any object with this method will do
        def apply(self, circuit):
            return stim.Circuit("X_ERROR(0.1) 0") + circuit

    answer = logical_error_rate("M 0\nOBSERVABLE_INCLUDE(0) rec[-1]", noise=Mine())
    assert answer.ler == pytest.approx(0.1) and answer.noise == "Mine"


def test_p_means_uniform_depolarizing_noise():
    """One qubit with a reset, a TICK in which it is idle, two gates and a measurement.

    A Pauli error changes its value in two cases of three.
    """
    ideal = "R 0 1\nTICK\nH 1\nTICK\nX 0\nH 1\nTICK\nX 0\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-2]"
    answers = [
        logical_error_rate(ideal, 0.03),
        logical_error_rate(ideal, noise=SIDNoiseModel(0.03)),
    ]
    assert [a.noise for a in answers] == [
        "SIDNoiseModel, p = 0.03"
    ] * 2 and "noise: SIDNoiseModel, p = 0.03; decoder: " in str(answers[0])
    assert [a.ler for a in answers] == [pytest.approx(either(0.02, 0.02, 0.02), rel=1e-9)] * 2
    # this one has noise after resets and on idle qubits
    assert logical_error_rate(ideal, noise=SD6NoiseModel(0.03)).ler > 1.2 * answers[0].ler
    assert (
        logical_error_rate("X_ERROR(0.3) 0\n" + ideal, 0.03).noise
        == "SIDNoiseModel, p = 0.03, INSTEAD of the noise in the circuit"
    )


def test_a_code_brings_its_noise_or_gets_some():
    code, model = RepetitionCode(3, 2), SD6NoiseModel(0.01)
    with pytest.raises(ValueError, match=r"no noise: give p=0\.001 .* or a noise model"):
        logical_error_rate(code)
    code.construct_circuit()
    wanted = Exact(Experiment(model.apply(code.stimcirc))).ler()
    assert logical_error_rate(code, noise=model).ler == pytest.approx(wanted, rel=1e-12)
    code.noisemodel = model
    for options in ({}, {"noise": model}):  # not twice, if the model is also given here
        assert logical_error_rate(code, **options).ler == pytest.approx(wanted, rel=1e-12)
    assert logical_error_rate(code, noise=SD6NoiseModel(0.001)).ler < 0.05 * wanted


class Wrong:
    """Predicts that every observable is flipped."""

    def decode_batch(self, det):
        return np.ones((len(det), 1), np.uint8)


SILENT = "DETECTOR rec[-1]"  # the qubit was reset and never touched
SEEN = "M 0\nDETECTOR rec[-1]"
EDGE = {  # source, options, exact value
    "no detector": (bit("X_ERROR(0.1) 0"), {}, 0.1),
    "detector that never fires": (bit("X_ERROR(0.1) 0\nM 1\n" + SILENT), {}, 0.1),
    "observable that nothing flips": (bit("X_ERROR(0.1) 1"), {}, 0.0),
    "p = 0": (bit("X_ERROR(0) 0"), {}, 0.0),
    "p = 1/2": (bit("X_ERROR(0.5) 0"), {}, 0.5),
    "p above 1/2": (bit("X_ERROR(0.7) 0"), {}, 0.7),
    "p = 1": (bit("X_ERROR(1) 0"), {}, 1.0),
    "seen and p = 1": (bit("X_ERROR(1) 0\n" + SEEN + "\nX_ERROR(0.1) 0"), {}, 0.1),
    "seen and p = 1/2": (bit("X_ERROR(0.5) 0\n" + SEEN + "\nX_ERROR(0.1) 0"), {}, 0.1),
    "one fault and a small p": (bit("X_ERROR(1e-9) 0"), {}, 1e-9),
    "twenty observables": (
        "\n".join(
            [
                "X_ERROR(0.01) " + " ".join(map(str, range(20))),
                "M " + " ".join(map(str, range(20))),
                *(f"OBSERVABLE_INCLUDE({i}) rec[{i - 20}]" for i in range(20)),
            ]
        ),
        {},
        1 - 0.99**20,
    ),
    "second observable": (
        "X_ERROR(0.1) 1\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-2]\nOBSERVABLE_INCLUDE(1) rec[-1]",
        {},
        0.1,
    ),
    "correlated errors": (bit("E(0.1) X0 X1\nELSE_CORRELATED_ERROR(0.2) X0"), {}, 0.1 + 0.9 * 0.2),
    "exclusive errors": (bit("PAULI_CHANNEL_1(0.1, 0.2, 0.3) 0"), {}, 0.1 + 0.2),
    "heralded errors": (bit("HERALDED_ERASE(0.1) 0\nDETECTOR rec[-1]"), {}, 0.05),
    "only measurement noise": ("R 0\nM(0.1) 0\nOBSERVABLE_INCLUDE(0) rec[-1]", {}, 0.1),
    "feedback": (bit("X_ERROR(0.1) 1\nM 1\nCX rec[-1] 0"), {}, 0.1),
    "many faults": (
        "R 0\nREPEAT 30000 {\n X_ERROR(0.3) 0\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]",
        {},
        0.5,
    ),
    "loop": (
        "R 0\nREPEAT 1001 {\n X_ERROR(0.0001) 0\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]",
        {},
        either(*[1e-4] * 1001),
    ),
    "decoder that is always wrong": (bit("X_ERROR(1e-3) 0"), {"decoder": Wrong()}, 1 - 1e-3),
    "decoder that does nothing": (majority(3, 0.1), {"decoder": Quiet()}, 0.1),
    "post-selection": (
        bit("X_ERROR(0.3) 0\n" + SEEN + "\nX_ERROR(0.1) 0"),
        {"postselect": [0]},
        0.1,
    ),
    "post-selection that keeps one shot in 1000": (
        bit("X_ERROR(0.999) 1\nM 1\nDETECTOR rec[-1]\nX_ERROR(0.1) 0"),
        {"postselect": [0]},
        0.1,
    ),
    "leakage with p = 0": (bit("LEAKAGE(0) 0\nX 0"), {}, 0.0),
    "error with p = 0": ("error(0) D0 L0", {}, 0.0),
    "error with p = 0 and another": ("error(0) D0 L0\nerror(0.1) D1 L0", {}, 0.0),
    "majority of 9": (majority(9, 1e-3), {}, binom.sf(4, 9, 1e-3)),
    "majority of 3, p above 1/2": (majority(3, 0.9), {}, binom.sf(1, 3, 0.1)),
}


@pytest.mark.parametrize("name", EDGE)
def test_edge_cases(name, monkeypatch):
    source, options, exact = EDGE[name]
    answer = logical_error_rate(source, **options)
    assert (
        answer.ler == answer.low == answer.high == pytest.approx(exact, rel=1e-9, abs=1e-300)
        and answer.method == "exact"
    )
    # the same without exact answers
    monkeypatch.setattr(auto._Decision, "free", lambda decision, wanted: None)
    if experiment(source, **options).total_rate:
        answer = logical_error_rate(source, **options, seconds=0.2, rel_err=0.1)
        # one interval in twenty misses by chance
        assert (
            answer.low * (1 - 1e-9) <= exact <= answer.high * (1 + 1e-9)
            or exact
            and agrees(answer, exact)
        ), answer


BAD = {  # arguments, exception, what the sentence must contain
    "nothing": (
        [None],
        TypeError,
        "expected a circuit, an error model, a code or a file, not NoneType",
    ),
    "number": ([3], TypeError, "not int"),
    "a class instead of a code": (
        [RepetitionCode],
        TypeError,
        "expected a circuit, an error model, a code or a file",
    ),
    "check matrices without rounds": (
        [hypergraph_product([[1, 1]], [[1, 1]])],
        TypeError,
        r"pass code\.memory\(rounds=\.\.\.\)",
    ),
    "empty circuit": ([""], ValueError, "empty"),
    "only a comment": (["# nothing"], ValueError, "empty"),
    "missing file": (["missing.stim"], FileNotFoundError, "no such file"),
    "missing file without a suffix": (
        ["surface77"],
        ValueError,
        "unknown instruction SURFACE77, and there is no file with this name in .",
    ),
    "missing file with a blank": (
        ["my circuit.stim"],
        ValueError,
        "and there is no file with this name in .",
    ),
    "unknown instruction": (["R 0\nFOO 0"], ValueError, "line 2: unknown instruction FOO"),
    "bad probability": (["R 0\nX_ERROR(2) 0"], ValueError, "line 2: .* between 0 and 1"),
    "typo in a model": (["error(0.1) D0 L0\nerorr(0.1) D1"], ValueError, "erorr"),
    "no noise": ([bit()], ValueError, r"no noise: give p=0\.001"),
    "T gates and no noise": (
        [bit("T 0\nR_Z(0.25) 0")],
        ValueError,
        r"no noise: write it into the circuit, such as X_ERROR\(0\.001\)",
    ),
    "model without errors": (
        ["detector D0\nlogical_observable L0"],
        ValueError,
        "contains no errors",
    ),
    # the answer was 2e-16, without an error bar
    "p far too small": (
        [NOISY, 1e-17],
        ValueError,
        r"less likely than 1e-13.* use answer\.at\(scale\)",
    ),
    "no observable": (["X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]"], ValueError, "OBSERVABLE_INCLUDE"),
    "model without observable": ([stim.DetectorErrorModel("error(0.1) D0")], ValueError, "add L0"),
    "random detector": (
        ["H 0\nM 0\nDETECTOR rec[-1]\nX_ERROR(0.1) 1\nM 1\nOBSERVABLE_INCLUDE(0) rec[-1]"],
        ValueError,
        "detector D0 is random even without noise",
    ),
    "random observable": (
        ["RX 0\nX_ERROR(0.1) 0\nM 0\nOBSERVABLE_INCLUDE(2) rec[-1]"],
        ValueError,
        "observable L2 is random even without noise",
    ),
    "p too large": ([NOISY, 1.5], ValueError, "p must be a probability"),
    # it was printed in full
    "two circuits": (
        [NOISY, stim.Circuit("X_ERROR(0.1) 0")],
        ValueError,
        r"^p must be a probability between 0 and 1, not a Circuit\. A noise model goes into noise=\.",
    ),
    "p for a model": (
        [stim.DetectorErrorModel("error(0.1) L0"), 0.1],
        ValueError,
        "contains its noise",
    ),
    "all shots discarded": (
        [bit("X_ERROR(1) 1\nM 1\nDETECTOR rec[-1]\nX_ERROR(0.1) 0")],
        ValueError,
        "discards",
        {"postselect": [0]},
    ),
    "wrong detector": ([NOISY], ValueError, "does not exist", {"postselect": [99]}),
    "no list": ([NOISY], TypeError, "list of detector numbers", {"postselect": 1}),
    "nothing left that can fail": (
        [NOISY],
        ValueError,
        "none is left that can fail",
        {"postselect": "L0"},
    ),
    "a tag that no detector has": (
        [NOISY],
        ValueError,
        "postselect names 'flag', but no detector of the circuit has this tag",
        {"postselect": "flag"},
    ),
    "a condition about a missing detector": (
        [NOISY],
        ValueError,
        "more than 1 of 2 detectors looks at a detector that does not exist",
        {"postselect": more_than(1, [0, 99])},
    ),
    "a condition about a missing tag": (
        [NOISY],
        ValueError,
        "postselect names 'flag'",
        {"postselect": [more_than(1, "flag")]},
    ),
    "a condition that keeps nothing": (
        [NOISY],
        ValueError,
        "discards",
        {"postselect": more_than(-1)},
    ),
    "a condition that counts": (
        [NOISY],
        TypeError,
        r"the condition <lambda> must return one bool for every shot, so an array of shape \(\d+,\) here, not int64",
        {"postselect": lambda events: events.sum(axis=1)},
    ),
    "a condition for one shot": (
        [NOISY],
        TypeError,
        "must return one bool for every shot",
        {"postselect": lambda events: bool(events.any())},
    ),
    "a condition that compares shots": (
        [NOISY],
        TypeError,
        "must judge every shot by itself",
        {"postselect": lambda events: np.arange(len(events)) > 3},
    ),
    "a gap for correlated matching": (
        [NOISY],
        ValueError,
        "only plain matching and BP\\+OSD know the gap .* and here PyMatching with correlations "
        'decodes: use decoder="pymatching" or "bposd"',
        {"decoder": "correlated", "postselect": gap_below(10)},
    ),
    "wrong observable": ([NOISY], ValueError, "does not exist", {"postselect": ["L7"]}),
    "the same observable twice": (
        [NOISY],
        ValueError,
        "each of them once",
        {"postselect": ["L0", "L0"]},
    ),
    "a mask of bools": (
        [NOISY],
        ValueError,
        r"no mask: np\.flatnonzero\(mask\)",
        {"postselect": [True, False, True, False, False, False]},
    ),
    "an array of bools": (
        [NOISY],
        ValueError,
        r"no mask: np\.flatnonzero\(mask\)",
        {"postselect": np.array([True, False, True, False, False, False])},
    ),
    "a mask of numbers": (
        [NOISY],
        ValueError,
        r"no mask: np\.flatnonzero\(mask\)",
        {"postselect": [1, 0, 1, 0, 0, 0]},
    ),
    "a mask of bits, as in sinter": (
        [NOISY],
        ValueError,
        r"np\.unpackbits\(mask, bitorder='little'\)",
        {"postselect": np.packbits([1, 0, 1, 0, 0, 0], bitorder="little")},
    ),
    "noise is a number": ([NOISY], TypeError, "noise must be a noise model", {"noise": 0.1}),
    "noise without its strength": (
        [NOISY],
        TypeError,
        "such as SI1000NoiseModel",
        {"noise": SD6NoiseModel},
    ),
    "p and noise": ([NOISY, 0.1], ValueError, "either p or noise", {"noise": SD6NoiseModel(0.1)}),
    "unknown decoder": ([NOISY], ValueError, "unknown decoder", {"decoder": "mwpm"}),
    "no decoder": ([NOISY], TypeError, "no decode_batch", {"decoder": 3}),
    "a function that decodes": (
        [NOISY],
        TypeError,
        "must build one from a stim.DetectorErrorModel, but this one returned ndarray",
        {"decoder": lambda det: np.zeros((1, 1))},
    ),
    "a function that looks at shots": (
        [NOISY],
        TypeError,
        "must build one from a stim.DetectorErrorModel, but this one ended with AttributeError",
        {"decoder": lambda det: det.any(axis=1)},
    ),
    "a decoder that ignores errors": (
        [
            stim.Circuit.generated(
                "color_code:memory_xyz", distance=5, rounds=2, after_clifford_depolarization=1e-3
            )
        ],
        ValueError,
        'use decoder="bposd"',
        {"decoder": "correlated"},
    ),
    "unknown option": ([NOISY], TypeError, "unknown option 'color'", {"color": 1}),
    "misspelt option": (
        [NOISY],
        TypeError,
        "unknown option 'relative_error': did you mean rel_err?",
        {"relative_error": 0.03},
    ),
    "unknown option for leakage": (
        [bit("LEAKAGE(0.1) 0")],
        TypeError,
        "unknown option 'leaked': there are transitions, leaked_one and max_active",
        {"leaked": 0.5},
    ),
    "a matrix without a name": (
        [bit("LEVEL_TRANSITION[heat] 0")],
        TypeError,
        "a matrix for every name",
        {"transitions": np.eye(5)},
    ),
    "unknown method": (
        [NOISY],
        ValueError,
        "unknown method 'magic': choose from auto",
        {"method": "magic"},
    ),
    "no end": (
        [NOISY],
        ValueError,
        "give rel_err, seconds or both",
        {"seconds": None, "rel_err": None},
    ),
    "no time": ([NOISY], ValueError, "seconds must be a positive number", {"seconds": 0}),
    "no scale": ([NOISY], ValueError, "scales must be positive factors", {"scales": ()}),
    "scale 0": ([NOISY], ValueError, "scales must be positive factors", {"scales": (1, 0)}),
    "scale is a text": (
        [NOISY],
        ValueError,
        "scales must be positive factors",
        {"scales": "strong"},
    ),
    "no worker": ([NOISY], ValueError, "workers must be a number of processes", {"workers": 0}),
    "negative seed": ([NOISY], ValueError, "seed must be an integer", {"seed": -1}),
    "experiment with options": ([Experiment(NOISY), 0.1], ValueError, "brings its noise"),
    "far too long": (
        [
            stim.Circuit(
                "REPEAT 1000000000 {\n X_ERROR(0.1) 0\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
            )
        ],
        ValueError,
        "Use fewer rounds",
    ),
    "too long": (
        [stim.Circuit("REPEAT 30000000 {\n X_ERROR(0.1) 0\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")],
        ValueError,
        "GB of memory. Use fewer rounds",
    ),
    "a model with a huge number": (
        ["error(0.1) D1000000000 L0"],
        ValueError,
        "GB of memory. Use fewer rounds",
    ),
    "a model with many observables": (
        ["error(0.1) D0 L1000000000"],
        ValueError,
        "GB of memory. Use fewer rounds",
    ),
    "a model with a long loop": (
        ["error(0.1) D0 L0\nrepeat 100000 {\n repeat 100000 {\n  shift_detectors 0\n }\n}"],
        ValueError,
        "GB of memory. Use fewer rounds",
    ),
    "too many rotations": (
        [bit("REPEAT 100000 {\n R_X(0.0001) 0\n Z_ERROR(1e-6) 0\n}")],
        ValueError,
        "rotations of this circuit would need about 150 GB of memory. Use fewer rounds",
    ),
}


@pytest.mark.parametrize("name", BAD)
def test_what_cannot_work_ends_in_one_sentence(name):
    arguments, kind, sentence, options = (*BAD[name], {})[:4]
    with pytest.raises(kind, match=sentence) as caught:
        logical_error_rate(*arguments, **options)
    assert "\n" not in str(caught.value)


def test_files_that_cannot_be_read(tmp_path):
    (tmp_path / "binary").write_bytes(bytes(range(256)))
    for folder in (tmp_path, str(tmp_path)):
        with pytest.raises(IsADirectoryError, match="this is a folder"):
            logical_error_rate(folder)
    with pytest.raises(ValueError, match="is not a text file, or not saved as UTF-8"):
        logical_error_rate(tmp_path / "binary")


def test_the_answer_says_what_the_post_selection_keeps():
    """Three of five checks are perfect in every round.

    Without a word about it, the logical error rate of the shots that are kept looks like that of
    all.
    """
    code, chosen = repetition(5, 3, 0.01), [0, 1, 5]
    det, _ = code.compile_detector_sampler(seed=1).sample(400_000, separate_observables=True)
    kept = (~det[:, chosen].any(axis=1)).mean()
    assert 0.8 < kept < 0.97
    for method in ("exact", "monte_carlo", "stratified"):
        answer = logical_error_rate(
            code, postselect=chosen, method=method, seconds=1, rel_err=None, scales=(1, 0.1)
        )
        assert (
            answer.method == method
            and answer.kept == pytest.approx(kept, abs=0.01)
            and answer.at(0.1).kept == pytest.approx(kept**0.1, abs=0.01)
        )
        low, high = answer.kept.low, answer.kept.high
        assert re.search(
            r"; post-selection on 3 detectors, which keeps 8\d\.\d+ %"
            + r" \[8\d\.\d+ %, 8\d\.\d+ %\]" * (method != "exact")
            + " of the shots; ",
            str(answer),
        )
        assert (
            low == answer.kept == high
            if method == "exact"
            else high - 0.02 < low < answer.kept < high < low + 0.02
        )
    two = stim.Circuit(
        str(code) + "\nOBSERVABLE_INCLUDE(1) rec[-1] rec[-2] rec[-3] rec[-4] rec[-5]"
    )
    assert "; post-selection on 1 detector and 1 observable, " in str(
        logical_error_rate(two, postselect=[2, "L0"], seconds=0.3)
    )
    assert "; post-selection on 1 detector, " in str(
        logical_error_rate(code, postselect=[2])
    ) and "post-selection" not in str(logical_error_rate(code, seconds=0.3))


def test_what_other_simulators_read_in_a_tag():
    """Stim ignores tags.

    So I_ERROR[LEAKAGE:0.1] does nothing, and this package, which has leakage, must say so.
    """
    for line in (
        "I_ERROR[LEAKAGE:0.1] 0",
        "I_ERROR(0.1) 0",
        "II_ERROR[LEAKAGE] 0 1",
        "I[R_X(theta=0.2*pi)] 0",
    ):
        name = line.split(" ")[0].split("(0.1)")[0]
        answer = logical_error_rate(bit(f"X_ERROR(0.1) 0\n{line}"))
        assert answer.ler == pytest.approx(0.1) and [
            w
            for w in answer.warnings
            if w.startswith(f"{name} does only what Stim does") and "LEAKAGE(p) or R_X(a)" in w
        ]
    assert (
        logical_error_rate(bit("X_ERROR[mine](0.1) 0\nS[of a magic state] 0\nS 0\nI 0")).warnings
        == ()
    )
    with pytest.raises(
        ValueError,
        match=r"observable L0 is random even without noise.* By the way, I\[R_X\(0.5\)\] does only what Stim does",
    ):
        logical_error_rate(
            "R 0\nX_ERROR(0.1) 0\nI[R_X(0.5)] 0\nMX 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
        )


@pytest.mark.parametrize("noise", [None, SD6NoiseModel(0.01)], ids=["in the circuit", "of a model"])
def test_t_gates_as_tags(noise):
    """Stim has no T gate.

    It reads S[T] as S, other simulators as T, and so does this package, in a stim.Circuit, too. Two
    of them are one S.
    """
    text = (
        f"RX 0\nTICK\n{'' if noise else 'Z_ERROR(0.1) 0'}\nT 0\nTICK\nT[late] 0\nTICK\nS_DAG[T "
        "ideal] 0\nS_DAG[T] 0\nTICK\nMX 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    circuit = stim.Circuit(for_stim(text))
    assert (
        for_stim(str(circuit)) == str(circuit)
        and str(circuit).count("[T") == 4
        and circuit_text(circuit).split("\n")[-5:-3] == ["T_DAG[ideal] 0", "T_DAG 0"]
    )
    answers = [logical_error_rate(x, noise=noise, seconds=2, rel_err=None) for x in (text, circuit)]
    clifford = logical_error_rate(
        text.replace("T[late]", "S")
        .replace("T_DAG", "S_DAG")
        .replace("S_DAG[T ideal] 0", "")
        .replace("\nT 0", "")
        .replace("S_DAG[T]", "S_DAG"),
        noise=noise,
    )
    for answer in answers:
        assert (
            answer.ler
            == pytest.approx(
                0.1 if noise is None else answers[0].ler, abs=5 * answer.std_err + 1e-12
            )
            and not answer.warnings
        )
    assert clifford.ler <= answers[0].ler + 5 * answers[0].std_err + 1e-12


@pytest.mark.parametrize("line", ["R_X(0.1) 0", "LEAKAGE(0.1) 0"])
def test_what_noise_models_do_not_know(line):
    with pytest.raises(
        ValueError, match="noise models know only T gates.*write the noise into this circuit"
    ):
        logical_error_rate(bit(line), noise=SD6NoiseModel(0.01))


class Hungry:
    """Has no memory left for its third syndrome."""

    def __init__(self, model):
        self.seen = 0

    def decode_batch(self, det):
        self.seen += len(det)
        if self.seen > 2:
            raise MemoryError("the table of the decoder is too large")
        return np.zeros((len(det), 1), bool)


def test_want_of_memory(monkeypatch):
    """What the decoder of the user says is passed on.

    If this package needs too much, there is a sentence about it.
    """
    with pytest.raises(MemoryError, match="the table of the decoder is too large"):
        logical_error_rate(NOISY, decoder=Hungry, method="monte_carlo", seconds=1)

    def full(*_, **options):
        raise MemoryError

    monkeypatch.setattr(auto, "monte_carlo", full)
    with pytest.raises(ValueError, match="^Monte Carlo needs more memory than there is$"):
        logical_error_rate(NOISY, method="monte_carlo", seconds=1)
    monkeypatch.setattr(Experiment, "__init__", full)
    with pytest.raises(
        ValueError,
        match="not enough memory to prepare this circuit and its decoder. Use fewer rounds",
    ):
        logical_error_rate(NOISY)


def test_large_errors_take_another_decoder():
    """An error that flips three detectors and does not split: matching would ignore it."""
    model = stim.DetectorErrorModel(
        "error(0.01) D0 D1 D2 L0\nerror(0.02) D0\nerror(0.02) D1\nerror(0.03) D2"
    )
    # the syndrome of the large error is always taken for it
    wrong = 0.01 * (1 - 0.98**2 * 0.97) + 0.99 * 0.02 * 0.02 * 0.03
    stimbposd = pytest.importorskip("stimbposd")
    answer = logical_error_rate(model)
    assert answer.decoder == "BP+OSD" and answer.ler == pytest.approx(
        Exact(Experiment(error_model_circuit(model), Decoder(model, stimbposd.BPOSD))).ler()
    )
    assert wrong / 3 < answer.ler < 3 * wrong
    # Stim's parts are D0, D1, D2 and L0, and it ignores the last one
    matching = logical_error_rate(model, decoder="pymatching")
    assert matching.ler == pytest.approx(0.01) and "(12 % of the noise)" in matching.warnings[0]


@pytest.mark.parametrize("task", ["surface_code:rotated_memory_z", "surface_code:rotated_memory_x"])
def test_a_model_whose_errors_are_not_split_is_decoded_as_well_as_its_circuit(task):
    """`circuit.detector_error_model()` does not say which part of a Y error is X.

    Stim splits it all the same, but matching then failed twice as often here.
    """
    circuit = stim.Circuit.generated(
        task,
        distance=3,
        rounds=2,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )
    usual, plain = (
        logical_error_rate(source) for source in (circuit, circuit.detector_error_model())
    )
    assert (
        usual.method == plain.method == "exact"
        and usual.decoder == plain.decoder == "PyMatching"
        and 0.9 < plain.ler / usual.ler < 1.002
    )


def test_a_weakness_of_matching_is_avoided_or_said():
    """Of two errors with the same detectors, PyMatching keeps the observables of the first, however
    rare it is.
    """
    assert [*map(_in_percent, (0.999, 0.12345, 0.00612))] == ["100", "12", "0.61"]
    model = "error(0.001) D0 L0\nerror(0.2) D0"
    usual, matching = logical_error_rate(model), logical_error_rate(model, decoder="pymatching")
    assert usual.ler == pytest.approx(0.001) and usual.decoder == "BP+OSD" and usual.warnings == ()
    assert (
        "; decoder: BP+OSD (PyMatching would decode single errors wrongly that are 99 % of the "
        "noise); "
        in str(usual)
        and "; decoder: PyMatching; " in str(matching)
    )
    assert (
        matching.ler == pytest.approx(0.2)
        and "decodes single errors wrongly that BP+OSD corrects (99 % of the noise)"
        in matching.warnings[0]
    )
    # nobody could correct these
    assert logical_error_rate("error(0.1) L0\nerror(0.1) L0 L1\nerror(0.1) D0").warnings == ()


def test_color_codes_of_all_sizes_get_the_same_decoder():
    """Matching can decode those with d = 3 and 5, but fails with 0.025 and 0.065.

    BP+OSD fails with 0.011 and 0.0022.
    """
    codes = [
        experiment(Path(__file__).parents[2] / f"stimprograms/color/color{d}", 1e-3) for d in (3, 5)
    ]
    assert {e.decoder.name for e in codes} == {"BP+OSD"}
    small, large = (monte_carlo(e, shots=10_000).ler for e in codes)
    assert 0 < 2 * large < small < 0.018


LEAKY = "X_ERROR(0.1) 0\nLEAKAGE(0.2) 0\nHERALD_LEAKAGE_EVENT 0\nDETECTOR rec[-1]"
TURNED = "RX 0\nT 0\n{} 0\nT_DAG 0\nMX 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
EXTENDED = {  # circuits that Stim cannot read: source, options, exact value
    # a leaked qubit reads 1 in half of the shots
    "leakage": (bit(LEAKY), {}, 0.8 * 0.1 + 0.2 * 0.5),
    "a leaked qubit reads 1": (bit(LEAKY), {"leaked_one": 1.0}, 0.8 * 0.1 + 0.2),
    "no leaked qubit is kept": (bit(LEAKY), {"postselect": [0]}, 0.1),
    "leakage and a decoder of your own": (bit(LEAKY), {"decoder": Wrong()}, 1 - 0.18),
    "rare leakage": (bit("LEAKAGE(1e-6) 0"), {}, 5e-7),
    "T gates that a flip does not notice": (TURNED.format("Z_ERROR(0.1)"), {}, 0.1),
    # T_DAG X T = (X - Y) / sqrt(2), and Y flips
    "T gates that a flip turns around": (TURNED.format("X_ERROR(0.2)"), {}, 0.1),
    "T gates and a rare flip": (TURNED.format("X_ERROR(2e-6)"), {}, 1e-6),
}


@pytest.mark.parametrize("name", EXTENDED)
def test_leakage_and_t_gates(name):
    source, options, exact = EXTENDED[name]
    answer = logical_error_rate(source, **options, seconds=10, rel_err=0.03)
    assert (
        abs(answer.ler - exact) <= max(4 * answer.std_err, 1e-12 * exact) < 0.2 * exact
        and answer.noise == "the noise in the circuit"
    ), answer


def test_rotations_in_every_round():
    """With noise, the sampler needs longer rows than without: this ended in an error of numpy for
    circuits with more than 48 detectors.
    """
    text = re.sub(
        r"(?m)^DEPOLARIZE1\S+( .*)$",
        r"R_X(0.03)\1\n\g<0>",
        str(repetition(3, 26, 3e-3).flattened()),
    )
    answer, turned = logical_error_rate(text, seconds=5), leakage.model(text)
    det, obs = turned.sample(200_000, seed=5)
    reference = (experiment(text).decoder(det) != obs).any(axis=1).mean()
    assert (
        text.count("R_X") == 26
        and 0.005 < reference < 0.1
        and answer.rel_err < 0.06
        and agrees(answer, reference)
    ), (answer, reference)


def test_leakage_next_to_erasures():
    """The decoder that knows what an erasure is does not know that qubits can leak: it must not see
    that herald.
    """
    erased = (
        "HERALDED_ERASE(0.1) 0 1 2\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n"
        "M 0 1 2\nDETECTOR rec[-3] rec[-2]\nDETECTOR rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-3]"
    )
    answer = logical_error_rate(
        "LEAKAGE(0.2) 3\nHERALD_LEAKAGE_EVENT 3\nDETECTOR rec[-1]\n" + erased, seconds=5
    )
    assert answer.decoder == logical_error_rate(
        erased
    ).decoder == "PyMatching with correlations" and agrees(answer, 0.1**3 / 2)


def test_a_factory_of_t_states(clock):
    """Three of its 15 Z errors can fool the checks.

    Every detector discards the shot, so all sets of faults can be added up.
    """
    answer, exact = (
        logical_error_rate(factory(after_t="Z_ERROR(0.001) {q}"), postselect=range(14), seconds=5),
        closed_form(1e-3)[1],
    )
    assert answer.method == "sectors" and answer.low == answer.high == answer.ler == pytest.approx(
        exact, rel=1e-6
    ), answer


def test_a_factory_of_t_states_by_the_other_methods(clock, monkeypatch):
    """Importance sampling finds the three errors at once, but the results of T gates are random, so
    nothing proves that one or two errors do no harm: only many shots with one or two of them show
    this, or the interval must allow for it, with a warning.
    """
    monkeypatch.setattr(auto, "suits", lambda e: False)
    answer, exact = (
        logical_error_rate(factory(after_t="Z_ERROR(0.001) {q}"), postselect=range(14), seconds=5),
        closed_form(1e-3)[1],
    )
    assert (
        answer.method in ("stratified", "importance", "ladder")
        and exact < 4e-8
        and covers(answer, exact)
        and 0.4 < answer.ler / exact < 2.5
    ), answer
    assert answer.high < 2 * exact or any(
        "were not met may decide" in w for w in answer.warnings
    ), answer


def test_a_long_circuit(clock):
    """20,000 rounds: 560,000 operations, 40,000 detectors. 200 rounds fail with the probability
    0.00487(8).
    """
    answer = logical_error_rate(repetition(3, 20_000, 1e-3), seconds=2, rel_err=0.1, check=False)
    assert abs(answer.ler - (1 - (1 - 2 * 0.00487) ** 100) / 2) < 4 * answer.std_err < 0.15
