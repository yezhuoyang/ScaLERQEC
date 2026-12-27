"""Decoders in steps: the errors that all steps have kept explain all detectors, and they are as good
as those of a decoder that sees everything at once.
"""

import pickle
from functools import partial

import numpy as np
import pytest
import stim

from scalerqec import BpOsd, SD6NoiseModel, codes, decoders
from scalerqec.bp_osd import by_detectors
from scalerqec.decoding import Decoder
from scalerqec.windows import InSteps, Windows

ONE_START = partial(BpOsd, iterations=8, scale=0.8)


def packed(bits):
    return np.packbits(np.asarray(bits, bool), axis=1, bitorder="little")


def memory(d, rounds, p, detectors="XZ"):
    return SD6NoiseModel(p).apply(codes.surface_code(d).memory(rounds, "Z", detectors=detectors))


def bicycle(rounds, p):
    code = codes.bicycle_code(3, 3, "1 + x + y", "1 + x^2 + y^2")
    return SD6NoiseModel(p).apply(code.memory(rounds, "Z", detectors="Z"))


def each_error_by_itself(circuit, most):
    """The model in which every error flips an observable of its own, and which detectors an error
    flips. Errors that flip more than `most` detectors are left out.
    """
    model = circuit.detector_error_model(approximate_disjoint_errors=True)
    lines, flips = [], []
    for detectors, found in by_detectors(model).items():
        if 0 < len(detectors) <= most:
            words = " ".join(f"D{d}" for d in detectors)
            lines.append(f"error({sum(found.values())}) {words} L{len(flips)}")
            flips.append(np.isin(np.arange(model.num_detectors), detectors))
    size = f"\ndetector D{model.num_detectors - 1}"
    at = model.get_detector_coordinates()
    lines += [f"detector({','.join(map(str, at[d]))}) D{d}" for d in at]
    return stim.DetectorErrorModel("\n".join(lines) + size), np.array(flips)


@pytest.mark.parametrize("width, commit", [(1, 1), (2, 1), (3, 2), (5, 2), (4, 4)])
@pytest.mark.parametrize(
    "circuit, decoder",
    [
        (memory(3, 7, 0.01), "pymatching"),
        (memory(3, 7, 0.01), "correlated"),
        (memory(3, 7, 0.01), "bposd"),
        (bicycle(6, 0.01), "bposd"),
        (bicycle(6, 0.01), partial(ONE_START, osd="osd_cs", order=5)),
    ],
    ids=["matching", "correlated", "bposd", "bicycle", "bicycle, one start"],
)
def test_what_is_kept_explains_all_detectors(circuit, decoder, width, commit):
    """With an observable for each error, a prediction is the set of errors that were kept."""
    matching = decoder in ("pymatching", "correlated")
    model, flips = each_error_by_itself(circuit, 2 if matching else 99)
    det = circuit.compile_detector_sampler(seed=4).sample(300)
    kept = Windows(model, width, commit, decoder).decode_batch(det)
    np.testing.assert_array_equal(kept @ flips.astype(int) % 2, det)


def test_a_window_with_all_rounds_is_the_decoder_itself():
    circuit = bicycle(5, 0.01)
    model = circuit.detector_error_model(approximate_disjoint_errors=True)
    det = circuit.compile_detector_sampler(seed=2).sample(2000)
    for width in (6, 50):
        ours = Windows(model, width, decoder=ONE_START).decode_batch(det)
        np.testing.assert_array_equal(ours, ONE_START(model).decode_batch(det))


def one_after_the_other(model, det, width, commit, decoder):
    """The same with tables: rounds of 9 detectors, and all errors as columns."""
    errors = [(d, o, p) for d, found in by_detectors(model).items() for o, p in found.items()]
    rounds, size = model.num_detectors // 9, model.num_detectors
    left = np.hstack([det, np.zeros((len(det), model.num_observables), bool)])
    for start in range(0, rounds, commit):
        final = start + width >= rounds
        here = range(9 * start, size if final else 9 * (start + width))
        lines = [f"detector D{len(here) - 1}", f"logical_observable L{left.shape[1] - 1}"]
        for detectors, observables, p in errors:
            first = min(detectors) // 9
            inside = [f"D{d - 9 * start}" for d in detectors if d in here]
            if first >= start and inside:
                kept = [*detectors, *(size + o for o in observables)]
                does = [f"L{x}" for x in kept if final or first < start + commit]
                lines.append(f"error({p}) {' '.join(inside + does)}")
        found = decoder(stim.DetectorErrorModel("\n".join(lines)))
        left ^= found.decode_batch(left[:, here.start : here.stop]).astype(bool)
        if final:
            return left[:, size:]
    raise AssertionError("no window reaches the end")


@pytest.mark.parametrize("width, commit", [(2, 1), (3, 1), (4, 2)])
def test_windows_with_tables(width, commit):
    """In these windows, errors that have the same detectors now also have the same ones later."""
    circuit = bicycle(8, 0.01)
    model = circuit.detector_error_model(approximate_disjoint_errors=True)
    det = circuit.compile_detector_sampler(seed=3).sample(1000)
    ours = Windows(model, width, commit, ONE_START)
    np.testing.assert_array_equal(
        ours.decode_batch(det), one_after_the_other(model, det, width, commit, ONE_START)
    )


@pytest.mark.parametrize("decoder", ["pymatching", "correlated", None, decoders.matching()])
def test_twice_the_distance_is_enough(decoder):
    circuit = memory(3, 12, 0.004, detectors="Z")
    model = circuit.detector_error_model(approximate_disjoint_errors=True)
    det, obs = circuit.compile_detector_sampler(seed=5).sample(20_000, separate_observables=True)
    all_rounds, wide, narrow = (
        int((Windows(model, *size, decoder).decode_batch(det) != obs).sum())
        for size in ((13, 1), (6, 3), (1, 1))
    )
    assert abs(all_rounds - wide) < 0.03 * all_rounds and narrow > 1.2 * all_rounds


def test_what_an_error_does_later_is_undone():
    """An error on a detector of the first step also flips one of the second step. Alone, that one
    has another cause, which does not flip the observable.
    """
    model = stim.DetectorErrorModel("error(0.1) D0 D1 L0\nerror(0.01) D1\nerror(0.001) D0")
    decoder = InSteps(model, [0, 1], "pymatching")
    det = np.array([[0, 0], [1, 1], [0, 1], [1, 0]], bool)
    assert decoder.decode_batch(det)[:, 0].tolist() == [False, True, False, True]
    # In the other order D1 has two causes, and the second step corrects a wrong guess
    decoder = InSteps(model, [1, 0], "pymatching")
    assert decoder.decode_batch(det)[:, 0].tolist() == [False, True, False, True]


def test_a_step_is_of_one_basis():
    """An error with two detectors in a step is one error, also if each of them can fire alone."""
    model = stim.DetectorErrorModel("error(0.1) D0 D1\nerror(0.01) D0 L0\nerror(0.01) D1")
    det = np.array([[1, 1], [1, 0], [0, 1]], bool)
    decoder = InSteps(model, [0, 0], "pymatching")
    assert decoder.decode_batch(det)[:, 0].tolist() == [False, True, False]


def test_x_and_z_checks_one_after_the_other():
    """Without gates between the bases, the first step tells the second one nothing."""
    circuit = memory(3, 4, 0.006)
    model = circuit.detector_error_model(approximate_disjoint_errors=True)
    det, obs = circuit.compile_detector_sampler(seed=6).sample(20_000, separate_observables=True)
    both = [InSteps(model, lambda at, k=k: at[2] == k) for k in (0, 1)]
    assert [d.name for d in both] == ["PyMatching, in 2 steps"] * 2
    failures = [int((d.decode_batch(det) != obs).sum()) for d in both]
    plain = int((Decoder(circuit, "pymatching")(packed(det)) != packed(obs)).sum())
    assert max(failures) < 1.05 * plain and failures[0] == failures[1]


def test_the_decoder_that_suits_the_errors():
    surface = memory(3, 4, 0.001).detector_error_model(approximate_disjoint_errors=True)
    assert Windows(surface, 2).name == "PyMatching, in windows of 2 rounds that keep 1"
    model = bicycle(4, 0.001).detector_error_model(approximate_disjoint_errors=True)
    assert Windows(model, 2).name == "BP+OSD, in windows of 2 rounds that keep 1"
    assert Windows(model, 2, decoder=decoders.bp_osd(osd="osd_0")).name.startswith("BP+OSD-0, in")


def test_equal_windows_have_one_decoder():
    model = memory(3, 40, 0.001).detector_error_model(approximate_disjoint_errors=True)
    decoder = Windows(model, 6, 3)
    assert len(decoder._decoders) > 10 > 2 * len({id(d) for d in decoder._decoders})


@pytest.mark.parametrize(
    "circuit",
    [
        memory(3, 5, 0.001),
        stim.Circuit.generated("surface_code:rotated_memory_x", rounds=5, distance=3),
        stim.Circuit.generated("repetition_code:memory", rounds=5, distance=3),
    ],
    ids=["ours", "stim", "repetition"],
)
def test_the_rounds_are_found(circuit):
    noisy = SD6NoiseModel(0.001).apply(circuit) if "DEPOLARIZE" not in str(circuit) else circuit
    model = noisy.detector_error_model(approximate_disjoint_errors=True)
    last = max(model.get_detector_coordinates()[d][1] for d in range(model.num_detectors))
    time = 1 if last == 5 else 2
    given = Windows(model, 3, round_of=lambda at: at[time])
    assert [*map(len, given._sees)] == [*map(len, Windows(model, 3)._sees)]
    assert len(given._sees) == 4


def test_shots_without_an_answer_count_as_wrong():
    """A step without an answer makes the whole shot wrong."""
    circuit = memory(3, 8, 0.01, detectors="Z")
    alone = partial(BpOsd, schedule="parallel", scale=0, iterations=6, osd=None)
    decoder = Decoder(circuit, partial(Windows, width=4, commit=2, decoder=alone))
    det, obs = circuit.compile_detector_sampler(seed=7).sample(3000, separate_observables=True)
    det = packed(det)
    predicted = decoder(det)
    silent = decoder.silent(det)
    assert 0 < silent.sum() < 1500
    wrong = decoder.failures(det, packed(obs))
    assert wrong[silent].all() and (wrong[~silent] == (predicted != packed(obs))[~silent, 0]).all()


def test_other_processes_get_it():
    circuit = memory(3, 5, 0.01)
    decoder = Decoder(circuit, partial(Windows, width=3))
    det = packed(circuit.compile_detector_sampler(seed=1).sample(500))
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(decoder))(det), decoder(det))
    with pytest.raises(ValueError, match="gap .* for PyMatching, in windows of 3 rounds"):
        decoder.gap(det)


def test_refusals():
    model = memory(3, 3, 0.001).detector_error_model(approximate_disjoint_errors=True)
    for commit in (0, 4):
        with pytest.raises(ValueError, match="commit must be between 1 and width"):
            Windows(model, 3, commit)
    with pytest.raises(ValueError, match="steps= must be a function .* each of the .* detectors"):
        InSteps(model, [0, 1])
    plain = stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.1) D1")
    with pytest.raises(ValueError, match="do not tell their rounds: pass round_of="):
        Windows(plain, 3)
    with pytest.raises(ValueError, match="no error flips an observable"):
        InSteps(stim.DetectorErrorModel("error(0.1) D0\nerror(0.1) D1"), [0, 1])
