"""scalerqec.sampling and scalerqec.decoding: formats, laws, precision, pickling, decoders, errors.

Stim is the reference for formats, rare.Exact and formulas are the reference for probabilities. All
seeds are fixed.
"""

import collections
import copy
import functools
import importlib.util
import itertools
import pickle
import sys
import time

import numpy as np
import pymatching
import pytest
import sinter
import stim
from scipy import stats
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from scalerqec import Program, SD6NoiseModel, codes, decoders, decoding, logical_error_rate
from scalerqec.bp_osd import BpOsd
from scalerqec.decoding import Decoder, Guesses
from scalerqec.QEC.small import steaneCode
from scalerqec.rare import (
    Exact,
    Experiment,
    importance,
    ladder,
    min_weight,
    monte_carlo,
    splitting,
    stratified,
)
from scalerqec.rare.chains import chains_of
from scalerqec.sampling import CompiledDetectorSampler, FaultModel, circuit_text, unpack
from tests.fair import covers

LAYOUT = ("prepend_observables", "append_observables", "separate_observables", "bit_packed")
OPTIONS = [dict(zip(LAYOUT, chosen)) for chosen in itertools.product((False, True), repeat=4)]


def generated(name, distance, rounds, p):
    return stim.Circuit.generated(
        name,
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def bits_circuit(detectors, observables, probabilities):
    """Every detector and every observable reads its own qubit, which flips with its own
    probability.
    """
    n = detectors + observables
    if n == 0:
        return stim.Circuit()
    c = stim.Circuit()
    c.append("R", range(n))
    for q, p in enumerate(probabilities):
        if p:
            c.append("X_ERROR", [q], p)
    c.append("M", range(n))
    for d in range(detectors):
        c.append("DETECTOR", [stim.target_rec(d - n)])
    for k in range(observables):
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(detectors + k - n)], k)
    return c


def repetition_blocks(p, blocks):
    """`blocks` separate three-bit repetition codes, one observable each: LER = 1 - (1 - q)^blocks,
    q = 3p^2 - 2p^3.
    """
    one = (
        f"R 0 1 2\nX_ERROR({p!r}) 0 1 2\nM 0 1 2\nDETECTOR rec[-3] rec[-2]\nDETECTOR rec[-2] "
        "rec[-1]\n"
    )
    return "".join(one + f"OBSERVABLE_INCLUDE({k}) rec[-1]\n" for k in range(blocks))


# Sampling


@pytest.mark.parametrize("detectors", [0, 1, 8, 63, 64, 65])
@pytest.mark.parametrize("observables", [0, 1, 2, 9])
def test_formats_are_those_of_stim(detectors, observables):
    rng = np.random.default_rng([detectors, observables])
    for shots in (5, 0, 1):
        # Errors of probability 1 make both samplers return the same known pattern.
        c = bits_circuit(
            detectors, observables, rng.integers(0, 2, detectors + observables).astype(float)
        )
        ours, theirs = CompiledDetectorSampler(c), c.compile_detector_sampler()
        for options in OPTIONS:
            if options["separate_observables"] and (
                options["prepend_observables"] or options["append_observables"]
            ):
                for sampler in (ours, theirs):
                    with pytest.raises(ValueError, match="separate_observables=True"):
                        sampler.sample(shots, **options)
                continue
            a, b = ours.sample(shots, **options), theirs.sample(shots, **options)
            assert isinstance(a, tuple) == isinstance(b, tuple) == options["separate_observables"]
            for x, y in zip(a, b) if isinstance(a, tuple) else [(a, b)]:
                assert x.dtype == y.dtype and x.shape == y.shape and x.flags.c_contiguous
                np.testing.assert_array_equal(x, y)


def test_all_formats_show_the_same_shots():
    c = bits_circuit(65, 9, np.linspace(0.05, 0.5, 74))
    det, obs = CompiledDetectorSampler(c, seed=4).sample(3000, separate_observables=True)
    assert (
        abs(
            (np.concatenate([det, obs], axis=1).mean(axis=0) - np.linspace(0.05, 0.5, 74))
            * 2
            * 3000**0.5
        ).max()
        < 4.5
    )
    for o in OPTIONS:
        if o["separate_observables"] and (o["prepend_observables"] or o["append_observables"]):
            continue
        expected = np.concatenate(
            [obs] * o["prepend_observables"] + [det] + [obs] * o["append_observables"], axis=1
        )
        got = CompiledDetectorSampler(c, seed=4).sample(3000, **o)
        got, last = got if o["separate_observables"] else (got, None)
        np.testing.assert_array_equal(
            unpack(got, expected.shape[1]) if o["bit_packed"] else got, expected
        )
        if last is not None:
            np.testing.assert_array_equal(unpack(last, 9) if o["bit_packed"] else last, obs)


def test_output_arrays_are_filled_as_in_stim():
    c = bits_circuit(9, 2, [1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1])
    for sampler in (CompiledDetectorSampler(c), c.compile_detector_sampler()):
        det, obs = np.zeros((4, 9), bool), np.zeros((4, 2), bool, order="F")
        a, b = sampler.sample(4, separate_observables=True, dets_out=det, obs_out=obs)
        assert (
            a is det
            and b is obs
            and det[3].nonzero()[0].tolist() == [0, 2, 3, 6, 8]
            and obs[3].tolist() == [False, True]
        )
        packed, obs[:] = np.zeros((4, 2), np.uint8), False
        assert sampler.sample(4, bit_packed=True, dets_out=packed) is packed and packed[
            0
        ].tolist() == [0b01001101, 1]
        packed = np.zeros((8, packed.shape[1]), np.uint8)
        sampler.sample(4, bit_packed=True, dets_out=packed[::2])  # Stim or we may have to copy here
        assert (
            packed[0].tolist() == packed[6].tolist() == [0b01001101, 1] and not packed[1::2].any()
        )
        sampler.sample(4, obs_out=obs)
        assert obs[0].tolist() == [False, True]
        for wrong in (np.zeros((4, 8), bool), np.zeros((4, 9), np.uint8), [[False] * 9] * 4):
            with pytest.raises((ValueError, TypeError)):
                sampler.sample(4, dets_out=wrong)


def test_the_engine_writes_into_the_arrays_of_the_caller():
    model = FaultModel(generated("surface_code:rotated_memory_z", 3, 5, 0.02))
    det, obs = model.sample(3000, seed=5)
    mine = np.full_like(det, 255), np.full_like(obs, 255)
    a, b = model.sample(3000, seed=5, out=mine)
    assert a is mine[0] and b is mine[1] and np.array_equal(a, det) and np.array_equal(b, obs)
    a, b = model.sample(3000, seed=5, out=(None, mine[1]))
    assert a is not mine[0] and b is mine[1] and np.array_equal(a, det) and np.array_equal(b, obs)
    # A part of a larger array: nothing around it changes.
    large = np.full((3002, det.shape[1]), 7, np.uint8)
    model.sample(3000, seed=5, out=(large[1:-1], None))
    assert np.array_equal(large[1:-1], det) and (large[[0, -1]] == 7).all()

    read_only = np.zeros_like(det)
    read_only.flags.writeable = False
    for wrong in (
        det[1:],
        det[:, 1:],
        det.astype(np.int8),
        np.asfortranarray(det),
        np.zeros((6000, det.shape[1]), np.uint8)[::2],
        read_only,
        "det",
    ):
        with pytest.raises(
            ValueError, match=r"det must be a writeable, contiguous uint8 array of shape \(3000, "
        ):
            model.sample(3000, seed=5, out=(wrong, None))
    with pytest.raises(ValueError, match="obs must be"):
        model.sample(3000, seed=5, out=(None, det))


def test_shots_are_fresh_reproducible_and_independent_of_threads():
    c = generated("surface_code:rotated_memory_z", 3, 3, 0.02)
    chunk = FaultModel(c).chunk_shots
    one, two = (
        CompiledDetectorSampler(c, seed=7, threads=1),
        CompiledDetectorSampler(c, seed=7, threads=2),
    )
    first, second = one.sample(2 * chunk), one.sample(3 * chunk + 5)
    np.testing.assert_array_equal(two.sample(5 * chunk + 5), np.concatenate([first, second]))
    assert (first[:chunk] != first[chunk:]).any() and (first[:chunk] != second[:chunk]).any()
    # calls for less than a chunk do not repeat shots either
    small = [one.sample(20).tobytes() for _ in range(5)]
    assert len(set(small)) == 5
    assert (CompiledDetectorSampler(c).sample(500) != CompiledDetectorSampler(c).sample(500)).any()
    model = FaultModel(c)
    np.testing.assert_array_equal(
        model.sample(100, seed=3, first=2 * chunk)[0],
        model.sample(3 * chunk, seed=3)[0][2 * chunk :][:100],
    )
    assert (model.sample(500)[0] != model.sample(500)[0]).any()


MIXED = """
R 0 1 2 3 4
H 0
CX 0 1 1 2
DEPOLARIZE2(0.05) 0 1 2 3
PAULI_CHANNEL_1(0.05, 0.1, 0.02) 0 3
PAULI_CHANNEL_2(0.01, 0, 0.02, 0, 0.03, 0, 0, 0.01, 0, 0, 0.02, 0, 0, 0.04, 0.01) 1 4
E(0.1) X0 Z3
ELSE_CORRELATED_ERROR(0.2) X1 X2 X4
HERALDED_ERASE(0.15) 2
CX 1 2 0 1
H 0
Y_ERROR(0.03) 0 1 2
MPP(0.04) Z1*Z2
M(0.02) 0 1 2 3 4
DETECTOR rec[-7]
DETECTOR rec[-6]
DETECTOR rec[-5] rec[-1]
DETECTOR rec[-4] rec[-3]
DETECTOR rec[-2]
OBSERVABLE_INCLUDE(0) rec[-1]
OBSERVABLE_INCLUDE(1) rec[-3] rec[-2]
"""


@pytest.mark.parametrize(
    "circuit",
    [
        MIXED,
        generated("surface_code:rotated_memory_x", 5, 3, 0.01),
        generated("color_code:memory_xyz", 3, 4, 0.02),
        generated("repetition_code:memory", 9, 30, 0.003),
        repetition_blocks(0.1, 12),
    ],
    ids=["every kind of noise", "surface", "color", "repetition", "12 observables"],
)
def test_same_law_as_stim(circuit):
    """Every single bit, and random linear functions that map the shots to 256 bins, must be
    distributed equally.
    """
    shots, rng = 200_000, np.random.default_rng(1)
    c = circuit if isinstance(circuit, stim.Circuit) else stim.Circuit(circuit)
    ours, theirs = (
        s.sample(shots, append_observables=True)
        for s in (CompiledDetectorSampler(circuit, seed=2), c.compile_detector_sampler(seed=3))
    )
    a, b = ours.sum(axis=0), theirs.sum(axis=0)
    assert (np.abs(a - b) <= 5 * np.sqrt(np.maximum(a + b, 1))).all()
    size = ours.shape[1]
    ours, theirs = ours.astype(np.float32), theirs.astype(np.float32)
    for density in (0.5, 0.5, 2 / size, 4 / size, 4 / size, 8 / size):
        chosen = rng.random((size, 8)) < density
        a, b = (
            np.bincount(((x @ chosen) % 2 @ (1 << np.arange(8))).astype(int), minlength=256)
            for x in (ours, theirs)
        )
        filled = a + b >= 20
        a, b = np.append(a[filled], a[~filled].sum()), np.append(b[filled], b[~filled].sum())
        chi = ((a - b) ** 2 / np.maximum(a + b, 1)).sum()
        assert stats.chi2.sf(chi, max(1, filled.sum() - 1)) > 1e-6


def stim_rates(c):
    """The rate of every symptom in Stim's own error model; bits as in the fault table (observables
    after detectors).
    """
    rates = collections.Counter()
    for error in c.detector_error_model().flattened():
        if error.type == "error":
            bits = {
                t.val + c.num_detectors * t.is_logical_observable_id() for t in error.targets_copy()
            }
            if bits:
                rates[tuple(sorted(bits))] -= np.log1p(-2 * error.args_copy()[0]) / 2
    return rates


@pytest.mark.parametrize(
    "name, distance, rounds",
    [
        ("surface_code:rotated_memory_x", 5, 5),
        ("surface_code:unrotated_memory_z", 3, 7),
        ("color_code:memory_xyz", 5, 4),
        ("repetition_code:memory", 9, 30),
    ],
)
def test_the_fault_table_is_the_error_model_of_stim(name, distance, rounds):
    c = generated(name, distance, rounds, 0.003)
    table, ours = FaultModel(c).table, collections.Counter()
    assert not table.group.any() and not len(table.coin_bits) and not len(table.constant)
    for a, b, rate in zip(table.start.tolist(), table.start[1:].tolist(), table.rate.tolist()):
        ours[tuple(sorted(table.bits[a:b].tolist()))] += rate
    assert ours == pytest.approx(stim_rates(c), rel=1e-11)


def test_no_digit_of_the_noise_is_lost():
    c = stim.Circuit("R 0\nM 0\nDETECTOR(0.1) rec[-1]")
    odd = [1 / 3, 0.1 + 1e-12, 1e-300, 5e-324, 0.0123456789012345678]
    for p in odd:
        c.insert(1, stim.CircuitInstruction("X_ERROR", [0], [p]))
    c.append("PAULI_CHANNEL_1", [0], [1 / 7, 1 / 9, 1 / 11])
    c.append(
        stim.CircuitRepeatBlock(
            3, stim.Circuit("DEPOLARIZE1[a (tag)](0.12345678912) 0\nE(0.1111111111) X0 Z1\nTICK")
        )
    )
    assert stim.Circuit(circuit_text(c)) == c
    # Stim's own text has six digits, which is why circuit_text exists
    assert stim.Circuit(str(c)) != c
    model = FaultModel(c)
    assert model.total_rate == pytest.approx(sum(-np.log1p(-2 * p) / 2 for p in odd), rel=1e-14)


def test_a_circuit_can_be_text_a_path_or_a_stim_circuit(tmp_path):
    c = generated("repetition_code:memory", 3, 2, 0.01)
    path = tmp_path / "circuit.stim"
    path.write_text(circuit_text(c))
    models = [
        FaultModel(x)
        for x in (c, circuit_text(c), path, str(path), circuit_text(c).replace("\n", "\r\n"))
    ]
    for m in models[1:]:
        np.testing.assert_array_equal(m.rates, models[0].rates)
    assert (
        FaultModel("").sample(3)[0].shape == (3, 0)
        and FaultModel("X_ERROR(0.1) 0").num_detectors == 0
    )
    for wrong, error in [
        ("no/such/file.stim", FileNotFoundError),
        ("circuit.stim", FileNotFoundError),
        (3, TypeError),
        (None, TypeError),
    ]:
        with pytest.raises(error):
            circuit_text(wrong)
    with pytest.raises(FileNotFoundError):
        circuit_text(tmp_path / "missing.stim")


def test_bad_arguments_of_the_sampler():
    model = FaultModel("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]")
    for sample in (model.sample, CompiledDetectorSampler(model).sample):
        with pytest.raises(ValueError, match="shots is -1"):
            sample(-1)
        with pytest.raises(TypeError):
            sample(1.5)
    for seed in (-1, 2**64):
        with pytest.raises(ValueError, match="seed"):
            model.sample(1, seed=seed)
        with pytest.raises(ValueError, match="seed"):
            CompiledDetectorSampler(model, seed=seed)
    with pytest.raises(ValueError, match="multiple of chunk_shots"):
        model.sample(1, seed=1, first=1)
    assert model.sample(np.int64(3), seed=2**64 - 1)[0].shape == (3, 1)


def test_a_pickled_model_gives_the_same_shots_and_a_sampler_cannot_be_copied():
    model = FaultModel(MIXED)
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(model)).sample(1000, seed=3)[0], model.sample(1000, seed=3)[0]
    )
    for duplicate in (pickle.dumps, copy.copy, copy.deepcopy):
        with pytest.raises(TypeError, match="repeat the same shots"):
            duplicate(CompiledDetectorSampler(model))


# Decoding


def bposd(dem, **options):
    return pytest.importorskip("stimbposd").BPOSD(dem, **options)


def syndromes(circuit, shots=2000, seed=11):
    det, obs = FaultModel(circuit).sample(shots, seed=seed)
    assert det.any(axis=1).any() and not det.any(axis=1).all()  # both kinds of shots occur
    return det, obs


@pytest.mark.parametrize(
    "circuit",
    [generated("surface_code:rotated_memory_x", 3, 3, 0.01), repetition_blocks(0.05, 10)],
    ids=["surface", "10 observables"],
)
def test_predictions_are_those_of_the_wrapped_decoder(circuit):
    c = stim.Circuit(circuit_text(circuit))
    dem = c.detector_error_model(decompose_errors=True)
    det, _ = syndromes(c)
    bits = unpack(det, c.num_detectors)
    matching = pymatching.Matching.from_detector_error_model(dem)
    expected = np.packbits(matching.decode_batch(bits).astype(bool), axis=1, bitorder="little")
    for chosen in (
        None,
        "pymatching",
        matching,
        pymatching.Matching.from_detector_error_model,
        sinter.BUILT_IN_DECODERS["pymatching"],
    ):
        np.testing.assert_array_equal(Decoder(c, chosen)(det), expected)
    np.testing.assert_array_equal(Decoder(dem)(det), expected)

    options = dict(max_bp_iters=30, osd_method="osd_cs", osd_order=60)
    expected = np.packbits(bposd(dem, **options).decode_batch(bits), axis=1, bitorder="little")
    for chosen in (bposd(dem, **options), functools.partial(bposd, **options)):
        np.testing.assert_array_equal(Decoder(c, chosen)(det), expected)


@pytest.mark.parametrize("remember", [False, True])
def test_bp_osd_is_the_one_of_the_engine(remember):
    c = generated("color_code:memory_xyz", 3, 3, 0.01)
    dem = c.detector_error_model(decompose_errors=True)
    det, _ = syndromes(c)
    best, fast = (
        np.packbits(
            BpOsd(dem, **options).decode_batch(unpack(det, c.num_detectors)),
            axis=1,
            bitorder="little",
        )
        for options in ({}, dict(iterations=1, scale=1, order=0))
    )
    assert (best != fast).any()
    for chosen in ("bposd", BpOsd, BpOsd(dem)):
        decoder = Decoder(c, chosen, remember=remember)
        assert decoder.name == "BP+OSD" and not decoder.warnings
        np.testing.assert_array_equal(decoder(det), best)
    np.testing.assert_array_equal(
        Decoder(c, functools.partial(BpOsd, iterations=1, scale=1, order=0), remember=remember)(
            det
        ),
        fast,
    )


def test_bp_osd_of_the_engine_is_asked_once():
    """It always gives the same answer, so no shot is judged twice, and it is fast, so nothing is
    remembered.
    """
    c = generated("color_code:memory_xyz", 3, 3, 0.01)
    det, obs = syndromes(c, 20_000)
    for decoder in (Decoder(c, "bposd"), Decoder(c, BpOsd(c.detector_error_model()))):
        for calls in (1, 2):
            decoder.failures(det, obs)
            assert decoder.decoded == calls * det.any(axis=1).sum()


class Majority:
    """Decodes repetition_blocks. `form` turns the right answer into something else."""

    def __init__(self, form=lambda answer: answer):
        self.form, self.seen = form, []

    def decode_batch(self, det):
        assert det.dtype == bool
        self.seen.append(det.copy())
        # the last bit is wrong if only the second check sees it
        return self.form(det[:, 1::2] & ~det[:, 0::2])


def test_every_form_of_prediction_gives_the_exact_error_rate():
    p, shots = 0.1, 200_000
    q = 3 * p**2 - 2 * p**3
    for blocks in (1, 3, 9):
        c, ler = repetition_blocks(p, blocks), 1 - (1 - q) ** blocks
        forms = [
            lambda a: a,
            lambda a: a.astype(np.uint8),
            lambda a: a.astype(float),
            lambda a: a.astype(np.int64),
            lambda a: a.tolist(),
        ]
        if blocks == 1:
            forms += [
                lambda a: a[:, 0],
                lambda a: a[:, 0].astype(np.uint8),
                lambda a: a[:, 0].tolist(),
            ]
        failures = {
            Experiment(c, Majority(form)).failures(shots, seed=5)[0] for form in [*forms]
        } | {Experiment(c).failures(shots, seed=5)[0]}
        assert len(failures) == 1  # PyMatching decides like a majority vote
        assert abs(failures.pop() / shots - ler) < 4 * (ler * (1 - ler) / shots) ** 0.5
        if blocks < 9:
            assert Exact(Experiment(c, Majority())).ler() == pytest.approx(ler, rel=1e-12)


@pytest.mark.parametrize(
    "form",
    [
        lambda a: a.T,
        lambda a: a.ravel(),
        lambda a: a[:, :2],
        lambda a: np.concatenate([a, a], axis=1),
        lambda a: a[:-1],
        lambda a: a[0],
        lambda a: 2 * a.astype(int),
        lambda a: a - 0.5,
        lambda a: np.where(a, np.nan, 0),
        lambda a: None,
    ],
    ids=[
        "transposed",
        "flat",
        "one missing",
        "too many",
        "a shot less",
        "one shot",
        "twos",
        "halves",
        "nan",
        "nothing",
    ],
)
def test_malformed_predictions_are_refused(form):
    det, _ = syndromes(repetition_blocks(0.1, 3), 100)
    with pytest.raises(ValueError, match="Majority (returned|cannot decode)"):
        Decoder(repetition_blocks(0.1, 3), Majority(form))(det)


class Broken(sinter.Decoder):
    """A sinter decoder whose predictions have `extra` more bytes per shot, as sinter allows for
    discarded shots.
    """

    def __init__(self, extra):
        self.extra = extra

    def compile_decoder_for_dem(self, *, dem):
        return self

    def decode_shots_bit_packed(self, *, bit_packed_detection_event_data):
        return np.zeros((len(bit_packed_detection_event_data), 1 + self.extra), np.uint8)


def test_sinter_decoders_that_discard_shots_are_refused():
    assert not Decoder(repetition_blocks(0.1, 1), Broken(0))(np.array([[3]], np.uint8)).any()
    with pytest.raises(ValueError, match="Broken returned|Broken cannot decode"):
        Decoder(repetition_blocks(0.1, 1), Broken(1))
    # this was an error of Python about a missing dtype
    for result, what in (([[0]], "int64"), (None, "object")):
        decoder = Broken(0)
        decoder.decode_shots_bit_packed = lambda **_: result
        with pytest.raises(ValueError, match=f"Broken returned {what} .* instead of uint8"):
            Decoder(repetition_blocks(0.1, 1), decoder)


class Files(sinter.Decoder):
    """Matching for shots in a file. `log` gets the number of shots in every file."""

    def __init__(self, log):
        self.log = log

    def decode_via_files(
        self,
        *,
        num_shots,
        num_dets,
        num_obs,
        dem_path,
        dets_b8_in_path,
        obs_predictions_b8_out_path,
        tmp_dir,
    ):
        self.log.append(num_shots)
        # so it can only be used for the last circuit
        self.matching = matching_from(stim.DetectorErrorModel.from_file(dem_path))
        shots = stim.read_shot_data_file(path=dets_b8_in_path, format="b8", num_detectors=num_dets)
        stim.write_shot_data_file(
            data=self.matching.decode_batch(shots).astype(bool),
            path=obs_predictions_b8_out_path,
            format="b8",
            num_observables=num_obs,
        )


class Single(Files):
    """The same, and like in the package ldpc there is a method for a single shot, which works after
    the first file.
    """

    def __init__(self, log, change=lambda predicted: predicted):
        super().__init__(log)
        self.change = change

    def decode(self, shot):
        return self.change(self.matching.decode(shot))


def test_sinter_decoders_that_only_know_files():
    circuits = (
        generated("surface_code:rotated_memory_z", 3, 2, 0.02),
        generated("repetition_code:memory", 5, 3, 0.05),
    )
    for make, files in [
        (Files, [1, None]),
        (Single, [6]),  # the six test shots are enough
        # `decode` means something else
        (lambda log: Single(log, lambda predicted: 1 - predicted), [6, 1, None]),
        (lambda log: Single(log, lambda predicted: np.zeros(3)), [6, 1, None]),
    ]:
        chosen = make(log := [])
        # both are alive, but the object remembers only one circuit
        decoders = [Decoder(c, chosen) for c in circuits]
        for c, decoder in zip(circuits, decoders):
            det, _ = syndromes(c, 500)
            np.testing.assert_array_equal(decoder(det), Decoder(c, "pymatching")(det))
            assert len(np.unique(decoder(det))) == 2
        assert len(log) == 2 * len(files) and log[: len(files) - 1] == files[:-1], log
    pickle.loads(pickle.dumps(Decoder(circuits[0], Files([]))))

    class Ready(Files):
        def __init__(self):
            super().__init__([])

    assert Decoder(circuits[0], Ready).name == "Ready"  # the class instead of an object
    with pytest.raises(
        ValueError, match="Decoder cannot decode even an empty syndrome: Decoder didn't implement"
    ):
        Decoder(circuits[0], sinter.Decoder())


def test_the_decoders_of_ldpc():
    ldpc = pytest.importorskip("ldpc.sinter_decoders")
    c = generated("color_code:memory_xyz", 3, 2, 0.02)
    usual = Exact(Experiment(c, "bposd")).ler()
    for chosen in (
        ldpc.SinterBpOsdDecoder(max_iter=30, osd_method="osd_cs", osd_order=5),
        ldpc.SinterLsdDecoder(max_iter=30),
        ldpc.SinterBeliefFindDecoder(max_iter=30),
    ):
        experiment = Experiment(c, chosen)
        assert experiment.decoder.name.startswith("Sinter") and experiment.decoder._decoder.single
        ler = Exact(experiment).ler()
        assert usual / 1.5 < ler < 1.5 * usual
        # Some of them refuse a model with an error that no detector sees, so it is left out.
        noise = Experiment(
            str(c) + "\nX_ERROR(0.1) 99\nM 99\nOBSERVABLE_INCLUDE(0) rec[-1]", chosen
        )
        assert Exact(noise).ler() == pytest.approx(0.9 * ler + 0.1 * (1 - ler))


def test_only_shots_with_detection_events_are_decoded():
    c = repetition_blocks(0.05, 2)
    det, obs = syndromes(c)
    busy = det.any(axis=1)
    for remember, expected in ((False, busy.sum()), (True, len(np.unique(det[busy], axis=0)))):
        majority = Majority()
        decoder = Decoder(c, majority, remember=remember)
        majority.seen.clear()
        predicted = decoder(det)
        seen = np.concatenate(majority.seen)
        # it may guess, so every fourth new syndrome is decoded twice
        again = expected // 4 if remember else 0
        assert len(seen) == decoder.decoded == expected + again and seen.any(axis=1).all()
        if remember:
            one_by_one = Decoder(c, Majority(), remember=True)
            assert [
                one_by_one(shot[None])[0].tolist() for shot in det
            ] == predicted.tolist() and one_by_one.decoded <= 4 / 3 * expected
        assert not predicted[~busy].any() and predicted[busy].any()
        np.testing.assert_array_equal(decoder.failures(det, obs), (predicted != obs).any(axis=1))
        # a few shots are judged a second time
        assert (
            0
            <= decoder.decoded - expected * (1 if remember else 2) - again
            <= (expected + len(det) / 16) / 64
        )

    # a decoder may predict flips for the empty syndrome
    inverted = Decoder(c, Majority(lambda a: ~a))
    np.testing.assert_array_equal(inverted(det), predicted ^ 3)


def test_a_decoder_that_guesses_is_refused():
    """Equal shots are judged once, so a decoder that gives up now and then gave 0 to 8 % of the
    true logical error rate with every method, mostly without a warning.
    """
    c = generated("repetition_code:memory", 5, 2, 1e-3)

    class GivesUp:
        def __init__(self, dem, often=0.1):
            self.matching, self.often, self.rng = (
                pymatching.Matching.from_detector_error_model(dem),
                often,
                np.random.default_rng(1),
            )

        def decode_batch(self, det):
            return self.matching.decode_batch(det) * (self.rng.random((len(det), 1)) >= self.often)

    def ler(often):
        return Exact(Experiment(c, lambda dem: GivesUp(dem, often))).ler()

    methods = (
        Exact,
        *(
            functools.partial(method, shots=50_000)
            for method in (ladder, splitting, stratified, importance, min_weight)
        ),
    )
    for method, remember in itertools.product(methods, (None, False)):
        with pytest.raises(Guesses, match="different predictions for the same detectors"):
            method(Experiment(c, Decoder(c, GivesUp, remember=remember)))
    with pytest.raises(Guesses, match="different predictions for the same detectors"):
        monte_carlo(Experiment(c, GivesUp), shots=5_000_000)
    truth, alone = (
        0.9 * ler(0) + 0.1 * ler(1),
        monte_carlo(Experiment(c, Decoder(c, GivesUp, remember=False)), shots=1_000_000),
    )
    assert covers(alone, truth)
    decoder = Decoder(c, remember=True)
    decoder.forget()
    # also in the processes that get it
    assert decoder._memory is pickle.loads(pickle.dumps(decoder))._memory is None


class Once:
    """Matching, but at the first sight of detector 3 it is wrong about one shot: the last one with
    this detector.
    """

    def __init__(self, dem):
        self.matching, self.wrong = pymatching.Matching.from_detector_error_model(dem), True

    def decode_batch(self, det):
        predicted, rows = self.matching.decode_batch(det), np.flatnonzero(det[:, 3])
        if self.wrong and len(rows):
            predicted[rows[-1]], self.wrong = predicted[rows[-1]] ^ 1, False
        return predicted


@pytest.mark.parametrize("remember", [False, True])
def test_an_unknown_decoder_is_asked_again_about_failures_first(remember):
    """At most 33 of 2000 shots are judged twice.

    A wrong guess is noticed all the same if it makes one failure, or 1000 because it is remembered.
    """
    c = generated("repetition_code:memory", 5, 2, 1e-3)
    det = np.repeat(
        np.packbits(np.eye(c.num_detectors, dtype=bool)[[1, 3]], axis=1, bitorder="little"),
        1000,
        axis=0,
    )
    with pytest.raises(Guesses):
        Decoder(c, Once, remember=remember).failures(det, Decoder(c)(det), may_guess=remember)


def test_a_decoder_that_needs_a_second_for_every_call_is_asked_again_now_and_then(monkeypatch):
    """The second look was a call of its own after every other one, so it took half of the time."""
    now, calls = 0.0, 0

    class Program(Majority):
        def decode_batch(self, det):
            nonlocal now, calls
            now, calls = now + 1.0, calls + 1
            return super().decode_batch(det)

    monkeypatch.setattr(time, "perf_counter", lambda: now)
    c = repetition_blocks(0.05, 2)
    decoder, (det, obs) = Decoder(c, Program(), remember=False), syndromes(c, 5000)
    calls = 0
    for _ in range(200):
        decoder.failures(det, obs)
    assert 205 <= calls <= 220 and (decoder.quickest, decoder.seconds) == (1.0, calls)


class Moody:
    """Predicts a flip now and then, whatever it sees."""

    def __init__(self, seed, often):
        self.random, self.often = np.random.default_rng(seed), often

    def decode_batch(self, det):
        return self.random.random((len(det), 1)) < self.often


class Fickle:
    """Changes its mind about one syndrome of ten detectors whenever it sees it."""

    def __init__(self, one):
        self.one, self.times = one, 0

    def decode_batch(self, det):
        mine = det @ (1 << np.arange(10)) == self.one
        self.times += mine.any()
        return (mine & (self.times % 2 == 1))[:, None]


class Lazy(pymatching.Matching):
    """Looks like matching, but gives up now and then."""

    def decode_batch(self, det, **options):
        return super().decode_batch(det, **options) & (
            np.random.default_rng().random((len(det), 1)) < 0.5
        )


def test_a_small_code_shows_that_a_decoder_guesses(monkeypatch):
    """It has only few syndromes.

    At the beginning every fourth one is decoded twice, and all of them many times for an exact
    answer.
    """
    c = generated("repetition_code:memory", 3, 4, 1e-3)

    def noticed(work):
        count = 0
        for seed in range(20):
            try:
                work(seed)
            except Guesses:
                count += 1
        return count

    assert (
        noticed(
            lambda seed: Decoder(c, Moody(seed, 0.03))(
                np.arange(1, 201, dtype="<u2").view(np.uint8).reshape(200, 2)
            )
        )
        > 15
    )
    c = generated("repetition_code:memory", 3, 2, 1e-3)
    monkeypatch.setattr("time.perf_counter", lambda: 0.0)  # it stops after a while, but not here
    assert (
        noticed(lambda seed: Exact(Experiment(c, Decoder(c, Moody(seed, 0.0003), remember=False))))
        == 20
    )
    every = np.arange(1024, dtype="<u2").view(np.uint8).reshape(-1, 2)
    for one in (1, 64, 700, 1023):
        decoder = Decoder(
            generated("repetition_code:memory", 3, 4, 1e-3), Fickle(one), remember=False
        )
        with pytest.raises(Guesses):
            decoder.confirm(every, decoder(every), seconds=60)
    lazy = Lazy()
    lazy.__dict__.update(
        vars(
            pymatching.Matching.from_detector_error_model(
                c.detector_error_model(decompose_errors=True)
            )
        )
    )
    with pytest.raises(Guesses, match="Lazy gives different predictions"):
        Exact(Experiment(c, lazy))


def test_the_memory_for_predictions_is_bounded(monkeypatch):
    c = generated("surface_code:rotated_memory_z", 3, 3, 0.02)
    det, _ = syndromes(c, 5000)
    expected = Decoder(c, remember=False)(det)
    monkeypatch.setattr(decoding, "MEMORY", 100_000)
    decoder = Decoder(c, remember=True)
    for part in np.array_split(np.arange(5000), 20):
        np.testing.assert_array_equal(decoder(det[part]), expected[part])
        assert len(decoder._memory) * 200 < 100_000
    assert decoder.decoded > len(decoder._memory) > 0


HYPER = """
R 0 1 2 3
X_ERROR(0.1) 3
CX 3 0 3 1 3 2
M 0 1 2 3
DETECTOR rec[-4]
DETECTOR rec[-3]
DETECTOR rec[-2]
OBSERVABLE_INCLUDE(0) rec[-1]
"""


def test_matching_never_ignores_large_errors_silently(monkeypatch):
    undecomposed = stim.Circuit(HYPER).detector_error_model()
    # Stim splits this error into D0 ^ D1 ^ D2 ^ L0, and matching would ignore the last part.
    observable_alone = stim.DetectorErrorModel(
        "error(0.01) D0 D1 D2 L0\nerror(0.02) D0\nerror(0.02) D1\nerror(0.03) D2"
    )
    assert "^ L0" in str(
        stim.Circuit(decoding.error_model_circuit(observable_alone)).detector_error_model(
            decompose_errors=True
        )
    )
    objects = pymatching.Matching.from_detector_error_model, sinter.BUILT_IN_DECODERS["pymatching"]
    larger, alone = (
        "PyMatching would ignore errors that flip more than two detectors",
        "PyMatching would ignore parts of errors that flip an observable but no detector",
    )
    for source, why in (
        (HYPER, larger),
        (undecomposed, larger),
        (observable_alone, alone),
        (decoding.error_model_circuit(observable_alone), alone),
    ):
        for chosen in ("correlated", *objects, *["pymatching"] * (why is larger)):
            with pytest.raises(ValueError, match=f'{why}.* use decoder="bposd"'):
                Decoder(source, chosen)
        usual = Decoder(source)  # nobody asked for matching, so the decoder is one that can do it
        assert usual.name == "BP+OSD" and usual.reason == why
        # those who ask for PyMatching by name get what it does with Stim's parts, and hear what
        # this costs
        if why is alone:
            assert usual(np.array([[7]], np.uint8)) == 1
            for matching in ("pymatching", decoders.matching()):
                assert Decoder(source, matching)(np.array([[7]], np.uint8)) == 0
                assert any(
                    "decodes single errors wrongly that BP+OSD corrects" in warning
                    for warning in logical_error_rate(source, decoder=matching).warnings
                )
    assert abs(Exact(Experiment(HYPER)).ler()) < 1e-15  # the only error has a syndrome of its own
    monkeypatch.setitem(sys.modules, "stimbposd", None)  # as if it were not installed
    assert Decoder(HYPER).name == Decoder(HYPER, "bposd").name == "BP+OSD"
    with pytest.raises(
        ImportError, match="decoding.bposd needs the package stimbposd: pip install stimbposd"
    ):
        Decoder(HYPER, decoding.bposd)

    # Stim can split the errors of the surface code. PyMatching with the unsplit model is worse,
    # which must not happen here.
    c = generated("surface_code:rotated_memory_z", 3, 2, 0.01)
    good = pymatching.Matching.from_detector_error_model(
        c.detector_error_model(decompose_errors=True)
    )
    bad = pymatching.Matching.from_detector_error_model(c.detector_error_model())
    exact = [Exact(Experiment(c, chosen)).ler() for chosen in (None, good, bad)]
    assert exact[0] == exact[1] < 0.98 * exact[2]


@pytest.mark.parametrize(
    "noise",
    [
        "PAULI_CHANNEL_1(0.02, 0.05, 0.01)",
        "HERALDED_ERASE(0.1)",
        "E(0.05) X0\nELSE_CORRELATED_ERROR(0.1)",
    ],
)
def test_exclusive_errors_are_decoded_and_sampled(noise):
    """Stim refuses the error model of these channels by default; the decoder gets the independent
    approximation.
    """
    heralds = 1 if "HERALDED" in noise else 0
    target = " X1 X2" if "ELSE" in noise else " 1"
    c = (
        f"R 0 1 2\n{noise}{target}\nX_ERROR(0.1) 0 1 2\nM 0 1 2\nDETECTOR rec[-3] "
        "rec[-2]\nDETECTOR rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    c += "\nDETECTOR rec[-4]" * heralds
    for chosen in (None, "bposd"):
        e = Experiment(c, chosen)
        ler, shots = Exact(e).ler(), 300_000
        assert 0.01 < ler < 0.2
        assert (
            abs(e.failures(shots, seed=8)[0] / shots - ler) < 4 * (ler * (1 - ler) / shots) ** 0.5
        )


@pytest.mark.parametrize(
    "chosen",
    [
        "pymatching",
        "bposd",
        sinter.BUILT_IN_DECODERS["pymatching"],
        pymatching.Matching.from_detector_error_model,
    ],
)
def test_errors_that_are_more_likely_than_not(chosen):
    """Errors with p > 1/2 are ordinary errors on top of a known flip, so the error rate is that of
    the ordinary ones.
    """
    code = (
        "M 0 1 2\nDETECTOR rec[-3] rec[-2]\nDETECTOR rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    probabilities = [0.1, 0.2, 0.15]
    ler = (
        sum(a * b * (1 - c) for a, b, c in ((0.1, 0.2, 0.15), (0.1, 0.15, 0.2), (0.2, 0.15, 0.1)))
        + 0.1 * 0.2 * 0.15
    )
    for flipped in range(8):
        # either a separate error of probability 1, or one error of probability 1 - p
        for certain in (True, False):
            noise = ""
            for q, p in enumerate(probabilities):
                always = flipped >> q & 1
                noise += (
                    f"X_ERROR(1) {q}\n" * (always and certain)
                    + f"X_ERROR({1 - p if always and not certain else p!r}) {q}\n"
                )
            assert Exact(Experiment("R 0 1 2\n" + noise + code, chosen)).ler() == pytest.approx(
                ler, rel=1e-9
            ), (flipped, certain)
    # A certain flip of detectors only, in a part of the graph that matching need not look at. They
    # may be the first or the last ones.
    flipped, usual = (
        "\nX_ERROR(1) 3\nM 3\nDETECTOR rec[-1]\nX_ERROR(1) 4\nM 4\nDETECTOR rec[-1]\n",
        "R 0 1 2\nX_ERROR(0.1) 0 1 2\n" + code,
    )
    for text in (flipped + usual, usual + flipped):
        assert Exact(Experiment(text, chosen)).ler() == pytest.approx(0.028)
    # Nothing announces a flip that no detector sees.
    for p in (0.1, 0.5, 0.7, 1):
        assert Exact(
            Experiment(f"X_ERROR({p}) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", chosen)
        ).ler() == pytest.approx(p)


@pytest.mark.parametrize("p", [0.8, 0.95, 1])
def test_channels_that_mix_more_than_completely(p):
    """Stim has no error model for them, but the decoder only needs a rough one."""
    for gate, qubits, both in (("DEPOLARIZE1", "0", 2 / 3 * p), ("DEPOLARIZE2", "0 1", 8 / 15 * p)):
        c = f"R 0 1\n{gate}[a tag]({p}) {qubits}\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-2]"
        assert Exact(Experiment(c)).ler() == pytest.approx(both)
        assert Exact(Experiment(c + "\nDETECTOR rec[-2]")).ler() == pytest.approx(0, abs=1e-15)


def symptoms(dem):
    """The probability of every set of symptoms."""
    found = collections.defaultdict(float)
    for error in dem.flattened():
        if error.type == "error":
            flipped = functools.reduce(
                set.symmetric_difference,
                ({str(t)} for t in error.targets_copy() if not t.is_separator()),
                set(),
            )
            p, q = error.args_copy()[0], found[frozenset(flipped)]
            found[frozenset(flipped)] = p * (1 - q) + q * (1 - p)
    return found


def test_an_error_model_becomes_a_circuit_with_the_same_error_model():
    c = generated("surface_code:rotated_memory_z", 3, 2, 0.01)
    whole, split = c.detector_error_model(), c.detector_error_model(decompose_errors=True)
    # Stim can split the errors of the first model by way of the circuit, but knows less about them:
    # that decoder is a little worse.
    for dem, tolerance in ((whole, 0.05), (split, 1e-9)):
        text = decoding.error_model_circuit(dem)
        assert symptoms(stim.Circuit(text).detector_error_model()) == pytest.approx(
            symptoms(whole), rel=1e-12
        )
        assert Decoder(dem).name == "PyMatching"
        assert Exact(Experiment(text, Decoder(dem))).ler() == pytest.approx(
            Exact(Experiment(c)).ler(), rel=tolerance
        )
    # Targets that occur twice cancel, loops are unrolled, and an error without targets is none.
    dem = stim.DetectorErrorModel(
        "repeat 2 {\n error(0.1) D0 D1 ^ D1 L1\n shift_detectors 1\n}\nerror(0.2)\nerror(0.25) "
        "L0\ndetector D2"
    )
    text = decoding.error_model_circuit(dem)
    assert text.split("\n")[:3] == ["E(0.1) X0 X6", "E(0.1) X1 X6", "E(0.25) X5"]
    assert FaultModel(text).num_detectors == 5 and FaultModel(text).num_observables == 2


def test_bposd_believes_in_the_most_likely_observables():
    """If several errors flip the same detectors; the package stimbposd believes in those of the
    last one.
    """
    decoders = [BpOsd, *([decoding.bposd] if importlib.util.find_spec("stimbposd") else [])]
    rare, frequent = "error(0.1) D0 D1 L0", "error(0.06) D0 D1"
    for errors, flips in (
        ([frequent, rare], True),
        ([rare, frequent], True),
        ([rare, frequent, frequent], False),
        ([frequent, frequent, rare], False),
        ([rare, frequent, "error(0.06) D0 ^ D1 L0 ^ L0", "error(0.3)"], False),
    ):
        dem = stim.DetectorErrorModel("\n".join([*errors, "error(0.01) D0", "error(0.01) D1 L1"]))
        for decoder in decoders:
            assert decoder(dem).decode_batch(np.ones((1, 2), bool)).tolist() == [[flips, False]]
    dem = generated("surface_code:rotated_memory_z", 3, 2, 0.01).detector_error_model()
    assert dem + decoding._last_word(dem) == dem  # nothing changes where all errors look different


def test_bposd_works_without_its_table_where_that_would_not_fit(monkeypatch):
    pytest.importorskip("stimbposd")
    dem = generated("surface_code:rotated_memory_z", 3, 2, 0.01).detector_error_model()
    syndromes = np.random.default_rng(1).random((300, dem.num_detectors)) < 0.3
    first, best = (
        decoding.bposd(dem, osd_method=method).decode_batch(syndromes).tolist()
        for method in ("osd_0", "osd_cs")
    )
    assert first != best == decoding.bposd(dem).decode_batch(syndromes).tolist()
    assert Decoder(dem, decoding.bposd).warnings == ()
    with pytest.raises(
        ValueError, match='needs a table of [0-9]+ GB for this circuit; "osd_0" needs none'
    ):
        decoding.bposd(dem, osd_method="osd_e")  # 2^60 rows
    monkeypatch.setattr(decoding, "SWEEP", 1000)
    small = Decoder(dem, decoding.bposd)
    assert "first solution" in small.warnings[0]
    assert small._decoder.decode_batch(syndromes).tolist() == first


def misled(rate):
    """Three errors with the detectors D0, D1 and D0 D1.

    If the last one happens, matching finds the first two, and misses that it flips L0.
    """
    return f"error(0.01) D0\nerror(0.01) D1\nerror({rate}) D0 L0 ^ D1"


@pytest.mark.parametrize(
    # the part of the noise that only BP+OSD corrects, and the logical error rates
    "model, missed, matching, usual",
    [
        (misled(0.005), 0.2, 0.005, 2e-4),
        # nobody has to correct an error that no observable sees, but it is noise
        (misled(0.005) + "\nerror(0.6) D2", 0.005 / 0.425, None, None),
        (misled(1e-4), 1e-4 / 0.0201, 1e-4, 1e-4),  # too rare: a warning is enough
        ("repeat 3000 {\n" + misled(0.005) + "\nshift_detectors 2\n}", 0.2, None, None),
        (misled(0.005).replace("error", f"error[{5000 * 'x'}]"), 0.2, None, None),
        # it takes the error that comes first, however rare it is
        ("error(0.001) D0 L0\nerror(0.2) D0", 0.199 / 0.201, 0.2, 0.001),
        ("error(0.2) D0\nerror(0.001) D0 L0", 0, 0.001, 0.001),
        ("error(0.1) D0\nerror(0.1) D0 L0", 0, 0.1, 0.1),  # nobody can tell them apart
        ("error(0.1) D1 ^ D0 L0\nerror(0.1) D0 L1", 0.5, None, None),
        ("error(0.1) D0\nshift_detectors 1\nerror(0.1) D0 L0", 0, 0, 0),
        ("error(0.1) L0\nerror(0.1) D0 L0", 0, 0.1, 0.1),
        ("error(0) D0 L0\nerror(0.1) D0", 0, None, None),
    ],
)
def test_matching_is_not_the_default_if_it_misses_single_errors(model, missed, matching, usual):
    dem = stim.DetectorErrorModel(model)
    asked, free = Decoder(dem, "pymatching"), Decoder(dem)
    assert asked._missed == pytest.approx(missed, rel=1e-3) and free.name == (
        "BP+OSD" if missed > 0.007 else "PyMatching"
    )
    said = [warning for warning in asked.warnings if "single errors wrongly" in warning]
    assert [f"({100 * missed:.2g} % of the noise)" in warning for warning in said] == [True] * bool(
        missed
    )
    assert (
        free.warnings == (() if missed > 0.007 else asked.warnings)
        and Decoder(dem, "bposd").warnings == ()
    )
    assert (
        free.reason
        == (
            f"PyMatching would decode single errors wrongly that are {100 * missed:.2g} % of the "
            "noise"
            if missed > 0.007
            else ""
        )
        and asked.reason == ""
    )
    if usual is not None:
        for decoder, ler in ((asked, matching), (free, usual)):
            assert Exact(
                Experiment(decoding.error_model_circuit(dem), decoder)
            ).ler() == pytest.approx(ler, rel=0.05)


def test_codes_that_mislead_matching():
    """Every single error of the Steane code with flags can be corrected.

    Matching misses many, and the logical error rate would seem to be proportional to p.
    """
    code = steaneCode("Flag")
    code.rounds = 3
    code.construct_circuit()
    noisy = SD6NoiseModel(1e-3).apply(code.stimcirc)
    usual, matching = Decoder(noisy), Decoder(noisy, "pymatching")
    lost = {"BP+OSD": 0.0, "PyMatching": 0.0}
    for error in noisy.detector_error_model().flattened():
        if error.type == "error":
            det, obs = (
                np.zeros((1, noisy.num_detectors), bool),
                np.zeros((1, noisy.num_observables), bool),
            )
            for target in error.targets_copy():
                (det if target.is_relative_detector_id() else obs)[0, target.val] = True
            for decoder in (usual, matching):
                lost[decoder.name] += (
                    error.args_copy()[0]
                    * decoder.failures(
                        *(np.packbits(bits, axis=1, bitorder="little") for bits in (det, obs))
                    )[0]
                )
    assert lost["BP+OSD"] == 0 and lost["PyMatching"] > 0.02
    for p in (1e-5, 0.1):  # the strength of the noise makes no difference
        for name, rounds, expected in (
            ("color_code:memory_xyz", 2, "BP+OSD"),
            ("color_code:memory_xyz", 3, "BP+OSD"),
            ("surface_code:rotated_memory_x", 3, "PyMatching"),
        ):
            assert Decoder(generated(name, 3, rounds, p)).name == expected
    # with a line for the coordinates of every detector
    c = generated("surface_code:rotated_memory_z", 5, 5, 1e-5)
    assert Decoder(c).warnings == Decoder(c, "bposd").warnings == ()


def test_loops_of_a_model_stay_loops():
    # Small probabilities must not be mistaken for large ones, 1e-05 for 1: then nothing is
    # rewritten and loops stay loops.
    c = generated("repetition_code:memory", 3, 1000, 1e-5)
    assert "repeat" in str(Decoder(c)._model) and Decoder(c)._always is None


def test_a_matching_that_knows_correlations_uses_them():
    """PyMatching builds it with enable_correlations=True, but decode_batch then decodes without
    them unless it is told the same.
    """
    c = generated("surface_code:rotated_memory_z", 5, 5, 0.01)
    model = c.detector_error_model(decompose_errors=True)
    mine = pymatching.Matching.from_detector_error_model(model, enable_correlations=True)
    det, obs = FaultModel(c).sample(50_000, seed=8)
    failures = {}
    for name, chosen in (
        ("mine", mine),
        (
            "function",
            lambda dem: pymatching.Matching.from_detector_error_model(
                dem, enable_correlations=True
            ),
        ),
        ("correlated", "correlated"),
        ("by_basis", "correlated_by_basis"),
        ("plain", matching_from),
        ("own", matching_from(model)),
    ):
        decoder = Decoder(c, chosen)
        failures[name] = decoder.failures(det, obs).sum()
        assert decoder.name == "PyMatching" + " with correlations" * (
            name not in ("plain", "own")
        ) and (chains_of(Experiment(c, decoder)) is None) == (name not in ("plain", "own"))
    assert (
        failures["mine"]
        == failures["function"]
        == failures["correlated"]
        < 0.92 * failures["plain"]
        and failures["plain"] == failures["own"] > 1000
    )
    assert failures["by_basis"] < failures["correlated"]


@pytest.mark.parametrize("basis", ["x", "z"])
def test_single_errors_in_two_passes(basis):
    """Stim splits some errors into two edges to the boundary although one edge joins the two
    detectors. Matching in two passes then decodes single errors wrongly. With parts of one basis it
    corrects all of them, also if the error model comes with the parts of Stim.
    """
    c = generated(f"surface_code:rotated_memory_{basis}", 3, 3, 0.001)
    split = c.detector_error_model(decompose_errors=True)
    det, obs = every_single_error(split)
    for source in (c, split, c.detector_error_model()):
        both = Decoder(source, "correlated_by_basis")
        assert not both.failures(det, obs).any() and not both.warnings
    old = Decoder(c, "correlated")
    wrong = old.failures(det, obs).sum()
    assert wrong and f"decodes {wrong} of {len(det)} single errors wrongly" in old.warnings[0]
    assert 'decoder="correlated_by_basis"' in old.warnings[0]
    assert 'decoder="bposd"' in old.warnings[1]


def with_crosstalk(circuit, p):
    """Neighbours in a layer of gates CX also have a common error XXXX or ZZZZ."""
    out = stim.Circuit()
    for step in circuit.flattened():
        out.append(step)
        if step.name == "CX":
            qubits = [t.value for t in step.targets_copy()]
            for i in range(0, len(qubits) - 3, 4):
                for kind, q in ("X", p), ("Z", p / 2):
                    out.append_from_stim_program_text(
                        f"E({q}) " + " ".join(f"{kind}{a}" for a in qubits[i : i + 4])
                    )
    return out


def test_the_circuit_tells_the_bases():
    """With crosstalk at distance 3, nearly every pair of detectors does the same as two smaller
    errors. The circuit still knows which pairs belong to one basis, and none is lost.
    """
    circuit = with_crosstalk(generated("surface_code:rotated_memory_z", 3, 3, 0.003), 0.0004)
    det, obs = circuit.compile_detector_sampler(seed=4).sample(
        100_000, separate_observables=True, bit_packed=True
    )
    new, old, plain = (
        Decoder(circuit, x) for x in ("correlated_by_basis", "correlated", "pymatching")
    )
    failures = [x.failures(det, obs).sum() for x in (new, old, plain)]
    assert failures[0] < 0.95 * failures[1] and failures[0] < 1.02 * failures[2]
    # a model alone does not tell it: then the parts of Stim are better, and they are taken
    given = Decoder(circuit.detector_error_model(decompose_errors=True), "correlated_by_basis")
    assert given.failures(det, obs).sum() == failures[1]


def test_bases_in_another_frame():
    """Which Pauli error flips detectors of both bases depends on the frame: Y in the usual circuits,
    Z in the XY code. The bases do not depend on it, and neither do the failures.
    """
    plain = generated("surface_code:rotated_memory_z", 3, 3, 0.004)
    usual, _ = decoding._pairs_in_one_basis(plain)
    det, obs = plain.compile_detector_sampler(seed=6).sample(
        50_000, separate_observables=True, bit_packed=True
    )
    failures = Decoder(plain, "correlated_by_basis").failures(det, obs).sum()
    for turn, back in (("C_XYZ", "C_ZYX"), ("H_YZ", "H_YZ"), ("H", "H")):
        turned = stim.Circuit("HERALDED_ERASE(0.1) 0\nMPAD 0")
        for step in plain.flattened():
            qubits = [t.value for t in step.targets_copy() if t.is_qubit_target]
            if qubits:
                turned.append(back, qubits)
                turned.append(step)
                turned.append(turn, qubits)
            else:
                turned.append(step)
        found, _ = decoding._pairs_in_one_basis(turned)
        assert {(*x,) for x in found.tolist()} == {(*x,) for x in usual.tolist()}
        ends = coo_array((np.ones(len(found)), found.T), [plain.num_detectors] * 2)
        assert connected_components(ends)[0] == 2
        assert Decoder(turned, "correlated_by_basis").failures(det, obs).sum() == failures


def test_a_folded_patch_does_not_have_two_bases():
    """A gate S on the whole patch makes a Z check out of an X check and a Z check. So there are no
    parts of one basis, and Stim's are kept: with others, matching failed 6 to 13 % more often.
    """
    p = Program()
    a = p.block(codes.planar_code(3), "+")
    for gate in (p.s, p.s, None):
        p.idle(2)
        if gate:
            gate(a)
    p.measure(a, "X")
    circuit = stim.Circuit()  # only detectors: the observables need BP+OSD
    for step in SD6NoiseModel(0.001).apply(p.circuit()).flattened():
        if step.name != "OBSERVABLE_INCLUDE":
            circuit.append(step)
    model = circuit.detector_error_model(decompose_errors=True)
    assert decoding._by_basis(model, circuit) is not None
    assert decoding._by_basis(model, circuit, two=True) is None
    folded = Decoder(circuit, "correlated_by_basis")
    assert folded._model == Decoder(circuit, "correlated")._model
    assert folded.reason == "the parts of errors are Stim's: this circuit has none of one basis"
    usual = generated("surface_code:rotated_memory_z", 3, 3, 0.001)
    model = usual.detector_error_model(decompose_errors=True)
    assert decoding._by_basis(model, usual, two=True) == decoding._by_basis(model, usual)
    for name, why in (
        ("correlated_by_basis", "the parts of errors are those of one basis"),
        ("correlated", ""),
        ("pymatching", ""),
    ):
        assert Decoder(usual, name).reason == why
    answer = logical_error_rate(usual, decoder="correlated_by_basis", seconds=1)
    assert f"PyMatching with correlations ({answer.decoder_reason})" in str(answer)


def every_single_error(model):
    """The detectors and the observables that each error of a model flips, in packed rows."""
    errors = [error for error in model.flattened() if error.type == "error"]
    det, obs = (
        np.zeros((len(errors), size), bool) for size in (model.num_detectors, model.num_observables)
    )
    for i, error in enumerate(errors):
        for t in error.targets_copy():
            if not t.is_separator():
                (det if t.is_relative_detector_id() else obs)[i, t.val] ^= True
    return tuple(np.packbits(x, axis=1, bitorder="little") for x in (det, obs))


def test_parts_that_never_happen_alone():
    """Here D1 looks like a herald. But D0 and D1 only flip together, so they are one edge, and
    matching with correlations corrects both errors. Two parts would mislead it.
    """
    model = stim.DetectorErrorModel("error(0.1) D1 ^ D0 L0\nerror(0.1) D0 L1")
    det, obs = every_single_error(model)
    assert not Decoder(model, "correlated_by_basis").failures(det, obs).any()
    for name in ("pymatching", "correlated"):
        assert Decoder(model, name).failures(det, obs).tolist() == [False, True]


def test_heralds_are_used():
    """Erased qubits of a repetition code, then perfect measurements.

    If the decoder knows what was erased, it fails in half of the shots without a qubit left. If
    not, two flips are enough. Plain matching does not know it: Stim splits the error `herald, X`
    into two parts.
    """
    p, matching = 0.1, sinter.BUILT_IN_DECODERS
    c = (
        "HERALDED_ERASE(0.1) 0 1 2\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nM 0 1 "
        "2\nDETECTOR rec[-3] rec[-2]\nDETECTOR rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-3]"
    )
    model = stim.Circuit(c).detector_error_model(
        decompose_errors=True, approximate_disjoint_errors=True
    )
    known, unknown = p**3 / 2, 3 * (p / 2) ** 2 * (1 - p / 2) + (p / 2) ** 3
    for chosen in (None, "correlated", "bposd", matching["pymatching-correlated"]):
        decoder = Decoder(c, chosen)
        assert (
            Exact(Experiment(c, decoder)).ler() == pytest.approx(known)
            and not decoder.warnings
            and decoder.sees.all()
        )
        # `min_weight` must know that this is not a matching of least weight
        assert chains_of(Experiment(c, decoder)) is None
    assert (
        Decoder(c).name == Decoder(model).name == "PyMatching with correlations"
        and "there are heralds" in Decoder(c).reason
        and not decoder.reason
    )
    for chosen in ("pymatching", matching["pymatching"]):
        decoder = Decoder(c, chosen)
        assert (
            Exact(Experiment(c, decoder)).ler() == pytest.approx(unknown)
            and "no use of heralds (D0 and 2 other detectors)" in decoder.warnings[0]
        )
    # it refuses a detector that no error flips, as the herald of leakage
    for chosen in (None, matching["pymatching-correlated"]):
        assert Decoder(c + "\nMPAD 0\nDETECTOR rec[-1]", chosen).sees.tolist() == [True] * 5 + [
            False
        ]
    # errors in two parts, but every detector has neighbours
    usual = Decoder(generated("surface_code:rotated_memory_z", 3, 3, 0.01))
    assert usual.name == "PyMatching" and not usual.warnings


def test_detectors_that_cannot_change_a_prediction():
    """A memory experiment has separate matching graphs for the two bases, and only one of them
    holds the observable.
    """
    for name, d, rounds, expected in [
        ("rotated_memory_z", 5, 5, 12 * 6),
        ("rotated_memory_x", 3, 7, 4 * 8),
        ("unrotated_memory_x", 4, 3, 12 * 4),
    ]:
        c = generated("surface_code:" + name, d, rounds, 0.02)
        det, _ = FaultModel(c).sample(20_000, seed=6)
        for chosen in (None, sinter.BUILT_IN_DECODERS["pymatching"]):
            decoder = Decoder(c, chosen)
            assert decoder.sees.sum() == expected < c.num_detectors == len(decoder.sees)
            np.testing.assert_array_equal(
                decoder(det & np.packbits(decoder.sees, bitorder="little")), decoder(det)
            )
        # This one also learns from the other basis.
        both = Decoder(c, sinter.BUILT_IN_DECODERS["pymatching-correlated"])
        assert (
            both.sees.all()
            and (both(det & np.packbits(decoder.sees, bitorder="little")) != both(det)).any()
        )
    assert Decoder(generated("repetition_code:memory", 5, 3, 0.01)).sees.all()
    # nothing is known about other decoders
    assert Decoder(repetition_blocks(0.1, 2), Majority()).sees.all()

    # that no error flips
    assert Decoder(repetition_blocks(0.1, 2) + "DETECTOR", "bposd").sees.tolist() == [True] * 4 + [
        False
    ]
    # twice the same bit: the second observable never flips
    c = repetition_blocks(0.1, 2) + "OBSERVABLE_INCLUDE(1) rec[-1]"
    assert Decoder(c).sees.tolist() == [True, True, False, False]
    # the same graph with a node for the boundary, which joins the two parts
    m = pymatching.Matching()
    for a in (0, 2):
        m.add_edge(a, a + 1)
        m.add_edge(a, 4)
        m.add_edge(a + 1, 4, fault_ids=0 if a == 0 else None)
    m.set_boundary_nodes({4})
    m.ensure_num_fault_ids(2)
    assert Decoder(c, m).sees.all()


def matching_from(dem):
    return pymatching.Matching.from_detector_error_model(dem)


def test_a_decoder_is_rebuilt_in_another_process():
    c = generated("surface_code:rotated_memory_z", 3, 3, 0.01)
    det, _ = syndromes(c)
    chosen = [
        None,
        "correlated",
        matching_from,
        sinter.BUILT_IN_DECODERS["pymatching"],
        "bposd",
        functools.partial(bposd, max_bp_iters=5),
    ]
    for decoder in [Decoder(c, x) for x in chosen] + [
        Decoder(c.detector_error_model(decompose_errors=True))
    ]:
        again = pickle.loads(pickle.dumps(decoder))
        assert again.name == decoder.name and again.batch == decoder.batch
        np.testing.assert_array_equal(again(det), decoder(det))

    def local(dem):
        return matching_from(dem)

    for hopeless in (local, matching_from(c.detector_error_model(decompose_errors=True))):
        with pytest.raises(TypeError, match="Pass a function that builds the decoder"):
            pickle.dumps(Decoder(c, hopeless))


def test_the_number_of_processes_does_not_matter():
    c = generated("surface_code:rotated_memory_z", 3, 2, 0.01)
    runs = []
    for workers in (1, 2):
        with Experiment(c, workers=workers) as experiment:
            runs.append([monte_carlo(experiment, failures=k, seed=5).ler for k in (50, 5000)])
    exact = Exact(Experiment(c)).ler()
    assert runs[0] == runs[1] and abs(runs[0][1] / exact - 1) < 4 / 5000**0.5


def by_type(circuit):
    """What each type of checks sees alone: two circuits' worth of error models, and where their
    detectors are among all.
    """
    dem = circuit.detector_error_model()
    places = dem.get_detector_coordinates()
    k = dem.num_observables // 2
    for kind in 0, 1:  # first the X checks with the logical X operators
        number = {
            d: i for i, d in enumerate(d for d in range(dem.num_detectors) if places[d][2] == kind)
        }
        lines = []
        for error in dem.flattened():
            if error.type == "error":
                kept = [
                    f"D{number[t.val]}" if t.is_relative_detector_id() else f"L{t.val - k * kind}"
                    for t in error.targets_copy()
                    if (t.val in number if t.is_relative_detector_id() else t.val // k == kind)
                ]
                if kept:
                    lines.append(f"error({error.args_copy()[0]!r}) {' '.join(kept)}")
        yield stim.DetectorErrorModel("\n".join(lines)), list(number)


SETTINGS = [
    ("bposd", BpOsd),
    (
        functools.partial(BpOsd, schedule="parallel", iterations=20, scale=0),
        functools.partial(BpOsd, schedule="parallel", iterations=20, scale=0),
    ),
    ("pymatching", pymatching.Matching.from_detector_error_model),
]


@pytest.mark.parametrize("chosen,alone", SETTINGS, ids=["bposd", "parallel", "matching"])
@pytest.mark.parametrize("name", ["surface", "bicycle"])
def test_x_and_z_apart_are_two_decoders(name, chosen, alone):
    if name == "bicycle" and chosen == "pymatching":
        pytest.skip("errors flip three checks of a type")
    code = codes.surface_code(3) if name == "surface" else codes.bicycle_code("[[72,12,6]]")
    c = SD6NoiseModel(0.005).apply(code.memory(2, "XZ"))
    det, _ = syndromes(c, 1000)
    bits = unpack(det, c.num_detectors)
    expected = np.hstack([alone(dem).decode_batch(bits[:, own]) for dem, own in by_type(c)]).astype(
        bool
    )
    assert expected.any()
    decoder = Decoder(c, functools.partial(decoding.SeparateXZ, decoder=chosen))
    others = np.mean((unpack(decoder(det), c.num_observables) != expected).any(axis=1))
    # Matching breaks ties, and the usual BP+OSD mixes the checks, by the numbers of the detectors,
    # which are not the same here.
    assert others == 0 if isinstance(chosen, functools.partial) else others < 0.01
    again = pickle.loads(pickle.dumps(decoder))
    np.testing.assert_array_equal(again(det), decoder(det))
    kind = "PyMatching" if chosen == "pymatching" else "BP+OSD"
    assert decoder.name == again.name == f"{kind}, X and Z apart" and not decoder.warnings
    assert decoder.sees.all() and decoder.batch == min(
        Decoder(dem, alone).batch for dem, _ in by_type(c)
    )


def test_x_and_z_apart_in_logical_error_rate():
    """In the d = 3 code of three qubits per side all is small enough for the exact answer: a
    decoder that looks at X and Z apart fails if one of them does, and it is not better than one
    that sees Y errors.
    """
    c = SD6NoiseModel(0.004).apply(codes.surface_code(3).memory(1, "XZ"))
    apart = logical_error_rate(
        c, decoder=decoding.SeparateXZ, rel_err=0.03, workers=2, seconds=60, seed=1
    )
    matching = logical_error_rate(
        c, decoder="pymatching", rel_err=0.03, workers=2, seconds=60, seed=2
    )
    assert abs(np.log(apart.ler / matching.ler)) < 4 * 0.03 * 2**0.5 + 0.02
    with_y = logical_error_rate(c, decoder="bposd", rel_err=0.03, workers=2, seconds=60, seed=3)
    assert with_y.ler < apart.ler


def test_x_and_z_apart_have_a_name():
    c = SD6NoiseModel(0.005).apply(codes.surface_code(3).memory(2, "XZ"))
    det, _ = syndromes(c, 1000)
    named, built = Decoder(c, "separate_xz"), Decoder(c, decoding.SeparateXZ)
    assert named.name == built.name == "BP+OSD, X and Z apart"
    np.testing.assert_array_equal(named(det), built(det))
    with pytest.raises(ValueError, match='"bposd", "separate_xz" and "certified"$'):
        Decoder(c, "separate")


def test_x_and_z_apart_know_the_kinds():
    c = SD6NoiseModel(0.005).apply(codes.surface_code(3).memory(2, "XZ"))
    dem = c.detector_error_model()
    kinds = np.array([dem.get_detector_coordinates()[i][2] for i in range(dem.num_detectors)])
    det = unpack(syndromes(c, 1000)[0], c.num_detectors)
    usual = decoding.SeparateXZ(dem).decode_batch(det)
    bare = stim.DetectorErrorModel(
        "\n".join(line for line in str(dem.flattened()).splitlines() if line[:5] == "error")
    )
    np.testing.assert_array_equal(decoding.SeparateXZ(bare, kinds=kinds).decode_batch(det), usual)
    # the order of the two does not matter
    np.testing.assert_array_equal(
        decoding.SeparateXZ(bare, kinds=1 - kinds).decode_batch(det), usual
    )
    for wrong in (None, kinds[1:], kinds + 1):
        with pytest.raises(
            ValueError, match="must know for every detector whether it is of an X or of a Z check"
        ):
            decoding.SeparateXZ(bare, kinds=wrong)
    mixed = np.arange(dem.num_detectors) % 2
    with pytest.raises(
        ValueError, match="cannot be decoded apart: L0 belongs to none of them alone"
    ):
        decoding.SeparateXZ(bare, kinds=mixed)
    # only seen by both together
    with pytest.raises(ValueError, match="L0 belongs to none of them alone"):
        decoding.SeparateXZ(stim.DetectorErrorModel("error(0.1) D0 D1 L0"), kinds=[0, 1])


def test_x_and_z_apart_with_little_to_see():
    """An error that no check sees, an observable that nothing flips, checks that nothing flips, and
    only one kind of checks.
    """
    dem = stim.DetectorErrorModel(
        "error(0.6) L0\nerror(0.1) D0 L1\nerror(0.1) D1\ndetector D3\nlogical_observable L2"
    )
    decoder = decoding.SeparateXZ(dem, "pymatching", kinds=[0, 1, 0, 1])
    # nothing that D1 sees matters for a logical operator
    np.testing.assert_array_equal(decoder.sees, [True, False, False, False])
    shots = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0]], bool)
    np.testing.assert_array_equal(
        decoder.decode_batch(shots)[:, 1:], [[0, 0], [1, 0], [0, 0], [1, 0]]
    )
    packed = np.packbits(shots, axis=1, bitorder="little")
    apart = Decoder(dem, functools.partial(decoding.SeparateXZ, kinds=[0, 1, 0, 1]))
    np.testing.assert_array_equal(apart(packed), Decoder(dem, "bposd")(packed))
    one = codes.surface_code(3)
    c = SD6NoiseModel(0.005).apply(one.memory(2, "Z", detectors="Z"))
    det, _ = syndromes(c, 1000)
    np.testing.assert_array_equal(Decoder(c, decoding.SeparateXZ)(det), Decoder(c, "bposd")(det))


def test_errors_of_the_decoder_layer():
    c = generated("repetition_code:memory", 3, 2, 0.01)  # 6 detectors
    short = generated("repetition_code:memory", 3, 1, 0.01).detector_error_model()

    class Broken:
        def decode_batch(self, det):
            raise RuntimeError("no licence")

    for chosen, error, message in [
        ("tensor network", ValueError, "unknown decoder"),
        (
            3,
            TypeError,
            "int is not a decoder: it has no decode_batch method. Pass a function that builds a "
            "decoder from the circuit's",
        ),
        (lambda dem: 3, TypeError, "returned int, which has no decode_batch method"),
        (
            matching_from(short),
            ValueError,
            "the matching has 4 detectors and 1 observables, the circuit has 6 and 1",
        ),
        (
            BpOsd(short),
            ValueError,
            "the decoder has 4 detectors and 1 observables, the circuit has 6 and 1",
        ),
        (
            BpOsd(short + stim.DetectorErrorModel("error(0.1) D5 L1")),
            ValueError,
            "the decoder has 6 detectors and 2 observables, the circuit has 6 and 1",
        ),
        (Broken(), ValueError, "Broken cannot decode even an empty syndrome: no licence"),
    ]:
        with pytest.raises(error, match=message):
            Decoder(c, chosen)
    # noise with p = 1/2 is no coin in this sense
    noisy_coin = "X_ERROR(0.1) 1\nM 1\nDETECTOR rec[-1]\nH 0\nM 0\n"
    for circuit, name in (
        (noisy_coin + "DETECTOR rec[-1]", "detector D1"),
        (noisy_coin + "OBSERVABLE_INCLUDE(2) rec[-1]", "observable L2"),
    ):
        # one sentence
        with pytest.raises(ValueError, match=f"^{name} is random even without noise[^\n]*$"):
            Decoder("X_ERROR(0.5) 1\nM 1\nR 1\n" + circuit)
    shifted = pymatching.Matching()
    shifted.add_edge(0, 1, fault_ids=0)
    shifted.add_edge(1, 2)
    shifted.set_boundary_nodes({0})  # so the detectors are nodes 1 and 2
    with pytest.raises(ValueError, match="boundary nodes must come after all detectors"):
        Decoder(repetition_blocks(0.1, 1), shifted)
    decoder = Decoder(c)
    det, obs = FaultModel(c).sample(10, seed=1)
    for wrong in (unpack(det, 6), det[0], det.astype(int), np.concatenate([det, det], axis=1)):
        with pytest.raises(ValueError, match="bit-packed syndromes of 6 detectors"):
            decoder(wrong)
    for wrong in (obs[:, 0], unpack(obs, 1), obs[:5]):
        with pytest.raises(ValueError, match="bit-packed observables"):
            decoder.failures(det, wrong)


def test_circuits_without_detectors_or_observables():
    for chosen in (None, "bposd"):
        assert (
            Decoder("X_ERROR(0.1) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", chosen)(
                np.zeros((3, 0), np.uint8)
            ).tolist()
            == [[0]] * 3
        )
        assert Decoder("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]", chosen)(
            np.ones((3, 1), np.uint8)
        ).shape == (3, 0)
    assert Exact(
        Experiment("X_ERROR(0.1) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    ).ler() == pytest.approx(0.1)
