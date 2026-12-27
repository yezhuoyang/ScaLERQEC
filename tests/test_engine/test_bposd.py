"""BP+OSD of the engine and scalerqec.bp_osd: the algorithm bit for bit, what a decoder must do, and
the comparison with others.

If every error flips an observable of its own, the prediction is the whole correction. Most tests
look at that. All seeds are fixed.
"""

import _thread
import copy
import functools
import pickle
import random
import signal
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pymatching
import pytest
import stim
from bposd_oracle import Oracle

from scalerqec import Decoder, SD6NoiseModel, SI1000NoiseModel, _engine
from scalerqec.bp_osd import OSD, BpOsd, by_detectors
from scalerqec.QEC import bicycle_code, hypergraph_product, logical_operators

SCALE = (0.6, 1.0, 0.8, 0.6, 1.0, 0.8)
ALL = 2**32 - 1  # further pivots
HAMMING = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]])


def packed(bits):
    return np.packbits(np.asarray(bits, bool), axis=1, bitorder="little")


def build(
    checks,
    p,
    flips=None,
    *,
    iterations=5,
    scale=SCALE,
    order=20,
    further=0,
    parallel=False,
    osd=0,
    avx2=True,
):
    """The engine's decoder for bool[detectors, errors]; flips: bool[observables, errors], by
    default one observable for every error.
    """
    detectors, errors = checks.shape
    flips = np.eye(errors, dtype=bool) if flips is None else flips
    bits = [np.flatnonzero(column) for column in np.vstack([checks, flips]).T]
    start = np.cumsum([0, *map(len, bits)])
    iterations = [iterations] * len(scale) if np.isscalar(iterations) else iterations
    return _engine.BpOsd(
        detectors,
        len(flips),
        start,
        np.concatenate([np.zeros(0, int), *bits]),
        p,
        iterations,
        list(scale),
        order,
        further,
        parallel,
        osd,
        avx2,
    )


def corrections(decoder, fired, threads=1):
    return np.unpackbits(decoder.decode(packed(fired), threads), axis=1, bitorder="little")


def random_problem(rng, detectors, errors):
    """Checks of all kinds, with equal and unequal probabilities: bool[detectors, errors] and p."""
    kind = rng.integers(5)
    if kind == 0:  # every error flips a few detectors
        checks = np.zeros((detectors, errors), bool)
        for column in checks.T:
            column[rng.choice(detectors, min(detectors, rng.integers(1, 5)), replace=False)] = True
    else:
        checks = rng.random((detectors, errors)) < rng.choice([0.05, 0.1, 0.2, 0.5])
    if kind == 2:  # some detectors depend on others
        for c in rng.choice(detectors, detectors // 3, replace=False):
            checks[c] = checks[rng.integers(detectors)] ^ checks[rng.integers(detectors)]
    if kind == 3:  # detectors that no error flips
        checks[rng.choice(detectors, detectors // 4, replace=False)] = False
    checks = checks[:, checks.any(axis=0)]
    # sorted by the first detector
    checks = checks[:, np.argsort(checks.argmax(axis=0), kind="stable")]
    n = checks.shape[1]
    choices = [
        np.full(n, rng.choice([0.5, 0.2, 0.01, 1e-4])),
        rng.choice([0.5, 0.3, 0.1, 0.01, 1e-3], n),
        rng.uniform(1e-3, 0.5, n),
        10.0 ** rng.uniform(-300, -0.4, n),
    ]
    return checks, choices[rng.integers(4)]


def random_syndromes(rng, checks, shots):
    """The detectors of shots with between no and very many errors."""
    rate = rng.choice([0, 0.01, 0.05, 0.1, 0.3, 0.5], (shots, 1))
    return (rng.random((shots, checks.shape[1])) < rate) @ checks.T.astype(int) % 2 == 1


def random_options(rng):
    starts = rng.integers(1, 7)
    return dict(
        iterations=rng.choice([1, 2, 5, 8, 20], starts).tolist(),
        scale=rng.choice([0, 0.5, 0.6, 0.75, 0.9, 1], starts).tolist(),
        order=int(rng.choice([0, 1, 2, 5, 20])),
        further=int(rng.choice([0, 1, 4, ALL])),
    )


def assert_like_the_oracle(checks, flips, p, fired, **options):
    expected = Oracle(checks, flips, p, **options).corrections(fired) @ flips.T.astype(int) % 2
    for avx2 in (True, False):
        np.testing.assert_array_equal(
            corrections(build(checks, p, flips, avx2=avx2, **options), fired)[:, : len(flips)],
            expected,
            str(options),
        )


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("seed", range(40))
def test_the_same_corrections_as_the_oracle(seed, parallel):
    rng = np.random.default_rng(seed)
    for _ in range(4):
        checks, p = random_problem(rng, int(rng.integers(1, 25)), int(rng.integers(1, 50)))
        n = checks.shape[1]
        flips = (
            np.eye(n, dtype=bool) if rng.random() < 0.7 else rng.random((rng.integers(4), n)) < 0.4
        )
        assert_like_the_oracle(
            checks,
            flips,
            p,
            random_syndromes(rng, checks, 40),
            parallel=parallel,
            **random_options(rng),
        )


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("osd", ["osd_cs", "osd_e", "osd_0"])
@pytest.mark.parametrize("seed", range(12))
def test_osd_as_in_publications_against_the_oracle(seed, osd, parallel):
    rng = np.random.default_rng(seed)
    for _ in range(4):
        checks, p = random_problem(rng, int(rng.integers(1, 20)), int(rng.integers(1, 50)))
        options = random_options(rng)
        options["order"] = 0 if osd == "osd_0" else min(options["order"], 6)
        fired = random_syndromes(rng, checks, 40)
        n = checks.shape[1]
        assert_like_the_oracle(
            checks, np.eye(n, dtype=bool), p, fired, parallel=parallel, osd=OSD[osd], **options
        )


@pytest.mark.parametrize("parallel", [False, True])
def test_belief_propagation_alone(parallel):
    """A shot has an answer if belief propagation explains it. `Decoder` counts the others as wrong."""
    dem = model("color 3")
    checks, flips, p = matrices(dem)
    fired = seen(checks, np.random.default_rng(4).choice(len(p), (150, 9)))
    options = dict(iterations=[6, 9], scale=[0, 0.8], order=0, parallel=parallel, osd=3)
    found = Oracle(checks, flips, p, **options).corrections(fired)
    silent = fired.any(axis=1) & ~found.any(axis=1)
    alone = BpOsd(
        dem,
        iterations=[6, 9],
        scale=[0, 0.8],
        order=0,
        osd=None,
        schedule="parallel" if parallel else "serial",
    )
    predicted, none = alone.attempt(packed(fired))
    assert 0 < silent.sum() < 150 and (none == silent).all()
    np.testing.assert_array_equal(
        np.unpackbits(predicted, axis=1, count=len(flips), bitorder="little"),
        found @ flips.T.astype(int) % 2,
    )
    with pytest.raises(ValueError, match="osd=None finds no errors for some shots"):
        alone.gap(fired)
    first = int(np.flatnonzero(silent)[0])
    with pytest.raises(ValueError, match=f"belief propagation finds no .* of shot {first}$"):
        alone.decode_batch(fired)
    decoder = Decoder(dem, functools.partial(BpOsd, iterations=[6, 9], scale=[0, 0.8], osd=None))
    right = decoder(packed(fired))
    wrong = decoder.failures(packed(fired), right)
    np.testing.assert_array_equal(wrong, decoder.silent(packed(fired)))
    assert 0 < wrong.sum() < 150


def test_osd_is_that_of_ldpc():
    """The same shots and settings as with the package ldpc 2: as many failures, up to chance. (The
    engine rounds to 1/64, and equal beliefs have another order.)
    """
    ldpc, shots = pytest.importorskip("ldpc"), 800
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=3,
        after_clifford_depolarization=0.015,
        before_measure_flip_probability=0.015,
    )
    det, obs = circuit.compile_detector_sampler(seed=10).sample(shots, separate_observables=True)
    dem = circuit.detector_error_model()
    checks, flips, p = matrices(dem)
    options = dict(max_iter=30, bp_method="minimum_sum", ms_scaling_factor=0)
    failures = {}
    for osd, order in (("osd_0", 0), ("osd_cs", 10), ("osd_e", 8), (None, 0)):
        ours = BpOsd(dem, iterations=30, scale=0, schedule="parallel", osd=osd, order=order)
        predicted, silent = ours.attempt(packed(det))
        mine = silent | (np.unpackbits(predicted, axis=1, count=1, bitorder="little") != obs)[:, 0]
        kind = ldpc.BpOsdDecoder if osd else ldpc.BpDecoder
        more = dict(osd_method=osd, osd_order=order) if osd else {}
        other = kind(checks.astype(np.uint8), error_channel=list(p), **options, **more)
        theirs = np.array(
            [
                (flips @ other.decode(fired) % 2 != expected).any()
                or osd is None
                and not other.converge
                for fired, expected in zip(det.astype(np.uint8), obs)
            ]
        )
        assert abs(int(mine.sum()) - int(theirs.sum())) < 4 * max((mine ^ theirs).sum(), 9) ** 0.5
        failures[osd] = int(mine.sum())
    assert failures["osd_cs"] < failures["osd_0"] < failures[None]


def test_a_larger_problem_against_the_oracle():
    """21 rounds of checks of [[18,4,4]] that may be wrong: 189 detectors.

    With these seeds, one shot of each has a candidate that the search would miss if it took the
    highest bit of a sum of words for the sign of a check without a row (find_candidates in
    bposd.cpp). Then the same with further pivots, up to more than 128.
    """
    rounds, hx = 21, bicycle_code(3, 3, "1 + x + y", "1 + x^2 + y^2").hx
    data = np.kron(np.eye(rounds, dtype=int), hx)
    wrong = np.kron(
        np.eye(rounds, rounds - 1, dtype=int) + np.eye(rounds, rounds - 1, -1, dtype=int),
        np.eye(len(hx), dtype=int),
    )
    checks, p = (
        np.hstack([data, wrong]) == 1,
        np.repeat([0.05, 0.08], [data.shape[1], wrong.shape[1]]),
    )
    order = np.argsort(checks.argmax(axis=0), kind="stable")
    checks, p = checks[:, order], p[order]
    for seed in (52, 103):
        rng = random.Random(seed)  # random() gives the same numbers everywhere
        errors = np.array([[rng.random() < 0.08 for _ in p] for _ in range(3)])
        for further in (0, 32, ALL):
            assert_like_the_oracle(
                checks,
                np.eye(len(p), dtype=bool),
                p,
                errors @ checks.T.astype(int) % 2 == 1,
                iterations=[5] * 6,
                scale=SCALE,
                order=20,
                further=further,
            )


@pytest.mark.parametrize("parallel", [False, True])
def test_errors_that_never_happen(parallel):
    """With tiny probabilities the numbers reach the ends of their range, where all versions must do
    the same. (1 - p) / p is too large for a double if p = 1e-310.
    """
    rng = np.random.default_rng(13)
    for _ in range(40):
        checks, _ = random_problem(rng, int(rng.integers(5, 14)), int(rng.integers(8, 40)))
        n = checks.shape[1]
        p = 10.0 ** np.where(
            rng.random(n) < 0.5, rng.choice([-310, -300], n), rng.uniform(-240, -100, n)
        )
        assert_like_the_oracle(
            checks,
            np.eye(n, dtype=bool),
            p,
            random_syndromes(rng, checks, 60),
            parallel=parallel,
            iterations=[20],
            scale=[1.0],
            order=0,
        )


def ring(size, terms=(0, 1)):
    return sum(np.roll(np.eye(size, dtype=int), k, axis=1) for k in terms)


CIRCUITS = {  # memory experiments without noise, whose detectors see one kind of errors
    "color 3": lambda: stim.Circuit.generated("color_code:memory_xyz", distance=3, rounds=3),
    "color 5": lambda: stim.Circuit.generated("color_code:memory_xyz", distance=5, rounds=5),
    "surface 3": lambda: stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=3, rounds=3
    ),
    "surface 5": lambda: stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=5, rounds=5
    ),
    "toric 3": lambda: hypergraph_product(ring(3), ring(3)).memory(3, detectors="Z"),
    "[[18,4,4]]": lambda: bicycle_code(3, 3, "1 + x + y", "1 + x^2 + y^2").memory(4, detectors="Z"),
    "[[58,16,3]]": lambda: hypergraph_product(HAMMING, HAMMING).memory(3, detectors="Z"),
    "[[98,18,4]]": lambda: hypergraph_product(ring(7, (0, 1, 3)), ring(7, (0, 1, 3))).memory(
        4, detectors="Z"
    ),
    "[[72,12,6]]": lambda: bicycle_code("[[72,12,6]]").memory(6, detectors="Z"),
}


@functools.cache
def model(name, noise=SD6NoiseModel, p=1e-3):
    return noise(p).apply(CIRCUITS[name]()).detector_error_model(approximate_disjoint_errors=True)


def matrices(dem):
    """checks: bool[detectors, errors], flips: bool[observables, errors], and p, as the decoder
    should see them.
    """
    errors = sorted(
        ((d, o) for d, o in by_detectors(dem).items() if d), key=lambda error: error[0][0]
    )
    checks, flips = (
        np.zeros((dem.num_detectors, len(errors)), bool),
        np.zeros((dem.num_observables, len(errors)), bool),
    )
    p = np.zeros(len(errors))
    for j, (detectors, patterns) in enumerate(errors):
        checks[list(detectors), j] = True
        flips[list(max(patterns, key=patterns.get)), j] = True
        p[j] = (1 - np.prod([1 - 2 * q for q in patterns.values()])) / 2
    return checks, flips, p


def seen(matrix, errors):
    """What the errors of every shot flip, bool[shots, rows]; errors: their numbers, int[shots,
    errors per shot].
    """
    out = np.zeros((len(errors), len(matrix)), bool)
    for column in np.asarray(errors).T:
        out ^= matrix.T[column]
    return out


@pytest.mark.parametrize("name", ["color 3", "[[18,4,4]]", "[[58,16,3]]"])
def test_a_circuit_against_the_oracle(name):
    """With the default options, and with one start, which takes all further pivots."""
    checks, flips, p = matrices(model(name))
    for options, *same in (
        ({}, [5] * 6, SCALE, 20, 0),
        (dict(iterations=9, scale=0.7, order=3), [9], [0.7], 3, ALL),
    ):
        rng, decoder, oracle = (
            np.random.default_rng(1),
            BpOsd(model(name), **options),
            Oracle(checks, flips, p, *same),
        )
        for faults in (1, 3, 8, 30):
            fired = seen(checks, rng.choice(len(p), (15, faults), p=p / p.sum()))
            np.testing.assert_array_equal(
                decoder.decode_batch(fired), oracle.corrections(fired) @ flips.T.astype(int) % 2
            )


def test_every_correction_explains_its_detectors():
    rng = np.random.default_rng(2)
    for _ in range(1500):
        detectors = int(rng.choice([1, 2, 3, 10, 63, 64, 65, 130]))
        checks, p = random_problem(rng, detectors, int(rng.choice([1, 2, 20, 65, 200])))
        fired = random_syndromes(rng, checks, 20)
        found = corrections(build(checks, p, **random_options(rng)), fired)[:, : checks.shape[1]]
        np.testing.assert_array_equal(found @ checks.T.astype(int) % 2, fired)
    longer = (
        SD6NoiseModel(1e-3)
        .apply(bicycle_code("[[72,12,6]]").memory(8, detectors="Z"))
        .detector_error_model(approximate_disjoint_errors=True)
    )
    # Shots in which more than 256 detectors take part, and a few of which one needs the exact test
    # after the one with 64-bit sums.
    for dem, seed, shots, errors in ((longer, 0, 1000, 60), (model("[[72,12,6]]"), 1, 100, 40)):
        checks, _, p = matrices(dem)
        fired = seen(
            checks, np.random.default_rng(seed).choice(len(p), (shots, errors), p=p / p.sum())
        )
        np.testing.assert_array_equal(
            corrections(build(checks, p), fired)[:, : len(p)] @ checks.T.astype(int) % 2, fired
        )


def test_a_thousand_observables():
    rng = np.random.default_rng(3)
    checks, p = random_problem(rng, 40, 90)
    fired, flips = random_syndromes(rng, checks, 300), rng.random((1000, checks.shape[1])) < 0.1
    found = corrections(build(checks, p), fired)[:, : checks.shape[1]]
    np.testing.assert_array_equal(
        corrections(build(checks, p, flips), fired), found @ flips.T.astype(int) % 2
    )


@functools.cache
def usual_and_hard_shots():
    """The checks and probabilities of a circuit, 2500 syndromes with 1 to 30 errors, and the
    corrections.
    """
    checks, _, p = matrices(model("[[72,12,6]]"))
    rng, fired = np.random.default_rng(4), np.zeros((2500, len(checks)), bool)
    for part, errors in zip(np.array_split(rng.permutation(2500), 5), (1, 4, 10, 20, 30)):
        fired[part] = seen(checks, rng.choice(len(p), (500, errors), p=p / p.sum()))
    found = corrections(build(checks, p), fired)
    np.testing.assert_array_equal(found[:, : len(p)] @ checks.T.astype(int) % 2, fired)
    return checks, p, fired, found


@pytest.mark.parametrize("threads", [1, 2, 5, 0])
def test_neither_the_other_shots_nor_the_threads_matter(threads):
    checks, p, fired, expected = usual_and_hard_shots()
    decoder, rng = build(checks, p), np.random.default_rng(5)
    # 16 shots are decoded together, 1024 go to one thread
    for size in (1, 15, 16, 17, 1023, 1025, 2500):
        for begin in rng.integers(len(fired) - size, size=3, endpoint=True):
            np.testing.assert_array_equal(
                corrections(decoder, fired[begin : begin + size], threads),
                expected[begin : begin + size],
            )
    order = rng.integers(len(fired), size=4000)  # another order, and equal syndromes
    np.testing.assert_array_equal(corrections(decoder, fired[order], threads), expected[order])


def test_the_processor_does_not_matter():
    """The code for processors without AVX2 gives the same, and all of them give what they gave when
    this test was written.
    """
    checks, p, fired, expected = usual_and_hard_shots()
    np.testing.assert_array_equal(
        corrections(build(checks, p, avx2=False), fired[:500]), expected[:500]
    )
    rng = random.Random(6)  # random() gives the same numbers everywhere
    checks = np.zeros((60, 150), bool)
    for column in checks.T:
        column[[int(60 * rng.random()) for _ in range(1 + int(4 * rng.random()))]] = True
    checks = checks[:, np.argsort(checks.argmax(axis=0), kind="stable")]
    fired = seen(checks, [[int(150 * rng.random()) for _ in range(12)] for _ in range(1000)])
    p = np.array([10 ** (-1 - 3 * rng.random()) for _ in range(150)])
    for avx2 in (True, False):
        assert zlib.crc32(build(checks, p, avx2=avx2).decode(packed(fired))) == 3091912248


def seconds(work, clock=time.process_time):
    """The time for one call of work(), from calls that take half a second of CPU time together."""
    begin, cpu, calls = clock(), time.process_time(), 0
    while time.process_time() - cpu < 0.5:
        work()
        calls += 1
    return (clock() - begin) / calls


def test_avx2_is_used_where_the_processor_has_it():
    if not np._core._multiarray_umath.__cpu_features__["AVX2"]:
        pytest.skip("this processor has no AVX2")
    checks, p, fired, _ = usual_and_hard_shots()
    fast, plain = (
        seconds(functools.partial(corrections, build(checks, p, avx2=avx2), fired[:200]))
        for avx2 in (True, False)
    )
    # 6 to 20 times with Microsoft's compiler, 1.7 with GCC, which uses SSE2 for the plain code
    assert 1.3 * fast < plain


def test_threads_share_the_work():
    decoder, (_, _, fired, _) = BpOsd(model("[[72,12,6]]")), usual_and_hard_shots()
    fired = np.tile(fired, (4, 1))
    share = [
        seconds(functools.partial(decoder.decode_batch, fired, threads=threads), time.thread_time)
        for threads in (1, 4)
    ]
    assert share[1] < 0.75 * share[0]  # what is left for the thread that calls the decoder


def test_ctrl_c_ends_a_long_call():
    decoder, (_, _, fired, _) = BpOsd(model("[[72,12,6]]")), usual_and_hard_shots()
    # for 20 seconds
    shots = np.tile(fired, (int(20 / seconds(lambda: decoder.decode_batch(fired))), 1))
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        for threads in (1, 2):
            timer, begin = threading.Timer(0.2, _thread.interrupt_main), time.process_time()
            timer.start()
            with pytest.raises(KeyboardInterrupt):
                decoder.decode_batch(shots, threads=threads)
            assert time.process_time() - begin < 5
    finally:
        signal.signal(signal.SIGINT, before)
    # it still works
    np.testing.assert_array_equal(
        decoder.decode_batch(fired[:100]), decoder.decode_batch(fired)[:100]
    )


def test_two_python_threads_may_share_a_decoder():
    checks, p, fired, expected = usual_and_hard_shots()
    decoder = build(checks, p)
    with ThreadPoolExecutor(4) as pool:
        running = [pool.submit(corrections, decoder, fired) for _ in range(8)]
        naps = 0
        while not all(task.done() for task in running):  # Python goes on while the engine decodes
            naps += 1
            time.sleep(1e-3)
        for task in running:
            np.testing.assert_array_equal(task.result(), expected)
    assert naps > 10


@pytest.mark.parametrize("threads", [1, 3, 0])
def test_the_first_shot_that_nothing_explains_is_named(threads):
    dem = stim.DetectorErrorModel(
        "error(0.1) D0 D1\nerror(0.1) D1 D2 L0\nerror(0.1) D4\ndetector D5"
    )
    decoder, det = BpOsd(dem), np.zeros((5000, 6), bool)
    assert decoder.sees.tolist() == [True, True, True, False, True, False]
    det[::2, [0, 2]] = True  # both errors of D1
    np.testing.assert_array_equal(
        decoder.decode_batch(det, threads=threads)[:, 0], np.arange(5000) % 2 == 0
    )
    for wrong in ([4999, 3100, 4000], [2, 1030, 1023], [0]):
        bad = det.copy()
        # one end of a chain, or the detector that nothing flips
        bad[wrong, wrong[0] % 2 * 3] ^= True
        with pytest.raises(
            ValueError, match=f"no errors of the model explain the detectors of shot {min(wrong)}$"
        ):
            decoder.decode_batch(bad, threads=threads)
    # it still works
    np.testing.assert_array_equal(decoder.decode_batch(det[:3], threads=threads), [[1], [0], [1]])


def exact(checks, flips, p, predict):
    """By trying all sets of errors: the failure probability of a decoder, of one that takes the
    most likely set of errors, and the smallest one that is possible; and how often the decoder
    finds the most likely set, among all syndromes.
    """
    n = len(p)
    sets = np.arange(1 << n)[:, None] >> np.arange(n) & 1 == 1
    chance = np.where(sets, p, 1 - p).prod(axis=1)
    syndrome = sets @ checks.T.astype(int) % 2 @ (1 << np.arange(len(checks)))
    observable = sets @ flips.T.astype(int) % 2 @ (1 << np.arange(len(flips)))
    order = np.lexsort((-chance, syndrome))
    possible, first = np.unique(syndrome[order], return_index=True)
    likely = order[first]  # for every syndrome that is possible
    both = np.zeros((1 << len(checks), 1 << len(flips)))
    np.add.at(both, (syndrome, observable), chance)
    found = predict(checks, p, possible[:, None] >> np.arange(len(checks)) & 1 == 1)
    assert (found @ checks.T.astype(int) % 2 @ (1 << np.arange(len(checks))) == possible).all()
    right = both[possible, found @ flips.T.astype(int) % 2 @ (1 << np.arange(len(flips)))].sum()
    best = np.isclose(np.where(found, p, 1 - p).prod(axis=1), chance[likely], rtol=1e-4)
    return (
        1 - right,
        1 - both[possible, observable[likely]].sum(),
        1 - both.max(axis=1).sum(),
        best.mean(),
    )


def test_small_codes_against_the_best_decoder():
    rng, results = np.random.default_rng(7), []
    for _ in range(150):
        checks, p = random_problem(rng, int(rng.integers(2, 8)), int(rng.integers(6, 14)))
        p = np.minimum(p, rng.choice([0.05, 0.2, 0.4]))
        flips = rng.random((2, len(p))) < 0.4
        results.append(
            exact(
                checks,
                flips,
                p,
                lambda checks, p, fired: (
                    corrections(build(checks, p), fired)[:, : checks.shape[1]] == 1
                ),
            )
        )
    ours, likely, best, found = np.array(results).T
    assert (ours > best - 1e-12).all() and (likely > best - 1e-12).all()  # the reference is one
    assert ours.sum() < 1.002 * likely.sum() < 1.02 * best.sum()
    assert found.mean() > 0.998


@pytest.mark.filterwarnings("ignore:Qubits have gates")
@pytest.mark.parametrize("noise", [SD6NoiseModel, SI1000NoiseModel])
@pytest.mark.parametrize("name", [name for name in CIRCUITS if name != "color 3"])
def test_every_single_fault_is_corrected(name, noise):
    """If the distance of the circuit is 3 or more.

    Otherwise the logical error rate would fall like p at low noise, not like p^2.
    """
    dem = model(name, noise)
    checks, flips, _ = matrices(dem)
    errors = by_detectors(dem)
    # two faults make no logical error
    assert set(errors.pop((), {(): 0})) == {()} and all(
        len(patterns) == 1 for patterns in errors.values()
    )
    np.testing.assert_array_equal(BpOsd(dem).decode_batch(checks.T), flips.T)


def test_two_faults():
    """The published circuit of [[72,12,6]] has distance 6, so no two faults need to be a problem.

    In a color code of distance 5, some pairs are less likely than another explanation of their
    detectors.
    """
    for name, shots, ours in (("[[72,12,6]]", 100_000, 0), ("color 5", 20_000, 60)):
        checks, flips, p = matrices(model(name))
        pairs = np.random.default_rng(8).choice(len(p), (shots, 2), p=p / p.sum())
        wrong = (BpOsd(model(name)).decode_batch(seen(checks, pairs)) != seen(flips, pairs)).any(
            axis=1
        )
        assert wrong.sum() <= ours
    ldpc = pytest.importorskip("ldpc")
    theirs = ldpc.BpOsdDecoder(
        checks.astype(np.uint8),
        error_channel=list(p),
        max_iter=30,
        bp_method="minimum_sum",
        ms_scaling_factor=0,
        osd_method="osd_cs",
        osd_order=10,
    )
    few = pairs[:1000]
    failures = sum(
        (flips @ theirs.decode(fired) % 2 != expected).any()
        for fired, expected in zip(seen(checks, few).astype(np.uint8), seen(flips, few))
    )
    assert wrong[:1000].sum() < failures


def test_fewer_failures_than_ldpc():
    """[[72,12,6]], six rounds, the same shots for both."""
    ldpc, shots = pytest.importorskip("ldpc"), 300
    circuit = SD6NoiseModel(5e-3).apply(CIRCUITS["[[72,12,6]]"]())
    det, obs = circuit.compile_detector_sampler(seed=9).sample(shots, separate_observables=True)
    dem = circuit.detector_error_model(approximate_disjoint_errors=True)
    ours = (BpOsd(dem).decode_batch(det) != obs).any(axis=1)
    checks, flips, p = matrices(dem)
    theirs = ldpc.BpOsdDecoder(
        checks.astype(np.uint8),
        error_channel=list(p),
        max_iter=30,
        bp_method="minimum_sum",
        ms_scaling_factor=0,
        osd_method="osd_cs",
        osd_order=10,
    )
    failures = sum(
        (flips @ theirs.decode(fired) % 2 != expected).any()
        for fired, expected in zip(det.astype(np.uint8), obs)
    )
    assert ours.sum() < 0.75 * failures


@pytest.mark.parametrize(
    "name, p, iterations, order", [("[[72,12,6]]", 6e-3, 200, 7), ("[[58,16,3]]", 6e-3, 30, 10)]
)
def test_the_parallel_schedule_is_that_of_ldpc(name, p, iterations, order):
    """The same shots, the same settings, one start: as many failures as with the package ldpc 2, up
    to chance. (The engine rounds to 1/64, and its search in the end goes on until nothing is
    better.) The serial schedule has fewer.
    """
    ldpc, shots = pytest.importorskip("ldpc"), 1500
    circuit = SD6NoiseModel(p).apply(CIRCUITS[name]())
    det, obs = circuit.compile_detector_sampler(seed=10).sample(shots, separate_observables=True)
    dem = circuit.detector_error_model(approximate_disjoint_errors=True)
    options = dict(iterations=iterations, scale=0, order=order)
    parallel, serial = (
        (BpOsd(dem, schedule=schedule, **options).decode_batch(det) != obs).any(axis=1)
        for schedule in ("parallel", "serial")
    )
    checks, flips, q = matrices(dem)
    theirs = ldpc.BpOsdDecoder(
        checks.astype(np.uint8),
        error_channel=list(q),
        max_iter=iterations,
        bp_method="minimum_sum",
        ms_scaling_factor=0,
        osd_method="osd_cs",
        osd_order=order,
    )
    failures = np.array(
        [
            (flips @ theirs.decode(fired) % 2 != expected).any()
            for fired, expected in zip(det.astype(np.uint8), obs)
        ]
    )
    # 457 and 464, 1027 and 1030
    assert abs(int(parallel.sum()) - int(failures.sum())) < 4 * (parallel ^ failures).sum() ** 0.5
    assert serial.sum() < parallel.sum()  # 354, 996


# Checks of a random code with 3 ones in each column and 4 in each row: the product with itself is
# [[400,16,6]] (arXiv:2005.07016).
REGULAR = (
    "0 1 4 5|2 6 7 12|3 4 6 13|5 8 9 15|1 7 8 11|8 12 13 14|0 7 13 15|3 5 10 12|2 3 11 15|4 9 10 "
    "11|1 6 10 14|0 2 9 14"
)


@pytest.mark.parametrize(
    "schedule, scale, most", [("serial", 1.0, 1.0), ("serial", 0.8, 0.9), ("parallel", 0.8, 1.1)]
)
def test_beliefs_that_grow_with_every_iteration(schedule, scale, most):
    """In this code, the checks confirm each other more and more, so that beliefs reach any limit
    soon. More iterations must not be worse. When a sum of messages could be cut off, 41, 68 and 73
    % of these shots failed after 20, 50 and 100 serial iterations with the scale 1, and now 21 %
    do.
    """
    ldpc, h = pytest.importorskip("ldpc"), np.zeros((12, 16), int)
    for row, bits in zip(h, REGULAR.split("|")):
        row[list(map(int, bits.split()))] = 1
    circuit = hypergraph_product(h, h).code_capacity("X_ERROR(0.06)", basis="Z")
    det, obs = circuit.compile_detector_sampler(seed=3).sample(2000, separate_observables=True)
    dem = circuit.detector_error_model()
    failures = [
        (
            BpOsd(dem, schedule=schedule, scale=scale, iterations=n, order=10).decode_batch(det)
            != obs
        )
        .any(axis=1)
        .sum()
        for n in (20, 50, 100)
    ]
    checks, flips, p = matrices(dem)
    theirs = ldpc.BpOsdDecoder(
        checks.astype(np.uint8),
        error_channel=list(p),
        max_iter=100,
        bp_method="minimum_sum",
        ms_scaling_factor=scale,
        schedule=schedule,
        osd_method="osd_cs",
        osd_order=10,
    )
    reference = sum(
        (flips @ theirs.decode(fired) % 2 != expected).any()
        for fired, expected in zip(det.astype(np.uint8), obs)
    )
    assert max(failures) < 1.25 * min(failures) and max(failures) < most * reference


def test_errors_of_equal_probability():
    """Phase errors of [[288,12,18]] and perfect measurements.

    Many sets of errors are equally likely, so that two starts often find different ones. 1390 of
    these shots failed when two solutions of the same weight were enough, now 1157 do.
    """
    code = bicycle_code("[[288,12,18]]")
    order = np.argsort(code.hx.argmax(axis=0), kind="stable")  # by the first detector
    checks, flips = code.hx[:, order], logical_operators(code.hx, code.hz)[0][:, order]
    errors = np.random.default_rng(15).random((20_000, 288)) < 1 / 15
    predicted = corrections(
        build(checks, np.full(288, 1 / 15), flips), errors @ checks.T.astype(int) % 2
    )[:, : len(flips)]
    assert (predicted != errors @ flips.T.astype(int) % 2).any(axis=1).sum() < 1270


def test_large_codes_need_more_iterations():
    """Phase errors of [[288,12,18]] and wrong measurements, four rounds and a perfect one: with 5
    iterations in every start 135 of these shots fail, with the default 79.
    """
    code, p = bicycle_code("[[288,12,18]]"), 0.035
    m, logical = len(code.hx), logical_operators(code.hx, code.hz)[0]
    errors = [
        [f"D{r * m + c}" for c in np.flatnonzero(code.hx[:, q])]
        + [f"L{k}" for k in np.flatnonzero(logical[:, q])]
        for r in range(5)
        for q in range(288)
    ]
    errors += [[f"D{r * m + c}", f"D{(r + 1) * m + c}"] for r in range(4) for c in range(m)]
    dem = stim.DetectorErrorModel(
        "\n".join(f"error({p}) {' '.join(targets)}" for targets in errors)
    )
    detectors, observables, _ = dem.compile_sampler(seed=1).sample(5_000)
    before, now = (
        (BpOsd(dem, iterations=n).decode_batch(detectors) != observables).any(axis=1).sum()
        for n in (5, None)
    )
    assert now < 0.75 * before


def test_iterations_of_the_starts(monkeypatch):
    """The fourth start and those after it take more of them if the model is large, or without
    errors in the gates. Then large models also have further pivots, and a single start has all.
    """
    seen_by_engine = []
    monkeypatch.setattr(
        _engine, "BpOsd", lambda *arguments: seen_by_engine.append((*arguments[5:7], arguments[8]))
    )

    def dem(detectors, errors):  # each of them flips other detectors
        return stim.DetectorErrorModel(
            "\n".join(
                f"error(0.1) D{k % detectors} D{(k + 1 + k // detectors) % detectors}"
                for k in range(errors)
            )
        )

    small, sparse, large = dem(1000, 4000), dem(1000, 3999), dem(1001, 4004)
    for model, options in (
        (small, {}),
        (sparse, {}),
        (large, {}),
        (large, dict(scale=0.8)),
        (large, dict(scale=[0.8] * 4)),
        (large, dict(iterations=7)),
        (large, dict(iterations=[1, 2], scale=[0.6, 1])),
    ):
        BpOsd(model, **options)
    assert [counts for counts, *_ in seen_by_engine] == [
        [5] * 6,
        [5, 5, 5, 20, 20, 20],
        [5, 5, 5, 20, 20, 20],
        [5],
        [5, 5, 5, 20],
        [7] * 6,
        [1, 2],
    ]
    assert all(len(counts) == len(scales) for counts, scales, _ in seen_by_engine)
    assert [further for *_, further in seen_by_engine] == [100, 100, 100, ALL, 100, 100, 100]
    # no error flips the last one
    for model in (
        dem(800, 4000),
        dem(801, 4000),
        dem(800, 4000) + stim.DetectorErrorModel("detector D1500"),
    ):
        BpOsd(model)
    assert [(counts, further) for counts, _, further in seen_by_engine[-3:]] == [
        ([5] * 6, 0),
        ([5] * 6, 80),
        ([5] * 6, 0),
    ]


def test_errors_are_combined():
    """Errors with the same detectors are one error, which happens if an odd number of them does,
    and flips what is most likely then.
    """
    dem = stim.DetectorErrorModel("""
        error(0.1) D0 L0
        error[some tag](0.2) D0 L1
        error(0.3) D0
        error(0.25) D0
        repeat 2 {
            error(0.01) D1 ^ D2 L0 ^ D1 D3 L0
            shift_detectors 1
        }
        error(0.5) D3
        error(0.05) L1
        error(0) D1
    """)
    combined = 0.3 * 0.75 + 0.25 * 0.7
    assert by_detectors(dem) == {
        (0,): {(0,): 0.1, (1,): 0.2, (): pytest.approx(combined)},
        (2, 3): {(): 0.01},
        (3, 4): {(): 0.01},
        (5,): {(): 0.5},
        (): {(1,): 0.05},
        (3,): {(): 0.0},
    }


def test_the_model_as_the_engine_sees_it(monkeypatch):
    seen_by_engine = []
    monkeypatch.setattr(_engine, "BpOsd", lambda *arguments: seen_by_engine.append(arguments))
    dem = (
        "error(0.2) D2 L1\nerror(0) D0 D2 L0\nerror(0.1) D0 D2\nerror(0.3) D2 L0\nerror(0.3) "
        "L0\nerror(0) D1\nerror(0.5) D0 D1 L0 L1"
    )
    BpOsd(stim.DetectorErrorModel(dem), iterations=3, scale=0.7, order=5)
    detectors, observables, start, bits, probability, *options = seen_by_engine[0]
    # L0 is more likely than L1
    assert (detectors, observables, start, bits, options) == (
        3,
        2,
        [0, 2, 6, 8],
        [0, 2, 0, 1, 3, 4, 2, 3],
        [[3], [0.7], 5, ALL, False, 0],
    )
    assert probability == [0.1, 0.5, pytest.approx(0.2 * 0.7 + 0.3 * 0.8)]


def test_other_things_than_an_error_model_are_refused():
    circuit = CIRCUITS["surface 3"]()
    for wrong in (circuit, str(circuit.detector_error_model()), None):
        with pytest.raises(
            TypeError,
            match=f"expected a stim.DetectorErrorModel, such as circuit.detector_error_model\\(\\), not {type(wrong).__name__}",
        ):
            BpOsd(wrong)


def test_likely_errors_are_refused():
    with pytest.raises(
        ValueError, match=r"an error with the detectors \(1, 3\) has a probability above 1/2"
    ):
        BpOsd(stim.DetectorErrorModel("error(0.1) D0\nerror(0.51) D1 D3"))
    assert BpOsd(stim.DetectorErrorModel("error(0.5) D0 L0")).decode_batch(
        np.array([[1], [0]])
    ).tolist() == [[1], [0]]


@pytest.mark.parametrize(
    "bad",
    [
        dict(iterations=0),
        dict(iterations=[5, 0], scale=[1, 1]),
        dict(iterations=[5, 5]),
        dict(iterations=[]),
        dict(scale=()),
        dict(scale=1.5),
        dict(scale=[0.5, -0.1]),
        dict(scale=float("nan")),
    ],
    ids=str,
)
def test_bad_options(bad):
    with pytest.raises(
        ValueError, match="""schedule must be "serial" or "parallel", not 'flooding'"""
    ):
        BpOsd(model("color 3"), schedule="flooding")
    with pytest.raises(ValueError, match="osd must be .search., .* or None, not 'e'"):
        BpOsd(model("color 3"), osd="e")
    with pytest.raises(ValueError, match="order must be at most 20"):
        BpOsd(model("color 3"), osd="osd_e", order=21)
    with pytest.raises(
        ValueError,
        match="at least one iteration and one start|every start needs a number of iterations|the scale of the messages must be between 0 and 1",
    ):
        BpOsd(model("color 3"), **bad)
    for wrong in (
        dict(iterations=-1),
        dict(order=-1),
        dict(iterations=2.5),
        dict(iterations="all"),
        dict(order="all"),
    ):
        with pytest.raises(TypeError):
            BpOsd(model("color 3"), **wrong)


@pytest.mark.parametrize(
    "start, bits, p, message",
    [
        ([0, 1], [0], [], "every error needs a probability"),
        ([0, 1], [0], [0.0], "every probability must be positive and at most 1/2"),
        ([0, 1], [0], [0.500001], "every probability must be positive and at most 1/2"),
        ([0, 1], [0], [np.nan], "every probability must be positive and at most 1/2"),
        ([0, 1], [3], [0.1], "every error must flip a detector"),
        ([0, 0], [], [0.1], "every error must flip a detector"),
        ([0, 2], [1, 5], [0.1], "must exist and be in ascending order"),
        ([0, 2], [1, 1], [0.1], "must exist and be in ascending order"),
        ([0, 2], [1, 0], [0.1], "must exist and be in ascending order"),
        ([0, 2, 3], [1, 2, 0], [0.1, 0.1], "must be sorted by their first detector"),
        ([], [], [], "start must rise from 0 to the number of bits"),
        ([1, 2], [0, 1], [0.1], "start must rise from 0 to the number of bits"),
        ([0, 1], [0, 1], [0.1], "start must rise from 0 to the number of bits"),
        ([0, 2, 1, 2], [0, 1], [0.1] * 3, "start must rise from 0 to the number of bits"),
    ],
)
def test_the_engine_checks_the_model(start, bits, p, message):
    """Three detectors, two observables."""
    with pytest.raises(ValueError, match=message):
        _engine.BpOsd(
            3,
            2,
            np.array(start, np.uint64),
            np.array(bits, np.uint32),
            np.array(p, float),
            [5],
            [0.6],
            20,
        )


def test_options():
    """`scale` has a number for every start, or is one number; the other options reach the engine,
    too.
    """
    checks, flips, p = matrices(model("[[58,16,3]]"))
    fired = seen(checks, np.random.default_rng(10).choice(len(p), (3000, 12), p=p / p.sum()))
    results = {}
    for name, options in {
        "default": {},
        "one": dict(scale=0.8),
        "list": dict(scale=[0.8]),
        "array": dict(scale=np.array([0.8])),
        "0": dict(scale=0),
        "iterations": dict(iterations=2),
        "order": dict(order=0),
    }.items():
        results[name] = BpOsd(model("[[58,16,3]]"), **options).decode_batch(fired)
        engine = {
            "iterations": 5,
            "scale": SCALE,
            "order": 20,
            "further": ALL if "scale" in options else 0,
        } | {
            key: [value] if np.isscalar(value) and key == "scale" else value
            for key, value in options.items()
        }
        np.testing.assert_array_equal(
            results[name], corrections(build(checks, p, flips, **engine), fired)[:, : len(flips)]
        )
    assert (results["one"] == results["list"]).all() and (results["one"] == results["array"]).all()
    different = [
        name
        for name in ("one", "0", "iterations", "order")
        if (results[name] != results["default"]).any()
    ]
    assert different == ["one", "0", "iterations", "order"]


@pytest.mark.parametrize("packed_shots", [False, True])
@pytest.mark.parametrize("packed_predictions", [False, True])
def test_the_interface_is_that_of_pymatching(packed_shots, packed_predictions):
    circuit = SD6NoiseModel(2e-3).apply(CIRCUITS["surface 3"]())
    dem = circuit.detector_error_model(decompose_errors=True)
    det = circuit.compile_detector_sampler(seed=11).sample(3000, bit_packed=packed_shots)
    ours, theirs = BpOsd(dem), pymatching.Matching.from_detector_error_model(dem)
    assert (
        (ours.num_detectors, ours.num_observables)
        == (theirs.num_detectors, theirs.num_fault_ids)
        == (24, 1)
    )
    options = dict(bit_packed_shots=packed_shots, bit_packed_predictions=packed_predictions)
    a, b = (decoder.decode_batch(det, **options) for decoder in (ours, theirs))
    assert (a.dtype, a.shape) == (b.dtype, b.shape) == (np.uint8, (3000, 1))
    # BP+OSD knows that a Y error is an X and a Z error, matching does not
    assert 0 < (a != b).mean() < 0.02
    for other in (det[::-1][::-1], np.asfortranarray(det), det.copy().astype(np.uint8)):
        np.testing.assert_array_equal(ours.decode_batch(other, **options), a)
    assert ours.decode_batch(det[:0], **options).shape == (0, 1)


def test_shapes():
    decoder = BpOsd(stim.DetectorErrorModel("error(0.1) D0 D8\ndetector D9"))
    assert decoder.decode_batch(np.zeros((4, 10), bool)).shape == (4, 0)  # no observables
    for shape in ((10,), (4, 9), (4, 11), (1, 4, 10)):
        with pytest.raises(ValueError, match="expected an array of shape"):
            decoder.decode_batch(np.zeros(shape, bool))
    for shape in ((2,), (4, 1), (4, 3)):
        with pytest.raises(ValueError, match="expected one row of 2 bytes for each shot"):
            decoder.decode_batch(np.zeros(shape, np.uint8), bit_packed_shots=True)
    with pytest.raises(ValueError, match="shot 2 has bits after the last detector"):
        decoder.decode_batch(np.array([[0, 0], [1, 1], [1, 4]], np.uint8), bit_packed_shots=True)
    for nothing in ("", "error(0.1) L0", "logical_observable L0"):  # no detectors
        decoder = BpOsd(stim.DetectorErrorModel(nothing))
        assert not decoder.decode_batch(np.zeros((3, 0), bool)).any() and decoder.decode_batch(
            np.zeros((3, 0), bool)
        ).shape == (3, decoder.num_observables)


def test_the_size_of_a_batch():
    """Methods with a time limit look at the clock after so many shots, which must not take long:
    fewer shots for larger models.
    """
    small, large = (
        BpOsd(model("color 3")),
        BpOsd(
            SD6NoiseModel(1e-3)
            .apply(bicycle_code("[[144,12,12]]").memory(12, detectors="Z"))
            .detector_error_model()
        ),
    )
    assert small.batch == 1000 > large.batch >= 128
    for decoder in (small, large):
        dem = decoder.__reduce__()[1][0]
        assert Decoder(dem, "bposd").batch == Decoder(dem, decoder).batch == decoder.batch


def test_copies():
    decoder = BpOsd(model("color 5"), iterations=3, scale=[0.7, 0.9], order=2)
    checks, _, p = matrices(model("color 5"))
    fired = seen(checks, np.random.default_rng(12).choice(len(p), (2000, 9)))
    for other in (pickle.loads(pickle.dumps(decoder)), copy.deepcopy(decoder)):
        np.testing.assert_array_equal(other.decode_batch(fired), decoder.decode_batch(fired))
    # the options were not lost
    assert (BpOsd(model("color 5")).decode_batch(fired) != decoder.decode_batch(fired)).any()
