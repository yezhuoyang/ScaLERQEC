"""The samplers of scalerqec.qepg: exact distributions, reproducible results, and no array that they
misread.

All tests have fixed seeds, so a test that passes once passes always. The distributions are compared
with exact ones by chi-square tests; a wrong sampler with an error of a few percent fails them
clearly (see the numbers in the tests).
"""

import multiprocessing
import sys
import threading
from collections import Counter

import numpy as np
import pytest
import stim
from scipy import stats

from scalerqec import qepg

from .fault_oracle import random_circuit, single_faults

NONE = np.zeros(0, np.int64)
P0 = np.zeros(0)


def separate_bits(n):
    """n qubits that are measured, with a detector for each but the last, which is the observable.

    Site i flips output i.
    """
    text = "\n".join(
        f"R {q}\nM {q}\n" + ("DETECTOR rec[-1]" if q < n - 1 else "OBSERVABLE_INCLUDE(0) rec[-1]")
        for q in range(n)
    )
    return text, qepg.compile_QEPG(text)


def nonuniform(graph, probs, shots, pairs=(NONE, NONE, P0), seed=None):
    return qepg.return_samples_nonuniform_to_numpy(graph, probs, *pairs, shots, seed)


def exact_law(faults, outputs):
    """The probability of every output pattern: one independent channel after the other."""
    index, law = np.arange(1 << outputs), np.zeros(1 << outputs)
    law[0] = 1
    pattern = [
        sum(1 << b for b in faults["bits"][a:b_].tolist())
        for a, b_ in zip(faults["start"], faults["start"][1:])
    ]
    for c in np.unique(faults["channel"]):
        k = np.flatnonzero(faults["channel"] == c)
        p = faults["probability"][k]
        law = (1 - p.sum()) * law + sum(p[i] * law[index ^ pattern[j]] for i, j in enumerate(k))
    return law


def fits(rows, law):
    """The p-value of the chi-square test of 0/1 rows against the probabilities of all patterns;
    rare patterns are put together.
    """
    counts = np.bincount(
        rows.astype(np.int64) @ (1 << np.arange(rows.shape[1])), minlength=len(law)
    )
    assert not counts[law < 1e-15].any()
    order = np.argsort(law)
    # at least 10 expected shots in every group, except the last
    group = np.cumsum(law[order] * len(rows)) // 10
    group = np.minimum(group, max(group[-1] - 1, 0))
    expected = np.bincount(group.astype(int), law[order]) * len(rows)
    observed = np.bincount(group.astype(int), counts[order])
    keep = expected > 0
    return stats.chisquare(observed[keep], expected[keep] * observed.sum() / expected.sum()).pvalue


def replay(circuit, errors):
    """What Stim's Pauli frame simulator says about given errors [(site, 1 for X, 2 for Y, 3 for Z),
    ...] of every shot.
    """
    sim = stim.FlipSimulator(
        batch_size=len(errors), disable_stabilizer_randomization=True, num_qubits=circuit.num_qubits
    )
    at = {}
    for shot, faults in enumerate(errors):
        for site, pauli in faults:
            at.setdefault(site, []).append((shot, pauli))
    site = 0
    for ins in circuit.flattened():
        kind = stim.gate_data(ins.name)
        noisy = kind.is_unitary or kind.produces_measurements
        for group in ins.target_groups() if noisy else [ins.targets_copy()]:
            for t in group if noisy else []:
                for shot, pauli in at.get(site, []):
                    mask = np.zeros((circuit.num_qubits, len(errors)), bool)
                    mask[t.value, shot] = True
                    sim.broadcast_pauli_errors(pauli="_XYZ"[pauli], mask=mask)
                site += 1
            product = (
                stim.target_combined_paulis(group)
                if ins.name in ("MPP", "SPP", "SPP_DAG")
                else group
            )
            sim.do(stim.CircuitInstruction(ins.name, product, ins.gate_args_copy()))
    # the circuits here have one, whatever its number is
    observables = sim.get_observable_flips().any(axis=0)
    return np.column_stack([sim.get_detector_flips().T, observables]), site


def test_fixed_weight_samples_are_what_stim_computes_for_their_errors():
    """return_samples_with_noise_vector returns the errors; Stim's simulator must turn them into the
    same outputs.
    """
    flipped = 0
    for seed in range(25):
        circuit = stim.Circuit(
            random_circuit(np.random.default_rng(seed), simple=True)
        ).without_noise()
        text = str(circuit)
        sites = qepg.compile_QEPG(text).get_total_noise()
        for weight in {0, 1, 2, sites // 2, sites}:
            errors, samples = qepg.return_samples_with_noise_vector(text, weight, 16, seed=seed)
            assert all(len({s for s, _ in e}) == len(e) == weight for e in errors)
            assert all(0 <= s < sites and 1 <= p <= 3 for e in errors for s, p in e)
            expected, used = replay(circuit, errors)
            assert used == sites
            np.testing.assert_array_equal(np.array(samples), expected)
            flipped += int(expected.sum())
    assert flipped > 3000


def test_all_fixed_weight_functions_return_the_same_samples():
    text = str(stim.Circuit(random_circuit(np.random.default_rng(3), simple=True)).without_noise())
    graph = qepg.compile_QEPG(text)
    expected = np.array(qepg.return_samples_with_noise_vector(text, 3, 200, seed=9)[1])
    assert expected.any()
    separate = qepg.return_samples_with_fixed_QEPG_numpy(graph, 3, 200, seed=9)
    assert separate[0].dtype == separate[1].dtype == np.uint8
    batches = [
        qepg.return_samples(text, 3, 200, seed=9),
        qepg.return_samples_numpy(text, 3, 200, seed=9),
        qepg.return_samples_with_fixed_QEPG(graph, 3, 200, seed=9),
        np.column_stack(separate),
    ]
    # Shots 100 ... 199 of a call with several weights are those of weight 3, too.
    many = ([0, 3], [100, 100])
    batches += [
        np.concatenate([expected[:100], x[100:]])
        for x in (
            np.concatenate(qepg.return_samples_many_weights(text, *many, seed=9)),
            np.concatenate(qepg.return_samples_many_weights_numpy(text, *many, seed=9)),
            np.column_stack(qepg.return_samples_many_weights_separate_obs(text, *many, seed=9)),
            np.column_stack(
                qepg.return_samples_many_weights_separate_obs_with_QEPG(graph, *many, seed=9)
            ),
        )
    ]
    for samples in batches:
        np.testing.assert_array_equal(np.asarray(samples, bool), expected)
    det, obs = qepg.return_samples_many_weights_separate_obs(text, *many, seed=9)
    assert not det[:100].any() and not obs[:100].any()


def test_fixed_weight_errors_are_uniform():
    """All 54 ways to put two errors on four sites are equally likely."""
    errors, _ = qepg.return_samples_with_noise_vector(separate_bits(4)[0], 2, 54_000, seed=1)
    counts = Counter(tuple(sorted(e)) for e in errors)
    assert len(counts) == 54
    assert stats.chisquare(list(counts.values())).pvalue > 1e-3


@pytest.mark.parametrize("p", [0.004, 0.1, 0.5, 0.75, 1])
def test_uniform_noise_has_the_exact_distribution(p):
    text = (
        "R 0 1 2\nH 1\nCX 1 0 1 2\nREPEAT 2 {\n  CX 0 3 1 3\n  MR 3\n  DETECTOR rec[-1]\n}\nCX 1 0 "
        "1 2\nH 1\nM 0 1 2\nDETECTOR rec[-1]\nDETECTOR rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    )
    graph = qepg.compile_QEPG(text)
    law = exact_law(graph.faults(error_rate=p), 5)
    rows = np.column_stack(
        qepg.return_samples_Monte_separate_obs_with_QEPG(graph, p, 400_000, seed=2)
    )
    assert fits(rows, law) > 1e-3
    if p <= 0.1:  # Above, all outputs are close to random, whatever the rate is.
        wrong = exact_law(graph.faults(error_rate=p * 0.95), 5)
        assert fits(rows, wrong) < 1e-3  # the test notices a rate that is 5 % too small


def test_error_rate_zero():
    graph = qepg.compile_QEPG("H 0\nH 0\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]")
    det, obs = qepg.return_samples_Monte_separate_obs_with_QEPG(graph, 0, 1000)
    assert det.shape == (1000, 1) and obs.shape == (1000,) and not det.any() and not obs.any()


def test_nonuniform_noise_has_the_exact_distribution():
    """With a certain error, sites without noise, and two pairs that share a site."""
    _text, graph = separate_bits(6)
    probs = np.array(
        [[0.1, 0.02, 0.3], [0, 0, 0], [0.25, 0.75, 0], [0, 0, 0.9], [0.001, 0, 0], [0.2, 0.2, 0.6]]
    )
    pairs = (np.array([0, 3]), np.array([1, 0]), np.array([0.3, 1.0]))
    law = exact_law(
        graph.faults(
            noise_probs=probs, corr_sources_a=pairs[0], corr_sources_b=pairs[1], corr_probs=pairs[2]
        ),
        6,
    )
    rows = np.column_stack(nonuniform(graph, probs, 400_000, pairs, seed=3))
    assert rows[:, 2].all()  # X or Y for sure
    assert fits(rows, law) > 1e-3
    # Channel by channel: DEPOLARIZE2(1) flips each of its two results with probability 8/15.
    det, _ = nonuniform(
        graph, np.zeros((6, 3)), 200_000, (np.array([0]), np.array([1]), np.array([1.0])), seed=4
    )
    assert abs(det[:, 0].mean() - 8 / 15) < 5 * np.sqrt(0.25 / 200_000)
    # Rates of X, Y and Z are not mixed up: a Z error does not flip a result.
    det, _ = nonuniform(graph, np.tile([0, 0, 1.0], (6, 1)), 100, seed=4)
    assert not det.any()


def test_many_small_probabilities():
    """Every site fires at most once.

    (Drawing sites with replacement gave a mean of 19.605 and 0.6284 here.)
    """
    n, shots = 2000, 40_000
    _, graph = separate_bits(n + 1)
    probs = np.zeros((n + 1, 3))
    probs[:n, 0] = 0.0099
    flips = nonuniform(graph, probs, shots, seed=5)[0].sum(axis=1)
    assert abs(flips.mean() - 19.8) < 4 * np.sqrt(n * 0.0099 * 0.9901 / shots)
    assert abs(flips.var() / (n * 0.0099 * 0.9901) - 1) < 4 * np.sqrt(2 / shots)
    _, graph = separate_bits(101)
    probs = np.zeros((101, 3))
    probs[:100, 1] = 0.0099
    any_flip = nonuniform(graph, probs, 1_000_000, seed=6)[0].any(axis=1).mean()
    assert abs(any_flip - (1 - 0.9901**100)) < 4 * np.sqrt(0.25 / 1_000_000)  # 0.63025


@pytest.mark.parametrize("outputs", [1, 2, 63, 64, 65, 127, 128, 129])
def test_every_column_is_written(outputs):
    """A block of 64 columns once stayed uninitialised if the number of columns was a multiple of
    64.
    """
    text, graph = separate_bits(outputs)
    # leaves its bytes in freed memory
    waste = [np.full((300, outputs), 7, np.uint8) for _ in range(4)]
    del waste
    fires = np.arange(outputs) % 3 != 1
    probs = np.zeros((outputs, 3))
    probs[fires, 0] = 1
    det, obs = nonuniform(graph, probs, 300)
    np.testing.assert_array_equal(np.column_stack([det, obs]), np.tile(fires, (300, 1)))
    for samples in [
        qepg.return_samples_numpy(text, outputs, 3000, seed=1),
        qepg.return_samples_many_weights_numpy(text, [outputs], [3000], seed=1)[0],
        np.column_stack(qepg.return_samples_with_fixed_QEPG_numpy(graph, outputs, 3000, seed=1)),
        np.column_stack(
            qepg.return_samples_many_weights_separate_obs(text, [outputs], [3000], seed=1)
        ),
    ]:
        assert samples.shape == (3000, outputs)
        raw = samples.view(np.uint8)
        assert raw.max() == 1
        # X and Y flip a result, Z does not
        assert np.abs(raw.mean(axis=0) - 2 / 3).max() < 5 * np.sqrt(2 / 9 / 3000)


def test_layout_of_the_arguments():
    """Transposed, reversed and strided arrays, and arrays of other number types, mean what NumPy
    says they mean.
    """
    _, graph = separate_bits(3)
    probs = np.array([[0.5, 0.2, 0.1], [0, 0, 0], [0.1, 0, 0.3]])
    pairs = (np.array([0, 1]), np.array([1, 2]), np.array([0.3, 0.6]))
    expected = np.column_stack(nonuniform(graph, probs, 1000, pairs, seed=1))
    assert expected.any()
    columns = np.array([[0, 1], [1, 2]], np.uint64)  # the pairs as the rows of a matrix
    padded = np.zeros((3, 6))
    padded[:, ::2] = probs
    for p, a, b, c in [
        (np.asfortranarray(probs), *pairs),
        (np.array(probs.T.tolist()).T, *pairs),
        (padded[:, ::2], *pairs),
        (probs[::-1].copy()[::-1], *pairs),
        (
            probs.astype(np.longdouble),
            pairs[0].astype(np.uint8),
            pairs[1].astype(np.int32),
            pairs[2][::-1].copy()[::-1],
        ),
        (probs.tolist(), columns[:, 0], columns[:, 1], pairs[2]),
    ]:
        np.testing.assert_array_equal(
            np.column_stack(nonuniform(graph, p, 1000, (a, b, c), seed=1)), expected
        )


@pytest.mark.parametrize(
    "probs, message",
    [
        (np.zeros((2, 3)), "one row for each of the 3 fault sites"),
        (np.zeros((42, 3)), "one row for each of the 3 fault sites"),
        (np.zeros((3, 2)), "shape"),
        (np.zeros(9), "shape"),
        (np.full((3, 3), np.nan), "between 0 and 1"),
        (np.full((3, 3), -0.1), "between 0 and 1"),
        (np.full((3, 3), 2.0), "between 0 and 1"),
        (np.full((3, 3), 0.4), "sum above 1"),
    ],
)
def test_wrong_probabilities(probs, message):
    _, graph = separate_bits(3)
    with pytest.raises(ValueError, match=message):
        nonuniform(graph, probs, 1)
    with pytest.raises(ValueError, match=message):
        graph.faults(noise_probs=probs)


@pytest.mark.parametrize(
    "a, b, p, message",
    [
        ([0], [], [0.1], "same length"),
        ([0], [1], [0.1, 0.1], "same length"),
        ([0], [3], [0.1], "does not exist"),
        ([-1], [0], [0.1], "does not exist"),
        ([10**9], [0], [0.1], "does not exist"),
        ([1], [1], [0.1], "two different sites"),
        ([0], [1], [np.nan], "between 0 and 1"),
        ([0], [1], [1.5], "between 0 and 1"),
        ([0.5], [1], [0.1], "whole numbers"),
        ([[0]], [[1]], [[0.1]], "one dimension"),
    ],
)
def test_wrong_pairs(a, b, p, message):
    _, graph = separate_bits(3)
    with pytest.raises(ValueError, match=message):
        nonuniform(
            graph,
            np.zeros((3, 3)),
            1,
            (np.array(a, int if not a else None), np.array(b, int if not b else None), np.array(p)),
        )


@pytest.mark.parametrize("p", [np.nan, np.inf, -0.01, 1.01])
def test_wrong_error_rate(p):
    with pytest.raises(ValueError, match="error_rate needs probabilities between 0 and 1"):
        qepg.return_samples_Monte_separate_obs_with_QEPG(separate_bits(3)[1], p, 1)


def test_wrong_weights():
    text, graph = separate_bits(3)
    with pytest.raises(ValueError, match="weight 4 is larger than the number of fault sites, 3"):
        qepg.return_samples_with_fixed_QEPG_numpy(graph, 4, 1)
    with pytest.raises(ValueError, match="weight 4"):
        qepg.return_samples_many_weights_separate_obs(text, [1, 4], [5, 5])
    with pytest.raises(ValueError, match="same length"):
        qepg.return_samples_many_weights_separate_obs_with_QEPG(graph, [1, 2], [5])
    with pytest.raises(ValueError, match="too many shots"):
        qepg.return_samples_many_weights_separate_obs_with_QEPG(graph, [1, 1], [2**40, 1])
    for weight, shots in [(-1, 1), (1, -1), (1.5, 1)]:
        with pytest.raises((TypeError, OverflowError)):
            qepg.return_samples_with_fixed_QEPG_numpy(graph, weight, shots)


def test_measurement_flips_are_x_errors():
    """The noise of M(p) is a site with one possible error."""
    graph = qepg.compile_QEPG("R 0\nM(0.1) 0\nX_ERROR(0.1) 0\nDETECTOR rec[-1]")
    det, _ = nonuniform(graph, np.array([[1.0, 0, 0], [0, 0, 0]]), 5)
    assert det.all()
    with pytest.raises(ValueError, match="site 0 is a flip of a measurement result"):
        nonuniform(graph, np.array([[0, 0.1, 0], [0, 0, 0]]), 5)
    with pytest.raises(ValueError, match="pair 0 has a site that is a flip"):
        nonuniform(graph, np.zeros((2, 3)), 5, (np.array([0]), np.array([1]), np.array([0.1])))


def test_seeds():
    text, graph = separate_bits(40)
    calls = [
        lambda n, seed: np.array(qepg.return_samples(text, 5, n, seed)),
        lambda n, seed: np.column_stack(
            qepg.return_samples_with_fixed_QEPG_numpy(graph, 5, n, seed)
        ),
        lambda n, seed: np.column_stack(
            qepg.return_samples_Monte_separate_obs_with_QEPG(graph, 0.2, n, seed)
        ),
        lambda n, seed: np.column_stack(nonuniform(graph, np.full((40, 3), 0.1), n, seed=seed)),
    ]
    for call in calls:
        samples = call(100, 7)
        np.testing.assert_array_equal(call(100, 7), samples)
        # a shot does not depend on the number of shots
        np.testing.assert_array_equal(call(30, 7), samples[:30])
        others = [call(100, 8), call(100, 2**64 - 1), call(100, None), call(100, None)]
        for i, x in enumerate([samples, *others]):
            for y in others[i:]:
                assert not np.array_equal(x, y)
        for wrong in (-1, 2**64):
            with pytest.raises(TypeError):
                call(1, wrong)


def test_calls_from_several_threads():
    """Sampling releases the GIL and has no global state."""
    _, graph = separate_bits(20)
    expected = [
        qepg.return_samples_Monte_separate_obs_with_QEPG(graph, 0.1, 20_000, s)[0] for s in range(6)
    ]
    found = [None] * 6

    def work(s):
        found[s] = qepg.return_samples_Monte_separate_obs_with_QEPG(graph, 0.1, 20_000, s)[0]

    threads = [threading.Thread(target=work, args=(s,)) for s in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for a, b in zip(expected, found):
        np.testing.assert_array_equal(a, b)


def some_samples():
    return qepg.return_samples_Monte_separate_obs_with_QEPG(separate_bits(40)[1], 0.2, 10)[
        0
    ].tobytes()


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="other systems start new processes instead of copies of this one",
)
def test_copies_of_this_process_draw_different_samples():
    """Workers that were forked after a first call once returned the same shots (audit CPP-10)."""
    some_samples()
    fork = multiprocessing.get_context("fork")
    with fork.Pool(1) as a, fork.Pool(1) as b:
        assert len({some_samples(), a.apply(some_samples), b.apply(some_samples)}) == 3


@pytest.mark.parametrize("text", ["", "R 0", "QUBIT_COORDS(0) 0\nTICK", "# nothing\n\n", "MPAD 0"])
def test_circuits_without_sites(text):
    graph = qepg.compile_QEPG(text)
    assert graph.get_total_noise() == graph.get_total_detector() == 0
    assert qepg.return_detector_matrix(text) == []
    for det, obs in [
        qepg.return_samples_with_fixed_QEPG_numpy(graph, 0, 3),
        qepg.return_samples_many_weights_separate_obs(text, [0], [3]),
        qepg.return_samples_Monte_separate_obs_with_QEPG(graph, 0.5, 3),
        nonuniform(graph, np.zeros((0, 3)), 3),
    ]:
        assert det.shape == (3, 0) and obs.tolist() == [0, 0, 0]
    assert qepg.return_samples_numpy(text, 0, 3).tolist() == [[0]] * 3


def test_no_shots():
    text, graph = separate_bits(3)
    det, obs = qepg.return_samples_many_weights_separate_obs_with_QEPG(graph, [], [])
    assert det.shape == (0, 2) and obs.shape == (0,)
    det, obs = qepg.return_samples_with_fixed_QEPG_numpy(graph, 0, 0)
    assert det.shape == (0, 2) and obs.shape == (0,)
    assert qepg.return_samples(text, 1, 0) == [] and qepg.return_samples_many_weights(
        text, [1, 2], [0, 0]
    ) == [[], []]


def test_the_constructor_checks_its_numbers():
    circuit = qepg.CliffordCircuit()
    circuit.compile_from_rewrited_stim_string(separate_bits(3)[0])
    assert (circuit.get_num_detector(), circuit.get_num_noise(), circuit.get_num_qubit()) == (
        2,
        3,
        3,
    )
    graph = qepg.QEPGGraph(circuit, 2, 3)
    first = qepg.return_samples_with_fixed_QEPG_numpy(graph, 3, 50, seed=1)
    graph.backward_graph_construction()  # is not needed any more, and changes nothing
    np.testing.assert_array_equal(
        qepg.return_samples_with_fixed_QEPG_numpy(graph, 3, 50, seed=1)[0], first[0]
    )
    for detectors, sites in [(1, 3), (700, 3), (2, 0), (2, 30)]:
        with pytest.raises(ValueError, match="the circuit has 2 detectors and 3 fault sites"):
            qepg.QEPGGraph(circuit, detectors, sites)


def test_the_noise_of_the_text_is_what_stim_samples():
    """The probabilities that faults() reports, put together by exact_law, give the rates that
    Stim's sampler finds.
    """
    shots = 200_000
    for seed in range(3):
        text = random_circuit(np.random.default_rng(seed), qubits=4)
        circuit = stim.Circuit(text)
        outputs = circuit.num_detectors + circuit.num_observables
        law = exact_law(qepg.compile_QEPG(text).faults(), outputs)
        rows = circuit.compile_detector_sampler(seed=seed).sample(shots, append_observables=True)
        assert fits(rows, law) > 1e-3
        assert len(single_faults(circuit)) > 0
