"""The sampler for QCCD, by the rules that QCCD's own tests set for its sampler
(tests/test_qec_leakage.py there).
"""

import gzip
from pathlib import Path

import numpy as np
import pytest
import stim

from examples.leakage_factory import closed_form, factory
from scalerqec.leakage import LeakageModel, qccd_sampler, repump
from scalerqec.sampling import unpack

DATA = Path(__file__).parent.parent / "test_engine" / "data"
SHOTS = 4000
FOUR_SIGMA = 4 * (0.25 / SHOTS) ** 0.5
REPUMP = {"repump_0": tuple(map(tuple, repump(0.78, 0.10)))}


def rate(text, transitions=None):
    det, _ = qccd_sampler(text, transitions or {})(seed=7)(SHOTS)
    return float(det[:, 0].mean())


def test_samples_are_relative_to_the_noiseless_circuit():
    text = "X 0\nLEAKAGE(1e-12) 1\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    det, obs = qccd_sampler(text, {})(seed=1)(64)
    assert det.dtype == obs.dtype == bool and det.shape == obs.shape == (64, 1)
    assert not det.any() and not obs.any()


def test_a_leaked_ion_reads_out_at_random_in_any_basis():
    assert rate("H 0\nLEAKAGE(1) 0\nMX 0\nDETECTOR rec[-1]") == pytest.approx(0.5, abs=FOUR_SIGMA)
    assert rate("LEAKAGE(1) 0\nM 0\nDETECTOR rec[-1]") == pytest.approx(0.5, abs=FOUR_SIGMA)


def test_the_partner_of_a_skipped_gate_gets_its_own_noise_and_nothing_else():
    for leaked, read in ((0, 1), (1, 0)):
        text = (
            f"LEAKAGE(1) {leaked}\nCZ 0 1\nDEPOLARIZE2(0.9) 0 1\nLEAKAGE_INTERACTION(0.2, 0.2, "
            f"0.2, 0) 0 1 1 0\nM {read}\nDETECTOR rec[-1]"
        )
        assert rate(text) == pytest.approx(0.4, abs=FOUR_SIGMA)
    assert (
        rate("LEAKAGE(1e-12) 0\nLEAKAGE_INTERACTION(1, 0, 0, 0) 0 1 1 0\nM 1\nDETECTOR rec[-1]")
        == 0
    )


def test_a_repump_returns_a_leaked_ion_and_leaves_healthy_ones_alone():
    assert rate(
        "LEAKAGE(1) 0\nLEVEL_TRANSITION[repump_0] 0\nM 0\nDETECTOR rec[-1]", REPUMP
    ) == pytest.approx(0.16, abs=FOUR_SIGMA)
    assert (
        rate("X 0\nLEAKAGE(1e-12) 1\nLEVEL_TRANSITION[repump_0] 0\nM 0\nDETECTOR rec[-1]", REPUMP)
        == 0
    )
    assert (
        rate(
            "H 0\nLEAKAGE(1e-12) 1\nLEVEL_TRANSITION[repump_0] 0\nH 0\nM 0\nDETECTOR rec[-1]",
            REPUMP,
        )
        == 0
    )


def test_a_jump_to_the_same_level_is_not_nothing():
    """The diagonal of a matrix is no "nothing happens": a jump from 0 to 0 destroys a
    superposition, as in Clifft.
    """
    text = "H 0\nLEVEL_TRANSITION[jump] 0\nH 0\nM 0\nDETECTOR rec[-1]"
    assert rate(text, {"jump": np.diag([1, 1, 0, 0, 0])}) == pytest.approx(0.5, abs=FOUR_SIGMA)
    assert rate(text, {"jump": np.zeros((5, 5))}) == 0


def test_a_reset_restores_a_leaked_ion():
    assert rate("LEAKAGE(1) 0\nR 0\nM 0\nDETECTOR rec[-1]") == 0


def test_threads_are_counted_and_do_not_matter():
    sampler = qccd_sampler("LEAKAGE(0.5) 0\nM 0\nDETECTOR rec[-1]", {})
    for bad in ("auto", 0, True, 1.0, None, -1):
        with pytest.raises(ValueError, match="threads must be a positive integer"):
            sampler(threads=bad)
    text = gzip.decompress((DATA / "leakage_surface3.clifft.gz").read_bytes()).decode()
    sampler = qccd_sampler(text, REPUMP)
    one, two = sampler(seed=3, threads=1), sampler(seed=3, threads=2)
    for shots in (200, 30_000):  # the second draw goes on with the next seed
        assert all((a == b).all() for a, b in zip(one(shots), two(shots)))
    seeds, draw, source = np.random.default_rng(5), sampler(seed=5), LeakageModel(text, REPUMP)
    for shots in (1000, 1000):  # QCCD's rule for the seeds
        det, obs = source.sample(shots, int(seeds.integers(2**63)))
        assert all((unpack(a, b.shape[1]) == b).all() for a, b in zip((det, obs), draw(shots)))
    assert (one(1000)[0] != one(1000)[0]).any()
    assert (sampler()(5000)[0] != sampler()(5000)[0]).any()  # no seed: fresh shots


def test_circuits_that_are_random_without_noise_are_refused():
    """QCCD compares four noiseless shots, which overlooks a random detector once in eight times.

    Here it is always found.
    """
    for text in (
        "H 0\nLEAKAGE(0.1) 0\nM 0\nDETECTOR rec[-1]",
        "R 0\nH 0\nT 0\nH 0\nM 0\nDETECTOR rec[-1]\nM 1",
    ):
        with pytest.raises(ValueError, match="not deterministic"):
            qccd_sampler(text, {})


def test_t_gates_between_many_random_results():
    """The checks of the other basis are random in the first round, 24 of them here.

    The detectors are not.
    """
    lines = str(
        stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=7,
            rounds=2,
            after_clifford_depolarization=0.001,
        ).flattened()
    ).split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith("H "))
    det, _ = qccd_sampler("\n".join(lines[:start] + ["T 1", "T_DAG 1"] + lines[start:]), {})(
        seed=2
    )(20_000)
    plain = stim.Circuit("\n".join(lines)).compile_detector_sampler(seed=2).sample(200_000)
    assert det.mean() == pytest.approx(plain.mean(), rel=0.03) and det.any(axis=0).all()


def test_a_factory_of_t_states():
    p = 0.05
    det, obs = qccd_sampler(
        factory(after_t=f"Z_ERROR({p})" + " {q}", after_cx="LEAKAGE(1e-9) {a} {b}"), {}
    )(seed=5)(100_000)
    accepted, error = ~det.any(axis=1), obs[:, 0]
    kept, wrong = closed_form(p)
    assert accepted.mean() == pytest.approx(kept, abs=4 * 0.5 / 100_000**0.5)
    assert error[accepted].mean() == pytest.approx(wrong, abs=4 * (wrong / 46_000) ** 0.5)
    assert np.shape(det) == (100_000, 14) and np.shape(obs) == (100_000, 1)
