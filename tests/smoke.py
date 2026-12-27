"""What must work right after `pip install scalerqec`, in less than a minute: python smoke.py

It needs nothing but the installed package, so it also runs on a machine that has never seen this
repository. The numbers that it expects are exact values, or come from Stim and PyMatching, which
are installed with the package.
"""

import math
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pymatching
import stim

import scalerqec
from scalerqec import (
    BpOsd,
    CompiledDetectorSampler,
    SD6NoiseModel,
    SI1000NoiseModel,
    SurfaceCode,
    logical_error_rate,
)
from scalerqec.language.build import kinds
from scalerqec.logicalq.library import Surface
from scalerqec.QEC import bicycle_code, circuit_distance


def near(value: float, right: float, error: float) -> None:
    assert abs(value - right) < 5 * error, f"{value} instead of {right} +- {error}"


def sampler() -> None:
    """Our shots against Stim's: the rate of every detector, and the failures of the same decoder."""
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.004,
        before_measure_flip_probability=0.004,
        after_reset_flip_probability=0.004,
    )
    shots, matching = (
        200_000,
        pymatching.Matching(circuit.detector_error_model(decompose_errors=True)),
    )
    rates, failures = [], []
    for source in (
        CompiledDetectorSampler(circuit, seed=1),
        circuit.compile_detector_sampler(seed=1),
    ):
        det, obs = source.sample(shots, separate_observables=True)
        rates.append(det.mean(axis=0))
        failures.append((matching.decode_batch(det) != obs).any(axis=1).mean())
    ours, stims = rates
    assert np.abs(ours - stims).max() < 6 * math.sqrt(2 * stims.max() / shots)
    near(*failures, math.sqrt(2 * failures[1] / shots))


def exact_value() -> None:
    """Three qubits, two checks, one round: it fails if two or three qubits flip."""
    p = 0.05
    circuit = stim.Circuit(
        f"R 0 1 2\nX_ERROR({p}) 0 1 2\nMZZ 0 1 1 2\nDETECTOR rec[-1]\nDETECTOR rec[-2]\nM "
        "0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    answer = logical_error_rate(circuit, seconds=5)
    assert answer.method == "exact" and math.isclose(answer.ler, 3 * p**2 * (1 - p) + p**3), answer


def surface(d: int) -> stim.Circuit:
    code = SurfaceCode(d)
    code.construct_circuit()
    return code.stimcirc


def rare_events() -> None:
    """Too rare for simulation, so two methods must agree. With two worker processes."""
    assert circuit_distance(SD6NoiseModel(1e-3).apply(surface(3))) == 3
    answer = logical_error_rate(surface(7), noise=SI1000NoiseModel(1e-4), seconds=15, workers=2)
    assert 0 < answer.low < answer.ler < answer.high < 1e-6, answer
    assert answer.checks and all(check.passed for check in answer.checks), answer


def ldpc() -> None:
    """A code that matching cannot decode."""
    circuit = SD6NoiseModel(0.004).apply(
        bicycle_code("[[72,12,6]]").memory(rounds=2, detectors="Z")
    )
    det, obs = CompiledDetectorSampler(circuit, seed=2).sample(2000, separate_observables=True)
    failures = (BpOsd(circuit.detector_error_model()).decode_batch(det) != obs).any(axis=1).mean()
    assert 0 < failures < 0.1, failures


def leakage() -> None:
    """T T is S, so the first qubit is back in |+>.

    The second one leaks, and then its result is random.
    """
    answer = logical_error_rate(
        "R 1\nRX 0\nT 0\nT 0\nS_DAG 0\nLEAKAGE(0.04) 1\nM 1\nMX 0\nOBSERVABLE_INCLUDE(0) rec[-1] "
        "rec[-2]",
        seconds=3,
    )
    near(answer.ler, 0.02, max(answer.std_err, 1e-4))


def proofs() -> None:
    """The package has the record that a small code is proved, and the rules to prove a program of your own."""
    assert Surface(3).proof.recorded
    for name, kind in kinds().items():
        texts = kind.library.texts
        assert {f"{kind.library.name}/{file}.lean" for file in kind.library.files} <= {*texts}, name


if __name__ == "__main__":  # worker processes import this file again
    where = Path(scalerqec.__file__).resolve()
    assert "site-packages" in where.parts, f"this is not an installed package: {where}"
    print(
        f"scalerqec {version('scalerqec')}, Python {sys.version.split()[0]}, {sys.platform}, "
        f"{where.parent}"
    )
    for test in sampler, exact_value, rare_events, ldpc, leakage, proofs:
        start = time.perf_counter()
        test()
        print(f"{test.__name__}: ok, {time.perf_counter() - start:.1f} s")
