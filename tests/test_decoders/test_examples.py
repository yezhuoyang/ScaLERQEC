"""The two decoders that docs/decoders.md writes: a majority vote for a repetition code, and a greedy one for every graph."""

import importlib.util
from math import comb
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec import logical_error_rate
from scalerqec.decoder_language import decoder
from scalerqec.promised import PromiseBroken
from tests.test_decoders.small import surface

_SPEC = importlib.util.spec_from_file_location(
    "records", Path(__file__).parents[2] / "verified/decoders/records.py"
)
_SPEC.loader.exec_module(records := importlib.util.module_from_spec(_SPEC))
MAJORITY, GREEDY = records.documented()


def repetition(n: int, p: float) -> stim.Circuit:
    """Bit flips on n qubits, and then all checks."""
    checks = " ".join(f"{i} {i + 1}" for i in range(n - 1))
    detectors = "".join(f"DETECTOR rec[{i - n + 1}]\n" for i in range(n - 1))
    flips = f"X_ERROR({p}) {' '.join(map(str, range(n)))}\n"
    return stim.Circuit(f"{flips}MZZ {checks}\n{detectors}M 0\nOBSERVABLE_INCLUDE(0) rec[-1]")


@pytest.mark.parametrize("n", [3, 5, 7])
def test_the_majority_vote_fails_if_more_than_half_of_the_qubits_flip(n):
    p = 0.1
    wrong = sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))
    found = logical_error_rate(repetition(n, p), decoder=MAJORITY)
    assert found.ler == pytest.approx(wrong, rel=1e-12)


def test_the_answers_for_three_qubits():
    model = repetition(3, 0.1).detector_error_model()
    shots = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], bool)
    for one in (MAJORITY, GREEDY):
        assert one(model).decode_batch(shots)[:, 0].tolist() == [0, 0, 0, 1]


@pytest.mark.parametrize(
    ("ours", "old", "new", "error"),
    [
        (MAJORITY, "2·w > g.detectors", "w > g.detectors", "it answers 0 for the edges with the detectors {D0}"),
        (GREEDY, "good + 1", "good - 1", "it answers 1 for the edges with the detectors {D0, D1}"),
    ],
    ids=["Majority", "Greedy"],
)  # fmt: skip
def test_a_wrong_line_breaks_the_promise(ours, old, new, error):
    text = str(ours.program)
    assert text.count(old) == 1
    wrong = decoder(text.replace(old, new)).compile(unproved=True)
    with pytest.raises(PromiseBroken) as broken:
        logical_error_rate(repetition(3, 0.1), decoder=wrong)
    assert error in str(broken.value)


def test_the_greedy_decoder_always_has_an_answer_for_distance_3_but_not_for_5():
    for d in (3, 5):
        circuit = surface(d, d, 0.003)
        shots = circuit.compile_detector_sampler(seed=1).sample(20_000, bit_packed=True)
        _, none = GREEDY(circuit.detector_error_model(decompose_errors=True)).attempt(shots)
        assert none.any() == (d == 5)
