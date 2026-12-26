"""The samplers of the older core, scalerqec.qepg, against the exact joint law of all detectors and
the observable.

They are kept as a second implementation. Every outcome is compared, not only the logical error
rate.
"""

import re
from pathlib import Path

import numpy as np
import pytest
import stim
from scipy import stats

from scalerqec import qepg
from scalerqec.Monte import extract_noise_model

from .exact_law import law

SMALL = Path(__file__).parents[2] / "stimprograms" / "small"
SHOTS = 400_000


def assert_law(det, obs, exact):
    """Chi-square test of the counts of all outcomes; those with fewer than 10 expected shots are
    taken together.
    """
    assert det.shape == (SHOTS, det.shape[1]) and obs.shape == (SHOTS,)
    counts = np.bincount(
        det @ (1 << np.arange(det.shape[1])) + (obs.astype(int) << det.shape[1]),
        minlength=len(exact),
    )
    assert counts[exact == 0].sum() == 0
    expected = exact * SHOTS
    often = expected >= 10
    counts, expected = (
        np.append(counts[often], counts[~often].sum()),
        np.append(expected[often], expected[~often].sum()),
    )
    chi = ((counts - expected) ** 2 / np.maximum(expected, 1)).sum()
    assert stats.chi2.sf(chi, max(1, len(counts) - 1)) > 1e-5


def uniform(text, p):
    """DEPOLARIZE1(p) before every gate and measurement, on each of its qubits.

    Written out by hand, for texts with one operation per line.
    """
    lines = []
    for line in text.splitlines():
        name, *qubits = re.split("[ (]", line)
        if name in ("H", "CX", "M"):
            assert len(qubits) == (2 if name == "CX" else 1)
            lines.append(f"DEPOLARIZE1({p}) " + " ".join(qubits))
        else:
            assert name in (
                "",
                "R",
                "TICK",
                "DETECTOR",
                "OBSERVABLE_INCLUDE",
                "SHIFT_COORDS",
                "QUBIT_COORDS",
            )
        lines.append(line)
    return "\n".join(lines)


@pytest.mark.parametrize(
    "name",
    [
        "1cnot1R",
        "2cnot2",
        "2cnot2R",
        "cnot01h01",
        "simple",
        "repetition3r2",
        "repetition3r3",
        "surface3r1",
    ],
)
def test_uniform_noise(name):
    text, p = (SMALL / name).read_text(encoding="utf-8"), 0.02
    graph, exact = qepg.compile_QEPG(text), law(uniform(text, p))
    assert exact[0] < 0.95
    assert_law(*qepg.return_samples_Monte_separate_obs_with_QEPG(graph, p, SHOTS, seed=1), exact)
    # The same through arrays that give every fault site its probabilities.
    sites, none = np.full((graph.get_total_noise(), 3), p / 3), np.zeros(0, int)
    assert_law(
        *qepg.return_samples_nonuniform_to_numpy(
            graph, sites, none, none, np.zeros(0), SHOTS, seed=2
        ),
        exact,
    )


# One mixture of exclusive errors X, Y, Z that is the same as three independent ones:
# PAULI_CHANNEL_1(px, py, pz).
X, Y, Z = 0.05, 0.02, 0.1
EXCLUSIVE = [
    X * (1 - Y) * (1 - Z) + (1 - X) * Y * Z,
    Y * (1 - X) * (1 - Z) + (1 - Y) * X * Z,
    Z * (1 - X) * (1 - Y) + (1 - Z) * X * Y,
]
CHANNELS = """R 0 1 2 3
H 0
CX 0 1
S 1
CZ 1 2
{} 0 1 2
DEPOLARIZE2(0.06) 1 2 0 1
X_ERROR(0.03) 1 0
REPEAT 2 {{
Y_ERROR(0.02) 2 3
CX 0 3 1 3
DEPOLARIZE1(0.04) 0 2
DEPOLARIZE2(0.01) 2 1
MR(0.05) 3
Z_ERROR(0.07) 0
}}
CZ 1 2
S_DAG 1
CX 0 1
H 0
M(0.01) 0 1 2
DETECTOR rec[-5]
DETECTOR rec[-4]
DETECTOR rec[-3]
DETECTOR rec[-2]
OBSERVABLE_INCLUDE(0) rec[-1]
"""


def arrays(model):
    pairs = model.correlated_pairs
    return model.noise_probs, *(
        np.array([getattr(pair, name) for pair in pairs])
        for name in ("source_a", "source_b", "prob")
    )


def test_the_noise_that_is_written_in_a_circuit():
    exact = law(CHANNELS.format(f"X_ERROR({X}) 0 1 2\nY_ERROR({Y}) 0 1 2\nZ_ERROR({Z})"))
    text = CHANNELS.format("PAULI_CHANNEL_1({}, {}, {})".format(*map(repr, EXCLUSIVE)))
    model = extract_noise_model(text)
    assert (
        model.num_noise
        == qepg.compile_QEPG(text).get_total_noise()
        == 3 + 4 + 2 + 2 * (2 + 2 + 2 + 1 + 1) + 3
    )
    assert sorted(pair.prob for pair in model.correlated_pairs) == pytest.approx(
        [0.01, 0.01, 0.06, 0.06]
    )
    det, obs = qepg.return_samples_nonuniform_to_numpy(
        qepg.compile_QEPG(text), *arrays(model), SHOTS, seed=3
    )
    assert_law(det, obs, exact)


def test_a_circuit_without_noise_has_probabilities_of_zero():
    model = extract_noise_model("R 0 1\nH 0\nCX 0 1\nM 0 1")
    assert (
        model.noise_probs.shape == (5, 3)
        and not model.noise_probs.any()
        and not model.correlated_pairs
    )


@pytest.mark.parametrize(
    "noise",
    [
        "PAULI_CHANNEL_2(0.1, 0, 0, 0.05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) 0 1",
        "E(0.1) X0 X1",
        "E(0.1) X0\nELSE_CORRELATED_ERROR(0.1) X1",
        "HERALDED_ERASE(0.1) 0",
    ],
    ids=["two-qubit channel", "correlated error", "chain", "herald"],
)
def test_noise_that_the_arrays_cannot_describe_is_refused(noise):
    with pytest.raises(NotImplementedError, match="line 3: .* use scalerqec.sampling"):
        extract_noise_model(f"R 0 1\nX_ERROR(0.1) 0\n{noise}\nM 0 1")


def test_the_law_of_the_reference_is_that_of_stim():
    """exact_law itself, against samples of Stim."""
    c = stim.Circuit(uniform((SMALL / "repetition3r3").read_text(encoding="utf-8"), 0.02))
    det, obs = c.compile_detector_sampler(seed=5).sample(SHOTS, separate_observables=True)
    assert_law(det, obs[:, 0], law(c))
