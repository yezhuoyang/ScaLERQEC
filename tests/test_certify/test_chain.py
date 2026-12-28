"""The search for chains, with other noise and at larger distances."""

import numpy as np
import pytest
import stim

from scalerqec.certify import Unsupported, certificate, certify, lean
from scalerqec.certify.chain import edge_prices, find_strip, search, thresholds
from scalerqec.certify.model import error_model, matching_graph, read_circuit

from .test_certify import distribution, matching_answers, rate, strip_of, surface, uneven


def memory(distance, rounds, basis="z", **noise):
    return stim.Circuit.generated(
        f"surface_code:rotated_memory_{basis}", distance=distance, rounds=rounds, **noise
    )


def capacity(distance, p):
    """Depolarized data qubits and one round of perfect measurements."""
    return memory(distance, 1, before_round_data_depolarization=p)


def phenomenological(distance, p):
    """Depolarized data qubits before each round, and wrong results."""
    return memory(
        distance, distance, before_round_data_depolarization=p, before_measure_flip_probability=p
    )


def biased(distance, p, bias=10):
    """After each gate a Pauli error, ``bias`` times as often made of Z and the identity as not. Z
    attacks this memory.
    """
    often, rare = p * bias / (bias + 1), p / (bias + 1)
    pairs = [a + b for a in "IXYZ" for b in "IXYZ"][1:]
    out = stim.Circuit()
    for ins in memory(distance, distance, "x").flattened():
        if ins.name in ("M", "MX", "MR"):
            out.append("Z_ERROR" if ins.name == "MX" else "X_ERROR", ins.targets_copy(), p)
        out.append(ins)
        if ins.name == "H":
            out.append("PAULI_CHANNEL_1", ins.targets_copy(), [rare / 2, rare / 2, often])
        elif ins.name == "CX":
            rates = [often / 3 if set(name) <= {"I", "Z"} else rare / 12 for name in pairs]
            out.append("PAULI_CHANNEL_2", ins.targets_copy(), rates)
    return out


def correlated(p):
    """Before each round, two data qubits in opposite corners are flipped together."""
    out = stim.Circuit()
    for ins in surface(2, p).flattened():
        if ins.name == "DEPOLARIZE1" and len(ins.targets_copy()) == 9:
            out.append("E", [stim.target_x(1), stim.target_x(19)], p)
        out.append(ins)
    return out


def bound(circuit, **options):
    strip = strip_of(circuit)
    return search(strip, edge_prices(strip, read_circuit(circuit)), **options)


NOISE = {
    "capacity": capacity(3, 1e-2),
    "phenomenological": phenomenological(3, 3e-3),
    "biased": biased(3, 1e-3),
    "each its own": uneven(surface(3, 3e-3), 2, (0.1, 0.4, 0.8)),
}


@pytest.mark.parametrize("name", NOISE)
def test_other_noise(name):
    circuit = NOISE[name]
    look = strip_of(circuit).detectors
    true = rate(circuit, look, matching_answers(circuit, look))
    table = bound(circuit)
    assert true < table.bound < 1.3 * true
    assert thresholds(table).faults == 2


def test_the_least_rate_is_below():
    """No decoder at all beats the bound by much: the bound is not only about a bad decoder."""
    circuit = NOISE["biased"]
    least = distribution(circuit, strip_of(circuit).detectors).min(1).sum()
    assert least < bound(circuit).bound < 1.5 * least


def test_a_fault_on_two_edges():
    circuit = correlated(1e-3)
    model, _ = error_model(circuit)
    strip = find_strip(matching_graph(model))
    with pytest.raises(Unsupported, match="does not flip a single edge"):
        edge_prices(strip, read_circuit(circuit))


def test_radius():
    """With a small neighbourhood, a run that is cut can earn too much. Then the bound is larger,
    but it stays a bound.
    """
    circuit = surface(5, 2e-3, 5)
    small, default, everything = (
        bound(circuit, resolution=60, radius=r).bound for r in (2, 3, 100)
    )
    assert small > default > 0.999 * everything
    assert default < 1.01 * everything and small < 1.1 * everything


@pytest.mark.parametrize("distance, value, faults", [(9, 1.2623e-6, 5), (25, 3.013e-14, 11)])
def test_large_distances(distance, value, faults):
    """The scale of the potential does not fit into 64 bits here."""
    table = bound(capacity(distance, 1e-2))
    assert abs(table.bound / value - 1) < 0.02
    assert thresholds(table).faults == faults


def test_the_bound_falls_with_the_distance():
    found = [bound(surface(d, 2e-3, d)).bound for d in (3, 5, 7)]
    assert found[0] > found[1] > found[2] > 0


@pytest.mark.usefixtures("library")
@pytest.mark.parametrize("name", ["phenomenological", "biased"])
def test_other_noise_in_lean(name, tmp_path):
    circuit = NOISE[name]
    out = certify(circuit, route="chain", directory=tmp_path, seed=1)
    look = strip_of(circuit).detectors
    assert rate(circuit, look, matching_answers(circuit, look)) < out.bound
    assert np.isclose(float(out.bound), bound(circuit).bound, rtol=1e-4)
    assert out.faults == 2 and out.axioms == sorted(lean.AXIOMS)


@pytest.mark.usefixtures("library")
def test_a_large_certificate_in_parts(tmp_path, monkeypatch):
    """With little memory for one Lean process, a certificate is checked by a chain of files, with
    the same result.
    """
    circuit = surface(5, 2e-3, 5)
    whole = certify(circuit, route="chain", directory=tmp_path / "whole", seed=1, shots=0)
    monkeypatch.setattr(certificate, "PART_MEGABYTES", 20)
    parts = certify(circuit, route="chain", directory=tmp_path / "parts", seed=1, shots=0)
    assert not (tmp_path / "whole" / "ProofPart1.lean").exists()
    assert (tmp_path / "parts" / "ProofPart2.lean").exists()
    assert "import ProofPart" in (tmp_path / "parts" / "Proof.lean").read_text()
    # the statement is written from the first part that defines the circuit and the graph
    assert "show_statement" in (tmp_path / "parts" / "ProofStatement.lean").read_text()
    assert "show_statement" not in (tmp_path / "parts" / "Proof.lean").read_text()
    assert parts.bound == whole.bound and parts.faults == whole.faults == 3
    assert parts.axioms == whole.axioms == sorted(lean.AXIOMS)
    assert (tmp_path / "parts" / "statement.txt").read_bytes() == (
        tmp_path / "whole" / "statement.txt"
    ).read_bytes()
