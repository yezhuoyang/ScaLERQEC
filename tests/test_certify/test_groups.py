"""The sum over all groups: the search against a list of all errors, and what Lean proves."""

import math
from dataclasses import replace

import numpy as np
import pytest
import stim

from scalerqec.certify import LeanError, Unsupported, error_rate
from scalerqec.certify import _groups as groups
from scalerqec.certify._decoders import blossom_graph
from scalerqec.certify._model import denominator, error_model, read_circuit

from .circuits import surface
from .test_syndromes import four


def torus(size=3, p=0.02):
    """The toric code against flips of its data qubits: two logical qubits, and no boundary."""

    def edge(across, x, y):
        return 2 * (x % size + size * (y % size)) + across

    sites = [(x, y) for y in range(size) for x in range(size)]
    checks = [
        [edge(0, x, y), edge(0, x - 1, y), edge(1, x, y), edge(1, x, y - 1)] for x, y in sites
    ]
    loops = [[edge(0, 0, y) for y in range(size)], [edge(1, x, 0) for x in range(size)]]
    n = 2 * size**2
    qubits = " ".join(map(str, range(n)))
    lines = [f"R {qubits}", f"X_ERROR({p}) {qubits}", f"M {qubits}"]
    for name, sets in ("DETECTOR", checks), ("OBSERVABLE_INCLUDE({})", loops):
        lines += [
            " ".join([name.format(k), *(f"rec[{q - n}]" for q in s)]) for k, s in enumerate(sets)
        ]
    return stim.Circuit("\n".join(lines))


def search(circuit, near=0):
    graph = blossom_graph(error_model(circuit)[0])
    return groups.search(graph, read_circuit(circuit), denominator(circuit), near)


def all_errors(circuit, p):
    """The least and the largest rate of a decoder that answers with a lightest correction, from all sets of flipped qubits."""
    model = error_model(circuit)[0]
    flips = [
        sum(1 << (t.val + (0 if t.is_logical_observable_id() else 2)) for t in e.targets_copy())
        for e in model.flattened()
        if e.type == "error"
    ]
    entry, size = np.zeros(1, int), np.zeros(1, int)
    for f in flips:
        entry, size = np.concatenate([entry, entry ^ f]), np.concatenate([size, size + 1])
    chance = np.zeros(4 << circuit.num_detectors)
    least = np.full(len(chance), 99)
    np.add.at(chance, entry, p**size * (1 - p) ** (len(flips) - size))
    np.minimum.at(least, entry, size)
    chance, least = chance.reshape(-1, 4), least.reshape(-1, 4)
    allowed = (least == least.min(1, keepdims=True)) & (least < 99)
    right = np.where(allowed, chance, 0).max(1), np.where(allowed, chance, 1).min(1)
    return 1 - right[0].sum(), 1 - np.where(allowed.any(1), right[1], 0).sum()


def test_all_errors_of_a_torus():
    p = 0.02
    circuit = torus(3, p)
    found, (low, high) = search(circuit), all_errors(circuit, p)
    assert len(found.detectors) == 8 and len(found.spare) == 1 and found.counts == (9, 2)
    assert float(found.lower) == pytest.approx(low, rel=1e-3) and found.lower <= low
    assert float(found.upper) == pytest.approx(high, rel=1e-3) and found.upper >= high


def test_equally_likely_corrections_give_the_rate_itself():
    """The code has distance 4. Two flipped qubits look like the other two, and one of both answers is right."""
    p, q = 0.01, 0.99
    rate = 4 * p**3 * q + p**4 + 3 * p**2 * q**2
    found = search(four(p))
    assert found.lower <= rate <= found.upper < found.lower * (1 + 1e-5)
    assert math.isclose(found.shared, 6 * p**2 * q**2, rel_tol=1e-9)


def test_a_tolerance_makes_the_interval_wider():
    circuit = torus()
    tight, wide = search(circuit), search(circuit, near=10**5)
    assert wide.lower < tight.lower < tight.upper < wide.upper


@pytest.mark.parametrize("circuit", [torus(5), surface(5, distance=5)])
def test_too_many(circuit):
    with pytest.raises(Unsupported, match="too many"):
        search(circuit)


def test_the_file_is_hexadecimal():
    circuit = torus()
    found = search(circuit)
    graph = blossom_graph(error_model(circuit)[0])
    first, count, *lines = groups.groups_text(found, graph).splitlines()
    assert first == "groups 1" and int(count, 16) == len(graph) == 18
    assert lines[18] == "9 2" and len(lines[19].split()) == 8 and len(lines[20].split()) == 1
    assert [int(x, 16) for x in lines[22].split()] == [found.low, found.high, found.unit, 0]


def test_lean_proves_both_ends_of_a_torus(library, tmp_path):
    circuit = torus()
    found = error_rate(circuit, "blossom", check=True, directory=tmp_path, tell=lambda m: None)
    lower, upper = found.lower, found.upper
    low, high = all_errors(circuit, 0.02)
    assert lower.value <= low < high <= upper.value < lower.value * 2
    assert lower.event == upper.event == "c = ⊥ ∨ x ⊕ c ≠ 0"
    assert "c[0] ≠ 0 ∨ " in found.about["x"]
    assert [s.rule for s in lower.steps] == ["program", "H-decoder", "kernel", "H-groups", "H-born"]
    assert [s.rule for s in upper.steps][3:] == ["H-groups", "H-minus", "H-born"]
    assert "There are 256 values of s" in lower.steps[2].because
    assert "C is lightest" in lower.steps[1].formula
    # a claim about all observables together
    more = error_rate(
        circuit, "blossom", check=True, directory=tmp_path, at_most="1/2", tell=lambda m: None
    )
    assert more.claim == "proved"


def test_lean_proves_the_rate_of_an_even_distance(library, tmp_path):
    found = error_rate(four(), "blossom", check=True, directory=tmp_path, tell=lambda m: None)
    lower, upper = found.lower, found.upper
    assert lower.decoders == upper.decoders == "blossom" and lower.event == upper.event
    assert lower.value <= 3 * 0.0099**2 + 4 * 0.01**3 * 0.99 + 0.01**4 <= upper.value
    assert upper.value < lower.value * (1 + 1e-5)
    assert "There are 8 values of s, and for 5 of them only one o" in lower.steps[2].because


def test_lean_refuses_a_smaller_interval(library, tmp_path, monkeypatch):
    exact = groups.search
    monkeypatch.setattr(
        groups, "search", lambda *args: replace(found := exact(*args), low=found.high + 1)
    )
    with pytest.raises(LeanError, match="groups"):
        groups.prove_groups(tmp_path, torus(), tell=lambda m: None)


def test_one_answer_for_each_syndrome_needs_no_groups(tmp_path):
    with pytest.raises(Unsupported, match="no better"):
        groups.prove_groups(tmp_path, surface(2), tell=lambda m: None)
