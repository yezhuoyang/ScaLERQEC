"""The parameters of the codes in :mod:`scalerqec.certify.families`: qubits, logical qubits, and the
distance from two searches that have nothing in common (integer programming, and the search of the
cluster route).
"""

from __future__ import annotations

import collections

import numpy as np
import pytest
import stim

from scalerqec.certify import cluster, codes, families

PARAMETERS = {
    "toric": lambda d: (2 * d * d, 2),
    "planar": lambda d: (d * d + (d - 1) ** 2, 1),
    "rotated": lambda d: (d * d, 1),
    "color666": lambda d: ((3 * d * d + 1) // 4, 1),
    "color488": lambda d: ((d * d + 2 * d - 1) // 2, 1),
}
SIZES = {
    "toric": (2, 3, 4, 5, 6),
    "planar": (2, 3, 4, 5),
    "rotated": (3, 4, 5, 7),
    "color666": (3, 5, 7),
    "color488": (3, 5, 7, 9),
}
CASES = [(name, d) for name, sizes in SIZES.items() for d in sizes]


@pytest.mark.parametrize("name,d", CASES)
def test_parameters(name: str, d: int) -> None:
    code, place = families.FAMILIES[name](d)
    n, k = PARAMETERS[name](d)
    assert code.HX.shape[1] == code.HZ.shape[1] == n
    assert families.logical_qubits(code) == k == len(code.logicals)
    assert len(place) == len(code.HZ) and len(set(place)) == len(place)
    # the logical operators commute with the checks of type X
    assert not (code.HX.astype(int) @ code.logicals.T % 2).any()
    # and are no products of checks
    assert families.rank(np.vstack([code.HZ, code.logicals])) == families.rank(code.HZ) + k
    assert families.distance_of(code) == d


@pytest.mark.parametrize("name,d", [(name, d) for name, d in CASES if d <= 5])
def test_distance_by_the_search(name: str, d: int) -> None:
    """The search of the cluster route finds no logical operator with fewer than ``d`` marks, and
    some with ``d``.
    """
    graph = cluster.cluster_graph(families.memory(name, d, "capacity", 0.01))
    forest = cluster.search(graph, cluster.symmetries(graph, seconds=1.0), d)
    assert forest is not None and forest.distance == d


def test_faces() -> None:
    for d in (3, 5, 7, 9):
        code, _ = families.color488(d)
        assert set(code.HZ.sum(1).tolist()) <= {4, 8} and (code.HX == code.HZ).all()
        assert code.HZ.sum(0).max() == 3
        code, _ = families.color666(d)
        assert set(code.HZ.sum(1).tolist()) <= {4, 6} and (code.HX == code.HZ).all()
    code, _ = families.toric(5)
    assert (
        set(code.HZ.sum(1).tolist()) == {4}
        and set(code.HZ.sum(0).tolist()) == {2}
        and set(code.HX.sum(0).tolist()) == {2}
    )


@pytest.mark.parametrize("d", [3, 5, 7])
def test_color666_is_stims_layout(d: int) -> None:
    """The faces are those of Stim's ``color_code:memory_xyz``: the same qubits for each measured
    qubit.
    """
    circuit = stim.Circuit.generated("color_code:memory_xyz", distance=d, rounds=2)
    used: dict[int, set[int]] = collections.defaultdict(set)
    for ins in circuit.flattened():
        if ins.name == "CX":
            targets = [t.value for t in ins.targets_copy()]
            for data, helper in zip(targets[::2], targets[1::2]):
                used[helper].add(data)
    where = circuit.get_final_qubit_coordinates()
    data = sorted(q for q in where if q not in used)
    number = {q: k for k, q in enumerate(data)}
    code, place = families.color666(d)
    assert len(data) == code.HZ.shape[1]
    theirs = {
        (int(2 * where[h][0]), int(where[h][1])): frozenset(number[q] for q in qubits)
        for h, qubits in used.items()
    }
    ours = {p: frozenset(np.flatnonzero(row).tolist()) for p, row in zip(place, code.HZ)}
    assert theirs == ours


@pytest.mark.parametrize("d", [3, 5, 7])
def test_rotated_is_stims_layout(d: int) -> None:
    """The same code as Stim's ``surface_code:rotated_memory_z``, up to the numbers of the qubits:
    the same distance, and the checks of type Z have the same sizes.
    """
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=1)
    sizes = sorted(
        len(ins.targets_copy()) - 1
        for ins in circuit.flattened()[-circuit.num_detectors - 1 :]
        if ins.name == "DETECTOR"
    )
    code, _ = families.rotated(d)
    assert sorted(code.HZ.sum(1).tolist()) == sizes[-len(code.HZ) :]


def test_circuits() -> None:
    """The circuits have the detectors of the checks of type Z, their faults flip few detectors, and
    without noise nothing is flipped.
    """
    for name, d, most in (
        ("toric", 4, 2),
        ("planar", 3, 2),
        ("rotated", 3, 2),
        ("color666", 5, 3),
        ("color488", 5, 3),
    ):
        code, _ = families.FAMILIES[name](d)
        for kind, layers in (("capacity", 1), ("phenomenological", d + 1)):
            circuit = families.memory(name, d, kind, 0.01)
            assert circuit.num_detectors == layers * len(
                code.HZ
            ) and circuit.num_observables == len(code.logicals)
            graph = cluster.cluster_graph(circuit)
            assert max(map(len, graph.edges)) == most
            events, flips = (
                circuit.without_noise()
                .compile_detector_sampler(seed=1)
                .sample(20, separate_observables=True)
            )
            assert not events.any() and not flips.any()


@pytest.mark.parametrize("size", [3, 4])
def test_toric_circuit(size: int) -> None:
    circuit = families.toric_circuit(size, 3, 0.001)
    assert circuit.num_detectors == 4 * size * size and circuit.num_observables == 2
    # Stim refuses a circuit whose detectors are random without noise
    circuit.detector_error_model()
    graph = cluster.cluster_graph(circuit)
    assert max(map(len, graph.edges)) == 2
    # no boundary: every fault flips exactly two detectors
    assert min(map(len, graph.edges)) == 2
    # the least number of faults that flip an observable and no detector is the distance
    assert len(circuit.shortest_graphlike_error()) == size
    events, flips = (
        circuit.without_noise()
        .compile_detector_sampler(seed=1)
        .sample(20, separate_observables=True)
    )
    assert not events.any() and not flips.any()


def test_names() -> None:
    with pytest.raises(ValueError):
        families.color666(4)
    with pytest.raises(ValueError):
        families.color488(6)
    with pytest.raises(ValueError):
        families.memory("toric", 3, "circuit", 0.01)
    assert isinstance(families.memory("toric", 3, "capacity", 0.01), stim.Circuit)
    assert codes.capacity(*families.toric(3)[0], 0.01).num_detectors == 9


def test_xzzx() -> None:
    """With depolarizing noise the circuit is the one of the rotated code with bit flips of
    probability 2 p / 3.
    """
    same = families.xzzx_memory(5, 0.03, 0.5)
    plain = families.memory("rotated", 5, "capacity", 0.02)
    assert str(same.detector_error_model()) == str(plain.detector_error_model())
    biased = cluster.cluster_graph(families.xzzx_memory(5, 0.011, 10, 2))
    assert {round(float(x), 9) for x in biased.prices} >= {0.001, 0.0105, 0.011}
    assert families.xzzx_memory(3, 0.01, 10, 3).num_detectors == 4 * 4
