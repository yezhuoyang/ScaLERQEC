"""Where faults happen: every fault that is named must do to the circuit what its column of the
fault table says.
"""

import re
from itertools import product

import numpy as np
import pytest
import stim

from scalerqec import (
    EM3NoiseModel,
    NoiseModel,
    Program,
    SD6NoiseModel,
    SI1000NoiseModel,
    codes,
    diagnose,
)
from scalerqec.inputs import experiment
from scalerqec.places import Places, helper, used_qubits
from scalerqec.QEC.layout import draw, shelves, tiles
from tests.test_rare.small import repetition

HAND = """R 0 1 2
X_ERROR(0.01) 0 1 2
TICK
CX 0 1
DEPOLARIZE2(0.01) 0 1
TICK
CX 2 1
PAULI_CHANNEL_2(0.01,0,0,0.02,0,0,0,0.01,0,0,0,0,0,0,0) 2 1
E(0.01) X0 Z1 Y2
TICK
H 0
DEPOLARIZE1(0.01) 0
MR(0.03) 1
X_ERROR(0.01) 1
Y_ERROR[mine](0.01) 0
DEPOLARIZE1(0.01) 2
DETECTOR rec[-1]
TICK
H 0
MPP(0.01) Z0*Z2
DETECTOR rec[-1]
TICK
M(0.02) 0 1
DETECTOR rec[-1]
OBSERVABLE_INCLUDE(0) rec[-2]"""


def flipped(places, fault):
    """The detectors and observables that this fault flips, by Stim: the noise is taken away, and
    the fault itself is put at its place.
    """
    parts = [stim.Circuit(), stim.Circuit()]
    circuit = places.circuit
    for number, op in enumerate(circuit):
        parts[number > fault.line].append(op)
    op, here = circuit[fault.line], stim.Circuit()
    if not fault.pauli:
        text = str(op).split(" ", 1)[1].split()
        target = (
            "*".join(f"Z{q}" for q in fault.qubits) if op.name == "MPP" else str(fault.qubits[0])
        )
        text[text.index(target)] = "!" + target
        parts[0] = circuit[: fault.line].without_noise() + stim.Circuit(
            f"{op.name} {' '.join(text)}"
        )
    else:
        for q, letter in zip(fault.qubits, fault.pauli):
            here.append("I" if letter == "I" else letter, [q])
    whole = parts[0].without_noise() + here + parts[1].without_noise()
    fired = whole.compile_detector_sampler().sample(1, append_observables=True)[0]
    reference = circuit.without_noise().reference_detector_and_observable_signs(bit_packed=False)
    changed = whole.reference_detector_and_observable_signs(bit_packed=False)
    return np.flatnonzero(fired ^ np.concatenate(reference) ^ np.concatenate(changed)).tolist()


@pytest.mark.parametrize(
    "circuit",
    [
        stim.Circuit(HAND),
        repetition(3, 2, 0.01),
        SI1000NoiseModel(0.01).apply(codes.surface_code(2).memory(2, common_readout=True)),
    ],
    ids=["by hand", "repetition", "surface"],
)
def test_every_fault_does_what_its_column_says(circuit):
    e = experiment(circuit, decoder="bposd")
    places = Places(e)
    start = e.table.start.astype(int)
    for origin in range(len(places.rate)):
        column = places.column[origin]
        assert flipped(places, places.fault(origin)) == sorted(
            e.table.bits[start[column] : start[column + 1]].tolist()
        ), str(places.fault(origin))
    assert np.allclose(np.bincount(places.column, places.rate), e.rates)


def test_what_happens_by_hand():
    places = Places(experiment(stim.Circuit(HAND), decoder="bposd"))
    assert places.kinds == ["CX", "H", "idle", "idle during readout", "mine", "readout", "reset"]
    assert places.roles == ["data", "Z check", "data"]
    texts = {str(places.fault(i)) for i in range(len(places.rate))}
    assert "CX (round 0, step 1): XY on qubits 0, 1" in texts
    assert "readout (round 0, step 4): wrong outcome on qubits 0, 2" in texts
    assert "idle (round 0, step 2): XZY on qubits 0, 1, 2" in texts
    assert "mine (round 0, step 3): Y on qubit 0" in texts


def test_noise_of_waiting_is_not_noise_of_a_gate():
    """SI1000 hits a qubit that has a gate while others are read out or reset.

    Without the noise of the gates, nothing may be left of the kind CX.
    """
    circuit = codes.surface_code(3).memory(3)
    rates = {}
    for name, noise in (
        ("all", SI1000NoiseModel(0.002)),
        ("no gates", SI1000NoiseModel(0.002, p_2q=0)),
        ("no waiting", SI1000NoiseModel(0.002, p_resonator_idle=0)),
    ):
        places = Places(experiment(circuit, noise=noise))
        rates[name] = {
            kind: places.rate[places.kind == i].sum() for i, kind in enumerate(places.kinds)
        }
    assert "CX" not in rates["no gates"] and np.isclose(
        rates["all"]["CX"], rates["no waiting"]["CX"]
    )
    assert all(
        np.isclose(rate, rates["no gates"][kind])
        for kind, rate in rates["all"].items()
        if kind != "CX"
    )
    by_hand = (
        "R 0 1 2\nTICK\nH 1\nCX 0 2\nDEPOLARIZE1(0.01) 1\nX_ERROR(0.01) 0 2\nZ_ERROR(0.01) 0 2\nM "
        "3\nTICK\nM 0 1 2\nOBSERVABLE_INCLUDE(0) rec[-1]\nDETECTOR rec[-3]"
    )
    # two channels after a gate are both its noise
    assert Places(experiment(stim.Circuit(by_hand), decoder="bposd")).kinds == ["CX"]


def test_rounds_and_roles():
    for options in {}, {"common_readout": True}, {"common_readout": "two steps"}:
        places = Places(
            experiment(codes.surface_code(3).memory(4, **options), noise=SD6NoiseModel(0.001))
        )
        assert set(places.round.tolist()) == {0, 1, 2, 3}
        assert places.roles == ["data"] * 9 + ["X check"] * 4 + ["Z check"] * 4
        assert "idle during readout" in places.kinds
    generated = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=4)
    places = Places(experiment(generated, noise=SD6NoiseModel(0.001)))
    assert set(places.round.tolist()) == {0, 1, 2, 3}
    assert [places.roles.count(x) for x in ("data", "X check", "Z check", "check")] == [9, 4, 4, 0]
    assert places.positions[1].tolist() == generated.get_final_qubit_coordinates()[1]
    assert [d[0] for d in places.detectors] == [
        tuple(x) for x in generated.get_detector_coordinates().values()
    ]


def test_the_type_of_a_check_is_what_it_measures():
    """The order of the two qubits of a CZ gate says nothing about it, and neither do their names."""
    both = ("CZ 4 0\nTICK\nCZ 4 1", "CZ 0 4\nTICK\nCZ 1 4")
    frames = {"X check": "H 0 1", "Z check": "I 0 1", "check": "H 0"}
    for gates, (role, frame) in product(both, frames.items()):
        one = f"R 4\nTICK\nH 4\nTICK\n{frame}\nTICK\n{gates}\nTICK\n{frame}\nTICK\nH 4\nTICK\nM 4\nTICK\n"
        end = "M 0 1 4\nDETECTOR rec[-5] rec[-4]\nOBSERVABLE_INCLUDE(0) rec[-1] rec[-4]"
        circuit = stim.Circuit(f"RX 0 1\nTICK\n{one}{one}{end}")
        places = Places(experiment(circuit, noise=NoiseModel(0.001), decoder="bposd"))
        assert places.roles == ["data", "data", "unused", "unused", role]
    y = "RX 2\nTICK\nCY 2 0\nTICK\nMX 2\nCY rec[-1] 0\nTICK\n"
    circuit = stim.Circuit(f"R 0\nTICK\n{y}{y}M 0\nOBSERVABLE_INCLUDE(0) rec[-2] rec[-3]")
    places = Places(experiment(circuit, noise=NoiseModel(0.001), decoder="bposd"))
    assert places.roles == ["data", "unused", "check"]


def test_a_report_of_an_error_is_no_readout():
    """The qubit that it is about stays a data qubit, and the noise has a name of its own."""
    text = str(repetition(3, 3, 0.01)).replace("TICK", "HERALDED_ERASE(0.02) 0 2\nTICK", 1)
    places = Places(experiment(stim.Circuit(text), decoder="bposd"))
    plain = Places(experiment(repetition(3, 3, 0.01), decoder="bposd"))
    assert places.roles == plain.roles and "data" in places.roles
    assert set(places.kinds) == {*plain.kinds, "erasure"}
    (kind,) = (i for i, name in enumerate(places.kinds) if name == "erasure")
    assert set(places.qubits[places.kind == kind].indices.tolist()) == {0, 2}


def test_origins_are_drawn_by_their_rates():
    places = Places(experiment(repetition(3, 3, 0.01)))
    column = int(np.argmax(np.bincount(places.column)))
    mine = np.flatnonzero(places.column == column)
    drawn = places.origin(np.full(200_000, column), np.random.default_rng(5))
    assert set(drawn.tolist()) == set(mine.tolist())
    share = np.array([(drawn == i).mean() for i in mine])
    assert np.abs(share - places.rate[mine] / places.rate[mine].sum()).max() < 0.006
    every = places.origin(np.arange(places.columns), np.random.default_rng(1))
    assert (places.column[every] == np.arange(places.columns)).all()


@pytest.mark.parametrize(
    "noise, rates",
    [
        ("PAULI_CHANNEL_1(0.01,0.03,0)", {"X": 1, "Y": 3}),
        ("PAULI_CHANNEL_1(0.05,0.25,0.65)", {"X": 1, "Y": 5}),
        # an error is likelier than none here, and then the rare event is that there is none
        ("DEPOLARIZE1(0.9)", {"I": 1}),
        # a coin is no fault
        ("PAULI_CHANNEL_1(0.1,0.4,0)", {}),
        ("X_ERROR(0.5)", {}),
        ("DEPOLARIZE1(0.75)", {}),
    ],
)
def test_outcomes_with_one_effect_share_its_rate(noise, rates):
    """The table of the engine takes them together, and then the channel can be a plain flip."""
    text = f"R 0\nTICK\n{noise} 0\nTICK\nX_ERROR(0.001) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    places = Places(experiment(text))
    here = np.flatnonzero(places.tick == 1)
    assert [places.fault(i).pauli for i in here] == [*rates]
    assert np.allclose(
        places.rate[here] * sum(rates.values()),
        places.rate[here].sum() * np.array([*rates.values()]),
    )
    if rates:
        assert diagnose(text, seconds=1).answer.ler > 0.01


def test_a_chain_that_is_no_chain():
    """Pauli errors of an erasure, one after the other: together they are independent errors."""
    chain = "\nELSE_CORRELATED_ERROR".join(
        f"({0.01 / (1 - 0.01 * i)}) {p}1" for i, p in enumerate("XYZ")
    )
    text = f"R 0 1\nH 0\nCX 0 1\nE{chain}\nCX 0 1\nH 0\nM(0.001) 0 1\nOBSERVABLE_INCLUDE(1) rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    e = experiment(text)
    places = Places(e)
    assert not e.table.group.any()
    assert [places.fault(i).pauli for i in range(3)] == ["X", "Y", "Z"]
    assert np.allclose(places.rate[:3], places.rate[0]) and len(places.rate) == 5
    assert diagnose(text, seconds=1).answer.ler > 0


def test_shares_add_up():
    places = Places(experiment(codes.surface_code(3).memory(2), noise=SD6NoiseModel(0.001)))
    for share in (
        places.share(places.kind, len(places.kinds)),
        places.by_qubit,
        places.by_cell(places.round, 2),
    ):
        assert np.allclose(share.sum(axis=1), 1)
    assert np.allclose(
        places.by_cell(places.round, 2).toarray().reshape(-1, places.number, 2).sum(axis=2),
        places.by_qubit.toarray(),
    )


def test_an_error_model_has_detectors_instead_of_qubits():
    circuit = repetition(3, 2, 0.01)
    text = re.sub(
        r"error\(", "error[mine](", str(circuit.detector_error_model().flattened()), count=1
    )
    places = Places(experiment(stim.DetectorErrorModel(text)))
    assert places.model and "mine" in places.kinds and "noise on 2 detectors" in places.kinds
    assert places.roles == ["detector"] * circuit.num_detectors + ["observable"]
    assert {str(places.fault(i))[:9] for i in range(len(places.rate))} == {"error on "}
    assert any("L0" in str(places.fault(i)) for i in range(len(places.rate)))
    assert places.positions[1].tolist() == circuit.get_detector_coordinates()[1][:2]
    # the observable is below all detectors
    assert places.positions[-1, 1] > places.positions[:-1, 1].max()


def test_detectors_of_different_times_do_not_hide_each_other():
    """Those with the same x and y are in different parts of the drawing."""
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=4, before_measure_flip_probability=0.01
    )
    places = Places(experiment(circuit.detector_error_model()))
    where = [tuple(x) for x in places.positions.tolist()]
    assert len(set(where)) == len(where) == circuit.num_detectors + 1
    assert [name for name, _ in places.layers] == [f"(x, y, {t})" for t in range(5)]
    assert sorted(q for _, some in places.layers for q in some) == [*range(circuit.num_detectors)]
    given = circuit.get_detector_coordinates()
    for _, some in places.layers:  # a part is the plane as it is, only moved
        moved = np.array([where[q] for q in some]) - [given[q][:2] for q in some]
        assert np.ptp(moved, axis=0).max() < 1e-9
    assert Places(experiment(repetition(3, 2, 0.01))).layers == []


def test_the_helper_of_a_noise_model_is_no_qubit():
    """EM3 writes wrong outcomes of pairs as errors on one more qubit.

    They belong to the two qubits of the pair.
    """
    ideal = codes.planar_honeycomb_code(4, 6).memory(steps=12)
    places = Places(experiment(ideal, noise=EM3NoiseModel(0.001)))
    assert helper(places.circuit) == 24 and helper(ideal) is None
    assert used_qubits(places.circuit) == used_qubits(ideal) == 24
    assert places.roles == ["data"] * 24 + ["unused"] and places.kinds == ["readout", "reset"]
    assert places.by_qubit.toarray()[:, 24].max() == 0
    assert np.allclose(places.by_qubit.sum(axis=1), 1)
    assert set(places.steps[1:]) == {"readout"} and len(places.links) == 28
    assert places.links == places.pairs[0] and len(places.pairs[1]) == len(places.rate)
    for origin in range(0, len(places.rate), 7):
        fault, op = places.fault(origin), places.circuit[int(places.line[origin])]
        if op.name != "E":
            continue
        letters = {q: x for q, x in zip(fault.qubits, fault.pauli) if x != "I"}
        if "wrong outcome" in fault.text:
            letters[24] = "X"
        assert letters == {t.value: t.pauli_type for t in op.targets_copy()}
        assert fault.kind == "readout" and (len(fault.qubits) == 1 or fault.qubits in places.links)


def test_a_qubit_that_only_looks_like_a_helper():
    """The last qubit can be a data qubit that is prepared and then measured with others."""
    for noise in "X_ERROR(0.01) 2", "E(0.01) Z2", "E(0.01) X2\nM 2", "E(0.01) X2\nH 2":
        circuit = stim.Circuit(f"R 0 1\nR 2\n{noise}\nMPP Z2*Z0*Z1\nOBSERVABLE_INCLUDE(0) rec[-1]")
        assert helper(circuit) is None and used_qubits(circuit) == 3
    joined = stim.Circuit(
        "R 0 1\nR 2\nE(0.01) X2\nMPP Z2*Z0*Z1\nTICK\nM 0\nDETECTOR rec[-2]\n"
        "OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]"
    )
    places = Places(experiment(joined))
    assert helper(joined) == 2 and places.roles == ["data", "data", "unused"]
    assert str(places.fault(0)) == "readout (round 0, step 0): wrong outcome on qubits 0, 1"
    assert places.steps == ["reset and readout", "readout"]


def test_only_qubits_that_are_used_count():
    for name, number in ("steane", 47), ("knill", 53), ("standard", 13):
        assert used_qubits(codes.color_code(3).memory(3, scheme=name)) == number
    generated = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=4)
    assert generated.num_qubits == 26 and used_qubits(generated) == 17
    noise = "M 1\nX_ERROR(0.1) 5\nCX rec[-1] 3 sweep[7] 3\nDETECTOR rec[-1]\nMPP X6*Z8"
    assert used_qubits(stim.Circuit(noise)) == 4


def closest(positions, checks):
    """The distances of every check to its qubits."""
    n = checks.shape[1]
    return [
        np.linalg.norm(positions[:n][row > 0] - at, axis=1)
        for row, at in zip(checks, positions[n:])
    ]


@pytest.mark.parametrize(
    "code, far",
    [
        (codes.surface_code(4, 3), 0.5**0.5),
        (codes.stability_patch(4), 0.5**0.5),
        (codes.planar_code(4, 3), 1.0),
        (codes.color_code(5), 1.25),
    ],
)
def test_codes_know_where_their_qubits_are(code, far):
    assert code.positions.shape == (code.n + len(code.hx) + len(code.hz), 2)
    assert max(x.max() for x in closest(code.positions, np.vstack([code.hx, code.hz]))) < far + 1e-9
    assert len({tuple(x) for x in code.positions.round(6).tolist()}) == len(code.positions)
    circuit = code.memory(2) if code.k else code.stability(2)
    assert np.allclose(
        [circuit.get_final_qubit_coordinates()[q] for q in range(len(code.positions))],
        code.positions,
        atol=1e-3,
    )


def test_product_codes_are_drawn_without_overlap():
    for code in (
        codes.bicycle_code("[[72,12,6]]"),
        codes.toric_code(4),
        codes.quasi_cyclic_code("[[544,80,12]]"),
        codes.hypergraph_product(np.ones((3, 4), int), np.ones((2, 5), int)),
    ):
        assert len(code.positions) == code.n + len(code.hx) + len(code.hz)
        assert len({tuple(x) for x in code.positions.tolist()}) == len(code.positions)
    assert tiles(np.zeros((1, 2)), (1, 2), (1, 2)).tolist() == [
        [0, 0],
        [2, 0],
        [0, 2],
        [2, 2],
        [1, 1],
        [0, 1],
        [2, 1],
        [1, 0],
        [1, 2],
    ]


def test_positions_must_fit():
    code = codes.surface_code(3)
    for wrong in np.zeros((3, 2)), np.zeros(17), np.zeros((17, 3)):
        with pytest.raises(ValueError, match="positions must have a row"):
            code.memory(2, positions=wrong)
    assert "QUBIT_COORDS" not in str(code.memory(2, positions=None))


def test_drawing_a_grid():
    """A grid that is only known by its links is drawn as a grid: neighbours are the closest pairs."""
    size = 6
    number = np.arange(size * size).reshape(size, size)
    links = np.concatenate(
        [
            np.stack([number[1:].ravel(), number[:-1].ravel()], 1),
            np.stack([number[:, 1:].ravel(), number[:, :-1].ravel()], 1),
        ]
    )
    where = draw(size * size + 3, links, [*range(size * size), size * size + 1])
    length = np.linalg.norm(where[links[:, 0]] - where[links[:, 1]], axis=1)
    apart = np.linalg.norm(where[:36, None] - where[None, :36], axis=2)
    assert 0.6 < length.min() and length.max() < 1.6 and apart[~np.eye(36, dtype=bool)].min() > 0.6
    assert where[37, 0] > where[:36, 0].max() + 1  # another part is beside it


def test_no_vertex_of_a_drawing_hides_another():
    """The X and the Z check of a face of a color code are at the same distance from everything."""
    code = codes.color_code(7)
    links = np.argwhere(np.concatenate([code.hx, code.hz])) + (code.n, 0)
    where = draw(code.n + len(code.hx) + len(code.hz), links, [*range(code.n + 2 * len(code.hx))])
    apart = np.linalg.norm(where[:, None] - where[None], axis=2)
    assert apart[~np.eye(len(where), dtype=bool)].min() > 0.4
    assert np.linalg.norm(where[links[:, 0]] - where[links[:, 1]], axis=1).max() < 2


def test_drawing_large_graphs_is_fast():
    n = 4000
    where = draw(n, np.stack([np.arange(n - 1), np.arange(1, n)], 1), [*range(n)])
    assert np.ptp(where[:, 0]) > 0.9 * n


def test_shelves_do_not_overlap():
    sizes = [(3.0, 2.0), (1.0, 5.0), (4.0, 4.0), (2.0, 2.0), (6.0, 1.0)]
    boxes = [(x, y, x + w, y + h) for (x, y), (w, h) in zip(shelves(sizes), sizes)]
    assert all(
        a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]
        for i, a in enumerate(boxes)
        for b in boxes[:i]
    )
    assert shelves([]) == []


def test_a_program_names_its_parts():
    p, code = Program(), codes.surface_code(3)
    a, b = p.block(code, "0", "a"), p.block(code, "+", "b")
    p.surgery("ZZ", a, b, rounds=2)
    p.measure(b, "X")
    p.block(code, "0", "b")
    assert list(p.parts) == ["a", "b", "surgery ZZ of a, b", "b (2)"]
    p.idle(1)
    circuit = p.circuit()
    assert sorted(q for some in p.parts.values() for q in some) == list(range(circuit.num_qubits))
    where = circuit.get_final_qubit_coordinates()
    assert len({tuple(x) for x in where.values()}) == circuit.num_qubits
    assert np.allclose(
        np.subtract(where[a.qubits[4]], where[a.qubits[0]]), code.positions[4] - code.positions[0]
    )
