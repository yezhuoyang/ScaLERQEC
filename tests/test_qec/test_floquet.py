"""Codes made of parity measurements: the detectors and logical operators that MeasurementCode finds
are correct, complete, independent and good for matching. The judge is Stim, which knows nothing of
the method.
"""

import random
import re

import pytest
import stim

from scalerqec import EM3NoiseModel, SD6NoiseModel, codes, logical_error_rate
from scalerqec.QEC.floquet import _direct, _History


def parities(circuit):
    """The number of independent certain sums of outcomes (from Stim), the rank of the sums that the
    circuit declares as detectors and observables, and their number.
    """
    certain = [
        f for f in circuit.flow_generators() if not any(f.input_copy()) and not any(f.output_copy())
    ]
    declared, done = [], 0
    for op in circuit.flattened():
        if op.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            declared.append(sum(1 << (done + t.value) for t in op.targets_copy()))
        else:
            done += stim.Circuit(str(op)).num_measurements
    pivots = {}
    for v in declared:
        while v and v.bit_length() in pivots:
            v ^= pivots[v.bit_length()]
        if v:
            pivots[v.bit_length()] = v
    return len(certain), len(pivots), len(declared)


def distance(circuit, noise=None):
    noisy = (noise or EM3NoiseModel(0.001)).apply(circuit)
    noisy.detector_error_model(decompose_errors=True)  # fails if some fault is no sum of edges
    return len(noisy.shortest_graphlike_error())


def code_distance(circuit):
    """The distance if every fault hits one qubit or one outcome.

    A noisy measurement of a pair can hit both qubits at once.
    """
    everyone = " ".join(map(str, range(circuit.num_qubits)))
    text = (
        str(circuit.flattened())
        .replace("MPP ", "MPP(0.001) ")
        .replace("TICK", f"DEPOLARIZE1(0.001) {everyone}")
    )
    return len(stim.Circuit(text).shortest_graphlike_error())


TORUS = codes.honeycomb_code(4, 6)
PATCH = codes.planar_honeycomb_code(6, 9)


def bacon_shor(rows, columns):
    """XX on neighbours in a column, ZZ on neighbours in a row.

    The stabilizers are products over two rows or columns.
    """
    q = {(r, c): r * columns + c for r in range(rows) for c in range(columns)}
    layers = [
        [f"X{q[r, c]}*X{q[r + 1, c]}" for r in range(s, rows - 1, 2) for c in range(columns)]
        for s in (0, 1)
    ]
    layers += [
        [f"Z{q[r, c]}*Z{q[r, c + 1]}" for c in range(s, columns - 1, 2) for r in range(rows)]
        for s in (0, 1)
    ]
    cells = [[q[x, c] for x in (r, r + 1) for c in range(columns)] for r in range(rows - 1)]
    cells += [[q[r, x] for x in (c, c + 1) for r in range(rows)] for c in range(columns - 1)]
    return codes.MeasurementCode([x for x in layers if x], cells)


# ------------------------------------------------------------------ the honeycomb code


@pytest.mark.parametrize("steps", [3, 4, 5, 6, 7, 12, 13, 14])
def test_torus_every_length(steps):
    circuit = TORUS.memory(steps)
    circuit.detector_error_model()  # fails if a detector is random
    certain, rank, declared = parities(circuit)
    assert circuit.num_observables == 2 and distance(circuit) == 2
    # The product of all faces is the identity. This is the only thing that the detectors leave out
    # or have twice.
    assert rank == certain - 1 and declared == certain


@pytest.mark.parametrize("steps", [3, 4, 5, 6, 7, 8, 12, 14])
def test_patch_every_length(steps):
    circuit = PATCH.memory(steps)
    certain, rank, declared = parities(circuit)
    assert circuit.num_observables == 1
    assert certain == rank == declared  # all that is certain, and nothing twice
    assert distance(circuit) == 3


@pytest.mark.parametrize("steps", [1, 2])
def test_too_short(steps):
    """After two layers, a state of all qubits in one basis has told nothing about the logical
    qubits that the last measurement of the same kind could compare.
    """
    for code in TORUS, PATCH:
        with pytest.raises(ValueError, match="choose another basis"):
            code.memory(steps)


@pytest.mark.parametrize(
    "code, k, d, faces",
    [
        (TORUS, 2, 2, 12),
        (codes.honeycomb_code(8, 12), 2, 4, 48),
        (codes.planar_honeycomb_code(4, 6), 1, 2, 5),
        (PATCH, 1, 3, 16),
    ],
)
def test_parameters(code, k, d, faces):
    assert (code.k, len(code.stabilizers)) == (k, faces)
    circuit = code.memory(12)
    assert circuit.num_observables == k and distance(circuit) == d
    assert circuit.num_qubits == code.n


def test_larger_patch():
    code = codes.planar_honeycomb_code(10, 15)
    assert (code.n, code.k) == (150, 1)
    assert distance(code.memory(12)) == 5


def test_size_of_the_published_circuits():
    """The circuits of arXiv:2202.11845 (its data on Zenodo) with w=6, h=9 and 10 rounds: 984
    outcomes, 285 and 277 detectors, 3756 and 3856 different faults.
    """
    noise = EM3NoiseModel(0.001, p_reset=0.0005, p_meas=0.0005)
    for basis, detectors, faults in ("Y", 285, 3756), ("X", 277, 3856):
        circuit = PATCH.memory(30, basis, final=basis)
        assert (circuit.num_measurements, circuit.num_detectors) == (984, detectors)
        model = noise.apply(circuit).detector_error_model()
        found = set()
        for e in model.flattened():
            if e.type == "error":
                found.add(
                    frozenset(str(t) for t in e.targets_copy() if t.is_relative_detector_id())
                )
        assert len(found) == faults


def test_stabilizers_commute_with_everything():
    for code in TORUS, PATCH, bacon_shor(3, 3):
        n = max(code.qubits) + 1
        text = [stim.PauliString(s) for s in code.stabilizers]
        full = [stim.PauliString(n) * s for s in text]
        measured = [
            stim.PauliString(n) * stim.PauliString("*".join(f"{x}{q}" for q, x in m))
            for layer in code.layers
            for m in layer
        ]
        assert all(s.commutes(m) for s in full for m in measured)


def test_long_experiments_are_copies():
    """After some periods the detectors are not searched but copied.

    A search of everything finds the same ones.
    """
    for code, steps in (TORUS, 21), (PATCH, 37):
        quick = _History(code, steps, code._bases(None, -1), code._bases(None, steps - 1))
        slow = _History(code, steps, code._bases(None, -1), code._bases(None, steps - 1))
        slow.period = 10**9  # never copies
        slow.near = quick.near
        for cell in code.cells:
            a, b = quick.follow(cell, steps + 1), slow.follow(cell, steps + 1)
            assert sorted(a[0], key=str) == sorted(b[0], key=str) and a[1] == b[1]


def test_logical_operators_are_logical():
    """Two observables of a torus are independent and no product of detectors: rank counts them."""
    circuit = TORUS.memory(9)
    detectors_only = stim.Circuit(
        "\n".join(x for x in str(circuit).splitlines() if not x.startswith("OBSERVABLE"))
    )
    assert parities(circuit)[1] == parities(detectors_only)[1] + 2


def test_ancilla_readout():
    circuit = TORUS.memory(6, extraction="ancilla")
    assert circuit.num_qubits == 24 + 12 and "MPP" not in str(circuit)
    assert circuit.num_detectors == TORUS.memory(6).num_detectors
    assert len(SD6NoiseModel(0.001).apply(circuit).shortest_graphlike_error()) >= 2


def test_own_readout():
    seen = []

    def measure(t, layer):
        seen.append((t, len(layer)))
        return _direct(0)(t, layer)

    assert TORUS.memory(4, extraction=measure) == TORUS.memory(4)
    assert seen == [(0, 12), (1, 12), (2, 12), (3, 12)]


def test_bases():
    """X and Z states on a torus work too, with their own bases at the end; a dictionary is the same
    as a letter.
    """
    for basis in "XYZ":
        circuit = TORUS.memory(6, basis)
        assert (
            circuit.num_observables == 2
            and str(circuit).count(f"\nR{basis if basis != 'Z' else ''} ") == 1
        )
        assert circuit == TORUS.memory(6, dict.fromkeys(TORUS.qubits, basis))


def test_wrong_basis_says_what_works():
    with pytest.raises(ValueError, match='no logical operator .* final="Y" works'):
        PATCH.memory(30, "Z", final="Z")
    assert PATCH.memory(30, "Z") == PATCH.memory(30, "Z", final="Y")
    code = codes.MeasurementCode([["X0*X1"], ["Z0*Z1"]])
    assert code.k == 0
    with pytest.raises(ValueError, match="choose another basis"):
        code.memory(2)


def test_ideal_ends():
    circuit = TORUS.memory(3, ideal="start end")
    assert "RZ[ideal]" in str(circuit) or "R[ideal]" in str(circuit)
    noisy = str(EM3NoiseModel(0.01).apply(TORUS.memory(3, ideal="end")))
    assert re.search(r"\nM[XY]?\[ideal\]", noisy)
    assert noisy.rstrip().count("X_ERROR") <= 2


def test_detectors_at_the_edge_of_a_torus_are_near_their_face():
    """Every face has a place of its own, also one that goes around the edge."""
    for size in (4, 6), (6, 12):
        code = codes.honeycomb_code(*size)
        circuit = code.memory(12)
        places = {}
        for detector, (x, y, _) in circuit.get_detector_coordinates().items():
            places.setdefault((x, y), []).append(detector)
        assert len(places) == size[0] * size[1] // 2  # the number of faces
        # the middle of the hexagon with the lower left corner (x, y), where x + y is even
        assert {*places} == {
            ((x + 0.5) % size[0], (y + 1) % size[1])
            for x in range(size[0])
            for y in range(size[1])
            if (x + y) % 2 == 0
        }
    # without the lengths of the torus, the middle is the mean
    plain = codes.MeasurementCode(code.layers, code.cells, code.coordinates)
    circuit = plain.memory(12)
    assert len({(x, y) for x, y, _ in circuit.get_detector_coordinates().values()}) < 36


def test_coordinates():
    circuit = TORUS.memory(3)
    assert circuit.get_final_qubit_coordinates()[7] == [1, 1]
    assert all(len(x) == 3 for x in circuit.get_detector_coordinates().values())
    plain = codes.MeasurementCode(TORUS.layers, TORUS.cells)
    assert not plain.memory(3).get_final_qubit_coordinates()
    assert len(plain.memory(3)[-3:]) == 3


def test_logical_error_rate_falls_with_the_size():
    small = logical_error_rate(TORUS.memory(12), noise=EM3NoiseModel(0.003), seconds=5, seed=1)
    large = logical_error_rate(
        codes.honeycomb_code(8, 12).memory(12), noise=EM3NoiseModel(0.003), seconds=5, seed=1
    )
    assert large.ler < small.ler / 2


# ------------------------------------------------------------------ other codes


@pytest.mark.parametrize("rows, columns", [(2, 2), (3, 3), (3, 4), (4, 4)])
def test_bacon_shor(rows, columns):
    """A subsystem code with cells that are given."""
    code = bacon_shor(rows, columns)
    assert (code.n, code.k, len(code.stabilizers)) == (rows * columns, 1, rows + columns - 2)
    for basis, d in ("Z", columns), ("X", rows):  # Z on a column is broken by an X in every column
        circuit = code.memory(3 * len(code.layers), basis, final=basis)
        certain, rank, declared = parities(circuit)
        assert circuit.num_observables == 1 and certain == rank == declared
        assert code_distance(circuit) == d and distance(circuit) == (d + 1) // 2


@pytest.mark.parametrize("rows, columns", [(3, 3), (3, 4), (5, 5)])
def test_bacon_shor_without_cells(rows, columns):
    """The measurements of two layers do not connect its stabilizers.

    So one cell of all qubits is added. It finds the same detectors.
    """
    code = bacon_shor(rows, columns)
    alone = codes.MeasurementCode(code.layers)
    assert alone.k == 1 and alone.cells[-1] == {*range(rows * columns)}
    assert len(alone.stabilizers) == rows + columns - 2
    for basis in "XZ":
        ours, theirs = (
            sorted(
                sorted(t.value + 100 for t in x.targets_copy())
                for x in c.memory(12, basis, final=basis).flattened()
                if x.name == "DETECTOR"
            )
            for c in (alone, code)
        )
        assert len(ours) == len(theirs) and sorted(map(len, ours)) == sorted(map(len, theirs))
    assert codes.MeasurementCode(code.layers, code.cells[1:]).cells[-1] == alone.cells[-1]


# The patch of arXiv:2206.12780 with 3 x 3 data qubits, and 12 ancillas. Its stabilizers change
# within a period.
PENTAGONS = """
X1*X9 X0*X11 X3*X12 X4*X17 X7*X18 X6*X20 X10 X13 X14 X15 X16 X19
Z11*Z12 Z17*Z18
X2*X9 X1*X11 X4*X12 X5*X17 X8*X18 X7*X20
Z0*Z10 Z1*Z13 Z2*Z14 Z3*Z15 Z4*Z16 Z5*Z19 Z9 Z11 Z12 Z17 Z18 Z20
X13*X14 X15*X16
Z3*Z10 Z4*Z13 Z5*Z14 Z6*Z15 Z7*Z16 Z8*Z19
"""


def test_detectors_across_the_cells():
    """The cells miss detectors here.

    The cell of all qubits adds them, but no sums of others, which matching could not use.
    """
    code = codes.MeasurementCode([line.split() for line in PENTAGONS.split("\n") if line])
    assert (code.n, code.k) == (21, 1) and len(code.cells[-1]) == 21
    for basis in "ZX":
        circuit = code.memory(
            30,
            {q: basis if q < 9 else "Z" for q in range(21)},
            final={q: basis if q < 9 else "X" for q in range(21)},
        )
        certain, rank, declared = parities(circuit)
        assert certain == rank == declared and distance(circuit) >= 2


def random_code(seed):
    """Layers of random products of one to three Pauli operators, mostly of one kind."""
    r = random.Random(seed)
    n = r.randint(3, 10)
    layers = []
    for _ in range(r.randint(1, 5)):
        qubits, layer = r.sample(range(n), n), []
        while qubits:
            mine = [qubits.pop() for _ in range(min(len(qubits), r.choice([1, 2, 2, 2, 3])))]
            kind = r.choice("XYZ")
            if r.random() < 0.8:
                layer.append({q: kind if r.random() < 0.8 else r.choice("XYZ") for q in mine})
        if layer:
            layers.append(layer)
    return codes.MeasurementCode(layers or [["Z0"]]), r


@pytest.mark.parametrize("part", range(4))
def test_random_codes(part):
    """Stim counts the certain sums of outcomes.

    All of them are detectors or observables, but for those that are certain only once. That no
    declared sum is random is checked by Stim, too.
    """
    tried = 0
    for seed in range(part, 240, 4):
        code, r = random_code(seed)
        for basis in (None, "X"):
            try:
                circuit = code.memory(r.randint(2, 4 * len(code.layers) + 3), basis, final=basis)
            except ValueError as error:
                assert "no logical operator" in str(error)
                continue
            circuit.detector_error_model()
            certain, rank, declared = parities(circuit)
            assert rank <= certain <= rank + code._once and (rank == declared or code._once), seed
            tried += 1
    assert tried > 40


def test_what_is_missing_is_said(monkeypatch):
    monkeypatch.setattr(_History, "_certain", lambda self: 1000)
    with pytest.warns(
        RuntimeWarning, match=r"\d+ certain sums of outcomes are neither detectors nor observables"
    ):
        PATCH.memory(3)


def test_stabilizer_code_with_one_layer():
    """The repetition code, all checks at once."""
    code = codes.MeasurementCode([["Z0*Z1", "Z2*Z3"], ["Z1*Z2", "Z3*Z4"]])
    assert (code.n, code.k) == (5, 1)
    circuit = code.memory(6, "Z")
    assert circuit.num_observables == 1
    assert parities(circuit)[0] == parities(circuit)[1] == parities(circuit)[2]
    assert code_distance(circuit) == 5 and distance(circuit) == 3
    single = codes.MeasurementCode([["X0*X1"]])
    assert single.k == 1 and single.memory(2, "X").num_detectors == 3


def test_products_of_logical_operators():
    """If the last measurement reads no logical operator alone but a product of two, the product is
    the observable. In the [[6,4,2]] code with Z states and qubits 0 and 1 read in X, Z0*Z2 and
    Z0*Z3 are lost but Z2*Z3 is not.
    """
    everything = "*".join
    code = codes.MeasurementCode([[everything(f"{x}{q}" for q in range(6))] for x in "XZ"])
    assert code.k == 4
    assert code.memory(4, "Z", final="Z").num_observables == 4
    circuit = code.memory(4, "Z", final={q: "X" if q < 2 else "Z" for q in range(6)})
    assert circuit.num_observables == 3
    circuit.detector_error_model()  # fails if an observable is random
    certain, rank, declared = parities(circuit)
    assert certain == rank == declared


def test_measurements_outside_the_given_cells():
    code = codes.MeasurementCode([["Z0*Z1"], ["Z1*Z2"]], [[0, 1]])
    assert code.cells == [{0, 1}, {1, 2}] and code.k == 1
    assert code.stabilizers == ["Z0*Z1", "Z1*Z2"]


def test_cube():
    """The surface may be a sphere: then no qubit is encoded, and the code says so."""
    faces = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7)]
    code = codes.floquet_code(faces, [0, 0, 1, 1, 2, 2])
    assert (code.n, code.k, len(code.layers)) == (8, 0, 3)


def test_same_code_from_faces():
    faces = [sorted(cell) for cell in TORUS.cells if len(cell) == 6]
    assert len(faces) == 12
    assert "n = 24, k = 2" in repr(TORUS)


# ------------------------------------------------------------------ mistakes of the user


@pytest.mark.parametrize(
    "layers, message",
    [
        ([], "at least one layer"),
        ([["X0*X1"], []], "every layer a measurement"),
        ([["X0*X1", "X1*X2"]], "layer 0 measures a qubit twice"),
        ([["X0X1"]], "looks like"),
        ([["X0*W1"]], "looks like"),
        ([["X0*Z0"]], "looks like"),
        ([[{0: "Q"}]], "looks like"),
        ([[{}]], "looks like"),
        ([[{-1: "X"}]], "looks like"),
    ],
)
def test_wrong_layers(layers, message):
    with pytest.raises(ValueError, match=message):
        codes.MeasurementCode(layers)


def test_wrong_cells():
    with pytest.raises(ValueError, match="qubit 7 of a cell is never measured"):
        codes.MeasurementCode([["X0*X1"]], [[0, 7]])
    chain = [[f"X{i}*X{i + 1}" for i in range(s, 80, 2)] for s in (0, 1)]
    with pytest.raises(ValueError, match="two layers connect 81 qubits"):
        codes.MeasurementCode(chain)


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(steps=0), "steps must be a positive integer"),
        (dict(steps=1.5), "steps must be a positive integer"),
        (dict(steps=True), "steps must be a positive integer"),
        (dict(steps=3, ideal="middle"), "ideal must be"),
        (dict(steps=3, extraction="flag"), "extraction must be"),
        (dict(steps=3, basis="W"), "the basis of a qubit"),
        (dict(steps=3, basis={0: "X"}), "the basis of a qubit"),
    ],
)
def test_wrong_memory(change, message):
    with pytest.raises(ValueError, match=message):
        TORUS.memory(**change)


@pytest.mark.parametrize("size", [(5, 6), (2, 6), (4, 5), (4, 0), (4.0, 6), (4, "6")])
def test_wrong_torus(size):
    with pytest.raises(ValueError, match="must be"):
        codes.honeycomb_code(*size)


@pytest.mark.parametrize("size", [(5, 9), (2, 6), (6, 8), (6, 3), (True, 9), (6, 9.0)])
def test_wrong_patch(size):
    with pytest.raises(ValueError, match="must be a multiple of"):
        codes.planar_honeycomb_code(*size)


@pytest.mark.parametrize(
    "faces, colours, message",
    [
        ([(0, 1, 2)], [0, 1], "every face needs one"),
        ([(0, 1, 2)], [3], "every face needs one"),
        ([(0, 1, 2)], [0], "there must be one face of every colour"),
        ([(0, 1, 2, 3), (0, 2, 1, 3), (0, 1, 2, 3)], [0, 1, 2], "must be between two faces"),
    ],
)
def test_wrong_faces(faces, colours, message):
    with pytest.raises(ValueError, match=message):
        codes.floquet_code(faces, colours)
