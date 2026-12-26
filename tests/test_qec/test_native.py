"""with_cz: the same circuit with CZ and H gates."""

import numpy as np
import pytest
import stim

from scalerqec import SD6NoiseModel, SI1000NoiseModel, codes
from scalerqec.QEC.native import with_cz

NATIVE = {
    "CZ",
    "H",
    "R",
    "M",
    "MR",
    "TICK",
    "DETECTOR",
    "OBSERVABLE_INCLUDE",
    "SHIFT_COORDS",
    "QUBIT_COORDS",
    "S",
    "SQRT_X",
    "C_XYZ",
    "RY",
    "MY",
}


def names(circuit):
    return {op.name for op in circuit.flattened()}


def random_circuit(rng, qubits=5, steps=12):
    lines = []
    for _ in range(steps):
        free = list(rng.permutation(qubits))
        while free:
            kind = rng.integers(9)
            q = free.pop()
            if kind < 4 and free:
                lines.append(f"{rng.choice(['CX', 'XCZ', 'CZ'])} {q} {free.pop()}")
            elif kind < 6:
                lines.append(f"{rng.choice(['H', 'S', 'SQRT_X', 'C_XYZ'])} {q}")
            elif kind < 8:
                lines.append(f"{rng.choice(['R', 'RX', 'RY', 'M', 'MX', 'MY', 'MR', 'MRX'])} {q}")
        lines.append("TICK")
    lines += [f"S {q}" for q in range(qubits)]  # so that no qubit ends with a measurement
    return stim.Circuit("\n".join(lines))


@pytest.mark.parametrize("seed", range(60))
def test_random_circuits_do_the_same(seed):
    """Stim's stabilizer flows describe a circuit completely: the map from input to output, and all
    measurement results.
    """
    circuit = random_circuit(np.random.default_rng(seed))
    new = with_cz(circuit)
    assert new.flow_generators() == circuit.flow_generators() and names(new) <= NATIVE


def test_two_operations_in_one_step():
    circuit = stim.Circuit("CX 0 1 1 2\nMX 2\nRX 2\nCX 2 0\nS 0 1 2")
    assert with_cz(circuit).flow_generators() == circuit.flow_generators()


@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize("options", [{}, {"common_readout": True}, {"ideal": "start end"}])
@pytest.mark.parametrize("rounds", [1, 2, 3, 6])
def test_memory_experiments(basis, options, rounds):
    code = codes.surface_code(3)
    if "ideal" in options:
        circuit = code.memory(rounds, basis, detectors=basis, ideal="start end")
    else:
        circuit = code.memory(rounds, basis, **options)
    new = with_cz(circuit)
    assert names(new) <= NATIVE and new.num_measurements == circuit.num_measurements
    # all detectors are deterministic
    model = SD6NoiseModel(0.001).apply(new).detector_error_model(decompose_errors=True)
    assert model.num_detectors == circuit.num_detectors
    assert len(SI1000NoiseModel(0.001).apply(new).shortest_graphlike_error()) == 3


def test_a_round_has_four_steps_of_cz_and_five_of_h():
    circuit = with_cz(codes.surface_code(5).memory(100, common_readout=True))
    loops = [op for op in circuit if isinstance(op, stim.CircuitRepeatBlock)]
    assert len(loops) == 1 and loops[0].repeat_count >= 96
    steps = [{op.name for op in step} for step in _steps(loops[0].body_copy())]
    assert steps.count({"CZ"}) == 4 and sum("H" in step for step in steps) == 5 and len(steps) == 10


def _steps(circuit):
    step = []
    for op in circuit:
        if op.name == "TICK":
            yield step
            step = []
        elif op.name not in ("DETECTOR", "SHIFT_COORDS"):
            step.append(op)


def test_ideal_operations_stay_ideal():
    new = with_cz(stim.Circuit("RX[ideal] 0\nRX 1\nTICK\nCZ 0 1\nTICK\nMX[ideal] 0\nMX 1"))
    assert str(new).splitlines()[:5] == ["R[ideal] 0", "R 1", "TICK", "H 1", "H[ideal] 0"]
    assert str(new).splitlines()[-4:] == ["H[ideal] 0", "TICK", "M[ideal] 0", "M 1"]


@pytest.mark.parametrize(
    "text, message",
    [
        ("X_ERROR(0.1) 0", "without noise"),
        ("M(0.1) 0", "without noise"),
        ("CX rec[-1] 0", "measurement controls"),
        ("CX sweep[0] 0", "measurement controls"),
        ("ISWAP 0 1", "no translation for ISWAP"),
        ("MPP X0*X1", "no translation for MPP"),
    ],
)
def test_no_translation(text, message):
    with pytest.raises(ValueError, match=message):
        with_cz(stim.Circuit("M 0\n" + text))
    with pytest.raises(TypeError, match="expects a stim.Circuit"):
        with_cz(text)


def test_short_loops_and_open_ends():
    """The frames of a loop repeat after two rounds here, so nothing of a short loop is left as a
    loop.
    """
    circuit = stim.Circuit("RX 0\nRX 1\nTICK\nREPEAT 2 {\nCX 0 1\nTICK\nCX 1 0\nTICK\n}\nS 0")
    new = with_cz(circuit)
    assert new.flow_generators() == circuit.flow_generators()
    assert with_cz(stim.Circuit("H 0")) == stim.Circuit("H 0")
    assert (
        with_cz(stim.Circuit("REPEAT 3 {\nH 0\nTICK\n}\nS 0")).flow_generators()
        == stim.Circuit("H 0\nS 0").flow_generators()
    )
    assert with_cz(stim.Circuit("RX 0\nTICK\nREPEAT 5 {\nMX 0\nTICK\n}")).num_measurements == 5
