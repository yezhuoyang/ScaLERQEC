"""same_experiment: whether two error models are the same up to the numbers of the detectors."""

import numpy as np
import pytest
import stim

from scalerqec import SD6NoiseModel, SI1000NoiseModel, codes, same_experiment


def shuffled(circuit, seed):
    """The same circuit with other numbers for the detectors, as its error model."""
    model = circuit.detector_error_model()
    new = np.random.default_rng(seed).permutation(model.num_detectors)
    lines = []
    for op in model.flattened():
        if op.type == "error":
            targets = [f"D{new[t.val]}" if t.is_relative_detector_id() else str(t) for t in op.targets_copy()]
            lines.append(f"error({op.args_copy()[0]:.17g}) {' '.join(targets)}")
    np.random.default_rng(seed + 1).shuffle(lines)
    return stim.DetectorErrorModel("\n".join(lines)), new


@pytest.mark.parametrize("name", ["surface_code:rotated_memory_x", "surface_code:unrotated_memory_z", "color_code:memory_xyz", "repetition_code:memory"])
def test_renumbered_detectors(name):
    circuit = stim.Circuit.generated(name, distance=3, rounds=3, after_clifford_depolarization=0.01, before_measure_flip_probability=0.02)
    for seed in range(5):
        model, new = shuffled(circuit, seed)
        match = same_experiment(circuit, model)
        assert match and str(match).startswith("the same experiment")
        for a, b in match.detectors.items():  # a symmetry of the circuit may exchange detectors: then the models still agree
            assert sum(a in e for e in _faults(circuit)) == sum(b in e for e in _faults(model)), new


def _faults(source):
    model = source if isinstance(source, stim.DetectorErrorModel) else source.detector_error_model()
    return [{t.val for t in e.targets_copy() if t.is_relative_detector_id()} for e in model.flattened() if e.type == "error"]


def test_a_symmetric_model():
    """On a torus all detectors look alike, so partners have to be tried."""
    circuit = codes.toric_code(3).code_capacity("X_ERROR(0.1)", "Z")
    assert same_experiment(circuit, shuffled(circuit, 1)[0])
    other = codes.toric_code(3, 4).code_capacity("X_ERROR(0.1)", "Z")
    assert not same_experiment(circuit, other)


def test_differences_are_found():
    model = SD6NoiseModel(0.001)
    code = codes.surface_code(3)
    circuit = model.apply(code.memory(3))
    assert same_experiment(code.memory(3), code.memory(3), noise=model)
    assert "mechanisms on" in str(same_experiment(circuit, model.apply(code.memory(4))))
    assert "with probability" in str(same_experiment(circuit, SD6NoiseModel(0.0011).apply(code.memory(3))))
    assert same_experiment(circuit, SD6NoiseModel(0.0011).apply(code.memory(3)), tolerance=0.2)
    assert not same_experiment(circuit, SI1000NoiseModel(0.001).apply(code.memory(3, common_readout=True)))


def test_the_same_sizes_but_other_connections():
    """A ring of six edges and two rings of three. No colour tells them apart."""
    ring = "\n".join(f"error(0.1) D{i} D{(i + 1) % 6}" for i in range(6))
    triangles = "\n".join(f"error(0.1) D{3 * t + i} D{3 * t + (i + 1) % 3}" for t in range(2) for i in range(3))
    found = same_experiment(stim.DetectorErrorModel(ring), stim.DetectorErrorModel(triangles))
    assert not found and "connected in another way" in str(found)
    path = "error(0.1) D0\nerror(0.1) D0 D1\nerror(0.1) D1 D2\nerror(0.1) D3"
    star = "error(0.1) D0\nerror(0.1) D0 D1\nerror(0.1) D0 D2\nerror(0.1) D3"
    assert "connected in another way" in str(same_experiment(stim.DetectorErrorModel(path), stim.DetectorErrorModel(star)))


def test_equal_effects_are_one_mechanism():
    a = stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.2) D0 L0\nerror(0) D5\nerror(0.3) D1 D1")
    b = stim.DetectorErrorModel("error(0.26) D3 L0")
    assert same_experiment(a, b).detectors == {0: 3}
    assert not same_experiment(a, stim.DetectorErrorModel("error(0.26) D3"))
