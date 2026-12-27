"""`NoiseModel.apply` for a part of a circuit."""

import stim

from scalerqec import EM3NoiseModel, NoiseModel, SI1000NoiseModel


def test_qubits_of_the_other_parts_wait():
    model = NoiseModel(0.01, p_idle=0.02)
    whole = stim.Circuit("H 0 1\nTICK\nCX 0 1\nTICK\nM 2\nTICK")
    parts = [stim.Circuit("H 0 1\nTICK"), stim.Circuit("CX 0 1\nTICK"), stim.Circuit("M 2\nTICK")]
    used = [{2}, {2}, {0, 1}]
    noisy = sum((model.apply(p, waiting=w) for p, w in zip(parts, used)), stim.Circuit())
    assert noisy == model.apply(whole)
    assert model.apply(parts[0], waiting=[]) == model.apply(parts[0])


def test_other_models():
    part = stim.Circuit("M 0\nTICK")
    assert "DEPOLARIZE1" in str(SI1000NoiseModel(0.01).apply(part, waiting={5}))
    # its measurements need a qubit that no other part uses
    assert EM3NoiseModel(0.01).apply(stim.Circuit("MZZ 0 1"), waiting={5}).num_qubits == 7
