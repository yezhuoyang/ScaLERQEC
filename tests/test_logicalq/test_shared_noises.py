"""The noise models that many papers share: they have a record, and they are the same as the models of `scalerqec`."""

import pytest
import stim

from scalerqec import SD6NoiseModel, SI1000NoiseModel, codes
from scalerqec.logicalq import noises


@pytest.mark.parametrize("name", noises.__all__)
def test_each_model_has_a_record_and_a_comment(name):
    model = getattr(noises, name)
    assert model.proof.status.startswith("○ proof for every circuit and every p"), model.proof
    assert model.name == name and len(model.__doc__) < 200 and "\n" not in model.__doc__
    numbers = {k: 0.001 for k in ("p", "q") if f"{k} : ℝ" in str(model) or f"{k} :" in str(model)}
    assert model(**numbers)


@pytest.mark.parametrize("name, other", [("SD6", SD6NoiseModel), ("SI1000", SI1000NoiseModel)])
def test_they_are_the_models_with_the_same_name(name, other):
    circuit = codes.surface_code(3).memory(3)
    ours = getattr(noises, name)(p=0.002).apply(circuit)
    assert isinstance(ours, stim.Circuit)
    one, two = (
        c.detector_error_model(decompose_errors=False).rounded(12)
        for c in (ours, other(0.002).apply(circuit))
    )
    assert one.approx_equals(two, atol=1e-10)
    assert str(getattr(noises, name).proof.lean) == str(other(0.002).written.proof.lean)
