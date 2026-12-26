"""The predefined small codes are the ones of the textbooks."""

import pytest

from scalerqec.QEC.csscode import cssCode
from scalerqec.QEC.extraction import independent
from scalerqec.QEC.noisemodel import SD6NoiseModel
from scalerqec.QEC.small import ShorCode, fivequbitCode, steaneCode


@pytest.mark.parametrize(
    "make, parameters, stabilizers",
    [
        (fivequbitCode, (5, 1, 3), "XZZXI IXZZX XIXZZ ZXIXZ"),
        (steaneCode, (7, 1, 3), "IIIXXXX IXXIIXX XIXIXIX IIIZZZZ IZZIIZZ ZIZIZIZ"),
        (
            ShorCode,
            (9, 1, 3),
            "ZZIIIIIII IZZIIIIII IIIZZIIII IIIIZZIII IIIIIIZZI IIIIIIIZZ XXXXXXIII XXXIIIXXX",
        ),
    ],
)
def test_definition(make, parameters, stabilizers):
    """The distances are checked in test_analyzer.py, the circuits in test_distance.py."""
    code = make()
    n, k, _d = parameters
    assert (code.n, code.k, code.d) == parameters
    assert sorted(code.stabilizers) == sorted(stabilizers.split())
    assert len(independent(code.stabilizers)) == n - k
    assert code._logicalZ == {0: "Z" * n} and code._logicalX == {0: "X" * n}
    assert make("Flag").scheme.name == "FLAG"


@pytest.mark.parametrize("make", [steaneCode, ShorCode])
@pytest.mark.parametrize("scheme", ["Standard", "Flag", "Shor"])
def test_the_circuits_compile_for_both_cores(make, scheme):
    code = make(scheme)
    code.noisemodel = SD6NoiseModel(0.001)
    code.construct_circuit()
    assert code.stimcirc.num_observables == 1
    assert code.circuit is not None, code.legacy_backend_error
    assert code.circuit.stimcircuit == code.stimcirc


def test_steane_code_from_the_classical_hamming_code():
    checks = ["0001111", "0110011", "1010101"]
    code = cssCode(7, 1, 3)
    code.set_C1(checks)
    code.set_C2(checks)
    assert sorted(code.stabilizers) == sorted(steaneCode().stabilizers)
