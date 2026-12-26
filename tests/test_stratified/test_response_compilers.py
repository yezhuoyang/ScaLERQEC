"""What the engine says about every fault, against one simulation with Stim for each of them."""

import numpy as np
import pytest
import stim

from benchmark.general_noise_oracles import FAMILIES, circuit_at
from scalerqec.Stratified import LinearNoiseModel


def assert_same(circuit, p):
    model = LinearNoiseModel(circuit, p)
    fast, possible = model._signatures.copy(), np.isfinite(model._log_odds)
    model.compile_responses(method="forced")
    assert possible.sum() > 1 and fast.any()
    np.testing.assert_array_equal(fast[possible], model._signatures[possible])
    return model


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("name", ["repetition_3", "five_qubit", "steane"])
def test_small_codes(name, family):
    assert_same(circuit_at(name, family, 0.05), 0.05)


@pytest.mark.parametrize(
    "task",
    [
        "surface_code:rotated_memory_x",
        "surface_code:rotated_memory_z",
        "repetition_code:memory",
        "color_code:memory_xyz",
    ],
)
def test_circuits_of_stim(task):
    noise = {
        "after_clifford_depolarization": 0.01,
        "before_measure_flip_probability": 0.02,
        "after_reset_flip_probability": 0.005,
    }
    model = assert_same(stim.Circuit.generated(task, distance=3, rounds=2, **noise), 0.01)
    assert model.rates == pytest.approx([0.5, 1, 2])


@pytest.mark.parametrize(
    "circuit",
    [
        "R 0\nX 0\nX_ERROR[tag](.1) 0\nM(.02) !0\nOBSERVABLE_INCLUDE(0) rec[-1]",
        "R 0 1\nM(.1) 0\nCX rec[-1] 1\nM 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]",
        "R 0 1\nE[tag](.1) X0 X1\nELSE_CORRELATED_ERROR(.2) X1\nM 0 1\nDETECTOR rec[-1] "
        "rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]",
        "R 0\nZ_ERROR(.1) 0\nX_ERROR(0) 0\nMPAD(.1) 0 1\nM 0\nDETECTOR "
        "rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]",
        "R 0 1\nH 0\nCX 0 1\nPAULI_CHANNEL_2(.01,.02,.03,.04,0,0,0,0,0,0,0,0,0,0,0) 0 1\nMPP(.1) "
        "X0*X1 Z0*Z1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]",
        "R 0\nHERALDED_ERASE(.1) 0\nM 0\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]",
        "R 0 1\nX_ERROR(.1) 0\nHERALDED_PAULI_CHANNEL_1(.1,0,.2,.01) 1 0\nOBSERVABLE_INCLUDE(0) "
        "Z0 rec[-1]\nDETECTOR rec[-2]\nM 1\nOBSERVABLE_INCLUDE(9) rec[-1]",
    ],
)
def test_tags_records_silent_faults_and_heralds(circuit):
    assert_same(circuit, 0.1)


def test_an_unknown_method_is_refused():
    with pytest.raises(ValueError, match="method"):
        LinearNoiseModel("R 0\nM(0.1) 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1).compile_responses(
            method="explained"
        )
