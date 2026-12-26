"""Larger codes: the parity checks of the code and a replay with Stim against the model."""

import numpy as np
import pytest
import stim

from benchmark.fault_replay_oracle import ReplayOracle, hgp_all_columns
from benchmark.large_code_cases import P0, gf2_rref, hgp_matrices, make_circuit
from scalerqec.Stratified import LinearNoiseModel
from scalerqec.Stratified.conditional import ConditionalTable


@pytest.mark.parametrize("n, k", [(58, 16), (180, 36), (245, 49)])
def test_hypergraph_product_codes(n, k):
    h, hx, hz, lz = hgp_matrices(n)
    assert not (hx @ hz.T % 2).any() and not (hx @ lz.T % 2).any()
    assert n - len(gf2_rref(hx)[1]) - len(gf2_rref(hz)[1]) == k == len(lz)
    assert len(gf2_rref(np.vstack([hz, lz]))[1]) == len(gf2_rref(hz)[1]) + k
    assert max(hx.sum(axis=1)) <= 9 and max(hx.sum(axis=0)) <= 9 and h.shape[0] < h.shape[1]


def replay_random_histories(circuit, each):
    """Random histories of several weights: what they flip, their weight, and their probability at
    two p.
    """
    model, oracle, rng = (
        LinearNoiseModel(circuit, P0),
        ReplayOracle(circuit, P0),
        np.random.default_rng(5),
    )
    assert len(model._factors) == len(oracle.events)
    for factor, event in zip(model._factors, oracle.events):
        assert factor.weights.tolist() == event.weights
    table = ConditionalTable(model, P0, 0, 12)
    for weight in (1, 2, 5, 12):
        histories = table.sample(each, rng, weight)
        outcomes, flips = model._outcomes(histories), model._unpack(model._flips(histories))
        for history, row, flipped, ratios in zip(
            histories, outcomes, flips, model._log_ratio(model._keys(histories), [P0 / 7, 3 * P0])
        ):
            np.testing.assert_array_equal(flipped, oracle.bits(row))
            assert sum(e.weights[a] for e, a in zip(oracle.events, row)) == weight
            at_reference = oracle.log_probability(row, P0)
            assert model._log_quiet + model._log_odds[history].sum() == pytest.approx(
                at_reference, rel=1e-11
            )
            assert ratios == pytest.approx(
                [oracle.log_probability(row, p) - at_reference for p in (P0 / 7, 3 * P0)], rel=1e-9
            )
    return model, oracle


@pytest.mark.parametrize(
    "noise", ["uniform_single", "nonuniform_depolarizing", "biased_pauli", "correlated_else"]
)
def test_a_hypergraph_product_code(noise):
    """Every fault against the parity checks of the code, and random histories against Stim."""
    model, oracle = replay_random_histories(
        make_circuit({"family": "hgp", "n": 58, "noise": noise}, P0), each=1
    )
    _, hx, hz, lz = hgp_matrices(58)
    assert (
        hgp_all_columns(model, oracle, hx, hz, lz) >= np.isfinite(model._log_odds[1:]).sum() > 170
    )


@pytest.mark.parametrize(
    "noise",
    [
        "uniform_single",
        "nonuniform_depolarizing",
        "biased_pauli",
        "correlated_else",
        "phenomenological",
    ],
)
def test_a_surface_code_with_noise_at_every_gate(noise):
    replay_random_histories(
        make_circuit(
            {"family": "surface", "distance": 3, "rounds": 3, "basis": "x", "noise": noise}, P0
        ),
        each=4,
    )


def test_the_replay_refuses_noise_that_it_does_not_know():
    with pytest.raises(NotImplementedError, match="HERALDED"):
        ReplayOracle(stim.Circuit("HERALDED_ERASE(.1) 0"), 0.1)
