"""scalerqec.decoding.EachObservable: a decoder for each observable, for transversal gates."""

from functools import partial

import numpy as np
import pytest
import stim

from scalerqec import Program, SD6NoiseModel, codes, decoders, logical_error_rate
from scalerqec.bp_osd import by_detectors
from scalerqec.decoding import Decoder, EachObservable
from scalerqec.sampling import FaultModel


def every_single_error(model):
    """The packed syndrome of each error, and what the likeliest one with it flips."""
    errors = by_detectors(model)
    det = np.zeros((len(errors), model.num_detectors), bool)
    obs = np.zeros((len(errors), model.num_observables), bool)
    for row, flips, (detectors, found) in zip(det, obs, errors.items()):
        row[list(detectors)] = True
        flips[list(max(found, key=found.__getitem__))] = True
    return tuple(np.packbits(bits, axis=1, bitorder="little") for bits in (det, obs))


def patch(at):
    """The patch, the round and the kind of the check, for two patches of 17 qubits."""
    return at[0] // 17, at[1], at[2]


def test_each_observable_by_itself():
    """After a transversal gate many errors flip more than two detectors. Plain matching decodes
    some of them wrongly even if they are alone, and matching for each observable none.
    """
    program = Program()
    a, b = program.block(codes.surface_code(3)), program.block(codes.surface_code(3))
    program.idle(1)
    program.cx(a, b)
    program.idle(1)
    program.cx(b, a)
    program.idle(1)
    c = SD6NoiseModel(0.002).apply(program.circuit())
    each = partial(EachObservable, groups=patch)
    det, obs = every_single_error(c.detector_error_model(approximate_disjoint_errors=True))
    plain, matching, union_find = (
        Decoder(c, x) for x in ("pymatching", each, partial(each, decoder=decoders.union_find()))
    )
    assert plain.failures(det, obs).sum() > 100
    assert not matching.failures(det, obs).any() and not union_find.failures(det, obs).any()
    assert matching.name == "PyMatching, each observable by itself"
    assert union_find.specified.name == "UnionFind"
    # the distance of the whole graph would say nothing about the parts
    assert "• each part of this decoder has a graph of its own" in union_find.review
    assert "g.distance = " not in union_find.review
    det, obs = FaultModel(c).sample(20_000, seed=11)
    assert matching.failures(det, obs).sum() < 0.6 * plain.failures(det, obs).sum()
    answer = logical_error_rate(c, decoder=each, rel_err=0.05, workers=2, seconds=60, seed=1)
    assert answer.ler == pytest.approx(matching.failures(det, obs).mean(), rel=0.35)


def test_what_each_observable_sees():
    """L0 is near D0, D1 and D4, and L1 near D2 and D3. The likeliest error flips three detectors
    near L0, so that it is left out.
    """
    dem = stim.DetectorErrorModel("""
        error(0.1) D0 L0
        error(0.05) D0
        error(0.1) D0 D1
        error(0.1) D1 D2 D3
        error(0.1) D2
        error(0.1) D3 L1
        error(0.1) D4
        error(0.2) D0 D1 D4 L0
        logical_observable L2""")
    shots = np.array(
        [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 1, 1, 1, 0], [1, 0, 0, 1, 0], [1, 1, 0, 0, 1]], bool
    )
    for split, last in (False, 0), (True, 1):
        each = EachObservable(dem, groups=list("aabba"), split=split)
        flips = np.array([[1, 0, 0, 1, last], [0, 0, 0, 1, 0], [0] * 5], bool).T
        np.testing.assert_array_equal(each.decode_batch(shots), flips)
        # nothing connects D4 with L0
        np.testing.assert_array_equal(each.sees, [True] * 4 + [False])
    with pytest.raises(ValueError, match="which detectors belong together.* each of the 5 det"):
        EachObservable(dem)
    with pytest.raises(ValueError, match="which detectors belong together"):
        EachObservable(dem, groups=range(5))  # each one alone
    for errors, message in (
        ("error(0.1) D0 D1 L0", "L0 cannot be decoded by itself: no error flips it and one det"),
        ("error(0.1) D0 D1\nlogical_observable L0", "no error flips an observable"),
    ):
        with pytest.raises(ValueError, match=message):
            EachObservable(stim.DetectorErrorModel(errors), groups="aa")
