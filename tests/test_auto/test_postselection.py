"""Post-selection on tags, conditions and the confidence of the decoder.

Referees: all sets of errors for the gap, and `Exact` for the methods, whose own referee is in
tests/test_rare/test_exact.py.
"""

import math
import pickle
import re
import time
from collections import defaultdict
from functools import partial

import numpy as np
import pytest
import stim
from pymatching import Matching

from examples.leakage_factory import factory
from scalerqec import BpOsd, Program, SD6NoiseModel, codes, leakage, logical_error_rate
from scalerqec.auto import experiment
from scalerqec.confidence import DECIBEL, Gap
from scalerqec.decoding import Decoder, SeparateXZ
from scalerqec.postselection import (
    Discard,
    detectors_with,
    gap_below,
    listed,
    more_than,
    only_reports,
    renumbered,
    resolved,
)
from scalerqec.rare import (
    Exact,
    Experiment,
    ansatz,
    importance,
    ladder,
    min_weight,
    monte_carlo,
    splitting,
    stratified,
)
from scalerqec.rare.estimate import Share, binomial_interval
from scalerqec.rare.strata import TooLittleTime, acceptance
from tests.fair import covers

from ..test_rare.small import Quiet, burst, repetition, surface

SURFACE = surface(3, 2, 3e-3)


def packed(bits):
    return np.packbits(np.asarray(bits, bool), axis=1, bitorder="little")


def patterns(bits):
    return (np.arange(1 << bits)[:, None] >> np.arange(bits) & 1).astype(bool)


def three_or_more(events):
    return events.sum(axis=1) >= 3


# ------------------------------------------------------------------------------------------------
# the gap


def random_model(rng):
    """Errors that flip one or two of a few detectors, and observables such that only the boundary
    tells the outcomes apart. Some happen twice, and some flip the same detectors.
    """
    detectors, observables = int(rng.integers(1, 6)), int(rng.integers(1, 4))
    labels, sides, lines = (
        rng.integers(0, 1 << observables, detectors),
        rng.integers(0, 1 << observables, 5),
        [],
    )
    for _ in range(rng.integers(2, 13)):
        ends = rng.permutation(detectors)[: rng.integers(1, 3)]
        flips = np.bitwise_xor.reduce(labels[ends]) ^ (rng.choice(sides) if len(ends) == 1 else 0)
        p = rng.choice([0.01, 0.1, rng.uniform(0.001, 0.4)])
        lines.append(
            f"error({p}) "
            + " ".join(
                [f"D{d}" for d in ends] + [f"L{k}" for k in range(observables) if flips >> k & 1]
            )
        )
    return stim.DetectorErrorModel(
        "\n".join([*lines, f"detector D{detectors - 1}", f"logical_observable L{observables - 1}"])
    )


def best_weights(model):
    """The least weight for every syndrome and outcome, from all sets of errors.

    Errors that flip the same are one error that happens if an odd number of them does.
    """
    chances, size = defaultdict(float), model.num_detectors
    for error in model.flattened():
        if error.type == "error":
            (p,), flips = (
                error.args_copy(),
                sum(1 << t.val + size * t.is_logical_observable_id() for t in error.targets_copy()),
            )
            chances[flips] = p * (1 - chances[flips]) + (1 - p) * chances[flips]
    weights = np.full(1 << size + model.num_observables, np.inf)
    weights[0] = 0
    for flips, p in chances.items():
        weights = np.minimum(
            weights, weights[np.arange(len(weights)) ^ flips] + np.log((1 - p) / p)
        )
    return weights.reshape(1 << model.num_observables, 1 << size)


def test_the_gap_is_that_of_all_sets_of_errors():
    compared = crossed = alone = 0
    for seed in range(400):
        model = random_model(np.random.default_rng(seed))
        weights = best_weights(model)
        possible = np.flatnonzero(np.isfinite(weights).any(axis=0))
        events, order = (
            patterns(model.num_detectors)[possible],
            np.sort(weights[:, possible], axis=0),
        )
        with np.errstate(invalid="ignore"):
            wanted = DECIBEL * (order[1] - order[0])
        graph = Gap.of_model(model)
        gap, outcome = graph(packed(events))
        np.testing.assert_allclose(gap, wanted, atol=1e-2)  # PyMatching calculates with integers
        sure = wanted > 0.1
        np.testing.assert_array_equal(
            outcome[sure] @ (1 << np.arange(model.num_observables)),
            weights[:, possible].argmin(axis=0)[sure],
        )
        decoder = Decoder(model, "pymatching")
        right = (decoder(packed(events)) == packed(outcome)).all(axis=1)
        np.testing.assert_allclose(
            decoder.gap(packed(events))[sure], np.where(right, wanted, 0)[sure], atol=1e-2
        )
        assert right[sure].all() or graph.crossed
        compared, crossed, alone = (
            compared + sure.sum(),
            crossed + (~right[sure]).sum(),
            alone + np.isinf(wanted).sum(),
        )
        if not graph.crossed:
            np.testing.assert_allclose(
                Gap.of_matching(Matching.from_detector_error_model(model))(packed(events))[0],
                wanted,
                atol=1e-2,
            )
    assert compared > 2000 and crossed > 20 and alone > 200


def test_the_gap_tells_how_often_a_surface_code_fails():
    """Among many shots with a gap of about g dB, the decoder is wrong about 1 / (1 + 10^(g / 10))
    times: more often here, because matching takes the parts of a Y error for two errors.
    """
    circuit = SD6NoiseModel(0.01).apply(codes.surface_code(3).memory(2, "XZ"))
    decoder = Decoder(circuit, "pymatching")
    det, obs = circuit.compile_detector_sampler(seed=1).sample(
        100_000, separate_observables=True, bit_packed=True
    )
    gap, wrong = decoder.gap(det), decoder.failures(det, obs)
    for low, high in ((0, 3), (3, 6), (6, 10), (10, 15)):
        some = (low <= gap) & (gap < high)
        chance = (1 / (1 + 10 ** (gap[some] / 10))).mean()
        assert some.sum() > 500 and 0.8 * chance < wrong[some].mean() < 2 * chance
    assert (decoder.gap(det[:0]) == np.zeros(0)).all()


def hypergraph(rng):
    """Errors that flip any of a few detectors and observables."""
    detectors, observables = int(rng.integers(1, 6)), int(rng.integers(0, 4))
    lines = []
    for _ in range(rng.integers(2, 13)):
        flips = [f"D{d}" for d in range(detectors) if rng.random() < 0.4] + [
            f"L{k}" for k in range(observables) if rng.random() < 0.4
        ]
        lines.append(
            f"error({rng.choice([0.01, 0.1, rng.uniform(0.001, 0.4)])}) "
            + " ".join(flips or ["D0"])
        )
    return stim.DetectorErrorModel(
        "\n".join(
            [
                *lines,
                f"detector D{detectors - 1}",
                *([f"logical_observable L{observables - 1}"] if observables else []),
            ]
        )
    )


def test_the_gap_of_bp_osd():
    """Against all sets of errors that flip any number of detectors.

    BP+OSD need not find the best set: nearly always it does here.
    """
    compared = equal = alone = wrong = 0
    for seed in range(400):
        model = hypergraph(np.random.default_rng(seed))
        weights = best_weights(model)
        # what `BpOsd` can explain: it ignores errors that no detector sees
        seen = np.isfinite(best_weights(seen_by_detectors(model))).any(axis=0)
        possible = np.flatnonzero(seen)
        events, some = patterns(model.num_detectors)[possible], weights[:, possible]
        order = np.sort(np.vstack([some, np.full(len(possible), np.inf)]), axis=0)
        wanted, decoder = DECIBEL * (order[1] - order[0]), BpOsd(model)
        gap = decoder.gap(events)
        right = (
            some[
                decoder.decode_batch(events) @ (1 << np.arange(model.num_observables)),
                np.arange(len(possible)),
            ]
            <= order[0] + 1e-5
        )
        same = np.isclose(gap, np.where(right, wanted, 0), atol=1e-3)
        compared, equal, wrong, alone = (
            compared + len(gap),
            equal + same.sum(),
            wrong + (~right).sum(),
            alone + np.isinf(wanted).sum(),
        )
        assert (gap >= 0).all() and (gap[~right] == 0).all()
    assert compared > 3000 and equal > 0.98 * compared and alone > 200 and wrong > 0


def seen_by_detectors(model):
    lines = [
        str(error)
        for error in model.flattened()
        if error.type != "error" or any(t.is_relative_detector_id() for t in error.targets_copy())
    ]
    return stim.DetectorErrorModel("\n".join(lines))


def test_bp_osd_is_as_sure_as_matching():
    """With a matching graph, both must want to discard the same shots, and nearly the same with the
    whole model. Color codes have no such graph, and there the gap tells how often the decoder is
    wrong, too.
    """
    circuit = SD6NoiseModel(0.006).apply(codes.surface_code(5).memory(3, "Z"))
    det = circuit.compile_detector_sampler(seed=1).sample(2000, bit_packed=True)
    decoder = Decoder(circuit, "pymatching")
    graph = "\n".join(
        f"error({e.args_copy()[0]}) " + " ".join(map(str, part))
        for e in decoder._model.flattened()
        if e.type == "error"
        for part in e.target_groups()
    )
    exact, ours = decoder.gap(det), Decoder(stim.DetectorErrorModel(graph), "bposd").gap(det)
    for least in (5, 10, 20):
        assert (
            0.01 < (exact < least).mean() < 0.9
            and ((exact < least) == (ours < least)).mean() > 0.995
        )
    color = SD6NoiseModel(0.005).apply(codes.color_code(3).memory(2, "Z", scheme="superdense"))
    e = Experiment(color, "bposd", postselect=gap_below(20))
    det, obs = color.compile_detector_sampler(seed=2).sample(
        60_000, separate_observables=True, bit_packed=True
    )
    gap, wrong = e.decoder.gap(det), e.decoder.failures(det, obs)
    sure = gap >= 20
    assert 0.5 < sure.mean() < 0.65 and wrong[sure].mean() < 0.1 * wrong.mean()
    kept = monte_carlo(e, shots=60_000)
    assert kept.kept == pytest.approx(sure.mean(), abs=0.01)
    with pytest.raises(ValueError, match="7 observables have 2\\^7 of them: at most 6 observables"):
        BpOsd(stim.DetectorErrorModel("error(0.1) D0 L6")).gap(np.zeros((1, 1), bool))


def test_errors_that_are_likely():
    """An error with p > 1/2 changes what the detectors show as a rule.

    The gap is that of the usual errors behind it.
    """
    text = (
        "R 0 1 2\nX_ERROR(0.9) 0\nX_ERROR(0.1) 1 2\nM 0 1 2\nDETECTOR rec[-3] rec[-2]\nDETECTOR "
        "rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    gap = Decoder(text).gap(packed(patterns(2)))
    np.testing.assert_allclose(gap, 10 * np.log10(9) * np.array([1, 3, 1, 1]), atol=1e-2)
    np.testing.assert_allclose(Decoder(text, "bposd").gap(packed(patterns(2))), gap, atol=1e-2)


def test_who_knows_the_gap():
    circuit = repetition(5, 1, 0.01)
    det = packed(circuit.compile_detector_sampler(seed=1).sample(50))
    expected = Decoder(circuit).gap(det)
    model = circuit.detector_error_model(decompose_errors=True)
    np.testing.assert_allclose(Decoder(circuit, Matching(model)).gap(det), expected, atol=1e-2)

    class Mine:
        def __init__(self, model, shape=lambda gap: gap):
            self.decoder, self.shape = Decoder(model), shape
            self.decode_batch = lambda shots: np.unpackbits(
                self.decoder(packed(shots)), axis=1, count=1
            )

        def gap(self, shots):
            return self.shape(self.decoder.gap(packed(shots)))

    assert (Decoder(circuit, Mine).gap(det) == expected).all()
    with pytest.raises(
        ValueError, match="the method gap of Mine must return one number for every shot"
    ):
        Decoder(circuit, partial(Mine, shape=lambda gap: gap[:, None])).gap(det)
    with pytest.raises(
        ValueError,
        match=r"only plain matching and BP\+OSD know the gap to the next logical outcome, and here PyMatching with correlations decodes",
    ):
        Experiment(circuit, "correlated", postselect=gap_below(10))
    with pytest.raises(
        ValueError,
        match="errors that no detector sees change them without the boundary, as on a torus",
    ):
        Experiment(
            SD6NoiseModel(0.001).apply(codes.toric_code(3).memory(2, "Z")),
            "pymatching",
            postselect=gap_below(10),
        )
    sides = "\n".join(f"error(0.1) D0 D1\nerror(0.1) D{k % 2} L{k}" for k in range(8))
    with pytest.raises(
        ValueError,
        match="has 8 sides with different logical outcomes, and the gap would need 128 matchings for every shot",
    ):
        Decoder(stim.DetectorErrorModel(sides), "pymatching").gap(np.zeros((1, 1), np.uint8))


def test_x_and_z_apart():
    """The outcomes of both sides must be sure.

    The flag of an X check tells of X errors, so it belongs to the Z checks.
    """
    circuit = SD6NoiseModel(0.01).apply(codes.surface_code(3).memory(2, "XZ"))
    det = circuit.compile_detector_sampler(seed=1).sample(200, bit_packed=True)
    np.testing.assert_allclose(
        Decoder(circuit, partial(SeparateXZ, decoder="pymatching")).gap(det),
        Decoder(circuit, "pymatching").gap(det),
        atol=1e-2,
    )
    flags = SD6NoiseModel(0.001).apply(codes.color_code(3).memory(2, "XZ", scheme="flag"))
    apart = Experiment(flags, SeparateXZ)
    assert (
        set(detectors_with(flags, "flag")) <= set(np.flatnonzero(apart.sees))
        and "X and Z apart" in apart.decoder.name
    )
    assert (
        monte_carlo(apart, shots=200_000).ler
        < 0.8 * monte_carlo(Experiment(codes_without_flags(flags), SeparateXZ), shots=200_000).ler
    )
    with pytest.raises(
        ValueError, match="must know for every detector whether it is of an X or of a Z check"
    ):
        Decoder(repetition(3, 2, 0.01), SeparateXZ)


def codes_without_flags(circuit):
    return stim.Circuit(
        "\n".join(
            line for line in str(circuit.flattened()).splitlines() if "DETECTOR[flag]" not in line
        )
    )


# ------------------------------------------------------------------------------------------------
# what can be given


def test_all_ways_to_say_what_is_discarded():
    text = str(SURFACE)
    tagged = text.replace("DETECTOR(", "DETECTOR[flag](", 3)
    a, b = Discard(three_or_more), gap_below(10)
    assert (
        listed([5, "L1", a, 2, three_or_more])[:4] == (5, 2, "L1", a)
        and listed("flag") == ("flag",)
        and listed(a) == (a,)
        and listed(()) == ()
    )
    assert resolved(["flag", 2, 7, b], tagged) == (
        2,
        7,
        *(x for x in detectors_with(tagged, "flag") if x not in (2, 7)),
        b,
    )
    assert (
        resolved("flag", tagged) == tuple(detectors_with(tagged, "flag"))
        and len(detectors_with(tagged, "flag")) >= 3
    )
    assert (
        resolved("detectors", text) == tuple(range(SURFACE.num_detectors))
        and resolved(["detectors", "L0"], text)[-1] == "L0"
    )
    assert detectors_with(
        "REPEAT 3 {\nDETECTOR rec[-1]\nDETECTOR[flag] rec[-2]\n}\nDETECTOR rec[-1]", "detectors"
    ) == [*range(7)]
    assert [
        str(x)
        for x in (
            a,
            b,
            more_than(2),
            more_than(0, "flag"),
            more_than(1, [3, 4, 5]),
            Discard(three_or_more, name="three"),
        )
    ] == [
        "the condition three_or_more",
        "a gap below 10 dB",
        "more than 2 of the detectors",
        'more than 0 of the detectors with the tag "flag"',
        "more than 1 of 3 detectors",
        "three",
    ]
    assert repr(b) == "<Discard: a gap below 10 dB>"
    for call, kind, sentence in [
        (
            lambda: Discard(3),
            TypeError,
            "a condition must be a function that gets the detection events of many shots",
        ),
        (
            lambda: gap_below(-1),
            ValueError,
            "the gap must be a number of dB, and not negative, not -1",
        ),
        (
            lambda: gap_below(math.nan),
            ValueError,
            "the gap must be a number of dB, and not negative, not nan",
        ),
        (lambda: more_than(0.5), TypeError, "integer"),
        (
            lambda: listed([1.5]),
            TypeError,
            'list of detector numbers, observables such as "L0", tags of detectors such as '
            '"flag", and conditions',
        ),
    ]:
        with pytest.raises(kind, match=sentence):
            call()


def test_the_same_shots_are_discarded():
    """Tags, numbers, conditions about them, and an error model with tags are the same
    post-selection.
    """
    tagged = re.sub(
        r"DETECTOR(?=\(2, 2, 0\)|\(6, 2, 0\))", "DETECTOR[flag]", str(SURFACE.flattened())
    )
    numbers = detectors_with(tagged, "flag")
    model = stim.Circuit(tagged).detector_error_model(decompose_errors=True)
    assert len(numbers) >= 1
    first = Experiment(tagged, postselect=numbers)
    exact = Exact(first)
    for source, postselect in (
        (tagged, "flag"),
        (tagged, more_than(0, "flag")),
        (tagged, more_than(0, numbers)),
        (tagged, lambda events: events[:, numbers].any(axis=1)),
        (model, "flag"),
    ):
        other = experiment(source, postselect=postselect)
        assert Exact(other).acceptance() == pytest.approx(exact.acceptance(), rel=1e-9) and Exact(
            other
        ).ler() == pytest.approx(exact.ler(), rel=1e-9)
    assert Experiment(tagged, postselect=more_than(0, "flag")).failures(
        100_000, 1
    ) == first.failures(100_000, 1)


def test_a_condition_can_look_at_detectors_that_the_decoder_does_not_know():
    """X checks tell matching nothing about the observable of a Z memory, and a decoder may refuse
    what it cannot explain.
    """

    class Fussy(Quiet):
        def decode_batch(self, det):
            assert not det[:, 1].any()
            return super().decode_batch(det)

    text = (
        "R 0 1 2\nX_ERROR(0.1) 0 1 2\nM 0 1 2\nDETECTOR rec[-3]\nDETECTOR "
        "rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    decoder = Decoder(text, Fussy())
    decoder.sees = np.array([True, False])
    e = Experiment(
        text, decoder, postselect=Discard(lambda events: events[:, 0] & ~events[:, 1], name="mine")
    )
    assert e.sees.all() and not Experiment(text, decoder).sees.all()
    assert Exact(e).acceptance() == pytest.approx(0.91) and Exact(e).ler() == pytest.approx(0.1)
    failed, kept = e.failures(100_000, 1)
    assert kept / 1e5 == pytest.approx(0.91, abs=0.005) and failed / kept == pytest.approx(
        0.1, abs=0.005
    )
    wrong, alarms = e.judge(np.arange(3, dtype=np.uint32), np.ones(3, np.int64))
    assert wrong.sum() == 1 and alarms.sum() == 1


def test_conditions_are_tried_before_the_first_shot_and_later():
    calls = []

    def moody(events):
        calls.append(len(events))
        # it has a memory, which shows only during the run
        return np.full(len(events), len(calls) % 5 == 4)

    e = Experiment(SURFACE, postselect=moody)
    with pytest.raises(
        TypeError,
        match="the condition moody must judge every shot by itself, and always alike: it said something else about the same shots among others",
    ):
        for seed in range(20):
            e.failures(1000, seed)

    def greedy(events):
        events[:] = True  # it may do with its array what it likes
        return events[:, 0]

    assert Experiment(SURFACE, postselect=Discard(greedy, [0])).failures(1000, 0) == (0, 0)


def test_a_condition_that_seems_to_be_the_wrong_way_round():
    answer = logical_error_rate(
        repetition(3, 2, 0.01), postselect=lambda events: events.sum(axis=1) < 2
    )
    assert any(
        "discards a shot in which no fault happens. A condition says which shots are discarded, "
        "not which ones are kept" in w
        for w in answer.warnings
    )
    assert not logical_error_rate(repetition(3, 2, 0.01), postselect=more_than(1)).warnings


# ------------------------------------------------------------------------------------------------
# the methods

CONDITIONS = {
    "a function": three_or_more,
    "a gap": gap_below(10),
    "all kinds": [
        gap_below(12),
        3,
        Discard(lambda events: events[:, 0] & events[:, 1], [2, 5]),
        more_than(3),
    ],
}


@pytest.mark.parametrize("name", CONDITIONS)
@pytest.mark.parametrize(
    "method", [monte_carlo, stratified, ladder, min_weight, splitting, importance]
)
def test_every_method_agrees_with_the_exact_answer(method, name):
    """The logical error rate and the share of the kept shots, at three scales of the noise, each in
    its interval.
    """
    e = Experiment(SURFACE, postselect=CONDITIONS[name])
    exact, shots, missed, shares, runs = (
        Exact(e),
        {monte_carlo: 200_000, splitting: 40_000}.get(method, 20_000),
        0,
        0,
        5,
    )
    scales = (1.0,) if method is monte_carlo else (1.0, 0.1, 0.01)
    for seed in range(runs):
        result = method(
            e, shots=shots, seed=seed, **({} if method is monte_carlo else {"scales": scales})
        )
        for scale in scales:
            here, kept = result.at(scale), exact.acceptance(scale)
            missed += not here.low * (1 - 1e-9) <= exact.ler(scale) <= here.high * (1 + 1e-9)
            shares += not here.kept.low <= kept <= here.kept.high
            assert (
                here.kept == pytest.approx(kept, abs=0.01)
                and 0 < here.kept.high - here.kept.low < 0.02
            )
    assert missed <= 2 * len(scales) and shares <= 2 * len(scales)


def test_rare_faults_and_the_share_that_is_kept():
    """The parts of a result with rare faults know nothing of the post-selection, and their sum
    does.
    """
    e = Experiment(burst(surface(3, 2, 1e-3), 1e-6, (1, 8, 15)), postselect=more_than(6))
    for method in (stratified, splitting):
        result = method(e, shots=60_000, scales=(1.0, 0.1))
        for scale in (1.0, 0.1):
            kept = result.at(scale).kept
            assert "parts" in result.details and covers(kept, Exact(e).acceptance(scale))


def test_a_curve_of_gaps_begins_with_no_condition():
    """`gap_below(0)` keeps every shot, asks no decoder for a gap, and so works with those that know
    none.
    """
    everything = logical_error_rate(SURFACE, method="exact")
    curve = [
        logical_error_rate(SURFACE, method="exact", postselect=gap_below(gap)) for gap in (0, 5, 10)
    ]
    assert curve[0].ler == everything.ler and curve[0].kept == 1
    assert curve[0].ler > curve[1].ler > curve[2].ler and 1 > curve[1].kept > curve[2].kept
    assert (
        logical_error_rate(
            SURFACE,
            decoder="correlated",
            method="monte_carlo",
            postselect=[gap_below(0), 3],
            seconds=1,
        ).kept
        < 1
    )


def test_a_fit_refuses_conditions():
    with pytest.raises(ValueError, match="post-selection"):
        ansatz(Experiment(SURFACE, postselect=three_or_more))


def test_the_answer_shows_the_share_with_its_interval():
    exact = Exact(experiment(SURFACE, postselect=[more_than(4), 3]))
    for method in ("exact", "monte_carlo", "stratified", "importance"):
        answer = logical_error_rate(
            SURFACE,
            postselect=[more_than(4), 3],
            method=method,
            scales=(1, 0.1),
            seconds=1,
            rel_err=None,
            check=False,
        )
        for scale in (1, 0.1):
            here, truth = answer.at(scale), exact.acceptance(scale)
            assert abs(here.kept - truth) <= 1.3 * (here.kept.high - here.kept.low) + 1e-12
        assert re.search(
            r"post-selection on 1 detector and more than 4 of the detectors, which keeps \d\d\.\d+ %( \[\d\d\.\d+ %, \d\d\.\d+ %\])? of the shots",
            str(answer),
        )
        assert (answer.kept.low < answer.kept < answer.kept.high) == (method != "exact")
    two = str(repetition(3, 2, 0.01)) + "\nOBSERVABLE_INCLUDE(1) rec[-1] rec[-2] rec[-3]"
    assert "on 1 detector, 1 observable and a gap below 3 dB, which" in str(
        logical_error_rate(two, postselect=[gap_below(3), "L1", 2], seconds=0.3)
    )


def test_a_share_is_a_number_with_an_interval():
    share = Share(0.5, 0.4, 0.6)
    assert [
        str(Share(*x))
        for x in (
            (0.93123, 0.9287, 0.9331),
            (0.99998, 0.99997, 0.99999),
            (0.99998, 0.99998, 0.99998),
            (0.25, 0.25, 0.25),
            (1, 1, 1),
            (0, 0, 0),
            (1e-5, 0, 3e-5),
        )
    ] == [
        "0.9312 [0.9287, 0.9331]",
        "0.999980 [0.999970, 0.999990]",
        "0.9999800",
        "0.250",
        "1.00",
        "0.00",
        "0.000010 [0.000000, 0.000030]",
    ]
    assert Share(0.93123, 0.9287, 0.9331).text(100, " %") == "93.12 % [92.87 %, 93.31 %]"
    assert (
        share == 0.5
        and str(share) == repr(share) == "0.50 [0.40, 0.60]"
        and f"{share:.2f}" == "0.50"
        and isinstance(2 * share, float)
    )
    again = pickle.loads(pickle.dumps(share))
    assert (again, again.low, again.high) == (0.5, 0.4, 0.6)
    result = monte_carlo(Experiment(SURFACE, postselect=(0,)), shots=10_000)
    assert (result.kept.low, result.kept.high) == binomial_interval(
        result.details["kept"], 10_000
    ) and result.kept == result.details["kept"] / 10_000
    assert (
        monte_carlo(Experiment(SURFACE), shots=1000).kept == 1
        and stratified(Experiment(SURFACE), shots=5000).kept is None
    )
    everything = logical_error_rate(SURFACE, rel_err=0.3, seconds=1).kept
    assert (everything, everything.low, everything.high) == (1, 1, 1)


def test_the_share_of_kept_shots_is_known_at_any_scale():
    """The shots for the scale 1 have 16 faults or so.

    A few with fewer faults make `Estimate.at` useful for weaker noise.
    """
    e = Experiment(surface(7, 7, 6e-3), postselect=(0, 1, 2))
    share, rng = acceptance(e, (1.0,), 0), np.random.default_rng(0)
    assert e.total_rate > 9 and share.f[0] == 1 and share.cov[0, 0] == share.more[0] == 0
    for scale in (1.0, 0.1, 0.01):
        value, low, high = share.interval(scale)
        kept = e.accepts(
            e.draw(rng, int((counts := rng.poisson(scale * e.total_rate, 200_000)).sum())), counts
        )
        assert high - low < 0.2 * (1 - value) + 2e-3 and abs(kept.mean() - value) < 5 * np.hypot(
            (high - low) / 4, kept.std() / 200_000**0.5
        )


def test_a_slow_decoder_does_not_spend_all_the_time_on_the_share(monkeypatch):
    now = [0.0]

    class Slow(Experiment):
        def accepts(self, events, counts, seeds=None):
            now[0] += 1e-3 * len(counts)
            return super().accepts(events, counts, seeds)

    e = Slow(SURFACE, postselect=gap_below(10))
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])
    result, truth = [], Exact(e).acceptance()
    for seconds in (1e-3, 20.0, 200.0, None):
        now[0] = 0.0
        _value, low, high = acceptance(e, (1.0,), 0, seconds).interval()
        assert low <= truth <= high and now[0] <= max(0.2, 0.05 * (seconds or np.inf))
        result.append((now[0], high - low))
    assert (
        result[1][0] > 0.3
        and result[2][0] > 3
        and result[3][0] > 40
        and np.all(np.diff(result, axis=0) * (1, -1) > 0)
    )


# ------------------------------------------------------------------------------------------------
# other places


def test_other_processes_judge_alike():
    """Conditions are built again there."""
    chosen = [gap_below(10), more_than(3), Discard(three_or_more, [0, 1, 2, 3])]
    with (
        Experiment(SURFACE, postselect=chosen) as alone,
        Experiment(SURFACE, postselect=chosen, workers=2) as team,
    ):
        one, two = (stratified(e, shots=30_000, scales=(1.0, 0.1)) for e in (alone, team))
        assert (one.ler, one.kept, one.kept.low) == (two.ler, two.kept, two.kept.low)
    again = pickle.loads(pickle.dumps(alone))
    assert again.failures(50_000, 3) == alone.failures(50_000, 3) and [
        str(x) for x in again.postselect
    ] == [str(x) for x in alone.postselect]
    with pytest.raises(
        TypeError,
        match="the condition <lambda> cannot be sent to another process .* Define the function at the top level of a module, or use workers=1",
    ):
        logical_error_rate(
            surface(5, 5, 3e-3),
            postselect=lambda events: events.sum(axis=1) > 20,
            workers=2,
            seconds=5,
        )


def test_conditions_with_leakage_and_rotations():
    """A shot of a circuit with rotations ends when a detector discards it, but not when a condition
    does.
    """
    leaky = str(repetition(3, 2, 0.01)).replace("TICK", "LEAKAGE(0.01) 0 1 2\nTICK", 1)
    for text, count, extra in ((factory(after_t="Z_ERROR(0.02) {q}"), 14, {}), (leaky, 4, {})):
        listed_, condition = (
            leakage.experiment(text, postselect=x, **extra)
            for x in (range(count), more_than(0, range(count)))
        )
        one, two = (
            monte_carlo(e, shots=60_000, seed=seed) for seed, e in enumerate((listed_, condition))
        )
        assert one.kept < 0.95 and two.kept.low - 0.01 < one.kept < two.kept.high + 0.01
        assert one.ler == pytest.approx(two.ler, abs=4 * np.hypot(one.std_err, two.std_err) + 1e-9)
        assert stratified(condition, shots=20_000).kept == pytest.approx(two.kept, abs=0.02)


def test_conditions_of_programs():
    p = Program(scheme="flag")
    # it sees all flags of the program, also those that come later
    p.postselect(more_than(1, "flag"))
    a = p.block(codes.color_code(3), "0")
    p.idle(2)
    p.measure(a, "Z")
    e = experiment(p, noise=SD6NoiseModel(0.002), postselect=[0])
    assert [str(x) for x in e.postselect] == [
        'more than 1 of the detectors with the tag "flag"',
        "0",
    ] or [str(x) for x in e.postselect] == ["0", 'more than 1 of the detectors with the tag "flag"']
    circuit, flags = SD6NoiseModel(0.002).apply(p.circuit()), detectors_with(p.circuit(), "flag")
    det = circuit.compile_detector_sampler(seed=1).sample(200_000)
    kept = ~det[:, 0] & (det[:, flags].sum(axis=1) <= 1)
    share = monte_carlo(e, shots=200_000).kept
    assert len(flags) == 12 and abs(share - kept.mean()) < 4 * np.hypot(
        kept.std() / 200_000**0.5, (share.high - share.low) / 4
    )


def test_none_discards_nothing():
    assert listed(None) == () == listed([])


def test_a_slow_decoder_does_not_break_the_time_limit():
    """Most shots are discarded before the decoder sees them, so a shot takes much less time than a
    syndrome. The exact answer was chosen for that, and it took 5 s instead of 1 s.
    """

    class Slow(Quiet):
        def decode_batch(self, det):
            end = time.process_time() + 1e-3 * len(det)
            while time.process_time() < end:
                pass
            return super().decode_batch(det)

    start, circuit = time.process_time(), repetition(5, 4, 0.15)
    answer = logical_error_rate(circuit, decoder=Slow(), postselect=range(8), seconds=1)
    assert answer.method != "exact" and time.process_time() - start < 3
    with pytest.raises(TooLittleTime, match="the exact method needs about"):
        logical_error_rate(circuit, decoder=Slow(), postselect=range(8), seconds=1, method="exact")
    assert time.process_time() - start < 4


# A lost atom that is noticed: its report is a detector, but no check is violated
LOST = """R 0 1
HERALDED_ERASE(0.1) 0
DETECTOR[herald] rec[-1]
X_ERROR(0.1) 1
M 0 1
DETECTOR rec[-1]
OBSERVABLE_INCLUDE(0) rec[-2]"""


def test_the_report_of_an_error_discards_nothing():
    """0.9 of the shots have a quiet check, and 0.81 no report. A lost qubit is flipped in half of the shots."""
    for entries, kept, ler, reports in (
        ("detectors", 0.9, 0.05, True),
        (more_than(0), 0.9, 0.05, True),
        (["detectors", "herald"], 0.81, 0, False),
        ("herald", 0.9, 0, False),
        ([1], 0.9, 0.05, True),
        ([1, 0], 0.81, 0, False),
        (more_than(0, "herald"), 0.9, 0, False),
        (Discard(lambda events: events.any(axis=1)), 0.81, 0, False),  # it sees all of them
    ):
        answer = logical_error_rate(LOST, postselect=entries, seconds=5)
        assert answer.kept == pytest.approx(kept) and answer.ler == pytest.approx(ler)
        said = "(1 detector that is only a report does not count), which keeps" in str(answer)
        assert said == reports == (answer.details.get("reports") == 1)


def test_reports_are_found_by_their_tag():
    loop = "REPEAT 3 {\nDETECTOR[herald] rec[-1]\nDETECTOR[flag] rec[-2]\nDETECTOR[lost herald] rec[-2]\n}\nDETECTOR[heralds] rec[-1]"
    assert detectors_with(loop, "detectors") == [1, 4, 7, 9]
    assert detectors_with(loop, "herald") == [0, 2, 3, 5, 6, 8]
    assert only_reports([1, 4, 7, 9], loop) == 6 and only_reports([1, 4, 7], loop) == 0
    assert only_reports(["L0"], loop) == only_reports(["L0"], "DETECTOR[herald] rec[-1]") == 0
    assert str(more_than(1)) == "more than 1 of the detectors"


class Reports:
    """A noise model that reports its errors: every reset can lose the qubit."""

    def __init__(self, tag="herald"):
        self.tag = tag

    def apply(self, circuit):
        noisy = stim.Circuit()
        for line in circuit:
            if isinstance(line, stim.CircuitRepeatBlock):
                noisy.append(
                    stim.CircuitRepeatBlock(line.repeat_count, self.apply(line.body_copy()))
                )
                continue
            noisy.append(line)
            if line.name == "R":
                for target in line.targets_copy():
                    noisy.append("HERALDED_ERASE", [target], 0.05)
                    noisy.append("DETECTOR", [stim.target_rec(-1)], tag=self.tag)
        return noisy


def test_a_noise_model_that_reports_its_errors():
    """The numbers of detectors and what a function sees are those of the circuit without the noise."""
    plain = "R 0 1\nREPEAT 2 {\nR 2\nCX 0 2 1 2\nM 2\nDETECTOR rec[-1]\n}\nM 0 1\nDETECTOR[last] rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    seen = []

    def last(events):
        seen.append(events.shape[1])
        return events[:, 2]

    def ask(postselect):
        return experiment(plain, noise=Reports(), postselect=postselect)

    assert ask([2, 0]).postselect == (6, 3)
    assert ask("detectors").postselect == (3, 5, 6) and ask("herald").postselect == (0, 1, 2, 4)
    assert ask("last").postselect == (6,)
    assert ask(more_than(0, [0, 1])).postselect[0].detectors == (3, 5)
    kept = {logical_error_rate(ask(x), method="exact").kept for x in ([2], last, "last")}
    assert max(kept) == pytest.approx(min(kept)) and set(seen) == {3}
    assert "4 detectors that are only reports do not count" in str(
        logical_error_rate(plain, noise=Reports(), postselect="detectors", seconds=5)
    )
    assert renumbered((gap_below(3), "L0"), plain, plain)[1] == "L0"
    with pytest.raises(ValueError, match="names the detector 3, which does not exist or is only"):
        ask([3])
    with pytest.raises(ValueError, match="adds detectors without the tag 'herald'"):
        experiment(plain, noise=Reports("lost"), postselect=[0])


def test_reports_in_programs_and_circuits_with_t():
    p = Program()
    p.measure(p.block(codes.surface_code(3), "0"), "Z")
    p.postselect("detectors")
    size = p.circuit().num_detectors
    e = experiment(p, noise=Reports())
    assert len(e.postselect) == size < e.model.num_detectors
    assert set(e.postselect) == set(detectors_with(e.text, "detectors"))
    turned = LOST.replace("X_ERROR", "S_DAG 1\nT 1\nT 1\nX_ERROR")
    answer = logical_error_rate(turned, postselect="detectors", seconds=5, method="monte_carlo")
    assert covers(answer.kept, 0.9) and covers(answer, 0.05)
    # what a report says of an error is of use to a decoder, but not behind a T gate
    for text, decoder in ((turned, "NothingToDecode"), (LOST, "PyMatching")):
        assert leakage.experiment(text, postselect="detectors").decoder.name == decoder
