"""All methods of scalerqec.rare on circuits with leakage, compared with exact logical error rates."""

import gzip
import warnings
from pathlib import Path

import numpy as np
import pytest
import stim
from pymatching import Matching

from scalerqec.decoding import Decoder
from scalerqec.leakage import (
    LeakageExperiment,
    LeakageModel,
    NearCliffordModel,
    NothingToDecode,
    experiment,
    folded,
    repump,
)
from scalerqec.rare import (
    Experiment,
    cross_check,
    exact,
    importance,
    ladder,
    min_weight,
    monte_carlo,
    splitting,
    stratified,
)
from scalerqec.rare.estimate import poisson_weights
from scalerqec.rare.strata import Run

from ..test_rare.small import repetition
from .small import TRANSITIONS, leakage_law, leaky_repetition, rates, scaled

DATA = Path(__file__).parent.parent / "test_engine" / "data"


def leaky(text, decoder=None, **options):
    return experiment(text, decoder, transitions=TRANSITIONS, **options)


def agrees(result, truth, sigmas=4.0):
    """Within so many standard errors, and the standard error is not just large."""
    assert abs(result.ler - truth) < sigmas * result.std_err, (result.ler, result.std_err, truth)
    # the interval is not symmetric, and the standard error allows for failures that were not met
    assert result.low <= truth <= result.high or abs(result.ler - truth) > 1.5 * result.std_err


CASES = {
    "matching": ({}, {}),
    "heralds discard": ({"heralds": True, "rounds": 1}, {"postselect": (0, 1, 2)}),
    "leaked qubits read 1 more often": ({"rounds": 1, "leak": 0.03}, {"leaked_one": 0.8}),
}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize(
    "method, shots, best",
    [
        (monte_carlo, 1_000_000, 0.05),
        (stratified, 200_000, 0.03),
        (ladder, 200_000, 0.03),
        (importance, 200_000, 0.05),
        (splitting, 300_000, 0.05),
    ],
)
def test_every_method_finds_the_exact_rate(name, method, shots, best):
    circuit, options = CASES[name]
    text = leaky_repetition(**circuit)
    e = leaky(text, **options)
    kept, ler = rates(leakage_law(text, options.get("leaked_one", 0.5)), e.decoder, e.postselect)
    result = method(e, shots=shots, seed=1)
    agrees(result, ler)
    assert result.std_err < best * ler
    if method is monte_carlo and e.postselect:
        assert abs(result.details["kept"] / shots - kept) < 4 * np.sqrt(kept * (1 - kept) / shots)


def test_other_noise_scales():
    """One run gives the logical error rate at all lower noise levels.

    The exact ones come from circuits with other probabilities.
    """
    text = leaky_repetition(rounds=1)
    e = leaky(text)
    for method in (stratified, ladder, splitting):
        result = method(e, shots=300_000, scales=(1.0, 0.3, 0.05), seed=2)
        for scale in (1.0, 0.3, 0.05):
            agrees(result.at(scale), rates(leakage_law(scaled(text, scale)), e.decoder)[1])


def test_shots_are_a_poisson_number_of_events():
    """`draw`, `fails` and `accepts` against the exact rate at three times the noise, as
    scalerqec.auto uses them.
    """
    text = leaky_repetition(rounds=1, heralds=True)
    e, rng, shots = leaky(text, postselect=(0, 1, 2)), np.random.default_rng(3), 400_000
    counts = rng.poisson(3 * e.total_rate, shots)
    given = e.draw(rng, int(counts.sum())), counts, rng.integers(0, 2**64, shots, np.uint64)
    kept, ler = rates(leakage_law(scaled(text, 3.0)), e.decoder, e.postselect)
    for seen, truth in ((e.accepts(*given).mean(), kept), (e.fails(*given).mean(), kept * ler)):
        assert abs(seen - truth) < 4 * np.sqrt(truth / shots)
    assert not e.fails(*given)[~e.accepts(*given)].any()


def test_the_seed_and_the_events_decide_everything():
    e, rng = leaky(leaky_repetition(p=0.05, leak=0.05)), np.random.default_rng(4)
    counts, seeds = np.full(3000, 6, np.uint32), rng.integers(0, 2**64, 3000, np.uint64)
    events = e.draw(rng, (3000, 6))
    failed = e.fails(events.ravel(), counts, seeds)
    order = rng.permutation(3000)
    assert (e.fails(events[order].ravel(), counts, seeds[order]) == failed[order]).all()
    other = e.fails(events.ravel(), counts, rng.integers(0, 2**64, 3000, np.uint64))
    assert 0.01 < (other != failed).mean() < 0.5  # what a leaked qubit does is random
    leaks = e.model.sampler.leaks
    pauli = (events >= leaks).all(axis=1)
    # without leaks nothing else is random
    assert pauli.any() and (other[pauli] == failed[pauli]).all()
    with pytest.raises(ValueError, match="one seed per shot"):
        e.fails(events.ravel(), counts)


class Believes:
    """Predicts that the observable has flipped if the first detector fired."""

    def decode_batch(self, shots):
        return shots[:, :1].astype(bool)


def test_shots_without_events():
    """f(0) must be known exactly: no method could tell 0 from 1e-9, and at low noise nearly all
    shots have no event.
    """
    text = leaky_repetition()
    assert Run(leaky(text), 0).known(1).tolist() == [0.0]
    # Noise of probability 1/2 or 1 is also made of events here, so nothing is left to chance
    # without them.
    start = "R 0 1 2 3 4"
    assert Run(leaky(text.replace(start, f"{start}\nX_ERROR(0.5) 0")), 0).known(1).tolist() == [0.0]
    flipped = text.replace(start, f"{start}\nX_ERROR(1) 0 2 4")
    assert Run(leaky(flipped), 0).known(1).tolist() == [0.0]  # the decoder knows of the flips
    # this one does not
    assert Run(leaky(flipped, Decoder(folded(text))), 0).known(1).tolist() == [1.0]
    # A leak that happens in every shot, or a random detector: f(0) is something in between.
    assert Run(leaky(text.replace(start, f"{start}\nLEAKAGE(1) 0")), 0).known(1).tolist() == []
    random = "R 0 1\nH 0\nLEAKAGE(0.1) 1\nM 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    assert Run(leaky(random, Believes()), 0).known(1).tolist() == []
    # this decoder does not care about the detector
    assert Run(leaky(random, NothingToDecode(1)), 0).known(1).tolist() == [0.0]


@pytest.mark.parametrize("certain", ["LEAKAGE(1) 0", "X_ERROR(1) 0", "X_ERROR(0.5) 0"])
def test_noise_that_always_happens(certain):
    text = leaky_repetition(rounds=1).replace("R 0 1 2 3 4", f"R 0 1 2 3 4\n{certain}")
    e = leaky(text)
    ler = rates(leakage_law(text), e.decoder)[1]
    for method in (monte_carlo, stratified, ladder):
        agrees(method(e, shots=200_000, seed=5), ler)


def test_a_circuit_without_leakage_is_an_ordinary_experiment():
    circuit = repetition(3, 3, 0.02)
    truth = exact(Experiment(circuit)).ler
    e = LeakageExperiment(circuit)
    # `Experiment` leaves out faults that flip nothing
    assert e.total_rate > Experiment(circuit).total_rate
    for method in (monte_carlo, stratified, ladder):
        agrees(method(e, shots=200_000, seed=6), truth)


def test_methods_that_need_to_know_all_fault_sets_refuse():
    e = leaky(leaky_repetition())
    for method in (exact, min_weight):
        with pytest.raises(ValueError):
            method(e) if method is exact else method(e, shots=1000)


def test_cross_check():
    """One report in a hundred finds a disagreement by chance, and the time decides about the shots.

    So there are three tries. A method that is wrong fails in all of them.
    """
    methods = {"monte_carlo", "stratified", "ladder", "importance", "splitting"}
    e, reports = leaky(leaky_repetition(p=0.02, leak=0.02)), []
    for seed in range(3):
        reports.append(cross_check(e, seconds=4, seed=seed))
        if reports[-1].consistent and set(reports[-1].estimates) == methods:
            return
    pytest.fail("\n\n".join(report.verdict for report in reports))


def test_worker_processes_give_the_same_result():
    text = leaky_repetition(heralds=True, rounds=1)
    options = {"postselect": (1,), "leaked_one": 0.7}
    alone = leaky(text, **options)
    with leaky(text, workers=2, **options) as team:
        for method in (monte_carlo, stratified):
            assert (
                method(alone, shots=100_000, seed=7).ler == method(team, shots=100_000, seed=7).ler
            )


def test_the_decoder():
    text = leaky_repetition()
    e = leaky(text)
    assert e.decoder.name == "PyMatching"
    matching = Matching.from_detector_error_model(
        stim.Circuit(folded(text)).detector_error_model(decompose_errors=True)
    )
    given = (
        e.draw(np.random.default_rng(8), 20_000),
        np.full(5000, 4),
        np.arange(5000, dtype=np.uint64),
    )
    for decoder in (
        matching,
        Decoder(folded(text)),
        "pymatching",
        Matching.from_detector_error_model,
    ):
        assert (leaky(text, decoder).fails(*given) == e.fails(*given)).all()
    with pytest.raises(ValueError, match="other detectors or observables"):
        leaky(text, Decoder(repetition(3, 3, 0.01)))
    with pytest.raises(ValueError, match="postselect names a detector"):
        leaky(text, postselect=(100,))
    with pytest.raises(ValueError, match="no observable"):
        leaky("R 0\nLEAKAGE(0.1) 0\nM 0\nDETECTOR rec[-1]")
    # If all detectors discard, nothing is decoded.
    everything = leaky(text, postselect=range(e.model.num_detectors))
    assert everything.decoder.name == "NothingToDecode"
    _, ler = rates(leakage_law(text), everything.decoder, everything.postselect)
    agrees(stratified(everything, shots=100_000, seed=9), ler)


def test_a_decoder_that_guesses():
    """If the answer to the same detectors is not always the same, plain Monte Carlo that remembers
    nothing is right.
    """
    text, rng = leaky_repetition(rounds=1), np.random.default_rng(13)
    matching = Matching.from_detector_error_model(
        stim.Circuit(folded(text)).detector_error_model(decompose_errors=True)
    )

    class GivesUp:
        def decode_batch(self, shots):
            return matching.decode_batch(shots) * (rng.random((len(shots), 1)) > 0.3)

    ler = [
        rates(leakage_law(text), Decoder(folded(text), decoder))[1]
        for decoder in (matching, NothingToDecode(1))
    ] @ np.array([0.7, 0.3])
    agrees(
        monte_carlo(
            leaky(text, Decoder(folded(text), GivesUp(), remember=False)), shots=200_000, seed=13
        ),
        ler,
    )


def test_detectors_of_the_other_basis_are_not_shown_to_matching():
    """Matching refuses events at detectors that no error of its model flips.

    Leaked qubits can flip them.
    """
    text = (
        "R 0 1 2\nLEAKAGE(0.2) 1\nX_ERROR(0.1) 0\nM 0 1 2\nDETECTOR rec[-3]\nDETECTOR "
        "rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-3]"
    )
    text += "\nHERALD_LEAKAGE_EVENT 1\nDETECTOR rec[-1]"
    e = leaky(text)
    assert e.sees.tolist() == [True, False, False]
    assert monte_carlo(e, shots=10_000).ler == 0


def test_heralds_that_the_decoder_does_not_know():
    """Detectors that only leaks can flip have no place in the decoder's model.

    They must not disturb any decoder.
    """
    text = leaky_repetition(rounds=1, heralds=True)
    law = leakage_law(text)
    for decoder in (None, "correlated", "bposd"):
        e = leaky(text, decoder)
        assert not e.sees[:3].any()
        agrees(monte_carlo(e, shots=100_000, seed=12), rates(law, e.decoder)[1])


def test_detectors_that_no_error_of_the_model_explains():
    """A repetition code on a ring: every error flips two checks.

    A leaked qubit also disturbs one check alone, and the decoder has no answer.
    """
    text = "R 0 1 2 3 4 5\nX_ERROR(0.02) 0 2 4\nLEAKAGE(0.02) 0 2 4\n"
    for pairs in ("0 1 2 3 4 5", "2 1 4 3 0 5"):
        text += f"CX {pairs}\nLEAKAGE_INTERACTION(0.3, 0, 0, 0) {pairs}\n"
    text += (
        "M 1 3 5\nDETECTOR rec[-1]\nDETECTOR rec[-2]\nDETECTOR rec[-3]\nM 0 2 "
        "4\nOBSERVABLE_INCLUDE(0) rec[-3]"
    )
    for decoder in (None, "correlated", "bposd"):
        with pytest.raises(
            ValueError,
            match="the decoder refuses a shot .* Leaked qubits .* pass a decoder for an error model with more errors",
        ):
            monte_carlo(leaky(text, decoder), shots=10_000)
    advice = Decoder(folded(text).replace("M 1 3 5", "X_ERROR(0.003) 1 3 5\nM 1 3 5"))
    assert 0.005 < monte_carlo(leaky(text, advice), shots=10_000).ler < 0.03


def test_a_matrix_that_nobody_uses_is_reported():
    """Somebody who forgets the instruction would think that the pulse does nothing."""
    text = "R 0\nLEAKAGE(0.1) 0\n{}M 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    with pytest.warns(
        UserWarning, match=r"matrix 'back', but there is no LEVEL_TRANSITION\[back\]"
    ):
        experiment(text.format(""), transitions={"back": repump(1, 0)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert (
            monte_carlo(
                experiment(
                    text.format("LEVEL_TRANSITION[back] 0\n"), transitions={"back": repump(1, 0)}
                ),
                shots=1000,
            ).ler
            == 0
        )


def test_a_circuit_of_qccd():
    """All methods on the d = 3 surface code of the QCCD project.

    Clifft found 411 failures in 700,000 shots with this decoder.
    """
    text = gzip.decompress((DATA / "leakage_surface3.clifft.gz").read_bytes()).decode()
    e = experiment(text, transitions={"repump_0": repump(0.78, 0.10)})
    clifft, error = 411 / 700_000, np.sqrt(411) / 700_000
    results = [
        monte_carlo(e, shots=1_000_000),
        stratified(e, shots=60_000),
        ladder(e, shots=100_000),
    ]
    for result in results:
        assert abs(result.ler - clifft) < 4 * np.hypot(error, result.std_err)
        assert result.rel_err < 0.1
    # At a tenth of the noise, two methods that have little in common.
    a, b = (result.at(0.1) for result in results[1:])
    assert abs(a.ler - b.ler) < 4 * np.hypot(a.std_err, b.std_err)


def test_the_two_samplers_agree():
    """The same circuit through LeakageSampler and, because of two T gates without effect, through
    NearCliffordSampler.
    """
    text = leaky_repetition(rounds=1, heralds=True)
    first, second = leaky(text), leaky(f"{text}\nT 0\nT_DAG 0")
    assert (type(first.model), type(second.model)) == (LeakageModel, NearCliffordModel)
    assert first.total_rate == pytest.approx(second.total_rate)
    shots, rng = 60_000, np.random.default_rng(10)
    for n in (1, 2, 4):
        failed = [
            e.fails(
                e.draw(rng, n * shots), np.full(shots, n), rng.integers(0, 2**64, shots, np.uint64)
            ).sum()
            for e in (first, second)
        ]
        assert abs(failed[0] - failed[1]) < 4 * np.sqrt(sum(failed)), n


def test_long_runs_in_parts():
    """`failures` samples about 16 MB at a time.

    Together the parts are the shots of a single call.
    """
    e = leaky(
        "R 0 1\nLEAKAGE(0.002) 0\nX_ERROR(0.001) 1\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) "
        "rec[-1] rec[-2]"
    )
    shots, first = 5_000_000, 2 * e.chunk_shots
    both = np.column_stack(e.model.sample(shots, 12, first))
    rows = e._nonzero_rows(shots, 12, first, 1).view(np.uint8)
    assert (rows[:, :2] == both[both.any(axis=1)]).all() and not rows[:, 2:].any()


def test_strata_add_up():
    """sum over n of Pois(n) f(n) from shots with prescribed numbers of events, against plain
    sampling.
    """
    e, rng, shots = leaky(leaky_repetition(p=0.03, leak=0.03)), np.random.default_rng(11), 40_000
    weights = poisson_weights(e.total_rate, 12)
    f = [
        e.fails(
            e.draw(rng, n * shots), np.full(shots, n), rng.integers(0, 2**64, shots, np.uint64)
        ).mean()
        for n in range(13)
    ]
    failures, kept = e.failures(1_000_000, 12)
    assert kept == 1_000_000
    assert abs(weights @ f - failures / kept) < 4 * np.sqrt(failures) / kept + weights[
        -1
    ] + 4 * np.sqrt((weights**2 * np.array(f)).sum() / shots)
