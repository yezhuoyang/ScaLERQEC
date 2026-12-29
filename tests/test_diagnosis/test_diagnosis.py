"""The diagnosis against exact numbers: its budget is a derivative, its what-ifs are other
experiments, and its cores cannot be smaller.
"""

import json
import pickle
import re
from dataclasses import replace

import numpy as np
import pytest
import stim

from scalerqec import Program, SD6NoiseModel, codes, diagnose, logical_error_rate
from scalerqec.auto import Answer
from scalerqec.curves import per_round
from scalerqec.diagnosis import (
    CORES,
    Change,
    Diagnosis,
    Part,
    _clear,
    _ends,
    _part,
    _percent,
    _possible,
)
from scalerqec.inputs import experiment
from scalerqec.places import Places
from scalerqec.rare.estimate import Z95
from scalerqec.rare.exact import Exact
from scalerqec.rare.failures import Sample, failing_shots, kept_shots
from scalerqec.rare.monte_carlo import monte_carlo
from scalerqec.rare.strata import TooLittleTime
from tests.test_rare.small import Lookup, coin_toss, exclusive, repetition, surface


def tagged(circuit):
    """The circuit with a name for the noise after gates and for that before measurements.

    The rest is called other.
    """
    names = {"DEPOLARIZE2": "gate", "X_ERROR": "flip", "DEPOLARIZE1": "other"}
    return stim.Circuit(
        re.sub(
            r"(DEPOLARIZE2|X_ERROR|DEPOLARIZE1)\(",
            lambda m: f"{m[1]}[{names[m[1]]}](",
            str(circuit.flattened()),
        )
    )


def changed(circuit, factors):
    """The circuit after a change of the rates: a channel that would happen `a` times as long."""
    size = {"DEPOLARIZE2": 16 / 15, "DEPOLARIZE1": 4 / 3, "X_ERROR": 2.0}
    noisy = stim.Circuit()
    for op in circuit:
        if op.name in size:
            p = op.gate_args_copy()[0]
            noisy.append(
                op.name,
                op.targets_copy(),
                -np.expm1(factors.get(op.tag, 1.0) * np.log1p(-size[op.name] * p)) / size[op.name],
            )
        else:
            noisy.append(op)
    return noisy


def ler(circuit, factors, decoder, postselect):
    """Exactly, for the decoder of the circuit without the change."""
    referee = Exact(experiment(changed(circuit, factors), decoder=decoder, postselect=postselect))
    return referee.ler(1.0), referee.acceptance(1.0)


@pytest.fixture(scope="module", params=["plain", "post-selected"])
def small(request):
    circuit = tagged(repetition(3, 3, 0.02))
    postselect = [2, 5] if request.param == "post-selected" else []
    e = experiment(circuit, postselect=postselect)
    return circuit, e.decoder, postselect, diagnose(e, seconds=8, seed=11)


def test_the_budget_is_the_derivative(small):
    circuit, decoder, postselect, report = small
    assert {part.name for part in report.budget} == {"gate", "flip", "other"}
    step, total = 1e-3, 0.0
    for part in report.budget:
        up, down = (ler(circuit, {part.name: 1 + s}, decoder, postselect)[0] for s in (step, -step))
        slope = np.log(up / down) / (2 * step)
        total += slope
        assert part.error < 0.04 and abs(part.power - slope) < 5 * part.error
    assert abs(report.power - total) < 5 * report.error
    assert np.isclose(sum(part.power for part in report.budget), report.power) and np.isclose(
        sum(part.share for part in report.budget), 1
    )


def test_all_other_sums_agree(small):
    report = small[-1]
    for parts in report.qubits, report.rounds, report.steps:
        assert np.isclose(sum(part.power for part in parts), report.power)
        assert np.isclose(sum(part.in_cores for part in parts), 1)
    assert np.isclose(report.cells.sum(), 1) and np.isclose(sum(report.sizes.values()), 1)
    assert np.allclose(report.cells.sum(axis=0), [part.in_cores for part in report.rounds])


@pytest.mark.parametrize(
    "factors",
    [{"gate": 0.5}, {"flip": 0.0}, {"other": 1.7}, {"gate": 0.3, "flip": 1.4, "other": 0.8}],
)
def test_what_if_is_another_experiment(small, factors):
    circuit, decoder, postselect, report = small
    now, kept = ler(circuit, {}, decoder, postselect)
    there, then_kept = ler(circuit, factors, decoder, postselect)
    change = report.what_if(factors)
    assert change.reliable and change.error < 0.1
    assert abs(change.factor / (there / now) - 1) < 5 * change.error
    assert np.isclose(change.ler, change.factor * report.answer.ler) and float(change) == change.ler
    if postselect:
        assert abs(change.kept - then_kept) < 0.01 and kept < 1
    else:
        assert change.kept is None


@pytest.mark.parametrize("factors", [{"gate": 0.5}, {"other": 1.7}])
def test_the_interval_of_a_change_is_fair(small, factors):
    """It has the error of the logical error rate before the change, too. That of the factor is much smaller here: an
    interval with it alone would miss the truth in most runs.
    """
    circuit, decoder, postselect, report = small
    e = experiment(circuit, decoder=decoder, postselect=postselect)
    truth, runs = ler(circuit, factors, decoder, postselect)[0], 200
    hits = alone = 0
    for seed in range(runs):
        answer = monte_carlo(e, failures=100, seed=seed)
        sample = failing_shots(e, size=1000, seed=seed)
        kept = kept_shots(e, size=1000, seed=seed) if postselect else None
        change = replace(report, answer=answer, sample=sample, kept=kept).what_if(factors)
        assert change.error < 0.6 * change.rel_err and change.low < change.ler < change.high
        hits += change.low <= truth <= change.high
        alone += abs(np.log(change.ler / truth)) < Z95 * change.error
    assert 0.9 * runs <= hits and alone < 0.7 * runs


def test_the_error_of_a_change():
    """By hand: 10 % and 5 % of the logarithms, and what cannot be known."""
    low, high = 0.01 / np.exp(0.1 * Z95), 0.01 * np.exp(0.1 * Z95)
    change = Change.of((0.01, low, high), 0.5, 0.05, None)
    assert change.ler == 0.005 and change.error == 0.05
    assert change.rel_err == pytest.approx(np.hypot(0.1, 0.05))
    assert change.high / change.ler == pytest.approx(change.ler / change.low)
    assert "0.005 [0.004, 0.0062] (times 0.5, +- 5 %)" == str(change)
    exact = Change.of((0.01, 0.01, 0.01), 0.5, 0.0, 0.9)
    assert exact.low == exact.high == 0.005 and exact.rel_err == 0 and "keeps 90 %" in str(exact)
    few = Change.of((0.01, 0.0, 0.05), 0.5, 0.05, None)
    assert few.low == 0 and few.high > 0.025 and few.rel_err == np.inf
    for nothing in (
        Change.of((0.01, low, high), 0.0, np.inf, None),
        Change.of((0.3, 0.2, 0.4), 9, np.inf, None),
    ):
        assert (nothing.low, nothing.high) == (0, 1) and not nothing.reliable
    assert Change.of((0.3, 0.2, 0.4), 3, 0.1, None).high == 1


def test_the_change_of_a_round():
    """The interval is that of the rate for a round, and near 1/2 the error of the factor grows."""

    def per(ler):
        return per_round(ler, 10)

    small, large = (
        Change.of((x, 0.9 * x, 1.1 * x), 1.2, 0.02, None).part(per, per(x)) for x in (0.001, 0.4)
    )
    assert small.ler == per(0.0012) and small.factor == pytest.approx(1.2, rel=0.001)
    assert small.error == pytest.approx(0.02, rel=0.01) and small.rel_err == pytest.approx(
        0.055, rel=0.1
    )
    assert large.error > 0.05 and large.low < large.ler < large.high
    assert Change.of((0.01, 0.009, 0.011), 0.0, np.inf, None).part(per, per(0.01)).ler == 0


def test_what_if_nothing_changes(small):
    report = small[-1]
    same, a = report.what_if(1.0), report.answer
    assert abs(same.factor - 1) < 1e-12 and same.error == 0
    assert same.low == pytest.approx(a.low) and same.high == pytest.approx(a.high)
    assert report.what_if(0.0).factor == 0


def test_what_if_refuses(small):
    report = small[-1]
    with pytest.raises(ValueError, match="no noise with the name 'gates': the kinds are"):
        report.what_if({"gates": 0.5})
    for wrong in -1.0, np.nan, np.inf:
        with pytest.raises(ValueError, match="must be numbers that are not negative"):
            report.what_if({"gate": wrong})
    with pytest.raises(TypeError, match="a number, or factors"):
        report.what_if(["gate"])
    assert "run the changed noise itself" in str(report.what_if(30.0))


@pytest.mark.parametrize(
    "make",
    [lambda: surface(3, 2, 0.01), lambda: exclusive(3, 3, 0.03), lambda: coin_toss(3, 3, 0.03)],
    ids=["surface", "exclusive", "coins"],
)
def test_no_fault_of_a_core_can_be_spared(make):
    from scalerqec.diagnosis import _cores

    e = experiment(make())
    sample = failing_shots(e, size=400, seconds=5, seed=3)
    cores = _cores(e, sample, 5.0, np.random.default_rng(3))
    assert len(cores) >= 100
    assert e.fails(cores.events, cores.counts, cores.seeds).all()
    for i in range(100):
        events = cores.events[cores.shot(i)]
        for j in range(len(events)):
            seeds = None if cores.seeds is None else cores.seeds[i : i + 1]
            assert not e.fails(np.delete(events, j), np.array([len(events) - 1], np.uint32), seeds)[
                0
            ]


def happens(circuit, faults):
    """The detectors and the observables that Stim finds flipped if exactly these faults are put
    into the circuit.
    """
    shot, last = stim.Circuit(), 0
    for fault in faults:  # in the order of time
        shot += circuit[last : fault.line]
        for q, letter in zip(fault.qubits, fault.pauli):
            shot.append(letter, [q])
        last = fault.line
    return (shot + circuit[last:]).without_noise().reference_detector_and_observable_signs()


def test_patterns_say_what_really_fails():
    """The examples are put into the circuit fault by fault, and Stim and PyMatching judge."""
    e = experiment(codes.surface_code(3).memory(3), noise=SD6NoiseModel(0.003))
    report = diagnose(e, seconds=5)
    assert abs(sum(p.share for p in report.patterns) - 1) < 0.2 and [
        p.share for p in report.patterns
    ] == sorted((p.share for p in report.patterns), reverse=True)
    circuit = report.places.circuit
    for pattern in report.patterns[:10]:
        assert sum(pattern.kinds.values()) == pattern.size
        example = pattern.examples[0]
        assert len(example.faults) == pattern.size and 0 < example.share <= pattern.share
        fired, flipped = happens(circuit, example.faults)
        wrong = e.decoder.mistakes(
            np.packbits(fired, bitorder="little")[None],
            np.packbits(flipped, bitorder="little")[None],
        )
        assert tuple(np.flatnonzero(fired).tolist()) == example.detectors
        assert wrong[0, 0] == 1 and pattern.observables == (0,) == example.observables


def test_patterns_of_many_observables_do_not_split():
    """A code with 2 observables: a kind of failure stays one, whichever of them is wrong."""
    e = experiment(codes.toric_code(3).memory(2), noise=SD6NoiseModel(0.005))
    report = diagnose(e, seconds=5)
    kinds = [tuple(sorted(p.kinds.items())) for p in report.patterns]
    assert len(kinds) == len(set(kinds))
    assert any(len(p.observables) > 1 for p in report.patterns)
    for pattern in report.patterns:
        assert {k for x in pattern.examples for k in x.observables} <= {*pattern.observables}


def test_rare_failures_have_the_same_law():
    """The sample of `splitting` against that of ordinary shots, where both work."""
    from scalerqec.rare import failures

    e = experiment(codes.surface_code(3).memory(2), noise=SD6NoiseModel(0.004))
    places = Places(e)
    plain = failing_shots(e, size=8000, seconds=10)
    before, failures.ENOUGH = failures.ENOUGH, 10**9
    try:
        rare = failing_shots(e, size=8000, seconds=8, seed=2)
    finally:
        failures.ENOUGH = before
    assert plain.method == "monte_carlo" and rare.method == "splitting"
    share = places.share(places.kind, len(places.kinds))
    (a, da), (b, db) = plain.faults(share), rare.faults(share)
    assert (np.abs(a - b) < 5 * np.hypot(da, db)).all() and db.max() < 0.1
    assert np.allclose(plain.mean(plain.total(share.toarray()[:, 0])), [[a[0]], [da[0]]])
    assert np.isclose(rare.weights.sum(), 1) and rare.effective <= len(rare)


def test_a_fault_that_is_enough_alone():
    circuit = stim.Circuit(
        "R 0 1\nX_ERROR(0.01) 0 1\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    )
    report = diagnose(circuit, seconds=2)
    assert report.sizes == {1: 1.0} and "not fault-tolerant" in str(report)
    assert abs(report.power - 1) < 0.05


def test_programs_bring_their_blocks():
    p, code = Program(), codes.surface_code(3)
    a, b = p.block(code, "0", "busy"), p.block(code, "0", "short")
    p.idle(1)
    p.measure(b, "Z")
    p.idle(5)
    p.measure(a, "Z")
    report = diagnose(p, noise=SD6NoiseModel(0.004), seconds=4)
    assert [part.name for part in report.blocks] == ["busy", "short"] and report.blocks[
        0
    ].share > 0.7
    assert np.isclose(sum(part.power for part in report.blocks), report.power)
    assert "Among the blocks, most of the error budget belongs to busy" in str(report)
    other = diagnose(p, noise=SD6NoiseModel(0.004), seconds=2, blocks={"left": range(9)})
    assert [part.name for part in other.blocks] == ["left"] and other.blocks[0].share < 1
    with pytest.raises(ValueError, match="a qubit that does not exist: the circuit has 34"):
        diagnose(p, noise=SD6NoiseModel(0.004), seconds=2, blocks={"left": [99]})


def test_an_answer_explains_itself():
    answer = logical_error_rate(
        codes.surface_code(3).memory(2), noise=SD6NoiseModel(0.004), seconds=2
    )
    report = answer.diagnose(seconds=2)
    assert isinstance(report, Diagnosis) and report.answer is answer and len(report.sample) >= 200
    for lost in answer.at(0.5), pickle.loads(pickle.dumps(answer)):
        with pytest.raises(ValueError, match="does not know its circuit any more"):
            lost.diagnose()
    e = experiment(repetition(3, 2, 0.02))
    assert (
        logical_error_rate(e, seconds=1).diagnose(seconds=1).places.circuit
        == stim.Circuit(e.text).flattened()
    )


def test_everything_can_be_written_down(small, tmp_path):
    report = small[-1]
    data = json.loads(report.to_json())
    assert data == json.loads(json.dumps(report.to_dict()))
    assert data["format"] == "scalerqec diagnosis 1" and data["ler"]["value"] == report.answer.ler
    assert (data["ler"]["kept"] is None) == (report.kept is None)
    assert (
        len(data["detectors"]) == report.places.circuit.num_detectors and len(data["qubits"]) == 5
    )
    assert (
        {row["name"] for row in data["budget"]}
        == {"gate", "flip", "other"}
        == set(data["reweight"]["kinds"])
    )
    assert abs(sum(x for *_, x in data["cells"]) - 1) < 1e-3
    path = report.save(tmp_path / "report.json")
    assert json.loads(path.read_text(encoding="utf-8")) == data
    assert report.save(tmp_path / "report.txt").read_text(encoding="utf-8").strip() == str(report)
    with pytest.raises(ValueError, match="as .html, .json or .txt, not as '.pdf'"):
        report.save(tmp_path / "report.pdf")


def test_the_page_can_compute_what_ifs(small):
    """The sliders use the numbers in `reweight`: they must give what `what_if` says."""
    report = small[-1]
    data = json.loads(report.to_json())["reweight"]
    factors = {"gate": 0.5, "flip": 1.2, "other": 1.0}
    each = np.array(data["mixtures"]) @ [factors[name] for name in data["kinds"]]

    def mean(shots):
        return np.mean([np.prod(each[faults]) for faults in shots["faults"]])

    less = float(np.array(data["rates"]) @ (each - 1))
    factor = mean(data["failing"]) / (np.exp(less) if report.kept is None else mean(data["kept"]))
    assert abs(factor / report.what_if(factors).factor - 1) < 0.05


def test_detectors(small):
    circuit, _, postselect, report = small
    fired = circuit.compile_detector_sampler(seed=3).sample(200_000).mean(axis=0)
    assert np.abs(report.detectors[:, 0] - fired).max() < 0.004
    assert (report.detectors[postselect, 1] == 0).all()
    others = np.delete(report.detectors, postselect, axis=0)
    assert (others[:, 1] > others[:, 0]).all()


def test_detectors_that_the_decoder_does_not_look_at():
    """Matching for logical Z ignores the X checks.

    They fire in the failing shots as Stim says, and coins are coins.
    """
    e = experiment(codes.surface_code(3).memory(3), noise=SD6NoiseModel(0.01))
    report, decoder = diagnose(e, seconds=5), e.decoder
    assert 0 < e.sees.sum() < len(e.sees)
    det, obs = (
        stim.Circuit(e.text)
        .compile_detector_sampler(seed=5)
        .sample(200_000, bit_packed=True, separate_observables=True)
    )
    failed = decoder.mistakes(det, obs)[:, 0] > 0
    det = np.unpackbits(det, axis=1, count=len(e.sees), bitorder="little")
    assert (
        np.abs(report.detectors - np.stack([det.mean(axis=0), det[failed].mean(axis=0)], 1)).max()
        < 0.05
    )
    coins = diagnose(coin_toss(3, 3, 0.02), seconds=2)
    assert (coins.detectors[coins.places.coins] == 0.5).all() and len(coins.places.coins) > 0


def test_what_cannot_be_explained():
    never = "R 0 1\nX_ERROR(0.01) 1\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    with pytest.raises(ValueError, match="nothing to explain"):
        diagnose(never, seconds=1)
    with pytest.raises(ValueError, match="leakage and rotations such as T are not supported yet"):
        diagnose("R 0\nLEAKAGE(0.01) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", seconds=1)
    for wrong in 0, -1, np.inf, "a":
        with pytest.raises(ValueError, match="seconds must be a positive number"):
            diagnose(repetition(3, 2, 0.01), seconds=wrong)
    # so rare that a fast machine finds none, too
    slow = experiment(codes.surface_code(13).memory(13), noise=SD6NoiseModel(1e-6))
    with pytest.raises(
        TooLittleTime,
        match="a diagnosis needs about .* give it more time or use stronger noise, because there were 0 among",
    ):
        from scalerqec.diagnosis import examine

        examine(slow, Answer(1e-12, 1e-13, 1e-11, method="ladder"), 0.2)


def test_post_selection_that_keeps_nothing():
    e = experiment(
        "R 0 1\nX_ERROR(1) 1\nX_ERROR(0.1) 0\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) "
        "rec[-2]",
        decoder=Lookup(1, 1, 0),
        postselect=[0],
    )
    with pytest.raises(ValueError, match="kept only 0 of"):
        kept_shots(e, seconds=0.3)


def test_worker_processes_find_the_same():
    circuit = codes.surface_code(3).memory(3)
    one, two = (
        diagnose(circuit, noise=SD6NoiseModel(0.003), seconds=5, workers=w, seed=4) for w in (1, 2)
    )
    for a, b in zip(
        sorted(one.budget, key=lambda x: x.name), sorted(two.budget, key=lambda x: x.name)
    ):
        assert abs(a.power - b.power) < 5 * np.hypot(a.error, b.error)
    assert one.cores == two.cores == CORES


def test_a_large_change_is_not_trusted():
    """The sample has no shots with many more faults than its own.

    The error of a what-if must allow for them: against simulations with the same decoder.
    """
    from scalerqec import logical_error_rate
    from scalerqec.inputs import experiment

    ideal = codes.surface_code(5).memory(5)
    decoder = experiment(ideal, noise=SD6NoiseModel(0.002)).decoder
    found = diagnose(ideal, noise=SD6NoiseModel(0.002), seconds=15, seed=5)
    base, errors = found.answer.rel_err, []
    for times in 0.5, 2.0, 3.0, 4.0, 8.0:
        change = found.what_if(times)
        true = logical_error_rate(
            ideal,
            noise=SD6NoiseModel(0.002 * times),
            decoder=decoder,
            seconds=5,
            rel_err=0.03,
            method="monte_carlo",
            check=False,
        )
        assert (
            abs(np.log(change.ler / true.ler))
            < 4.5 * np.hypot(np.hypot(change.error, base), true.rel_err) + 0.05
        ), times
        errors.append(change.error)
    assert (
        errors[1] < 0.1
        and found.what_if(2.0).reliable
        and errors == sorted(errors[:1]) + sorted(errors[1:])
    )
    assert not found.what_if(8.0).reliable and "too large for the sample" in str(found.what_if(8.0))


@pytest.mark.parametrize("d, basis", [(3, "Z"), (5, "X")])
def test_the_smallest_logical_error(d, basis):
    """Its faults are put into the circuit: no detector fires, and the logical outcome flips."""
    places = Places(experiment(codes.surface_code(d).memory(3, basis), noise=SD6NoiseModel(0.003)))
    faults, observables = places.undetected()
    fired, flipped = happens(places.circuit, faults)
    assert (
        len(faults) == d and observables == (0,) and not fired.any() and flipped.tolist() == [True]
    )
    assert [f.line for f in faults] == sorted(f.line for f in faults)


def test_the_smallest_logical_error_and_post_selection():
    # there is none
    assert (
        Places(
            experiment(
                stim.Circuit("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
            )
        ).undetected()
        is None
    )
    two = stim.Circuit(
        "X_ERROR(0.1) 0 1\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-2]"
    )
    kept = diagnose(two, postselect=["L1"], seconds=1)
    assert kept.smallest is None or kept.smallest[1] == (0,)  # an error that flips L1 is discarded
    p, code = Program(), codes.surface_code(2)
    a = p.block(code, "0")
    p.idle(1)
    p.measure(a, "Z")
    p.postselect("detectors")
    report = diagnose(p, noise=SD6NoiseModel(0.01), seconds=1)
    assert (
        len(report.smallest[0]) == 2
        and report.to_dict()["smallest"]["observables"] == [0]
        and "no decoder can" not in report.findings[0]
    )


def test_findings_say_what_a_decoder_could_do():
    """The order of the gates decides how many faults are a logical error, and the decoder how many
    it can correct.
    """
    code, swap = codes.surface_code(5), np.array([0, 1, 3, 2, 4])
    bad = diagnose(
        code.memory(5, schedule=tuple(swap[s] for s in code.schedule)),
        noise=SD6NoiseModel(0.003),
        seconds=5,
    )
    assert (
        "of the failures need only 2 faults" in bad.findings[0]
        and "3 faults can be a logical error that no detector notices, so no decoder can always correct 2."
        in bad.findings[0]
    )
    good = diagnose(code.memory(5), noise=SD6NoiseModel(0.003), seconds=5)
    assert ("5 faults can be a logical error" in good.findings[0]) == (min(good.sizes) >= 3)

    class Forgetful:  # a decoder that never corrects anything
        def compile_decoder_for_dem(self, dem):
            return self

        def decode_shots_bit_packed(self, bit_packed_detection_event_data):
            return np.zeros((len(bit_packed_detection_event_data), 1), np.uint8)

    lazy = diagnose(code.memory(5), noise=SD6NoiseModel(0.003), seconds=5, decoder=Forgetful())
    assert (
        "The smallest logical error that was found has 5 faults, so another decoder might correct "
        "1 fault." in lazy.findings[0]
    )


def test_the_ends_of_an_experiment_are_pointed_out():
    assert (
        _ends((0.3, 0.1, 0.1, 0.5))
        == []
        == _ends((0.2, 0.2, 0.2, 0.2, 0.2))
        == _ends((0.05, 0.23, 0.22, 0.23, 0.22, 0.05))
    )
    assert _ends((0.1, 0.1, 0.1, 0.1, 0.6))[0].startswith(
        "The last round has 60 % of the error budget, and one in the middle 10 %"
    )
    assert _ends((0.35, 0.1, 0.1, 0.1, 0.35))[0].startswith(
        "The first round has 35 % and the last round has 35 %"
    )


def test_errors_are_easy_to_read():
    assert [_percent(x) for x in (0.004, 0.02, 0.0949, 0.12, 0.5)] == ["0.4", "2", "9", "12", "50"]


def test_parts_are_easy_to_read():
    assert [_part(x) for x in (1.0, 0.9999, 0.996, 0.47, 0.012, 0.0021, 0.00004)] == [
        "100",
        "more than 99",
        "more than 99",
        "47",
        "1",
        "0.2",
        "0.004",
    ]


class Known:
    """As much of a diagnosis as `_clear` and `_possible` look at."""

    def __init__(self, effective, smallest=0):
        self.sample = type("Sample", (), {"effective": effective})
        self.smallest = ((None,) * smallest, (0,))
        self.answer = type("Answer", (), {"postselect": ()})


def test_sentences_have_the_right_number():
    assert "another decoder might correct 1 fault." in _possible(Known(100, 3), 1)
    assert "another decoder might correct 2 faults." in _possible(Known(100, 5), 2)
    assert " 1 fault can be a logical error" in _possible(Known(100, 1), 1)
    assert " 3 faults can be a logical error" in _possible(Known(100, 3), 2)


def test_a_small_sample_names_no_qubit():
    """The same powers mean something with 5000 shots and nothing with 40."""

    def part(name, power, error=0.01):
        return Part(name, 0.01, power, error, power, power)

    parts = [part(str(q), 0.1) for q in range(8)] + [part("8", 0.4)]
    assert [x.name for _, x in _clear(Known(5000), parts, 2)] == ["8"]
    assert _clear(Known(40), parts, 2) == []
    assert _clear(Known(5000), [*parts[:8], part("8", 0.4, 0.1)], 2) == []
    assert _clear(Known(5000), [*parts[:8], part("8", 0.14)], 2) == []


def test_a_qubit_with_hardly_any_influence_is_not_named():
    """In a factory with a thousand qubits some have many times the influence of others, and together
    they still have less than one percent of the error budget.
    """

    def parts(share):
        usual = [Part(str(q), 0.01, 0.01, 0.001, 0.0005, 0.0005) for q in range(8)]
        return [*usual, Part("8", 0.01, 0.1, 0.001, share, share)]

    assert _clear(Known(5000), parts(0.005), 2) == []
    assert [x.name for _, x in _clear(Known(5000), parts(0.015), 2)] == ["8"]


def test_splitting_does_not_claim_more_shots_than_it_has():
    """Shots with common ancestors: a hundred copies of each of 16 shots are 16 shots."""
    rng = np.random.default_rng(0)
    copies = np.repeat(rng.integers(1, 9, 16), 100)
    fresh = rng.integers(1, 9, 1600)

    def sample(counts, method):
        family = np.repeat(np.arange(16), 100)
        events = np.zeros(counts.sum(), np.uint32)
        return Sample(events, counts, None, np.full(1600, 1 / 1600), family, method)

    assert 8 < sample(copies, "splitting").effective < 32
    assert sample(fresh, "splitting").effective > 400
    assert np.isclose(sample(fresh, "monte_carlo").effective, 1600)


@pytest.fixture(scope="module")
def five():
    """A circuit with the same noise everywhere, instruction by instruction."""
    return SD6NoiseModel(0.003).apply(codes.surface_code(5).memory(5)).flattened()


def text(circuit):
    return " ".join(diagnose(circuit, seconds=8).findings)


def test_equal_noise_names_nothing(five):
    assert not re.search("Some (qubits|pairs)|Round|Step", text(five))


def test_a_block_that_matters_more_has_no_bad_qubits():
    """All failures come from one of two blocks. That is no difference between its qubits."""
    p = Program()
    a, b = p.block(codes.surface_code(3), "0"), p.block(codes.surface_code(3), "+")
    p.surgery("ZZ", a, b, rounds=3)
    p.measure(a, "Z")
    p.measure(b, "X")
    report = diagnose(p, noise=SD6NoiseModel(0.003), seconds=4)
    assert report.blocks[0].share > 0.8
    assert not re.search("Some (qubits|pairs)", " ".join(report.findings))


def test_a_bad_coupler_is_named(five):
    circuit = stim.Circuit()
    for op in five:
        circuit.append(op)
        if op.name == "CX" and any({a.value, b.value} == {23, 48} for a, b in op.target_groups()):
            circuit.append("DEPOLARIZE2", [23, 48], 0.05)
    said = text(circuit)
    assert "Some pairs of qubits matter more than others: 23-48" in said


def test_a_bad_step_and_a_bad_round_are_named(five):
    """More noise in the same step of all rounds, and more noise in one round."""
    step, once, tick = stim.Circuit(), stim.Circuit(), 0
    for op in five:
        for circuit in (step, once):
            circuit.append(op)
        if op.name == "TICK":
            tick += 1
            if tick % 6 == 4:  # after the third layer of gates
                step.append("DEPOLARIZE1", range(25), 0.02)
            if tick == 16:
                once.append("DEPOLARIZE1", range(25), 0.03)
    assert re.search(r"Step \d of the rounds has \d+ % of the error budget", text(step))
    assert re.search(r"Round 2 has \d+ % of the error budget", text(once))
