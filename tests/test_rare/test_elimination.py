"""The exact method for circuits whose detectors discard shots, against all outcomes, against
`Exact`, and against published simulations.
"""

import csv
import itertools
import time
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec import NoiseModel, Program, SD6NoiseModel, codes, distill, logical_error_rate
from scalerqec.rare import Elimination, Exact, Experiment, exact, monte_carlo, orders
from scalerqec.rare.orders import good_order
from scalerqec.rare.strata import TooLittleTime

from .small import Quiet, RandomCase, coin_toss, repetition, surface

CULTIVATION = Path(__file__).parents[2] / "stimprograms" / "cultivation"


@pytest.mark.parametrize(
    "quick", [orders.QUICK, 0], ids=["the detectors as they are", "another basis"]
)
def test_it_agrees_with_the_law_of_the_outcomes(quick, monkeypatch):
    """Exclusive faults, coins, constant flips, several observables, any decoder, and detectors that
    discard next to others that are decoded.
    """
    monkeypatch.setattr(orders, "QUICK", quick)
    grouped = decoded = checked = never = 0
    for seed in range(300):
        case = RandomCase(seed, coins=seed % 3 == 0, postselect=True)
        experiment = Experiment(case.circuit, case.decoder, postselect=case.postselect)
        referee = Elimination(experiment)
        grouped += experiment.table.group.any()
        decoded += referee.patterns > 1
        checked += referee.patterns == 1 and any(isinstance(x, str) for x in case.postselect)
        for scale, law in ((1.0, case.law()), (0.3, case.scaled_law(experiment.table, 0.3))):
            kept, ler = case.rates(law)
            never += kept == 0
            assert (referee.acceptance(scale), referee.ler(scale)) == pytest.approx(
                (kept, ler), abs=1e-13, nan_ok=True
            )
    assert min(grouped, decoded, checked, never) > 5


@pytest.mark.parametrize("which", ["all", "every second", "none"])
@pytest.mark.parametrize(
    "circuit",
    [
        surface(3, 2, 0.01),
        repetition(5, 3, 0.02),
        SD6NoiseModel(0.004).apply(codes.color_code(3).memory(1, "XZ")),
    ],
    ids=["surface", "repetition", "color"],
)
def test_it_agrees_with_the_other_exact_method(circuit, which):
    postselect = {
        "all": range(circuit.num_detectors),
        "every second": range(0, circuit.num_detectors, 2),
        "none": (),
    }[which]
    experiment = Experiment(circuit, postselect=postselect)
    ours, other = Elimination(experiment), Exact(experiment)
    assert ours.patterns == 2 ** sum(
        experiment.sees[d] and d not in postselect for d in range(circuit.num_detectors)
    )
    for scale in (1.0, 0.1, 0.0):
        assert ours.acceptance(scale) == pytest.approx(other.acceptance(scale), rel=1e-12)
        assert ours.ler(scale) == pytest.approx(other.ler(scale), rel=1e-10, abs=1e-14)


@pytest.mark.parametrize("which", ["all", "every second", "none"])
def test_exclusive_faults_that_look_the_same(which):
    """An X and a Y error on a qubit exclude each other.

    The decoder does not look at the checks that tell them apart, so one fault is left. It is not
    independent: two events do not cancel.
    """
    noise = "PAULI_CHANNEL_1(0.05, 0.05, 0)"
    circuit = stim.Circuit(
        str(
            stim.Circuit.generated(
                "surface_code:rotated_memory_z",
                distance=3,
                rounds=2,
                before_round_data_depolarization=0.1,
            )
        ).replace("DEPOLARIZE1(0.1)", noise)
    )
    seen = np.flatnonzero(Experiment(circuit).decoder.sees)
    assert len(seen) < circuit.num_detectors
    postselect = {"all": seen, "every second": seen[::2], "none": ()}[which]
    experiment = Experiment(circuit, postselect=postselect)
    groups = experiment.table.group[experiment.table.group > 0]
    assert len(groups) and len(np.unique(groups)) == len(groups)
    ours, other = Elimination(experiment), Exact(experiment)
    for scale in (1.0, 0.1):
        assert (ours.acceptance(scale), ours.ler(scale)) == pytest.approx(
            (other.acceptance(scale), other.ler(scale)), rel=1e-10
        )
    detectors, flips = circuit.compile_detector_sampler(seed=1).sample(
        200_000, separate_observables=True
    )
    kept = (
        ~detectors[:, postselect].any(axis=1) if len(postselect) else np.ones(len(detectors), bool)
    )
    wrong = (
        np.unpackbits(
            experiment.decoder(np.packbits(detectors[kept], axis=1, bitorder="little")),
            axis=1,
            count=1,
            bitorder="little",
        )
        != flips[kept]
    ).mean()
    assert ours.acceptance() == pytest.approx(kept.mean(), abs=4.5 * (0.25 / len(kept)) ** 0.5)
    assert ours.ler() == pytest.approx(wrong, rel=4.5 / (wrong * kept.sum()) ** 0.5)


def monte_carlo_kept(experiment, shots=200_064):
    return experiment.failures(shots, 1)[1] / shots


def test_many_rounds_do_not_need_more_memory():
    """A code that detects errors, for up to 100 rounds: 594 detectors. Monte Carlo agrees."""
    code = codes.surface_code(3)
    widths = {}
    for rounds in (10, 100):
        circuit = SD6NoiseModel(0.0005).apply(code.memory(rounds, "Z"))
        experiment = Experiment(circuit, postselect=range(circuit.num_detectors))
        referee = Elimination(experiment)
        widths[rounds] = referee.width
        assert referee.seconds < 5
    assert widths[10] == widths[100] < 12
    sampled = monte_carlo(experiment, shots=200_000, seed=1)
    assert sampled.low < referee.ler() < sampled.high
    assert referee.acceptance() == pytest.approx(monte_carlo_kept(experiment), abs=0.005)


def test_detectors_that_live_long_are_replaced():
    """Every round is compared with the first one, not with the one before.

    The answer is that of the usual detectors, and needs hardly more memory.
    """
    small = repetition(4, 9, 0.002)
    usual = Elimination(Experiment(small, postselect=range(small.num_detectors)))
    # the results of every detector: its own ones and those of the detector before it with the same
    # place
    lines, records, count = [], {}, 0
    for line in small.flattened():
        if line.name == "DETECTOR":
            place, own = (
                line.gate_args_copy()[0],
                frozenset(count + t.value for t in line.targets_copy()),
            )
            records[place] = records.get(place, frozenset()) ^ own
            lines.append((count, records[place]))
        else:
            lines.append(line)
            count += line.num_measurements
    circuit = stim.Circuit()
    for line in lines:
        if isinstance(line, tuple):
            circuit.append("DETECTOR", [stim.target_rec(r - line[0]) for r in sorted(line[1])])
        else:
            circuit.append(line)
    assert circuit.num_detectors == small.num_detectors == 30
    ours = Elimination(
        Experiment(circuit, postselect=range(circuit.num_detectors)), max_bits=usual.width + 2
    )
    assert ours.ler() == pytest.approx(
        usual.ler(), rel=1e-10
    ) and ours.acceptance() == pytest.approx(usual.acceptance(), rel=1e-12)


def test_the_threads_change_nothing():
    circuit = SD6NoiseModel(0.002).apply(codes.color_code(5).memory(2, "Z"))
    found = {
        (
            e := Elimination(
                Experiment(circuit, postselect=range(circuit.num_detectors), workers=workers)
            )
        ).ler()
        for workers in (1, 3)
    }
    assert len(found) == 1 and e.width > 12  # else the C++ code does not split the work


@pytest.mark.parametrize(
    "name",
    sorted(p.stem for p in CULTIVATION.glob("*_d3_*.stim") if not p.stem.startswith("unitary_t")),
)
def test_published_cultivation_circuits(name):
    """The circuits and counts of Gidney, Shutty and Jones, arXiv:2409.17595, from 5e8 to 3e10 shots
    each.
    """
    with open(CULTIVATION / "counts.csv", newline="") as file:
        (row,) = (row for row in csv.DictReader(file) if row["circuit"] == name)
    shots, kept, errors = (int(row[x]) for x in ("shots", "kept", "errors"))
    circuit = stim.Circuit.from_file(CULTIVATION / f"{name}.stim")
    answer = logical_error_rate(circuit, postselect=range(circuit.num_detectors))
    assert (
        answer.method == "exact" and answer.low == answer.ler == answer.high and answer.seconds < 20
    )
    assert abs(errors - kept * answer.ler) < 4 * (kept * answer.ler) ** 0.5
    assert abs(kept - shots * answer.kept) < 4 * (shots * answer.kept * (1 - answer.kept)) ** 0.5


def test_two_levels_of_distillation():
    """49 noisy magic states make one with an error of 7 (7 q^3)^3."""
    p, count = Program(), itertools.count()
    small = codes.surface_code(2)
    distill(
        p,
        "7-to-1",
        small,
        rounds=1,
        magic=lambda: distill(p, "7-to-1", small, rounds=1, name=f"f{next(count)} ")[0],
    )
    text = "\n".join(
        f"{line}\nZ_ERROR(0.001) {line[3:]}" if line.startswith("RY ") else line
        for line in str(p.circuit()).split("\n")
    )
    answer = logical_error_rate(text, postselect=p.postselected, scales=(1, 0.1))
    assert answer.method == "exact" and answer.kept == pytest.approx(0.999**49, rel=1e-6)
    assert answer.ler == pytest.approx(7 * (7e-9) ** 3, rel=0.01)
    assert answer.curve[1].ler == pytest.approx(7 * (7e-12) ** 3, rel=0.01)


def test_the_answer_says_what_was_done():
    circuit = SD6NoiseModel(0.001).apply(codes.color_code(5).memory(5, "Z"))
    answer = logical_error_rate(circuit, postselect=range(circuit.num_detectors), seconds=60)
    assert (
        answer.method == "exact" and 0 < answer.ler < 1e-8 and "no statistical error" in str(answer)
    )
    estimate = exact(Experiment(circuit, postselect=range(circuit.num_detectors)))
    assert estimate.ler == pytest.approx(answer.ler, rel=1e-12) and estimate.details[
        "kept"
    ] == pytest.approx(answer.kept)


def test_orders():
    assert good_order([]) == []
    path = [0b11, *(0b111 << i for i in range(8)), 0b11 << 8]
    assert len(good_order(path)) == 10 and good_order(path, most=2) in (
        list(range(10)),
        list(range(10))[::-1],
    )
    assert good_order(path, most=1) is None
    apart = [0b0011, 0b0011, 0b1100, 0b1100]  # two circuits that have nothing to do with each other
    assert sorted(good_order(apart, most=2)) == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "method, discarding", [(Exact, 0), (Elimination, 0), (Elimination, 2)], ids=str
)
def test_the_exact_methods_look_at_the_clock(method, discarding, monkeypatch):
    """Here every syndrome takes a second. They end early if they cannot be ready in time."""
    now = 0.0
    monkeypatch.setattr(time, "perf_counter", lambda: now)

    class Slow(Quiet):
        def decode_batch(self, det):
            nonlocal now
            now += len(det)
            return super().decode_batch(det)

    def run(seconds):
        """(logical error rate, time)"""
        start = now
        experiment = Experiment(repetition(5, 2, 0.02), Slow(), postselect=range(discarding))
        return method(experiment, doubt=1, seconds=seconds).ler(), now - start

    ler, needed = run(np.inf)
    assert needed >= 2 ** (12 - discarding)
    assert run(1.3 * needed)[0] == ler
    start = now
    with pytest.raises(TooLittleTime, match="give it more time or use `monte_carlo`") as error:
        run(needed / 2)
    assert error.value.seconds == pytest.approx(needed, rel=0.2) and now - start < 0.2 * needed


def test_what_it_refuses():
    circuit = surface(5, 5, 1e-3)
    with pytest.raises(
        ValueError,
        match="detectors and observables do not discard a shot: these are too many for the exact method .limit 21",
    ):
        Elimination(Experiment(circuit))
    everything = Experiment(circuit, postselect=range(circuit.num_detectors))
    with pytest.raises(
        ValueError,
        match=r"open at the same time: these are too many for the exact method \(limit 12\)",
    ):
        Elimination(everything, max_bits=12)
    small = Experiment(coin_toss(3, 1, 0.01), Quiet())
    bits = Elimination(small).width
    with pytest.raises(ValueError, match=f"{bits} detectors and observables are open"):
        Elimination(small, max_bits=bits - 1)
    small.cancels = False
    with pytest.raises(ValueError, match="sum .XOR. of the contributions"):
        Elimination(small)


def test_a_long_calculation_is_left_to_the_other_methods():
    """`auto` takes the exact method only if it is quick. Whoever asks for it gets it, or hears how
    much time it needs.
    """
    circuit = NoiseModel(0.01).apply(codes.surface_code(3).memory(3, "Z"))
    ask = partial(
        logical_error_rate, circuit, postselect=range(circuit.num_detectors), method="exact"
    )
    assert np.isfinite(ask(seconds=60).ler)
    with pytest.raises(TooLittleTime, match="the exact method needs about"):
        ask(seconds=1e-3)
