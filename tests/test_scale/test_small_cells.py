"""Every kind of noise and every decoder of benchmark/scale.py on codes that are so small that the
answer is known.

There are three referees: Stim samples the same circuit, `Exact` adds up the probabilities of all
syndromes (it shares the table of faults with the methods that are tested, but no random numbers),
and the package sinter calls the decoders in its own way.
"""

import re

import numpy as np
import pytest
import sinter
import stim

from benchmark import scale
from scalerqec import SI1000NoiseModel, auto, logical_error_rate
from scalerqec.auto import experiment
from scalerqec.rare import Estimate, ladder, min_weight, monte_carlo, splitting
from scalerqec.rare.cross_check import _distance
from scalerqec.rare.exact import Exact

CELLS = [
    *(("pairs 3" if noise == "EM3" else "surface 3", noise) for noise in scale.NOISE),
    *(("toric 3", noise) for noise in ("uniform", "crosstalk", "leakage")),
    ("color 3", "biased"),
    ("[[18,4,4]]", "uniform"),
    ("[[18,4,4]]", "SI1000"),
    ("toric 2 XZ", "SD6"),
]
LOUD = {"phenomenological": 0.03, "code capacity": 0.05, "erasure": 0.1}  # 0.01 for all others


def test_codes_have_the_right_size():
    sizes = {  # qubits, detectors and observables; the rounds are the distance
        "surface 5": (49, 120, 1),
        "toric 6": (144, 252, 2),
        "pairs 5": (5, 24, 1),
        "[[18,4,4]]": (36, 45, 4),
        "[[98,18,4]]": (196, 245, 18),
        "[[450,32,8]]": (900, 2025, 32),
        "[[72,12,6]]": (144, 252, 12),
        "[[72,12,6]] XZ": (144, 432, 12),
        "[[144,12,12]]": (288, 936, 12),
        "[[288,12,18]]": (576, 2736, 12),
        "ldpc/bbcode_72_12_6_rounds18": (144, 684, 12),  # a file with 18 rounds
    }
    for name, size in sizes.items():
        circuit = scale.clean(name)
        assert (
            len(circuit.get_final_qubit_coordinates()) or circuit.num_qubits,
            circuit.num_detectors,
            circuit.num_observables,
        ) == size, name


def test_noise_is_what_its_description_says():
    """The number of faults that a shot of two rounds has on average, from the numbers of places in
    the circuit.
    """
    p, clean = 1e-4, scale.clean("surface 3", rounds=2)
    data, one, two, measure, reset = 2 * 9, 2 * 8, 2 * 24, 2 * 8 + 9, 9 + 3 * 8
    # each of the 4 layers of a round has 6 gates
    everywhere, pairs = data + one + two + measure + reset, 2 * 4 * 3
    expected = {
        "uniform": everywhere,
        "biased": everywhere,
        "phenomenological": data + measure,
        "code capacity": 9,
        "crosstalk": everywhere + pairs / 5,
        "erasure": data + (everywhere - data) / 10,
        "leakage": everywhere + 2 * two / 10,
    }
    qubits = scale.data_qubits("surface 3", clean)
    for noise in [*expected, "own rates"]:
        text, faults, places = scale.NOISE[noise](clean, p, qubits), 0.0, []
        for name, numbers, targets in re.findall(
            r"^([A-Z_0-9]+)\(([^)]*)\) (.*)$", text, re.MULTILINE
        ):
            if name not in (
                "DETECTOR",
                "OBSERVABLE_INCLUDE",
                "QUBIT_COORDS",
                "LEAKAGE_INTERACTION",
            ):
                rates, words = (
                    [float(number) for number in numbers.split(",")],
                    len(targets.split()),
                )
                places.append(sum(rates))
                faults += (
                    sum(rates)
                    * words
                    / {
                        "DEPOLARIZE2": 2,
                        "PAULI_CHANNEL_2": 2,
                        "E": words,
                        "ELSE_CORRELATED_ERROR": words,
                    }.get(name, 1)
                )
                if name.startswith("PAULI"):  # Z; IZ, ZI and ZZ
                    assert sum(rates[2:3] + rates[11:12] + rates[14:15]) == pytest.approx(0.99 * p)
        if noise == "own rates":
            assert len(places) == len(set(places)) == everywhere
            assert (
                np.mean(np.log(places)) == pytest.approx(np.log(p), abs=0.3)
                and 0.6 < np.std(np.log(places)) < 1
            )
        else:
            assert faults == pytest.approx(expected[noise] * p, rel=1e-3), noise
        # these have measurements or instructions that a circuit without noise has not
        if noise not in ("erasure", "leakage"):
            assert stim.Circuit(text).without_noise() == clean.flattened()
        # Stim refuses detectors that compare the wrong outcomes, because they are random
        if noise == "erasure":
            assert (
                stim.Circuit(text)
                .detector_error_model(approximate_disjoint_errors=True)
                .num_detectors
                == clean.num_detectors + data
            )
    # which is for measurements of pairs only
    circuits = [scale.NOISE[noise](clean, p, qubits) for noise in scale.NOISE if noise != "EM3"]
    # the models of the package have tests of their own
    assert len(set(circuits)) == len(circuits) == len(scale.NOISE) - 1


@pytest.mark.parametrize(
    "task",
    [
        "surface_code:rotated_memory_x",
        "surface_code:rotated_memory_z",
        "surface_code:unrotated_memory_z",
        "color_code:memory_xyz",
        "repetition_code:memory",
    ],
)
def test_uniform_noise_is_that_of_the_generator_of_stim(task):
    rates = (
        "after_clifford_depolarization",
        "before_round_data_depolarization",
        "before_measure_flip_probability",
        "after_reset_flip_probability",
    )
    for rounds in (2, 3) if "color" in task else (1, 3):
        theirs = stim.Circuit.generated(
            task, distance=3, rounds=rounds, **dict.fromkeys(rates, 1e-3)
        ).flattened()
        clean = theirs.without_noise()
        ours = stim.Circuit(scale.uniform(clean, 1e-3, scale.data_qubits("surface 3", clean)))
        assert ours.detector_error_model().approx_equals(theirs.detector_error_model(), atol=1e-12)


@pytest.mark.parametrize("common", [False, True])
@pytest.mark.parametrize("basis", "XZ")
@pytest.mark.parametrize("name", ["[[18,4,4]]", "[[72,12,6]]", "[[98,18,4]]", "toric 3"])
def test_errors_of_the_data_come_once_in_every_round(name, basis, common):
    """On every data qubit, and never on an ancilla.

    With one ancilla after the other, a round has no common beginning, and in the basis Z Stim
    writes the last measurements of ancillas and data as one instruction.
    """
    code = scale.matrices(name)
    n = code.hx.shape[1]
    for rounds in (1, 2, 5):
        clean = code.memory(rounds, basis, common_readout=common)
        assert scale.data_qubits(name, clean) == list(range(n))
        for noise, channel in (
            ("uniform", "DEPOLARIZE1"),
            ("erasure", "HERALDED_ERASE"),
            ("phenomenological", "DEPOLARIZE1"),
            ("code capacity", "DEPOLARIZE1"),
        ):
            # these circuits have no gates on one qubit
            noisy = stim.Circuit(scale.NOISE[noise](clean, 0.01, range(n)))
            found = np.bincount(
                [t.value for op in noisy if op.name == channel for t in op.targets_copy()],
                minlength=noisy.num_qubits,
            )
            assert found.tolist() == [1 if noise == "code capacity" else rounds] * n + [0] * (
                noisy.num_qubits - n
            ), noise


def test_noise_of_the_data_needs_rounds():
    """Nothing is left out silently."""
    # no ancilla, no time steps
    for text in ("R 0 1\nTICK\nMZZ 0 1\nTICK\nM 0 1", "R 0 1 2\nH 0\nCX 0 2 1 2\nM 2 0 1"):
        with pytest.raises(ValueError, match="where a round begins"):
            scale.uniform(stim.Circuit(text), 0.01, [0, 1])
        assert "X_ERROR(0.01)" in scale.with_noise(stim.Circuit(text), [0, 1], measure=0.01)


def test_the_answer_warns_of_a_readout_next_to_gates():
    """The default circuits of qLDPC codes suit SD6.

    With SI1000 their rate is right, but much larger than with a common readout.
    """
    for common in (False, True):
        circuit = scale.matrices("[[18,4,4]]").memory(4, common_readout=common)
        answer = logical_error_rate(circuit, noise=SI1000NoiseModel(0.001), rel_err=0.1)
        assert any("common_readout=True" in warning for warning in answer.warnings) != common


def test_checks_that_mix_x_and_z():
    """If a third of the data qubits of a CSS code is turned by a Hadamard gate, every check has X
    and Z in it. Nothing else changes.
    """
    plain, turned = (
        scale.matrices("[[18,4,4]]").memory(4, "X", detectors="X", common_readout=True),
        stim.Circuit(),
    )
    for op in plain.flattened():
        qubits = [t.value for t in op.targets_copy()]
        if op.name == "CX":
            # control and target: at most one of them is a data qubit
            for a, b in zip(qubits[::2], qubits[1::2]):
                turned.append(
                    "XCX" if a in range(0, 18, 3) else "CZ" if b in range(0, 18, 3) else "CX",
                    [a, b],
                )
        elif op.name in ("RX", "MX"):
            for q in qubits:
                turned.append(op.name[0] if q in range(0, 18, 3) else op.name, q)
        else:
            turned.append(op)
    assert {"CX", "XCX", "CZ", "R", "RX", "M", "MX"} <= {op.name for op in turned}
    ours, theirs = (
        experiment(SI1000NoiseModel(0.001).apply(circuit), decoder="bposd").table
        for circuit in (turned, plain)
    )
    for name in ("start", "bits", "rate"):
        np.testing.assert_array_equal(getattr(ours, name), getattr(theirs, name))


def test_checks_by_measurements_of_pairs():
    """With errors of the data before every round and of the outcomes, the code has the errors of
    the repetition code of Stim.
    """

    def errors(circuit):  # with the places of the detectors, not with their numbers
        places, found = circuit.get_detector_coordinates(), {}
        for error in circuit.detector_error_model().flattened():
            if error.type == "error":
                found[
                    frozenset(
                        tuple(places[t.val]) if t.is_relative_detector_id() else "L"
                        for t in error.targets_copy()
                    )
                ] = round(error.args_copy()[0], 9)
        return found

    p, text = 0.01, str(scale.clean("pairs 5"))
    for old, new in (
        ("MZZ 0", f"DEPOLARIZE1({p}) 0 1 2 3 4\nMZZ 0"),
        ("MZZ", f"MZZ({p})"),
        ("\nM 0", f"\nM({p}) 0"),
    ):
        text = text.replace(old, new)
    theirs = stim.Circuit.generated(
        "repetition_code:memory",
        distance=5,
        rounds=5,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
    )
    expected = {
        frozenset(place if place == "L" else ((place[0] - 1) / 2, place[1]) for place in key): rate
        for key, rate in errors(theirs).items()
    }
    # data, outcomes of checks, last outcomes
    assert errors(stim.Circuit(text)) == expected and len(expected) == 5 * 5 + 5 * 4 + 5


def small(code, noise, decoder=None):
    """So few rounds that `Exact` can do it. The heralds of erasures are detectors, too."""
    rounds = 1 if code in ("toric 3", "[[18,4,4]]") or noise == "erasure" else 2
    circuit = scale.clean(code, pipelined=noise == "SD6", rounds=rounds)
    return experiment(
        scale.NOISE[noise](circuit, LOUD.get(noise, 0.01), scale.data_qubits(code, circuit)),
        decoder=decoder,
    )


def exact_answers(e):
    exact = Exact(e)
    return [Estimate(ler, ler, ler, "exact", 0.0) for ler in (exact.ler(1), exact.ler(0.1))]


def compare(e, known):
    """The front door and three methods for the noise as it is and for a tenth of it, with the true
    values (None: unknown).
    """
    answers = [
        logical_error_rate(e, rel_err=0.05, scales=(1, 0.1)),
        ladder(e, shots=20_000, scales=(1, 0.1)),
        splitting(e, shots=150_000, scales=(1, 0.1)),
    ]
    if known[1]:  # no leakage
        answers.append(min_weight(e, shots=60_000, scales=(1, 0.1)))
    for answer in answers:
        for factor, truth in zip((1, 0.1), known):
            if truth:
                at = answer.at(factor)
                right = (
                    np.isclose(at.ler, truth.ler, rtol=1e-3)
                    or abs(_distance(at, truth)) < 4.5
                    and at.high < 1.6 * at.low
                )
                assert right, f"{at} instead of {truth.ler:.4g}"


@pytest.fixture
def no_exact_answers(monkeypatch):
    """Without it the front door would take the exact answer for circuits as small as these."""
    monkeypatch.setattr(auto._Decision, "free", lambda decision, wanted: None)


@pytest.mark.parametrize("code, noise", CELLS)
def test_every_kind_of_noise(code, noise, no_exact_answers):
    """All methods against the exact answer, and this one against Stim."""
    e, shots = small(code, noise), 200_000
    if noise == "leakage":  # not in Stim's language, and what a leak does is random
        return compare(e, (monte_carlo(e, shots=shots, seed=1), None))
    known = exact_answers(e)
    detectors, observables = (
        stim.Circuit(e.text)
        .compile_detector_sampler(seed=1)
        .sample(shots, separate_observables=True, bit_packed=True)
    )
    failures, expected = int(e.decoder.failures(detectors, observables).sum()), shots * known[0].ler
    assert abs(failures - expected) < 4.5 * np.sqrt(expected)
    compare(e, known)


def test_greedy_decoder():
    model = stim.DetectorErrorModel(
        "error(0.1) D0 D1 L0\nerror(0.1) D0 D1 D2 L1\nerror(0.1) D3\nerror(0.1) D4 D5 "
        "L1\nerror(0.2) D4 D5 L0\nerror(0.1) D4 D5 L1"
    )
    # what fires, and what it should predict
    shots = {
        (): (0, 0),
        (0, 1): (1, 0),
        (0, 1, 2, 3): (0, 1),
        (4, 5): (1, 0),
        (0, 1, 4, 5): (0, 0),
        (0, 1, 2, 4, 5): (1, 1),
    }
    fired = np.array([[detector in shot for detector in range(6)] for shot in shots])
    assert scale.Greedy(model).decode_batch(fired).tolist() == [
        list(flips) for flips in shots.values()
    ]


OUTSIDE = {
    "stimbposd": "stimbposd",
    "BP+OSD of ldpc": "ldpc",
    "BP+LSD": "ldpc",
    "belief find": "ldpc",
}
"""The decoders that another package has: it comes with the extra "ldpc"."""


@pytest.mark.parametrize("name", scale.DECODERS)
def test_every_decoder(name, no_exact_answers):
    """It gives the same predictions as in sinter for every syndrome, and all methods are right with
    it.
    """
    if name in OUTSIDE:
        pytest.importorskip(OUTSIDE[name])
    # which is the default for surface codes, but not for this one
    decoder = scale.DECODERS[name]() or "pymatching"
    e = small("color 3", "uniform", decoder)
    known = {"": "pymatching", "correlated matching": "pymatching-correlated"}.get(name)
    if known or isinstance(decoder, sinter.Decoder):
        detectors = e.decoder.num_detectors
        syndromes = (np.arange(2**detectors)[:, None] >> np.arange(detectors) & 1).astype(bool)
        model = stim.Circuit(e.text).detector_error_model(
            decompose_errors=True, approximate_disjoint_errors=True
        )
        theirs = sinter.predict_observables(
            dem=model,
            dets=syndromes,
            decoder=known or "ours",
            custom_decoders=None if known else {"ours": scale.DECODERS[name]()},
        )
        ours = e.decoder(np.packbits(syndromes, axis=1, bitorder="little"))
        np.testing.assert_array_equal(
            np.unpackbits(ours, axis=1, count=theirs.shape[1], bitorder="little"), theirs
        )
        assert len(np.unique(theirs)) == 2
    compare(e, exact_answers(e))


def test_all_runs_of_a_cell_and_the_table(no_exact_answers, capsys):
    cell, lines = "color 3, uniform, 0.01", []
    # 3 seconds are enough here, but `splitting` refused them on a slow computer, and `stratified` 8
    for kind, limit, *methods in (
        ["auto", 8],
        ["check", 16],
        ["mc", 8],
        ["check", 30, ["stratified"]],
    ):
        known = scale.rows(lines).get(cell, {})
        lines.append(scale.run(cell, kind, known, limit, 1, 0, *methods))
    [truth, _] = exact_answers(scale.cell_experiment(cell))
    found = [pair for line in lines for pair in scale.estimates(line, 1.0).items()]
    assert {"ladder", "splitting", "Stim", "stratified"} <= {name for name, _ in found} and len(
        found
    ) == 5, lines
    assert all(abs(_distance(result, truth)) < 4.5 for _, result in found), (found, truth)
    # the peak is that of all tests before this one, too
    assert all(
        line["memory"] > 50 and line["seconds"] < 1.2 * line["limit"] + 3 for line in lines
    ), lines
    scale.table(lines[:3])
    text = capsys.readouterr().out
    assert (
        f"| {cell} | " in text
        and "3 comparisons" in text
        and "that would notice a factor of two: none" in text
    )


def test_table(capsys):
    """Made-up results: the last run of a kind counts, every scale has its row, a rough result
    counts only if it contradicts, and what is late, alone or contradicts is named.
    """

    def line(cell, kind, seconds, **results):
        numbers = {
            method: [[factor, ler, ler / wide, ler * wide] for factor, ler, wide in found]
            for method, found in results.items()
        }
        return {
            "cell": cell,
            "run": kind,
            "seconds": seconds,
            "limit": 60,
            "workers": 4,
            "memory": 123.4,
            "results": numbers,
        }

    cell, other = "surface 9, uniform, 0.001", "[[72,12,6]], SD6, 0.001"
    scale.table(
        [
            line(cell, "auto", 20, ladder=[(1, 7e-6, 1.1), (0.1, 7e-11, 1.1)]),
            line(cell, "auto", 70, min_weight=[(1, 2e-6, 1.1), (0.1, 3e-11, 1.1)]),
            line(cell, "check", 50, ladder=[(1, 1.9e-6, 1.1), (0.1, 6e-11, 1.1)]),
            line(cell, "mc", 60, Stim=[(1, 2.1e-6, 1.1)]),
            line(other, "auto", 30, ladder=[(1, 5e-4, 1.1)]),
            line(other, "check", 50, splitting=[(1, 1e-4, 9)], stratified=[(1, 4e-4, 2)]),
        ]
    )
    text = capsys.readouterr().out
    assert (
        f"| {cell} | 2e-06 | 1.8e-06 to 2.2e-06 | min weight | 70 s x 4 | 123 MB | ladder +0.7, "
        "Stim -0.7 |\n| the same at 0.1 p | 3e-11 | 2.7e-11 to 3.3e-11 | min weight |  |  | "
        "ladder -10.1 |" in text
    )
    assert (
        f"| {other} | 0.0005 | 0.00045 to 0.00055 | ladder | 30 s x 4 | 123 MB | splitting (+1.4), "
        "stratified (+0.6) |" in text
    )
    assert (
        "3 comparisons: 67% within 1.96 standard errors, mean -3.35, largest -10.1; 2 more would "
        "not notice a factor of two" in text
    )
    assert (
        f"more than 3 standard errors: min_weight and ladder for {cell} at 0.1 p (-10.1)\n" in text
    )
    assert (
        f"that would notice a factor of two: {other}\n" in text
        and f"late by more than 10 % and 3 s: auto of {cell} (70 s of 60)\n" in text
    )
    scale.table(
        [
            line(other, "auto", 30, ladder=[(1, 5e-4, 1.1)]),
            line(other, "check", 50, splitting=[(1, 1e-4, 2.1)]),
        ]
    )
    assert (
        "| splitting +4.2 |" in (text := capsys.readouterr().out)
        and "1 comparisons: 0% within" in text
        and "that would notice a factor of two: none" in text
    )
