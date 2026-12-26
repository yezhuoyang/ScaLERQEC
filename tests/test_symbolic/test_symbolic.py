"""SymbolicLERcalc: exact means exact.

Everything is compared with other exact calculations, to 9 digits or more.
"""

import subprocess
import sys
from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import pytest
import stim
import sympy

from scalerqec import qepg, rare
from scalerqec.bp_osd import BpOsd
from scalerqec.QEC import (
    EM3NoiseModel,
    NoiseModel,
    RepetitionCode,
    SD6NoiseModel,
    SI1000NoiseModel,
    SIDNoiseModel,
    StabCode,
)
from scalerqec.sampling import circuit_text
from scalerqec.Symbolic import SymbolicLERcalc, symbolic, symbolicNaive

from ..test_qepg.fault_oracle import random_circuit
from ..test_qepg.test_three_implementations import with_sites
from .exact_reference import channels_of, matching, reference

SMALL = Path(__file__).parents[2] / "stimprograms" / "small"
FILES = sorted(f.name for f in SMALL.iterdir())


class Arbitrary:
    """A decoder without any reason: its answer is a hash of the syndrome, so every single pattern
    counts.
    """

    def __init__(self, observables):
        self.observables = observables

    def decode_batch(self, syndromes):
        number = np.asarray(syndromes, np.int64) @ (
            np.arange(np.shape(syndromes)[1], dtype=np.int64) ** 2 * 7919 + 104729
        )
        return (number[:, None] * 2654435761 >> 9 + np.arange(self.observables)) & 1

    def predict(self, syndrome):
        return self.decode_batch(syndrome[None])[0]


class Constant:
    def __init__(self, answer):
        self.answer = answer

    def decode_batch(self, syndromes):
        return np.full((len(syndromes), 1), self.answer)


# the reference takes 2^25 numbers for that one
@pytest.mark.parametrize("name", [f for f in FILES if f != "surface3r3"])
def test_bundled_circuits(name):
    """At the p of the calculation and, from the polynomial, at others."""
    circuit = stim.Circuit.from_file(SMALL / name)
    calculator, decoder = (
        SymbolicLERcalc(decoder="pymatching"),
        matching(with_sites_of(circuit, 0.01)),
    )
    assert calculator.calculate_LER_from_file(SMALL / name, 0.01) == pytest.approx(
        reference(with_sites_of(circuit, 0.01), decoder), rel=1e-11, abs=1e-15
    )
    for p in [0.01, 0.6] if circuit.num_detectors > 10 else [1e-4, 0.01, 0.2, 0.6, 1]:
        assert calculator.evaluate_LER(p) == pytest.approx(
            reference(with_sites_of(circuit, p), decoder), rel=1e-9, abs=1e-15
        )
    assert (
        calculator.get_totalnoise()
        == qepg.compile_QEPG((SMALL / name).read_text()).get_total_noise()
    )


def with_sites_of(circuit, p):
    return stim.Circuit(with_sites(circuit, p))


def test_a_circuit_with_many_unused_detectors():
    """surface3r3 has 24 detectors, but matching uses only the 16 that see X errors."""
    calculator = SymbolicLERcalc()
    ler = calculator.calculate_LER_from_file(SMALL / "surface3r3", 0.01)
    noisy = with_sites_of(stim.Circuit.from_file(SMALL / "surface3r3"), 0.01)
    assert ler == pytest.approx(rare.exact(rare.Experiment(noisy)).ler, rel=1e-11)
    assert calculator.evaluate_LER(0.01) == pytest.approx(ler, rel=1e-12)


@pytest.mark.parametrize("name", ["1cnot", "1cnoth", "cnot01", "2cnot", "2cnot2"])
def test_all_combinations_of_errors(name):
    """P(failure | w errors) by going through all 4^N combinations of errors at N <= 7 sites."""
    noisy = with_sites_of(stim.Circuit.from_file(SMALL / name), 0.01)
    decoder, detectors = Arbitrary(1), noisy.num_detectors
    calculator = SymbolicLERcalc(decoder=decoder)
    calculator.calculate_LER_from_file(SMALL / name, 0.01)
    flips = [[0, *errors] for errors in flips_of_sites(noisy)]
    failures = Counter()
    for errors in product(range(4), repeat=len(flips)):
        x = np.bitwise_xor.reduce([flips[site][error] for site, error in enumerate(errors)])
        syndrome = np.array([x >> i & 1 for i in range(detectors)])
        failures[sum(e > 0 for e in errors)] += bool(decoder.predict(syndrome)[0] != x >> detectors)
    assert sum(failures.values()) > 0
    for w in range(len(flips) + 1):
        assert calculator.subspace_LER(w) == Fraction(failures[w], comb(len(flips), w) * 3**w)


def flips_of_sites(noisy):
    """What X, Y and Z flip at every DEPOLARIZE1, as numbers."""
    faults = qepg.compile_QEPG(circuit_text(noisy)).faults()
    numbers = [
        sum(1 << b for b in faults["bits"][a:b_].tolist())
        for a, b_ in zip(faults["start"], faults["start"][1:])
    ]
    return np.reshape(numbers, (-1, 3)).tolist()


@pytest.mark.parametrize(
    "model, share",
    [(SIDNoiseModel(0.01), 3), (NoiseModel(0.01), 15), (NoiseModel(0.01, p_1q=0, p_2q=0), 1)],
)
def test_counts_of_fault_sets(model, share):
    """The recursion with whole numbers instead of probabilities: how many fault sets of each size
    give each pattern?
    """
    circuit = model.apply(stim.Circuit.generated("repetition_code:memory", distance=3, rounds=2))
    calculator = SymbolicLERcalc(decoder=Arbitrary(1))
    calculator.calculate_LER_from_stim_circuit(circuit)
    channels = [
        {x: round(p / 0.01 * share) for x, p in channel.items()} for channel in channels_of(circuit)
    ]
    n, index = len(channels), np.arange(1 << circuit.num_detectors + 1)
    counts = [np.where(index == 0, 1, 0).astype(object)] + [np.zeros(len(index), object)] * n
    for channel in channels:
        assert sum(channel.values()) == share
        counts = [counts[0]] + [
            counts[w] + sum(k * counts[w - 1][index ^ x] for x, k in channel.items())
            for w in range(1, n + 1)
        ]
    syndromes = index[:, None] >> np.arange(circuit.num_detectors) & 1
    failing = Arbitrary(1).decode_batch(syndromes)[:, 0] != index >> circuit.num_detectors
    assert calculator.get_totalnoise() == n > 15
    for w in range(n + 1):
        assert calculator.subspace_LER(w) == Fraction(
            int(counts[w][failing].sum()), comb(n, w) * share**w
        )


@pytest.mark.parametrize("seed", range(20))
def test_all_kinds_of_noise(seed):
    """Random circuits with every noise channel that Stim has and up to five observables: Stim's
    error analysis, this recursion and the characters of rare.exact (on top of the new engine)
    agree.
    """
    circuit = stim.Circuit(random_circuit(np.random.default_rng(seed), qubits=4))
    decoder = Arbitrary(circuit.num_observables)
    ler = SymbolicLERcalc(decoder=decoder).calculate_LER_from_stim_circuit(circuit)
    assert 0.1 < ler < 1
    assert ler == pytest.approx(reference(circuit, decoder.predict), rel=1e-12)
    assert ler == pytest.approx(rare.exact(rare.Experiment(circuit, decoder)).ler, rel=1e-12)


NOISE = dict(
    after_clifford_depolarization=0.004,
    before_measure_flip_probability=0.01,
    after_reset_flip_probability=0.002,
    before_round_data_depolarization=0.003,
)


@pytest.mark.parametrize(
    "task, distance, rounds",
    [
        ("repetition_code:memory", 3, 4),
        ("repetition_code:memory", 5, 3),
        ("surface_code:rotated_memory_x", 3, 2),
        ("surface_code:unrotated_memory_z", 2, 3),
    ],
)
def test_matching(task, distance, rounds):
    """Mixed noise with PyMatching: against rare.exact and, with a million shots, against sampling."""
    circuit = stim.Circuit.generated(task, distance=distance, rounds=rounds, **NOISE)
    calculator, experiment = SymbolicLERcalc(), rare.Experiment(circuit)
    ler = calculator.calculate_LER_from_stim_circuit(circuit)
    assert ler == pytest.approx(rare.exact(experiment).ler, rel=1e-10)
    failures, shots = experiment.failures(1_000_000, seed=1)
    assert abs(failures - shots * ler) < 4 * np.sqrt(shots * ler)
    with pytest.raises(
        ValueError,
        match="there is no polynomial in one p: the channels cause errors with probabilities from 0.002 to 0.01",
    ):
        calculator.evaluate_LER(0.01)


def test_errors_that_matching_would_ignore(capsys):
    """Seven bits and seven checks, and every bit is in three checks.

    The decoder is then BP+OSD, and the output says so.
    """
    checks = [" ".join(f"rec[{(k + i) % 7 - 7}]" for i in (0, 1, 3)) for k in range(7)]
    text = (
        "R 0 1 2 3 4 5 6\nX_ERROR(0.1) 0 1 2 3 4 5 6\nM 0 1 2 3 4 5 6\nOBSERVABLE_INCLUDE(0) "
        "rec[-1]\nDETECTOR "
    )
    circuit = stim.Circuit(text + "\nDETECTOR ".join(checks))
    calculator, decoder = SymbolicLERcalc(), BpOsd(circuit.detector_error_model())
    ler = calculator.calculate_LER_from_stim_circuit(circuit)
    assert "decoder BP+OSD" in capsys.readouterr().out

    def predict(syndrome):
        try:
            return decoder.decode_batch(syndrome[None])[0]
        except ValueError:  # no error explains it
            return None

    assert ler == pytest.approx(reference(circuit, predict), rel=1e-12)
    # the distance of this code is 4
    assert calculator.subspace_LER(1) == 0 < calculator.subspace_LER(2)


def test_failure_rates_of_fixed_weight_samples():
    """P(failure | w errors) is what the samplers of scalerqec.qepg find."""
    text = (SMALL / "repetition3r3").read_text()
    calculator, shots = SymbolicLERcalc(), 20_000
    calculator.calculate_LER_from_file(SMALL / "repetition3r3", 0.01)
    weights = list(range(calculator.get_totalnoise() + 1))
    det, obs = qepg.return_samples_many_weights_separate_obs(
        text, weights, [shots] * len(weights), seed=1
    )
    decoder = rare.Experiment(with_sites(stim.Circuit(text), 0.01)).decoder
    failed = decoder.failures(
        np.packbits(det, axis=1, bitorder="little"),
        np.packbits(obs[:, None], axis=1, bitorder="little"),
    )
    failures = failed.reshape(-1, shots).sum(axis=1)
    f = np.array([float(calculator.subspace_LER(w)) for w in weights])
    assert f[0] == f[1] == failures[0] == failures[1] == 0
    z = (failures[2:] - shots * f[2:]) / np.sqrt(shots * f[2:] * (1 - f[2:]))
    assert np.abs(z).max() < 4 and np.sum(z**2) < 2 * len(z)


def zz_code(rounds=1):
    code = StabCode(n=2, k=1, d=1)
    code.add_stab("ZZ")
    code.set_logical_Z(0, "ZI")
    code.scheme, code.rounds = "Standard", rounds
    return code


def repetition(rounds=2):
    code = RepetitionCode(3)
    code.scheme, code.rounds = "Standard", rounds
    return code


MODELS = {
    "SID": SIDNoiseModel(0.01),
    "uniform": NoiseModel(0.01),
    "SD6": SD6NoiseModel(0.01),
    "SI1000": SI1000NoiseModel(0.01),
    "EM3": EM3NoiseModel(0.01),
    "readout": NoiseModel(0.01, p_meas=0.2),
    "mixed": NoiseModel(0.03, p_2q=0.1, p_meas=0.01, p_reset=0.05),
}


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("make", [zz_code, repetition])
def test_noise_models_of_a_code(make, name):
    """Once every noise model was read as DEPOLARIZE1(p) everywhere (audit MS-02)."""
    model, code = MODELS[name], make()
    try:
        noisy = model.apply(compiled(make()).stimcirc)
    except ValueError:  # EM3 has no two-qubit gates
        with pytest.raises(ValueError):
            SymbolicLERcalc().calculate_LER_from_StabCode(code, model)
        return
    calculator = SymbolicLERcalc(decoder="pymatching")
    ler = calculator.calculate_LER_from_StabCode(code, model)
    assert ler == pytest.approx(reference(noisy), rel=1e-11)
    if name in ("SID", "uniform", "SD6"):
        decoder = matching(noisy)
        for p in (0.002, 0.07):
            assert calculator.evaluate_LER(p) == pytest.approx(
                reference(type(model)(p).apply(compiled(make()).stimcirc), decoder), rel=1e-9
            )
    else:
        with pytest.raises(ValueError, match="no polynomial"):
            calculator.evaluate_LER(0.01)


def compiled(code):
    code.construct_circuit()
    return code


def test_noise_that_is_attached_to_the_code():
    """It is used without an argument, it gives way to one, and it is never added to it (audit
    MS-03, QB-05).
    """
    expected = {
        p: SymbolicLERcalc().calculate_LER_from_StabCode(repetition(), SIDNoiseModel(p))
        for p in (0.01, 0.02)
    }
    code = repetition()
    with pytest.raises(ValueError, match="give a noise_model"):
        SymbolicLERcalc().calculate_LER_from_StabCode(code)
    code.noisemodel = SIDNoiseModel(0.01)
    for _ in range(2):
        assert SymbolicLERcalc().calculate_LER_from_StabCode(code) == expected[0.01]
        assert (
            SymbolicLERcalc().calculate_LER_from_StabCode(code, SIDNoiseModel(0.02))
            == expected[0.02]
        )


def test_the_same_noise_given_in_two_ways(tmp_path):
    """The model once had noise in front of resets, too: no other error rate, but more places and so
    another P(failure | w errors).
    """
    path = tmp_path / "circuit.stim"
    path.write_text(str(compiled(repetition()).stimcirc))
    of_file, of_code = SymbolicLERcalc(), SymbolicLERcalc()
    assert of_file.calculate_LER_from_file(path, 0.01) == of_code.calculate_LER_from_StabCode(
        repetition(), SIDNoiseModel(0.01)
    )
    assert (
        of_file.get_totalnoise()
        == of_code.get_totalnoise()
        == qepg.compile_QEPG(path.read_text()).get_total_noise()
    )
    assert [of_file.subspace_LER(w) for w in range(5)] == [
        of_code.subspace_LER(w) for w in range(5)
    ]


TWO_BITS = "R 0 1\n{}\nM 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"


@pytest.mark.parametrize(
    "operations, flipping",  # the number of sites at which 2 of the 3 errors flip the observable
    [
        ("CNOT 0 1", 3),
        ("CX 0 1", 3),
        ("zcx 0 1", 3),
        ("CX[a tag] 0 1", 3),
        ("H 1 0 1 0", 3),
        ("REPEAT 3 {\nCX 0 1\n}", 6),
        ("CX 0 1 0 1", 4),
        ("CZ 0 1", 2),
        ("MR 1\nCX 0 1", 3),
        ("X 1 1 1 1", 5),
    ],
)
def test_syntax(tmp_path, operations, flipping):
    """All of these were read as something shorter once (audit MS-11, TB-03)."""
    path = tmp_path / "circuit.stim"
    path.write_text(TWO_BITS.format(operations))
    # No detector helps, except that a flip of qubit 0 before the CNOT shows up in the detector.
    ler = SymbolicLERcalc(decoder=Constant(0)).calculate_LER_from_file(path, 0.05)
    assert ler == pytest.approx((1 - (1 - 4 / 3 * 0.05) ** flipping) / 2, rel=1e-12)


def test_noise_in_the_file(tmp_path, capsys):
    path = tmp_path / "circuit.stim"
    path.write_text("R 0\nX_ERROR(0.3) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    assert SymbolicLERcalc().calculate_LER_from_file(path) == pytest.approx(0.3)
    assert "the noise in the circuit" in capsys.readouterr().out
    assert SymbolicLERcalc().calculate_LER_from_file(path, 0.03) == pytest.approx(0.02)
    assert "INSTEAD of the noise in the circuit" in capsys.readouterr().out
    assert SymbolicLERcalc(0.03).calculate_LER_from_file(path) == pytest.approx(0.02)


def test_large_weights():
    """40 sites, each of which flips the only output with probability 2 p / 3.

    Weights above 32 were once left out.
    """
    calculator = SymbolicLERcalc(decoder=Constant(0))
    for p in (0.01, 0.9):
        circuit = (
            "R 0\n" + f"DEPOLARIZE1({p}) 0\nTICK\n" * 40 + "M 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
        )
        ler = calculator.calculate_LER_from_stim_circuit(circuit)
        assert ler == pytest.approx((1 - (1 - 4 * p / 3) ** 40) / 2, rel=1e-13)
    # an even number of flips
    decoder_is_right = [(1 + Fraction(-1, 3) ** w) / 2 for w in range(41)]
    assert [calculator.subspace_LER(w) for w in range(41)] == [1 - x for x in decoder_is_right]
    assert calculator.evaluate_LER_subspace(0.9, 40) == pytest.approx(0.9**40 / 2)
    assert sum(calculator.evaluate_LER_subspace(0.3, w) for w in range(41)) == pytest.approx(
        calculator.evaluate_LER(0.3)
    )


def test_weight_zero_counts():
    """A decoder that always announces a flip is wrong when nothing happens."""
    calculator = SymbolicLERcalc(decoder=Constant(1))
    ler = calculator.calculate_LER_from_file(SMALL / "simple", 0.01)
    assert ler == pytest.approx(
        1 - reference(with_sites_of(stim.Circuit.from_file(SMALL / "simple"), 0.01), lambda _: [0])
    )
    assert ler > 0.98 and calculator.subspace_LER(0) == 1 and calculator.evaluate_LER(0) == 1


def test_the_polynomial():
    calculator, p = SymbolicLERcalc(decoder=Constant(0)), sympy.Symbol("p")
    calculator.calculate_LER_from_file(SMALL / "1cnot", 0.01)
    assert (
        calculator.polynomial()
        == 2 * p - sympy.Rational(8, 3) * p**2 + sympy.Rational(32, 27) * p**3
    )
    calculator = SymbolicLERcalc()
    calculator.calculate_LER_from_StabCode(repetition(), NoiseModel(0.01))  # L = 15
    polynomial = sympy.Poly(calculator.polynomial(), p)
    for x in (Fraction(1, 100), Fraction(3, 7)):
        exact = polynomial.eval(sympy.Rational(x.numerator, x.denominator))
        assert float(exact) == pytest.approx(calculator.evaluate_LER(x), rel=1e-15)


def test_one_calculator_for_several_circuits():
    """Nothing is left of the last circuit (audit MS-04, MS-05)."""
    calculator = SymbolicLERcalc()
    names = ["repetition3r2", "simple", "surface3r1", "1cnot", "repetition3r2"]
    for name in names:
        fresh = SymbolicLERcalc()
        for c in (calculator, fresh):
            c.calculate_LER_from_file(SMALL / name, 0.01)
        assert calculator.get_totalnoise() == fresh.get_totalnoise()
        assert [calculator.evaluate_LER(p) for p in (0.05, 0.1)] == [
            fresh.evaluate_LER(p) for p in (0.05, 0.1)
        ]
        assert calculator.subspace_LER(2) == fresh.subspace_LER(2)
    calculator.calculate_LER_from_StabCode(zz_code(), SIDNoiseModel(0.01))
    assert calculator.evaluate_LER(0.1) != calculator.evaluate_LER(0.01)


@pytest.mark.parametrize(
    "refused",
    [
        lambda calculator: calculator.calculate_LER_from_file(SMALL / "no such file", 0.01),
        lambda calculator: calculator.calculate_LER_from_stim_circuit("R 0\nM 0\nFOO 1"),
        # without a noise model
        lambda calculator: calculator.calculate_LER_from_StabCode(zz_code()),
    ],
)
def test_no_answers_after_a_refusal(refused):
    """Otherwise they would be answers about the circuit before."""
    calculator = SymbolicLERcalc()
    calculator.calculate_LER_from_file(SMALL / "1cnot", 0.01)
    with pytest.raises((ValueError, OSError)):
        refused(calculator)
    for method in (
        calculator.get_totalnoise,
        calculator.polynomial,
        lambda: calculator.evaluate_LER(0.1),
    ):
        with pytest.raises(ValueError, match="calculate the logical error rate of a circuit first"):
            method()


def test_syndromes_that_cannot_occur():
    """Both detectors fire together or not at all, and PyMatching has no answer for one alone.

    It must not be asked.
    """
    ler = SymbolicLERcalc().calculate_LER_from_stim_circuit("""R 0 1
X_ERROR(0.1) 0
X_ERROR(0.02) 1
M 0 1
DETECTOR rec[-2]
DETECTOR rec[-2]
OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]""")
    assert ler == pytest.approx(0.02, rel=1e-14)


def test_refusals():
    calculator, file = SymbolicLERcalc(), SMALL / "simple"
    with pytest.raises(ValueError, match="contains no noise: give a pvalue"):
        calculator.calculate_LER_from_file(file)
    with pytest.raises(ValueError, match="choose an error rate above 0"):
        calculator.calculate_LER_from_file(file, 0)
    with pytest.raises(ValueError, match="no observable"):
        calculator.calculate_LER_from_stim_circuit("R 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]")
    with pytest.raises(ValueError, match="detector 0 is random even without noise"):
        SymbolicLERcalc(decoder=Constant(0)).calculate_LER_from_stim_circuit(
            "H 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
        )
    big = stim.Circuit.generated(
        "repetition_code:memory", distance=5, rounds=6, before_measure_flip_probability=0.1
    )
    with pytest.raises(
        ValueError,
        match=r"29 detectors and observables are too many for the exact method \(limit 22\)",
    ):
        calculator.calculate_LER_from_stim_circuit(big)
    calculator.calculate_LER_from_file(file, 0.01)
    for wrong in (-1, 12):
        with pytest.raises(ValueError, match="there are 11 noise channels"):
            calculator.subspace_LER(wrong)
        with pytest.raises(ValueError, match="there are 11 noise channels"):
            calculator.evaluate_LER_subspace(0.1, wrong)
    for wrong in (-0.1, 1.1):
        with pytest.raises(ValueError, match="p must lie between 0 and 1"):
            calculator.evaluate_LER(wrong)
    calculator.calculate_LER_from_stim_circuit(
        "R 0\nPAULI_CHANNEL_1(0.0123456, 0, 0.0056789) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    with pytest.raises(ValueError, match="simple fractions"):
        calculator.polynomial()
    calculator.calculate_LER_from_stim_circuit(
        "R 0\nX_ERROR(0.1) 0\nX_ERROR(0.1000001) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    # nearly the same probability is another one
    with pytest.raises(ValueError, match="no polynomial in one p"):
        calculator.polynomial()


def test_the_worked_example():
    """The recursion with SymPy, all 256 combinations of errors, and the calculator."""
    p = sympy.Symbol("p")
    expected = 2 * p - sympy.Rational(8, 3) * p**2 + sympy.Rational(32, 27) * p**3
    for failing in ([1, 3], [0, 1], [2]):
        assert symbolic.calculate_LER(failing) == symbolicNaive.calculate_LER(failing)
    assert symbolic.calculate_LER([1, 3]) == expected
    assert all(
        sympy.expand(sum(row)) == sympy.expand(comb(4, w) * p**w * (1 - p) ** (4 - w))
        for w, row in enumerate(symbolic.fill_table())
    )
    # from the docstring
    circuit = "R 0 1\nCX 0 1\nM 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    written = [line.split("#")[0].strip() for line in symbolic.__doc__.splitlines()]
    assert "\n".join(written).count(circuit) == 1
    calculator = SymbolicLERcalc(decoder=Constant(0))
    calculator.calculate_LER_from_stim_circuit(with_sites(stim.Circuit(circuit), 0.1))
    assert calculator.polynomial() == expected


def test_importing_does_nothing():
    """The two examples once ran, and printed 516 lines, when they were imported (audit MS-38,
    TB-20).
    """
    code = (
        "import scalerqec.Symbolic.symbolic, scalerqec.Symbolic.symbolicNaive, "
        "scalerqec.Symbolic.symbolicLER"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout == done.stderr == ""
