"""scalerqec.qepg reads a circuit as Stim does, or refuses it with the number of the line.

It never skips anything.

Most of the cases here were once read wrongly without a word.
"""

import locale

import numpy as np
import pytest
import stim

from scalerqec import qepg

from .fault_oracle import random_circuit, single_faults
from .test_three_implementations import with_sites


def flips(text, **noise):
    """The outputs that every single fault flips, according to qepg."""
    faults = qepg.compile_QEPG(text).faults(**noise)
    return [
        frozenset(faults["bits"][a:b].tolist())
        for a, b in zip(faults["start"], faults["start"][1:])
    ]


def flip_probability(text, p):
    """P(observable flips) with DEPOLARIZE1(p) at every fault site, from the matrix of qepg."""
    matrix = np.array(qepg.return_detector_matrix(text))
    # sites at which 2 of the 3 errors flip it
    touching = matrix[:, -1].reshape(3, -1).any(axis=0).sum()
    return (1 - (1 - 4 * p / 3) ** touching) / 2


def test_repeat_blocks():
    """All 25 rounds count.

    An error at one of 26 sites flips the last data qubit: once per round, and before it is
    measured. The old parser skipped REPEAT and found 23 sites, 6 detectors and a flip probability
    of 0.0199.
    """
    circuit = stim.Circuit.generated("repetition_code:memory", distance=3, rounds=25)
    graph = qepg.compile_QEPG(str(circuit))
    assert (graph.get_total_noise(), graph.get_total_detector()) == (253, 52)
    # 0.1473
    assert flip_probability(str(circuit), 0.01) == pytest.approx((1 - (1 - 0.04 / 3) ** 26) / 2)
    assert qepg.return_detector_matrix(str(circuit.flattened())) == qepg.return_detector_matrix(
        str(circuit)
    )


def test_all_targets_of_a_line():
    one = "R 0\nR 1\nR 2\nCX 0 1\nCX 1 2\nM 0\nM 2\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    many = "R 0 1 2\nCX 0 1 1 2\nM 0 2\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    assert qepg.return_detector_matrix(many) == qepg.return_detector_matrix(one)
    assert qepg.compile_QEPG(many).get_total_noise() == 6
    # = 0.4611; the first targets alone give 0.1995
    assert flip_probability(many, 0.3) == pytest.approx((1 - 0.6**5) / 2)


def test_names_of_gates():
    """Old and new names of a gate, in upper or lower case."""
    text = (
        "R 0 1\n{} 0\nSQRT_X 0\n{} 0 1\nS 0\n{} 0\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) "
        "rec[-1]"
    )
    expected = qepg.return_detector_matrix(text.format("SQRT_X", "CX", "S_DAG"))
    assert np.array(expected).any()
    for names in [
        ("SQRT_X", "CNOT", "SQRT_Z_DAG"),
        ("sqrt_x", "zcx", "s_dag"),
        ("Sqrt_X", "ZCX", "S_DAG[a tag]"),
    ]:
        assert qepg.return_detector_matrix(text.format(*names)) == expected
    assert qepg.return_detector_matrix(
        "rz 0\nh_xz 0\nMX 0\nDETECTOR rec[-1]"
    ) == qepg.return_detector_matrix("R 0\nH 0\nMX 0\nDETECTOR rec[-1]")


def test_line_ends_and_blank_lines():
    text = (
        "\r\nR 0\r\n\r\nREPEAT 2 {\r\nM 0\r\n}\r\nDETECTOR rec[-1]\r\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    # the last of two results in a row; an X error stays
    expected = [[True, True]] * 4 + [[False, False]] * 2
    assert (
        qepg.return_detector_matrix(text)
        == qepg.return_detector_matrix(text.replace("\r", ""))
        == expected
    )
    with pytest.raises(ValueError, match="line 5: CX needs"):
        qepg.compile_QEPG(text.replace("M 0", "CX 0"))


@pytest.mark.parametrize(
    "detector, expected",
    [
        ("DETECTOR rec[-1] # not rec[-2]", [0, 1]),
        ("DETECTOR rec[-1] #rec[-2]", [0, 1]),
        ("DETECTOR rec[-1] rec[-2] # f(a) rec[-2]", [1, 1]),
        ("DETECTOR(1, 2) rec[-2] # (a)", [1, 0]),
        ("DETECTOR[a # tag](1) rec[-2]", [1, 0]),
        ("  detector rec[-2]\t# a) rec[-1]", [1, 0]),
        ("DETECTOR rec[-1] rec[-2] rec[-1]", [1, 0]),
    ],
)
def test_comments_and_tags(detector, expected):
    text = f"R 0 1\n# M 0 1\nM 0 1\n{detector}"
    assert [row[0] for row in qepg.return_detector_matrix(text)] == expected + expected + [0, 0]


@pytest.mark.parametrize(
    "first",
    [
        "M() 0 1",
        "m[a tag, \u00e9]\t0  1#c",
        "M[]( )  0 1",
        "REPEAT 1 {M 0 1\n}",
        "REPEAT[a] 1{\r\n M 0 1 \r\n} ",
        "REPEAT 1 {} M 0 1",
    ],
)
@pytest.mark.parametrize(
    "second", ["DETECTOR(1,) rec[-1]", "DETECTOR( 1\t, +2.5e-1 )  rec[-1]", "detector() rec[-1]\r"]
)
def test_punctuation(first, second):
    """Spellings that Stim reads. An X or Y error on qubit 1 flips the detector."""
    text = f"{first}\n{second}"
    assert stim.Circuit(text).num_detectors == 1
    assert flips(text, error_rate=0.1) == [set(), set(), set(), {0}, {0}, set()]


def test_record_zero():
    """Stim reads rec[-0], but cannot sample it."""
    text = "M 0\nDETECTOR rec[-0]"
    with pytest.raises(IndexError):
        stim.Circuit(text).compile_detector_sampler().sample(1)
    with pytest.raises(ValueError, match=r"line 2: DETECTOR refers to rec\[-0\]"):
        qepg.compile_QEPG(text)


def test_a_correlated_error_without_targets():
    """It is no fault, but the next error of its chain only happens if this one did not."""
    faults = qepg.compile_QEPG(
        "R 0\nE(0.25)\nELSE_CORRELATED_ERROR(0.5) X0\nM 0\nDETECTOR rec[-1]"
    ).faults()
    assert (faults["probability"].tolist(), faults["bits"].tolist(), faults["line"].tolist()) == (
        [0.375],
        [0],
        [3],
    )
    assert all(
        len(v) == k.endswith("start") for k, v in qepg.compile_QEPG("E(0.25)").faults().items()
    )


@pytest.mark.parametrize(
    "spelling, plain",
    [
        ("M(0.1) !0 1", "M(0.1) 0 1"),
        ("MZZ(0.1) 0 !1", "MZZ(0.1) 0 1"),
        ("MPP(0.1) !Z0*Z1", "MPP(0.1) Z0*Z1"),
        ("HERALDED_ERASE(0.1) !0 1", "HERALDED_ERASE(0.1) 0 1"),
        (
            "HERALDED_PAULI_CHANNEL_1(0.1, 0.2, 0.3, 0.1) !1",
            "HERALDED_PAULI_CHANNEL_1(0.1, 0.2, 0.3, 0.1) 1",
        ),
        ("E(0.1) X0*!Y1 X2", "E(0.1) X0 Y1 X2"),
    ],
)
def test_signs_of_targets(spelling, plain):
    """'!' inverts a result, which changes no flip.

    Before other targets it means nothing, nor does '*' in E.
    """
    text = "MPAD 0\nR 0 1 2\n{}\nM 0 1 2" + "".join(f"\nDETECTOR rec[-{k}]" for k in range(1, 5))
    expected = [f.flips for f in single_faults(stim.Circuit(text.format(spelling)))]
    assert flips(text.format(spelling)) == flips(text.format(plain)) == expected != []


@pytest.mark.parametrize("excess, fine", [(0, True), (0.9e-7, True), (1.1e-7, False)])
def test_the_sum_of_the_probabilities(excess, fine):
    """It may exceed 1 by the rounding error that Stim allows."""
    for text in (
        f"PAULI_CHANNEL_1(0.5, 0.25, {0.25 + excess}) 0",
        f"HERALDED_PAULI_CHANNEL_1(0.5, 0.25, 0, {0.25 + excess}) 0",
    ):
        for read in (stim.Circuit, qepg.compile_QEPG):
            if fine:
                read(text)
            else:
                with pytest.raises(ValueError, match="sum"):
                    read(text)


def test_pauli_operators_in_an_observable():
    """The observable is rec[-1] times Z1, so an X error on either qubit flips it."""
    text = "R 0 1\nX_ERROR(0.1) 0 1\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1] Z1"
    assert [f.flips for f in single_faults(stim.Circuit(text))] == [{0}, {0}]
    assert np.array(qepg.return_detector_matrix(text)).ravel().tolist() == [1, 1, 1, 1, 0, 0]


@pytest.mark.parametrize(
    "text, message",
    [
        ("this is not stim", "line 1: unknown instruction THIS"),
        ("H 0\nfoo 7", "line 2: unknown instruction FOO"),
        ("H 0 banana", "line 1: expected a target, found 'b'"),
        ("H 0,1", "line 1: expected a space, found ','"),
        ("H rec[-1]", "line 1: H needs plain qubit numbers"),
        ("H -1", "line 1: expected a target"),
        ("H 18446744073709551615", "line 1: 18446744073709551615 is too large"),
        ("H 16777216", "line 1: 16777216 is too large"),
        ("R 0 1\n\n# c\nCX 0 1 1", "line 4: CX needs pairs of targets"),
        ("CX 0 0", "line 1: CX needs two different targets"),
        (
            "M 0\nDETECTOR rec[-2]",
            r"line 2: DETECTOR refers to rec\[-2\], but there are only 1 results so far",
        ),
        ("M 0\nOBSERVABLE_INCLUDE(0) rec[0]", "line 2: expected a target, found 'r'"),
        ("M 0\nOBSERVABLE_INCLUDE rec[-1]", "line 2: OBSERVABLE_INCLUDE does not take 0 arguments"),
        ("M 0\nOBSERVABLE_INCLUDE(1.5) rec[-1]", "line 2: OBSERVABLE_INCLUDE needs a whole number"),
        ("DETECTOR X0", "line 1: DETECTOR needs targets like rec"),
        ("X_ERROR 0", "line 1: X_ERROR does not take 0 arguments"),
        ("X_ERROR(1.5) 0", "line 1: X_ERROR needs probabilities"),
        ("X_ERROR(-0.1) 0", "line 1: X_ERROR needs probabilities"),
        ("X_ERROR(nan) 0", "line 1: expected a number, found 'n'"),
        ("X_ERROR(0.1.2) 0", "line 1: '0.1.2' is not a number"),
        ("X_ERROR(1e999) 0", "line 1: '1e999' is not a number, or out of range"),
        ("PAULI_CHANNEL_1(0.1 0.1 0.1) 0", "line 1: expected '\\)', found '0'"),
        ("PAULI_CHANNEL_1(0.1,,0.1) 0", "line 1: expected a number, found ','"),
        ("M(0.1,) 0", "line 1: M does not take 2 arguments"),
        ("M(0.1", "line 1: expected '\\)', but the line ends"),
        ("H[a 0\nH 0", "line 1: the tag of H has no ']'"),
        ("\ufeffH 0", "line 1: expected an instruction, found the byte 239"),
        ("H 0\nH\u00e9 0", "line 2: expected a space, found the byte 195"),
        ("H 0 \u00e9", "line 1: expected a target, found the byte 195"),
        ("H 0\0", "line 1: expected a space, found the byte 0"),
        ("M 0\nCX rec[-1 ] 0", "line 2: expected ']', found ' '"),
        (
            "PAULI_CHANNEL_1(0.5, 0.4, 0.3) 0",
            "line 1: PAULI_CHANNEL_1 has probabilities with a sum above 1",
        ),
        ("REPEAT 3 {\n  H 0\n", "line 1: this REPEAT block has no '}'"),
        ("REPEAT 0 {\n}", "line 1: REPEAT 0 is not allowed"),
        ("H 0\n}", "line 2: '}' without REPEAT"),
        ("ELSE_CORRELATED_ERROR(0.1) X0", "line 1: ELSE_CORRELATED_ERROR does not follow"),
        ("REPEAT 1000000000000 {\n  H 0\n}", "more than 100 million targets"),
        ("XCX rec[-1] 0", "line 1: XCX takes a classical bit only as a Z-type control"),
        ("MPP X0*Y0", "line 1: MPP needs Hermitian products"),
        ("H 0\nSPP X1 X0*Z1*Z0", "line 2: SPP needs Hermitian products"),
    ],
)
def test_errors_name_the_line(text, message):
    for read in (
        qepg.compile_QEPG,
        qepg.return_detector_matrix,
        qepg.CliffordCircuit().compile_from_rewrited_stim_string,
    ):
        with pytest.raises(ValueError, match=message):
            read(text)
    if "1000000000000" not in text:
        with pytest.raises((ValueError, IndexError)):  # Stim refuses these texts, too
            stim.Circuit(text).detector_error_model()


def test_stim_accepts_the_same_instructions():
    """One random instruction after three measurements: compile_QEPG accepts it if Stim's error
    analysis does.
    """
    rng, accepted, refused = np.random.default_rng(1), 0, 0
    names = sorted(
        {name for gate in stim.gate_data().values() for name in gate.aliases} - {"REPEAT"}
    )
    numbers = ["0", "0.1", "0.2", "1e-3", "0.5", "1", "1.5", "-0.1"]
    qubits = ["0", "1", "2"]
    targets = [
        *qubits,
        "!3",
        "X0",
        "Y1",
        "!X1",
        "X0*X1",
        "X0*Z0",
        "!Z0*Z1",
        "X0*Y0*Z1",
        "rec[-1]",
        "rec[-2]",
        "sweep[0]",
        "X1*rec[-1]",
    ]
    for name in names * 40:
        args = ", ".join(rng.choice(numbers, rng.choice([0, 0, 1, 1, 2, 3, 4, 15])))
        line = (
            f"{name}{f'({args})' if args else ''} "
            f"{' '.join(rng.choice(qubits if rng.random() < 0.6 else targets, rng.integers(5)))}"
        )
        text, reason = f"M 0 1 2\n{line}", None
        try:
            stim.Circuit(text).detector_error_model(approximate_disjoint_errors=True)
        except ValueError as error:
            reason = str(error)
        # DEPOLARIZE1(1) has a clear meaning, but no error model
        if reason is None or "over-mixing DEPOLARIZE" in reason:
            qepg.compile_QEPG(text)
            accepted += 1
        else:
            with pytest.raises(ValueError, match="line 2: |is random even without noise"):
                qepg.compile_QEPG(text)
            refused += 1
    assert accepted > 500 and refused > 500


def test_random_detectors_are_refused_exactly_when_stim_refuses_them():
    """A detector that is random without noise has no meaning as a flip."""
    rng, refused = np.random.default_rng(5), 0
    for _ in range(400):
        text = random_circuit(rng).split("DETECTOR")[0] + "M 0 1 2 3 4"
        # half of them without the resets in the first line
        text = text.split("\n", int(rng.integers(2)))[-1]
        records = stim.Circuit(text).num_measurements
        chosen = rng.permutation(records)[: rng.integers(1, 4)] + 1
        text += "\n" + " ".join(["DETECTOR"] + [f"rec[-{k}]" for k in chosen])
        try:
            stim.Circuit(text).detector_error_model(approximate_disjoint_errors=True)
        except ValueError:
            refused += 1
            with pytest.raises(
                ValueError,
                match="detector 0 is random even without noise: it anticommutes with the .*(line|qubit)",
            ):
                qepg.compile_QEPG(text)
        else:
            qepg.compile_QEPG(text)
    assert 100 < refused < 350


def test_decimal_commas():
    """The functions of C read 0.25 as 0 if the program has set a German locale."""
    before = locale.setlocale(locale.LC_ALL)
    try:
        locale.setlocale(locale.LC_ALL, "de_DE.UTF-8")
        assert locale.localeconv()["decimal_point"] == ","
        faults = qepg.compile_QEPG("X_ERROR(0.25) 0\nM 0\nDETECTOR rec[-1]").faults()
    except locale.Error:
        pytest.skip("there is no German locale here")
    finally:
        locale.setlocale(locale.LC_ALL, before)
    assert faults["probability"].tolist() == [0.25]


def test_the_largest_numbers():
    """Qubits have the same limit as in Stim.

    Its limit for observables is higher, but not used by anybody.
    """
    text = "M {}\nOBSERVABLE_INCLUDE({}) rec[-1]"
    assert qepg.compile_QEPG(text.format(2**24 - 1, 2**24 - 1)).get_total_observable() == 2**24
    with pytest.raises(
        ValueError, match=r"line 2: OBSERVABLE_INCLUDE needs a whole number below 2\^24"
    ):
        qepg.compile_QEPG(text.format(0, 2**24))


def test_the_initial_state_is_zero():
    qepg.compile_QEPG("M 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]")
    for qubit in (0, 1):
        with pytest.raises(
            ValueError,
            match=rf"observable 0 is random even without noise: it anticommutes with the initial state \|0> of qubit {qubit}",
        ):
            qepg.compile_QEPG(f"M {1 - qubit}\nMX {qubit}\nOBSERVABLE_INCLUDE(0) rec[-1]")


def test_a_circuit_without_noise_has_depolarizing_noise_at_its_sites():
    """It means the same as the circuit with DEPOLARIZE1 written at every site, and Stim agrees."""
    count = 0
    for seed in range(20):
        circuit = stim.Circuit(random_circuit(np.random.default_rng(seed))).without_noise()
        found = flips(str(circuit), error_rate=0.1)
        assert found == [f.flips for f in single_faults(stim.Circuit(with_sites(circuit, 0.1)))]
        count += len(found)
    assert count > 2000
