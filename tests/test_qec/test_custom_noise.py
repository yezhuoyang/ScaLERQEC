"""CustomNoiseModel: against the published models, which are special cases, and operations that stay
perfect.
"""

import inspect
import textwrap
import warnings

import pytest
import stim

from scalerqec import (
    CustomNoiseModel,
    EM3NoiseModel,
    NoiseModel,
    SD6NoiseModel,
    SI1000NoiseModel,
    codes,
    logical_error_rate,
)

SURFACE = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=4)
PAIRS = stim.Circuit(
    "R 0 1 2\nTICK\nMPP X0*X1 Z2\nTICK\nMXX 0 1\nMZZ 1 2\nTICK\nH 0\nTICK\nM 0 1 2"
)
MIXED = stim.Circuit(
    "RX 0\nRY 1\nR 2\nTICK\nCX 0 1 1 2\nS 2\nTICK\nREPEAT 3 {\nMR 1\nMRX 0\nTICK\nCZ 1 "
    "2\nTICK\n}\nMY 1\nMX 0\nM 2"
)


def as_custom(p1, p2, meas, reset, idle):
    return CustomNoiseModel(
        after={
            "one-qubit gate": f"DEPOLARIZE1({p1})",
            "two-qubit gate": f"DEPOLARIZE2({p2})",
            "reset": f"FLIP({reset})",
            "parity measurement": "",
        },
        before={"measurement": f"FLIP({meas})"},
        wrong={"parity measurement": meas},
        idle=f"DEPOLARIZE1({idle})",
    )


@pytest.mark.parametrize(
    "circuit",
    [SURFACE, PAIRS, MIXED, codes.surface_code(3).memory(3)],
    ids=["surface", "pairs", "mixed", "css"],
)
def test_rates_per_class_are_a_special_case(circuit):
    p1, p2, meas, reset, idle = 0.001, 0.002, 0.003, 0.004, 0.005
    model = NoiseModel(0.1, p_1q=p1, p_2q=p2, p_meas=meas, p_reset=reset, p_idle=idle)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # two operations of a qubit in one time step
        assert str(as_custom(p1, p2, meas, reset, idle).apply(circuit)) == str(model.apply(circuit))


def test_a_name_goes_before_its_class():
    noise = CustomNoiseModel(
        after={
            "CX": "DEPOLARIZE2(0.1)",
            "two-qubit gate": "DEPOLARIZE1(0.2)",
            "one-qubit gate": ["X_ERROR(0.3)", "Z_ERROR(0.4)"],
            "H": " ",
        }
    )
    noisy = noise.apply(stim.Circuit("CX 0 1\nCZ 0 1\nS 0\nH 0"))
    assert noisy == stim.Circuit(
        "CX 0 1\nDEPOLARIZE2(0.1) 0 1\nCZ 0 1\nDEPOLARIZE1(0.2) 0 1\nS 0\nX_ERROR(0.3) "
        "0\nZ_ERROR(0.4) 0\nH 0"
    )


def test_a_measure_reset_is_both():
    noise = CustomNoiseModel(
        after={"reset": "FLIP(0.1)", "measurement": "Y_ERROR(0.4)"},
        before={"measurement": "FLIP(0.2)", "reset": "Y_ERROR(0.4)"},
        wrong={"measurement": 0.3},
    )
    assert noise.apply(stim.Circuit("MRX 0\nMR 1")) == stim.Circuit(
        "Z_ERROR(0.2) 0\nMRX(0.3) 0\nZ_ERROR(0.1) 0\nX_ERROR(0.2) 1\nMR(0.3) 1\nX_ERROR(0.1) 1"
    )
    assert CustomNoiseModel(before={"MR": "Z_ERROR(0.1)"}).apply(
        stim.Circuit("MR 1")
    ) == stim.Circuit("Z_ERROR(0.1) 1\nMR 1")


def test_a_measure_reset_needs_a_rule_for_both_halves():
    """Else it would be half perfect without a word, while M and then R are refused."""
    circuit = stim.Circuit("MR 0\nMRX 1")
    for one, other, where in (
        (dict(before={"measurement": "FLIP(0.01)"}), "reset", "after"),
        (dict(wrong={"measurement": 0.01}), "reset", "after"),
        (dict(after={"reset": "FLIP(0.01)"}), "measurement", "before"),
    ):
        with pytest.raises(ValueError, match=f"MR is a measurement .* no rule for the {other}"):
            CustomNoiseModel(**one).apply(circuit)
        # what the message proposes
        assert CustomNoiseModel(**one, **{where: {other: ""}}).apply(circuit) != circuit
    # a rule for the name says enough
    named = CustomNoiseModel(before={"MR": "FLIP(0.01)", "MRX": ""})
    assert named.apply(circuit) == stim.Circuit("X_ERROR(0.01) 0\nMR 0\nMRX 1")


@pytest.mark.parametrize(
    "rules, operation",
    [
        (dict(before={"parity measurement": "FLIP(0.01)"}), "MPP X0*X1"),
        (dict(after={"CX": "FLIP(0.01)"}), "CX 0 1"),
        (dict(after={"one-qubit gate": "FLIP(0.01)"}), "H 0"),
    ],
)
def test_flip_is_for_measurements_in_one_basis_and_resets(rules, operation):
    with pytest.raises(ValueError, match=r"FLIP\(0.01\) is the Pauli that a reset or"):
        CustomNoiseModel(**rules).apply(stim.Circuit(operation))
    pairs = CustomNoiseModel(before={"parity measurement": "FLIP(0.01)"})
    assert str(pairs.apply(stim.Circuit("MXX 0 1"))).startswith("Z_ERROR(0.01) 0 1")


@pytest.mark.parametrize("channel", ["HERALDED_ERASE(0.1)", "HERALDED_PAULI_CHANNEL_1(0,0,0,0.1)"])
def test_channels_with_results_are_refused(channel):
    """They would move all rec[-k] of the detectors."""
    with pytest.raises(ValueError, match="HERALDED_.* adds results of its own"):
        CustomNoiseModel(after={"R": channel})


def test_a_rule_for_a_large_rotation():
    """A rule for its name counts. Without one, it has the noise of the gates that replace it."""
    circuit = stim.Circuit("SPP X0*X1*X2")
    own = CustomNoiseModel(after={"SPP": "DEPOLARIZE1(0.01)"})
    assert own.apply(circuit) == stim.Circuit("SPP X0*X1*X2\nDEPOLARIZE1(0.01) 0 1 2")
    classes = {"two-qubit gate": "DEPOLARIZE2(0.01)", "one-qubit gate": ""}
    assert str(CustomNoiseModel(after=classes).apply(circuit)).count("DEPOLARIZE2") > 1


def test_the_bias_of_the_example():
    """The model in the docstring: any error with p, and p_Z = eta (p_X + p_Y)."""
    text = inspect.getdoc(CustomNoiseModel)
    names = {"CustomNoiseModel": CustomNoiseModel}
    exec(
        textwrap.dedent(text[text.index("    def biased") : text.index("    noisy = biased")]),
        names,
    )
    noisy = names["biased"](0.01, eta=100).apply(
        stim.Circuit("R 0 1\nRX 2\nTICK\nCX 0 1\nTICK\nM 0 1\nMX 2")
    )
    rates = {op.name: op.gate_args_copy() for op in noisy if op.name.startswith("PAULI")}
    x, y, z = rates["PAULI_CHANNEL_1"]
    assert x + y + z == pytest.approx(0.01) and z / (x + y) == pytest.approx(100)
    two = rates["PAULI_CHANNEL_2"]
    phase = two[2] + two[11] + two[14]  # IZ, ZI and ZZ
    assert sum(two) == pytest.approx(0.01) and phase / (sum(two) - phase) == pytest.approx(100)


def test_rules_of_the_wrong_kind():
    for wrong in "DEPOLARIZE1(0.01)", 0.01, ["X_ERROR(0.01)"]:
        with pytest.raises(TypeError, match="after must be a dictionary such as"):
            CustomNoiseModel(after=wrong)
    with pytest.raises(ValueError, match="a channel is a text"):
        CustomNoiseModel(after={"R": 0.01})
    with pytest.raises(ValueError, match="must be a probability"):
        CustomNoiseModel(wrong={"M": "0.01"})


def test_idle_noise_depends_on_the_step():
    ideal = stim.Circuit("R 0 1 2\nTICK\nCX 0 1\nTICK\nH 0\nTICK\nMR 1\nTICK\nTICK\nM 0 1 2")
    rules = dict.fromkeys(("reset", "measurement", "one-qubit gate", "two-qubit gate"), "")
    noise = CustomNoiseModel(
        after=rules,
        idle={"measurement": "X_ERROR(0.1)", "CX": "Y_ERROR(0.2)", "any": "Z_ERROR(0.3)"},
    )
    assert noise.apply(ideal) == stim.Circuit(
        "R 0 1 2\nTICK\nCX 0 1\nY_ERROR(0.2) 2\nTICK\nH 0\nZ_ERROR(0.3) 1 2\nTICK\nMR "
        "1\nX_ERROR(0.1) 0 2\nTICK\nZ_ERROR(0.3) 0 1 2\nTICK\nM 0 1 2"
    )
    only = CustomNoiseModel(after=rules, idle={"MR": "X_ERROR(0.1)"})  # nothing for other steps
    assert str(only.apply(ideal)).count("ERROR") == 1


@pytest.mark.parametrize(
    "model",
    [
        SD6NoiseModel(0.01),
        SI1000NoiseModel(0.01),
        NoiseModel(0.01, p_idle=0.01),
        as_custom(0.01, 0.01, 0.01, 0.01, 0.01),
    ],
    ids=lambda m: type(m).__name__,
)
def test_ideal_operations(model):
    noisy = model.apply(
        stim.Circuit(
            "R[ideal] 0 1\nTICK\nH 0\nTICK\nREPEAT 2 {\nCX[ideal] 1 2\nTICK\n}\nMR 0\nM[ideal] 1"
        )
    )
    lines = str(noisy).splitlines()
    # no idle noise in a step with only perfect operations, also not for qubit 2
    assert lines[:3] == ["R[ideal] 0 1", "TICK", "H 0"]
    assert "ERROR" not in "".join(line for line in lines if "[ideal]" in line)
    assert not any(
        "DEPOLARIZE" in line
        for line in str(noisy[-4 - (lines[-1] != "M[ideal] 1") :]).splitlines()
        if "2" in line.split()
    )
    assert lines[-1].startswith("M[ideal] 1") or lines[-2].startswith("M[ideal] 1")


def test_an_ideal_operation_keeps_its_qubit_busy():
    noisy = SI1000NoiseModel(0.01).apply(stim.Circuit("R 0\nR[ideal] 1\nTICK\nM 0 1 2"))
    assert noisy == stim.Circuit(
        "R 0\nX_ERROR(0.02) 0\nR[ideal] 1\nDEPOLARIZE1(0.001) 2\nDEPOLARIZE1(0.02) 1 "
        "2\nTICK\nX_ERROR(0.05) 0 1 2\nM 0 1 2"
    )


def test_ideal_operations_of_other_models():
    assert EM3NoiseModel(0.01).apply(stim.Circuit("MPP[ideal] X0*X1")) == stim.Circuit(
        "MPP[ideal] X0*X1"
    )
    big = stim.Circuit("SPP[ideal] X0*X1*X2")
    assert as_custom(0.01, 0.01, 0.01, 0.01, 0).apply(big) == NoiseModel(0.01).apply(big) == big
    rotation = stim.Circuit("SPP X0*X1*X2")
    assert (
        as_custom(0.01, 0.01, 0.01, 0.01, 0).apply(rotation)
        == NoiseModel(0.01).apply(rotation)
        != rotation
    )


def test_feedback_has_no_noise():
    circuit = stim.Circuit("M 0\nCX rec[-1] 1")
    assert CustomNoiseModel(before={"M": "X_ERROR(0.1)"}).apply(circuit) == stim.Circuit(
        "X_ERROR(0.1) 0\nM 0\nCX rec[-1] 1"
    )


@pytest.mark.parametrize(
    "arguments, message",
    [
        (dict(after={"CNOTT": "X_ERROR(0.1)"}), "'CNOTT' is no gate of Stim"),
        (dict(after={"any": "X_ERROR(0.1)"}), "'any' is no gate of Stim"),
        (dict(after={"H": "NOISE(0.1)"}), "is no channel: write a noise instruction"),
        (dict(after={"H": "H"}), "is no channel"),
        (dict(after={"H": "X_ERROR(1.5)"}), "is no channel"),
        (dict(after={"H": "X_ERROR(0.1) 0"}), "is no channel"),
        (dict(wrong={"M": 2}), r"wrong\['M'\] must be a probability"),
        (dict(idle="DEPOLARIZE2(0.1)"), "no channel for an idle qubit"),
        (dict(idle={"M": "FLIP(0.1)"}), "no channel for an idle qubit"),
    ],
)
def test_wrong_models(arguments, message):
    with pytest.raises(ValueError, match=message):
        CustomNoiseModel(**arguments)


def test_nothing_is_forgotten():
    noise = CustomNoiseModel(after={"CX": "DEPOLARIZE2(0.1)"})
    with pytest.raises(
        ValueError,
        match='no rule for H, which is a one-qubit gate. If it has no noise, say so: after={"H": ""}',
    ):
        noise.apply(stim.Circuit("H 0"))
    with pytest.raises(ValueError, match="needs an operation on two qubits"):
        CustomNoiseModel(after={"MPP": "DEPOLARIZE2(0.1)"}).apply(stim.Circuit("MPP X0*X1*X2"))
    with pytest.raises(ValueError, match="already has a readout error"):
        CustomNoiseModel(wrong={"M": 0.1}).apply(stim.Circuit("M(0.1) 0"))
    with pytest.raises(TypeError, match="expects a stim.Circuit"):
        noise.apply("H 0")


def test_biased_noise_in_an_experiment():
    """Only IZ, ZI and ZZ errors: they never flip logical Z."""
    after = {
        "two-qubit gate": "PAULI_CHANNEL_2(0, 0, 0.01, 0, 0, 0, 0, 0, 0, 0, 0, 0.01, 0, 0, 0.01)",
        "reset": "",
        "measurement": "",
    }
    noise = CustomNoiseModel(after=after, idle="Z_ERROR(0.01)")
    code = codes.surface_code(3)
    silent = noise.apply(code.memory(3, "Z")).detector_error_model(approximate_disjoint_errors=True)
    assert not any(
        t.is_logical_observable_id()
        for e in silent.flattened()
        if e.type == "error"
        for t in e.targets_copy()
    )
    answer = logical_error_rate(code.memory(3, "X"), noise=noise, seconds=3, rel_err=0.1)
    assert answer.ler > 0.01 and "CustomNoiseModel" in str(answer)
