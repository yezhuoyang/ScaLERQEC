"""Noise models as texts: the same tree from text and from Python, the noise that they mean, and what is refused."""

import random
import warnings
from fractions import Fraction as F

import numpy as np
import pytest
import stim

from scalerqec import (
    EM3NoiseModel,
    NoiseModel,
    SD6NoiseModel,
    SI1000NoiseModel,
    SIDNoiseModel,
    codes,
    diagnose,
    logical_error_rate,
)
from scalerqec.language import LanguageError
from scalerqec.language.lean import Library
from scalerqec.language.reader import SUBSCRIPTS
from scalerqec.leakage import LeakageExperiment
from scalerqec.logicalq import (
    Noise,
    Rate,
    Unproved,
    depolarize,
    depolarize2,
    flip,
    noise,
    pauli,
    program,
    uniform,
)
from scalerqec.places import used_qubits
from scalerqec.QEC.distance import circuit_distance
from scalerqec.rare import Experiment, monte_carlo

from .noise_reference import noisy, random_circuit, read
from .noises import NOISES

SURFACE = codes.surface_code(3).memory(4, common_readout=True)


def shown(text, circuit, **options):
    """The lines of the noisy circuit of a model that promises nothing."""
    return str(noise(text).apply(stim.Circuit(circuit), **options)).split("\n")


# One tree


@pytest.mark.parametrize("name", NOISES)
def test_the_printed_text_gives_the_same_model(name):
    model = noise(NOISES[name])
    assert noise(str(model)) == model and noise(model.text) == model
    assert model.title == name and str(model).startswith(f"noise {model.spec} ≔\n")
    assert (
        "\n  ".join(["", *str(model.program).split("\n")]) == str(model.definition).split("≔", 1)[1]
    )


def test_every_sign_can_be_typed():
    plain = noise(
        "noise A (p : Real) (S : Set (Qubit * Qubit)) (h : Qubit -> Real) |= p <= 1/5, each <= 2*p := "
        "let z := sqrt(p) ; gate2(a, b) if (a, b) notin S |-> depolarize2(z) after ; gate1 |-> nothing ; "
        "gate2 |-> {X(a) : p} after ; measure |-> nothing".replace(
            "gate2 |-> {X(a) : p}", "gate2(a, b) |-> {X(a) : p}"
        )
    )
    assert plain == noise(
        "noise A (p : ℝ) (S : Set (𝒬 × 𝒬)) (h : 𝒬 → ℝ) ⊨ p ≤ 1/5, each ≤ 2·p ≔ "
        "let z ≔ √(p) ; gate₂(a, b) if (a, b) ∉ S ↦ depolarize₂(z) after ; gate₁ ↦ nothing ; "
        "gate₂(a, b) ↦ {X(a) : p} after ; measure ↦ nothing"
    )


def test_names_can_have_a_subscript():
    """T1 and T₁ are the same name, in a text and in Python."""
    text = (
        "noise A (T₁ t₁ : ℝ) ⊨ t₁/T₁ ≤ 3/4, independent, local ≔ let x₂ ≔ t₁/T₁ ; "
        "idle(q₁) if q₁ ≠ 3 ↦ depolarize(x₂) ; gate₁, gate₂, reset, measure ↦ nothing"
    )
    model = noise(text)
    assert noise(text.translate(SUBSCRIPTS)) == model
    assert "(T₁ t₁ : ℝ)" in str(model) and "idle(q₁) if q₁ ≠ 3" in str(model)

    time, t = Rate("T1"), Rate("t₁")
    built = Noise("A", time, t)
    x = built.let("x2", t / time)
    built.idle(depolarize(x), where="idle(q1) if q1 ≠ 3")
    built.none("gate1, gate2, reset, measure")
    built.promise("t1/T1 <= 3/4", "independent", "local")
    assert built == model

    noisy = model(T1=30, t1=0.3).compile(unproved=True).apply(stim.Circuit("H 0\nTICK\nM 0 1 3"))
    assert str(noisy) == "H 0\nDEPOLARIZE1(0.01) 1\nTICK\nM 0 1 3"
    with pytest.raises(TypeError, match="no open number T₂"):
        model(T2=3)
    with pytest.raises(LanguageError, match="there is no name T₂|T₂"):
        noise(text.replace("≔ t₁/T₁", "≔ t₁/T₂"))
    marks = noise(
        "noise A (p : ℝ) ≔ at round1 ↦ depolarize(p)"
    )  # a mark has the name of the circuit
    assert "at round1 ↦" in str(marks)


def test_a_model_that_is_built_is_the_one_that_is_written():
    p = Rate("p")
    built = Noise("SI1000", p)
    built.after("gate2", depolarize2(p))
    built.after("gate1", depolarize(p / 10))
    built.after("reset", flip(2 * p))
    built.before("measure", flip(5 * p))
    built.idle(depolarize(p / 10))
    built.wait(depolarize(2 * p))
    built.promise("p <= 1/5", "independent", "local", "each <= 5*p", "Pauli", "ideal if p = 0")
    assert built == noise(NOISES["SI1000"])

    eta = Rate("η")
    built = Noise("Biased", p, eta)
    z, o = built.let("z", p * eta / (1 + eta)), built.let("o", p / (1 + eta))
    pairs = {"Z(a)": z / 3, "Z(b)": z / 3, "Z(a)·Z(b)": z / 3}
    built.after("gate2(a, b)", pauli(pairs, others=o / 12))
    built.none("gate1")
    built.after("RX", pauli(Z=z + o / 2))
    built.after("reset", pauli(X=o))
    built.before("MX", pauli(Z=z + o / 2))
    built.before("measure", pauli(X=o))
    built.idle(pauli(X=o / 2, Y=o / 2, Z=z))
    built.promise("p <= 3/4", "independent", "local", "each <= p", "Pauli", "ideal if p = 0")
    assert built == noise(NOISES["Biased"])

    built = Noise("Uniform", p, "data : Set 𝒬")
    built.after("RX(q) if q ∉ data", flip(p), depolarize(p))
    built.before("MX(q) if q ∉ data", depolarize(p), flip(p))
    built.after("reset", flip(p))
    built.before("measure", flip(p))
    built.after("gate1", depolarize(p))
    built.after("gate2", depolarize2(p))
    built.at("round", depolarize(p))
    built.promise("p <= 3/4", "independent", "local", "each <= 2*p", "Pauli", "ideal if p = 0")
    assert built == noise(NOISES["Uniform"])

    built = Noise("Waiting", p, "T : ℝ", "quiet : Set 𝒬")
    built.after("gate2", depolarize2(p))
    built.after("gate1", depolarize(p / 10))
    built.none("reset, measure")
    built.none("joint(a)")
    built.flip_result("joint(a, b)", p)
    built.after("joint(a, b)", depolarize2(Rate("√(p)") * p))
    built.idle(depolarize("3/4·(1 − exp(−600/T))"), where="idle during measure, reset")
    built.idle(depolarize(p**2), where="idle(q) if q ≠ 3 ∧ (q ∈ quiet ∨ p ≥ 0.001)")
    built.idle(depolarize(0.0001, tag="idle in_quiet_steps"))
    built.promise("p ≤ 1/10")
    assert built == noise(NOISES["Waiting"])

    built = Noise("EM3", p)
    built.after("joint", uniform(p))
    built.rule("gate₁ ↦ depolarize(p) after")
    assert str(built.program) == "joint ↦ uniform(p) ;\ngate₁ ↦ depolarize(p) after"


def test_the_word_of_an_earlier_version_is_read_too():
    """1.5.0 wrote ``wrong(p)`` for what is ``flip_result(p)`` in Python."""
    old, new = (
        noise(f"noise A (p : ℝ) ⊨ p ≤ 1/2 ≔ measure ↦ {x}(p)") for x in ("wrong", "flip_result")
    )
    assert old == new and str(old.program) == "measure ↦ flip_result(p)"
    built = Noise("A", Rate("p"))
    built.wrong("measure", Rate("p"))
    built.promise("p ≤ 1/2")
    assert built == new


def test_numbers_in_python_are_the_decimal_numbers_that_people_see():
    built = Noise("A")
    built.after("gate1", depolarize(1e-5), depolarize(F(1, 3)))
    built.after("reset", flip(np.float64(0.1)))
    built.before("measure", flip(1 - 0.1 * Rate(3)))
    assert str(built.program).split(" ;\n") == [
        "gate₁ ↦ depolarize(0.00001) after, depolarize(1/3) after",
        "reset ↦ flip(0.1) after",
        "measure ↦ flip(1 − 0.1·3) before",
    ]
    assert noise(str(built)) == built


# Every number is the double next to the exact one


@pytest.mark.parametrize("p", [0.003, 0.007, 0.0123456789, 1e-9, F(1, 700)])
def test_a_rate_is_the_double_next_to_the_exact_number(p):
    exact = p if isinstance(p, F) else F(str(p) if p > 1e-5 else "0.000000001")
    model = noise("noise A (p : ℝ) ≔ gate₁ ↦ depolarize(p/10) after, {Z : 3·p} after")
    circuit = model(p=p).apply(stim.Circuit("H 0"))
    assert circuit[1].gate_args_copy() == [float(exact / 10)]
    assert circuit[2].gate_args_copy() == [float(3 * exact)]
    old = SI1000NoiseModel(float(p)).apply(stim.Circuit("H 0"))
    assert F(old[1].gate_args_copy()[0]) == F(float(F(repr(float(p))) / 10))


def test_functions():
    text = "noise A (p : ℝ) ≔ gate₁ ↦ {Z : √(p)} after, {Y : exp(−p)} after, {X : max(p, 1/5, min(p, 3))} after, {Z : p^(1/2)} after"
    circuit = noise(text)(p=0.25).apply(stim.Circuit("H 0"))
    assert [op.gate_args_copy()[0] for op in circuit[1:]] == [0.5, np.exp(-0.25), 0.25, 0.5]


# The noise of a circuit


def models(rng):
    """An old model, its text if it has one, and its rates for the reference."""
    p = rng.choice([0.001, 0.003, 0.1, 1e-5, 0.0123456789, 0.0])
    q = {
        k: rng.choice([0.0, 0.007, 0.01])
        for k in ("one", "two", "reset", "measure", "idle", "wait")
    }
    names = {"one": "p_1q", "two": "p_2q", "reset": "p_reset", "measure": "p_meas"}
    names |= {"idle": "p_idle", "wait": "p_resonator_idle"}
    given = {names[k]: v for k, v in q.items()}
    e = F(repr(p))
    same = dict(one=e, two=e, reset=e, measure=e, idle=e)
    si = dict(one=e / 10, two=e, reset=2 * e, measure=5 * e, idle=e / 10, wait=2 * e)
    return [
        (SD6NoiseModel(p), noise(NOISES["SD6"])(p=p), same, False),
        (SI1000NoiseModel(p), noise(NOISES["SI1000"])(p=p), si, False),
        (SI1000NoiseModel(p, **given), None, q, False),
        (NoiseModel(p), None, {**same, "joint": e, "idle": 0}, True),
        (NoiseModel(p, **given), None, {**q, "joint": q["measure"]}, True),
    ]


@pytest.mark.parametrize("seed", range(60))
def test_the_noise_is_the_one_of_the_reference(seed):
    """Random circuits with every operation, loops, feedback, and operations that stay perfect."""
    rng = random.Random(seed)
    for old, written, rates, joint in models(rng):
        circuit = random_circuit(rng, joint)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # qubits with two operations in one time step
            made = old.apply(circuit)
            if written:
                assert written.apply(circuit, unproved=True) == made
        assert read(made) == noisy(circuit, **rates), f"{old.written}\n{circuit}"


@pytest.mark.parametrize(
    "old, new",
    [
        ("gate₂ ↦ depolarize₂(p)", "gate₂ ↦ depolarize(p)"),
        ("depolarize₂(p) after", "depolarize₂(p) before"),
        ("depolarize(p/10) after", "depolarize(p) after"),
        ("reset ↦ flip(2·p)", "reset ↦ {Z : 2·p}"),
        ("reset ↦ flip(2·p)", "MRX ↦ nothing ; reset ↦ flip(2·p)"),
        ("measure ↦ flip(5·p) before", "measure ↦ flip(5·p) after"),
        ("measure ↦ flip(5·p) before", "measure ↦ flip_result(5·p)"),
        ("idle ↦ depolarize(p/10)", "idle ↦ {X : p/30, Y : p/30, Z : p/30}, {Z : p/10}"),
        ("wait ↦ depolarize(2·p)", "idle during measure, reset ↦ depolarize(2·p)"),
        ("wait ↦ depolarize(2·p)", "wait ↦ depolarize(p)"),
    ],
)  # fmt: skip
def test_the_reference_notices_another_rule(old, new):
    """The comparison above is not empty."""
    text = NOISES["SI1000"]
    assert text.count(old) == 1
    if old.startswith("wait") and "during" in new:  # the special rule comes first
        text, new = text.replace("idle ↦", f"{new} ;\n idle ↦"), "wait ↦ {X : 0}"
    changed = noise(text.replace(old, new))(p=0.01)
    e = F(1, 100)
    rates = dict(one=e / 10, two=e, reset=2 * e, measure=5 * e, idle=e / 10, wait=2 * e)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        circuits = [random_circuit(random.Random(k), joint=False) for k in range(20)]
        made = [read(changed.apply(c, unproved=True)) for c in circuits]
    assert any(m != noisy(c, **rates) for m, c in zip(made, circuits))


def test_the_old_names_are_the_written_models():
    pairs = [
        (SD6NoiseModel(0.003), "SD6"),
        (SI1000NoiseModel(0.003), "SI1000"),
        (SIDNoiseModel(0.003), "SID"),
    ]
    for old, name in pairs:
        text = noise(NOISES[name])
        rules = [{*str(m.program).split(" ;\n")} for m in (old.written, text)]
        assert rules[0] == rules[1] or name == "SID"
        circuit = codes.color_code(3).memory(3) if name == "SID" else SURFACE
        assert old.apply(circuit) == text(p=0.003).apply(circuit, unproved=True)
    pair = stim.Circuit("R 0 1 2\nTICK\nMPP X0*X1 Z2\nTICK\nMZZ 1 2\nH 0\nTICK\nM 0 1 2")
    assert EM3NoiseModel(0.01).apply(pair) == noise(NOISES["EM3"])(p=0.01).apply(
        pair, unproved=True
    )


def test_results_say_if_a_promise_is_not_proved(without_lean):
    """In the words that programs use. The old classes never refuse."""
    circuit = stim.Circuit("R 0\nTICK\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    much = SD6NoiseModel(0.8)
    assert not much.written.definition.promises
    said = "SD6NoiseModel, p = 0.8, SPECIFICATION NOT PROVED: p = 0.8 is not in the range p ≤ 3/4"
    assert much.said == said
    assert logical_error_rate(circuit, noise=SI1000NoiseModel(0.15)).noise.endswith(
        "p = 0.15, SPECIFICATION NOT PROVED: there is no record of the proof"
    )
    # rates of your own are another model, and it promises nothing
    own = SI1000NoiseModel(0.3, p_meas=0.1), SI1000NoiseModel(0), NoiseModel(0.8, p_1q=0)
    assert [m.doubt for m in own] == ["", "", ""]
    assert not any(m.written.definition.promises for m in own)
    model = noise("noise Mine (p : ℝ) ≔ measure ↦ flip(p) before ; reset ↦ nothing")(p=0.1)
    assert logical_error_rate(circuit, noise=model).noise == "Mine(p = 0.1)"


def test_the_published_models_are_proved(monkeypatch, tmp_path):
    """The package has the records, and no result starts Lean."""
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    monkeypatch.setattr(Library, "ask", None)
    models = SD6NoiseModel, SI1000NoiseModel, EM3NoiseModel, SIDNoiseModel, NoiseModel
    for model in models:
        assert model(0.01).said == f"{model.__name__}, p = 0.01", "run verified/prob/records.py"
        assert len(model(0.01).written.definition.promises) > 6  # six and the equations


def test_the_error_model_is_the_same_as_before():
    """A detector error model that this package has always made: every rate only once."""
    circuit = stim.Circuit(
        "R 0 1\nTICK\nCX 0 1\nTICK\nM 1\nDETECTOR rec[-1]\nTICK\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    dem = noise(NOISES["SI1000"])(p=0.01).apply(circuit, unproved=True).detector_error_model()
    by_hand = stim.Circuit(
        "R 0 1\nX_ERROR(0.02) 0 1\nTICK\nCX 0 1\nDEPOLARIZE2(0.01) 0 1\nTICK\nX_ERROR(0.05) 1\nM 1\nDETECTOR rec[-1]\n"
        "DEPOLARIZE1(0.001) 0\nDEPOLARIZE1(0.02) 0\nTICK\nX_ERROR(0.05) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    assert dem == by_hand.detector_error_model()


# Rules


def test_the_first_rule_that_fits_counts():
    text = """noise A ≔
      CX(a, b) if a = 0 ↦ {Z(a) : 0.1} after ; CNOT ↦ {X : 0.2} after ; gate₂ ↦ depolarize₂(0.3) after ;
      S, H ↦ nothing ; gate₁ ↦ {Y : 0.4} before"""
    assert shown(text, "CX 0 1 2 3 4 5\nCZ 0 1\nH 0\nX 0") == [
        *("CX 0 1", "E(0.1) Z0", "CX 2 3 4 5", "X_ERROR(0.2) 2 3 4 5"),
        *("CZ 0 1", "DEPOLARIZE2(0.3) 0 1", "H 0", "Y_ERROR(0.4) 0", "X 0"),
    ]


def test_the_number_of_qubits_belongs_to_a_rule():
    text = "noise A ≔ joint(a) ↦ {Z(a) : 0.1} after ; joint(a, b) ↦ flip_result(0.2), depolarize₂(0.3) after ; joint(a, b, c) ↦ {X(a)·Y(c) : 0.4} before"
    assert shown(text, "MPP X0 X0*X1 X0*X1*X2\nMZZ 1 2") == [
        *("MPP X0", "Z_ERROR(0.1) 0", "MPP(0.2) X0*X1", "DEPOLARIZE2(0.3) 0 1"),
        *("E(0.4) X0 Y2", "MPP X0*X1*X2", "MZZ(0.2) 1 2", "DEPOLARIZE2(0.3) 1 2"),
    ]
    with pytest.raises(ValueError, match="A has no rule for MPP, which is a parity measurement"):
        shown(text, "MPP X0*X1*X2*X3")


def test_a_measure_reset_is_a_measurement_and_then_a_reset():
    half = "measure ↦ flip(0.1) before ; RX ↦ {Y : 0.2} after ; reset ↦ flip(0.3) after"
    assert shown(f"noise A ≔ {half}", "MR 0\nMRX 1") == [
        *("X_ERROR(0.1) 0", "MR 0", "X_ERROR(0.3) 0", "Z_ERROR(0.1) 1", "MRX 1", "Y_ERROR(0.2) 1"),
    ]
    # noise between the two has a place only if they are two instructions
    between = "measure ↦ flip_result(0.1), depolarize(0.2) after ; reset ↦ {Y : 0.3} before, flip(0.4) after"
    assert shown(f"noise A ≔ {between}", "MRX[mine] !0") == [
        *("MX[mine](0.1) !0", "DEPOLARIZE1(0.2) 0", "Y_ERROR(0.3) 0", "RX[mine] 0"),
        "Z_ERROR(0.4) 0",
    ]
    assert shown(f"noise A ≔ MR ↦ {{X : 0.5}} before, {{Z : 0.6}} after ; {between}", "MR 0") == [
        *("X_ERROR(0.5) 0", "MR 0", "Z_ERROR(0.6) 0"),
    ]
    with pytest.raises(
        ValueError, match="MR is a measurement and a reset, and A has no rule for the reset"
    ):
        shown("noise A ≔ measure ↦ nothing", "MR 0")


def test_choices():
    text = "noise A ≔ gate₁ ↦ {X : 0.1, Z : 0.2}[mine] after, {Y : 0.3, others : 0.01} after ; gate₂(a, b) ↦ {Z(b) : 0.1, others : 0.01} after"
    pair = ", ".join("0.1" if k == 2 else "0.01" for k in range(15))
    assert shown(text, "H 0\nCX 3 2") == [
        *("H 0", "PAULI_CHANNEL_1[mine](0.1, 0, 0.2) 0", "PAULI_CHANNEL_1(0.01, 0.3, 0.01) 0"),
        *("CX 3 2", f"PAULI_CHANNEL_2({pair}) 3 2"),
    ]
    # at most one of them, on any number of qubits: the second has 0.25/(1 − 0.5)
    text = "noise A ≔ joint(a, b, c) ↦ {X(a)·X(b)·X(c) : 1/2, Z(b) : 1/4, Y(c) : 1/4} after"
    assert shown(text, "MPP X0*X1*X2") == [
        *("MPP X0*X1*X2", "E(0.5) X0 X1 X2", "ELSE_CORRELATED_ERROR(0.5) Z1"),
        "ELSE_CORRELATED_ERROR(1) Y2",
    ]


def test_tables_and_sets():
    model = noise(NOISES["Calibrated"])
    circuit = stim.Circuit("CX 0 1 2 3\nTICK\nH 0 1 2\nTICK\nM 0 1 2")
    table = np.zeros((4, 4))
    table[0, 1], table[2, 3] = 0.01, 0.02
    given = dict(h=[0.001, 0.001, 0.002], t=lambda q: 0.0001 * q, m={0: 0.01, 1: 0.02, 2: 0.02})
    made = model(g=table, **given).apply(circuit, unproved=True)
    assert str(made).split("\n") == [
        *("CX 0 1", "DEPOLARIZE2(0.01) 0 1", "CX 2 3", "DEPOLARIZE2(0.02) 2 3", "TICK"),
        *("H 0 1", "DEPOLARIZE1(0.001) 0 1", "H 2", "DEPOLARIZE1(0.002) 2", "Z_ERROR(0.0003) 3"),
        *("TICK", "M(0.01) 0", "M(0.02) 1 2"),
    ]
    assert model(g=table, **given) == model(g=dict(np.ndenumerate(table)), **given)
    with pytest.raises(ValueError, match=r"g has no value for the qubits \(2, 3\)"):
        model(g={(0, 1): 0.01}, **given).apply(circuit, unproved=True)
    with pytest.raises(ValueError, match="h has no value for qubit 2"):
        model(g=table, **{**given, "h": [0, 0]}).apply(circuit, unproved=True)
    with pytest.raises(TypeError, match="g : 𝒬 × 𝒬 → ℝ needs a dictionary"):
        model(g=[1, 2])


def test_idle_noise_depends_on_the_step():
    text = """noise A ≔ gate₁, gate₂, reset, measure ↦ nothing ;
        idle(q) during measure if q ≠ 3 ↦ {X : 0.1} ; idle during CX, measure ↦ {Y : 0.2} ; idle ↦ {Z : 0.3} ;
        wait(q) if q = 0 ↦ {X : 0.4} ; wait ↦ {Y : 0.5}"""
    circuit = "R 0 1 2 3\nTICK\nCX 0 1\nTICK\nMR 1\nH 0\nTICK\nCZ 0 1\nTICK\nTICK\nM 0"
    assert shown(text, circuit) == [
        *("R 0 1 2 3", "TICK", "CX 0 1", "Y_ERROR(0.2) 2 3", "TICK", "MR 1", "H 0"),
        *("X_ERROR(0.1) 2", "Y_ERROR(0.2) 3", "X_ERROR(0.4) 0", "Y_ERROR(0.5) 2 3", "TICK"),
        *("CZ 0 1", "Z_ERROR(0.3) 2 3", "TICK", "Z_ERROR(0.3) 0 1 2 3", "TICK", "M 0"),
    ]
    assert not any(x.endswith(" 3") for x in shown(text, circuit, idle_qubits=[2])[1:])


def test_two_operations_in_one_time_step():
    model = noise(NOISES["Crosstalk"])(p=0.1, near={(1, 2), (5, 0)}, twin=lambda q: 9 - q)
    circuit = "CX 0 1 2 3 4 5\nH 8\nM 1\nTICK\nH 7\nREPEAT 2 {\nTICK\nH 8 7\nM 2 1\n}"
    made = str(model.apply(stim.Circuit(circuit), unproved=True).flattened()).split("\n")
    near = "E[crosstalk](0.01) Z{0} Z{1}", "ELSE_CORRELATED_ERROR[crosstalk](0.00505051) X{0} X{1}"
    step = ["H 8 7", "M 2 1", "E(0.1) Z8", "E(0.1) Z7"]
    assert made == [
        *("CX 0 1 2 3 4 5", "DEPOLARIZE2(0.1) 0 1 2 3 4 5", "H 8", "M 1"),
        *(line.format(1, 2) for line in near),
        *(line.format(5, 0) for line in near),
        *("E(0.1) Z8", "TICK", "H 7", "TICK", *step, "TICK", *step),
    ]
    for text, why in (
        ("CX 0 1", "it has no TICK"),
        ("TICK\nREPEAT 2 {\nH 0\n}", "a loop without a TICK"),
    ):
        with pytest.raises(ValueError, match=why):
            model.apply(stim.Circuit(text), unproved=True)


# Marks


def test_noise_at_a_mark():
    model = noise(NOISES["Phenomenological"])(p=0.01, q=0.02)
    marked = codes.surface_code(3).memory(5, marks=True)
    made = model.apply(marked, unproved=True)
    assert str(made).count("I_ERROR") == 0 and made.num_measurements == marked.num_measurements
    data = [op for op in made.flattened() if op.name == "DEPOLARIZE1"]
    assert len(data) == 5 and all(str(op) == "DEPOLARIZE1(0.01) 0 1 2 3 4 5 6 7 8" for op in data)
    plain = codes.surface_code(3).memory(5)
    found = model.apply(plain, data=range(9), unproved=True)
    assert found.flattened() == made.flattened()
    with pytest.raises(
        ValueError,
        match=r"has noise at the mark round, and the circuit has no I_ERROR\[round\]: give",
    ):
        model.apply(plain, unproved=True)
    with pytest.raises(ValueError, match="there is no round"):
        model.apply(stim.Circuit("R 0\nTICK\nM 0"), data=[0], unproved=True)
    with pytest.raises(ValueError, match="has no rule 'at round'"):
        noise("noise A ≔ measure ↦ nothing").apply(plain, data=[0])


def test_marks_without_a_rule_stay_and_have_no_time():
    text = "noise A ≔ gate₁, reset, measure ↦ nothing ; idle ↦ {Z : 0.1} ; at pulse(a, b) ↦ {X(a)·X(b) : 0.2} ; at pulse ↦ {Y : 0.3}"
    assert shown(
        text,
        "R 0 1\nI_ERROR[round] 0\nTICK\nI_ERROR[my pulse] 1\nH 0\nTICK\nII_ERROR[pulse] 0 1\nM 0 1",
    ) == [
        *("R 0 1", "I_ERROR[round] 0", "TICK", "Y_ERROR(0.3) 1", "H 0", "Z_ERROR(0.1) 1", "TICK"),
        *("E(0.2) X0 X1", "M 0 1"),
    ]


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"common_readout": True},
        {"common_readout": "two steps"},
        {"scheme": "flag"},
        {"scheme": "shor"},
        {"basis": "XZ"},
        {"ideal": "start end"},
    ],
)
@pytest.mark.parametrize("rounds", [1, 2, 5])
def test_every_round_has_one_mark(options, rounds):
    code = codes.surface_code(3)
    marked, plain = (code.memory(rounds, marks=m, **options) for m in (True, False))
    lines = [str(op) for op in marked.flattened()]
    assert lines.count("I_ERROR[round] 0 1 2 3 4 5 6 7 8") == rounds
    assert [x for x in lines if "I_ERROR" not in x] == [str(op) for op in plain.flattened()]
    # it comes before the first gate of the round
    first = next(k for k, line in enumerate(lines) if line.startswith("CX"))
    assert lines.index("I_ERROR[round] 0 1 2 3 4 5 6 7 8") < first
    assert "I_ERROR[round]" in str(codes.stability_patch(4, 4).stability(2, marks=True))


# Mistakes, with their places


@pytest.mark.parametrize(
    "text, message",
    [
        ("noise A ≔", "line 1, column 1: A has no rule"),
        ("noise A gate₁ ↦ nothing", "line 1, column 9: expected '≔' and the rules"),
        ("noise A ≔ gate₁", "line 1, column 16: expected '↦' and what happens there"),
        ("noise A ≔ gate₁ ↦", "expected a channel: depolarize, depolarize₂, flip, flip_result, uniform, erase or {X : p, ...}"),
        ("noise A ≔\n gate₁ ↦ nothing\n gate₂ ↦ nothing", "line 3, column 2: expected ';' and the next rule"),
        ("noise A ≔ measurement ↦ nothing", "line 1, column 11: there is no operation 'measurement'; is it measure?"),
        ("noise A ≔ TICK ↦ nothing", "there is no operation 'TICK': write gate₁, gate₂"),
        ("noise A ≔ gate₁ ↦ noisy(0.1) after", "line 1, column 19: there is no channel 'noisy'"),
        ("noise A ≔ gate₁ ↦ depolarize(p) after", "line 1, column 30: there is no p here: the model has no parameters"),
        ("noise A (q r : ℝ) ≔ gate₁ ↦ depolarize(p) after", "there is no p here: there is q and r"),
        ("noise A ≔ gate₁ ↦ depolarize(0.1)", "'depolarize(0.1)' needs 'before' or 'after'"),
        ("noise A ≔ gate₁ ↦ depolarize₂(0.1) after", "depolarize₂ needs two qubits, and here is one"),
        ("noise A ≔ gate₁(a, b) ↦ nothing", "gate₁ acts on 1 qubit, not on 2"),
        ("noise A ≔ gate₂(a) ↦ nothing", "gate₂ acts on 2 qubits, not on 1"),
        ("noise A ≔ gate₂(a, a) ↦ nothing", "two qubits have the same name"),
        ("noise A (a : ℝ) ≔ gate₁(a) ↦ nothing", "a is there twice"),
        ("noise A ≔ gate₂(a, b) ↦ {Z(c) : 0.1} after", "line 1, column 26: 'Z(c)' names c, and the rule does not"),
        ("noise A ≔ gate₂(a, b) ↦ {Z(a) : 0.1, X : 0.1} after", "either all operators name their qubits"),
        ("noise A ≔ gate₂(a, b) ↦ {Z(a)·X(b) : 0.1, X(b)·Z(a) : 0.1} after", "'X(b)·Z(a)' is there twice"),
        ("noise A ≔ gate₁ ↦ {W : 0.1} after", "'W' should be a Pauli operator such as Z"),
        ("noise A ≔ gate₁ ↦ {X : 0.1, Y : 0.1, Z : 0.1, others : 0.1} after", "there are no others"),
        ("noise A ≔ gate₁ ↦ flip(0.1) after", "flip is the Pauli operator that a reset or a measurement in one basis notices, and gate₁ is none"),
        ("noise A ≔ joint ↦ flip(0.1) after", "and joint is none"),
        ("noise A ≔ reset ↦ flip_result(0.1)", "reset has no result that could be flipped"),
        ("noise A ≔ measure ↦ flip_result(0.1), flip_result(0.1)", "a result can be flipped for one reason only"),
        ("noise A ≔ measure ↦ flip_result(0.1) before", "flip_result belongs to the result"),
        ("noise A ≔ measure ↦ uniform(0.1)", "uniform is for joint measurements"),
        ("noise A ≔ idle ↦ depolarize(0.1) after", "only the noise of an operation can be before or after it"),
        ("noise A ≔ idle ↦ flip(0.1)", "flip needs an operation"),
        ("noise A ≔ at round ↦ depolarize(0.1) after", "the noise is where the mark is"),
        ("noise A ≔ CX with CX(c, d) ↦ {Z(c) : 0.1}", "'with' needs names for the qubits of both"),
        ("noise A ≔ CX(a, b) with CX(b, c) ↦ {Z(c) : 0.1}", "b is there twice"),
        ("noise A ≔ CX(a, b) with CX(c, d) ↦ depolarize(0.1)", "for two operations write the operators with their qubits"),
        ("noise A ≔ gate₁(q) if q ∈ data ↦ nothing", "after ∈ stands a parameter that is a set of qubits"),
        ("noise A (data : Set 𝒬) ≔ gate₁(q) if q ↦ nothing", "'q' is a qubit, and not a condition"),
        ("noise A (data : Set 𝒬) ≔ gate₂(q, r) if (q, r) ∈ data ↦ nothing", "after ∈ stands a parameter"),
        ("noise A (h : 𝒬 → ℝ) ≔ gate₁(q) ↦ depolarize(h) after", "h is a table: it needs a qubit, as in h(a)".replace("h(a)", "g(a)")),
        ("noise A (h : 𝒬 → ℝ) ≔ gate₂(q, r) ↦ depolarize(h(q, r)) after", "h needs a qubit"),
        ("noise A (h : 𝒬 → ℝ) ≔ gate₁(q) ↦ depolarize(q) after", "'q' is a qubit, and not a number"),
        ("noise A (n : ℕ) ≔ gate₁ ↦ nothing", "expected a type: ℝ, 𝒬 → ℝ"),
        ("noise A (n : 𝒬 × 𝒬 → 𝒬) ≔ gate₁ ↦ nothing", "a parameter has one of the types"),
        ("noise A (reset : ℝ) ≔ gate₁ ↦ nothing", "'reset' has a meaning in noise models, and cannot be a name"),
        ("noise A (p p : ℝ) ≔ gate₁ ↦ nothing", "p is there twice"),
        ("noise A ≔ let z ≔ 1 ; let z ≔ 2 ; gate₁ ↦ nothing", "line 1, column 23: z is there twice"),
        ("noise A ≔ let z ≔ y ; let y ≔ 2 ; gate₁ ↦ nothing", "there is no y here"),
        ("noise A ≔ gate₁ ↦ depolarize(1e-3) after", "write a small number as 0.001"),
        ("noise A ≔ gate₁ ↦ depolarize(2 % 2) after", "% cannot stand in a noise model"),
        ("noise A ⊨ good ≔ gate₁ ↦ nothing", "a promise is one of independent, local, Pauli, 'each ≤ ...'"),
        ("noise A (p : ℝ) ⊨ each p ≔ gate₁ ↦ nothing", "expected '≤' and the largest value"),
        ("noise A (p : ℝ) ⊨ ideal if p ≤ 0 ≔ gate₁ ↦ nothing", "after 'ideal if' stands p = 0"),
        ("noise A (p : ℝ) ⊨ assume p ≤ 1 ≔ gate₁ ↦ nothing", "a range is what the other promises are about"),
        ("noise A ⊨ each ≤ p ≔ gate₁ ↦ nothing", "there is no p here"),
        ("noise A ≔ gate₁ ↦ leak(0.1) after", "leakage has no rules here yet"),
        ("noise A ≔ gate₁ ↦ herald_erase(0.1) after", "an error that is reported is erase(p). If only some are, write {erased : p, Z : q}"),
        ("noise A ≔ gate₁ ↦ rotate(0.1) after", "a coherent rotation is no channel of Stim"),
        ("noise A ≔ gate₁ ↦ damping(0.1) after", "amplitude damping depends on the state"),
    ],
)  # fmt: skip
def test_mistakes_have_a_place(text, message):
    with pytest.raises(LanguageError) as error:
        noise(text)
    assert message in str(error.value)
    assert error.value.place.line


@pytest.mark.parametrize(
    "rules, lost, first",
    [
        ("measure ↦ flip(0.1) before ; MX ↦ {Z : 0.2} before", "MX", "measure"),
        ("gate₂ ↦ nothing ; CX(a, b) if a = 0 ↦ nothing", "CX(a, b) if a = 0", "gate₂"),
        ("measure ↦ nothing ; reset ↦ nothing ; MR ↦ nothing", "MR", "measure"),
        ("H ↦ nothing ; S, H ↦ nothing ; S ↦ nothing", "S", "S, H"),
        ("joint ↦ nothing ; joint(a, b, c, d) ↦ nothing", "joint(a, b, c, d)", "joint"),
        ("idle ↦ nothing ; idle during measure ↦ {Z : 0.1}", "idle during measure", "idle"),
        ("idle during measure ↦ nothing ; idle during MX ↦ {Z : 0.1}", "idle during MX", "idle during measure"),
        ("wait ↦ nothing ; wait(q) if q = 0 ↦ {Z : 0.1}", "wait(q) if q = 0", "wait"),
        ("at round ↦ nothing ; at round(q) ↦ {Z(q) : 0.1}", "at round(q)", "at round"),
        ("gate₁, gate₂ ↦ nothing ; gate₁ ↦ {X : 0.1} after", "gate₁", "gate₁, gate₂"),
    ],
)  # fmt: skip
def test_a_rule_that_can_never_fit(rules, lost, first):
    with pytest.raises(LanguageError) as error:
        noise(f"noise A ≔\n{rules}")
    message = f"the rule '{lost}' can never fit: '{first}' (line 2, column "
    assert message in str(error.value) and "Put the special rule before the general one" in str(
        error.value
    )


def test_rules_that_still_have_something_to_do():
    """Each one has operations that no rule before it has."""
    noise("noise A ≔ MX ↦ nothing ; measure ↦ nothing ; MR ↦ nothing ; reset ↦ nothing")
    noise(
        "noise A ≔ joint(a) ↦ nothing ; joint(a, b) ↦ nothing ; joint(a, b, c) ↦ nothing ; joint ↦ nothing"
    )
    noise(
        "noise A ≔ gate₁(a) if a = 1 ↦ nothing ; gate₁ ↦ nothing ; idle during gate₁ ↦ nothing ; idle ↦ nothing"
    )
    noise("noise A ≔ at round(a) ↦ nothing ; at round(a, b) ↦ nothing ; at other ↦ nothing")


def test_mistakes_in_python_have_the_line_of_python():
    built = Noise("A", Rate("p"))
    with pytest.raises(
        LanguageError, match=r"test_noise.py, line \d+: there is no q here: there is p"
    ):
        built.after("gate1", depolarize(Rate("q")))
    built.after("gate1", depolarize("p"))
    with pytest.raises(
        LanguageError, match=r"test_noise.py, line \d+: expected an operation.*\(in 'gate1, '\)"
    ):
        built.after("gate1, ", depolarize("p"))
    with pytest.raises(
        LanguageError,
        match=r"test_noise.py, line \d+: the rule 'S' can never fit: 'gate₁' \(test_noise.py, line",
    ):
        built.none("S")
    with pytest.raises(LanguageError, match="should be a Pauli operator"):
        pauli(A=0.1)


# Numbers that cannot be


def test_values():
    model = noise(NOISES["SI1000"])
    circuit = stim.Circuit("M 0")
    with pytest.raises(ValueError, match=r"SI1000 needs values for p: SI1000\(p=...\)"):
        model.apply(circuit)
    with pytest.raises(
        ValueError,
        match=r"in 'measure ↦ flip\(5·p\) before', 5·p is 1.5, and it has to be between 0 and 1",
    ):
        model(p=0.3).apply(circuit, unproved=True)
    with pytest.raises(ValueError, match="between 0 and 3/4"):
        noise("noise A ≔ gate₁ ↦ depolarize(0.8) after").apply(stim.Circuit("H 0"))
    with pytest.raises(ValueError, match="have a sum above 1"):
        noise("noise A ≔ gate₁ ↦ {X : 0.8, Y : 0.3} after").apply(stim.Circuit("H 0"))
    for wrong, error in (-0.1, ValueError), (float("nan"), ValueError), ("0.1", TypeError):
        with pytest.raises(error, match="p has to be a number"):
            model(p=wrong)
    with pytest.raises(TypeError, match="has no open number q"):
        model(q=1)
    assert model(p=0.001).name == "SI1000(p = 0.001)" and model(0.001) == model(p=F(1, 1000))
    assert model(p=0.001) != model


def test_an_operation_without_a_rule_is_refused():
    with pytest.raises(
        ValueError,
        match="A has no rule for CX, which is a two-qubit gate. If it has no noise, say so: CX ↦ nothing",
    ):
        shown("noise A ≔ gate₁ ↦ nothing", "H 0\nCX 0 1")
    with pytest.raises(ValueError, match="already has a readout error"):
        shown("noise A ≔ measure ↦ flip_result(0.1)", "M(0.1) 0")
    with pytest.raises(ValueError, match="needs an operation on two qubits, and MPP has 1"):
        shown("noise A ≔ joint ↦ depolarize₂(0.1) after", "MPP X0")
    with pytest.raises(TypeError, match=r"for a stim.Circuit"):
        noise("noise A ≔ measure ↦ nothing").apply("M 0")


def test_promises_without_a_proof_stop_a_model():
    model = noise("noise A (p : ℝ) ⊨ each ≤ p ≔ measure ↦ flip(2·p) before")(p=0.1)
    with pytest.raises(Unproved):
        model.apply(stim.Circuit("M 0"))
    assert "X_ERROR(0.2) 0" in str(model.apply(stim.Circuit("M 0"), unproved=True))
    with pytest.raises(Unproved, match="for p = "):
        model.compile()
    anyway = model.compile(unproved=True)
    assert anyway == model and model.said == "A(p = 0.1)"
    circuit = stim.Circuit(
        "M 0\nDETECTOR rec[-1]\nM 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    answer = str(logical_error_rate(circuit, noise=anyway, seconds=0.5))
    assert f"noise: A(p = 0.1), SPECIFICATION NOT PROVED: {model.unproved}; decoder" in answer
    promises_nothing = noise("noise A ≔ measure ↦ nothing").compile()
    assert promises_nothing.said == promises_nothing.compile(unproved=True).said == "A"


def test_a_name_alone_shows_the_specification():
    model = noise(NOISES["Phenomenological"])
    assert repr(model).startswith(f"{model.spec.text}\n{model.proof.status.text}\n-- print(")
    assert "↦" not in repr(model) and "↦" in str(model)


def test_the_readers_say_what_they_read():
    with pytest.raises(TypeError, match="A is a noise model: noise"):
        program("noise A ≔ measure ↦ nothing")
    with pytest.raises(TypeError, match="A is a program: program"):
        noise("def A : () ≔ skip")


# Everything that reads circuits ignores the mark


def test_a_mark_means_nothing_to_everything_else():
    """The error model, the decoder, both samplers, the diagnosis, leakage and the distance."""
    code = codes.surface_code(3)
    plain, marked = (SD6NoiseModel(0.003).apply(code.memory(3, marks=m)) for m in (False, True))
    assert [str(x) for x in marked.flattened() if x.name != "I_ERROR"] == [
        *map(str, plain.flattened())
    ]
    assert plain != marked and marked.detector_error_model() == plain.detector_error_model()
    assert circuit_distance(marked) == circuit_distance(plain) == 3
    assert used_qubits(marked) == used_qubits(plain) == 17

    leaking = [f"R 0\nLEAKAGE(0.01) 0\n{c}" for c in (plain, marked)]
    for kind, pair in ((Experiment, (plain, marked)), (LeakageExperiment, leaking)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            one, two = map(kind, pair)
            left, right = (monte_carlo(e, shots=20000, seed=3) for e in (one, two))
            answer = logical_error_rate(pair[1], seconds=0.5, rel_err=None)
        assert np.array_equal(one.rates, two.rates) and left.ler == right.ler > 0
        assert not any("ERROR" in w for w in answer.warnings)

    reports = [diagnose(c, seconds=2, seed=5) for c in (plain, marked)]
    one, two = (r.places for r in reports)
    assert {part.name for part in reports[0].budget} == {part.name for part in reports[1].budget}
    assert np.array_equal(one.rate, two.rate) and one.detectors == two.detectors
    assert (one.qubits != two.qubits).nnz == (one.flips != two.flips).nnz == 0
    assert (one.roles, one.steps, one.kinds) == (two.roles, two.steps, two.kinds)
