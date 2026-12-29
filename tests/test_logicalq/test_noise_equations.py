"""Promises from both sides, such as ``gate₂ = p``: how they are read, which places they are about, and what refutes them.

What Lean says about them is in `test_noise_lean`.
"""

import pytest
import stim

from scalerqec.language import LanguageError
from scalerqec.logicalq import Noise, Rate, depolarize2, flip, noise
from scalerqec.logicalq._noise_lean import bare, exact, written
from scalerqec.logicalq._noise_places import equal_rows, equations, mistake, upper
from scalerqec.QEC import noisemodel

from .noises import NOISES
from .test_noise_proof import happens, without_lean  # noqa: F401  # Lean is off here, too

RULES = """gate₂ ↦ depolarize₂(p) after ; gate₁ ↦ depolarize(p/10) after ; reset ↦ flip(2·p) after ;
    measure ↦ flip(5·p) before ; idle ↦ depolarize(p/10) ; wait ↦ depolarize(2·p)"""
BOTH = "idle and wait = 1 − (1 − p/10)·(1 − 2·p)"


def model(promises, rules=RULES, parameters="(p : ℝ)", most="p ≤ 1/5"):
    return noise(f"noise Ours {parameters} ⊨ {most}, {promises} ≔ {rules}")


EXACT = {
    "SD6": "gate₁, gate₂, reset, measure = p, idle = p",
    "SI1000": f"gate₂ = p, gate₁ = p/10, reset = 2·p, measure = 5·p, {BOTH}, idle = p/10, wait = 2·p",
    "EM3": "joint(a) = 7/8·p, joint(a, b) = 31/32·p, gate₁, reset, measure = p, idle = p",
    "SID": "SPP, SPP_DAG, gate₁, gate₂, measure, joint = 1 − (1 − p)^w, reset = 0",
    "CodeCapacity": "gate₁, gate₂, reset, measure, joint = 0, at round = p",
    "Phenomenological": "gate₁, gate₂, reset = 0, measure, joint = q, at round = p",
    "Biased": "gate₂ = p, gate₁ = 0, RX, MX = p·η/(1 + η) + p/(1 + η)/2, reset, measure = p/(1 + η), idle = p",
    "Calibrated": "gate₂(a, b) = g(a, b), gate₁(a) = h(a), reset = 0, measure(b) = m(b), idle(c) = t(c)",
    "Uniform": "gate₁, gate₂, R, RY, M, MY = p, at round = p",
    "Lossy": "gate₁, gate₂ = p, reset, measure, joint = 0, idle = p/10",
}
"""What the models of `NOISES` do, written by hand."""


def with_equations(name):
    """A model of `NOISES` with the promises of `EXACT`."""
    head, rules = NOISES[name].split("≔", 1)
    return f"{head}, {EXACT[name]} ≔{rules}"


# The text


@pytest.mark.parametrize(
    "written, printed",
    [
        ("gate2 = p", "gate₂ = p"),
        ("gate1, reset=p/10", "gate₁, reset = p/10"),
        ("CNOT(a,b) = 2p", "CX(a, b) = 2·p"),
        ("idle and wait = p", "idle and wait = p"),
        ("idle and wait(q1) = p", "idle and wait(q₁) = p"),
        ("at round(q) = p", "at round(q) = p"),
        ("joint = 1 - (1 - p)^w", "joint = 1 − (1 − p)^w"),
        ("idle = 0", "idle = 0"),
    ],
)
def test_an_equation_is_printed_and_read_again(written, printed):
    of = model(written, f"{RULES} ; joint ↦ nothing ; at round ↦ nothing")
    assert str(equations(of.definition)[0]) == printed
    assert noise(str(of.definition)) == of


def test_a_parameter_can_have_the_name_of_an_operation():
    of = noise("noise A (p R : ℝ) ⊨ R ≤ 1/2, p ≤ 1, R = R·p ≔ R ↦ {X : R·p} after")
    assert [str(p) for p in of.definition.promises] == ["R ≤ 1/2", "p ≤ 1", "R = R·p"]
    assert [str(e) for e in equations(of.definition)] == ["R = R·p"]
    assert not of.proof.gap


@pytest.mark.parametrize(
    "promise, why",
    [
        ("each = p", "'each' is about all places, also about those without noise"),
        ("unreported = p", "For the part without a report, write 'unreported ≤ ...'"),
        ("total = p", "Write 'assume total ≤ ...'"),
        ("assume gate₂ = p", "needs no 'assume'"),
        ("gate₂ ≤ p", "for the largest value write 'each ≤ ...'"),
        ("idle ≤ p", "for the largest value write 'each ≤ ...'"),
        ("gate₂(a, b) if a ≠ b = p", "so it has no 'if' and no 'during'"),
        ("idle during measure = p", "so it has no 'if' and no 'during'"),
        ("wait and idle = p", "only 'idle and wait' is a place of two kinds"),
        ("gate₂ p", "expected '='"),
        ("gate₂ = q", "there is no q here"),
        ("gate₂(a, b) = a", "'a' is a qubit, and not a number"),
        ("CX(a) = p", "CX acts on 2 qubits, not on 1"),
        ("gate₂(p, b) = p", "p is there twice"),
        ("p = 1/5", "a promise is one of"),
    ],
)
def test_what_is_no_equation(promise, why):
    with pytest.raises(LanguageError, match=r"line 1, column") as error:
        model(promise)
    assert why in str(error.value)


@pytest.mark.parametrize(
    "promises, order",
    [
        ("gate₂ = p, CX = 2·p", "CX = 2·p, gate₂ = p"),
        ("CX, CZ = p, CX = 2·p", "CX = 2·p, CX, CZ = p"),
        ("idle = p, idle and wait = 0", "idle and wait = 0, idle = p"),
        (
            "idle = p, wait = 0, idle and wait = 2·p",
            "idle and wait = 2·p, idle = p, wait = 0",
        ),
        ("measure = p, reset = 0, MR = p", "MR = p, measure = p, reset = 0"),
        ("MPP = p, MPP(a, b, c, d) = 0", "MPP(a, b, c, d) = 0, MPP = p"),
    ],
)
def test_an_equation_that_never_counts_is_refused(promises, order):
    """People read several equations as statements that all hold. With the other order, the text is right."""
    with pytest.raises(LanguageError, match="never counts") as error:
        model(promises)
    assert str(error.value).endswith(f"Put the special one before the general one: {order}")
    model(order)


def test_two_equations_for_the_same_places():
    with pytest.raises(LanguageError, match="are about the same places, and only the first one"):
        model("gate₂ = p, gate₂(a, b) = 2·p")


# What they are about


def counts(of):
    """The equation that counts at each kind of place. A place is an operation, a mark or a word for a qubit that rests."""
    out = {}
    for row, equation in equal_rows(of.definition):
        name = row.operation + (f" ({row.halves})" if row.halves else "")
        out[name or " and ".join(row.asks), row.size] = str(equation) if equation else None
    return out


def test_the_first_equation_counts():
    of = model(
        f"CX = p, MR = p/2, {BOTH}, idle = p/3, MPP(a, b) = p/4, joint = p/5, measure = p/6",
        f"{RULES} ; joint ↦ nothing",
    )
    found = counts(of)
    assert found["CX", 2] == "CX = p" and found["CZ", 2] is None
    assert found["MR (measure)", 1] == found["MR (reset)", 1] == "MR = p/2"
    assert found["MRX (measure)", 1] == "measure = p/6" and found["MRX (reset)", 1] is None
    assert found["MPP", 2] == "MPP(a, b) = p/4"
    assert found["MPP", 1] == found["MPP", 0] == found["MXX", 2] == "joint = p/5"
    assert found["idle and wait", 1] == BOTH
    assert found["idle", 1] == "idle = p/3" and found["wait", 1] is None


@pytest.mark.parametrize("name", EXACT)
def test_right_equations(name):
    """They stay right in a model with other names, and each one is wrong if it says a bit more or less."""
    of = noise(with_equations(name))
    assert mistake(of.definition) is None and not of.proof.gap
    for equation in equations(of.definition):
        if str(equation.right) == "0":
            others = ["1/100"]
        else:
            others = [f"0.99·({equation.right})", f"1.01·({equation.right})"]
        for other in others:
            text = with_equations(name).replace(str(equation), f"{equation.left} = {other}", 1)
            assert text != with_equations(name), equation
            wrong = noise(text)
            found = mistake(wrong.definition)
            assert found is not None and found.exact, (str(equation), other)
            there, says = found.found[1:]
            assert there != says and found.chance == there
            if "uniform" not in str(wrong.definition):  # that is no line of Stim
                qubits = {int(q) for q in found.circuit.split() if q.isdigit()}
                at = Example(found.circuit, found.resting or tuple(sorted(qubits)))
                really = happens(wrong, found.values, at)  # None if the others are never quiet
                assert really is None or really == pytest.approx(there, rel=1e-12)


class Example:
    def __init__(self, circuit, qubits):
        self.circuit, self.qubits = circuit, qubits


def test_a_wrong_equation_says_what_happens_and_what_it_should_be():
    """In both directions. A place without noise has the number 0."""
    unchecked = "Python finds an example against it, and Lean has not checked it: "
    for promises, why in {
        "measure = 4·p": "measure = 4·p does not hold: for p = 1/5, something happens with probability 1 at M 0, and 4·p is 4/5",
        "measure = 6·p": "measure = 6·p does not hold: for p = 1/5, something happens with probability 1 at M 0, and 6·p is 6/5",
        "gate₂ = 0": "gate₂ = 0 does not hold: for p = 1/5, something happens with probability 1/5 at CX 0 1, and it should be 0",
        "idle = p/10": "idle = p/10 does not hold: for p = 1/5, something happens with probability 103/250 at qubit 0 during M 1, "
        "and p/10 is 1/50. 'idle' is also about qubits that rest while others are measured: "
        f"write '{BOTH}' before it",
    }.items():
        assert model(promises).proof.gap == unchecked + why
    quiet = model("measure = p", "CX ↦ nothing ; measure ↦ nothing")
    assert "something happens with probability 0 at M 0, and p is 1/5" in quiet.proof.gap
    nothing = model("idle = p", "gate₁ ↦ nothing")
    assert "something happens with probability 0 at qubit 0 during H 1" in nothing.proof.gap


def test_a_model_without_noise_keeps_every_upper_bound_and_no_equation():
    """This is the hole that equations close."""
    rules = "gate₁, gate₂, reset, measure ↦ nothing"
    promises = "independent, local, each ≤ p, Pauli, ideal if p = 0"
    assert not model(promises, rules).proof.gap
    assert "gate₂ = p does not hold" in model(f"{promises}, gate₂ = p", rules).proof.gap


def test_an_equation_without_a_place_says_nothing():
    assert model("joint = p").proof.gap == (
        "'joint = p' says nothing: Ours has no rule for joint, and refuses circuits with it"
    )
    assert model("at round = p").proof.gap.startswith("'at round = p' says nothing")
    assert model("CX = p, gate₂ = 2·p", "CX ↦ depolarize₂(p) after").proof.gap == (
        "'gate₂ = 2·p' says nothing: Ours has a rule only for those places that the equations before it are about"
    )


# What people read


WHICH = """These promises do not say which error happens: the rules say it.
Some errors change nothing, such as Z after R or before M."""


@pytest.mark.parametrize(
    "promises, places",
    [
        (EXACT["SI1000"], []),
        ("gate₂ = p", ["gate₁", "reset", "measure", "idle", "wait"]),
        ("CX = p", ["gate₁", "all other gate₂", "reset", "measure", "idle", "wait"]),
        ("gate₁, gate₂, MR = p", ["all other reset", "all other measure", "idle", "wait"]),
        (BOTH, ["gate₁", "gate₂", "reset", "measure", "all other idle", "all other wait"]),
        ("idle = p", ["gate₁", "gate₂", "reset", "measure", "all other wait"]),
        ("wait = p", ["gate₁", "gate₂", "reset", "measure", "all other idle"]),
    ],
)
def test_the_places_without_an_equation(promises, places):
    of = model(f"each ≤ 5·p, {promises}")
    assert upper(of.definition) == places
    line = f"Only an upper bound at: {', '.join(places)}."
    if not places:
        line = "At every place with noise, a promise with = says how often something happens, not more and not less."
    assert f"\n{line}\n{WHICH}\n" in str(of.review)


def test_an_equation_does_not_say_which_error_happens():
    """Not even that it changes a result. So the page and the review say this."""
    circuit = stim.Circuit("R 0\nTICK\nM 0\nDETECTOR rec[-1]")
    for error, wrong in ("{Z : p}", 0), ("flip(p)", 0.0198):
        of = model("reset, measure = p", f"reset ↦ {error} after ; measure ↦ {error} before")
        assert not of.proof.gap
        assert of.proof.text.endswith("\n  " + WHICH.replace("\n", "\n  "))
        assert f"\n{WHICH}\n" in str(of.review)
        errors = of(p=0.01).apply(circuit, unproved=True).detector_error_model()
        assert sum(e.args_copy()[0] for e in errors if e.type == "error") == pytest.approx(wrong)


def test_places_with_marks_products_and_conditions():
    of = noise(
        "noise A (p : ℝ) (S : Set 𝒬) ⊨ p ≤ 1/2, gate₁ = p, joint(a, b) = p, at x = p ≔ "
        "gate₁ ↦ depolarize(p) after ; joint ↦ flip_result(p) ; SPP ↦ nothing ; at x ↦ depolarize(p) ; "
        "at x(a, b) ↦ nothing ; at y ↦ nothing ; idle during measure ↦ depolarize(p) ; "
        "gate₂(a, b) if a ∈ S ↦ depolarize₂(p) after"
    )
    assert upper(of.definition) == (
        ["gate₂", "SPP", "all other joint", "all other at x", "at y", "idle and wait"]
    )
    assert "No promise says how much noise there is at: gate₂, SPP" in str(of.review)


def test_upper_bounds_say_so():
    """Without this line, nobody notices that a model in which nothing happens keeps all promises."""
    line = "These promises are upper bounds: they do not say that there is enough noise."
    for name in "SI1000", "Lossy":
        of = noise(NOISES[name])
        assert f"\n{line}\n" in str(of.review)
        assert of.proof.text.endswith(f"\n  {line}")
        assert line not in str(noise(with_equations(name)).review)
    assert "\nThese promises do not say how much noise there is.\n" in str(
        model("independent").review
    )
    assert "how much noise" not in str(noise("noise A ≔ gate₁ ↦ nothing").review)


def test_a_later_equation_is_about_all_other_places():
    """The text has no new word for this, but the review and the page of the proof do."""
    of = model(f"CX = p, gate₂ = p, {BOTH}, idle = p/10, wait = 2·p, measure(q) = 5·p")
    assert "gate₂ = p,\n" in str(of.spec) and "all other" not in str(of.spec)
    review, page = str(of.review), of.proof.text
    for said in (
        "• CX = p: at every CX, something happens with probability p, not more and not less.",
        "• all other gate₂ = p: at all other gates on two qubits, something happens with probability p, not more",
        "• all other idle = p/10: at all other qubits that rest, something happens",
        "• all other wait = 2·p: at all other qubits that are not measured or reset while others are, something",
        f"• {BOTH}: at every qubit that rests while others are measured or reset, something happens",
        "• measure(q) = 5·p: at every measurement, something happens",
    ):
        assert said in review
    rows = [line.split("   ")[0].strip() for line in page.split("\n")]
    assert "3  all other gate₂ = p" in rows and "2  CX = p" in rows
    assert "5  all other idle = p/10" in rows and "7  measure(q) = 5·p" in rows


def test_words_for_places():
    rules = "joint ↦ {X : p} before ; at x ↦ nothing ; gate₁ ↦ nothing"
    review = str(model("joint(a, b, c) = 1 − (1 − p)^w, H, X = 0, at x = 0", rules).review)
    for said in (
        "at every joint measurement on 3 qubits, something happens with probability 1 − (1 − p)^w, "
        "not more and not less, where w is the number of its qubits",
        "at every H and X, something happens with probability 0",
        "at every place with the mark x, something",
    ):
        assert said in review


# The text for Lean


def test_lean_gets_the_equations_beside_the_model():
    """The model stays the same without them, so a proof about a circuit does not change."""
    of, before = noise(with_equations("SI1000")), noise(NOISES["SI1000"])
    assert written(of.definition) == written(before.definition)
    assert bare(of.definition) == before.definition and exact(before.definition) == []
    text = str(of.proof.lean)
    assert "import LogicalQ.NoiseEquations" in text and of.proof.theorems == 3
    assert "theorem equal : model.Equal equations := by prove_equal model promised" in text
    assert "#guard model.upper equations = []" in text
    assert "⟨[.idle [], .wait], [], (.sub (.num 1 0) (.mul (.sub" in text
    assert "def Goal : Prop := model.Promised ∧ model.Equal equations" in of.proof.statement
    assert "NoiseEquations" not in str(before.proof.lean) and before.proof.theorems == 2
    circuit = stim.Circuit("R 0\nTICK\nM 0")
    assert str(of.on(circuit).proof.lean) == str(before.on(circuit).proof.lean)


def test_lean_gets_the_example_against_an_equation():
    wrong = str(model("measure(q) = p, gate₂ = p").proof.counterexample.lean)
    assert "import LogicalQ.NoiseEquations" in wrong
    assert "⟨[.op [.all .measure]], [" in wrong
    contains = (
        '(model.differences equations values resting circuit).contains ("measure(q) = p", 1, 1/5)'
    )
    assert f"#guard {contains}" in wrong
    assert (
        "theorem broken : ¬(model.Promised ∧ model.Equal equations) := Model.unequal_right" in wrong
    )
    bound = str(model("each ≤ p, gate₂ = p").proof.counterexample.lean)
    assert "Model.wrong_right" in bound and "NoiseEquations" not in bound


# Models


def test_an_equation_in_python():
    p = Rate("p")
    of = Noise("Own", p)
    of.promise("p <= 3/4", "gate2 = p", "measure = p")
    of.after("gate2", depolarize2(p))
    of.before("measure", flip(p))
    assert [str(e) for e in equations(of.definition)] == ["gate₂ = p", "measure = p"]
    assert not of.proof.gap
    of.before("measure", flip(p))
    assert "measure = p does not hold" in of.proof.gap


MODELS = [
    m
    for m in vars(noisemodel).values()
    if isinstance(m, type) and issubclass(m, noisemodel.NoiseModel)
]


@pytest.mark.parametrize("kind", MODELS)
def test_the_published_models_are_exact_everywhere(kind):
    of = kind(0.001).written
    assert upper(of.definition) == [] and mistake(of.definition) is None


def test_ten_promises_stand_in_a_straight_column():
    rows = str(noisemodel.SI1000NoiseModel(0.001).written.proof).splitlines()
    numbered = [row for row in rows if "this is the probability above" in row]
    assert (numbered[0].split()[0], numbered[-1].split()[0]) == ("7", "13")
    assert len({row.index("this is") for row in numbered}) == 1
