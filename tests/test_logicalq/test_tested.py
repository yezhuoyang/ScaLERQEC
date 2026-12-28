"""Programs with a specification in `logical_error_rate` and in `Test`: what is simulated, and what the review says about it."""

import re

import pytest
import stim

from scalerqec import SI1000NoiseModel, Test, compare, logical_error_rate, test
from scalerqec.inputs import experiment
from scalerqec.language.checked import Checked
from scalerqec.language.lean import Answer
from scalerqec.logicalq import Trial, Unproved, noise, program
from scalerqec.logicalq.rounds import SurfaceRound, SurfaceRoundCZ

NOISE = SI1000NoiseModel(0.002)
OWN = """
    code Pair ⊨ ⟦2, 1⟧, X̄ = XX, Z̄ = ZI ≔ ⟨ZZ⟩
    def Look (q : Pair) : (q : Pair, s : 𝔹) ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[0](q) ↦ (−1)^s ≔
      a ← |0⟩ ; tick ; CX(q[0], a) ; tick ; CX(q[1], a) ; tick ; s ← M(Z(a)) ; return q, s
"""


@pytest.fixture(autouse=True)
def unrecorded(monkeypatch, without_lean):
    """No answer from an earlier test: programs, codes and noise models of the library keep theirs."""
    asked = property(lambda self: self.library.ask(self.lean, self.theorems))
    monkeypatch.setattr(Checked, "answer", asked)
    monkeypatch.setattr(Checked, "recorded", property(lambda self: bool(self.answer)))


@pytest.fixture
def recorded(monkeypatch, unrecorded):
    """As if Lean had accepted everything."""
    answer = Answer(True, lean="4.29.1", day="2026-12-27")
    monkeypatch.setattr(Checked, "answer", property(lambda self: answer))
    monkeypatch.setattr(Checked, "recorded", True)


def said(test_):
    return " ".join(str(test_.review).split())


def test_a_program_is_an_input():
    """The circuit is that of `trial`, and the noise is only on the program."""
    q = SurfaceRound(3)
    with pytest.warns(
        UserWarning, match=r"THE SPECIFICATION OF SurfaceRound\(d = 3\) IS NOT PROVED"
    ):
        e = experiment(q.memory(4), noise=NOISE, unproved=True)
    assert stim.Circuit(e.text) == q.trial(4, unproved=True).circuit(NOISE)
    assert e.noise.startswith("SI1000NoiseModel, p = 0.002")
    with pytest.warns(UserWarning):
        one = experiment(q, noise=NOISE, unproved=True)
    assert one.model.num_detectors == 2 * 8
    options = dict(unproved=True, seconds=None, rel_err=0.05, method="monte_carlo")
    both, x = (
        logical_error_rate(q.memory(4, basis), noise=NOISE, **options) for basis in ("XZ", "X")
    )
    assert both.ler > 1.4 * x.ler and any("NOT PROVED" in w for w in both.warnings)


def test_only_what_is_proved():
    with pytest.raises(Unproved, match="there is no record"):
        logical_error_rate(SurfaceRound(3), noise=NOISE)
    with pytest.raises(ValueError, match="is a program without noise"):
        logical_error_rate(SurfaceRound(3), unproved=True)
    with pytest.raises(TypeError, match="unknown option 'transitions'"):
        experiment(SurfaceRound(3), noise=NOISE, transitions=1)
    with pytest.raises(ValueError, match="needs a value for d"):
        experiment(SurfaceRound, noise=NOISE, unproved=True)


def test_nothing_is_said_about_what_is_proved(recorded, recwarn):
    e = experiment(SurfaceRound(3).memory(2), noise=NOISE)
    assert e.noise == "SI1000NoiseModel, p = 0.002" and not recwarn


@pytest.mark.parametrize(
    "repeat, observables, message",
    [
        (0, None, "runs 1, 2, 3, ... times, not 0"),
        (2.0, None, "not 2.0"),
        (1, "Y", "there are 'X', 'Z' and 'XZ'"),
    ],
)
def test_wrong_trials(repeat, observables, message):
    with pytest.raises(ValueError, match=message):
        SurfaceRound(3).trial(repeat, observables=observables)


def test_how_a_trial_looks():
    q = SurfaceRound(3)
    text = q.memory(20, "X").text
    assert text.startswith(
        "20 times SurfaceRound(d = 3), between perfect measurements. Of the lines about logical operators, only "
        "those about X̄ are tested\nSurfaceRound (d : ℕ, q : Surface(d))"
    )
    assert "✗ NOT PROVED" in text and "only" not in q.trial().text.split("\n")[0]
    assert isinstance(q.memory(1), Trial) and q.memory(3, "XZ").observables is None


# Tests with claims


def test_a_family_of_programs():
    """The text names the program, and gives the same test."""
    text = """
        test Memory (d : ℕ) (p : ℝ) ⊨ ℙ[fail] ≤ 1/50 for d ∈ {3, 5}, p = 1/1000 by measure ≔
          memory(SurfaceRoundCZ(d), 4·d, X)  |  SI1000(p)  |  pymatching
    """
    one = test(text, unproved=True)
    assert "unproved=True" in str(one) and test(str(one), unproved=True).tree == one.tree
    e = one.at(d=3, p="1/1000").experiment()
    circuit = SurfaceRoundCZ(3).memory(12, "X", unproved=True).circuit(SI1000NoiseModel(0.001))
    assert stim.Circuit(e.text) == circuit and e.model.num_observables == 1
    with pytest.raises(Unproved):
        test(text).at(d=3, p="1/1000").experiment()


def test_programs_from_python():
    same = Test("M", SurfaceRoundCZ(3).memory(12, "Z", unproved=True), SI1000NoiseModel(0.001))
    assert same.tree.body == "  memory(SurfaceRoundCZ(3), 12, Z)  |  SI1000(1/1000)".replace(
        "1/1000", "0.001"
    )
    assert same.experiment().model.num_observables == 1
    alone = Test("M", SurfaceRound(3), SI1000NoiseModel(0.001), unproved=True)
    assert (
        alone.tree.body == "  SurfaceRound(3)  |  SI1000(0.001)"
        and alone.experiment().text.count("TICK") == 6
    )
    some = Test("M", SurfaceRound(3).trial(2, observables=[1]), SI1000NoiseModel(0.001))
    assert some.tree.body.startswith("  program  |") and "SurfaceRound" in str(some)


def test_a_program_of_your_own():
    """It has a name in the text, and stands below in full."""
    look = program(OWN)
    one = Test("Pairs", look.memory(3), SI1000NoiseModel(0.01), unproved=True)
    text = str(one)
    assert "memory(Look, 3)" in text and "--   def Look (q : Pair)" in text
    again = test(text, Look=look, unproved=True)
    assert again.tree == one.tree and again.experiment().text == one.experiment().text


def test_the_review_of_a_program():
    text = "test M ≔ memory(SurfaceRound(3), 4, X) | SI1000(0.001) | pymatching"
    page = said(test(text, unproved=True))
    assert "4 times SurfaceRound(d = 3), between perfect measurements: 40 detectors and 1" in page
    assert "SurfaceRound ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈" in page
    assert "Surface(3) ⊨ ⟦9, 1, 3⟧, X̄ = XXXIIIIII, Z̄ = ZIIZIIZII, weight ≤ 4, CSS. ✗ NOT" in page
    assert "SI1000(p = 0.001) ⊨ p ≤ 1/5, independent, local, each ≤ 5·p, Pauli, ideal" in page
    assert "L ≠ c: the sign of the line X̄(q) ↦ X̄(q) is not what the decoder answers, c" in page
    assert page.count("✗ NOT PROVED") == 3
    assert "Nobody has proved" not in page


def test_the_review_says_what_is_not_proved(recorded):
    text = "test M ≔ memory(SurfaceRound(3), 4) | SI1000(0.01) | pymatching"
    one = test(text)
    one.measure(seconds=1)
    page = said(one)
    assert "Proved in Lean what SurfaceRound(d = 3), Surface(3) and SI1000 promise; " in page
    assert "promise; that any number of rounds does what one round does; " in page
    assert "Only tested what stands around the rounds and has no noise: the measurements" in page
    assert "proof for d = 3 and any number of rounds checked by Lean 4.29.1" in page
    assert "NOT PROVED" not in page and "Not proved" not in page and "Remark" not in page
    assert page.count("checked by Lean 4.29.1 (recorded 2026-12-27)") == 2


def test_what_was_not_proved_stays_in_the_review():
    text = "test M ≔ SurfaceRound(3) | SI1000(0.01) | pymatching"
    one = test(text, unproved=True)
    one.measure(seconds=1)
    page = said(one)
    assert "⚠ Not proved what SurfaceRound(d = 3), Surface(3) and SI1000 promise" in page
    assert "Only tested what stands around the program and has no noise: the measurements" in page
    assert "of X̄ and Z̄ together with qubits without noise, before and after; " in page
    assert re.search(r"⚠ Remark \d THE SPECIFICATION OF SurfaceRound\(d = 3\) IS NOT PROVED", page)


def test_a_noise_model_of_your_own():
    """It has a specification, too. The rest is as for every circuit."""
    flips = noise(
        "noise Flips (p : ℝ) ⊨ p ≤ 1, Pauli ≔ gate₁, gate₂, reset ↦ nothing ; measure ↦ flip(p) before"
    )
    coin = "R 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    one = Test("M", coin, flips(p=0.1).compile(unproved=True))
    assert "3. The noise Flips(p = 0.1) ⊨ p ≤ 1, Pauli. ✗ NOT PROVED: there is no record" in said(
        one
    )
    assert "a circuit with 0 detectors" in said(one)
    assert "| Flips(1/10)" in str(one).replace("  ", " ") and "--   noise Flips (p : ℝ)" in str(one)
    with pytest.raises(Unproved):
        Test("M", coin, flips(p=0.1)).experiment()
    family = Test(
        "M (p : Real)", coin, flips.compile(unproved=True), claims="P[fail] = p +- 1 % for p = 1/5"
    )
    assert family.measure().at(p="1/5").found["ℙ[fail]"] == pytest.approx(0.2)
    with pytest.raises(
        ValueError, match="Flips needs a value for p, or a test with this parameter"
    ):
        Test("M", coin, flips)
    both = Test("M", SurfaceRound(3), flips(p=0.1), unproved=True)
    assert both.experiment().noise.startswith("Flips(p = 0.1), SPECIFICATION NOT PROVED: ")


def test_two_programs_are_compared():
    """Everything that takes a circuit with noise takes `circuit()`."""
    q = SurfaceRound(3)
    a, b = (q.memory(4, basis, unproved=True).circuit(NOISE) for basis in "XZ")
    assert compare({"X": a, "Z": b}, seconds=2) is not None
