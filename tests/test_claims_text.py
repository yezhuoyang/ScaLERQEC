"""The text of a test: it is printed as it is read, names have a meaning, and families are measured case by case."""

import gc
import re
import weakref
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import stim
from scipy import special, stats
from scipy.optimize import brentq

from scalerqec import (
    EM3NoiseModel,
    NoiseModel,
    Program,
    SD6NoiseModel,
    SI1000NoiseModel,
    StabCode,
    Test,
    codes,
    dynamic,
    gap_below,
    logical_error_rate,
    more_than,
    test,
)
from scalerqec.claims import CONFIRMED, OPEN, REFUTED, SURE
from scalerqec.claims.parts import known, numeral, value
from scalerqec.claims.syntax import Reader, fraction, read_claims
from scalerqec.claims.words import judged
from scalerqec.language import LanguageError
from scalerqec.language.expressions import Name
from scalerqec.rare.estimate import Share, binomial_interval
from scalerqec.rare.experiment import Experiment

from .fair import covers

CIRCUIT = """
R 0 1 2
X_ERROR(0.1) 0 1   # not a { here
REPEAT 2 {
    TICK[a tag with } in it]
}
M 0 1 2
DETECTOR[flag] rec[-1] rec[-2]
DETECTOR rec[-2] rec[-3]
OBSERVABLE_INCLUDE(0) rec[-3]
"""
MEMORY = "memory(surface_code(d), d)  |  SI1000(p)  |  pymatching"

# Reading and printing


@pytest.mark.parametrize(
    "text, printed",
    [
        ("test T := cat | own noise", "test T ≔\n  cat  |  own noise"),
        (
            f"test T (d : Nat, p : Real) |= P[fail] <= 1/100 for d = 3, p = 1e-3 by measure := {MEMORY}",
            f"test T (d : ℕ) (p : ℝ) ⊨ ℙ[fail] ≤ 1/100 for d = 3, p = 10⁻³ by measure ≔\n  {MEMORY}",
        ),
        (
            f"""test T with a long name (d : Nat) (p : Real) |=
                    P[fail] <= 1/100 for d in {{3 .. 5}}, p in {{1/1000, p}} -- a comment := {{
                    , 1e-3 <= P[accept] for 3 <= d <= 9 := {MEMORY}""",
            None,
        ),
        (
            f"""test T with a long name (d : Nat) (p : Real) |= -- a comment := {{
                    P[fail] <= d/100 for d in {{3 .. 5}}, p in {{1/1000}} by measure,
                    1e-3 <= P[accept] <= 1 for 3 <= d <= 9, p <= 1/100,
                    P[fail] = 2/3*p at p = 4.12e-4 +- 0.9e-4 for d in {{3, 5}} by paper [2208.05601, Table I],
                    E[repair turns 2] = 1.5 +- 1% for d = 3, p = 1 by paper [Fig. 3a] within 10^-2 := {MEMORY}""",
            "test T with a long name (d : ℕ) (p : ℝ) ⊨\n"
            "  ℙ[fail] ≤ d/100 for d ∈ {3..5}, p = 1/1000 by measure,\n"
            "  10⁻³ ≤ ℙ[accept] ≤ 1 for 3 ≤ d ≤ 9, p ≤ 1/100,\n"
            "  ℙ[fail] = 2/3·p at p = 4.12·10⁻⁴ ± 0.9·10⁻⁴ for d ∈ {3, 5} by paper [2208.05601, Table I],\n"
            "  𝔼[repair turns 2] = 1.5 ± 1 % for d = 3, p = 1 by paper [Fig. 3a] within 10⁻² ≔\n"
            f"  {MEMORY}",
        ),
        (
            "test T := cat(1 - 1/3) | own noise | no decoder | discard if flag or D3 or more_than(1, flag)",
            "test T ≔\n  cat(1 − 1/3)  |  own noise  |  no decoder  |  discard if flag ∨ D3 ∨ more_than(1, flag)",
        ),
        (
            "test T := cat | own noise | discard if L1",
            "test T ≔\n  cat  |  own noise  |  discard if L1",
        ),
        (
            f"test T ≔ {{{CIRCUIT}}} | own noise",
            "test T ≔\n  {\n    R 0 1 2\n    X_ERROR(0.1) 0 1   # not a { here\n    REPEAT 2 {\n"
            "        TICK[a tag with } in it]\n    }\n    M 0 1 2\n    DETECTOR[flag] rec[-1] rec[-2]\n"
            "    DETECTOR rec[-2] rec[-3]\n    OBSERVABLE_INCLUDE(0) rec[-3]\n  }\n  |  own noise",
        ),
        ("test T ≔ { M 0 } | SD6(1/100)", "test T ≔\n  {\n    M 0\n  }\n  |  SD6(1/100)"),
        (
            f"test T ≔ a({'1, ' * 20}2) | {'b' * 30}(1) | {'c' * 30} | discard if x",
            f"test T ≔\n  a({'1, ' * 20}2)\n  |  {'b' * 30}(1)\n  |  {'c' * 30}\n  |  discard if x",
        ),
    ],
)
def test_the_text_gives_the_tree_and_the_tree_the_text(text, printed):
    if printed is None:
        with pytest.raises(LanguageError, match="and the largest number that is claimed"):
            Reader(text).test()
        return
    tree = Reader(text).test()
    assert str(tree) == printed
    assert Reader(printed).test() == tree


@pytest.mark.parametrize(
    "text, message",
    [
        ("T ≔ cat | own noise", "column 1: expected 'test' and a name"),
        ("test ≔ cat | own noise", "expected the name of the test, one or more words"),
        ("test T", "expected '≔' and the program"),
        ("test T ≔ cat", "expected '|' and the noise, such as SI1000"),
        (
            "test T ≔ cat | own noise | a | b",
            "expected 'discard if' and a condition, but there is 'b'",
        ),
        (
            "test T ≔ cat | own noise | discard if a | b",
            r"expected the end of the test, but there is '\|'",
        ),
        ("test T ≔ {\nM 0\n | own noise", r"line 1, column 10: the \{ of the program has no \}"),
        (
            "test T (d : Qubit) ≔ cat | own noise",
            "a parameter of a test is a number, ℕ or ℝ, not 𝒬",
        ),
        ("test T (d d : Nat) ≔ cat | own noise", "two parameters have the same name"),
    ],
)
def test_what_is_no_test(text, message):
    with pytest.raises(LanguageError, match=message):
        test(text, cat=0, a=0, b=0)


@pytest.mark.parametrize(
    "claim, message",
    [
        ("P[fail] <= n for d = 3, p = 1", "n is no parameter: there are d and p"),
        ("P[fail] <= 1 for d = 3, d = 5, p = 1", "a parameter has two values"),
        ("P[fail] = p at p = 1 +- 1 for p = 1, d = 3", "a parameter has two values"),
        ("P[fail] <= 1 for d = 3 by measure", "'by measure' needs numbers for p, such as"),
        ("P[fail] <= 1 for d = 3, p <= 1/100 by measure", "needs numbers for p"),
        ("P[fail] <= 1 for d = 7/2, p = 1", "d is a whole number, not 7/2"),
        ("P[fail] <= 1 for d in {1..5000}, p = 1", "are not 1 to 1000 whole numbers"),
        ("P[fail] <= 1 for d in {3, 5 .. 7}, p = 1", "expected '}' after the last value"),
        ("P[fail] <= 1 for d + 1, p = 1", "d [+] 1 says nothing about a parameter"),
        ("P[fail] <= 1/(d - 3) for d = 3, p = 1", "1/0 is no number|is no number"),
        (
            "P[fail] = 1 for d = 3, p = 1 by paper [A]",
            "'±' and how far from it .* or, if the paper gives no",
        ),
        ("P[fail] = 1 +- 1% for d = 3, p = 1 by paper", "say where the paper has this number"),
        ("P[fail] <= 1 for d = 3, p = 1 by paper [A] within 1", "'within' belongs to one number"),
        ("P[fail] = p at 3 = 1", "expected the name of a parameter"),
        ("P[fail] <= not p for d = 3, p = 1", "¬p is no number"),
    ],
)
def test_what_a_family_cannot_claim(claim, message):
    with pytest.raises(LanguageError, match=message):
        test(f"test T (d : Nat) (p : Real) |= {claim} := {MEMORY}")


def test_colors_do_no_harm(monkeypatch):
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)
    one = test("test T ⊨ ℙ[fail] ≤ 1/2 by measure ≔ { M 0 } | own noise")
    assert "\x1b[" in str(one) and test(str(one)).tree == one.tree


# What the names mean


def test_a_test_from_a_text():
    """The same number as without the text."""
    one = test(
        "test M ⊨ ℙ[fail] ≤ 1/50 by measure ≔ memory(surface_code(3), 2) | SD6(1/200) | bposd"
    )
    circuit = codes.surface_code(3).memory(2)
    same = Test("M", circuit, SD6NoiseModel(0.005), "bposd").experiment()
    assert one.experiment().text == same.text
    one.measure(seconds=5, method="monte_carlo", rel_err=0.2)
    assert covers(one.answer, logical_error_rate(same, seconds=5).ler)
    assert one.program == str(circuit)
    assert "The code         surface_code(3). No specification yet" in str(one.review)
    assert "BP+OSD" in one.review


def test_every_known_name():
    names = known()
    assert {
        "surface_code",
        "cyclic",
        "more_than",
        "gap_below",
        "SD6",
        "NoiseModel",
        "memory",
    } <= names.keys()
    assert "Program" not in names
    one = test("test M ≔ stability(stability_patch(4), 2) | NoiseModel(1/100) | separate_xz")
    assert one.experiment().model.num_observables == 1


def test_names_of_your_own():
    def cat(c, qubits=2):
        c("R 0 1\nH 0\nCX 0 1")
        c.fail(when=c("MPP Z0*Z1"))

    text = "test Cat ≔ cat | noisy(1/100)"
    with pytest.raises(
        LanguageError,
        match=r"line 1, column 12: cat is not known here: give it, as in test\(text, cat=...\)",
    ):
        test(text)
    with pytest.raises(LanguageError, match="noisy is not known here"):
        test(text, cat=cat)
    with pytest.raises(LanguageError, match="often is not known here"):
        test("test Cat ≔ { M 0 } | own noise | discard if flag ∨ often(3)")
    one = test(text, cat=dynamic(cat), noisy=NoiseModel).measure(seconds=5)
    assert one.answer.method == "exact" and "cat is this:\n--   def cat(c, qubits=2):" in str(one)
    assert "noisy is this:\n--   class NoiseModel(_Model):" in str(one)


def test_a_program_in_braces_with_functions():
    text = """test Repair ≔ {
        R 0
        X_ERROR(0.1) 0
        a = M 0
        b = CALL same a
        IF b {
            X 0
        }
        M 0
        OBSERVABLE_INCLUDE(0) rec[-1]
      } | own noise"""
    one = test(text, same=lambda a: a).measure(seconds=5)
    assert one.answer.ler == 0
    assert test(str(one), same=None).tree == one.tree


def of(*arguments, **options):
    return Test("T", *arguments, **options)


class Mine:
    """A decoder that says 0."""

    def decode_batch(self, events):
        return np.zeros((len(events), 2), bool)


def build(dem):
    return Mine()


def often(events):
    return events.sum(axis=1) > 1


@pytest.mark.parametrize(
    "arguments, options, printed",
    [
        ((SD6NoiseModel(0.001),), {}, "SD6(0.001)"),
        ((), {"p": 0.02}, "SID(0.02)"),
        ((SI1000NoiseModel,), {"p": 1.5e-7}, "SI1000(1.5·10⁻⁷)"),
        ((EM3NoiseModel,), {"p": 1e-5}, "EM3(10⁻⁵)"),
        ((NoiseModel,), {"p": 0.01}, "NoiseModel(0.01)"),
        ((SI1000NoiseModel(0.001, p_meas=0.1),), {}, "SI1000NoiseModel"),
        ((NoiseModel(0.01),), {}, "NoiseModel"),
        ((None, "bposd"), {}, "own noise  |  bposd"),
        ((None, Mine()), {}, "own noise  |  Mine"),
        ((None, build), {}, "own noise  |  build"),
        ((), {"postselect": [1, "flag", "L0"]}, "own noise  |  discard if D1 ∨ flag ∨ L0"),
        ((), {"postselect": more_than(1, "flag")}, "own noise  |  discard if more_than(1, flag)"),
        ((), {"postselect": more_than(1)}, "own noise  |  discard if more_than(1)"),
        ((), {"postselect": gap_below(1.5)}, "own noise  |  discard if gap_below(1.5)"),
        ((), {"postselect": often}, "own noise  |  discard if often"),
        ((), {"postselect": more_than(1, [0, 1])}, "own noise  |  discard if condition"),
        ((), {"postselect": "my-flag"}, "own noise  |  discard if condition"),
    ],
)
def test_objects_of_python(arguments, options, printed):
    """They stand in the text, or have a name there. With these names, the text gives the same test again."""
    circuit = stim.Circuit(
        CIRCUIT.replace("[flag]", "[flag my-flag]") + "OBSERVABLE_INCLUDE(1) rec[-2]"
    )
    one = Test("T", circuit, *arguments, **options)
    assert str(one.tree).endswith(f"\n  |  {printed}")
    names = {name: x for name, x in one.names.items() if name != "{}"}
    again = test(str(one), **names)
    assert again.tree == one.tree
    e, f = one.experiment(), again.experiment()
    assert e.noise == f.noise and e.decoder.name == f.decoder.name
    assert e.keeps_quiet == f.keeps_quiet and str(e.postselect) == str(f.postselect)


def test_other_programs(tmp_path):
    """What `logical_error_rate` takes, a test takes, too."""
    block = "test T ≔\n  {\n    "
    code = StabCode(n=3, k=1, d=3)
    code.add_stab("ZZI")
    code.add_stab("IZZ")
    code.set_logical_Z(0, "ZZZ")
    code.rounds = 2
    assert str(of(code, p=0.01).tree).startswith(block) and of(code, p=0.01).experiment()
    path = tmp_path / "circuit.stim"
    path.write_text(CIRCUIT)
    model = stim.Circuit(CIRCUIT).detector_error_model()
    program = Program()
    program.block(codes.surface_code(3))
    program.idle(1)
    for source, options in ((path, {}), (CIRCUIT, {}), (model, {}), (program, {"p": 0.01})):
        one = of(source, **options)
        assert str(one).startswith(block) and one.experiment().total_rate > 0
        assert test(str(one)).tree == one.tree
    one = of(one.experiment())
    assert (
        one.tree.program == Name("Experiment")
        and one.program == "an object of the class Experiment"
    )
    with pytest.raises(TypeError, match="needs a number of rounds"):
        of(codes.surface_code(3), p=0.1).experiment()
    waits = of(dynamic(CIRCUIT + "IF rec[-1] {\nX 0\n}", wait=2))
    assert "\n  program  |  own noise\n-- program is this:\n--\n--   R 0 1 2\n" in str(waits)
    assert of(dynamic(CIRCUIT + "IF rec[-1] {\nX 0\n}")).tree.program.text.endswith(
        "IF rec[-1] {\nX 0\n}"
    )


def test_mistakes_in_python():
    def function(d, rule):
        """Never called."""

    with pytest.raises(ValueError, match="give either p or noise"):
        of(CIRCUIT, SD6NoiseModel(0.1), p=0.1)
    with pytest.raises(TypeError, match="noise must be a noise model"):
        of(CIRCUIT, SD6NoiseModel).experiment()
    with pytest.raises(
        ValueError,
        match=r"function needs rule, which is no parameter .* Test\('Memory \(rule : Real\)'",
    ):
        Test("T (d : Nat)", function)
    with pytest.raises(LanguageError, match="expected the name of the test"):
        Test("(d : Nat)", CIRCUIT)
    with pytest.raises(LanguageError, match="flag . 1 is no condition"):
        test("test T ≔ { M 0 } | own noise | discard if flag + 1").experiment()


@pytest.mark.parametrize(
    "x, text",
    [(3, "3"), (5.0, "5"), (0.001, "0.001"), (1e-7, "10⁻⁷"), (2.5e-7, "2.5·10⁻⁷"), (-0.5, "−0.5")]
    + [(Fraction(1, 3), "1/3"), (np.float64(0.25), "0.25"), ("2/3", "2/3")],
)
def test_numerals(x, text):
    assert str(numeral(x)) == text
    assert float(fraction(numeral(x))) == (float(Fraction(x)) if isinstance(x, str) else float(x))


# Families


def repetition(d, rounds=2):
    """A repetition code."""
    return stim.Circuit.generated("repetition_code:memory", distance=d, rounds=rounds)


def exact(d, p):
    return logical_error_rate(repetition(d), noise=SD6NoiseModel(p), method="exact").ler


def test_a_family():
    claims = [
        "P[fail] <= 1/50 for d in {3, 5}, p = 1/100 by measure",
        "P[fail] <= 1/1000 for d = 3, p in {1/100, 1/1000} by measure",
        "P[fail] <= 1/2 for p <= 1/10",
        "P[fail] <= 1/2",
        "P[fail] >= 1 for d = 5, p = 1/100",
    ]
    family = Test("Bits (d : Nat) (p : Real)", repetition, SD6NoiseModel, claims=claims)
    assert str(family.tree).endswith("≔\n  repetition(d)  |  SD6(p)")
    assert family.program.startswith("def repetition(d, rounds=2):")
    assert [case.numbers for case in family.cases] == [
        *("d = 3, p = 1/100", "d = 5, p = 1/100", "d = 3, p = 1/1000")
    ]
    assert family.size == 3 and "OPEN" not in str(family)
    small = family.at(d=3, p=0.01)
    assert small is family.cases[0] and small is family.at(p="1/100", d=3)
    assert small.spec == "test Bits ⊨\n  ℙ[fail] ≤ 1/50 by measure,\n  ℙ[fail] ≤ 1/1000 by measure"
    small.measure(seconds=5)
    assert small.answer.ler == exact(3, 0.01)
    assert [x.word for x in family.outcomes] == [OPEN, REFUTED, OPEN, OPEN, OPEN]
    assert "Measured are 1 of 3 cases." in family.review
    family.measure(seconds=10)
    outcomes = family.outcomes
    assert [x.word for x in outcomes] == [CONFIRMED, REFUTED, OPEN, OPEN, REFUTED]
    assert (
        outcomes[0].why.startswith("for d = 3, p = 1/100: computed = ")
        and "; for d = 5, p = 1/100: computed = " in outcomes[0].why
    )
    assert outcomes[1].why == f"for d = 3, p = 1/100: computed = {1000 * exact(3, 0.01):.2f}·10⁻³"
    assert outcomes[2].why == outcomes[3].why == "only a proof can say it for all these numbers"
    assert family.answer is None and family.found == {}
    review = str(family.review)
    assert review.startswith(
        "Bits (d : ℕ) (p : ℝ)\n1. The program      For d = 3, p = 1/100; d = 3, p = 1/1000: a circuit"
    )
    assert "2. The code         not named" in review
    assert test(str(family), repetition=repetition).tree == family.tree
    assert family.claim("P[fail] <= 1 for d = 7, p = 1/100 by measure").word == OPEN
    assert len(family.cases) == 4


def test_one_of_a_family():
    claims = [
        "P[fail] <= p for d in {3..5}, p in {1/100, 1/50} by measure",
        "P[fail] = p at p = 1/50 +- 1 for d = 3 by measure",
        "P[fail] <= 1/2",
    ]
    family = Test(
        "Bits (d : Nat) (p : Real)", repetition, lambda p: SD6NoiseModel(p / 2), claims=claims
    )
    assert str(family.tree).endswith("|  noise(p)")
    assert family.at(d=4).spec == "test Bits (p : ℝ) ⊨ ℙ[fail] ≤ p for p ∈ {1/100, 1/50} by measure"
    assert family.at(p=0.01).spec == "test Bits (d : ℕ) ⊨ ℙ[fail] ≤ 0.01 for d ∈ {3..5} by measure"
    assert family.at(p=0.5).spec == "test Bits (d : ℕ)" == family.at(p=0.7).spec
    assert family.at(d=9, p=0.01).spec == "test Bits"
    assert family.at(d=3).claims[1].at == "p"
    assert family.at(d=5, p=0.01).experiment().noise == "SD6NoiseModel, p = 0.005"
    with pytest.raises(TypeError, match="rounds is no parameter of Bits: it has d and p"):
        family.at(rounds=2)
    with pytest.raises(
        ValueError, match=r"Bits is a family: say which one, as in test.at\(d=3, p=0.001\)"
    ):
        family.experiment()
    with pytest.raises(ValueError, match="nothing is claimed for one of it"):
        family.at(p=0.5).measure()
    assert Test("Bits", CIRCUIT).at().spec == "test Bits"


def test_the_place_where_two_curves_meet(clock):
    truth = brentq(lambda p: exact(3, p) - 2 / 3 * p, 1e-3, 0.1)
    claims = [
        f"P[fail] = 2/3*p at p = {truth} +- 1% by measure",
        "P[fail] = 2/3*p at p = 0.03 +- 1% by measure",
        "P[fail] = 2/3*p at p = 1e-5 +- 1%",
    ]
    family = Test("Bits (p : Real)", repetition(3), SD6NoiseModel, claims=claims)
    family.measure(seconds=10)
    assert [x.word for x in family.outcomes] == [CONFIRMED, REFUTED, REFUTED]
    (case,) = family.cases
    name = "p where ℙ[fail] = 2/3·p"
    assert (
        case.found[name] == pytest.approx(truth, rel=1e-8)
        and case.found[name].low == case.found[name].high
    )
    assert "p = 0.0112" in family.outcomes[0].why
    family.measure(seconds=300, method="monte_carlo", rel_err=0.03)
    found = case.found[name]
    assert covers(found, truth) and 0.02 < np.log(found.high / found) < 0.5
    assert [x.word for x in family.outcomes] == [OPEN, REFUTED, REFUTED]
    review = " ".join(str(family.review).split())
    assert f"{name} ≈ 0.01" in review and "The last rate on the way there, at p = 0.01" in review
    assert "measured with Monte Carlo" in review and "3. The noise SD6(p) ⊨ p ≤ 3/4" in review


@pytest.mark.parametrize(
    "d, goal, start, precise",
    [
        (3, "2/3*p", 0.03, 0.05),
        (3, "2*p", 0.02, 0.01),
        (3, "3/10", 0.03, 0.01),
        (5, "1/1000", 0.02, 0.05),
    ],
)
def test_the_places_are_right_on_average(d, goal, start, precise, clock):
    """Curves that are steep, flat or bent where they meet the other one: 24 searches with their own random numbers each.

    The mean of (found - true) / error is a normal number with the error 1 / 24^0.5, and about 23 of the 24 intervals
    contain the truth. One search says little: with the same seed, it always finds nearly the same place.
    """
    value = eval(f"lambda p: {goal}")
    truth = brentq(lambda p: exact(d, p) - value(p), 4e-3, 0.2 if goal == "3/10" else 0.1)
    claims, off = f"P[fail] = {goal} at p = {start} +- 1% by measure", []
    for seed in range(24):
        test = Test("Bits (p : Real)", repetition(d), SD6NoiseModel, claims=claims)
        test.measure(seconds=None, method="monte_carlo", rel_err=precise, seed=seed)
        (found,) = test.cases[0].found.values()
        off.append(3.92 * np.log(float(found) / truth) / np.log(found.high / found.low))
    assert abs(np.mean(off)) < 4 / 24**0.5 and 0.5 < np.std(off) < 1.5
    assert sum(abs(x) < 1.96 for x in off) >= 19 and max(map(abs, off)) < 4


@pytest.mark.parametrize("asked", [{"rel_err": 0.03}, {"rel_err": 0.01}, {"seconds": 60}])
@pytest.mark.parametrize(
    "goal, start, rate",
    [
        ("2/3*p", 0.03, lambda p: 70 * p**2 / (1 + 20 * p)),
        ("p/10", 0.001, lambda p: 3000 * p**3 / (1 + 20 * p) ** 2),
        ("1/1000", 0.05, lambda p: 1e7 * p**5 / (1 + 50 * p) ** 2),  # steep
        ("2*p", 0.02, lambda p: 70 * p**2 / (1 + 10 * p) ** 1.3),  # flat
        ("2*p", 0.02, lambda p: 74 * p**2 / (1 + 4.5 * p) ** 3),  # parallel a little further on
        ("3/10", 0.05, lambda p: (1 - np.exp(-6 * p)) / 2),  # bent
    ],
)
def test_a_thousand_searches(goal, start, rate, asked, monkeypatch):
    """The search alone: the failures are drawn, so that no circuit is needed. It has no bias, and its error is right."""
    rng = np.random.default_rng(3)

    def drawn(self, workers, seconds, rel_err=0.0, **options):
        fails = rate(value(self.tree.program, self.names))
        shots = int(min(1 / rel_err**2 / fails if rel_err else np.inf, (seconds or 1e9) * 1e6))
        n = rng.binomial(shots, fails)
        interval = binomial_interval(n, shots)
        return SimpleNamespace(
            method="monte_carlo", shots=shots, ler=n / shots, low=interval[0], high=interval[1]
        )

    monkeypatch.setattr(Test, "_rate", drawn)
    monkeypatch.setattr(Test, "experiment", lambda *_: SimpleNamespace(close=lambda: None))
    test = Test("T (p : Real)", lambda p: p, claims=f"P[fail] = {goal} at p = {start} +- 1%")
    goal = eval(f"lambda p: {goal}")
    truth = brentq(lambda p: rate(p) - goal(p), 2e-3, 0.4 if rate(0.4) > goal(0.4) else 0.1)
    off = []
    for _ in range(1000):
        found = test._crossing(test.claims[0], **{"seconds": None, "seed": 0, "workers": 1} | asked)
        off.append(3.92 * np.log(float(found) / truth) / np.log(found.high / found.low))
    assert abs(np.mean(off)) < 0.1 and 0.9 < np.std(off) < 1.1  # 3 standard errors, and 4
    assert 0.93 < np.mean(np.abs(off) < 1.96) < 0.98


def test_the_memory_of_a_family(monkeypatch):
    """An experiment needs much memory. A family has one at a time, and each answer can still say why the program fails."""
    alive, most = weakref.WeakSet(), []
    begin = Experiment.__init__

    def note(self, *args, **options):
        begin(self, *args, **options)
        alive.add(self)
        most.append(len(alive))

    monkeypatch.setattr(Experiment, "__init__", note)
    gc.disable()  # what is freed only when Python looks for it does not count
    try:
        claims = [
            "P[fail] <= 1/2 for p in {1/10, 1/20, 1/30} by measure",
            "P[fail] = 2/3*p at p = 0.01 +- 1% by measure",
        ]
        for claim in claims:
            family = Test("Bits (p : Real)", repetition(3), SD6NoiseModel, claims=claim)
            family.measure(seconds=10)
            assert "ScaLERQEC" in str(family.review)
            case = family.cases[0]
            assert case.answer.diagnose(seconds=1).answer.ler == case.answer.ler
            del family, case
    finally:
        gc.enable()
    # the new one is made before the old one goes; the family itself is found by `gc`
    assert max(most) <= 4


def test_no_such_place():
    def never(p):
        return f"R 0\nX_ERROR({p / 10}) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"

    family = Test("Never (p : Real)", never, claims="P[fail] = p at p = 1/100 +- 1% by measure")
    with pytest.raises(
        ValueError,
        match=r"no p with ℙ\[fail\] = p was found near 1/100: at p = .* their ratio is 0.1",
    ):
        family.measure(seconds=5)
    always = Test("Always (p : Real)", never, claims="P[fail] = p/10 at p = 1/100 +- 1% by measure")
    with pytest.raises(ValueError, match="does not grow surely faster than p/10 near p = 0.01"):
        always.measure(seconds=5)


def test_a_search_without_failures(monkeypatch):
    """A run without a failure only says what the rate is probably below. If the rate that is wanted is above it, the search goes on from
    there, and else the next run gets more time.
    """
    runs, rate = [], Test._rate

    def without(self, *args, seconds, **options):
        answer = rate(self, *args, seconds=seconds, **options)
        runs.append(seconds)
        high = limit(seconds, answer.ler)
        return answer if high is None else replace(answer, ler=0.0, low=0.0, high=high)

    def near(p):
        claim = f"P[fail] = 2/3*p at p = {p} +- 1% by measure"
        family = Test("Bits (p : Real)", repetition(3), SD6NoiseModel, claims=claim)
        return family.measure(seconds=10).cases[0].found["p where ℙ[fail] = 2/3·p"]

    limit = lambda seconds, ler: None
    truth = near(0.01)
    monkeypatch.setattr(Test, "_rate", without)
    limit = lambda seconds, ler: None if seconds >= 1 else 0.5
    assert near(0.01) == pytest.approx(truth) and runs[:2] == [0.5, 1]
    limit = lambda seconds, ler: None if ler > 0.001 else 0.001
    assert near(0.002) == pytest.approx(truth)
    limit = lambda seconds, ler: 0.5
    with pytest.raises(ValueError, match="no failure was seen at p = 0.01: take more seconds"):
        near(0.01)


@dynamic(most=3)
def cat(c, p=0.01):
    bad = True
    while bad:
        c.count("attempts")
        bad = c(f"R 0 1 2\nH 0\nCX 0 1\nDEPOLARIZE2({p}) 0 1\nCX 0 2 1 2\nX_ERROR({p}) 2\nM 2")
    c.fail(when=c("MPP[ideal] Z0*Z1"))


def test_only_the_means_of_a_program():
    """In a family, only what is claimed is measured."""

    def repeat(p, twice):
        @dynamic
        def program(c):
            for _ in range(8 if twice else 1):
                cat(c, p)

        return program

    claims = [f"E[attempts] <= 9 for p = 1/100, twice = {x} by measure" for x in (0, 1)]
    family = Test("Cat (p : Real) (twice : Nat)", repeat, claims=claims).measure(seconds=4)
    assert family.confirmed
    for case in family.cases:
        assert case.answer is None and case.found.keys() == {
            "ℙ[accept]",
            "ℙ[given up]",
            "𝔼[attempts]",
        }
    assert (
        "ℙ[fail]" not in family.review
        and "The decoder      the program corrects itself" in family.review
    )
    assert (
        family.claim("P[fail] <= 1 for p = 1/100, twice = 1 by measure").why
        == "nobody has measured it yet"
    )


def test_a_long_list_of_claims():
    claims = [f"P[fail] <= 1/{x} for d = 3, p = 1/100 by measure" for x in range(1, 401)]
    family = Test("Bits (d : Nat) (p : Real)", repetition, SD6NoiseModel, claims=claims)
    assert repr(family).startswith("test Bits (d : ℕ) (p : ℝ) ⊨ 400 claims: 400 OPEN\n")
    family.measure(seconds=5)
    n = int(1 / exact(3, 0.01))
    assert f"⊨ 400 claims: {n} CONFIRMED, {400 - n} REFUTED\n  ℙ[fail] ≤ 1/{n + 1} for" in repr(
        family
    )
    assert f"\n  and {390 - n} more\n" in repr(family) and family.size == 1


# Published numbers


def test_what_is_said_about_a_published_number():
    """Both have errors. The truth is the same, and nobody says REFUTED more often than promised."""
    rng, tail, tries = np.random.default_rng(1), 0.005, 40_000
    for ours, theirs in ((0.01, 0.05), (0.03, 0.03), (0.05, 0.01)):
        words = {CONFIRMED: 0, REFUTED: 0, OPEN: 0}
        a, b = 1 + rng.normal(0, 1, (2, tries)) * [[ours], [theirs]]
        far = np.abs(a - b) / np.hypot(ours, theirs)
        for x, y in zip(a[far > 2.2], b[far > 2.2]):
            (claim,) = read_claims(f"P[fail] = {y / 1000} +- {1.96e-3 * theirs} by paper [A]")
            found = Share(*(np.array([x, x - 1.96 * ours, x + 1.96 * ours]) / 1000))
            words[judged(claim, found, tail).word] += 1
        assert abs(words[REFUTED] / tries - 2 * tail) < 5 * (2 * tail / tries) ** 0.5
        (claim,) = read_claims(f"P[fail] = 0.001 +- {1.96e-3 * theirs} by paper [A]")
        near = Share(*(np.array([1, 1 - 1.96 * ours, 1 + 1.96 * ours]) / 1000))
        near = judged(claim, near, tail).word
        assert near == (CONFIRMED if ours <= theirs else OPEN)


@pytest.mark.parametrize(
    "found, error, word, why",
    [
        (1.02, 0.001, CONFIRMED, ""),
        (1.02, 0.02, OPEN, "times more shots can decide it"),
        (1.064, 0.001, CONFIRMED, ""),
        (1.09, 0.001, OPEN, "the number in the paper is not exact enough"),
        (1.13, 0.001, REFUTED, ""),
        (1.13, 0.05, OPEN, "times more shots can decide it"),
        (0.87, 0.001, REFUTED, ""),
    ],
)
def test_the_error_in_a_paper(found, error, word, why):
    """4 % of 95 % are 6.7 % of 99.9 %, and about 10 % if the test has many numbers."""
    (claim,) = read_claims("P[fail] = 1/1000 +- 4% by paper [A]")
    share = Share(*(np.array([found, found - error, found + error]) / 1000))
    outcome = judged(claim, share, SURE / 1000)
    assert outcome.word == word and outcome.why.endswith(why)


@pytest.mark.parametrize(
    "claim, found",
    [
        ("P[fail] <= 1.2e-3 by measure", 1.0),
        ("P[fail] <= 0.8e-3 by measure", 1.0),
        ("P[fail] >= 0.8e-3 by measure", 1.0),
        ("P[fail] >= 1.2e-3 by measure", 1.0),
        ("0.9e-3 <= P[fail] <= 1.2e-3 by measure", 1.0),
        ("P[fail] = 1e-3 +- 10% by paper [A]", 1.02),
        ("P[fail] = 1e-3 +- 2% by paper [A]", 1.1),
        ("P[fail] = 1e-3 +- 2% by paper [A]", 0.9),
        ("P[fail] = 1e-3 by paper [A] within 5 %", 0.98),
    ],
)
def test_how_many_more_shots_an_open_claim_needs(claim, found):
    """With a few more than that the next run has a word, and with a few less it has none."""
    (claim,) = read_claims(claim)

    def outcome(half, tail):
        ends = np.array([found, found - half, found + half])
        return judged(claim, Share(*(ends / 1000)), tail)

    now = outcome(0.15, SURE / 2)
    assert now.word == OPEN and now.why.endswith(now.more)
    assert now.more.startswith("The interval that decides is wider, (")
    times = float(re.search(r"about ([\d.e+]+) times", now.more)[1])
    assert outcome(0.15 / (1.15 * times) ** 0.5, SURE / 6).word in (CONFIRMED, REFUTED)
    assert outcome(0.15 / (0.85 * times) ** 0.5, SURE / 6).word == OPEN


def test_a_limit_that_is_the_truth():
    (claim,) = read_claims("P[fail] <= 1/1000 by measure")
    now = judged(claim, Share(1 / 1000, 0.99 / 1000, 1.01 / 1000), SURE / 2)
    assert now.more.endswith(": more than 1000 times more shots can decide it")
    computed = Share(*[1.09 / 1000] * 3)
    (claim,) = read_claims("P[fail] = 1/1000 +- 4% by paper [A]")
    assert (
        judged(claim, computed, SURE / 1000).more == "The number in the paper is not exact enough"
    )


COUNTS = "P[fail] = 3e-5 (0.62e-5 to 8.77e-5) for d = 3 by paper [A, Fig. 1]"


def test_a_published_number_with_an_interval():
    """Three failures in 100000 shots have no ±: the interval is longer above."""
    (claim,) = read_claims(COUNTS)
    text = "ℙ[fail] = 3·10⁻⁵ (0.62·10⁻⁵ to 8.77·10⁻⁵) for d = 3 by paper [A, Fig. 1]"
    assert str(claim) == text and read_claims(text) == (claim,)
    assert (float(claim.theirs), claim.theirs.low, claim.theirs.high) == (3e-5, 0.62e-5, 8.77e-5)
    # the interval of 99.9 % is that of three counts, too
    three = [1e-5 * special.gammaincinv(n, x) for n, x in ((3, SURE / 2), (4, 1 - SURE / 2))]
    assert claim.limits == pytest.approx(three, rel=0.01)
    wider = read_claims(f"{COUNTS} within 10 %")[0].limits
    assert wider == pytest.approx((three[0] - 3e-6, three[1] + 3e-6), rel=0.01)
    place = "P[fail] = 2/3*p at p = 4e-4 (3e-4 to 6e-4) by paper [A]"
    assert "at p = 4·10⁻⁴ (3·10⁻⁴ to 6·10⁻⁴) by" in str(read_claims(place)[0])


@pytest.mark.parametrize(
    "text, message",
    [
        ("P[fail] = 3e-5 (1e-5 to 9e-5) by measure", "only a published number has an interval"),
        (
            "P[fail] = 3e-5 (1e-5, 9e-5) by paper [A]",
            "expected 'to' and the end of the interval, but",
        ),
        ("P[fail] = 3e-5 (1e-5 to 9e-5 by paper [A]", r"expected '\)' after the interval"),
        ("P[fail] = 3e-5 (4e-5 to 9e-5) by paper [A]", r"3·10⁻⁵ is not in \(4·10⁻⁵ to 9·10⁻⁵\)"),
    ],
)
def test_an_interval_that_is_none(text, message):
    with pytest.raises(LanguageError, match=message):
        Test("T", None, claims=text)


@pytest.mark.parametrize("theirs, ours", [(3, 40), (12, 12), (60, 15)])
def test_two_counts_of_the_same_rate_are_hardly_ever_refuted(theirs, ours):
    """The paper has seen about so many failures, and we too. Added up over all counts, not sampled."""
    ks, ms = (np.arange(int(stats.poisson.isf(1e-7, x)) + 1) for x in (theirs, ours))
    wrong = 0.0
    for k in ks[1:]:  # without a failure the paper has no number
        low, high = special.gammaincinv([k, k + 1], [0.025, 0.975]) / theirs
        text = f"P[fail] = {k / theirs / 1e3:.12g} ({low / 1e3:.12g} to {high / 1e3:.12g}) by paper [A]"
        (claim,) = read_claims(text)
        for m in ms:
            low, high = special.gammaincinv([max(m, 1e-9), m + 1], [0.025, 0.975]) / ours
            found = Share(m / ours / 1e3, low / 1e3, high / 1e3)
            if judged(claim, found, SURE / 2).word == REFUTED:
                wrong += stats.poisson.pmf(k, theirs) * stats.poisson.pmf(m, ours)
    assert wrong < SURE


def test_within():
    (claim,) = read_claims("E[rounds] = 2.02 by paper [A] within 1 %")
    for found, word in ((2.035, CONFIRMED), (2.0403, OPEN), (2.05, REFUTED), (1.99, REFUTED)):
        assert judged(claim, Share(found, found - 0.001, found + 0.001), SURE / 2).word == word
    both = read_claims("P[fail] = 1 +- 4% by paper [A] within 10 %")[0]
    assert both.limits == pytest.approx((1 - 0.1 - 0.0671534, 1 + 0.1 + 0.0671534), rel=1e-5)
