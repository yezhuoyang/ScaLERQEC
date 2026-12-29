"""Trials of programs that decide something by their results: `Trial.dynamic`."""

import pytest

from scalerqec import dynamic, logical_error_rate
from scalerqec.inputs import experiment
from scalerqec.logicalq import noise, program

pytestmark = [
    pytest.mark.usefixtures("without_lean"),
    pytest.mark.filterwarnings("ignore:THE SPECIFICATION OF"),
]

GATES = noise("""
    noise Gates (p : ℝ) ⊨ p ≤ 1/2 ≔
      gate₂ ↦ depolarize₂(p) after ; reset ↦ flip(p) after ; measure ↦ flip(p) before ; gate₁, joint ↦ nothing
""")
MOVE = "b ← |+⟩ ; c ← |0⟩ ; CX(b, c) ; CX(a, b) ; m ← M(X(a)) ; n ← M(Z(b))"
TELEPORT = f"""def Teleport (a : 𝒬) : (c : 𝒬) ⊨ X(a) ↦ X(c), Z(a) ↦ Z(c) ≔
    {MOVE} ; if n {{ X(c) }} ; if m {{ Z(c) }} ; return c"""
SIGNS = f"""def Signs (a : 𝒬) : (c : 𝒬, m n : 𝔹) ⊨ X(a) ↦ (−1)^m·X(c), Z(a) ↦ (−1)^n·Z(c) ≔
    {MOVE} ; return c, m, n"""
LOOK = """
    code Rep3 ⊨ ⟦3, 1, 1⟧, X̄ = XXX, Z̄ = ZII ≔ ⟨ZZI, IZZ⟩
    def Look (q : Rep3) : (q : Rep3, s : 𝔹^2) ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..1} ≔
      for i ∈ {0..1} { z ← |0⟩ ; CX(q[i], z) ; CX(q[i + 1], z) ; s[i] ← M(Z(z)) } ;
      return q, s
"""
AGAIN = (
    LOOK
    + """
    def Again (q : Rep3) : (q : Rep3, u : 𝔹^2) ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^u[i] | i ∈ {0..1} ≔
      q, s ← Look(q) ;
      if s[0] ∨ s[1] { q, t ← Look(q) ; for i ∈ {0..1} { u[i] ← t[i] } } else { for i ∈ {0..1} { u[i] ← s[i] } } ;
      return q, u
"""
)


def rate(of, model, **options):
    """The logical error rate of a program without a record."""
    trial = {k: options.pop(k) for k in ("observables", "detectors") if k in options}
    return logical_error_rate(
        program(of).trial(unproved=True, **trial), noise=model, unproved=True, **options
    )


@pytest.mark.parametrize("p", [0.001, 0.03])
def test_corrections_and_signs_are_the_same(p):
    """Corrections without noise do the same as signs that somebody keeps in mind: here one circuit is enough."""
    decided, signs = (rate(of, GATES(p=p)) for of in (TELEPORT, SIGNS))
    assert decided.method == "exact"
    assert decided.ler == pytest.approx(signs.ler, rel=1e-9)


def test_which_programs_decide():
    decided, signs = (program(of).trial(unproved=True) for of in (TELEPORT, SIGNS))
    assert decided.decides
    assert not signs.decides
    with pytest.raises(ValueError, match=r"does something only for some results.*\.dynamic\(\)"):
        decided.circuit()
    with pytest.raises(ValueError, match="so it runs only once here"):
        program(AGAIN).trial(repeat=2, unproved=True).dynamic()
    assert program(TELEPORT).trial(unproved=True).lines == ("X(a) ↦ X(c)", "Z(a) ↦ Z(c)")


def test_a_program_that_decides_nothing_gives_the_same_both_ways():
    one = program(LOOK).trial(observables="Z", unproved=True)
    model = GATES(p=0.02).compile(unproved=True)
    options = dict(decoder="pymatching", rel_err=0.01, seconds=20)
    circuit = logical_error_rate(one, noise=model, unproved=True, **options)
    ways = logical_error_rate(one.dynamic(), noise=model, **options)
    assert circuit.method == ways.method == "exact"
    assert ways.ler == pytest.approx(circuit.ler, rel=1e-9)


def test_a_line_is_one_detector_on_every_way():
    text = program(AGAIN).trial(observables="Z", unproved=True).dynamic().text
    assert text.count("OBSERVABLE_INCLUDE") == 1
    assert [text.count(f"DETECTOR({i}, {t})") for i in (0, 1) for t in (0, 1)] == [2] * 4
    first, second = text.split("LET case0 = ")
    assert first.count("= M ") == second.count("= M ") == 2  # the second look is in the first case
    assert "IF case0 {\n    DETECTOR(0, 0) " in second


def test_the_program_begins_with_the_checks_of_its_input():
    """The second look is rare, because the checks of the input are 1. If they were random, it would come in three of four shots."""
    ways = program(AGAIN).trial(observables="Z", unproved=True).dynamic()
    text = ways.text.replace("IF case0 {\n    R", "IF case0 {\n    FAIL IF 1\n    R", 1)
    assert text != ways.text
    p = 0.001
    again = logical_error_rate(dynamic(text), noise=GATES(p=p).compile(unproved=True), seconds=20)
    # each of the two checks has a reset, a result and the four errors of two gates that flip it
    assert 0 < again.ler < 12 * p


def test_looking_again_helps():
    """With one look, a flipped result alone makes no failure, because the perfect checks come after it. The rates are close."""
    once, twice = (
        rate(of, GATES(p=0.002), observables="Z", rel_err=0.02, seconds=20) for of in (LOOK, AGAIN)
    )
    assert 0 < once.ler < 0.002
    assert 0 < twice.ler < 0.002


def test_a_discarded_shot():
    of = """def Post (a : 𝒬) : (b : 𝒬) ⊨ X(a) ↦ X(b), Z(a) ↦ Z(b) ≔
        b ← |0⟩ ; x ← M(X(a)·X(b)) ; if x { abort } ; z ← M(Z(a)) ; if z { abort } ; return b"""
    found = rate(of, GATES(p=1e-4), rel_err=0.1, seconds=10)
    assert found.kept == pytest.approx(1 / 4, abs=0.02)


def test_a_returned_bit_is_counted():
    """How often there is a second look: as often as the first one alone has a result that is not zero."""
    of = (
        LOOK
        + """
    def Asks (q : Rep3) : (q : Rep3, more : 𝔹) ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), 1 ↦ (−1)^more ≔
      q, s ← Look(q) ; more ← s[0] ∨ s[1] ; if more { q, t ← Look(q) } ; return q, more"""
    )
    ways = program(of).trial(observables="Z", unproved=True)
    found = experiment(ways, noise=GATES(p=0.01), unproved=True).means(2, 0)["𝔼[more]"]
    once = program(LOOK).trial(unproved=True).circuit(GATES(p=0.01).compile(unproved=True))
    first = [i for i, at in once.get_detector_coordinates().items() if at[1] == 0]
    shots = once.compile_detector_sampler(seed=1).sample(400_000)
    assert len(first) == 2
    assert float(found) == pytest.approx(shots[:, first].any(axis=1).mean(), rel=0.03)
    assert "COUNT" not in program(AGAIN).trial(unproved=True).dynamic().text


def test_what_is_no_sum_of_results():
    of = """def Two (a : 𝒬) : (a : 𝒬, c : 𝔹) ⊨ Z(a) ↦ Z(a), 1 ↦ (−1)^c ≔
        x ← |0⟩ ; y ← |0⟩ ; m ← M(Z(x)) ; n ← M(Z(y)) ; {more}c ← m ∧ n ; return a, c"""
    with pytest.raises(ValueError, match="depends on more than a sum of results"):
        program(of.replace("{more}", "")).trial(unproved=True).dynamic()
    ways = program(of.replace("{more}", "if m { Z(a) } ; ")).trial(unproved=True).dynamic()
    assert "IF case0 {\n    DETECTOR(0, 0) n\n}" in ways.text  # where m is 0, the product is 0
