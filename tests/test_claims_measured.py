"""A theorem can be measured: the shots agree with the exact sum over all cases, and nonsense is refused."""

import re
from fractions import Fraction

import pytest

from scalerqec import logical_error_rate, theorem
from scalerqec.claims.ends import at
from scalerqec.claims.measured import CHANCE, Measured
from scalerqec.rare.estimate import binomial_interval

from .theorems import FIVE, THREE

RATE = "] = 3·p² − 2·p³"
EVENT = "ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ]"
WORDS = re.compile(r"\b(wrong|correct|fail|accept|good|bad|success)", re.IGNORECASE)


@pytest.fixture(autouse=True)
def without_lean(monkeypatch):
    """These tests ask Lean nothing."""
    monkeypatch.setenv("SCALERQEC_LEAN", "off")


def changed(text, *swaps):
    for old, new in swaps:
        assert old in text, old
        text = text.replace(old, new)
    return text


ONE_BASIS = "Z̄(q) ≠ (−1)^c[1]·Z(r)"
BOTH = f"X̄(q) ≠ (−1)^c[0]·X(r) ∨ {ONE_BASIS}"


@pytest.mark.parametrize(
    ("text", "values"),
    [
        (THREE, {}),
        (THREE, {"x": 1}),
        (changed(THREE, ("Z̄(q) ≠", "Z̄(q) =")), {"x": 1}),
        (changed(THREE, ("(x ⊕ c)", "c·(−1)^x")), {"x": 1}),
        (changed(THREE, ("ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ]", "ℙ[ d[0] ≠ c ]")), {}),
        (FIVE, {}),
        (changed(FIVE, (BOTH, BOTH.replace("∨", "∧"))), {}),
        (changed(FIVE, (BOTH, f"¬({BOTH})")), {}),
    ],
)
def test_shots_agree_with_the_sum_over_all_cases(text, values):
    of = theorem(text)
    found = logical_error_rate(of, p=0.2, rel_err=0.01, seconds=20, **values)
    low, high = binomial_interval(round(found.ler * found.shots), found.shots, 1 - CHANCE)
    assert low <= at(of.cases.rate, Fraction(1, 5)) <= high
    assert high - low < 0.12 * high


def test_it_shows_what_is_proved_and_then_the_cross_check():
    """A measured rate has a line of its own, with its name: it is never one of the ends of a theorem."""
    found = logical_error_rate(theorem(THREE), p=0.1, x=1)
    assert isinstance(found, Measured)
    assert "NOT PROVED" not in str(found), str(found)
    head, first, second = str(found).splitlines()
    assert head == f"{EVENT} for p = 0.1 and x = 1"
    assert first == "  proved: 0.028 = 3·p² − 2·p³"
    assert re.fullmatch(
        r"  cross-check by measurement: 0\.0\d+, 95 % interval 0\.0\d+ to 0\.0\d+, [\d,]+ shots",
        second,
    )
    assert not WORDS.search(str(found))


def test_a_value_that_is_missing_is_named():
    assert " for p = 0.1 and x = 0" in str(logical_error_rate(theorem(THREE), 0.1))


def test_two_ends():
    found = logical_error_rate(theorem(FIVE), p=Fraction(1, 10))
    assert found.event.endswith(" for p = 1/10")
    assert found.says == (
        ("≥", pytest.approx(0.0729), "10·p²·(1 − p)³"),
        ("≤", pytest.approx(0.1), "10·p²"),
    )
    assert "  proved: from 0.0729 = 10·p²·(1 − p)³ to 0.1 = 10·p²" in str(found)


def test_a_theorem_that_does_not_hold():
    found = logical_error_rate(theorem(changed(THREE, (RATE, "] = 3·p²"))), p=0.1, rel_err=0.005)
    text = str(found)
    assert "  claimed: 0.03 = 3·p²\n  ✗ REFUTED: for p = 1/100" in text
    assert "warning: these two differ" in text


Z_ONLY = ("{X : p}", "{Z : p}")
"""Noise that the two checks of the three-qubit code do not see, and that does not change Z̄."""


def with_decoder(answer, promises="total"):
    """The first theorem with another decoder: it reads each bit that it gets, and gives this answer."""
    begin, end = THREE.index("decoder Majority"), THREE.index("theorem Rep3Memory")
    text = f"""\
decoder Other (g : Graph, s : Syndrome) ⊨ {promises} ≔ {{
  x ← 0 ;
  for d < g.detectors {{ x ← x ⊕ s[d] }} ;
  return {answer}
}}

"""
    return THREE[:begin] + text + THREE[end:].replace("Majority", "Other")


@pytest.mark.parametrize(
    ("text", "rate"),
    [(THREE, 0), (with_decoder("x"), 0), (with_decoder("1 ⊕ x"), 1)],
)
def test_noise_that_flips_nothing(text, rate):
    """The decoder is asked, and its answer counts: with the answer 1 the event happens in every shot."""
    of = theorem(changed(text, Z_ONLY))
    graph = of.built.graph
    assert (graph.detectors, graph.observables, graph.edges) == (2, 1, [])
    assert of.cases.rate == (rate,)
    assert of.against.startswith(f"for p = 1/100, {EVENT} is {rate}, and not ")
    for x in (0, 1):
        found = logical_error_rate(of, p=0.1, x=x, seconds=0.1)
        assert found.ler == rate and found.low <= rate <= found.high
        assert f"✗ REFUTED: for p = 1/100, {EVENT} is {rate}, and not " in str(found)
        assert f"  cross-check by measurement: {rate}, 95 % interval" in str(found)


def test_a_claim_that_holds_is_not_refuted_by_noise_that_flips_nothing():
    """The answer 1 was once read as 0, because no error flips the operator in the event."""
    of = theorem(changed(with_decoder("1 ⊕ x"), Z_ONLY, (RATE, "] = 1")))
    assert not of.against
    assert of.proof.status.text.startswith("✗ NOT PROVED: nothing is proved about the errors")


def test_a_decoder_that_cannot_run_on_the_graph():
    """It promises too few steps for a graph without edges. This is one line, and no exception."""
    of = theorem(changed(with_decoder("x", "total, steps ≤ 100·g.edges"), Z_ONLY))
    says = "no decoder for the graph of these errors: Other promises at most 0 steps for this graph"
    assert of.proof.status.text.startswith(f"✗ NOT PROVED: {says}")
    assert str(of.table).startswith(f"There is no table: {says}")
    with pytest.raises(ValueError, match=f"^{says}"):
        logical_error_rate(of, p=0.1)


def test_the_shots_do_not_use_the_errors_of_the_proof(monkeypatch):
    """If the table of the errors had a mistake, the shots would show it."""
    of = theorem(THREE)
    assert of.built and of.proof.status  # the decoder and the derivation are made from this table
    monkeypatch.setattr(type(of.experiment), "errors", property(lambda _: 1 / 0))
    assert logical_error_rate(of, p=0.1).ler == pytest.approx(0.028, rel=0.3)


@pytest.mark.parametrize(
    ("options", "says"),
    [
        ({}, "Rep3Memory needs a value"),
        ({"p": 0.6}, "Rep3Memory is about 0 ≤ p ≤ 1/2, and p = 0.6 is not in this range"),
        ({"p": "0.1"}, "p is a number, not '0.1'"),
        ({"p": 0.1, "x": 2}, "x is a bit, 0 or 1, and not 2"),
        ({"p": 0.1, "y": 1}, "Rep3Memory has no y: it has p, x"),
        ({"p": 0.1, "noise": object()}, "leave out noise"),
        ({"p": 0.1, "decoder": object()}, "leave out decoder"),
        ({"p": 0.1, "scales": (1, 0.1)}, "leave out scales"),
        ({"p": 0.1, "method": "splitting"}, "leave out method"),
        ({"p": 0.1, "postselect": [0]}, "leave out postselect"),
    ],
)
def test_nonsense_is_refused(options, says):
    with pytest.raises(ValueError, match=re.escape(says)):
        logical_error_rate(theorem(THREE), **options)


def test_an_operator_without_a_value_has_no_probability():
    of = theorem(changed(FIVE, (BOTH, BOTH.replace("c[0]·X(r)", "c[0]"))))
    with pytest.raises(ValueError, match="nothing says what the value of this operator is"):
        logical_error_rate(of, p=0.1)


def test_a_file_keeps_all_of_it(tmp_path):
    found = logical_error_rate(theorem(THREE), p=0.1)
    path = found.save(tmp_path / "three.json")
    assert str(Measured.load(path)) == str(found)


def test_what_a_theorem_has_not():
    found = logical_error_rate(theorem(THREE), p=0.1)
    with pytest.raises(ValueError, match="another value of its parameter"):
        found.at(0.1)
    with pytest.raises(ValueError, match=r"\.table shows its cases"):
        found.diagnose()
