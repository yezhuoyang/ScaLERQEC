"""What has changed from one proof to another: a line counts as the same only if it says the same about the same."""

import re
from dataclasses import replace

import pytest

from scalerqec import decoders, theorem
from scalerqec.language.lines import Line, Row
from scalerqec.language.view import Tree, View, tree_of
from scalerqec.logicalq import program
from scalerqec.views import say, view

from .test_view_functions import short
from .test_views import rates
from .theorems import THREE

Three = theorem(THREE)
MAJORITY = "decoder Majority" + THREE.split("decoder Majority")[1].split("\ntheorem")[0]
OTHER = {
    "w = Σ 1 ≤ i < d + 1, (T[0] ⊕ T[i])": "w = Σ 1 ≤ i < d, (T[0] ⊕ T[i])",
    "x ← x ⊕ s[d] ; w ← w + x\n  } ;": "w ← w + x ; x ← x ⊕ s[d]\n  } ;\n  w ← w + x ;",
}
"""The same promise by another program: it counts a qubit one turn later."""
FLIP = program("def Flip (a : 𝒬) : (b : 𝒬) ⊨ X(a) ↦ Z(b) ≔ b ← |0⟩ ; m ← M(X(a)·Z(b)) ; X(b)^m")
CASE = "for m = {}:\n{{ X(a) }} b ← |0⟩\n{{ X(a) }} m ← M(X(a)·Z(b))\n{{ {} }} X(b)^m\n"


@pytest.fixture(autouse=True)
def no_lean(monkeypatch):
    """The new theorems have no records, and here it does not matter whether Lean proves them."""
    monkeypatch.setenv("SCALERQEC_LEAN", "off")


def with_(changes, text=THREE):
    for old, new in changes.items():
        assert old in text
        text = text.replace(old, new)
    return text


def changed(changes):
    return Three.proof.view().changes(theorem(with_(changes)))


def numbers(lines):
    return [x.number for x in lines]


def test_another_statement():
    found = changed({"= 3·p² − 2·p³ }": "≤ 3·p² }"})
    assert found.text.startswith(
        "7 lines → 6 lines. The new one says something else\n  ✗ NOT PROVED"
    )
    assert found.same == {"1": "1", "2": "2", "5": "3"} and not found.again
    assert numbers(found.gone) == ["3", "4", "6", "∴"] and numbers(found.added) == ["4", "5", "∴"]
    was = "    was  ⊨ 0 ≤ p ≤ 1/2, { q : Rep3, Z̄(q) = (−1)^x } ↦ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }"
    assert f"  the statement\n{was}\n    is   ⊨" in found.text
    assert "\n    5  ℙ[E] ≤ 3·p² " in found.text and "by H-weaken, line 4" in found.text


def test_another_noise():
    """The theorem has the same words, and says something else: so do the lines about its errors."""
    found = changed({"{X : p}": "{Y : p}"})
    assert found.old.head == found.new.head and not found.says
    assert (found.parts, found.letters) == (["Flip"], ["T"])
    assert not found.same and [*found.again] == ["1", "2", "4", "5", "6", "∴"]
    assert "    was  at round ↦ {X : p} ;\n    is   at round ↦ {Y : p} ;\n" in found.text
    assert "what has changed: 1, 2, 4, 5, 6 and ∴" in found.text


def test_another_decoder_with_the_same_promise():
    """What is only about the errors stays the same."""
    found = changed(OTHER)
    assert (found.parts, found.letters) == (["Majority"], [])
    assert found.text.startswith(
        "7 lines → 7 lines. The words are the same, but about another Majority\n"
    )
    assert [*found.same] == ["1", "3", "5"] and [*found.again] == ["2", "4", "6", "∴"]
    assert not found.gone and not found.added


def test_a_theorem_without_a_proof():
    found = changed({"{X : p}": "depolarize(p)"})
    assert found.text.startswith(
        "7 lines → no proof. The words are the same, but about another Flip\n  ✗ REFUTED"
    )
    assert "gone" not in found.text


def test_a_shorter_proof_of_a_program():
    """By cases, and then without them."""
    cases = FLIP.copy().prove(CASE.format(0, "Z(b)") + CASE.format(1, "−Z(b)"))
    found = cases.view().changes(FLIP)
    assert found.says and found.text.startswith("9 lines → 4 lines. The new one says the same\n")
    assert "○ proof checked by Lean" in found.text and "1.1 (was 1.1.1)" in found.text


def test_a_shorter_proof_of_a_decoder():
    """The program runs as before: a ghost and two invariants that nothing needs are gone."""
    more = "      invariant x ≤ 1\n      invariant w ≤ d\n"
    long = decoders.decoder(
        with_(
            {
                "  x ← 0 ; w ← 0 ;\n": "  ghost none ← 0 ;\n  x ← 0 ; w ← 0 ;\n",
                "      invariant w = Σ": f"{more}      invariant w = Σ",
            },
            MAJORITY,
        )
    )
    found = long.proof.view().changes(Three.decoder)
    assert found.says and found.text.startswith("5 lines → 4 lines. The new one says the same\n")
    assert (long.compiled.code == Three.decoder.compiled.code).all()
    # but another program is another one
    other = decoders.decoder(with_(OTHER, MAJORITY))
    assert other.proof.view().changes(Three.decoder).parts == ["Majority"]


def test_a_proof_for_another_circuit():
    proof = rates()
    assert proof.view().changes(proof).same == {str(i): str(i) for i in range(1, 14)}
    other = replace(proof, about={**proof.about, "noise": "SD6(1/2000)"})
    found = proof.view().changes(other)
    # line 10 does not name the noise
    assert found.parts == ["noise"] and found.same == {"10": "10"} and len(found.again) == 12
    assert proof.view().changes(replace(proof, rows=proof.rows[1:])).parts == ["faults"]


def test_many_lines_are_counted():
    def tree(first, last):
        rows = [Row(f"x[{i}] = 0", "by H-meas") for i in range(first, last)]
        return Tree("T", tuple(Line(str(i), (row,)) for i, row in enumerate(rows)))

    text = View(tree(0, 40)).changes(View(tree(20, 60))).text
    assert "  the same: 20 lines\n" in text
    assert text.count("    … and 8 more lines") == 2 and text.count("x[") == 24


def test_what_can_be_compared():
    with pytest.raises(ValueError, match="this needs a proof with lines"):
        Three.proof.view().changes("Rep3Memory")
    assert tree_of(Three) is Three.proof.tree


def test_the_colors_change_nothing():
    found = changed({"{X : p}": "{Y : p}"})
    assert "".join(text for _, text in found._pieces(found.text)) == found.text
    assert "<pre>" in found._repr_html_()


# A view for the new proof


def test_the_view_for_the_new_proof():
    """What it said about lines that are the same stays, with their new marks. The rest is for people or their agent."""
    found = short.changes(theorem(with_({"= 3·p² − 2·p³ }": "≤ 3·p² }"})))
    assert (
        found.python.split("\n", 1)[1]
        == """\
def short(p):
    \"\"\"The proof on one screen.\"\"\"
    u = 3 * p**2 * (1 - p) + p**3
    fold(2)
    # write again: fold(3)
    # write again: say(4, "The decoder sees the same d for T and for T·A.")
    # write again: example(4, T={X[0]})"""
    )
    marks = {k: v for k, v in short.marks.items() if k in ("u", "2")}
    assert f'of="{" ".join(f"{k}:{v}" for k, v in marks.items())}"' in found.python
    assert "  .python is the view for the new proof" in found.text


@view(Three)
def words(p):
    v = 3 * p**2 - 2 * p**3
    say(6, "no decoder")
    say("∴", "the end")


def test_nothing_remains():
    found = words.changes(theorem(with_({"{X : p}": "depolarize(p)"})))
    assert (
        found.python
        == """\
@view(Three)
def words(p):
    # write again: v = 3 * p**2 - 2 * p**3
    # write again: say(6, "no decoder")
    # write again: say("∴", "the end")
    pass"""
    )


def test_lines_with_other_numbers():
    """The numbers in the function follow the lines."""
    cases = FLIP.copy().prove(CASE.format(0, "Z(b)") + CASE.format(1, "−Z(b)"))

    @view(FLIP)
    def start():
        say("1.1", "b is new")

    to = start.changes(cases)
    assert to.same["1.1"] == "1.1.1"
    assert 'say("1.1.1", "b is new")' in to.python and re.search(
        r'of="1.1.1:[0-9a-f]{6}"', to.python
    )


def test_a_view_of_the_same_proof_is_the_same_function():
    assert short.changes(short.proof).python == short.python
