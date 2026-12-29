"""Both ends of a logical error rate for bicycle codes, with a decoder that finds the fewest errors: the numbers, the lines, and what Lean accepts."""

import importlib.util
import re
from functools import reduce
from itertools import combinations
from math import comb
from operator import xor
from pathlib import Path

import numpy as np
import pytest

from scalerqec import theorem
from scalerqec.claims.derived import exactly_so_many, read_back
from scalerqec.claims.fewest import Unseen
from scalerqec.language.lean import Library
from scalerqec.logicalq._lean import RULES

FILE = Path(__file__).parents[1] / "verified/prob/bicycle72.py"
_spec = importlib.util.spec_from_file_location("bicycle72", FILE)
assert _spec and _spec.loader
bicycle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bicycle)
LEAN = RULES.find()


@pytest.fixture(scope="module")
def large():
    return theorem(bicycle.text())


@pytest.fixture(scope="module")
def small():
    return theorem(bicycle.small())


def test_the_file_for_lean_is_the_text_of_the_theorem(large):
    assert bicycle.FILE.read_text(encoding="utf-8") == str.__str__(large.proof.lean)


def test_what_lean_gets(large):
    """The statement has ∀ and ∃ itself, so what Lean prints is not made shorter by Python."""
    text = str.__str__(large.proof.lean)
    assert '  input := [.all "i" 0 11 fun i => ((.zbar (some i) 0), .one)]\n' in text
    event = '(.any "i" 0 11 fun i => (.differ (.zbar (some i) 0) (.sign (.is (.part 2 i)))))'
    assert f"  event := {event}\n" in text


def test_the_lines_of_the_derivation(large):
    lines = read_back(large.proof.lean).lines
    assert [x.text for x in lines[3:9]] == [
        "each z with ∂z = 0, L(z) ≠ 0 and |z| ≤ 8 is one of 84 sets of 6 errors or of 990 sets of 8 errors",
        "each half of a z with |z| = 6 is in one of 648 families F; Σ |F| = 1392, Σ (|F| − 1) = 744",
        "ℙ[ E ∧ ∃ F, T ∈ F ] ≤ Σ (|F| − 1)·p³·(1 − p)⁶⁹ = 744·p³·(1 − p)⁶⁹",
        "for every decoder that reads d, for each z with |z| = 6: ℙ[ A(z) ∧ ¬∃ F, T ∈ F ] ≤ (C(5, 3)·66 + C(6, 4))·p⁴ = 675·p⁴",
        "for every decoder that reads d, for each z with |z| = 8: ℙ[ A(z) ] ≤ C(7, 4)·p⁴ = 35·p⁴",
        "for every decoder that reads d: ℙ[ (∃ z, A(z)) ∧ ¬∃ F, T ∈ F ] ≤ 84·675·p⁴ + 990·35·p⁴ = 91350·p⁴",
    ]
    assert [x.rule for x in lines] == [
        *("H-flow", "H-decoder", "H-decoder", "", "", "H-groups", "H-twins"),
        *("H-twins", "H-union", "H-weaken", "H-sum", "H-promise", "H-union", "H-groups"),
    ]
    assert lines[-1].text == (
        "for every decoder that reads d: ℙ[E] ≥ Σ (|F| − 1)·p³·(1 − p)⁶⁹ = 744·p³·(1 − p)⁶⁹"
    )
    for i, line in enumerate(lines, 1):
        assert all(j < i for j in line.uses)


def test_what_people_see(large):
    """Letters with a meaning that is a sentence, and the texts of all programs."""
    tree = large.proof.tree
    rows = large.proof.view().all.text.splitlines()
    for row in read_back(large.proof.lean).about:
        assert next(x for x in rows if x.strip() and row.startswith(x.strip()))
    assert (tree.letters["c"], tree.letters["z"].split()[0]) == (
        "= ⊥ if the decoder has no answer, and then E happens",
        "ranges",
    )
    assert "  c = ⊥ if" in large.proof.view().text  # nobody may overlook it
    names = {"Bicycle", "Flip", "Fewest", *(x.name for x in large.programs.values())}
    assert names <= {*tree.about}


def test_the_shorter_derivation():
    lines = read_back(theorem(bicycle.text(bicycle.SIMPLE)).proof.lean).lines
    assert len(lines) == 11 and not any("T ∈ F" in x.text for x in lines)
    assert lines[-1].text == "ℙ[E] ≤ 840·p³ + 34650·p⁴ + 13991544·p⁵"


def test_the_ends_and_all_sets_of_errors(small):
    """A test, and no part of the proof: all 2¹⁸ sets of errors of ⟦18, 4, 4⟧, and what the decoder answers."""
    e = small.experiment.errors
    n, m = e.count, e.detectors
    flips = np.zeros(1, np.int64)
    for (v,) in e.flips:
        flips = np.concatenate([flips, flips ^ v])
    size = np.bitwise_count(np.arange(1 << n))
    syndromes = np.arange(1 << m)
    bits = (syndromes[:, None] >> np.arange(m) & 1).astype(np.uint8)
    seen = np.unique(flips % (1 << m))
    answers = np.full(1 << m, -1)
    found, refused = small.built.attempt(np.packbits(bits[seen], axis=1, bitorder="little"))
    answers[seen] = np.where(refused, -1, found[:, 0].astype(int))
    many = np.bincount(size[answers[flips % (1 << m)] != flips >> m], minlength=n + 1)
    assert not many[:2].any() and many[2] == 90  # the first term is exact
    low, high = (lambda p: 90 * p**2 * (1 - p) ** 16), (lambda p: 4920 * p**3 + 3060 * p**4)
    for p in (0.001, 0.01, 0.05, 0.1, 0.3, 0.5):
        rate = sum(int(c) * p**k * (1 - p) ** (n - k) for k, c in enumerate(many))
        assert low(p) <= rate <= low(p) + high(p)


def test_all_small_sets_are_found():
    """The search finds what one finds by looking at all sets of at most 6 of the 18 errors."""
    e = theorem(bicycle.small()).experiment.errors
    flips = tuple(v for (v,) in e.flips)
    found = Unseen(flips, e.detectors, 3)
    every = {
        k: [
            z
            for z in combinations(range(18), k)
            if (v := reduce(xor, (flips[q] for q in z))) and not v % (1 << e.detectors)
        ]
        for k in range(1, 7)
    }
    assert found.sizes == tuple((k, len(z)) for k, z in every.items() if z)
    assert [tuple(z) for z in found.given] == sorted(every[4], key=lambda z: sum(1 << q for q in z))


@pytest.mark.parametrize(
    ("ends", "swaps", "says"),
    [
        ("ℙ[ E ] ≤ 80·p²", [], "4920·p³ + 3060·p⁴, and this does not prove ≤ 80·p²"),
        ("91·p²·(1 − p)¹⁶ ≤ ℙ[ E ]", [], "the rules give ℙ[E] ≥ 90·p²·(1 − p)¹⁶"),
        ("ℙ[ E ] = 90·p²", [], "gives an upper end, and no exact rate"),
        ("ℙ[ E ] ≤ p", [("∃ i", "∀ i")], "the event is not that one or another logical"),
        (
            "ℙ[ E ] ≤ p",
            [("{X : p} ;", "depolarize(p) ;"), ("p ≤ 1/2, ind", "p ≤ 3/4, ind")],
            "the rule is for one error at each place",
        ),
    ],
)
def test_what_is_not_proved_has_a_reason(ends, swaps, says):
    text = bicycle.small(ends)
    for old, new in swaps:
        assert old in text
        text = text.replace(old, new)
    found = theorem(text).proof
    assert says in found.gap and not found.lean


@pytest.mark.skipif(LEAN is None, reason="Lean is not here")
def test_lean_accepts_the_theorem_and_refuses_changes(small, monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    monkeypatch.setattr(Library, "shipped", lambda *_: None)
    text, theorems = str.__str__(small.proof.lean), small.proof.theorems
    counted = re.search(r"theorem counted .* (\d+) (\d+) :=", text)
    assert counted
    changes = {
        "another first term": ("(.num 90 0)", "(.num 91 0)"),
        "∀ in the place of ∃": ('event := (.any "i"', 'event := (.all "i"'),
        "a logical qubit that is not there": ('event := (.any "i" 0 3', 'event := (.any "i" 0 4'),
        "less at the beginning": ('[.all "i" 0 3', '[.all "i" 0 2'),
        "one set less": (
            f" {counted[1]} {counted[2]} :=",
            f" {int(counted[1]) - 1} {counted[2]} :=",
        ),
        "more errors with an answer": ("  most := 3", "  most := 4"),
        "a smaller tail": ("(.num 3060 0)", "(.num 3059 0)"),
    }
    texts = [text]
    for old, new in changes.values():
        assert old in text, old
        texts.append(text.replace(old, new))
    said = RULES.ask_all([(x, theorems) for x in texts], again=True)
    assert [a.good for a in said] == [True] + [False] * len(changes)


def test_exactly_three_flips(large):
    """Half of the smallest sets have three errors: of each family all but one are lost, whatever a decoder of a smallest set answers."""
    (given,) = exactly_so_many(large.proof.lean)
    event = "∃ i ∈ {0..11}, Z̄[i](q) ≠ (−1)^c[i]"
    assert given.splitlines()[3] == f"{{ ℙ[ {event} | |T| = 3 ] = 744/{comb(72, 3)} }}"
