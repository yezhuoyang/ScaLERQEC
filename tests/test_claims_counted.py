"""The exact rate of a code with few checks, for a decoder that finds the fewest errors: what is counted, and the polynomials of a paper."""

import itertools
import json
import random
import re
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from scalerqec import decoders
from scalerqec.claims import ends, theorems
from scalerqec.claims.counted import count, names
from scalerqec.claims.fewest import Unseen
from scalerqec.claims.runs import NoRule
from scalerqec.language.lean import Library
from scalerqec.logicalq import *
from scalerqec.logicalq.rounds import direct_round

from .test_claims_theorem import LEAN

REPRODUCTIONS = Path(__file__).parents[1] / "reproductions"


def flips(words, x):
    found = 0
    for i, w in enumerate(words):
        found ^= w * (x >> i & 1)
    return found


def torus(d):
    """What each flip on a torus with 2·d² qubits does: the checks at the corners, and the two ways around."""
    flips = []
    for i, j in itertools.product(range(d), repeat=2):
        ends = i * d + j, i * d + (j + 1) % d, (i + 1) % d * d + j
        flips.append(1 << ends[0] | 1 << ends[1] | (j == d - 1) << d * d)
        flips.append(1 << ends[0] | 1 << ends[2] | (i == d - 1) << d * d + 1)
    return tuple(flips)


def test_short_names_lose_nothing():
    """Some checks are never flipped, and some follow from others."""
    draw = random.Random(1)
    for _ in range(200):
        checks, logical, n = draw.randint(1, 9), draw.randint(1, 3), draw.randint(1, 12)
        never = 1 << draw.randrange(checks)
        columns = [draw.getrandbits(checks + logical) & ~never for _ in range(n)]
        short = names(columns, checks, logical)
        assert short.bits < checks
        assert [flips(short.up, c) for c in short.columns] == columns
        assert [flips(short.down, u) for u in short.up] == [
            1 << i for i in range(short.bits + logical)
        ]


@pytest.mark.parametrize("logical", [1, 2])
def test_all_sets_are_counted(logical):
    """The same numbers from a list of all sets."""
    draw, checks, n = random.Random(logical), 3, 8
    columns = [draw.getrandbits(checks + logical) for _ in range(n)]
    sets = [
        (sum(x), flips(columns, sum(b << i for i, b in enumerate(x))))
        for x in itertools.product((0, 1), repeat=n)
    ]
    least = {}
    for size, of in sets:
        s = of % 2**checks
        best, others = least.get(s, (n + 1, set()))
        if size <= best:
            least[s] = size, (others if size == best else set()) | {of >> checks}
    each, one = [0] * (n + 1), [0] * (n + 1)
    for size, of in sets:
        others = least[of % 2**checks][1]
        each[size] += of >> checks not in others
        one[size] += others != {of >> checks}
    found = count(columns, checks, logical)
    assert (found.most, [*found.each], [*found.one]) == (
        max(k for k, _ in least.values()),
        each,
        one,
    )


@pytest.fixture(scope="module")
def paper():
    sys.path.insert(0, str(REPRODUCTIONS))
    try:
        import p1108_5738 as paper

        return paper
    finally:
        sys.path.remove(str(REPRODUCTIONS))


def test_small_sets_that_flip_nothing():
    """A check of the torus has four errors. With d = 6 and up to 4 errors in T and in C, one of them and a loop have no room together."""
    of, D = torus(6), 36
    found = Unseen(of, D, 4)
    assert found.harmless == 4 and found.sizes == ((6, 12), (8, 360))
    assert found._kinds(6, 8) == ("kindIn outs 36 4 6 3 4", "(by decide) (by decide)", "small_in")
    # two equal errors, and two ways of 4 and 6 errors from one side to the other: with 3 errors in T and in C there is room for both
    ways = [1, 1]
    for first, last in ((1, 3), (4, 8)):
        dets = [0, *(1 << i for i in range(first, last + 1)), 1 << 9]
        ways += [a | b for a, b in itertools.pairwise(dets)]
    with pytest.raises(NoRule, match="2 errors flip nothing, and 4 flip only the event"):
        _ = Unseen(tuple(ways), 9, 3).sizes
    # with d = 4 no such set has less than 4 errors
    assert Unseen(torus(4), 16, 3)._kinds(4, 6)[2] == "small"


@pytest.mark.parametrize("d", [4, 6])
def test_sets_that_no_decoder_corrects(paper, d):
    """The number of the paper is the first term of both ends, and the lower one is for every decoder."""
    sys.path.insert(0, str(REPRODUCTIONS))
    try:
        import p2511_15177 as rare
    finally:
        sys.path.remove(str(REPRODUCTIONS))
    published = json.loads(
        (REPRODUCTIONS / "published/2511.15177.json").read_text(encoding="utf-8")
    )
    sets = next(x for x in published["items"] if x["name"].startswith("Sets of d/2 faults"))
    (many,) = (x["value"] for x in sets["points"] if (x["code"], x["d"]) == ("UT", d))
    proof = rare.THEOREMS["UT", d, 0].proof
    assert not proof.gap
    text = proof.view().all.text
    h, n = d // 2, 2 * d * d
    p, q = f"p{'⁰¹²³⁴⁵⁶⁷⁸⁹'[h]}", str(n - h).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    assert f"Σ |F| = {2 * many}, Σ (|F| − 1) = {many}" in text
    assert f"for every decoder that reads s: ℙ[E] ≥ Σ (|F| − 1)·{p}·(1 − p){q} = {many}·{p}" in text
    assert f"≤ {many}·{p} + " in text


@pytest.mark.parametrize("d", [3, 5, 7])
def test_the_polynomials_of_the_color_code(paper, d):
    """The derivation ends with what the paper prints, and this gives the published numbers."""
    of = paper.THEOREMS[d]
    assert not of.proof.gap
    text = of.proof.view().all.text
    assert re.search(r"∀ T: \|C\| ≤ \d, and L\(C\) is the same for each such C", text)
    assert "{ E ⇔ L(C) ≠ L(T) }" in text and "ℙ[E] = ℙ[ L(C) ≠ L(T) ]" in text
    published = json.loads((REPRODUCTIONS / "published/1108.5738.json").read_text(encoding="utf-8"))
    points = [x for x in published["items"][0]["points"] if x["d"] == d]
    assert len(points) == 8
    found = of.proof._found
    rate = found.poly(found._rate(False))
    for x in points:
        assert float(ends.at(rate, Fraction(str(x["p"])))) == pytest.approx(x["value"], rel=1e-6)


@pytest.mark.parametrize(
    ("d", "a", "b", "why"),
    [
        (3, "28·p⁴", "29·p⁴", "for p = 1/100, ℙ[ Z̄(q) ≠ (−1)^c ] is 12525468547/6250000000000"),
        (
            5,
            "1655·p⁴",
            "1656·p⁴",
            "for p = 1/100, ℙ[ Z̄(q) ≠ (−1)^c ] is 5921088424067451785561414621/",
        ),
        (7, "5807·p⁴", "5806·p⁴", "the rules give ℙ[E] = 5807·p⁴·(1 − p)²⁷ + "),
    ],
)
def test_another_coefficient_is_refused(paper, d, a, b, why):
    """So the comparison with the paper can find a misprint."""
    of = paper.THEOREMS[d]
    text = re.sub(r"\n  [✗○●✓].*", "", of.text, flags=re.DOTALL)
    assert a in text
    checks = {3: paper.Checks3, 5: paper.Checks5, 7: paper.Checks7}[d]
    parts = [paper.SquareOctagon.text, checks.text, paper.Flip.text, paper.Fewest.text]
    wrong = theorems.theorem("\n\n".join([*parts, text.replace(a, b)]))
    assert why in wrong.proof.gap


Checks = direct_round(Toric(3))
Fewest = decoders.fewest(4)


@noise
def Flip(p: ℝ):
    requires(p <= 1 / 2)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {X: p}, joint: nothing}


@theorem
def ToricMemory(p: ℝ, q: Toric(3)):
    requires(p <= 1 / 100, all(Z̄[i](q) == 1 for i in range(2)))
    with Flip(p):
        q, s = Checks(q)
    c = Fewest(s)
    ensures(
        18 * p**2 + 100 * p**3
        <= ℙ(any(Z̄[i](q) != (-1) ** c[i] for i in range(2)))
        <= 18 * p**2 + 700 * p**3
    )


def test_two_ends_if_smallest_sets_differ():
    """On the torus with d = 3, two smallest sets can flip other logical qubits: one end is for each of them, the other for one."""
    proof = ToricMemory.proof
    assert not proof.gap
    text = proof.view().all.text
    assert "ℙ[ L(C) ≠ L(T) for each C ] = 18·p²·(1 − p)¹⁶ + 456·p³" in text
    assert "ℙ[ L(C) ≠ L(T) for a C ] = 18·p²·(1 − p)¹⁶ + 684·p³" in text


def test_one_file_with_all_layers(paper):
    text = next(x.text for x in paper.ABOUT.files if x.name.endswith("Perfect3"))
    assert "theorem same_code : rows = Checked.code1 := rfl" in text
    assert (
        text.index("theorem layers") > text.index("theorem Perfect3") > text.index("theorem meets")
    )
    assert "sorry" not in text and "native_decide" not in text


@pytest.mark.skipif(LEAN is None, reason="Lean is not here")
@pytest.mark.parametrize("which", ["the color code", "the torus"])
def test_lean_accepts_it(which, paper, monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    monkeypatch.setattr(Library, "shipped", lambda *_: None)
    proof = (paper.Perfect3 if which == "the color code" else ToricMemory).proof
    assert not proof.missing
