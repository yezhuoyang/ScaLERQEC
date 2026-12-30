"""`least_rate`: a lower end for every decoder. Its circuit is that of the memory, and the search finds the terms of the theorem. Lean checks the proofs."""

import sys
from fractions import Fraction
from importlib.util import find_spec
from pathlib import Path

import pytest
import stim

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))  # it has the records of these rounds

import bounds  # noqa: E402
import theorems  # noqa: E402
from s2308_07915 import cycle  # noqa: E402

from scalerqec.claims import least_rate  # noqa: E402
from scalerqec.claims.schemes import ways  # noqa: E402
from scalerqec.claims.schemes.parts import divided  # noqa: E402
from scalerqec.language.lean import fingerprint  # noqa: E402
from scalerqec.logicalq.noises import SD6  # noqa: E402
from scalerqec.logicalq.rounds import SurfaceRound, bicycle_round, memory_program  # noqa: E402

ROUND = cycle("[[72,12,6]]")
TERMS = (113334, 11000000, 1380000000, 36200000000)


@pytest.fixture(scope="module")
def rounds():
    """Six rounds, and nothing else has noise."""
    memory = ROUND.memory(6, "X", detectors="X", unproved=True)
    return least_rate(memory, SD6, at=["1/1000", "1/2000"], each=True, terms=TERMS)


@pytest.fixture(scope="module")
def closed():
    """The same with a preparation and with measurements at the end, for the other kind of errors."""
    return least_rate(memory_program(bicycle_round("[[72,12,6]]"), detectors="Z")(6), SD6)


@pytest.fixture(scope="module")
def apart():
    """The same, and the preparation and the last measurements have time steps of their own."""
    steps = memory_program(bicycle_round("[[72,12,6]]"), detectors="Z", apart="start end")
    return least_rate(steps(6), SD6)


def law(circuit: stim.Circuit) -> dict[frozenset, float]:
    """For each set of detectors and observables, how likely it is that an odd number of errors flips just these."""
    found: dict[frozenset, float] = {}
    for error in circuit.detector_error_model().flattened():
        if error.type == "error":
            flips, (p,) = frozenset(map(str, error.targets_copy())), error.args_copy()
            q = found.get(flips, 0.0)
            found[flips] = p + q - 2 * p * q
    return found


@pytest.mark.parametrize("which", ["rounds", "closed", "apart"])
def test_the_circuit_is_that_of_the_memory(which, request):
    """What the errors flip in the theorem is what they flip in the circuit that is sampled."""
    of = request.getfixturevalue(which).by
    p = Fraction(1, 1000)
    circuit = SD6(p=p).on(of.counted.without).circuit
    if which == "rounds":  # the theorem begins with X̄[i] = 1, and |+⟩ on all qubits is such a state
        circuit = stim.Circuit("RX " + " ".join(map(str, of.runs.block))) + circuit
    mine, theirs = law(circuit), law(of.memory.circuit(noise=SD6(p=p)))
    assert mine == pytest.approx(theirs, rel=1e-9)
    assert len(mine) == 2232 if which == "rounds" else len(mine) > 2000


@pytest.mark.parametrize("which", ["rounds", "closed", "apart"])
def test_each_round_has_its_own_places(which, request):
    of = request.getfixturevalue(which).by
    assert sum(of.sizes) == of.places.count
    assert len(of.segments) == len(of.runs.parts) == 6 + (which == "rounds")
    assert (of.places.detectors, of.places.observables) == (252, 12)
    lines = [line for _, some in of.segments for line in some]
    assert len(lines) == sum(x.times * len(x.lines) for x in of.noisy.parts)


def test_the_statement(rounds):
    assert str(rounds.spec) == (
        "theorem Least_Cycle_6_X (p : ℝ)\n"
        "0 ≤ p ≤ 1/100\n"
        "{ q : Bicycle, z : Zeros(36), ∀ i ∈ {0..11}, X̄[i](q) = 1 }\n"
        "{ ℙ[ ∃ i ∈ {0..11}, X̄[i](q) ≠ (−1)^c[i] ] ≥ 113334·p³ − 11000000·p⁴ − 1380000000·p⁵ − 36200000000·p⁶ }\n"
        "for t ∈ {0..5} { (q, z, s[t] ← Cycle(q, z)) ∥ SD6(p) }\n"
        "(q, d ← Checks(q, s)) ∥ nothing\n"
        "c ← D(d), for every decoder D"
    )
    assert "{ ℙ[ ∃ i ∈ {0..11}, X̄[i](q) ≠ (−1)^c[i] ] ≥ 1.009·10⁻⁴ }" in rounds._at("1/1000").spec


def test_the_end_at_one_p(rounds):
    """It is rounded down, and so is the rate of one round, 1 − (1 − ℙ[E])^(1/6)."""
    low, high = rounds.at("1/1000")
    shot = rounds._at("1/1000").low
    assert high == 1
    assert shot <= rounds.by.end.at(Fraction(1, 1000)) < shot * Fraction(1001, 1000)
    assert (1 - low) ** 6 >= 1 - shot > (1 - low * Fraction(1001, 1000)) ** 6
    assert rounds.at("1/100")[0] == 0  # here the formula is negative


def test_a_record_needs_no_search(rounds, monkeypatch):
    """Its text has all numbers of the statement, and it is a part of the file that Lean checks."""
    monkeypatch.setattr(ways, "search", lambda _: pytest.fail("this is a search"))
    fresh = least_rate(rounds.by.memory, SD6, at=["1/1000", "1/2000"], each=True, terms=TERMS)
    text = str(fresh.proof.record_text)
    assert "low" in text and "Stated.at_Least_Cycle_6_X_at_1_1000.Holds" in text
    assert all(str(x) in text for x in TERMS)
    other = least_rate(rounds.by.memory, SD6, terms=(113333, *TERMS[1:]))
    assert other.proof.record_text != text
    assert "✗ NOT PROVED" in str(fresh)


@pytest.mark.skipif(not find_spec("numba"), reason="the search needs numba")
def test_the_file_for_lean(rounds):
    of = rounds.by
    assert ways.end(of.families, of.places.parts, of.p).terms == TERMS
    text = str(rounds.proof.lean)
    lines = {*text.splitlines()}
    assert lines >= {*rounds.proof.record_text.splitlines()}
    parts = divided(text, "Cycle", fine=True)
    assert [x.name for x in parts[:3]] == ["Table", "Pairs", "Groups"]
    assert {"Code", "Program", "Noise", "Sum", "Circuit", "Asked", "Quiet", "Rounds"} <= {
        x.name for x in parts
    }
    assert len(of.families.groups) == 10_728 and of.families.sets == 24_144


@pytest.mark.skipif(not find_spec("numba"), reason="the search needs numba")
def test_a_whole_memory_is_compared_in_parts(apart):
    text = str(apart.proof.lean)
    assert "import LogicalQ.CourseOnce\n" in text and "(n := 144)" in text and "‹n›" not in text
    found = {x.name for x in divided(text, "Memory", fine=True)}
    assert {"Fits", "Course", "Operations", "Time", "Asked"} <= found and "Circuit" not in found


def test_what_it_is_not_for():
    with pytest.raises(ValueError, match='detectors="X"'):
        least_rate(ROUND.memory(6, "X", unproved=True), SD6)
    with pytest.raises(ValueError, match="memory_program"):
        least_rate(ROUND, SD6)
    with pytest.raises(ValueError, match="not between 0 and 1/100"):
        least_rate(ROUND.memory(6, "X", detectors="X", unproved=True), SD6, at=["1/50"])


@pytest.mark.skipif(not find_spec("numba"), reason="the search needs numba")
def test_a_code_with_a_small_distance():
    small = least_rate(memory_program(SurfaceRound, detectors="Z")(3, 3), SD6)
    with pytest.raises(ValueError, match="this form is for programs where fewer than 5 never do"):
        small.at("1/1000")


PAPERS = {
    "2308.07915": ("p", 0.0005, 0.001, 0.002),
    "2403.18901": ("p", 0.001, 0.002),
    "2406.18655": ("p", 0.0006, 0.0008, 0.001, 0.0015, 0.002),
}


@pytest.mark.parametrize("paper", PAPERS)
def test_no_published_number_is_below_its_end(paper):
    """The theorem is about these numbers, it says only one end, and this end is within a factor of 10."""
    (about,) = theorems.groups(paper)
    seen = set()
    for number in bounds.numbers(paper):
        if said := theorems.said(paper, number.item.name, number.known):
            value, p = Fraction(repr(number.point["value"])), number.known["p"]
            assert said.low <= value <= 10 * said.low, (p, float(said.low))
            assert (said.high, said.by.of.upper) == (1, False)
            seen.add(p)
    assert seen == {*PAPERS[paper][1:]}
    assert about.decoders == "every decoder that reads d"


def test_a_number_with_one_end(monkeypatch):
    """Without an upper end nothing is reproduced, and the page says so."""
    monkeypatch.setattr(theorems, "record", lambda _: {"says": "", "lean": "4.29.1", "seconds": 1})
    number = next(x for x in bounds.numbers("2308.07915") if x.known["p"] == 0.001)
    line = bounds.line(number, {})
    assert line["kind"] == "one end" and line["kind"] not in bounds.REPRODUCED
    assert line["lower"]["value"] == "1.6810000e-05" and "upper" not in line
    assert line["why"] == bounds.NO_PROGRAM


def test_two_papers_with_the_same_theorem(monkeypatch, tmp_path):
    """Lean checks it once. A record with other rules or with another text is not copied."""
    first, second = (theorems.groups(x)[0].files[0] for x in ("2403.18901", "2406.18655"))
    monkeypatch.setattr(theorems, "RECORDS", tmp_path / "theorems.json")
    found = {"says": "", "text": fingerprint(first.record_text), "imports": ["LogicalQ.Least"]}
    theorems._keep(first, {**found, "rules": "older"})
    assert not theorems.copied(second)
    theorems._keep(first, {**found, "rules": theorems._rules(("LogicalQ.Least",))})
    assert theorems.copied(second) and theorems.record(second)["says"] == second.says
    assert not theorems.copied(theorems.groups("2308.07915")[0].files[0])
