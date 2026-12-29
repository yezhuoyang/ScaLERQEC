"""The decoders that docs/decoders.md and its reference write: a majority vote for repetition codes and a table for
codes that correct one error, both with a proof of what they correct, and a greedy one for every graph.
"""

import importlib.util
import itertools
import re
import textwrap
from math import comb
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec import Decoder, decoder_proof, logical_error_rate, logicalq
from scalerqec.corrects import Corrects
from scalerqec.decoder_language import Graph, WrittenProgram, decoder
from scalerqec.language.source import LanguageError
from scalerqec.promised import PromiseBroken
from scalerqec.specified import EACH_GRAPH, EVERY_GRAPH
from tests.test_decoders.in_lean import Refused as NotAccepted
from tests.test_decoders.in_lean import compiled
from tests.test_decoders.small import surface
from tests.test_decoders.test_proof import Run
from tests.theorems import FIRST

_SPEC = importlib.util.spec_from_file_location(
    "records", Path(__file__).parents[2] / "verified/decoders/records.py"
)
_SPEC.loader.exec_module(records := importlib.util.module_from_spec(_SPEC))
MAJORITY, LOOKUP, GREEDY = records.documented()
THREE, FIVE = records.circuits()
PAGES = records.pages()


def repetition(n: int, p: float = 0.1) -> stim.Circuit:
    """Bit flips on n qubits, and then all checks."""
    checks = " ".join(f"{i} {i + 1}" for i in range(n - 1))
    detectors = "".join(f"DETECTOR rec[{i - n + 1}]\n" for i in range(n - 1))
    flips = f"X_ERROR({p}) {' '.join(map(str, range(n)))}\n"
    return stim.Circuit(f"{flips}MZZ {checks}\n{detectors}M 0\nOBSERVABLE_INCLUDE(0) rec[-1]")


# ---------------------------------------------------------------- what they do


@pytest.mark.parametrize("n", [2, 3, 5, 7, 12])
def test_the_majority_vote_fails_if_more_than_half_of_the_qubits_flip(n):
    """If just one half has flipped, it takes the side of qubit 0."""
    p = 0.1
    wrong = sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))
    if n % 2 == 0:
        wrong += comb(n - 1, n // 2 - 1) * (p * (1 - p)) ** (n // 2)
    found = logical_error_rate(repetition(n), decoder=MAJORITY)
    assert found.ler == pytest.approx(wrong, rel=1e-12)


def test_the_answers_for_three_qubits():
    assert THREE.detector_error_model() == repetition(3).detector_error_model()
    shots = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], bool)
    for one in (MAJORITY, LOOKUP, GREEDY):
        assert one(THREE.detector_error_model()).decode_batch(shots)[:, 0].tolist() == [0, 0, 0, 1]


CHECKS = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]


def anticommute(letters: str, others: str) -> int:
    return sum(a != "I" != b != a for a, b in zip(letters, others, strict=True)) % 2


def test_the_table_of_the_five_qubit_code():
    """The 16 rows of the page: each error is the only one with this syndrome, and the answer is what it flips."""
    page = PAGES.partition("## Matching as one program")[0]  # there is one for matching, too
    rows = re.findall(r"^\| \*\*(\d\d)··\*\* \| (.*) \|$", page, re.MULTILINE)
    table = {
        first + last: cell.split(" → ")
        for first, cells in rows
        for last, cell in zip(("00", "01", "10", "11"), cells.split(" | "), strict=True)
    }
    assert len(table) == 16 and table.pop("0000") == ["none", "00"]
    for syndrome, (error, flips) in table.items():
        letters = ["I"] * 5
        letters["₁₂₃₄₅".index(error[1])] = error[0]
        assert syndrome == "".join(str(anticommute("".join(letters), c)) for c in CHECKS)
        assert flips == "".join(str(anticommute("".join(letters), c * 5)) for c in "XZ")
    shots = np.array([[*map(int, s)] for s in table], bool)
    answers = LOOKUP(FIVE.detector_error_model()).decode_batch(shots).astype(int).tolist()
    assert answers == [[*map(int, flips)] for _, flips in table.values()]


def test_the_five_qubit_code():
    """All errors on five qubits, by hand: the rate is that of the page."""
    p, wrong, best = 0.1, 0.0, {}
    paulis = ["".join(e) for e in itertools.product("IXYZ", repeat=5)]
    for e in sorted(paulis, key=lambda e: 5 - e.count("I")):
        syndrome = tuple(anticommute(e, c) for c in CHECKS)
        flips = tuple(anticommute(e, c * 5) for c in "XZ")
        if best.setdefault(syndrome, flips) != flips:
            wrong += (p / 3) ** (5 - e.count("I")) * (1 - p) ** e.count("I")
    found = logical_error_rate(FIVE, decoder=LOOKUP).ler
    assert found == pytest.approx(wrong, rel=1e-9) and f"# {found:.4f}\n" in PAGES


def test_the_greedy_decoder_always_has_an_answer_for_distance_3_but_not_for_5():
    for d in (3, 5):
        circuit = surface(d, d, 0.003)
        shots = circuit.compile_detector_sampler(seed=1).sample(20_000, bit_packed=True)
        _, none = GREEDY(circuit.detector_error_model(decompose_errors=True)).attempt(shots)
        assert none.any() == (d == 5)


# ---------------------------------------------------------------- the derivations of `c = L(T)`


def test_the_page_shows_the_derivation():
    lines = textwrap.dedent(str.__str__(MAJORITY.derived)).split("\n")
    assert "```text\n" + "\n".join(line.rstrip() for line in lines) + "\n```" in PAGES
    assert str.__str__(MAJORITY.derived) in MAJORITY.proof.text


@pytest.mark.parametrize("ours", [MAJORITY, LOOKUP], ids=["Majority", "Lookup"])
def test_the_derivation_is_about_the_program(ours):
    assert decoder_proof.program(ours.right) == ours.named
    assert ours.way(ours.certain) == EVERY_GRAPH and ours.derivation is None
    assert "proved for every graph" not in ours.proof.text.split("\n", 1)[1]


def runs(ours, g: Graph) -> int:
    """Runs a decoder for all sets of errors that its promise is about, and looks at each invariant. How many were seen."""
    which, built, seen = Corrects(ours.certain), WrittenProgram(ours, g), 0
    assert not which.false(g) and ours.enough(g)
    for detectors, flips, chosen in which.sets(g, 10**5):
        errors = [e for e in range(len(g.edges)) if chosen >> e & 1]
        run = Run(g, [detectors >> d & 1 for d in range(g.detectors)], errors)
        run.block(ours.named)
        assert run.var[0] == flips
        packed = np.array([[*detectors.to_bytes((g.detectors + 7) // 8, "little")]], np.uint8)
        answer, silent = built.attempt(packed)
        assert not silent[0] and answer[0, 0] == flips
        seen += run.seen
    return seen


def test_the_invariants_are_true_in_every_run():
    for n in range(1, 10):
        chain = [tuple(d for d in (e - 1, e) if 0 <= d < n - 1) for e in range(n)]
        g = Graph(n - 1, 1, [(ends, int(e == 0), 7) for e, ends in enumerate(chain)])
        assert runs(MAJORITY, g) >= 2 * n
    random = np.random.default_rng(1)
    for detectors in (1, 2, 5, 32):
        ends = {tuple(np.flatnonzero(row).tolist()) for row in random.random((12, detectors)) < 0.4}
        edges = [(e, int(random.integers(4)), 1) for e in sorted(ends - {()})]
        assert runs(LOOKUP, Graph(detectors, 2, edges)) > 0


def test_a_graph_for_which_nothing_is_promised():
    """Two errors with the same syndrome, or a code that is not a chain: a warning says it."""
    twice = stim.DetectorErrorModel("error(0.1) D0\nerror(0.1) D0 L0")
    (warning,) = Decoder(twice, LOOKUP).warnings
    assert "It says nothing for this circuit, because '∀ e < g.edges" in warning
    proof = LOOKUP(twice).proof
    assert "program_corrects" not in proof.claims and proof.most is None
    assert not Decoder(THREE, LOOKUP).warnings


def with_promise(text: str, old: str, new: str):
    assert text.count(old) == 1
    return decoder(text.replace(old, new)).compile(unproved=True)


def test_too_few_steps_for_the_loops():
    """If a promise about the steps does not leave enough turns, there may be no answer, and `c = L(T)` is not proved."""
    ours = with_promise(MAJORITY.program, "total,", "total, steps ≤ 40,")
    model = repetition(5).detector_error_model()
    g = ours.graph(model)
    assert not ours.enough(g) and MAJORITY.enough(g)
    assert decoder_proof.number(decoder_proof.turns(LOOKUP.named), g) == 4 + 5 + 8
    assert "the loops cannot take all their turns" in str(Decoder(model, ours).warnings)
    assert "program_corrects" not in ours(model).proof.claims


def test_a_wrong_line_breaks_the_promise():
    """The page has this message."""
    wrong = with_promise(MAJORITY.program, "w ← w + x", "w ← w + s[d]")
    with pytest.raises(PromiseBroken) as broken:
        logical_error_rate(THREE, decoder=wrong)
    said = f"PromiseBroken: {broken.value}"
    assert said in PAGES.replace("edges with the\ndetectors", "edges with the detectors")


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("x ← 0 ;", "x ← T[0] ;", "T"),
        ("x ← 0 ;", "T ← 0 ; x ← 0 ;", "'T' has a meaning here already"),
        ("T[0] ⊕ T[d]", "T[0] ⊕ U[d]", "U"),
        ("total,", "total, corrects U | |U| ≤ 1 ∧ g.edges < 9,", ""),
    ],
)
def test_what_the_program_may_say_about_the_errors(old, new, message):
    text = str(MAJORITY.program).replace(old, new, 1)
    if message:
        with pytest.raises(LanguageError, match=message):
            decoder(text)
        return
    made = decoder(text)  # the invariants speak of T, so the promise about U has no proof
    assert [made.way(p) for p in made.promises] == [EVERY_GRAPH, EACH_GRAPH, EVERY_GRAPH]


def test_the_condition_can_speak_of_an_error():
    """`T[2] = 0` says something about the errors. Then the promise has a derivation also without a loop."""
    first = decoder(FIRST)
    assert first.way(first.promises[1]) == EVERY_GRAPH
    assert "def Errors (B : Named.Board) (T : Choice) : Prop := (T 2).toNat = 0\n" in first.lean
    assert "{ s = ∂T ∧ T[2] = 0 ∧ G(g) } FirstOfTwo { c = L(T) }   by H-weaken" in first.derived
    assert "return s[0] ^ s[1]" in first.python and "T[2] == 0" in first.python
    without = decoder(FIRST.replace("T[2] = 0", "|T| ≤ 1"))  # another promise, and it is only tried
    assert without.way(without.promises[1]) == EACH_GRAPH


def test_the_promise_about_an_error_is_true_in_every_run():
    chain = [((0,), 1, 5), ((0, 1), 0, 5), ((1,), 0, 5)]
    ours = decoder(FIRST).compile(unproved=True)
    runs(ours, Graph(2, 1, chain))  # it looks at each answer
    assert len(Corrects(ours.certain).sets(Graph(2, 1, chain), 99)) == 4
    with pytest.raises(AssertionError):
        runs(ours, Graph(2, 1, chain[:2]))  # no edge 2, so nothing is promised


def test_only_loops_that_are_known_to_end():
    loop = "for d < g.detectors\n"
    text = str(MAJORITY.program).replace(loop, "d ← 0 ; while d < g.detectors max g.detectors\n")
    text = text.replace("w ← w + x\n", "w ← w + x ; d ← d + 1\n")
    with pytest.raises(
        LanguageError, match=r"`c = L\(T\)` needs a proof that the program returns something"
    ):
        _ = decoder(text).right


# ---------------------------------------------------------------- Lean


@pytest.fixture
def asked(library, monkeypatch, tmp_path):
    """Lean is asked now, whatever was proved before."""
    monkeypatch.setenv("SCALERQEC_LEAN", str(library.project))
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "proofs"))


@pytest.mark.parametrize(
    ("ours", "old", "new"),
    [
        (MAJORITY, "w ← w + x", "w ← w + s[d]"),
        (MAJORITY, "2·|T| < g.edges", "2·|T| ≤ g.edges"),
        (MAJORITY, "w > g.detectors − w", "2·w > g.detectors"),  # it is wrong from more than 2³¹ qubits on
        (MAJORITY, "x = T[0] ⊕ T[d]", "x = T[d]"),
        (LOOKUP, "|T| ≤ 1", "|T| ≤ 2"),
        (LOOKUP, "g.detectors ≤ 32", "g.detectors ≤ 33"),
        (LOOKUP, "g.ends[e] ≠ ∅ ∧ ", ""),
    ],
)  # fmt: skip
def test_what_is_wrong_is_not_proved(asked, ours, old, new):
    text = str(ours.program)
    assert text.count(old) == 1
    status = decoder(text.replace(old, new)).proof.status
    assert status.startswith(
        "✗ NOT PROVED: the program and its invariants do not prove `{ c = L(T) }` for every graph"
    )


def test_other_texts_with_such_a_proof(asked):
    """Also with a limit for the steps, with another condition, and with loops that say nothing about the errors."""
    text = str(MAJORITY.program).replace("total,", "total, steps ≤ 100·(g.edges + 9),")
    text = text.replace("x ← 0 ;", "_y ← 0 ; for e < g.edges { _y ← _y + e } ; x ← 0 ;")
    assert decoder(text).check().startswith("✓ proved for every graph, checked by Lean")


def test_a_condition_about_one_error(asked):
    assert decoder(FIRST).check().startswith("✓ proved for every graph, checked by Lean")
    for old, new in [("T[2] = 0", "T[1] = 0"), ("T[2] = 0", "T[2] = 1"), ("⊕ s[1]", "⊕ 1")]:
        status = decoder(FIRST.replace(old, new)).proof.status
        assert status.startswith(
            "✗ NOT PROVED: the program and its invariants do not prove `{ c = L(T) }`"
        )


def test_the_condition_for_lean_is_the_one_in_the_text(library, tmp_path):
    lean = MAJORITY.lean
    for old, new in [
        ("(2 * B.graph.count T) < B.graph.length", "(1 * B.graph.count T) < B.graph.length"),
        ("(B.detectors + 1) ∧", "(B.detectors + 2) ∧"),
    ]:
        assert lean.count(old) == 1
        with pytest.raises(NotAccepted):
            compiled(library, tmp_path, "Wrong", lean.replace(old, new))


def test_the_way_out_for_a_program_with_perfect_checks_at_the_end():
    """Majority is about a chain, and the perfect checks after a round are two detectors more. The warning names the trial
    without them, and there the promise is about the circuit."""
    code, noise, program = logicalq.code, logicalq.noise, logicalq.program
    rep3 = code("code Rep3 ⊨ ⟦3, 1, 1⟧, X̄ = XXX, Z̄ = ZII ≔ ⟨ZZI, IZZ⟩")
    text = """
        def Wait (q : Rep3) : (q : Rep3, d : 𝔹^2)
          ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), 1 ↦ (−1)^d[i] | i ∈ {0..1} ≔
          for i ∈ {0..1} { d[i] ← M(S[i](q)) } ; return q, d"""
    wait = program(text, Rep3=rep3)
    flip = noise(
        "noise Flip (p : ℝ) ⊨ p ≤ 1/2, at round = p ≔ at round ↦ {X : p} ; joint ↦ nothing"
    )
    options = {"noise": flip(p=0.1), "decoder": MAJORITY, "unproved": True}
    (warning,) = (w for w in logical_error_rate(wait, **options).warnings if "says nothing" in w)
    assert "'g.edges = g.detectors + 1' is not true. 2 of the 4 detectors are the" in warning
    way = '.trial(observables="Z", detectors=()) leaves them out, and is only about Z̄.'
    assert warning.endswith(way)
    answer = logical_error_rate(wait.trial(observables="Z", detectors=()), **options)
    assert answer.ler == pytest.approx(0.028) and "says nothing" not in str(answer)
