"""Proofs that somebody else has written: line by line in our notation, or in Lean."""

import re
from itertools import product

import numpy as np
import pytest

from scalerqec.language.checked import Given, Unproved
from scalerqec.language.lean import Answer
from scalerqec.language.source import LanguageError
from scalerqec.logicalq import Program, Surface, X, Z, _proof, code, noise, program
from scalerqec.logicalq._algebra import ANY, Is, Word
from scalerqec.logicalq._by_hand import looks
from scalerqec.logicalq._lean import RULES
from scalerqec.logicalq._meaning import Tools
from scalerqec.logicalq._proof import implies, same

from . import given
from .examples import TELEPORT, TRY, TWO
from .reference import Random
from .test_codes import FIVE
from .test_printed import EVERY

LEAN = RULES.find()
needs_lean = pytest.mark.skipif(LEAN is None, reason="needs Lean and the compiled rules")

BY_HAND = """
X(a) |-> X(b)
  {X(a)} b <- |0>
  {X(a)} x <- M(X(a)*X(b))
  {(-1)^x * X(b)} z <- M(Z(a))
  Z(b)^x
  {X(b)} X(b)^z {X(b)}
"""


# In our notation


@pytest.mark.usefixtures("without_lean")
@pytest.mark.parametrize("name", EVERY)
def test_what_is_printed_is_read_again_as_the_same_proof(name):
    q = program(EVERY[name])
    read = q.prove(q.proof.text)
    assert read._written == q.proof._written and read.again == ""


@pytest.mark.usefixtures("without_lean")
def test_the_same_for_random_programs():
    rng, same_ = np.random.default_rng(3), 0
    while same_ < 40:
        text, bits = Random(rng).program(int(rng.integers(2, 8)))
        made = program(text).cases[0]
        x, z = (int(v) for v in rng.integers(0, 8, 2))
        b, sign = Word((x & z).bit_count(), x, z), [n for n in bits if rng.random() < 0.3]
        found = _proof._derive(
            made, Word(), Is(b, sum(1 << made.results.index(n) for n in sign)), 1
        )
        a = found.steps[0].before
        a = Is(Word()) if a == ANY else a
        if not isinstance(a, Is) or a.sign or a.word.qubits >> 2 or not a.word.observable:
            continue
        after = f"(−1)^({' ⊕ '.join(sign)})·" * bool(sign) + f"({made.words(b)})"
        q = program(text.replace("≔", f"⊨ {made.words(a.word)} ↦ {after} ≔", 1))
        if not q.proof.gap:
            assert q.prove(q.proof.text).lean == q.proof.lean
            same_ += 1


def test_a_derivation_looks_only_at_lines_that_matter():
    """It jumps to the last line that has the same qubits or results. The lines are those of a look at every single one."""
    rng, jumped = np.random.default_rng(5), 0
    for _ in range(300):
        text, bits = Random(rng).program(int(rng.integers(4, 12)))
        made = program(text).cases[0]
        x, z = (int(v) for v in rng.integers(0, 4, 2))
        wanted = Is(
            Word((x & z).bit_count(), x, z),
            sum(1 << i for i in range(len(bits)) if rng.random() < 0.3),
        )
        jumps, walks = (
            _proof._tried(made, Word(), wanted, Tools(made.words, given=given), ())
            for given in (
                {},
                {-1: ANY},
            )  # nobody has written something about these lines, but this could be
        )
        assert jumps == walks and len(jumps.steps) == len(made.rows)
        assert [s.row for s in jumps.steps] == list(made.rows)
        assert (
            jumps.steps[-1] == jumps.steps[len(made.rows) - 1]
            and jumps.steps[1:3] == tuple(jumps.steps)[1:3]
        )
        jumped += len(jumps.steps.kept) < len(made.rows)
    assert jumped > 100


@pytest.mark.usefixtures("without_lean")
def test_only_some_lines_and_the_signs_of_a_keyboard():
    t = program(TELEPORT)
    assert t.prove(BY_HAND).lean == t.proof.lean


@pytest.mark.usefixtures("without_lean")
def test_a_proof_by_hand_where_the_search_finds_none(monkeypatch):
    by_hand = program(TWO).proof.text
    monkeypatch.setattr(_proof, "MOST_CASES", 1)
    q = program(TWO)
    assert "only a derivation is missing" in q.proof.gap
    proof = q.prove(by_hand)
    assert proof.again == proof.gap == "" and proof.text == by_hand


@pytest.mark.usefixtures("without_lean")
@pytest.mark.parametrize(
    ("old", "new", "why"),
    [
        ("{(-1)^x * X(b)}", "{X(b)}", "before it stands { X(b) }, and it needs { (−1)^x·X(b) }"),
        ("{X(a)} b", "{Z(a)} b", "before it stands { Z(a) }, and it needs { X(a) }"),
        ("{X(b)}\n", "{-X(b)}\n", "behind it stands { −X(b) }, and only { X(b) } is proved"),
        ("{X(a)} b", "{1} b", "before it stands { 1 }, and it needs { X(a) }"),
    ],
)
def test_a_wrong_assertion_has_a_reason(old, new, why):
    assert old in BY_HAND
    t = program(TELEPORT)
    wrong = t.prove(BY_HAND.replace(old, new))
    assert why in wrong.status and "✗" in wrong.text and why in wrong.text
    assert t.proof is not wrong
    with pytest.raises(Unproved, match="before it|behind it"):
        wrong.complete()


@pytest.mark.usefixtures("without_lean")
@pytest.mark.parametrize(
    ("old", "new", "why"),
    [
        ("|0>", "|+>", r"line 3, .* 'b ← \|0⟩', but there is '\|\+⟩'"),
        ("  Z(b)^x\n", "", "line 6, .* 'Z\\(b\\)\\^x', but there is 'X'"),
        ("  {X(b)} X(b)^z {X(b)}\n", "", "the next line of the program is 'X\\(b\\)\\^z'"),
        ("{X(b)}\n", "{X(b)}\n  H(b)\n", "line 8, .*expected the end of the program"),
        ("X(a) |-> X(b)", "X(a) |-> Z(b)", "line 2, .*has no line X\\(a\\) ↦ Z\\(b\\)"),
        ("X(a) |-> X(b)\n", "", "line 2, .*belongs to no line|a line of the specification"),
        ("X(a) |-> X(b)", "Proof.\nX(a) |-> X(b)", "line 2, .*belongs to no line"),
        ("{X(a)} b", "{X(c)} b", "line 3, .*there is no c here"),
        ("{X(a)} b", "{x} b", "line 3, .*x is not a Pauli operator"),
        ("{X(a)} b", "{X(a) where a = 1} b", "line 3"),
        ("Z(b)^x\n", "Z(b)^x {Z(b)}\n", "line 7, .*two different assertions"),
        ("Z(b)^x\n", "Z(b)^x by magic\n", "line 6, .*but there is 'by'"),
    ],
)
def test_a_text_that_is_no_proof_of_this_program(old, new, why):
    assert old in BY_HAND
    with pytest.raises(LanguageError, match=why):
        program(TELEPORT).prove(BY_HAND.replace(old, new, 1))


@pytest.mark.usefixtures("without_lean")
def test_a_recursion_and_a_line_with_two_proofs():
    q = program(TRY)
    text = q.proof.text
    with pytest.raises(LanguageError, match="it needs a part 'for n = 0:' and one 'for n"):
        q.prove(text.replace("for n = 0:", ""))
    with pytest.raises(LanguageError, match="has two proofs"):
        program(TELEPORT).prove(BY_HAND + BY_HAND)


def test_which_texts_are_in_lean():
    assert all(map(looks, ("{ Z(a) } H(a)", "  1  { 1 }  H(a)", BY_HAND, "x = 1 never happens")))
    lean = *given.HONEST.values(), "theorem proof :\n  {n : ℕ} → Goal := by simp", "by\n  { simp }"
    assert not any(map(looks, lean))


def test_what_holds_where_something_else_holds():
    z, n = Is(Word(0, 0, 1)), Is(Word(2, 0, 1))
    some = [ANY, z, n, Is(Word(0, 0, 1), 1), Is(Word(0, 0, 1), 3)]
    some += [_proof.algebra.split(of, a, b) for of, a, b in product((1, 2, 3), some[:4], some[:4])]

    def at(a, record):
        while isinstance(a, _proof.algebra.Cases):
            a = a.yes if (a.of & record).bit_count() & 1 else a.no
        return a if a == ANY else (a.word, (a.sign & record).bit_count() & 1)

    def value(a, record):
        found = at(a, record)
        return found if found == ANY else (-found[0] if found[1] else found[0])

    for a, b in product(some, some):
        true = all(value(b, r) in (ANY, value(a, r)) for r in range(4))
        assert implies(a, b) == true
        assert same(a, b) == all(value(a, r) == value(b, r) for r in range(4))


# What has to be proved


@pytest.mark.usefixtures("without_lean")
def test_the_goal_is_what_our_own_proof_proves():
    """The same circuit, the same names and the same specification, letter by letter."""
    for q in [*map(program, EVERY.values()), Surface(3), code(FIVE)]:
        if q.proof.closed:  # a code in it is not proved, because there is no Lean
            assert "is not proved: the proof is written down" in q.proof.closed
            continue
        goal = q.goal
        assert q.spec.text in goal.text and goal.lean.text in goal.text
        body = goal.lean.text.split("namespace LogicalQ.Checked\n")[1]
        body, end = body.split("\n/-- What has to be proved -/\n")
        # a circuit can have other parentheses there. The next line fixes what it is
        own = getattr(q.proof, "_written", None) or q.proof.lean.text
        circuit = "-- This circuit is the one that people get.\n"
        for part in body.split(circuit)[-1].split("/-- The specification. "):
            assert part.strip() in own
        assert end.startswith("def Goal : Prop := ") and end.endswith("\nend LogicalQ.Checked")


@pytest.mark.usefixtures("without_lean")
def test_without_a_statement_there_is_no_goal():
    with pytest.raises(LanguageError, match="there is no specification"):
        _ = program("def P (a : 𝒬) : (a : 𝒬) ≔ H(a)").goal
    with pytest.raises(LanguageError, match="needs a value for d"):
        _ = Surface.goal
    bad = "code Bad ⊨ ⟦2, 1⟧ ≔ ⟨XX, ZI⟩"
    with pytest.raises(LanguageError, match=r"it does not commute with"):
        _ = code(bad).goal


@pytest.mark.usefixtures("without_lean")
def test_a_proof_belongs_to_a_program_as_it_was():
    t = Program("T")
    a = t.input("a")
    t.returns(a)
    t.ensures(X(a) >> X(a))
    t.given = kept = Given(t.proof, "by simp")
    assert t.proof is kept
    t.ensures(Z(a) >> Z(a))
    assert t.proof is not kept and t.given is None


# In Lean


def text_of(name, text, of):
    return Given(program(of).proof, text).lean


@needs_lean
def test_lean_accepts_honest_proofs_and_no_other_text(tmp_path):
    """All of them are read in one run, because it takes long to start."""
    texts = {name: text_of(name, text, given.RIGHT) for name, text in given.HONEST.items()}
    texts |= {name: text_of(name, text, given.WRONG) for name, (text, _) in given.CHEATS.items()}
    # a right proof with an axiom that says that a compiled program was right
    texts["the compiler for a side remark"] = (
        texts["with a lemma"]
        .replace("lemma flow", "lemma two : 2 = 2 := by decide +native\nlemma flow")
        .replace("exact Mine.flow", "have := Mine.two; exact Mine.flow")
    )
    # the first part is not read as a proof, so a mistake in it is seen, too
    texts["our part is wrong"] = texts["one step"].replace(
        "#guard program.says", "#guard ¬ program.says"
    )
    files = [tmp_path / f"Proof{i}.lean" for i in range(len(texts))]
    for file, text in zip(files, texts.values()):
        file.write_text(text, encoding="utf-8", newline="\n")
    said = LEAN.run(*files, outside=True).stdout
    said = re.split(r"^(?=accepted$|refused: )", said, flags=re.MULTILINE)[1:]
    assert len(said) == len(texts)
    for name, answer in zip(texts, said):
        if name in given.HONEST:
            assert answer.strip() == "accepted", name
        else:
            why = given.CHEATS.get(name, ("", "line -|it uses the axiom .*native"))[1]
            assert re.match(f"refused: .*(?:{why})", answer, re.DOTALL), (name, answer)


def test_a_proof_in_lean_is_kept_only_if_it_is_right(monkeypatch):
    """Lean is not started: this is about what happens with its answer."""
    answers = {"by no": Answer(False, "line 1: no"), "by yes": Answer(True, here=True, lean="v4.1")}
    asked = lambda _, text, *more: answers.get(text.splitlines()[-1].split(":= ")[-1])
    monkeypatch.setattr(type(RULES), "ask", asked)
    q = program(given.RIGHT)
    assert q.prove("by no").status == "✗ NOT PROVED: Lean refuses the proof: line 1: no"
    assert q.proof is q.found and q.proof.missing
    assert q.prove("  by yes\n") is q.proof and not q.compile().mark
    assert q.proof.status == "✓ proved, checked by Lean 4.1, with a proof from outside"
    assert q.proof.text.endswith("\n\ntheorem proof : Goal := by yes")
    q.prove("by no")
    assert not q.proof.missing


def lemmas(q):
    """What our own proof has, and the statement for proofs from outside does not have."""
    own, have = q.proof.lean.text.split("\n\n")[1:], q.goal.lean.text
    parts = [part for part in own if part not in have and "#print" not in part]
    return "\n\n".join([*parts, "theorem proof : Goal := meets"])


CODE = "code Three ⊨ ⟦3, 1⟧, X̄ = XXX, Z̄ = ZII, distance ≥ 1, CSS ≔ ⟨ZZI, IZZ⟩"
NOISE = "noise N (p : ℝ) ⊨ p ≤ 1/2, each ≤ p ≔ measure ↦ flip(p) before"


@needs_lean
@pytest.mark.parametrize(
    ("read", "text", "by"),
    [
        (program, TELEPORT, lemmas),
        (code, CODE, lemmas),
        (noise, NOISE, lambda _: "by show model.Promised; prove_noise model"),
    ],
    ids=["program", "code", "noise"],
)
def test_a_proof_from_outside_counts_like_one_of_ours(read, text, by, monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    q = read(text)
    given = by(q)  # not later: then `q.proof` is another one
    proof = q.prove(given)
    assert q.proof is proof and proof.status.startswith("✓ proved")
    checked = f", checked by Lean {LEAN.version[1:]}, with a proof from outside"
    assert proof.status.endswith(checked)
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    again = read(text).prove(given).status
    assert (
        again.startswith("○ proof ") and "recorded (Lean" in again and "not checked here" in again
    )
