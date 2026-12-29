"""``@view``: what people or their agent write about a proof never changes what the proof says."""

import re

import pytest

from scalerqec import theorem
from scalerqec.language.source import LanguageError
from scalerqec.logicalq import *
from scalerqec.views import example, fold, say, view

from .test_views import PROOFS
from .theorems import FIVE, THREE

Three, Five = theorem(THREE), theorem(FIVE)


@pytest.fixture(autouse=True)
def no_lean(monkeypatch):
    """Theorems that are changed here have no records, and nobody waits for Lean."""
    monkeypatch.setenv("SCALERQEC_LEAN", "off")


@view(Three)
def short(p):
    """The proof on one screen."""
    u = 3 * p**2 * (1 - p) + p**3
    fold(3, 5, 7)
    say(6, "The decoder sees the same d for T and for T·A.")
    example(6, T={X[0]})


SHORT = """\
  1  { q : Rep3, Z̄(q) = (−1)^x }
       q, d ← Wait(q) with errors T
     { d = ∂T, Z̄(q) = (−1)^(x ⊕ L(T)) }                        by H-flow, computed by the kernel
  2  ∀ T, |T| ≤ 1: { s = ∂T } Majority { c = L(T) }            by H-decoder, the proof of Majority
  4  ℙ[E] ≤ ℙ[ |T| > 1 ] = u                                   by H-promise, lines 1, 2 and 3   ▸ 1 line
  6  for every decoder that reads d: ℙ[E] ≥ ℙ[ |T| > 1 ] = u   by H-twins, lines 1, 3 and 5   ▸ why, 1 line
       “The decoder sees the same d for T and for T·A.”
       example: T = X(q[0]): |T| = 1, d = (1, 0), L(T) = 1, c = 1, so E does not happen
                T·A = X(q[1])·X(q[2]): |T·A| = 2, d = (1, 0), L(T·A) = 0, c = 1, so E happens
                checked by running Majority, which is no proof
  ∴  { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }                by Born's rule, line 7   ▸ 1 line"""


def test_a_view_is_a_function():
    head, letters, lines, _ = short.text.split("\n\n")
    tree = Three.proof.tree
    assert head == f"{tree.head}\n{tree.known}\n  view short: u and “ ” are not from the proof"
    assert letters.startswith("  u ≔ 3·p²·(1 − p) + p³\n  E ≔ ")
    assert lines == SHORT
    # what people write is grey, and has no colors of a proof
    parts = [*short._pieces(short.text)]
    assert "".join(text for _, text in parts) == short.text
    assert ("note", "“The decoder sees the same d for T and for T·A.”") in parts
    assert parts.count(("keyword", "by")) == 5  # and not "checked by"
    # and what is closed can be opened, as in any view
    assert "3  ℙ[ |T| > 1 ] = u   by H-sum" in short.open(4).text
    assert "“The decoder sees the same d" in short._repr_html_()


@view(Three)
def two_names(p):
    u = 3 * p**2 * (1 - p) + p**3
    v = 3 * p**2 - 2 * p**3


def test_names_stand_in_the_order_of_the_function():
    rows = two_names.text.split("\n\n")[1]
    assert rows.startswith("  u ≔ 3·p²·(1 − p) + p³\n  v ≔ 3·p² − 2·p³\n  E ≔ ")
    assert "view two_names: u and v are not from the proof" in two_names.text


def put_back(text):
    return text.replace(" = u", " = 3·p²·(1 − p) + p³")


@pytest.mark.parametrize("opened", [False, True])
def test_the_lines_say_what_the_proof_says(opened):
    """With the expression in the place of its name, each line is the one of the proof, letter by letter."""
    shown = short.all if opened else short
    said = {row.strip() for told in short.said for row in told[2]}
    own = {x.number: x for x in Three.proof.tree.every}
    assert [*shown.line] == [*own]
    for number, line in shown.line.items():
        assert put_back(line.text) == own[number].text
        assert line.uses == own[number].uses
        assert [(r.by, r.why) for r in line.rows] == [(r.by, r.why) for r in own[number].rows]
    laid = [row.strip() for row in shown.text.split("\n") if row.strip() in said]
    assert len(laid) == len(said) == 4  # and the words are the only other rows


def test_words_open_a_line_and_nobody_closes_what_is_proved():
    @view(Three, lines=1)
    def one():
        say(3, "words with “marks” and ▸")

    assert one.open_ == ["3", "∴"]
    assert "       “words with ‘marks’ and ›”\n" in one.text
    assert one.text.count("▸") == Three.proof.view(1).text.count("▸")


@view(Three)
def idea():
    say("Two flips look like one: g is not needed for this.")


def test_words_about_the_whole_proof():
    """They stand below the theorem and its status, and only for this very proof."""
    head = idea.text.split("\n\n")[0].split("\n")
    assert head[-2:] == [
        "  view idea: “ ” are not from the proof",
        "  “Two flips look like one: g is not needed for this.”",
    ]
    assert "  g ≔ " in idea.text  # a letter in the words is explained, as in a line
    assert ("note", "“Two flips look like one: g is not needed for this.”") in [
        *idea._pieces(idea.text)
    ]
    assert idea.open(6).idea == idea.idea and [*idea.marks] == ["⊨"]
    assert idea.text.split("\n\n")[2] == Three.proof.view().text.split("\n\n")[2]
    of = f"⊨:{idea.marks['⊨']}"

    @view(theorem(THREE.replace("{X : p}", "{Y : p}")), of=of)
    def other():
        say("Two flips look like one.")

    assert not other.idea and "left out is what the view says about the whole proof" in other.text
    # the same, seen from the old view
    assert "# write again: say(" in idea.changes(other).python
    assert idea.changes(Three).python == idea.python


# The marks


def test_the_marks_of_the_lines():
    assert short.python == re.sub(
        r"@view\(Three\)",
        f'@view(Three, of="{" ".join(f"{k}:{v}" for k, v in short.marks.items())}")',
        short.source.source.rstrip(),
    )
    assert [*short.marks] == ["u", "3", "5", "7", "6"]
    assert all(re.fullmatch("[0-9a-f]{6}", mark) for mark in short.marks.values())


MARKS = " ".join(f"{k}:{v}" for k, v in short.marks.items())


def marked(p):
    u = 3 * p**2 * (1 - p) + p**3
    fold(3, 5, 7)
    say(6, "The decoder sees the same d for T and for T·A.")
    example(6, T={X[0]})


def test_marks_that_fit_change_nothing():
    again = view(Three, of=MARKS)(marked)
    assert again.text == short.text.replace("view short", "view marked") and not again.gone
    assert again.python.startswith(f'# for @view(…): of="{MARKS}"\ndef marked(p):')


def test_a_proof_that_says_something_else():
    """The lines that have changed are named, and nothing of the old view stands there."""
    weaker = theorem(THREE.replace("= 3·p² − 2·p³ }", "≤ 3·p² }"))
    found = view(weaker, of=MARKS)(marked)
    assert found.gone == ["5", "7", "6"]
    assert "⚠ the proof has changed: left out is what the view says about 5, 7 and 6" in found.text
    assert "“" not in found.text and "example" not in found.text
    assert "\n  view marked: u is not from the proof\n" in found.text
    # and nobody has checked the new proof yet
    head = found.text.split("\n\n")[0]
    assert "NOT PROVED" in head and "lines: written by Python from the proof for Lean" in head
    assert "compared by Lean" not in head and "compared by Lean" in short.text
    assert {x.number for x in weaker.proof.tree.every} >= {*found.open_}
    # with one more word that the new proof does not have
    five = view(Five, of=MARKS)(marked)
    assert "u" in five.gone and "view marked" not in five.text
    rest = [row for row in five.text.split("\n") if "⚠" not in row]
    assert "\n".join(rest) == Five.proof.view().text


def test_letters_that_mean_something_else_change_the_mark():
    noisy = theorem(THREE.replace("{X : p}", "{Y : p}"))
    found = view(noisy, of=MARKS)(marked)
    says = [{x.number: x.text for x in t.proof.tree.every}["3"] for t in (Three, noisy)]
    assert says[0] == says[1] and "3" in found.gone  # T is another set of errors


# Other proofs


def test_lines_that_stand_for_many():
    @view(PROOFS["surface code"]())
    def loop(q):
        say("3a", "Each check begins with the value 1.")
        say(4.1, "The second check, and the first command.")
        fold("3b")

    assert "\n             “Each check begins with the value 1.”\n" in loop.text
    assert "\n             4.1: “The second check, and the first command.”\n" in loop.text
    rows = loop.all.text.split("\n")
    at = next(i for i, row in enumerate(rows) if "3a: “Each check" in row)
    assert rows[at - 1].startswith("  3.0 ")
    assert "3a:0" not in loop.python and '"3a"' in loop.python and "4.1:" in loop.python


def test_a_view_of_a_decoder():
    @view(Three.decoder)
    def words(g):
        fold(1)

    assert words.open_ == ["2", "2.1", "∴"]
    assert "not from the proof" not in words.text  # nothing in it is


def test_the_twin_of_an_error():
    """The line about T' has the lightest T' that the decoder cannot tell from T."""

    @view(Five)
    def twins():
        example(8, T={X[0], X[1]})
        example(2, T={})

    text = " ".join(twins.text.split())
    assert (
        "T = X(q[0])·X(q[1]): |T| = 2, d = (1, 0, 0, 1), L(T) = (0, 0), c = (1, 0), so E happens"
        in text
    )
    assert "T' = Z(q[3]): |T'| = 1, d = (1, 0, 0, 1), L(T') = (1, 0), c = (1, 0), so E does" in text
    assert "example: T = no error: |T| = 0, d = (0, 0, 0, 0), L(T) = (0, 0)" in text
    assert text.count("checked by running Lookup, which is no proof") == 2


@pytest.mark.parametrize("errors", [["X(q[1])"], ["X(q[0])", "X(q[2])"], []])
def test_an_example_is_a_row_of_the_table(errors):
    """The same numbers as in the table of all cases."""
    e, line = Three.experiment, next(x for x in Three.proof.tree.lines if x.number == "2")
    (row,) = (x for x in Three.cases.rows if x[0] == e.choice(errors))
    text = Three.proof.example(line, errors)[0]
    _, many, d, flips, answer, happens = row
    says = f"|T| = {many}, d = ({d & 1}, {d >> 1}), L(T) = {flips}, c = {answer}, so E "
    assert text.endswith(says + ("happens" if happens else "does not happen"))


def test_an_answer_that_is_no_answer(monkeypatch):
    monkeypatch.setattr(type(Three.experiment), "answered", lambda *_: [None])
    line = Three.proof.tree.lines[1]
    assert "c = ⊥, so E happens" in Three.proof.example(line, [])[0]


# What is no view


def closes_the_theorem():
    fold("∴")


def closes_what_is_open():
    fold(line=3)


def no_line():
    say(12, "…")


def no_number():
    say(1 + 1, "…")


def no_words():
    say(2, 3)


def a_new_name(r):
    fold(3)


def a_name_that_is_there():
    p = 3 * p**2


def no_name():
    X[0] = 3 * p**2


def no_such_expression(p):
    u = 7 * p


def a_part_of_an_expression(p):
    u = 3 * p**2


def no_such_error():
    example(6, T={Z[0]})


def twice_the_same_place(q):
    example(6, T={X[0], X(q[0])})


def errors_as_a_list():
    example(6, T=[X[0]])


def an_example_without_errors():
    example(6)


def something_else():
    print(3)


def a_loop():
    for i in range(3):
        fold(i)


def a_promise():
    return 3


MISTAKES = {
    closes_the_theorem: "line ∴ says what is proved: it stays open",
    closes_what_is_open: "write the numbers of the lines, as in fold(3, 5)",
    no_line: "there is no line 12: open are 1, 2, 3, 4, 5, 6, 7 and ∴",
    no_number: 'write the number of a line, such as 3 or "3a"',
    no_words: 'write the line and the words, as in say(6, "…")',
    a_new_name: "r is no name in this proof",
    a_name_that_is_there: "p stands in this proof already: take another name",
    no_name: "write one name for an expression",
    no_such_expression: "no line has 7·p as a whole part",
    a_part_of_an_expression: "no line has 3·p² as a whole part",
    no_such_error: "Z[0] is no error of this noise. There are X(q[0]), X(q[1]), X(q[2])",
    twice_the_same_place: "only one error happens at the place of X(q[0])",
    errors_as_a_list: "write the errors as a set, as in T={X[0], X[2]}",
    an_example_without_errors: "write the line and the errors, as in example(6, T={X[0]})",
    something_else: "'print(3)' is not in the language",
    a_loop: "is not in the language",
    a_promise: "a view has names, fold(...), say(...) and example(...)",
}


@pytest.mark.parametrize("function", MISTAKES, ids=lambda f: f.__name__)
def test_a_mistake_names_its_place(function):
    with pytest.raises(LanguageError) as error:
        view(Three)(function)
    assert MISTAKES[function] in str(error.value)
    first = function.__code__.co_firstlineno
    assert error.value.place.line in (first, first + 1, first + 2)
    assert "test_view_functions.py" in str(error.value)


def test_a_mistake_is_no_change_of_the_proof():
    """A line that had no mark was never in the proof."""
    with pytest.raises(LanguageError, match="there is no line 12"):
        view(Three, of=MARKS)(no_line)


def test_an_example_needs_a_theorem():
    with pytest.raises(LanguageError, match="and this proof is of something else"):
        view(Three.decoder)(no_such_error)


def test_what_is_not_proved_cannot_be_closed():
    from .test_views import numbered

    class Own:
        tree = numbered(5, gap="nobody has shown this")

    def closes():
        fold(5)

    def closes_all_others():
        fold(1, 2, 3, 4)

    with pytest.raises(LanguageError, match="line 5 is not proved: it stays open"):
        view(Own())(closes)
    found = view(Own())(closes_all_others)
    assert found.open_ == ["5"]
    assert "✗ NOT PROVED: line 5, nobody has shown this" in found.text.split("\n\n")[0]


@pytest.mark.parametrize("word, call", [(fold, (3,)), (say, (3, "")), (example, (3, {}))])
def test_the_words_are_only_read(word, call):
    with pytest.raises(ValueError, match=rf"{word.__name__}\(...\) can only stand in a function"):
        word(*call)


def test_what_has_no_view():
    with pytest.raises(ValueError, match="this needs a proof with lines"):
        view(3)
    with pytest.raises(ValueError, match="this proof has no lines to show"):
        view(Three.noise)
    with pytest.raises(ValueError, match="has marks that ScaLERQEC writes"):
        view(Three, of="3")
