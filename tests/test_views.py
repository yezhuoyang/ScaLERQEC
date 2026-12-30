"""Views of proofs: a view shows less than the proof, and what it shows is what the proof says.

`taken_apart` sees nothing but the print, and has to find each line of the proof in it, letter by letter.
"""

import html
import math
import re
from collections import Counter
from dataclasses import replace
from fractions import Fraction

import pytest

from scalerqec import SD6NoiseModel, codes, theorem
from scalerqec.certify import error_rate
from scalerqec.decoder_language import union_find
from scalerqec.language.lines import KERNEL, LINES, Line, Row, wide
from scalerqec.language.source import LanguageError
from scalerqec.language.view import Tree, View
from scalerqec.logicalq import program
from scalerqec.specified import DecoderProof

from .test_logicalq.examples import RIGHT
from .theorems import FIVE, THREE

SURFACE = """def Wait (q : Surface(3)) : (q : Surface(3), d : 𝔹^8)
     ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), 1 ↦ (−1)^d[i] | i ∈ {0..7} ≔
  for i ∈ {0..7} { d[i] ← M(S[i](q)) } ;
  return q, d"""
LONG = {
    "surface code": lambda: program(SURFACE).proof,
    "five qubits": lambda: theorem(FIVE).circuit.proof,
}


def rates():
    circuit = codes.surface_code(3).memory(rounds=3, common_readout=True)
    return error_rate(SD6NoiseModel(0.001).apply(circuit), "matching on one basis")


PROOFS = LONG | {
    "three qubits": lambda: theorem(THREE).proof,
    "five qubits, theorem": lambda: theorem(FIVE).proof,
    "majority": lambda: theorem(THREE).decoder.proof,
    "table": lambda: theorem(FIVE).decoder.proof,
    "union-find": lambda: union_find().proof,
    "both ends": rates,
    **{name: lambda text=text: program(text).proof for name, text in RIGHT.items()},
}


def every(proof):
    return [*proof.tree.every]


# There and back


def names_in(print_):
    """The names of operators that the print explains: ``S[0](q)`` is the first of the checks."""
    letters = " ".join(print_.split("\n\n")[1].split())
    checks = re.search(r"S ≔ the checks (.*)", letters)[1].split(", ")
    found = {f"S[{i}](q)": check for i, check in enumerate(checks)}
    return found | {f"{x}̄(q)": re.search(rf"{x}̄ ≔ (\S+)", letters)[1] for x in "XZ"}


def spelled(text, names):
    for name, operator in names.items():
        text = text.replace(name, operator)
    return text


def taken_apart(print_):
    """Each line of the proof with its rule, from the lines ``for each i ∈ {a..b}`` of the print. Nothing else is looked at."""
    names, found, outer = names_in(print_), [], range(0)
    for row in print_.split("\n\n")[2].split("\n"):
        number, each, name, first, last, says, by, count = re.fullmatch(
            r"  (\S+) +(for each (\w) ∈ \{(.+?)\.\.(.+?)\}: )?(.+?)   +(by .+?)(?:   ▸ (\d+) lines)?",
            row,
        ).groups()
        by = re.sub(r", lines? [\d.–a-z]+( to [\d.–a-z]+)?", "", by)
        inner, own = re.fullmatch(r"\d+[a-z]", number), []

        def value(text, values):
            start, *more = text.split()
            start = values[start] if start in values else int(start)
            return start + (int(more[1]) * (1 if more[0] == "+" else -1) if more else 0)

        def put(text, values):
            return re.sub(r"\[([a-z])\]", lambda m: f"[{values[m[1]]}]", text)

        for i in outer if inner else [None]:
            around = {"i": i} if inner else {}
            turns = range(value(first, around), value(last, around) + 1) if each else [None]
            for turn in turns:
                values = around | ({name: turn} if each else {})
                own.append(tuple(spelled(put(x, values), names) for x in (says, by)))
            if each and not inner:
                outer = turns
        assert count is None or int(count) == len(own)
        found += own
    return sorted(found)


def lines_of(proof, names):
    """All lines of the proof. A line that uses others names them in the print, and here not."""
    said = ((x.text, x.rows[-1].by.replace(LINES, "")) for x in every(proof))
    return sorted(tuple(spelled(y, names) for y in x) for x in said)


@pytest.mark.parametrize("which", LONG)
def test_the_print_gives_each_line_back(which):
    proof = LONG[which]()
    print_ = proof.view().text
    assert len(every(proof)) == {"surface code": 106, "five qubits": 38}[which]
    assert len(print_.split("\n\n")[2].split("\n")) == 10
    assert taken_apart(print_) == lines_of(proof, names_in(print_))


def noticed(changed, want):
    """Whether this print does not give these lines: it cannot be read, or the lines are others, or their number is."""
    try:
        return taken_apart(changed) != want
    except (AssertionError, AttributeError, KeyError, ValueError):
        return True


@pytest.mark.parametrize(
    "old, new",
    [("{i + 1..7}", "{i + 1..6}"), ("{ X̄(q) } d[i]", "{ Z̄(q) } d[i]"), ("d[j] ←", "d ←")],
    ids=["a number", "a letter", "an index"],
)
def test_another_print_does_not(old, new):
    proof = LONG["surface code"]()
    print_ = proof.view().text
    want = lines_of(proof, names_in(print_))
    changed = print_.replace(old, new, 1)
    assert changed != print_ and noticed(changed, want) and not noticed(print_, want)


def test_no_letter_and_no_number_of_the_print_can_change():
    """One after the other, in all lines. The labels and the lines that a rule uses are not read."""
    proof = LONG["five qubits"]()
    print_ = proof.view().text
    want, at, tried = lines_of(proof, names_in(print_)), print_.index("\n  1  "), 0
    for row in print_[at:].split("\n")[1:]:
        for place in range(8, row.index("   by ")):
            if row[place].isalnum():
                tried += 1
                other = {"i": "j", "1": "2"}.get(row[place], "1" if row[place].isdigit() else "i")
                changed = f"{row[:place]}{other}{row[place + 1 :]}"
                assert noticed(print_.replace(row, changed), want), changed
    assert tried > 100


# Nothing gets lost


@pytest.mark.parametrize("which", PROOFS)
def test_each_line_is_open_or_counted_once(which):
    proof = PROOFS[which]()
    view = proof.view()
    behind = [x.number for lines in view.behind.values() for x in lines]
    seen = {n for m in view.open_ if not view.line[m].hides for n in view.line[m].numbers}
    numbers = [x.number for x in every(proof)]
    assert len(behind) == len({*behind}) and not seen & {*behind}
    assert (seen | {*behind}) & {*numbers} == {*numbers}
    assert len(view.open_) <= 12
    # and all of them can be printed
    whole = view.all.text
    assert [*view.all.line] == numbers
    joined = " ".join(whole.split())
    assert all(" ".join(row.text.split()) in joined for x in every(proof) for row in x.rows)
    opened = view.open(*(n for n in view.open_)).text
    assert opened.count("▸") == opened.count("▸ other letters") + sum(
        f"▸ {k}:" in opened for k in proof.tree.closed
    )


@pytest.mark.parametrize("which", RIGHT)
def test_all_lines_are_those_of_the_proof(which):
    """Also those in the other branch of an ``if``, and those of the cases of a recursion."""
    proof = program(RIGHT[which]).proof
    rules = Counter(re.findall(r"by (H-\w+)", proof.text))
    assert rules == Counter(
        re.findall(r"by (H-\w+)", " ".join(r.by for x in every(proof) for r in x.rows))
    )


def test_no_number_is_given_twice():
    with pytest.raises(ValueError, match="two lines have the number 1 and 2.1"):
        one = Line("1", (Row("a"),))
        body = Line("2.1", (Row("b"),))
        Tree("", (one, one, Line("2", (Row("c"),), under=(body, body))))


# What is always open


def numbered(count, last="", **more):
    """A proof with so many lines, each used by the next one."""
    lines = [
        Line(str(i), (Row(f"x[{i}] = {i * i}", f"by H-weaken{LINES}"),), (str(i - 1),) * (i > 1))
        for i in range(1, count)
    ]
    return Tree(
        "theorem T",
        (
            *lines,
            Line(
                str(count), (Row(last or "c = 0", f"by H-seq{LINES}"),), (str(count - 1),), **more
            ),
        ),
    )


@pytest.mark.parametrize("lines", [1, 12])
def test_what_is_not_proved_stays_open(lines):
    text = View(numbered(40, gap="only measured"), lines).text
    head, *_, laid = text.split("\n\n")
    assert head == "theorem T\n  ✗ NOT PROVED: line 40, only measured"
    assert re.search(r"\n?  40 +c = 0 ", laid)
    # also inside of a body, between lines that are put together
    under = tuple(
        Line(f"1.{i}", (Row(f"x[{i}] = 0", "by H-seq"),), gap="nobody knows" * (i == 20))
        for i in range(1, 40)
    )
    view = View(Tree("theorem T", (Line("1", (Row("x = 0", "by H-for"),), under=under),)), lines)
    assert "NOT PROVED: line 1.20, nobody knows" in view.text.split("\n\n")[0]
    assert re.search(r"\n  1\.20 +x\[20\] = 0 ", view.text)
    assert sum(len(x) for x in view.behind.values()) == 38


def test_a_theorem_without_a_proof_has_no_lines():
    view = theorem(THREE.replace("3·p² − 2·p³", "2·p²")).proof.view()
    assert "✗ REFUTED" in view.text and not view.open_
    assert view.text == f"{view.tree.head}\n{view.tree.known}"
    noise = theorem(THREE).noise
    with pytest.raises(LanguageError, match="this proof has no lines to show"):
        noise.proof.view()


# Lines that say one thing


def chain(event):
    return Tree(
        "theorem T",
        (
            Line("1", (Row(f"ℙ[{event}] = 1/8", "by H-sum"),)),
            Line(
                "2", (Row(f"ℙ[{event}] ≤ 1/7", f"by H-weaken{LINES}, computed {KERNEL}"),), ("1",)
            ),
            Line("3", (Row(f"ℙ[{event}] ≤ 1/7", f"by H-noise{LINES}"),), ("2",)),
        ),
    )


def test_a_chain_is_one_line():
    view = View(chain("x = 1"))
    assert view.open_ == ["3"]
    assert view.text.split("\n\n")[1] == (
        f"  3  ℙ[x = 1] = 1/8   by H-sum\n       ≤ 1/7          by H-weaken, computed {KERNEL}, and H-noise"
    )


def test_a_row_that_is_too_long_is_not_put_together():
    event = " ∧ ".join(f"x[{i}] = 1" for i in range(12))
    assert View(chain(event)).open_ == ["3"]
    event = " ∧ ".join(f"x[{i}] = 1" for i in range(40))
    view = View(chain(event))
    assert view.open_ == ["1", "2", "3"]
    # each row is still not wider than a page, and nothing is cut
    assert max(map(wide, view.text.split("\n"))) <= 118
    assert " ".join(view.text.split()).count(event) == 3
    assert (
        "x" * 300 in View(Tree("T", (Line("1", (Row("x" * 300),)),))).text
    )  # there is no place to break
    many = [Line(str(i), (Row(f"{event}, d[{i}] = 0", "by H-flow"),)) for i in range(1, 20)]
    assert len(View(Tree("theorem T", tuple(many))).open_) == 19


def test_two_lines_stay_two_lines_and_a_gap_makes_two_folds():
    def folds(numbers):
        lines = (Line(str(i), (Row(f"x[{i}] = 0", "by H-flow"),)) for i in numbers)
        return View(Tree("theorem T", tuple(lines))).open_

    assert folds(range(1, 14)) == ["1–13"]
    assert folds([*range(1, 8), *range(9, 16)]) == ["1–7", "9–15"]
    assert folds([1, 2, *range(4, 16)]) == ["1", "2", "4–15"]


@pytest.mark.parametrize(
    "text", ["x[{0}] = 0", "x[{1}] = {0}"], ids=["steps of two", "twice as fast"]
)
def test_numbers_that_are_not_one_after_the_other_stay(text):
    lines = (Line(f"{i}", (Row(text.format(2 * i, i), "by H-flow"),)) for i in range(1, 21))
    assert len(View(Tree("theorem T", tuple(lines))).open_) == 20


def facts(sets):
    row = Row("∂A ≠ 0 or L(A) = 0 for all A", f"by H-sum{LINES}")
    lines = [
        Line(str(i), (Row(f"∂{{{', '.join(map(str, x))}}} ≠ 0", f"by H-flow, computed {KERNEL}"),))
        for i, x in enumerate(sets, 1)
    ]
    return Tree("theorem T", (*lines, Line("∴", (row,), tuple(x.number for x in lines))))


def test_many_facts_of_the_kernel_are_a_number_and_three_of_them():
    sets = [range(i % 5 + 1, i) for i in range(20, 1094)]
    view = View(facts(sets))
    assert view.open_ == ["1–1074", "∴"]
    row = view.text.split("\n\n")[1].split("\n")[0]
    assert row.startswith("  1–1074  1,074 facts: ∂{1, 2, 3, ") and "▸ 1,074 lines" in view.text
    assert len(view.open("1–1074").behind["1–1074"]) == 1074
    small = View(facts([range(i % 3, i % 3 + i % 4 + 1) for i in range(20)]))
    assert "20 facts: ∂{0} ≠ 0; ∂{1, 2} ≠ 0; ∂{2, 3, 4} ≠ 0; …" in small.text
    assert "for each i ∈ {1..20}: ∂{i} ≠ 0" in View(facts([[i] for i in range(1, 21)])).text


# What is behind a line


def test_open_shows_what_is_behind_a_line():
    view = theorem(THREE).proof.every_decoder.view()
    why = "     H-twins: the smaller one of ℙ[T] and ℙ[T·A]"
    assert why not in view.text and "lines 1, 2 and 3   ▸ why" in view.text
    assert f"lines 1, 2 and 3   ▾ why\n{why}\n  ∴  " in view.open(4).text
    assert view.open("other letters").text.endswith("▸ used: Wait, Flip, Majority")
    assert "      g ≔ the graph of these errors" in view.open("other letters").text
    assert view.open(1).text == view.text  # nothing is behind it
    with pytest.raises(
        ValueError, match="there is no line 12: open are 1, 2, .*, ∴, other letters and used"
    ):
        view.open(12)


def test_a_view_has_the_colors_of_its_proof(monkeypatch):
    view = theorem(THREE).proof.view()
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert re.sub(r"\x1b\[[0-9;]*m", "", str(view)) == view.text
    assert "\x1b[38;5;30mH-flow\x1b[0m" in str(view)


def test_a_closed_line_is_opened_where_it_is():
    view = program(SURFACE).proof.view()
    assert view.open("5.2").opened == ("3b",) and view.open("1.1–8").opened == ("1.1–8",)
    text = view.open("3b").text
    assert "\n      5.2     { IIIXXIXXI(q) } d[1] ← M(S[1](q)) { IIIXXIXXI(q) }   by H-meas" in text


def test_letters_stand_where_they_are_used():
    view = union_find().proof.view()
    letters = view.text.split("\n\n")[1]
    assert [row.split()[0] for row in letters.split("\n")] == ["I1", "I2", "I4", "∂x", "L(x)", "c"]
    assert "▸ other letters: I3, P1, P2, P3" in view.text and "P1 ≔" not in view.text
    opened = view.open("3.2.4").text
    assert opened.index("      P1 ≔ ") < opened.index("      3.2.1 ")
    promises = view.open("promises").text
    assert "it ends after at most 300·((g.edges + g.detectors) + 10)² instructions" in promises


def test_commands_that_change_nothing_are_cut_only_on_the_screen():
    command = " ; ".join(f"x[{i}] ← y[{i}] ⊕ 1" for i in range(30))
    tree = Tree(
        "decoder D", (Line("1", (Row("{ a }"), Row(f"  {command}"), Row("{ a }", "by H-frame"))),)
    )
    view = View(tree)
    assert "… and 19 more commands" in view.text and "▸ commands" in view.text
    assert command not in " ".join(view.text.split())
    assert command in " ".join(view.open(1).text.split()) and command in " ".join(
        view.all.text.split()
    )


@pytest.mark.parametrize(
    "text, short",
    [
        (
            f"ℙ[ E ∨ {'F ∨ ' * 9}G ] ≤ 504·C(5, 3)·p³ + 5940·C(7, 4)·p⁴ + 16315·C(9, 5)·p⁵ + 1593·C(11, 6)·p⁶ = 4464·p³ − 22·p⁴",
            f"ℙ[ E ∨ {'F ∨ ' * 9}G ] ≤ 504·C(5, 3)·p³ + 5940·C(7, 4)·p⁴ + … = 4464·p³ − 22·p⁴",
        ),
        (
            f"ℙ[B] ≤ (2·(p³ {'− 12345678·p⁴ ' * 12}))² = u",
            f"ℙ[B] ≤ (2·(p³ {'− 12345678·p⁴ ' * 6}− …))² = u",
        ),
        (
            f"in all: at most 5 z with |z| ≤ 6{', 64 z with |z| ≤ 8' * 9}",
            f"in all: at most 5 z with |z| ≤ 6{', 64 z with |z| ≤ 8' * 4}, …",
        ),
        # these have no sum and no list, or it stands in what holds
        (f"for each z, {'word ' * 30}, end", None),
        (f"{{ ℙ[E] ≤ {'1 + ' * 40}1 }}", None),
        (f"ℙ[ {'x + ' * 40}x ] = 1", None),
    ],
)
def test_a_long_sum_or_list_has_its_first_terms(text, short):
    """A line of the first view is one row of text, and the whole line is behind the ▸."""
    view = View(Tree("theorem T", (Line("1", (Row(text, "by H-sum"),)),)))
    line = view.text.split("\n\n")[1]
    whole = re.sub(r"\s+", " ", text)
    if short is None:
        assert "…" not in view.text and "▸" not in line and whole in re.sub(r"\s+", " ", line)
        return
    first, by = line.split("\n")
    assert first == f"  1  {short}" and by.split() == ["by", "H-sum", "▸", "the", "whole", "line"]
    for opened in (view.open(1), view.all):
        assert whole in re.sub(r"\s+", " ", opened.text)


def test_a_second_derivation_is_not_lost(monkeypatch):
    proof = theorem(THREE).decoder.proof
    one, *_ = proof.of.derivations
    monkeypatch.setattr(type(proof.of), "derivations", [one, one])
    assert isinstance(proof, DecoderProof)
    text = proof.view().open("derivation 2").text
    assert text.count("{ s = ∂T ∧ 2·|T| < g.edges ∧ G(g) } Majority { c = L(T) }") == 3


# In a notebook


def without_tags(page):
    """What a person sees if every line is open."""
    inside = page.partition('<div class="view">')[2]
    text = re.sub("<br>|</div>|</summary>|</details>", "\n", inside)
    return html.unescape(re.sub("<[^>]+>", "", text))


@pytest.mark.parametrize("which", [*LONG, "three qubits", "union-find", "both ends"])
def test_a_page_has_the_same_text_and_opens_without_a_script(which):
    view = PROOFS[which]().view()
    page = view._repr_html_()
    there = [name for part in view.parts for name, _, inside in part if inside]
    text = view.open(*there).text.replace("▾", "▸")
    assert [x for x in without_tags(page).split("\n") if x.strip()] == [
        x for x in text.split("\n") if x.strip()
    ]
    assert page.count("<details><summary>") == len(there) == page.count('class="go"') > 0
    assert "<script" not in page and " on" + "click" not in page
    assert view.open(there[0])._repr_html_().count("<details open>") == 1


# Both ends of an error rate


def test_the_ends_of_a_rate():
    proof = rates()
    view = proof.view()
    head, letters, lines, _ = view.text.split("\n\n")
    # nothing is left out: a line that is not here stands in the row of the line that uses it
    assert view.open_ == [str(k) for k in range(1, 14) if k != 4] and "and H-noise " in lines
    assert "○ both proofs recorded (Lean 4." in head and "not checked here" in head
    assert all(f"{proof.differs}] {sign} " in head for sign in "≤≥") and " means " not in head
    assert all(x in head for x in (*proof.assumed, *proof.tested))
    rows = letters.split("\n")
    # each letter has one row
    assert all(re.match(r"  \S.*? (≔|ranges over) ", row) for row in rows)
    assert len(rows) <= len(lines.split("\n"))
    assert (
        rows[0] == "  circuit ≔ one block q of the rotated surface code, d = 3: 3 rounds, basis Z"
    )
    assert "382 operations" in " ".join(view.open("all letters").text.split())
    assert "s ≔ what the decoder gets: ∂T on Z checks" in letters


def test_the_last_line_by_borns_rule():
    """There Lean itself says what the event is, and Python has nothing to add. With one end without it, Python does."""
    both, said = rates(), "c ≠ L(T) means "

    def bare(end):
        assert end.steps[-1].rule == "H-born"
        return replace(end, steps=end.steps[:-1])

    view, one = both.view(), replace(both, upper=bare(both.upper)).view()
    assert said not in view.text
    assert f"{said}{both.differs}: written by Python, not by Lean" in one.text
    ends = [x for x in view.tree.lines if x.rows[0].by.startswith("by Born's rule")]
    assert [len(x.uses) for x in ends] == [1, 1] and ends[-1] is view.tree.lines[-1]
    x = "is compared with a run without noise, because the circuit has S. So x ⊕ c ≠ 0 means m[1] ⊕ c ≠ 1"
    head = replace(both, about={**both.about, "x": x}).view().text.partition("\n\n")[0]
    assert f"\n  x {x}\n" in head


def test_a_bound_has_a_decimal_that_is_true_too():
    proof = rates()
    text = proof.view().text
    for end, sign in ((proof.lower, "≥"), (proof.upper, "≤")):
        found = re.findall(rf"{sign} (\d+/\d+) \({sign} (\S+)\)", text)
        # in the theorem, and in the last line, where Lean may write the fraction in another way
        assert len(found) == 2 and {Fraction(x) for x, _ in found} == {end.value}
        (near,) = {x for _, x in found}
        gap = (end.value - Fraction(near)) / end.value
        assert 0 <= (gap if sign == "≥" else -gap) < Fraction(1, 1000)


def test_a_day_that_no_record_has_is_not_made_up(monkeypatch):

    proof = rates()
    end = replace(proof.upper, day="", lean="")
    text = replace(proof, upper=end).view().text
    assert "○ proof recorded (Lean ?, its day is not in the record), not checked here" in text
    now = replace(proof, upper=None, lower=replace(proof.lower, source="checked now"))
    assert "✓ proved, checked by Lean now" in now.view().text
    assert replace(proof, upper=None, lower=None).view(math.inf).open_ == []
    # and the two ends can be about decoders that get different things
    every = replace(proof.lower, statement=proof.lower.statement.replace(" on Z checks", ""))
    gets = "what the decoder gets: ∂T for the lower end and ∂T on Z checks for the upper end"
    assert gets in replace(proof, lower=every).view().text
