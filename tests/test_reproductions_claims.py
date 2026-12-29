"""A paper as claims: its page, its file with results, and the claims that it makes from published numbers."""

import json
import re
import sys
from pathlib import Path

import pytest
import stim

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

import claims  # noqa: E402
from claims import Choice, Paper, claimed  # noqa: E402
from compare import Study  # noqa: E402
from run import load  # noqa: E402

from scalerqec import Test, codes, test  # noqa: E402
from scalerqec.claims.syntax import read_claims  # noqa: E402
from scalerqec.claims.words import CONFIRMED, REFUTED  # noqa: E402
from scalerqec.rare.estimate import Share  # noqa: E402
from tests.test_diagnosis.test_page import SEND, needs_a_browser, seen  # noqa: E402

FACTOR = 1
CODES = [
    f"P[fail] = 0.1 for d = {d}, p = {p} by paper [A] within 1 %"
    for d, p in ((3, 0.1), (3, 0.2), (5, 0.1))
]


def coin(p):
    """It fails with the probability p."""
    return stim.Circuit(f"R 0\nX_ERROR({FACTOR * p}) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")


def unfair(p):
    """It fails with the probability 1.1 p."""
    return stim.Circuit(f"R 0\nX_ERROR({1.1 * p}) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")


def three(p):
    """A repetition code: it fails with the probability 3 p² - 2 p³, which is p/2 at p = (3 - √5)/4 = 0.19098."""
    c = f"R 0 1 2\nX_ERROR({p}) 0 1 2\nM 0 1 2\nDETECTOR rec[-1] rec[-2]\nDETECTOR rec[-2] rec[-3]"
    return stim.Circuit(f"{c}\nOBSERVABLE_INCLUDE(0) rec[-1]")


def coins(program):
    source = "by paper [1234.56789, Table I]"
    numbers = [
        f"P[fail] = 0.1 +- 0.001 for p = 1/10 {source}",
        f"P[fail] = 0.3 +- 0.001 for p = 1/5 {source}",
        f"P[fail] = 0.05 +- 0.01 for p = 1/20 {source}",
    ]
    return Test("Coin (p : Real)", program, claims=numbers)


@pytest.fixture
def paper(tmp_path, monkeypatch):
    monkeypatch.setattr(claims, "HERE", tmp_path)
    (tmp_path / "results").mkdir()
    place = "P[fail] = p/2 at p = 0.191 +- 0.01 by paper [1234.56789, Table I] within 1 %"
    return Paper(
        Study("1234.56789", "Coins", "A. Nobody", "Journal of Examples 1, 1 (2026)", items=[]),
        tests=[coins(coin), Test("Three (p : Real)", three, claims=place)],
        about="Two coins.",
        choices=[
            Choice("The table is of wood.", "It could be of glass.", about=["coins"]),
            Choice(
                "Coins are fair.",
                "They could be unfair.",
                looked=True,
                about=["coins", "codes"],
                tests=[coins(unfair)],
            ),
            Choice("Heads.", "It could be tails, which changes nothing.", True, ["coins"]),
        ],
        differs="The second number is wrong.",
    )


def cells(page):
    return [re.split(r"\s{3,}", x.strip()) for x in str(page).splitlines()]


def test_the_page_of_a_paper(paper):
    before = str(paper.page)
    assert "4 published numbers, measured again: 0 CONFIRMED, 0 REFUTED, 4 OPEN" in before
    assert "Nobody has measured it yet." in before and "on average" not in before
    assert "OPEN does not contradict" not in before
    assert "They could be unfair. Nobody has measured this yet." in before
    paper.measure(90, seed=0, workers=1, only="Coin")
    page = " ".join(str(paper.page).split())
    lines = str(paper.page).splitlines()
    assert lines[0] == "1234.56789  Coins"
    # first what is proved, then the words, and what limits them
    assert lines[3] == "Reproduced by a proof: 0 of 4 numbers. Nobody has looked for a proof yet."
    assert (
        lines[6] == "4 published numbers, measured again: 2 CONFIRMED (1 with *), 1 REFUTED, 1 OPEN"
    )
    assert (
        "The paper leaves 3 things open. 2 of them were chosen after a look at its numbers. The words hold for these choices. "
        "The coins depend on both, the codes on 1 of them. * With another choice it would be REFUTED."
    ) in page
    assert "the other way is not measured yet" not in page
    assert "For 1 of the 4 numbers the published error is above 10 %" in page
    assert "test Coin (p : ℝ) ≔ coin(p); the noise is written in the circuit" in lines
    rows = cells(paper.page)
    assert ["ℙ[fail]", "1234.56789, Table I", "ScaLERQEC"] in rows
    assert ["p = 1/10", "0.1 ± 0.001", "= 0.100", "CONFIRMED *"] in rows
    assert ["p = 1/5", "0.3 ± 0.001", "= 0.200", "REFUTED"] in rows
    assert ["p = 1/20", "0.05 ± 0.01", "= 0.0500", "CONFIRMED"] in rows
    # all numbers of a kind together: one that is REFUTED is enough, and the page says how many are
    assert lines[5] == "1 kind of numbers, each measured as a whole: 0 CONFIRMED, 1 REFUTED, 0 OPEN"
    assert "ℙ[fail]: REFUTED, 1 of 3 numbers. Ours / published is 0." in page
    assert "Without what is REFUTED, it is 1.000 (0.990 to 1.010) on average" in page
    assert "The second number is wrong." in lines
    assert (
        "Coins are fair. They could be unfair. With this, 3 numbers were measured: 2 are REFUTED. ℙ[fail] is 1.1 to 1.1 "
        "times that of our way."
    ) in page
    assert page.index("open: - The table is of wood.") < page.index("numbers: - Coins are fair.")
    assert '--program "Coin p = 1/10"' in page


def test_the_numbers_of_the_page(paper):
    """What the page with plots shows, a program can read as well."""
    before = json.loads(paper.to_json())
    assert [x["ours"] for x in before["rows"]] == ["not measured"] * 4 and not before["averages"]
    assert "For 1 of these choices, the other way" in before["limits"][-2]
    paper.measure(90, seed=3, workers=1, only="Coin")
    data = json.loads(paper.to_json())
    assert data["title"] == "Coins" and data["counts"] == paper.counts
    first, second, _, last = data["rows"]
    assert first["published"] == {"text": "0.1 ± 0.001", "value": 0.1, "low": 0.099, "high": 0.101}
    (case,) = first["cases"]
    assert (case["value"], case["program"], case["numbers"]) == (
        pytest.approx(0.1),
        "coin(1/10)",
        "p = 1/10",
    )
    assert (case["how"], case["seed"], case["runs"]) == ("computed", 3, 0) and case["when"]
    assert (first["word"], first["marked"], second["word"]) == (CONFIRMED, True, REFUTED)
    (other,) = first["others"]
    assert (other["choice"], other["word"]) == (1, REFUTED)
    assert other["cases"][0]["value"] == pytest.approx(0.11)
    assert last["cases"][0]["value"] is None and last["more"] == ""
    assert last["published"]["low"] == pytest.approx(0.191 - 0.01 - 0.00191)
    facts = dict(data["groups"][0]["facts"])
    assert [*facts] == ["for", "The noise", "The decoder", "A failure is"]
    assert facts["for"] == "p = 1/10" and facts["A failure is"].endswith("what the program is for")
    assert data["groups"][0]["source"].startswith("import stim\n\n\nFACTOR = 1\n\n\ndef coin(p):")
    assert (first["of"], first["at"]) == ("ℙ[fail]", {"p": 0.1})
    (average,) = data["averages"]
    assert (average["count"], average["rest"]["count"]) == (3, 2)
    assert average["text"] == paper.together[0] and average["short"] == "REFUTED, 1 of 3"
    assert data["alerts"] == [
        "2 choices were made after a look at these numbers.",
        "1 number is CONFIRMED only with our choice *.",
    ]
    assert [x["measured"] for x in data["choices"]] == [None, True, None]


def test_a_page_of_claims_of_every_kind(paper):
    """A limit has no ratio, a number can have several cases, and a program of the library no source of its own."""
    program = "memory(surface_code(d), d) | SD6(1/1000) | pymatching"
    claims = "P[fail] <= 1/100 for d in {3, 5} by paper [A], P[fail] >= 1/9 for d = 3 by paper [A]"
    data = Paper(
        paper.study, [test(f"test M (d : Nat) |= {claims} := {program}")], "", ""
    ).to_dict()
    one, two = data["rows"]
    assert one["published"] == {"text": "≤ 1/100", "value": None, "low": None, "high": 0.01}
    assert (two["published"]["low"], two["published"]["high"]) == (pytest.approx(1 / 9), None)
    assert [x["numbers"] for x in one["cases"]] == ["d = 3", "d = 5"]
    assert data["groups"][0]["source"] == "" and data["averages"] == []
    assert (one["at"], two["at"]) == ({"d": "3, 5"}, {"d": 3})
    # its code is in the program, and each is drawn once
    assert [x["picture"] for x in (*one["cases"], *two["cases"])] == [0, 1, 0]
    small, large = data["pictures"]
    roles = [x["role"] for x in small["qubits"]]
    assert [roles.count(x) for x in ("data", "X check", "Z check")] == [9, 4, 4]
    assert len(large["qubits"]) == 49 and len(small["links"]) == 24


def test_a_paper_can_name_its_code(paper):
    """Then a program that nobody can look into has a picture, too: one for each code."""
    three = Test("T (d : Nat) (p : Real)", lambda d, p: coin(p), claims=CODES)
    for code, sizes in ((codes.color_code, [13, 37]), (codes.surface_code, [17, 49])):
        data = Paper(paper.study, [three], "", "", code=code).to_dict()
        assert [x["cases"][0]["picture"] for x in data["rows"]] == [0, 0, 1]
        assert [len(x["qubits"]) for x in data["pictures"]] == sizes
    # a number that the tests do not have
    assert not Paper(paper.study, [three], "", "", code=lambda size: size).to_dict()["pictures"]


@needs_a_browser
@pytest.mark.parametrize("width", [1280, 600, 390])
def test_the_page_with_plots_works(paper, width, tmp_path):
    paper.measure(90, seed=0, workers=1, only="Coin")
    page = seen(paper, width, tmp_path)
    assert "data-crash" not in page.split("<main")[0]
    assert re.findall(r'data-result="([^"]*)"', page) == [f"fine at {width}"]


@needs_a_browser
def test_a_row_opens_to_what_was_run(paper, tmp_path):
    paper.measure(90, seed=0, workers=1, only="Coin")
    press = """
  const press = (text) => [...document.querySelectorAll("button, [role=button]")].find((x) => (x.getAttribute("aria-label") || x.textContent).startsWith(text)).dispatchEvent(new MouseEvent("click", { bubbles: true }));
  press("Coin, p = 1/10");
  press("Show the source");
  press("CONFIRMED * 1");
  document.querySelectorAll("script").forEach((x) => x.remove());"""
    page = seen(paper, 1280, tmp_path, SEND % press)
    page = re.sub(r"<[^>]*>", "|", page.split("Every number<")[1].split('id="details"')[0])
    for text in (
        "|coin(1/10)|",
        "computed, seed 0, 20",
        "the noise in the circuit. Faults",
        "def coin(p):",
        "REFUTED with choice 2, see the details",
        "REFUTED: = 0.110",
    ):
        assert text in page
    assert "p = 1/10" in page and "p = 1/20|" not in page  # only those with the mark


@needs_a_browser
def test_one_look_is_enough(paper, tmp_path):
    """The answer and its picture come first. All other texts wait for a click."""
    paper.measure(90, seed=0, workers=1, only="Coin")
    keep = """
  document.querySelectorAll("header, section").forEach((x) => { x.dataset.words = x.innerText.split(/\\s+/).length; });
  document.querySelectorAll("script").forEach((x) => x.remove());"""
    page = seen(paper, 1280, tmp_path, SEND % keep)
    seen_at_once = dict(re.findall(r'<section id="(\w+)" data-words="(\d+)"', page))
    first = ["header", "proofs", "curves", "ends", "measured", "together"]
    assert [*seen_at_once] == [*first, "numbers", "details"]
    assert sum(int(seen_at_once[name]) for name in first) < 150  # with the numbers at the axes
    assert (
        seen_at_once["details"] == "1" and "It could be of glass." in page.split('id="details"')[1]
    )
    assert page.count('class="alerts"') == 1


def test_the_page_opens_in_the_browser(paper, monkeypatch):
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    path = paper.show()
    assert opened == [path.as_uri()] and "VIEWS.claims" in path.read_text(encoding="utf-8")
    assert str(paper) == str(paper.page)


def test_an_interrupted_measurement_goes_on(paper):
    paper.measure(60, seed=0, workers=1, only="Coin p = 1/10  coin")
    assert len(paper.file.read_text(encoding="utf-8").splitlines()) == 1
    paper.measure(60, seed=0, workers=1)
    lines = [json.loads(x) for x in paper.file.read_text(encoding="utf-8").splitlines()]
    assert [x["test"] for x in lines] == [*["Coin"] * 3, "Three", *["Coin"] * 3]
    assert lines[0]["how"] == {"ℙ[fail]": "computed", "ℙ[kept]": "computed"}
    page = str(paper.page)
    assert "\n  p where ℙ[fail] = p/2   1234.56789, Table I, within 1 %   ScaLERQEC\n" in page
    assert ["0.191 ± 0.01", "= 0.191", "CONFIRMED"] in cells(page)

    # another process reads them
    for _, case, _ in paper._all:
        case.found, case.when, case.runs, case.how = {}, "", 0, {}
    paper.load()
    assert str(paper.page) == page and paper.tests[0].cases[0].how == lines[0]["how"]
    paper.measure(60, seed=0, workers=1)
    assert len(paper.file.read_text(encoding="utf-8").splitlines()) == 7


def test_the_measurement_goes_on_after_an_error(paper, capsys):
    def flat(p):
        return stim.Circuit("X_ERROR(0.1) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")

    place = "P[fail] = 1/2 at p = 0.1 +- 0.01 by paper [A]"
    more = Paper(paper.study, [Test("Flat (p : Real)", flat, claims=place), coins(coin)], "", "")
    more.measure(60, seed=0, workers=1)
    said = capsys.readouterr().out.splitlines()
    assert "no p with ℙ[fail] = 1/2 was found near 0.1" in said[0] and len(said) == 4
    assert [x["test"] for x in map(json.loads, more.file.read_text("utf-8").splitlines())] == [
        *["Coin"] * 3
    ]


def test_what_is_open_is_measured_again(paper, monkeypatch):
    """Only that, with other shots, and the second run must be surer."""
    first = paper.tests[0]
    paper.measure(60, seed=5, workers=1, only="  coin")
    one, seeds = first.cases[0], []
    one.found = {name: Share(0.1, 0.098, 0.102) for name in one.found}
    measure = Test.measure
    monkeypatch.setattr(
        Test,
        "measure",
        lambda self, *args, **more: seeds.append(more["seed"]) or measure(self, *args, **more),
    )
    one.runs = 2
    row = next(x for x in cells(paper.page) if x[0] == "p = 1/10")
    assert row[2] == "≈ 0.1000 (0.0980 to 0.1020)"
    assert re.fullmatch(
        r"OPEN\. The interval that decides is wider, .*: about [\d.]+ times more shots can decide it",
        row[3],
    )
    assert "were measured more than once" in " ".join(str(paper.page).split())
    paper.measure(60, seed=5, workers=1, only="  coin")
    assert not seeds
    paper.measure(60, seed=5, workers=1, only="  coin", again=True)
    assert seeds == [7] and [x.word for x in first.outcomes] == [CONFIRMED, REFUTED, CONFIRMED]


def test_a_result_counts_only_for_the_same_text(paper):
    line = {
        "test": "Coin",
        "case": "p = 1/10",
        "text": "another(p)",
        "found": {"ℙ[fail]": [1, 1, 1]},
    }
    paper.file.write_text(json.dumps(line, ensure_ascii=False) + "\n", encoding="utf-8")
    paper.load()
    assert "4 OPEN" in str(paper.page)


def test_the_programs_of_a_paper(paper):
    """What a reader needs to judge it: the noise, the decoder, and the source with all that it uses."""
    shown = str(paper.program("Coin", p=0.2))
    assert shown.startswith("Coin, p = 0.2: coin(1/5)  |  own noise\n1. The program")
    assert "3. The noise" in shown and "4. The decoder" in shown and "ℙ[" not in shown
    assert (
        '\n\n\nFACTOR = 1\n\n\ndef coin(p):\n    """It fails' in shown and "def three" not in shown
    )
    assert "p = 0.191: three(0.191)" in str(paper.program("Three"))
    with pytest.raises(ValueError, match="there is no test 'Dice', only Coin and Three"):
        paper.program("Dice")
    with pytest.raises(ValueError, match="the paper has no number for {'p': 0.3}"):
        paper.program("Coin", p=0.3)


def test_a_program_of_the_library_is_shown_as_a_circuit(paper):
    text = "test M |= P[fail] = 0.01 +- 1% by paper [A] := memory(surface_code(3), 3) | SD6(1/100) | pymatching"
    shown = str(Paper(paper.study, [test(text)], "", "").program("M"))
    assert "3. The noise        SD6(p = 0.01) ⊨ p ≤ 3/4" in shown and "\nDETECTOR" in shown


@pytest.mark.parametrize(
    "value, error, text",
    [(4.12e-4, 0.9e-4, "4.12·10⁻⁴ ± 0.9·10⁻⁴"), (1.64e-3, 5e-4, "1.64·10⁻³ ± 0.5·10⁻³")],
)
def test_a_published_number_keeps_its_digits(value, error, text):
    point = {"value": value, "low": value - error, "high": value + error}
    (claim,) = read_claims(f"P[fail] = p at p = {claimed(point)} by paper [1]")
    assert text in str(claim)


def test_the_first_paper():
    """Every number of its table is a claim, and the text gives the same tree again."""
    load("2208.05601")
    paper = sys.modules["s2208_05601"].paper
    assert sum(len(x.claims) for x in paper.tests) == 72
    assert "every syndrome is that of at most one error" in paper.choices[0].what
    for one in (*paper.tests, *paper.choices[-1].tests):
        assert test(str(one), **one.names).tree == one.tree
    paper.load()
    assert "221 published numbers" in str(paper.page)
    shown = str(paper.program("Adaptive weak", d=5, p=0.01))
    assert "def weak(" in shown and "class Decoder" in shown and "study =" not in shown


def test_the_command(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, "argv", ["claims.py", "2208.05601"])
    claims.main()
    assert "221 published numbers" in capsys.readouterr().out
    monkeypatch.setattr(
        sys, "argv", ["claims.py", "2208.05601", "--program", "Adaptive weak d = 5"]
    )
    claims.main()
    assert capsys.readouterr().out.startswith("Adaptive weak, d = 5, p = 0.0005477: ")
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    file = tmp_path / "page.json"
    monkeypatch.setattr(sys, "argv", ["claims.py", "2208.05601", "--save", str(file), "--show"])
    claims.main()
    assert len(json.loads(file.read_text(encoding="utf-8"))["rows"]) == 221 and len(opened) == 1
    assert "published numbers" not in capsys.readouterr().out


def test_the_command_measures(paper, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "s2208_05601", type("Script", (), {"paper": paper}))
    monkeypatch.setattr("run.load", lambda name: None)
    monkeypatch.setattr(
        sys, "argv", ["claims.py", "2208.05601", "--seconds", "60", "--only", "Coin"]
    )
    claims.main()
    assert "Coin p = 1/10  coin(1/10)" in capsys.readouterr().out and paper.file.exists()
