"""A page for every study without more work, and one for all of them."""

import dataclasses
import functools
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

import circuits  # noqa: E402
import compare  # noqa: E402
import items  # noqa: E402
import papers  # noqa: E402
import run  # noqa: E402
from bounds import told  # noqa: E402
from claims import Paper, _sources, claimed  # noqa: E402
from compare import WRITTEN, Choice, Item, Ours, Study, script_of  # noqa: E402

import scalerqec  # noqa: E402
from scalerqec import codes, test  # noqa: E402
from scalerqec.claims.syntax import Interval, read_claims  # noqa: E402
from scalerqec.claims.words import CONFIRMED, OPEN, REFUTED  # noqa: E402
from scalerqec.rare.estimate import Share  # noqa: E402
from tests.test_diagnosis.test_page import SEND, needs_a_browser, seen  # noqa: E402

NAME = "1234.56789"


def memory(d, p, basis="Z"):
    """A memory of the surface code.

    The second paragraph is too much for a row.
    """
    return codes.surface_code(d), p, basis


def noisy(d, p):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=d, after_clifford_depolarization=p
    )


def per_round(rate, d):
    return rate / d


def threshold(code, rel_err, seconds, workers, seed):
    return None


class Decoder:
    """The one of the paper."""


def point(value, failures=None, **more):
    counts = {} if failures is None else dict(failures=failures, shots=round(failures / value))
    return {**more, "value": value, **counts}


CURVE = [
    *(point(0.01 * p, 10_000, basis=basis, d=d, p=p) for basis in "ZX" for d in (3, 5) for p in (0.1, 0.3, 0.2)),
]  # fmt: skip
TABLE = [
    dict(code="[[4,2,2]]", value=0.1, low=0.099, high=0.101),
    dict(code="[[5,1,3]]", value=0.2),
    dict(code="[[7,1,3]]", value=0.3, reading=0.01),
]
KNOWN = {"errors": "95 % intervals", "said": True}
KEYS = "errors", "said", "about"
ASSUMED = "one standard deviation", False, "With this, all have 20 failures."
NEVER = [{"d": 3, "p": 0.001, "value": 0.0, "failures": 0, "shots": 1000}]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    for module in (compare, run):
        monkeypatch.setattr(module, "HERE", tmp_path)
    # without its memory: the papers of these tests are not those of the others
    monkeypatch.setattr(circuits, "_papers", circuits._papers.__wrapped__)
    for name in ("published", "results"):
        (tmp_path / name).mkdir()
    return tmp_path


def study_of(folder, some, name=NAME, **more):
    """A study with these items: (item, points, where they are from, our values, and what else is published)."""
    published = [
        dict(name=item.name, points=points, source=where)
        | (dict(zip(KEYS, more)) if more else KNOWN)
        for item, points, where, _, *more in some
    ]
    data = json.dumps(dict(paper=name, items=published))
    (folder / "published" / f"{name}.json").write_text(data, encoding="utf-8")
    study = Study(name, "Coins", "A. Nobody", "Journal of Examples", [x[0] for x in some], **more)
    for item, points, _, ours, *_ in some:
        for one, x in zip(points, ours):
            if x is not None:
                run.save(study, item, one, Ours(*x, how="direct, 100 shots", seconds=2), seed=7)
    return study


def near(points, factor=1.0, error=0.001):
    return [tuple(factor * x["value"] * y for y in (1, 1 - error, 1 + error)) for x in points]


@pytest.fixture
def study(folder):
    curve = Item(
        "A curve",
        build=memory,
        decoder="pymatching",
        convert=per_round,
        tolerance=0.1,
        why="An older decoder.",
    )
    table = Item("A table", measure=threshold)
    return study_of(
        folder,
        [
            (
                curve,
                CURVE,
                "Fig. 5, read from the drawing. The shots are in the text",
                near(CURVE, 1.02),
            ),
            (table, TABLE, "Table II", [*near(TABLE[:1]), (0.25, 0.2499, 0.2501), None], *ASSUMED),
        ],
        notes="Chosen after a look at the numbers: the coins are fair.",
        others=2,
    )


def test_a_study_is_enough_for_a_page(study):
    paper = Paper(study)
    rows = paper.rows
    assert len(rows) == 14 and [x.word for x in rows[:12]] == [CONFIRMED] * 12
    # those with the same basis stay together, and the numbers are sorted
    assert [x.name for x in rows[:4]] == [
        "d = 3, p = 0.1",
        "d = 3, p = 0.2",
        "d = 3, p = 0.3",
        "d = 5, p = 0.1",
    ]
    assert [x.group.name for x in rows[::6]] == ["basis = Z", "basis = X", ""]
    assert rows[0].group.head == "basis = Z ≔ memory(d, p, basis)  |  pymatching"
    assert str(rows[0].claim) == (
        "per_round(ℙ[fail]) = 0.001 (0.0009805 to 0.00102) for basis = Z, d = 3, p = 0.1 by paper "
        "[1234.56789, Fig. 5, read from the drawing] within 10 %"
    )
    assert rows[0].published == "1.000·10⁻³ (0.981 to 1.020)"
    # an average by the rules of compare.py
    assert rows[12].word == CONFIRMED and rows[13].word == REFUTED
    whole, table = paper.averages
    assert (whole.word, whole.within, whole.why) == (CONFIRMED, " within 10 %", "An older decoder.")
    assert table.word == REFUTED and table.chance is None  # one of them has no error
    (case,) = rows[0].cases
    assert (case.how, case.seed, case.seconds) == ("direct, 100 shots", 7, 2)
    assert re.fullmatch(r"20\d\d-\d\d-\d\d \d\d:\d\d, ScaLERQEC .*", case.when)
    page = " ".join(str(paper).split())
    for text in (
        "14 published numbers, measured again: 13 CONFIRMED, 1 REFUTED, 0 OPEN",
        "2 curves and tables, each measured as a whole: 1 CONFIRMED, 1 REFUTED, 0 OPEN",
        "Not here: 2 other curves or tables of this paper, which do not agree with ScaLERQEC so far.",
        "we chose after a look at its numbers: the notes of the script below say what",
        "The paper does not say what the errors of 1 of the 2 curves and tables are. We say below what",
        "The errors in the paper: - A curve: 95 % intervals. - A table: one standard deviation, ASSUMED. With this, all have",
        "20 failures. Here they are intervals of 95 %. 1 of 15 numbers was read from a drawing",
        " 1234.56789, Table II, errors assumed ScaLERQEC ",
        "For 1 of 15 numbers no error is known: only ours is counted.",
        "- A curve: Fig. 5, read from the drawing. The shots are in the text",
        "A curve: An older decoder.",
        "the coins are fair.",
        f"python reproductions/run.py {NAME} --again",
    ):
        assert text in page


def test_a_row_says_what_was_run(study):
    data = Paper(study, code=codes.surface_code).to_dict()
    first, last = data["groups"][0], data["groups"][-1]
    facts = dict(first["facts"])
    assert facts["Published in"] == "Fig. 5, read from the drawing. The shots are in the text"
    assert facts["The circuit"] == "A memory of the surface code."
    assert facts["Its errors"] == "95 % intervals."
    assert facts["A difference"] == "An older decoder." and last["facts"][1:] == [
        ["Published in", "Table II"],
        ["Its errors", "one standard deviation, ASSUMED. With this, all have 20 failures."],
        ["How it is written", WRITTEN["python"]],
    ]
    assert {*data["assumed"]} == {"A table"}
    assert last["head"] == "threshold(code)"  # and not how long it is measured
    assert data["rows"][0]["at"] == {"basis": "Z", "d": 3, "p": 0.1}
    assert [x["cases"][0]["picture"] for x in data["rows"][:6]] == [0, 0, 0, 1, 1, 1]
    assert data["rows"][-1]["cases"][0]["picture"] is None  # nobody says which d it has
    assert data["sources"]["A table"] == "Table II" and data["together"][-1].startswith(
        "A curve: An"
    )


def test_old_results_have_no_date(study, folder):
    file = folder / "results" / f"{NAME}.jsonl"
    lines = [json.loads(x) for x in file.read_text(encoding="utf-8").splitlines()]
    assert {line["versions"]["scalerqec"] for line in lines} == {scalerqec.__version__}
    for line in lines[:-1]:
        del line["when"], line["seed"]
    file.write_text("\n".join(map(json.dumps, lines)), encoding="utf-8")
    paper = Paper(study)
    assert paper.rows[0].cases[0].when.startswith("2026-12-26 or before, ScaLERQEC")
    assert re.match(r"Measured 2026-12-26 or before to 20\d\d-\d\d-\d\d, ScaLERQEC", paper.measured)


def test_a_study_says_what_was_chosen(folder):
    """Its choices, its differences and its errors are on the page and in the documentation, without a `Paper` of its own."""
    ways = [
        Choice("The coins are round.", "They could be square."),
        Choice("They are thrown twice.", "We have no numbers for another way.", None),
    ]
    more = dict(differs="Two of them are bent.", errors="Nobody knows.", notes="They are old.")
    some = [(Item("A table", measure=threshold), TABLE[:1], "Text", near(TABLE[:1]))]
    study = study_of(folder, some, choices=ways, **more)
    text = " ".join(str(Paper(study)).split())
    for part in (
        "The paper leaves 2 things open. The words hold for our choices. For 1 of them, nobody wrote down",
        "The paper leaves this open: - The coins are round. They could be square.",
        "before or after a look at its numbers: - They are thrown twice. We have no numbers for",
        "Two of them are bent.",
        "Nobody knows.",
        "They are old.",
    ):
        assert part in text
    assert study.said.startswith("The paper leaves this open: The coins are round. They could be")
    assert study.said.endswith("Two of them are bent. Nobody knows. They are old.")
    assert [*Paper(study).alerts] == []  # nobody looked, and the errors are those of the paper
    # what stands before the end of the line is always seen, and the rest behind a question mark
    longer = dataclasses.replace(study, differs="Two of them are bent.\nThey were new.")
    assert Paper(longer).to_dict()["differs"] == longer.differs
    assert "Two of them are bent. They were new." in longer.said
    assert [x["looked"] for x in Paper(study).to_dict()["choices"]] == [False, None]
    after = study_of(folder, some, "2401.00001", choices=[ways[0]._replace(looked=True)])
    both = str(papers.Papers([Paper(study), Paper(after)]))
    assert "For 1 more, nobody wrote down when it was chosen." in " ".join(both.split())
    assert [*Paper(after).alerts] == ["A choice was made after a look at these numbers."]


def test_whole_numbers_and_lists():
    """A distance that is the same is no average with an error, and the list in the text of a script stays one."""
    paper = Paper(run.load("2407.18490"))
    assert "Distance: CONFIRMED, 4 numbers. All are equal to ours.\n" in str(paper)
    assert re.search(r"code = \[\[117,9,4\]\] +4 +0?= 4 +CONFIRMED", str(paper))
    assert all(x.equal for x in paper.averages) and "chance" not in str(paper).split("Measured")[0]
    text = str(Paper(run.load("2403.18901")))
    assert (
        "decoding (OSD-CS):\n- all rounds at once: 1000 iterations, factor 1, order 10;\n- windows"
        in text
    )


def test_statements_about_codes_are_counted_apart():
    """A distance is no error rate."""
    found = {
        "reproduced": 0,
        "codes": 8,
        "both": 0,
        "one": 0,
        "least": 0,
        "outside": 0,
        "bare": 4,
        "closed": {},
    }
    found |= {"what": "k and the distance of the four codes", "says": "", "waits": ""}
    assert told(found, 12).startswith(
        "Reproduced by a proof: 0 of 12 numbers, and 8 statements about codes: k and the distance of the four codes. 4 of the 12"
    )


def test_an_open_number_that_is_a_whole_table(folder):
    """The word for the table asks for less, and the page says so: else both words would seem to contradict each other."""
    found = [(0.1, 0.0985, 0.1015)]
    some = [(Item(name, measure=threshold), TABLE[:1], "Text", found) for name in ("A", "B", "C")]
    for n, said in (
        (1, "This is the only one of its curve or table, which is CONFIRMED as a whole: there, it"),
        (3, "3 of these numbers are the only ones of their curves or tables, which are CONFIRMED"),
    ):
        paper = Paper(study_of(folder, some[:n]))
        assert {x.outcome.word for x in paper.rows} == {OPEN}
        assert [x.word for x in paper.averages] == [CONFIRMED] * n
        (text,) = paper.limits
        assert said in text and "tell more" not in text
        (folder / "results" / f"{NAME}.jsonl").unlink()
    curve = [
        (Item("A curve", build=memory), CURVE, "Fig. 1", near(CURVE, error=0.02)),
        some[0],
    ]
    (text,) = Paper(study_of(folder, curve)).limits
    assert "One of these numbers is the only one of its curve or table" in text
    assert text.endswith("All numbers of a curve together tell more.")


def test_tests_stand_instead_of_some_items(study):
    """The others keep the results of run.py, with the words that they have without a test."""
    text = (
        "test M (p : Real) |= P[fail] = 0.1 +- 1% for p = 0.1 by paper [1234.56789, Table II], "
        "P[fail] = 0.2 +- 1% for p = 0.2 by paper [1234.56789, Fig. 7] := coin(p) | own noise"
    )

    def coin(p):
        return stim.Circuit(f"R 0\nX_ERROR({p}) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")

    alone, tested = Paper(study), test(text, coin=coin)
    for case, x in zip(tested.cases, (0.1, 0.2)):
        case.found = {"ℙ[fail]": Share(x, 0.999 * x, 1.001 * x)}
        case.when = "2027-01-02 10:00, ScaLERQEC 1.5.0"
    paper = Paper(study, tests=[tested], instead_of=["A table"])
    assert [x.what for x in paper.rows] == [
        "ℙ[fail], Table II",
        "ℙ[fail], Fig. 7",
        *["A curve"] * 12,
    ]
    assert [x.outcome for x in paper.rows[2:]] == [x.outcome for x in alone.rows[:12]]
    assert (
        paper.wholes
        == "3 curves and tables, each measured as a whole: 3 CONFIRMED, 0 REFUTED, 0 OPEN"
    )
    assert paper.counts == "14 published numbers, measured again: 14 CONFIRMED, 0 REFUTED, 0 OPEN"
    assert paper.dates["ℙ[fail], Fig. 7"] == "Measured 2027-01-02, ScaLERQEC 1.5.0"
    assert paper.dates["A curve"] == alone.measured and not alone.dates
    page = " ".join(str(paper).split())
    for part in (
        f"{alone.measured}. ",
        "- A curve: Fig. 5, read from the drawing.",
        "Not here: 2 other curves or tables",
        "all intervals of a test, and all of the other numbers, contain the truth",
        f"To measure the numbers without a test again: python reproductions/run.py {NAME} --again",
        f'--program "{tested.name}',
        "the coins are fair.",
    ):
        assert part in page
    assert "- A table: Table II" not in page and paper.to_dict()["dates"] == paper.dates
    with pytest.raises(
        ValueError, match="the study has no item 'A tabel', only A curve and A table"
    ):
        Paper(study, tests=[tested], instead_of=["A tabel"])
    with pytest.raises(ValueError, match="'A table' is to be replaced, but there are no tests"):
        Paper(study, instead_of=["A table"])


def test_a_paper_that_never_saw_a_failure(folder):
    item = Item("Rare", build=memory)
    for ours, word in (((1e-4, 0.9e-4, 1.1e-4), CONFIRMED), ((0.1, 0.09, 0.11), REFUTED)):
        (row,) = Paper(study_of(folder, [(item, NEVER, "Text", [ours])])).rows
        assert row.outcome.word == word and row.published == "≤ 0.0076"
        assert row.claim.source == "1234.56789, Text" and not [*row.pairs]
        assert row.name == "d = 3, p = 0.001"
        (folder / "results" / f"{NAME}.jsonl").unlink()


def kept(d, p, shots=100, seed=0, **_):
    return Ours(0.5, 0.4, 0.6)


@pytest.mark.parametrize(
    "item, head, title",
    [
        (Item("A", build=memory), "memory(d, p, basis)  |  ScaLERQEC chooses the decoder", ""),
        (
            Item("A", build=lambda d, p: memory(d, p, "X"), decoder=Decoder),
            "memory(d, p, 'X')  |  Decoder",
            "The one of the paper.",
        ),
        (
            Item(
                "A",
                build=functools.partial(memory, 3),
                decoder=Decoder(),
                options={"method": "splitting"},
            ),
            "memory(3, p, basis)  |  Decoder  |  method = splitting",
            "The one of the paper.",
        ),
        (Item("A", measure=kept), "kept(d, p)", ""),
    ],
)
def test_every_kind_of_program_has_a_text(item, head, title):
    """What only says how precisely it is measured is left out."""
    assert items._program(item) == head
    study = Study(NAME, "Coins", "A. Nobody", "Journal of Examples", [item])
    facts = dict(items._facts(study, item, dict(source="Text", **KNOWN)))
    assert facts.get("The decoder", "") == title


def test_the_paper_must_say_what_its_errors_are_or_we_do(folder):
    """`errors` and `said` for every item, and what speaks for it if it is assumed."""
    item = Item("A table", measure=threshold)
    for more, missing in (
        (("95 % intervals",), "A table: said missing"),
        (("95 % intervals", False), "A table: say in 'about' what speaks for the errors"),
    ):
        study = study_of(folder, [(item, TABLE[:1], "Text", [None], *KNOWN.values())])
        file = folder / "published" / f"{NAME}.json"
        data = json.loads(file.read_text(encoding="utf-8"))
        for key in KEYS:
            data["items"][0].pop(key, None)
        data["items"][0] |= dict(zip(KEYS, more))
        file.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match=missing):
            study.published()


def test_many_curves_with_the_same_errors_have_one_line(folder):
    curves = [(Item(f"Curve {i}", measure=threshold), TABLE[:1], "Text", [None]) for i in range(6)]
    exact = (Item("Sizes", measure=threshold), TABLE[1:2], "Table V", [None], "none", True)
    said = items.errors(study_of(folder, [*curves, exact]))
    assert said == [
        "The errors in the paper:",
        "- Curve 0, and 5 others: 95 % intervals.",
        "- Sizes: none.",
        "Here they are intervals of 95 %.",
    ]
    page = str(Paper(study_of(folder, [*curves, exact])))
    assert "from:\n- Curve 0, and 5 others: Text\n- Sizes: Table V\n" in page


def test_the_source_of_a_script():
    """What a script needs from its own file is shown, also for a function without a name."""
    study = run.load("1308.6270")
    text = items._source(study.items[2])
    assert text.endswith('build=lambda r, p: noisy_syndromes(r, "paths", p, rows_around(r, p)),')
    assert "def noisy_syndromes(" in text and "def lattice(" in text and "import stim" in text
    assert "def perfect_syndromes(" not in text and text.count("def per_repetition(") == 1
    assert items._source(Item("A", build=codes.surface_code)) == ""  # the library has its own pages
    run.load("2312.04522")
    text = _sources(sys.modules["s2312_04522"].paper.tests[0])
    program, noise = text.split("\n\n\n")
    assert program.startswith("def SurfaceRoundCZ (d : ℕ, q : Surface(d))")
    assert noise.startswith("noise SI1000M (p : ℝ)") and "measure ↦ flip_result(5·p)" in noise


def found(p, rel_err, seconds, workers, seed):
    return Ours(p, 0.9 * p, 1.1 * p, "a formula")


def test_the_points_are_measured_and_kept(folder, monkeypatch, capsys):
    """What `run.py` does: it measures what has no result, compares, and writes the table."""
    points = [dict(d=3, p=p, value=v) for p, v in ((0.02, 0.0022), (0.03, 0.0066))]
    circuit = Item("A circuit", build=noisy, decoder="pymatching", convert=per_round)
    formula = Item("A formula", measure=found, agrees=False)
    study = study_of(
        folder,
        [
            (circuit, points, "Fig. 1", [None, None]),
            (formula, [dict(p=0.2, value=0.1)], "Text", [None]),
        ],
    )
    monkeypatch.setattr(run, "studies", lambda: {NAME: folder})
    monkeypatch.setattr(run, "load", lambda _: study)
    monkeypatch.setattr("report.DOCUMENT", folder / "table.md")

    def says(*words):
        monkeypatch.setattr(sys, "argv", ["run.py", *words])
        run.main()
        return capsys.readouterr().out

    first = says(NAME, "--item", "0", "--rel-err", "0.1", "--seconds", "5", "--workers", "1")
    assert "A circuit" in first and "2 of 2 points" in first and "A formula" not in first
    kept = run.results_of(study).read_text(encoding="utf-8")
    assert kept.count("\n") == 2 and '"scalerqec": ' in kept and '"circuits": ' in kept
    assert first == says(NAME, "--item", "0")  # nothing is measured twice
    assert "measured, does not agree: 1 of 1 points, ours / published = 2.000" in says(NAME)
    assert run.results_of(study).read_text(encoding="utf-8").startswith(kept)
    before = len(run.results_of(study).read_text(encoding="utf-8"))
    says(NAME, "--show")
    assert len(run.results_of(study).read_text(encoding="utf-8")) == before
    assert f"{NAME}         Coins (A. Nobody): " in says()
    assert "table.md: 1 papers" in says("--report")
    table = (folder / "table.md").read_text(encoding="utf-8")
    assert "| | A circuit | 2 |" in table and "| | A formula |" not in table


def test_an_item_must_be_published(folder):
    study = study_of(folder, [(Item("A table", measure=threshold), TABLE[:1], "Text", [None])])
    study.items.append(Item("Another one", measure=threshold))
    with pytest.raises(
        ValueError, match="has no published item 'Another one', only \\['A table'\\]"
    ):
        study.published()


def needs_more(d):
    raise ImportError("a package that is not here")


def test_a_paper_has_a_picture(folder):
    """That of its first circuit in which qubits check others, at its smallest distance; not that of a noise layer, of an
    error model, or of a circuit that cannot be built here.
    """
    here = [dict(d=d, value=0.1) for d in (5, 3)]
    flips = "X_ERROR(0.1) 0 1\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]"
    ways = [
        ("A number", dict(measure=threshold)),
        ("Another package", dict(build=needs_more)),
        ("A model", dict(build=lambda d: stim.DetectorErrorModel("error(0.1) L0"))),
        ("One layer", dict(build=lambda d: stim.Circuit(flips))),
        ("Too large", dict(build=lambda d: codes.surface_code(5 * d).memory(1))),
    ]
    some = [(Item(name, **way), here, "Text", [None, None]) for name, way in ways]
    assert Paper(study_of(folder, some)).picture is None
    circuit = Item("A circuit", build=lambda d: codes.surface_code(d).memory(1))
    picture = Paper(study_of(folder, [*some, (circuit, here, "Text", [None, None])])).picture
    assert picture["title"] == "A circuit: a circuit for d = 3"
    assert len(picture["qubits"]) == 17 and len(picture["links"]) == 24
    ours = dict(drawn=("A smaller one", lambda: codes.surface_code(2)))
    picture = Paper(study_of(folder, [(circuit, here, "Text", [None, None])], **ours)).picture
    assert picture["title"] == "A smaller one" and len(picture["qubits"]) == 7


def test_an_error_with_two_sides_becomes_an_interval():
    text = claimed(dict(value=3e-5, failures=3, shots=100_000))
    (claim,) = read_claims(f"P[fail] = {text} by paper [A]")
    assert isinstance(claim.error, Interval)
    assert text == "3e-5 (0.6187e-5 to 8.767e-5)" and claimed(dict(value=25)) == "25"


@pytest.fixture
def many(study, folder):
    never = study_of(
        folder, [(Item("Rare", build=memory), NEVER, "Text", near(NEVER))], "quant-ph.1"
    )
    tested = Study("2401.00001", "Tests", "B. Nobody", "J", [])
    text = "test M |= P[fail] = 0.01 +- 1% by paper [A] := memory(surface_code(3), 3) | SD6(1/100) | pymatching"
    return papers.Papers([Paper(study), Paper(never), Paper(tested, [test(text)])])


def test_the_page_of_all_papers(many):
    page = " ".join(str(many).split())
    assert (
        "3 papers. 2 curves and tables, each measured as a whole: 1 CONFIRMED, 1 REFUTED, 0 OPEN."
        in page
    )
    assert "Not here: 2 other curves and tables of 1 of these papers do not agree" in page
    assert "1 of the 3 papers leave something open" in page
    assert (
        f"{NAME} Coins. A. Nobody, Journal of Examples 14 numbers: 13 CONFIRMED, 1 REFUTED, 0 OPEN"
        in page
    )
    data = json.loads(many.to_json())
    assert [x["others"] for x in data["papers"]] == [2, 0, 0] and data["others"] == 2
    assert data["papers"][0]["words"] == {CONFIRMED: 13, REFUTED: 1}
    assert "further papers" not in page
    assert [*data["alerts"]] == [
        "3 curves and tables do not agree: 1 is shown here, 2 are only counted.",
        "For 1 of the 3 papers, a choice was made after a look at the numbers.",
        "1 of the 3 papers does not say what its errors are: we assumed it.",
    ]
    assert [*many.papers[0].alerts] == [
        "2 other curves or tables of this paper do not agree, and are not here.",
        "A choice was made after a look at these numbers.",
        "The paper does not say what its errors are: we assumed it.",
    ]
    # with all papers, those count that have no page, and the sum is what the report says
    every = papers.Papers(many.papers, all=True)
    assert every.others == 2 and every.further == (papers.OPEN - 2, papers.OPEN_PAPERS - 1)
    assert (
        f"{papers.OPEN_PAPERS - 1} further papers have no page, because nothing of them agrees so far, in {papers.OPEN - 2} "
        "comparisons. With the 2 above and 1 that is here as REFUTED, these are "
        f"{papers.OPEN + 1} comparisons from {papers.OPEN_PAPERS} papers that do not agree"
    ) in " ".join(every.limits)
    assert "This is so for 1 of the 3 papers." in page


def test_the_counts_of_the_real_papers():
    """All that does not agree is told: beside a paper, among its claims, or as a paper without a page."""
    every = papers.opened([])
    comparisons, others = every.further
    assert every.others + comparisons == papers.OPEN
    assert sum(x.study.others > 0 for x in every.papers) + others == papers.OPEN_PAPERS
    # the report and the README count the same numbers as the pages, also those that do not agree
    numbers, count = sum(len(x.rows) for x in every.papers), len(every.papers)
    folder = Path(papers.__file__).parent.parent
    report = (folder / "docs/reproductions.md").read_text(encoding="utf-8")
    assert f"{numbers:,} published numbers from {count} papers" in report
    readme = (folder / "README.md").read_text(encoding="utf-8")
    assert f"[{numbers:,} numbers from {count} papers]" in readme


def test_every_paper_has_its_file(many, tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    index = many.pages(tmp_path / "new" / "pages")
    links = {x["page"] for x in many.to_dict()["papers"]}
    assert {x.name for x in index.parent.iterdir()} == {"index.html", *links}
    assert many.show().name == "index.html" and opened


@needs_a_browser
@pytest.mark.parametrize("width", [1280, 390])
def test_the_pages_work(many, width, tmp_path):
    for one in (many, many.papers[0], many.papers[1]):
        page = seen(one, width, tmp_path)
        assert "data-crash" not in page.split("<main")[0]
        assert re.findall(r'data-result="([^"]*)"', page) == [f"fine at {width}"]


@needs_a_browser
def test_the_papers_can_be_searched(many, tmp_path):
    find = """
  const input = document.querySelector("input[type=search]");
  input.value = "coins a curve"; input.dispatchEvent(new Event("input"));
  document.querySelectorAll("script").forEach((x) => x.remove());"""
    page = seen(many, 1280, tmp_path, SEND % find)
    assert re.findall(r'<a href="([^"]*)" class="paper"', page) == [f"{NAME}.html#all"]
    assert ">not here: 2<" in page and "1 of 2 agree" in page


def test_the_command(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, "argv", ["papers.py", "1308.6270"])
    papers.main()
    assert "56 numbers: " in capsys.readouterr().out
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    monkeypatch.setattr(sys, "argv", ["papers.py", "2109.14609", "--show", "--save", str(tmp_path)])
    papers.main()
    assert (tmp_path / "2109.14609.html").exists() and len(opened) == 1
    monkeypatch.setattr(sys, "argv", ["papers.py", "2109.14608"])
    with pytest.raises(SystemExit, match="There is no paper 2109.14608 here. The papers are "):
        papers.main()


@pytest.mark.parametrize("paper", run.studies())
def test_every_study_has_a_page(paper):
    """No number is lost, and no word contradicts what compare.py says about the whole curve."""
    study = run.load(paper)
    one = Paper(study)
    assert len(one.rows) == sum(len(run.verdict(study, item)[1]) for item in study.items)
    words = [x.word for x in one.averages]
    differ = [run.verdict(study, item)[0].text for item in study.items if not item.agrees]
    assert words.count(OPEN) == differ.count(compare.WEAK)  # too few failures to say more
    assert words.count(REFUTED) == len(differ) - differ.count(compare.WEAK)
    assert set(words) <= {CONFIRMED, REFUTED, OPEN}
    if REFUTED in words:
        assert one.differs  # what is known about the reason
    else:
        assert {x.outcome.word for x in one.rows} <= {CONFIRMED, OPEN}
    for group in {id(row.group): row.group for row in one.rows}.values():
        assert group.facts() and len(group.source()) > 50 and "object at 0x" not in group.head
    # what everybody reads is short, and the rest is one click away
    assert all(len(text) < 90 for text in one.alerts) and len([*one.alerts]) < 5
    assert len(one.differs.split("\n")[0]) < 270
    # "Specified" on the page of all papers, and the table of its programs with their proofs
    whole = getattr(sys.modules[script_of(paper).stem], "paper", one)  # with its tests
    assert bool(one.programs) == any(row.group.written == "program" for row in whole.rows)
    assert len({x["program"] + x["spec"] for x in one.programs}) == len(one.programs)
    assert one.to_json()


def test_the_count_is_the_same_everywhere():
    """The README and the change log say how many numbers are reproduced by a proof, as the page does."""
    here = Path(__file__).parents[1]
    texts = {x: (here / x).read_text(encoding="utf-8") for x in ("README.md", "CHANGELOG.md")}
    page = (here / "docs" / "reproductions.md").read_text(encoding="utf-8")
    count = re.search(r"## Reproduced by a proof: (\d+) of [\d,]+, and (\d+) statements", page)
    assert count
    assert f"so far {count[1]} numbers from" in texts["README.md"]
    assert f"{count[1]} numbers from" in texts["CHANGELOG.md"]
    assert f"and {count[2]} statements about codes" in texts["CHANGELOG.md"]
