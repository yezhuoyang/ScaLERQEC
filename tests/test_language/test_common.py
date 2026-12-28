"""What all languages have in common: signs, places, colors, and asking Lean."""

import html
import io
import json
import re
import subprocess
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from scalerqec.language import ASCII, Expressions, LanguageError, Library, Text, hoare, shown
from scalerqec.language.checked import Checked, brief
from scalerqec.language.expressions import Number
from scalerqec.language.hoare import RULES, TABLE
from scalerqec.language.lean import FROM_OUTSIDE, Installation, fingerprint
from scalerqec.language.reader import Reader, Signs
from scalerqec.language.shown import (
    PALETTE,
    PAPER,
    Shown,
    ansi,
    page,
    pieces,
    spans,
    with_comment,
)
from scalerqec.language.source import __file__ as SOURCE
from scalerqec.language.source import here

# Reading


class Real(Expressions):
    points = True


@pytest.mark.parametrize(
    "text", ["p ≤ 1/5", "0.001·p + 2", "each ≤ 5·p", "a ≥ b", "assume d ≥ 12", "total", "0.50"]
)
def test_promises_are_printed_as_they_are_read(text):
    read = Real(text).promise()
    assert Real(str(read)).promise() == read and read.assumed == text.startswith("assume")
    assert str(read) == text.replace("0.50", "0.5")


@pytest.mark.parametrize(
    "text", ["0.5", "0.05", "0.001", "12.25", "1.0625", "(−0.05)", "0.000000000000000000000001"]
)
def test_a_number_with_a_point_has_all_its_digits(text):
    """Without the format of a fraction, which Python 3.10 and 3.11 do not have: see tests/conftest.py."""
    assert str(Number(Fraction(text.strip("()").replace("−", "-")))) == text
    with pytest.raises(TypeError, match="unsupported format string"):
        f"{Fraction(1, 8):.3f}"


@pytest.mark.parametrize(
    "ascii, text",
    [
        ("4*10^-5", "4·10⁻⁵"),
        ("10^(-n) + 1", "10^(−n) + 1"),
        ("x^-1.5", "x^(−1.5)"),
        ("(-2)^-1", "(−2)⁻¹"),
    ],
)
def test_negative_exponents(ascii, text):
    read = Real(ascii).expression()
    assert str(read) == text and Real(text).expression() == read


def test_numbers_that_python_prints():
    assert Real(f"{2**-10 / 1e3:.30f}").expression().value > 0
    with pytest.raises(LanguageError, match="this number is too large"):
        Real("1" * 19).expression()


def test_numbers_with_a_point_only_where_they_can_be():
    with pytest.raises(LanguageError, match="line 1, column 5: only whole numbers"):
        Expressions("p + 0.5").expression()


def test_colors_are_no_part_of_a_text():
    text = "def A (a : 𝒬) : 𝒬 ⊨ X(a) ↦ Z̄(a) ≔ Y(a)"
    assert ansi(pieces(text)) != text
    colored, plain = Real(ansi(pieces(text))), Real(text)
    assert colored.all == plain.all and all(ASCII.get(t.text, t.text) == t.text for t in plain.all)


class Small(Reader):
    signs = Signs(
        re.compile(r"(?P<space>\s+)|(?P<word>[a-z]+)|(?P<number>\d+)|(?P<sign><=|[<≤])"),
        {"<=": "≤"},
        ("stop",),
    )


def test_a_language_can_have_its_own_signs():
    """In DecoderIR, ``<`` compares two numbers, and ``assume`` can be a name."""
    text = "a < 2 <= stop assume"
    assert [(t.kind, t.text) for t in Small(text).all[:-1]] == [
        *(("word", "a"), ("sign", "<"), ("number", "2"), ("sign", "≤")),
        *(("sign", "stop"), ("word", "assume")),
    ]
    common = [(t.kind, t.text) for t in Reader(text).all]
    assert ("sign", "⟨") in common and ("sign", "assume") in common and ("word", "stop") in common
    with pytest.raises(LanguageError, match="line 1, column 3: '⟨' is not a sign of this language"):
        Small("a ⟨")


def test_a_place_in_python():
    place, again = here(), here()
    assert str(LanguageError("no", place)) == f"test_common.py, line {place.line}: no"
    assert again == (place.line, 0) and here().line == place.line + 2


# Colors


def test_nothing_is_lost_by_colors():
    text = "✓ yes\nif m XZIY(a) { X̄[1]·Ȳ } ─── by H-meas  -- note\n-- ✗ no <b> & m[0](x)"
    for prose in (False, True):
        parts = list(pieces(text, ["m"], prose=prose))
        assert "".join(t for _, t in parts) == text
        assert re.sub("\x1b\\[[0-9;]*m", "", ansi(parts)) == text
        assert html.unescape(re.sub(r"<[^<>]+>", "", spans(parts))) == text
    kinds = {t: k for k, t in pieces(text, ["m"])}
    assert [kinds[t] for t in ("X", "Z", "Y", "I", "X̄", "Ȳ")] == ["X", "Z", "Y", "", "X", "Y"]
    assert kinds["✓ yes"] == "good" and kinds["by"] == "keyword" and kinds["H-meas"] == "rule"
    assert kinds["m"] == "result" and kinds["-- note"] == "note"
    assert ("keyword", "if") not in pieces(text, prose=True)


def test_the_reason_of_a_line_has_only_words():
    text = "for e if x   by H-for, with I1 for all\nfor e   by hand"
    words = [t for kind, t in pieces(text) if kind == "keyword"]
    assert words == ["for", "if", "by", "for", "by"]
    assert [t for kind, t in pieces(text, program=False) if kind == "keyword"] == ["by", "by"]


def test_words_about_numbers_have_colors_too():
    for word, kind in {"CONFIRMED": "good", "REFUTED": "bad", "OPEN": "note"}.items():
        assert (kind, word) in pieces(f"p   {word}: 1", prose=True)
        assert (kind, word) not in pieces(f"p {word}S", prose=True)


def test_colors_only_for_people(monkeypatch):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    text = Text("if X(a)")
    for name in ("NO_COLOR", "FORCE_COLOR", "TERM"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(shown, "_console", lambda: True)
    monkeypatch.setattr("sys.stdout", io.StringIO())
    assert str(text) == repr(text) == "if X(a)"
    monkeypatch.setattr("sys.stdout", Terminal())
    assert "\x1b[" in str(text) and "\x1b[" in repr(text)
    # as a string it is plain: in files, in other texts, and when it is compared
    assert text == text.text == f"{text}" == "".join([text]) == "if X(a)"
    monkeypatch.setenv("NO_COLOR", "1")
    assert str(text) == "if X(a)"
    monkeypatch.delenv("NO_COLOR")
    monkeypatch.setenv("TERM", "dumb")
    assert str(text) == "if X(a)"
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert "\x1b[" in str(text)


class Long(Shown):
    """Something with the whole interface of `Written`."""

    spec, text = Text("def A ⊨ X(a) ↦ X(a)"), "def A ⊨ X(a) ↦ X(a) ≔\n  skip"
    brief = property(brief)

    def __init__(self, proof):
        self.proof = proof


def test_the_text_is_printed_and_the_name_shows_what_is_important(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    long = Long(SimpleNamespace(status="✓ proved"))
    assert str(long) == f"{long}" == long.text
    first, status, more = repr(long).split("\n")
    assert (first, status) == (long.spec, "✓ proved") and more.startswith("-- print(")
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.delenv("NO_COLOR")
    assert "✓ proved" in repr(long) and "\x1b[" in repr(long) and "\x1b[" in str(long)
    seen = long._repr_html_()
    assert "✓ proved" in seen and "skip" not in seen
    assert with_comment("a", "b\nc") == "a\n-- b\n-- c"


def luminance(color):
    parts = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    parts = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in parts]
    return sum(w * c for w, c in zip((0.2126, 0.7152, 0.0722), parts))


def contrast(one, other):
    low, high = sorted(map(luminance, (one, other)))
    return (high + 0.05) / (low + 0.05)


def test_every_color_can_be_read():
    steps = (0, 95, 135, 175, 215, 255)
    for light, dark, terminal in PALETTE.values():
        assert contrast(light, PAPER[0]) > 4.9 and contrast(dark, PAPER[1]) > 4.9
        number = int(terminal.split(";")[-1])
        rgb = [steps[(number - 16) // k % 6] for k in (36, 6, 1)]
        rgb = [8 + 10 * (number - 232)] * 3 if number >= 232 else rgb
        color = "#{:02x}{:02x}{:02x}".format(*rgb)
        assert min(contrast(color, "#ffffff"), contrast(color, "#000000")) > 3.7
    made = page("<pre>x</pre>")
    assert made.count("--X:") == 2 and PAPER[1] in made


# Lean


@pytest.fixture
def library(monkeypatch, tmp_path):
    """A library with two files, and its folder. Lean itself is not started."""
    monkeypatch.setenv("SCALERQEC_LEAN", str(tmp_path / "project"))
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "proofs"))
    monkeypatch.setattr("shutil.which", lambda name: name)
    (tmp_path / "project/Rules").mkdir(parents=True)
    (tmp_path / "project/lean-toolchain").write_text("leanprover/lean4:v4.29.1")
    built = tmp_path / "project/.lake/build/lib/lean/Rules"
    built.mkdir(parents=True)
    for name in "AB":
        (tmp_path / f"project/Rules/{name}.lean").write_text(f"-- {name}\n")
        (built / f"{name}.olean").write_text("")
    packages = [{"name": "mathlib", "rev": "1"}, {"name": "core", "type": "path"}]
    (tmp_path / "project/lake-manifest.json").write_text(json.dumps({"packages": packages}))
    (tmp_path / "records.json").write_text('{"proved": {}}')
    return Library("Rules", ("A", "B"), tmp_path / "records.json")


def says(monkeypatch, text, code=0):
    asked = []

    def run(self, file, outside=False):
        asked.append(file)
        return subprocess.CompletedProcess([], code, text, "")

    monkeypatch.setattr(Installation, "run", run)
    return asked


class Claim(Checked):
    theorems, gap, lean = 1, "", Text("theorem")

    def __init__(self, library):
        self.library = library


GOOD = "'a' depends on axioms: [propext]\n"
CANNOT = [
    r"Proof.lean:1:0: error: object file 'C:\Users\me\x y\Text.olean' of module R.Text does not exist",
    "Proof.lean:7:0: error: (deterministic) timeout at `whnf`, maximum number of heartbeats",
    "Proof.lean:7:0: error: maximum recursion depth has been reached",
    "/home/me/lean/bin/lean: out of memory",
    "Proof.lean:7:0: error: Tactic `decide` failed for proposition\n  f 3 = true\nbecause its `Decidable` instance",
    "",
]


@pytest.mark.parametrize("text", CANNOT)
def test_a_lean_that_cannot_run_refuses_nothing(library, monkeypatch, text):
    asked = says(monkeypatch, text, 1)
    claim = Claim(library)
    assert claim.status.startswith("✗ NOT PROVED: Lean could not check the proof: ")
    assert "refuse" not in claim.status and "me" not in re.findall(r"\w+", claim.status)
    assert len(asked) == 1  # one try for one object
    assert not list((asked[0].parent).glob("answer.json"))  # and nothing is kept
    says(monkeypatch, GOOD)
    assert Claim(library).status == "✓ proved, checked by Lean 4.29.1"
    assert claim.check().startswith("✓")


def test_a_review_says_what_the_status_says(library, monkeypatch):
    """Also if there are promises without a proof: then the others are still proved."""
    says(monkeypatch, "Proof.lean:9:2: error: decide failed", 1)
    refused = Claim(library)
    assert refused.known.startswith("NOT PROVED: Lean refuses the proof")
    assert refused.known in refused.status
    says(monkeypatch, GOOD)
    proved = Claim(library)
    assert proved.known == "proved" and proved.status.startswith("✓ proved")
    monkeypatch.setattr(Claim, "gap", "nobody has a proof of `lightest`")
    assert proved.known == "proved" and proved.missing == Claim.gap
    assert Claim(library).status == f"✗ NOT PROVED: {Claim.gap}"


def test_a_refusal_is_one_and_is_not_kept(library, monkeypatch):
    says(monkeypatch, "Proof.lean:9:2: error: decide failed\nProof.lean:9:9: error: timeout", 1)
    assert Claim(library).status.startswith("✗ NOT PROVED: Lean refuses the proof: Proof.lean:9:2")
    # an older version has kept refusals: they do not count
    lean = library.find()
    folder = lean.project.parent / "proofs" / fingerprint("theorem")
    record = asdict(library.ask("theorem", 1))
    del record["ran"]
    (folder / "answer.json").write_text(json.dumps(record))
    asked = says(monkeypatch, GOOD)
    assert Claim(library).status.startswith("✓") and asked
    asked.clear()
    assert Claim(library).status.startswith("✓") and not asked


@pytest.mark.parametrize(
    ("said", "code", "good", "why"),
    [
        ("accepted\n", 0, True, ""),
        ("refused: line 1: no\nline 2: no\n", 1, False, "Lean refuses the proof: line 1: no"),
        # what stands there without the word of the judge is no answer
        (GOOD, 0, False, "Lean could not check the proof"),
        ("accepted\n", 1, False, "Lean could not check the proof"),
        ("accepted\nand more\n", 0, False, "Lean could not check the proof"),
        ("", 1, False, "Lean could not check the proof"),
    ],
)
def test_a_text_with_a_part_from_outside(library, monkeypatch, said, code, good, why):
    monkeypatch.setattr(Claim, "lean", Text(f"theorem\n{FROM_OUTSIDE}\ntheorem"))
    says(monkeypatch, said, code)
    claim = Claim(library)
    assert claim.answer.good == good and why in claim.status
    assert claim.answer.ran == (good or said.startswith("refused"))


@pytest.mark.parametrize("missing", [["B"], ["A", "B"]])
def test_rules_that_are_not_compiled(library, monkeypatch, missing):
    asked = says(monkeypatch, GOOD)
    for name in missing:
        built = library.records.parent / "project/.lake/build/lib/lean/Rules"
        (built / f"{name}.olean").unlink()
    if len(missing) == 2:
        with pytest.raises(FileNotFoundError, match="not compiled there"):
            library.look()
        return
    status = Claim(library).status
    assert "compiled only in part" in status and "lake build Rules" in status
    assert not asked and library.find() is None
    # what is recorded still counts as recorded
    given = {"lean": "v4.29.1", "day": "2026-12-26"}
    library.records.write_text(json.dumps({"proved": {fingerprint("theorem"): "1"}, **given}))
    assert Claim(library).status.startswith("○ proof recorded")


def test_several_files_of_records(library, monkeypatch, tmp_path):
    """Such as one of the package and one of an example. A record counts the same in all of them."""
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    files = tmp_path / "package.json", tmp_path / "example.json"
    for file, lean, texts in zip(files, ("v1", "v2"), (["one", "both"], ["two", "both"])):
        proved = {fingerprint(text): f"rules of {lean}" for text in texts}
        file.write_text(json.dumps({"lean": lean, "day": "2026-12-27", "proved": proved}))
    alone = replace(library, records=files[0])
    more = replace(alone, more=files[1:])
    assert alone.ask("two", 1) is None and more.ask("none", 1) is None
    for text, lean in ("one", "v1"), ("two", "v2"), ("both", "v1"):
        answer = more.ask(text, 1)
        assert (answer.good, answer.here, answer.lean) == (True, False, lean)
        assert (answer.rules, answer.day) == (f"rules of {lean}", "2026-12-27")


def test_a_record_belongs_to_what_its_text_imports(library, monkeypatch):
    """A file, a package or Lean changes: is Lean asked again?"""
    project = library.find().project
    (project / "Rules/B.lean").write_text("import Mathlib.Order.Basic\nimport Rules.A\n")
    (project / "Rules/Other.lean").write_text("-- nobody imports this\n")
    asked = says(monkeypatch, GOOD)

    def is_asked(text):
        asked.clear()
        assert library.ask(text, 1).good
        return bool(asked)

    texts = {"nothing": "theorem", "A": "import Rules.A\n", "B": "import Rules.B\nimport Lean\n"}
    assert [is_asked(t) for t in texts.values()] == [True] * 3
    manifest = {"packages": [{"name": "mathlib", "rev": "2"}]}
    for file, new, old in [
        ("Rules/Other.lean", "-- changed", []),
        ("Rules/B.lean", "import Rules.A\n-- changed", ["B"]),
        ("Rules/A.lean", "-- changed", ["A", "B"]),
        ("lake-manifest.json", json.dumps(manifest), ["nothing", "A", "B"]),
        ("lean-toolchain", "leanprover/lean4:v4.30.0", ["nothing", "A", "B"]),
    ]:
        (project / file).write_text(new)
        assert [name for name, t in texts.items() if is_asked(t)] == old, file
        assert not any(map(is_asked, texts.values()))


@pytest.mark.parametrize("text", [GOOD + "'a' depends on axioms: [sorryAx]\n", "", GOOD + GOOD])
def test_what_does_not_count_as_a_proof(library, monkeypatch, text):
    says(monkeypatch, text)
    assert "Lean refuses" in Claim(library).status


# Rules


def test_every_rule_has_its_name_once():
    assert len(TABLE) == len(RULES) and all(name.startswith("H-") for name in TABLE)
    page = hoare.__doc__ + "".join(r.text for r in RULES)
    assert all(page.count(name) >= 2 for name in TABLE)
    shown = str(TABLE["H-seq"]).split("\n")
    assert shown[0] == "{ P } c { R }      { R } d { Q }" and shown[2] == "{ P } c ; d { Q }"
    assert shown[1].endswith("─ H-seq") and str(TABLE["H-skip"]).startswith("─")
    assert "It follows from the other rules" in TABLE["H-frame"].text


def test_the_line_of_the_user_is_found_however_the_folder_is_written():
    """Python 3.10 on Windows writes its folder as ``lib`` in one place and as ``Lib`` in another."""
    own = {"__package__": "scalerqec.logicalq", "here": here}
    exec(compile("def ask(): return here()", SOURCE.swapcase(), "exec"), own)
    assert own["ask"]().file == Path(__file__).name
