"""Several texts in one run of Lean: every text has its own answer, as if it were alone."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from scalerqec.language import build, lean
from scalerqec.language.checked import Checked, check_all
from scalerqec.language.lean import FROM_OUTSIDE, Installation, Library, fingerprint
from scalerqec.language.shown import Text

GOOD = "'a' depends on axioms: [propext]\n"
STANDS_FOR_LEAN = """
import json, sys
from pathlib import Path
files = sys.argv[1:]
together = files[0] == "--run"
files = files[2:] if together else files
with open(LOG, "a") as log:
    log.write(" ".join(Path(f).read_text().split()[-1] for f in files) + chr(10))
for file in files:
    word = Path(file).read_text().split()[-1]
    said, wrong = GOOD, False
    if word == "wrong":
        said, wrong = "Proof.lean:2:0: error: no\\n", True
    if word == "large" and together and len(files) > 1:
        said, wrong = "Proof.lean:2:0: error: (kernel) excessive memory consumption detected\\n", True
    if word == "sorry":
        said = "'a' depends on axioms: [sorryAx]\\n"
    if word == "breaks":
        print('{"file": "half of a li' if together else "", end="", flush=True)
        sys.exit(3)
    print(json.dumps({"file": file, "wrong": wrong, "said": said}) if together else said, flush=True)
    wrong and not together and sys.exit(1)
"""


@pytest.fixture
def library(monkeypatch, tmp_path) -> Library:
    """A small program stands for Lean. The last word of a text tells it what to say."""
    program, project = tmp_path / "lean.py", tmp_path / "project"
    program.write_text(f"LOG, GOOD = {str(tmp_path / 'log')!r}, {GOOD!r}\n{STANDS_FOR_LEAN}")
    project.mkdir()
    (project / "lean-toolchain").write_text("leanprover/lean4:v4.29.1")
    (project / "lake-manifest.json").write_text('{"packages": []}')
    (tmp_path / "records.json").write_text('{"proved": {}}')
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "proofs"))
    monkeypatch.setattr(
        Installation, "_command", lambda self, *words: ([sys.executable, str(program), *words], {})
    )
    found = Library("Rules", (), tmp_path / "records.json")
    monkeypatch.setattr(Library, "look", lambda self: Installation(project, self))
    return found


def runs(library: Library) -> list[str]:
    log = library.records.with_name("log")
    said = log.read_text().splitlines() if log.exists() else []
    log.write_text("")
    return said


def asked(library: Library, *words: str, again: bool = False) -> list[tuple[bool, bool]]:
    texts = [(f"import A\n-- {i} {word}", 1) for i, word in enumerate(words)]
    return [(a.good, a.ran) for a in library.ask_all(texts, again=again) if a]


YES, NO, UNKNOWN = (True, True), (False, True), (False, False)


def test_every_text_has_its_own_answer(library):
    assert asked(library, "good", "wrong", "sorry", "good") == [YES, NO, NO, YES]
    assert runs(library) == ["good wrong sorry good"]
    # what is proved is kept, and a refusal is not. One text needs no program that reads several
    assert asked(library, "good", "wrong", "sorry", "good") == [YES, NO, NO, YES]
    assert runs(library) == ["wrong sorry"]
    assert asked(library, "good", "wrong") == [YES, NO]
    assert runs(library) == ["wrong"]
    assert asked(library, "good", "good", again=True) == [YES, YES]
    assert runs(library) == ["good good"]


def test_lean_ends_in_the_middle(library):
    """What it has said before counts, the text that ends it has no answer, and the next ones are read."""
    assert asked(library, "good", "breaks", "good", "wrong") == [YES, UNKNOWN, YES, NO]
    assert runs(library) == ["good breaks good wrong", "breaks good wrong", "breaks", "good wrong"]
    assert asked(library, "breaks") == [UNKNOWN]


def test_a_text_that_needs_all_of_the_memory_is_read_alone(library):
    assert asked(library, "large", "good") == [YES, YES]
    assert runs(library) == ["large good", "large"]


def test_texts_with_other_imports_are_read_in_another_run(library):
    texts = [(f"import {name}\n-- {k} good", 1) for k, name in enumerate("ABAB")]
    same = library.ask_all([*texts, texts[0]])
    assert len(same) == 5 and all(a and a.good for a in same)
    assert runs(library) == ["good good", "good good"]
    assert all((lean.folder() / fingerprint(t) / "answer.json").exists() for t, _ in texts)


def test_a_text_with_a_part_from_outside_is_read_alone(library):
    """Another program in Lean reads it, and only the word "accepted" of this one is a yes."""
    lines = ["", FROM_OUTSIDE, "", FROM_OUTSIDE]
    found = library.ask_all([(f"import A\n-- {k}\n{x}\n-- good", 1) for k, x in enumerate(lines)])
    assert [a.good for a in found if a] == [True, False, True, False]
    assert runs(library) == ["good good", "good", "good"]


def test_proofs_are_asked_together(library):
    rules = library

    class Claim(Checked):
        theorems, gap, lean, library = 1, "", Text(""), rules

        def __init__(self, word: str, gap: str = "") -> None:
            self.lean, self.gap = Text(f"import A\n-- {word}"), gap

    claims = [Claim("good"), Claim("1 good"), Claim("wrong"), Claim("2 good", "nobody knows")]
    check_all(claims)
    assert runs(library) == ["good good wrong"]
    signs = [c.status[0] for c in claims]
    assert signs == ["✓", "✓", "✗", "✗"] and not runs(library)


def test_records_are_written_for_people_without_lean(library, monkeypatch, tmp_path):
    texts = [f"import A\n-- {word}" for word in ("1 good", "2 good", "wrong")]
    found = dict(zip(texts, library.ask_all([(t, 1) for t in texts]), strict=True))
    library.write(library.records, {t: found[t] for t in texts[:2]})
    with pytest.raises(ValueError, match="does not accept\nimport A\n-- wrong"):
        library.write(library.records, found)
    monkeypatch.setattr(Library, "look", lambda self: "it is not here")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "another folder"))
    records = [library.ask(t, 1) for t in texts]
    assert [r.good and not r.here for r in records if r] == [True, True] and records[2] is None
    assert records[0].rules == found[texts[0]].rules and records[0].day == found[texts[0]].day
    with pytest.raises(ValueError, match="does not accept"):  # a record is not an answer of Lean
        library.write(library.records, {texts[0]: records[0]})


REAL = Path(__file__).parents[2] / "verified/core/lean-toolchain"


@pytest.mark.skipif(lean.tool("lean") is None, reason="needs Lean")
@pytest.mark.parametrize("others", [False, True])
def test_with_lean(monkeypatch, tmp_path, others):
    """No text sees a definition of another one, an option of another one, or its notation."""
    version = REAL.read_text().strip()
    if others:  # another version of Lean, for libraries that use it
        version = next(
            t for k in build.kinds().values() if (t := build.toolchain(k.library)) != version
        )
    folder = version.replace("/", "--").replace(":", "---")
    if not (Path.home() / ".elan/toolchains" / folder).exists():
        pytest.skip(f"{version} is not here")
    project = tmp_path / "project"
    built = project / ".lake/build/lib/lean/Rules"
    built.mkdir(parents=True)
    (project / "Rules").mkdir()
    (project / "lean-toolchain").write_text(version)
    (project / "lake-manifest.json").write_text('{"packages": []}')
    (project / "Rules/A.lean").write_text("/-- The rule. -/\ntheorem rule : 1 + 1 = 2 := rfl\n")
    (tmp_path / "records.json").write_text('{"proved": {}}')
    monkeypatch.setenv("SCALERQEC_LEAN", str(project))
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "proofs"))
    made = subprocess.run(
        [lean.tool("lean"), "-j1", "-o", str(built / "A.olean"), "Rules/A.lean"],
        cwd=project,
        env={**os.environ, "ELAN_TOOLCHAIN": version},
        check=False,
    )
    assert made.returncode == 0
    head, end = "import Rules.A\n", "\n#print axioms mine\n"
    texts = {
        "good": "theorem mine : 1 + 1 = 2 := rule",
        "the same names": "theorem mine : 2 + 2 = 4 := rfl",
        "wrong": 'set_option autoImplicit true\nnotation "two" => 2\ntheorem mine : two + two = 5 := rfl',
        "the name of another text": "theorem mine : two + two = 4 := rfl",
        "the theorem of another text": "theorem mine_ : 1 + 1 = 2 := mine\n#print axioms mine_",
        "sorry": "theorem mine : 1 + 1 = 3 := sorry",
        "good again": "theorem mine (n : Nat) : n + 0 = n := rfl",
    }
    library = Library("Rules", ("A",), tmp_path / "records.json")
    asks = [
        (head + text + end * (name != "the theorem of another text"), 1)
        for name, text in texts.items()
    ]
    calls = []
    monkeypatch.setattr(Installation, "judge", lambda self, file, n: calls.append(file))
    found = dict(zip(texts, library.ask_all(asks), strict=True))
    assert not calls
    assert {name for name, a in found.items() if a.good} == {"good", "the same names", "good again"}
    assert all(a.ran for a in found.values())
    assert found["wrong"].text.startswith("Proof.lean:4:"), found["wrong"].text
