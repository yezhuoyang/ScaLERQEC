"""Several texts in one run of Lean: every text has its own answer, as if it were alone. And what people see who wait for Lean."""

import _thread
import io
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread, Timer
from types import SimpleNamespace

import pytest

from scalerqec.language import build, lean
from scalerqec.language.checked import Checked, check_all
from scalerqec.language.lean import ABSENT, FROM_OUTSIDE, Installation, Library, fingerprint
from scalerqec.language.shown import Text

GOOD = "'a' depends on axioms: [propext]\n"
PYTHON = getattr(sys, "_base_executable", sys.executable)
"""Python itself. On Windows, the one of a virtual environment only starts it, and does not end at the same moment."""
STANDS_FOR_LEAN = """
import json, sys, time
from pathlib import Path
files = sys.argv[1:]
together = files[0] == "--run"
files = files[2:] if together else files
with open(LOG, "a") as log:
    log.write(" ".join(Path(f).read_text().split()[-1] for f in files) + chr(10))
for file in files:
    word = (Path(file).read_text().split() or ["empty"])[-1]
    said, wrong = "" if word == "empty" else GOOD, False
    if word == "slow":  # it ends after somebody has seen it at work: see Screen
        go = Path(LOG).with_name("go")
        go.unlink(missing_ok=True)
        Path(LOG).with_name("begun").touch()
        end = time.monotonic() + 60
        while not go.exists():
            time.monotonic() > end and sys.exit(4)
            time.sleep(0.01)
    if word == "endless":
        held = open(Path(LOG).with_name("alive"), "w")  # Windows deletes no file that a program holds
        time.sleep(100)
        Path(LOG).with_name("nobody stopped it").touch()
    if word == "wrong":
        said, wrong = "Proof.lean:2:0: error: no\\n", True
    if word == "large" and together and len(files) > 1:
        said, wrong = "Proof.lean:2:0: error: (kernel) excessive memory consumption detected\\n", True
    if word == "decide" and together and len(files) > 1:  # Lean 4.29.1 says it like this, with a gap
        said, wrong = "Proof.lean:2:0: error: Tactic `decide` failed. The kernel fails with:\\n\\n  (kernel) excessive memory consumption detected\\n", True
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
        # Python 3.10 on Windows starts no program with an empty environment
        Installation,
        "_command",
        lambda self, *words: ([PYTHON, str(program), *words], dict(os.environ)),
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


@pytest.mark.parametrize("word", ["large", "decide"])
def test_a_text_that_needs_all_of_the_memory_is_read_alone(library, word):
    assert asked(library, word, "good") == [YES, YES]
    assert runs(library) == [f"{word} good", word]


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


@pytest.fixture
def Claim(library):
    """A proof with these rules. The last word of its text tells what Lean says."""
    rules = library

    class Claim(Checked):
        theorems, gap, lean, library = 1, "", Text(""), rules

        def __init__(self, word: str, gap: str = "") -> None:
            self.lean, self.gap = Text(f"import A\n-- {word}"), gap
            self.of = SimpleNamespace(name=f"Claim({word})")

    return Claim


def test_proofs_are_asked_together(library, Claim):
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


# The records of the package, for people with Lean


def test_a_record_of_the_package_is_used_with_lean_too(library, monkeypatch, tmp_path, Claim):
    """Nobody waits for what is already known. It counts for these rules only, and Lean checks it if somebody asks for that."""
    text = Claim("good").lean
    (answer,) = library.ask_all([(text, 1)])
    library.write(library.records, {text: answer})
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "another folder"))
    runs(library)
    claim = Claim("good")
    recorded = f"proof recorded (Lean 4.29.1, {answer.day}{{}}), not checked here"
    assert claim.status == "○ " + recorded.format("; your own Lean: proof.check()")
    assert not claim.missing and not runs(library)
    # who writes these records does not believe them
    assert library.ask_all([(text, 1)], here=True)[0].here and runs(library) == ["good"]
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "a third folder"))
    assert claim.check() == "✓ proved, checked by Lean 4.29.1" and runs(library) == ["good"]
    assert Claim("good").status.startswith("✓") and not runs(library)  # this answer is kept
    # other rules, or another version of Lean
    given = json.loads(library.records.read_text())
    for other in ({"proved": {fingerprint(text): "1"}}, {"lean": "v4.0.0"}):
        library.records.write_text(json.dumps(given | other))
        monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / next(iter(other))))
        assert Claim("good").status.startswith("✓") and runs(library) == ["good"]
    library.records.write_text(json.dumps(given))
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "without Lean"))
    monkeypatch.setattr(Library, "look", lambda self: ABSENT)
    assert Claim("good").status == Claim("good").check() == "○ " + recorded.format("")


# Waiting for Lean


class Screen(io.StringIO):
    """The error output. A program that is "slow" ends after it has said here that Lean is at work, and not before.

    Attributes:
        seen: For how long the program was at work and seen, by the clock that `lean` reads.
    """

    def __init__(self, folder: Path, terminal: bool = False) -> None:
        super().__init__()
        self.folder, self.terminal, self.seen = folder, terminal, 0.0

    def isatty(self) -> bool:
        return self.terminal

    def write(self, text: str) -> int:
        if text.startswith("Lean checks "):
            begun, end = self.folder / "begun", time.monotonic() + 60
            while not begun.exists():
                assert time.monotonic() < end, "the program has not begun"
                time.sleep(0.01)
            start = time.monotonic()
            time.sleep(0.3)
            self.seen = time.monotonic() - start
            begun.unlink()
            (self.folder / "go").touch()
        return super().write(text)


def test_a_line_says_that_lean_is_at_work(library, monkeypatch, tmp_path, Claim):
    def screen(terminal: bool = False) -> Screen:
        monkeypatch.setattr(sys, "stderr", Screen(tmp_path, terminal))
        return sys.stderr

    monkeypatch.setattr(lean, "PATIENCE", 0.05)
    out, start = screen(), time.monotonic()
    assert Claim("slow").status.startswith("✓ proved, checked by Lean")
    passed = time.monotonic() - start
    assert out.getvalue() == "Lean checks the proof of Claim(slow) ... done\n"
    # a record says how long it took, with one digit after the point
    (record,) = (lean.folder() / fingerprint(Claim("slow").lean)).glob("answer.json")
    kept = json.loads(record.read_text())
    assert 0.2 < out.seen <= kept["seconds"] + 0.05 <= passed + 0.1
    out = screen()
    check_all([Claim("1 slow"), Claim("wrong")])
    assert out.getvalue() == "Lean checks 2 proofs ... done\n"
    for seconds, about in (199, "3 minutes"), (63, "60 seconds"), (89, "90 seconds"):
        record.write_text(json.dumps(kept | {"seconds": seconds}))
        out = screen()
        assert Claim("slow").check().startswith("✓")
        assert out.getvalue() == f"Lean checks the proof of Claim(slow), about {about} ... done\n"
    # in a terminal it disappears, and nobody sees it if Lean is quick
    out = screen(terminal=True)
    assert Claim("slow").check().startswith("✓")
    line, spaces, end = out.getvalue().split("\r")
    assert line.startswith("Lean checks") and spaces == " " * len(line) and not end
    monkeypatch.setattr(lean, "PATIENCE", 30.0)
    out = screen(terminal=True)
    assert Claim("quick").status.startswith("✓") and not out.getvalue()
    monkeypatch.setattr(sys, "stderr", None)  # a program without a console
    assert Claim("quick again").status.startswith("✓")


def test_long_times_come_into_the_package(library):
    texts = {word: f"import A\n-- {word}" for word in ("quick", "long")}
    found = {t: library.ask(t, 1) for t in texts.values()}
    found[texts["long"]] = replace(found[texts["long"]], seconds=198.7)
    library.write(library.records, found)
    assert json.loads(library.records.read_text())["seconds"] == {fingerprint(texts["long"]): 199}
    assert [library.shipped(t).seconds for t in texts.values()] == [0, 199]


@pytest.fixture
def started(monkeypatch) -> list[subprocess.Popen]:
    """All programs that `lean` starts."""
    found = []

    class Popen(subprocess.Popen):
        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            found.append(self)

    monkeypatch.setattr(lean.subprocess, "Popen", Popen)
    return found


def wait_for(*files: Path) -> None:
    while not all(file.exists() for file in files):
        time.sleep(0.01)


def interrupted(stop, texts, library, **options) -> None:
    """Asks for these texts, and somebody interrupts this as soon as `stop` returns.

    `interrupt_main` is what Jupyter does on Windows if somebody interrupts the kernel. Elsewhere, and in a terminal, it is a signal.
    """

    def run():
        stop()
        _thread.interrupt_main()

    other = Thread(target=run, daemon=True)
    with pytest.raises(KeyboardInterrupt):
        other.start()
        library.ask_all(texts, **options)


@pytest.mark.parametrize("words", [["endless"], ["good", "endless", "good"]])
def test_who_stops_waiting_stops_lean(library, monkeypatch, capsys, started, words):
    monkeypatch.setattr(lean, "PATIENCE", 0.0)
    texts = [(f"import A\n-- {i} {word}", 1) for i, word in enumerate(words)]
    answers = [lean.folder() / fingerprint(text) / "answer.json" for text, _ in texts]
    ready = [library.records.with_name("alive"), *answers[: words.index("endless")]]

    interrupted(lambda: wait_for(*ready), texts, library)
    assert capsys.readouterr().err.endswith(" ... stopped\n")
    assert [lean.returncode is not None for lean in started] == [True]  # it has ended
    assert not library.records.with_name("nobody stopped it").exists()  # and not by itself
    # what was known before is kept, and the next question has an answer
    assert [bool(library.record(text)) for text, _ in texts] == [word == "good" for word in words][
        : words.index("endless")
    ] + [False] * len(texts[words.index("endless") :])
    assert asked(library, "good") == [YES]


@pytest.mark.parametrize("moment", ["before", "after"])
def test_lean_is_stopped_if_it_only_starts(library, monkeypatch, started, moment):
    """Then nobody has the process yet. Before, it went on without anybody who knew it."""
    begun, seen, start = Event(), Event(), lean.subprocess.Popen

    def slow(*args, **options):
        if moment == "after":
            made = start(*args, **options)
        begun.set()
        seen.wait()  # until the interrupt is there
        return made if moment == "after" else start(*args, **options)

    def stop():
        begun.wait()
        Timer(0.05, seen.set).start()

    monkeypatch.setattr(lean.subprocess, "Popen", slow)
    interrupted(stop, [("import A\n-- endless", 1)], library)
    assert [lean.returncode is not None for lean in started] == [True]


def test_only_our_own_lean_is_stopped(library, tmp_path, started):
    """By what we got when we started it, never by a number: the system gives a number to another program later."""
    (tmp_path / "foreign.py").write_text("input()")
    with subprocess.Popen([PYTHON, str(tmp_path / "foreign.py")], stdin=subprocess.PIPE) as foreign:
        text = "import A\n-- endless"
        place = lean.folder() / fingerprint(text)
        place.mkdir(parents=True)
        # what a Python with this number could have left there, if it had been killed
        (place / f"answer.json-{foreign.pid}-1").write_text(str(foreign.pid))
        (place / "answer.json").write_text(json.dumps({"good": True, "pid": foreign.pid}))
        (lean.folder() / "pid").write_text(str(foreign.pid))
        interrupted(lambda: wait_for(library.records.with_name("alive")), [(text, 1)], library)
        assert [lean.args[-1] == "Proof.lean" for lean in started] == [False, True]
        assert started[1].returncode is not None and foreign.poll() is None
        foreign.communicate(b"\n")  # it was there to the end, and ends by itself
    assert foreign.returncode == 0


def test_an_answer_is_whole_or_not_there(library, monkeypatch):
    """Ctrl-C can come while it is written. Another program can read it at the same moment."""
    text, write = "import A\n-- good", Path.write_text

    def half(self, data, **options):
        if '"good"' in data:
            write(self, data[:20], **options)
            raise KeyboardInterrupt
        return write(self, data, **options)

    with monkeypatch.context() as m:
        m.setattr(Path, "write_text", half)
        with pytest.raises(KeyboardInterrupt):
            library.ask(text, 1)
    place = lean.folder() / fingerprint(text)
    assert [file.name for file in place.iterdir()] == ["Proof.lean"]
    assert library.record(text) is None and library.ask(text, 1).good
    assert {file.name for file in place.iterdir()} == {"Proof.lean", "answer.json"}


def test_a_text_that_is_there_is_not_written_again(library):
    """The Lean of another Python may just read it, and an empty file is a refusal."""
    text = "import A\n-- good"
    file = lean.folder() / fingerprint(text) / "Proof.lean"
    assert library.ask(text, 1).good
    before = file.stat()
    assert library.ask(text, 1, again=True).good
    assert (file.stat().st_ino, file.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    for damaged in ("", "import B"):
        file.write_text(damaged)
        assert library.record(text) is None and library.ask(text, 1).good
        assert file.read_text() == text


def test_a_file_that_somebody_reads_is_changed_afterwards(tmp_path):
    """On Windows, a file that is open cannot be replaced."""
    (file := tmp_path / "answer.json").write_text("old")
    reader = file.open()
    Timer(0.1, reader.close).start()
    lean._write(file, "new")
    assert file.read_text() == "new" and [f.name for f in tmp_path.iterdir()] == ["answer.json"]


def test_the_program_of_the_installer_is_not_lean(monkeypatch, tmp_path):
    """On Windows it only starts Lean, and Lean goes on if somebody stops it."""
    lean.itself.cache_clear()
    (tmp_path / "bin").mkdir()
    asked = []

    def run(command, **options):
        asked.append((command, options["env"]["ELAN_TOOLCHAIN"]))
        return subprocess.CompletedProcess(command, 0, f"{tmp_path}\n", "")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(lean, "os", SimpleNamespace(name="nt", environ={}))
    assert lean.itself("elan/lean", "v4.29.1") == "elan/lean"  # there is no program where it says
    (tmp_path / "bin/lean.exe").touch()
    assert lean.itself("elan/lean", "v4.30.0") == str(tmp_path / "bin" / "lean.exe")
    assert asked == [(["elan/lean", "--print-prefix"], v) for v in ("v4.29.1", "v4.30.0")]
    lean.itself.cache_clear()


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
