"""Where the rules in Lean are looked for, and how ``scalerqec lean`` compiles them. A small program stands
for Lake here.
"""

import json
import re
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from scalerqec import cli
from scalerqec.language import build, lean
from scalerqec.language.lean import Installation, Library

ROOT = Path(__file__).parents[2]

LAKE = """
import os, sys
from pathlib import Path
print("Lake compiles", *sys.argv[1:], "with", os.environ["ELAN_TOOLCHAIN"])
here = Path(".lake/build/lib/lean/Tiny")
here.mkdir(parents=True, exist_ok=True)
for name in os.environ.get("TINY", "One Two").split():
    (here / f"{name}.olean").write_text("compiled")
sys.exit("TINY" in os.environ)
"""


@pytest.fixture
def tiny(monkeypatch, tmp_path) -> Library:
    """Rules in a package, a home directory of its own, and Lean on this computer."""
    sources = tmp_path / "package/lean"
    (sources / "Tiny").mkdir(parents=True)
    for name, text in {
        "lean-toolchain": "leanprover/lean4:v4.0.0\n",
        "lakefile.toml": 'name = "tiny"\n',
        "lake-manifest.json": '{"packages": []}',
        "Tiny.lean": "import Tiny.One\nimport Tiny.Two\n",
        "Tiny/One.lean": "-- the first",
        "Tiny/Two.lean": "import Tiny.One",
    }.items():
        (sources / name).write_text(text, encoding="utf-8")
    library = Library("Tiny", ("One", "Two"), tmp_path / "none.json", "no/such/folder", sources)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(build, "kinds", lambda: {"tiny": build.Kind(library, 3, 2)})
    for module in (build, lean):
        monkeypatch.setattr(module, "tool", lambda name: sys.executable)
    monkeypatch.delenv("SCALERQEC_LEAN", raising=False)
    monkeypatch.setenv("ELAN_HOME", str(tmp_path / "elan"))
    return library


def compiled(folder: Path, *names: str) -> Path:
    """As after ``lake build``."""
    place = folder / ".lake/build/lib/lean/Tiny"
    place.mkdir(parents=True, exist_ok=True)
    for name in names:
        (place / f"{name}.olean").write_text("compiled")
    return folder


def test_the_order_of_the_places(tiny, monkeypatch, tmp_path):
    """The variable, then the checkout, then the folder of the user."""
    assert "'scalerqec lean' says how to get it" in tiny.look()
    user = compiled(tiny.place, "One")
    assert "compiled only in part" in tiny.look() and "'scalerqec lean' says how" in tiny.look()
    compiled(user, "Two")
    assert tiny.look() == Installation(user, tiny)
    checkout = compiled(tmp_path / "checkout", "One", "Two")
    here = Library(tiny.name, tiny.files, tiny.records, str(checkout), tiny.sources)
    assert here.look() == Installation(checkout, here)
    named = compiled(tmp_path / "named", "One", "Two")
    monkeypatch.setenv("SCALERQEC_LEAN", str(named))
    assert here.look() == Installation(named, here)
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    assert here.look() == lean.ABSENT


def test_the_variable_can_name_the_folder_of_another_library(tiny, monkeypatch, tmp_path):
    """Then it says nothing about this one. But a wrong folder is an error."""
    other = tmp_path / "other"
    other.mkdir()
    (other / "lakefile.toml").write_text('name = "other"')
    user = compiled(tiny.place, "One", "Two")
    monkeypatch.setenv("SCALERQEC_LEAN", str(other))
    assert tiny.look() == Installation(user, tiny)
    (other / "Tiny.lean").write_text("")
    with pytest.raises(FileNotFoundError, match="the rules of Tiny are not compiled there"):
        tiny.look()


def test_another_version_has_another_folder(tiny):
    """Its name has a fingerprint of the files, whatever the ends of the lines are."""
    before = tiny.place
    assert before.parent == lean.builds() and before.name.startswith("Tiny-")

    def again() -> Path:
        return Library(tiny.name, tiny.files, tiny.records, tiny.project, tiny.sources).place

    one = tiny.sources / "Tiny/One.lean"
    (tiny.sources / ".lake").mkdir()
    (tiny.sources / ".lake/some").write_text("")
    (tiny.sources / "Tiny/Two.lean").write_bytes(b"import Tiny.One")
    assert again() == before
    one.write_bytes(b"-- the first\r\n")
    dos = again()
    one.write_bytes(b"-- the first\n")
    assert dos == again() != before


def test_the_command(tiny, monkeypatch, tmp_path, capsys):
    """It says what it would do, does it only if it is asked, and then the rules are there."""
    assert cli.main(["lean"]) == cli.OK
    said = capsys.readouterr().out
    assert (
        "tiny (Tiny, Lean 4.0.0): not compiled: scalerqec lean --build tiny. It downloads" in said
    )
    assert "Lean 4.0.0 (about" in said and "take about 3 MB, and this about 2 minutes" in said
    assert not lean.builds().exists()

    tiny.place.mkdir(parents=True)
    (tiny.place / "build").write_text(LAKE)
    monkeypatch.setenv("TINY", "One")
    assert cli.main(["lean", "--build", "tiny"]) == cli.WRONG
    assert "the rules for tiny are not compiled, see above" in capsys.readouterr().err
    monkeypatch.delenv("TINY")
    (tmp_path / "elan/toolchains/leanprover--lean4---v4.0.0").mkdir(parents=True)
    old = lean.builds() / "Tiny-of-last-year"
    old.mkdir()
    assert cli.main(["lean", "--build", "tiny", "--json"]) == cli.OK
    out, progress = capsys.readouterr()
    assert "It downloads nothing. " in progress
    assert "Lake compiles Tiny with leanprover/lean4:v4.0.0" in progress
    found = json.loads(out)
    assert [(s["name"], s["ready"], s["note"]) for s in found["libraries"]] == [("tiny", True, "")]
    assert found["old"] == [str(old)]
    assert (tiny.place / "Tiny/One.lean").read_text() == "-- the first"
    build.build("tiny", tell := [].append)
    assert "compiled already" in tell.__self__[0]
    assert cli.main(["lean"]) == cli.OK
    said = capsys.readouterr().out
    assert "tiny (Tiny, Lean 4.0.0): compiled, " in said and str(old) in said


def test_the_rules_of_two_libraries_in_one_folder(tiny, monkeypatch, tmp_path):
    """A text can import modules of the second library that the first one does not need."""
    folder = tiny.sources
    (folder / "More").mkdir()
    (folder / "More.lean").write_text("import More.Three\n", encoding="utf-8")
    (folder / "More/Three.lean").write_text("-- the third", encoding="utf-8")
    both = replace(tiny, others=("More/Three",))
    monkeypatch.setattr(build, "kinds", lambda: {"tiny": build.Kind(both, 3, 2)})
    both.place.mkdir(parents=True)
    (both.place / "build").write_text(LAKE)
    build.build("tiny", (told := []).append)
    assert any("Lake compiles Tiny More with" in line for line in told)
    assert not both.find()  # this Lake has not compiled the third module


def test_packages_from_elsewhere(tiny, monkeypatch, tmp_path):
    """One version of each comes, without those before it, and of mathlib only what the rules import."""
    git, other = shutil.which("git"), tmp_path / "other"
    if git is None:
        pytest.skip("needs git")

    def run(at: Path, *words: str) -> str:
        return subprocess.run([git, *words], cwd=at, capture_output=True, text=True).stdout.strip()

    other.mkdir()
    run(other, "init")
    for version in "12":
        (other / "Version.lean").write_text(version)
        run(other, "add", ".")
        run(other, "-c", "user.name=a", "-c", "user.email=a", "commit", "-m", version)
    rev = run(other, "rev-parse", "HEAD")
    package = {"name": "other", "url": other.as_uri(), "rev": rev, "inputRev": "v2"}
    (tiny.sources / "lake-manifest.json").write_text(json.dumps({"packages": [package]}))
    (tiny.sources / "Tiny/Two.lean").write_text("import Tiny.One\nimport Mathlib.Some.Part\n")
    tools = {"git": git}
    monkeypatch.setattr(build, "tool", lambda name: tools.get(name, sys.executable))
    tiny.place.mkdir(parents=True)
    (tiny.place / "build").write_text(LAKE)
    (tiny.place / "exe").write_text("import sys\nprint('Lake gets', *sys.argv[1:])")

    build.build("tiny", (said := []).append)
    assert said[1] == f"downloading {other.as_uri()}"
    assert "Lake gets cache get Mathlib.Some.Part" in said and "Lake compiles Tiny" in said[-1]
    here = tiny.place / ".lake/packages/other"
    assert (here / "Version.lean").read_text() == "2"
    assert run(here, "rev-list", "--count", "HEAD") == "1" and run(here, "tag") == "v2"
    # the same version is not downloaded again
    shutil.rmtree(tiny.place / ".lake/build")
    build.build("tiny", (said := []).append)
    assert not any("downloading" in line for line in said) and "Lake compiles Tiny" in said[-1]
    shutil.rmtree(tiny.place / ".lake/build")
    tools["git"] = None
    with pytest.raises(ValueError, match="git is not installed here, and Lean needs it for other"):
        build.build("tiny", said.append)


def test_when_it_cannot_compile(tiny, monkeypatch, capsys):
    with pytest.raises(ValueError, match="no rules 'other': the names are tiny"):
        build.build("other")
    monkeypatch.setattr(build, "tool", lambda name: None)
    with pytest.raises(ValueError, match="there is no Lean on this computer. Install elan"):
        build.build("tiny")
    assert cli.main(["lean"]) == cli.OK and "Lean: not found" in capsys.readouterr().out
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    with pytest.raises(ValueError, match="the variable SCALERQEC_LEAN is 'off'"):
        build.build("tiny")
    assert "never asked" in build.shown(build.report())


def test_the_real_rules():
    """The files are in the package, and the project says which Lean it needs."""
    for kind in build.kinds().values():
        texts = kind.library.texts
        assert f"{kind.library.name}.lean" in texts and "lakefile.toml" in texts
        assert {f"{kind.library.name}/{f}.lean" for f in kind.library.files} <= {*texts}
        assert build.toolchain(kind.library).startswith("leanprover/lean4:v4.")
        # what a file imports is there, or it comes with Lean or with a package that is downloaded
        names = {name.removesuffix(".lean").replace("/", ".") for name in texts}
        used = {m for text in texts.values() for m in lean.IMPORT.findall(text.decode())}
        packages = {"Mathlib", "Batteries"} if kind.download else set()
        assert {m.split(".")[0] for m in used - names} <= {"Lean", "Std", *packages}


def test_the_build_compiles_each_library_with_its_options_in_the_repository():
    """A file that says less than another option asks for would compile there, and not at the user's."""
    toml = pytest.importorskip("tomllib", reason="new in Python 3.11")

    def options(text):
        project = toml.loads(text)
        return {
            library["name"]: project.get("leanOptions", {}) | library.get("leanOptions", {})
            for library in project["lean_lib"]
        }

    places = ("verified/prob", "src/scalerqec/certify/lean", "verified/core")
    here = [options((ROOT / p / "lakefile.toml").read_text(encoding="utf-8")) for p in places]
    for kind in build.kinds().values():
        for name, own in options(kind.library.texts["lakefile.toml"].decode()).items():
            assert [own] * len(found := [x[name] for x in here if name in x]) == found != [], name


def test_the_build_compiles_every_file_that_python_names():
    """The package writes texts for Lean with imports, and `scalerqec lean --build` compiles what the first file of the
    rules imports, directly or not. In the repository there are more files, which a build there may have compiled.
    """
    places = ("verified/prob", "src/scalerqec/written/lean", "src/scalerqec/certify/lean")
    files = {
        ".".join(p.relative_to(ROOT / place).with_suffix("").parts)
        for place in places
        for p in (ROOT / place).rglob("*.lean")
        if ".lake" not in p.parts
    }
    code = "\n".join(
        p.read_text(encoding="utf-8") for p in Path(build.__file__).parents[1].rglob("*.py")
    )
    for kind in build.kinds().values():
        name, texts, compiled = kind.library.name, kind.library.texts, set()
        others = {f.partition("/")[0] for f in kind.library.others}
        new = [name, *(x for x in others if f"{x}.lean" in texts)]
        while new:
            if (file := new.pop()) not in compiled and (
                own := texts.get(file.replace(".", "/") + ".lean")
            ):
                compiled.add(file)
                new += lean.IMPORT.findall(own.decode())
        named = files & {*re.findall(rf"\b{name}(?:\.[A-Za-z]\w*)+", code)}
        assert named and named - compiled <= {"LogicalQ.Given"}  # a program, which is only run
        # a decoder's text imports what it needs, in each library that has the logic of the decoders
        for module in {*re.findall(r"import (DecoderProof\.\w+)", code)}:
            path = module.replace(".", "/") + ".lean"
            assert path not in texts or module in compiled, (name, module)
        assert {f.replace("/", ".") for f in kind.library._all} <= compiled
