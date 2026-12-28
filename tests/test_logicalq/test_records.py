"""The records of proofs that the package brings along, and the pages docs/language.md and docs/noise.md."""

import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

from scalerqec.language.lean import Answer, Installation, Library, fingerprint
from scalerqec.logicalq import Iceberg, Surface, code, program
from scalerqec.logicalq._lean import RULES
from scalerqec.logicalq.library import LIBRARY
from scalerqec.QEC import noisemodel

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "verified/prob/records.py"
AGAIN = "run verified/prob/records.py"
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="the proofs are not part of this copy")


@pytest.fixture(autouse=True)
def as_people_see_it(monkeypatch, tmp_path):
    """Without Lean, with an empty folder for proofs, and with no answer from an earlier test."""
    for family in LIBRARY.values():
        monkeypatch.setattr(family.proof, "_answer", None)
    noisemodel._model.cache_clear()  # the published models may know their record from an earlier test
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))


@pytest.fixture
def records(monkeypatch):
    """The script that writes the records."""
    monkeypatch.syspath_prepend(SCRIPT.parent)  # it imports the script beside it
    spec = importlib.util.spec_from_file_location("records", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not all(page.exists() for page in module.PAGES):
        pytest.skip("the documentation is not part of this copy")
    return module


def test_the_file_is_as_the_script_writes_it():
    """Valid JSON, and not touched by a formatter for Python, which adds commas at the ends of lists."""
    text = RULES.records.read_text(encoding="utf-8")
    assert text == json.dumps(json.loads(text), indent=1) + "\n"


def test_the_records_belong_to_these_rules(monkeypatch, records):
    lean, needed, old = Installation(ROOT / "verified/prob", RULES), {}, Library.ask

    def ask(self, text, theorems, again=False, name=""):
        if self.name != RULES.name:  # a decoder of a theorem has a record of its own
            return old(self, text, theorems, again=again, name=name)
        needed[fingerprint(text)] = lean.rules(text)
        return Answer(True)

    with monkeypatch.context() as patch:
        patch.setattr(Library, "ask", ask)
        records.visit()
    record = json.loads(RULES.records.read_text())
    assert (record["lean"], record["proved"]) == (lean.version, needed), AGAIN
    names = {name: fingerprint(records.named(name).proof.lean) for name in records.NAMES}
    assert record["names"] == names and names.keys() == RULES.names.keys(), AGAIN
    status = Surface(5).proof.status.text
    assert status.startswith(
        f"○ proof checked by Lean {lean.version[1:]} (recorded {record['day']}), and"
    )
    assert Surface(5).proof.check().text == status  # there is no Lean here that could check it


def test_a_record_belongs_to_the_files_that_it_imports(tmp_path):
    """A new proof for surface codes changes nothing for the iceberg codes, but a change in the kernel is for all."""
    project = tmp_path / "prob"
    old = ROOT / "verified/prob"
    shutil.copytree(old / "LogicalQ", project / "LogicalQ")
    for name in ("lean-toolchain", "lake-manifest.json"):
        shutil.copy(old / name, project / name)
    texts = {
        "surface": Surface(3).proof.lean,
        "iceberg": Iceberg(2).proof.lean,
        "code": code("code Pair ⊨ ⟦2, 1, 1⟧ ≔ ⟨ZZ⟩").proof.lean,
        "program": program("def Flip (a : 𝒬) : (a : 𝒬) ⊨ X(a) ↦ Z(a) ≔ H(a)").proof.lean,
    }

    def rules():
        return {name: Installation(project, RULES).rules(text) for name, text in texts.items()}

    def changed(file):
        before = rules()
        with (project / "LogicalQ" / file).open("a", encoding="utf-8") as f:
            f.write("-- one more line\n")
        return {name for name, now in rules().items() if now != before[name]}

    assert rules() == {k: Installation(old, RULES).rules(t) for k, t in texts.items()}
    assert changed("library/Surface.lean") == {"surface"}
    assert changed("library/Iceberg.lean") == {"iceberg"}
    assert changed("Certificate.lean") == {"code"}
    assert changed("Block.lean") == {"program"}
    assert changed("Kernel.lean") == set(texts)


@pytest.mark.parametrize("name", ["language.md", "noise.md"])
def test_the_page_shows_what_is_printed(records, name):
    """In a terminal and in a notebook the same is printed, with colors, and everything is proved there, too."""
    (file,) = (page for page in records.PAGES if page.name == name)
    blocks = list(records.page(file.read_text(encoding="utf-8")))
    assert len(blocks) > 5 and any("\x1b[" in printed for _, printed in blocks)
    for block, printed in blocks:
        assert block[2] is None or block[2] == re.sub(r"\x1b\[[\d;]*m", "", printed), AGAIN
