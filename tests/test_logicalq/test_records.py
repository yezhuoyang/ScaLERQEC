"""The records of proofs that the package brings along, and the pages docs/language.md and docs/noise.md."""

import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

from scalerqec import decoder_lean
from scalerqec.language.lean import IMPORT, Answer, Installation, Library, fingerprint
from scalerqec.logicalq import Iceberg, Surface, code, noises, program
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


@pytest.fixture(scope="module")
def records():
    """The script that writes the records."""
    spec = importlib.util.spec_from_file_location("records", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(SCRIPT.parent)  # it imports the script beside it
        spec.loader.exec_module(module)
    if not all(page.exists() for page in module.PAGES):
        pytest.skip("the documentation is not part of this copy")
    return module


@pytest.fixture(scope="module")
def asked(records, tmp_path_factory):
    """All texts that need a record, as the script finds them."""
    texts, given = [], Library.ask

    def ask(self, text, theorems, again=False, name=""):
        if self.name != RULES.name:  # the decoder of a theorem has a record of its own
            return given(self, text, theorems, again=again, name=name)
        texts.append(text)
        return Answer(True)

    with pytest.MonkeyPatch.context() as patch:
        for family in LIBRARY.values():
            patch.setattr(family.proof, "_answer", None)
        for name in noises.__all__:  # a test of another file may have asked already
            patch.setattr(getattr(noises, name).proof, "_answer", None)
        noisemodel._model.cache_clear()
        patch.setenv("SCALERQEC_LEAN", "off")
        patch.setenv("SCALERQEC_PROOFS", str(tmp_path_factory.mktemp("proofs")))
        patch.setattr(Library, "ask", ask)
        records.visit()
    return texts


def test_the_file_is_as_the_script_writes_it():
    """Valid JSON, and not touched by a formatter for Python, which adds commas at the ends of lists."""
    text = RULES.records.read_text(encoding="utf-8")
    assert text == json.dumps(json.loads(text), indent=1) + "\n"


def test_both_builds_compile_every_file_that_a_text_imports(asked):
    """`scalerqec lean --build logicalq` and `lake build` in verified/prob begin with one file, and compile what it imports.
    The text of a theorem about an error rate has its decoder in it, with files of another folder.
    """
    lean = Installation(ROOT / "verified/prob", RULES)
    # what the text of any decoder can import
    decoder = decoder_lean._whole("", {"corrects_half": "", "corrects_errors": ""})
    needed = {name for text in (decoder, *asked) for name in IMPORT.findall(text)}
    assert {"LogicalQ.Steps", "LogicalQ.Text", "DecoderProof.Corrected"} <= needed
    first = {
        "the package": RULES.texts["LogicalQ.lean"].decode(),
        "the repository": (ROOT / "verified/prob/LogicalQ.lean").read_text(encoding="utf-8"),
    }
    for place, text in first.items():
        compiled, new = set(), IMPORT.findall(text)
        while new:
            if (name := new.pop()) not in compiled and (own := lean._source(name)) is not None:
                compiled.add(name)
                new += IMPORT.findall(own)
        assert needed <= compiled, place
    # if one of them is not compiled, the status says so, and not that a proof is wrong
    assert {*needed} <= {name.replace("/", ".") for name in RULES._all} | {"LogicalQ.Given"}


def test_the_records_belong_to_these_rules(asked, records):
    lean = Installation(ROOT / "verified/prob", RULES)
    needed = {fingerprint(text): lean.rules(text) for text in asked}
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
