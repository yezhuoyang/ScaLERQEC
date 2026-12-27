"""The records of proofs that the package brings along, and the page docs/language.md."""

import importlib.util
import json
from pathlib import Path

import pytest

from scalerqec.language.lean import Installation
from scalerqec.logicalq import Surface
from scalerqec.logicalq._lean import RULES
from scalerqec.logicalq.library import LIBRARY

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "verified/prob/records.py"
AGAIN = "run verified/prob/records.py"
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="the proofs are not part of this copy")


@pytest.fixture(autouse=True)
def as_people_see_it(monkeypatch, tmp_path):
    """Without Lean, with an empty folder for proofs, and with no answer from an earlier test."""
    for code in LIBRARY.values():
        monkeypatch.setattr(code.proof, "_answer", None)
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))


def test_the_records_belong_to_these_rules():
    record, lean = (
        json.loads(RULES.records.read_text()),
        Installation(ROOT / "verified/prob", RULES),
    )
    assert (record["lean"], record["rules"]) == (lean.version, lean.rules), AGAIN
    status = str(Surface(5).proof.status)
    assert (
        status == f"○ proof recorded (Lean {lean.version[1:]}, {record['day']}), not checked here"
    )
    assert Surface(5).proof.check() == status  # nobody can check it here


def test_the_page_shows_what_is_printed():
    spec = importlib.util.spec_from_file_location("records", SCRIPT)
    records = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(records)
    if not records.PAGE.exists():
        pytest.skip("the documentation is not part of this copy")
    blocks = list(records.page(records.PAGE.read_text(encoding="utf-8")))
    assert len(blocks) > 5
    for block, printed in blocks:
        assert block[2] is None or block[2] == printed, AGAIN
