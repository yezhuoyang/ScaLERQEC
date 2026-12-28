"""The example that the README and docs/one_example.md begin with, read from these pages: it needs one import and no Lean."""

import re
import runpy
from pathlib import Path

import pytest

from scalerqec import logical_error_rate, theorem

from .theorem_texts import FIVE, THREE

ROOT = Path(__file__).parents[1]
PARTS = ("Rep3", "Wait", "Flip", "Majority", "Rep3Memory")
SPECIAL = "from scalerqec.logicalq import *"


def example(page):
    """Its blocks as one text, or nothing."""
    blocks = re.findall(r"^```python\n(.*?)^```", page, re.MULTILINE | re.DOTALL)
    first = next((i for i, x in enumerate(blocks) if "def Rep3()" in x), None)
    last = next((i for i, x in enumerate(blocks) if "@theorem\ndef Rep3Memory(" in x), None)
    return "" if first is None or last is None else "\n\n".join(blocks[first : last + 1])


PAGES = {
    path.relative_to(ROOT).as_posix(): text
    for path in (ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")))
    if example(text := path.read_text(encoding="utf-8"))
}


@pytest.fixture(params=PAGES)
def page(request, monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    return PAGES[request.param]


def test_the_example_runs_as_it_is_printed(page, tmp_path):
    text = example(page)
    assert text.count("import") == text.count(SPECIAL) == 1
    file = tmp_path / "example.py"
    file.write_text(text, encoding="utf-8")
    found = runpy.run_path(str(file))
    for name in PARTS:
        assert "\n-- ○ proof " in f"\n-- {found[name].proof.status}", name
        assert "✗" not in str(found[name]), name
    ours = found["Rep3Memory"]
    assert str(ours) == str(theorem(THREE))
    assert f"\n{ours.text}\n" in (ROOT / "docs/claims.md").read_text(encoding="utf-8")

    measured = logical_error_rate(ours, p=0.1)
    assert f"{measured.ler:.3f}" in page
    if "95 %" in page:
        assert f"{measured.low:.3f} to {measured.high:.3f}" in page


def test_a_text_and_a_function_have_the_same_proof(tmp_path):
    blocks = re.findall(
        r"^```python\n(.*?)^```", PAGES["docs/one_example.md"], re.MULTILINE | re.DOTALL
    )
    file = tmp_path / "example.py"
    file.write_text("\n\n".join(blocks), encoding="utf-8")
    found = runpy.run_path(str(file))
    for name, text in (("Rep3Memory", THREE), ("FiveMemory", FIVE)):
        assert found[name].proof.lean == theorem(text).proof.lean
