"""The example that the README and docs/one_example.md begin with, read from these pages: it needs one import and no Lean."""

import re
import runpy
from pathlib import Path

import pytest

from scalerqec import logical_error_rate, theorem
from scalerqec.rare.estimate import binomial_interval

from .theorems import FIVE, THREE

ROOT = Path(__file__).parents[1]
PARTS = ("Rep3", "Wait", "Flip", "Majority", "Rep3Memory")
SPECIAL = "from scalerqec.logicalq import *"
MEASURED = r"(0\.\d+), (?:with a )?95 % interval (?:from )?(0\.\d+) to (0\.\d+)"

CHANGED = (("0.026", "0.026", "0.031"), ("0.028", "0.026", "0.029"), ("0.028", "0.027", "0.029"))


def possible(shots):
    """Every rate near 0.028 that so many shots can give, with its interval, as the pages print them."""
    return {
        tuple(f"{x:.3f}" for x in (hits / shots, *binomial_interval(hits, shots)))
        for hits in range(shots // 50, shots // 25)
    }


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

    # With the same seed, another version of Stim draws other shots, so the digits can differ from the
    # page. The page has to show a result that so many shots can give, in the words of today.
    measured = logical_error_rate(ours, p=0.1)
    assert measured.warnings == ()  # it agrees with the theorem
    printed = re.findall(MEASURED, page)
    assert bool(printed) == ("95 %" in page)
    for rate, low, high in printed:
        assert (rate, low, high) in possible(measured.shots)
        assert float(low) <= 0.028 <= float(high)
    if "cross-check by measurement: " in page:
        numbers = "{}, 95 % interval {} to {}".format(*printed[0])
        text, count = re.subn(MEASURED, numbers, str(measured))
        assert count == 1 and f"\n{text}\n" in page


def test_numbers_that_do_not_belong_together():
    """What the test above refuses: a rate, an interval or a number of shots that was changed."""
    assert ("0.028", "0.026", "0.031") in possible(16384)  # the pages: Stim 1.15
    assert ("0.027", "0.024", "0.030") in possible(16384)  # the same seed with Stim 1.16
    for rate, low, high in CHANGED:
        assert (rate, low, high) not in possible(16384)
    assert ("0.028", "0.026", "0.031") not in possible(65536)


def test_a_text_and_a_function_have_the_same_proof(tmp_path):
    blocks = re.findall(
        r"^```python\n(.*?)^```", PAGES["docs/one_example.md"], re.MULTILINE | re.DOTALL
    )
    file = tmp_path / "example.py"
    file.write_text("\n\n".join(blocks), encoding="utf-8")
    found = runpy.run_path(str(file))
    for name, text in (("Rep3Memory", THREE), ("FiveMemory", FIVE)):
        assert found[name].proof.lean == theorem(text).proof.lean
