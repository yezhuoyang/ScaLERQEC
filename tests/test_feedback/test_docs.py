"""The programs of docs/dynamic.md run, and give what the page says."""

import re
from pathlib import Path

import pytest

from scalerqec import SD6NoiseModel, logical_error_rate

PAGE = Path(__file__).parents[2] / "docs" / "dynamic.md"
RUNS = ("cat(c)", "zero(c)", "decision(c)", "cat = dynamic(")
"""What the code blocks have in them that can run as they are, in the order of the page."""


@pytest.fixture(scope="module")
def page():
    """The code blocks as one module, and the first line of each answer that the page shows."""
    text = PAGE.read_text(encoding="utf8")
    blocks = [
        code
        for code in re.findall(r"```python\n(.*?)```", text, re.DOTALL)
        if any(name in code for name in RUNS)
    ]
    assert len(blocks) == len(RUNS)
    names = {}
    for name, code in zip(RUNS, blocks, strict=True):
        exec(code, names)
        if name == "cat(c)":
            names["first"] = names["cat"]
    return names, re.findall(r"^(LER = .*)$", text, re.MULTILINE)


@pytest.mark.parametrize(("name", "number"), [("first", 0), ("decision", 2), ("cat", 0)])
def test_exact_numbers(page, name, number):
    names, answers = page
    answer = logical_error_rate(names[name], noise=SD6NoiseModel(1e-3), seconds=100)
    assert answer.method == "exact"
    assert str(answer).splitlines()[0] == answers[number]


def test_attempts(page):
    names, _ = page
    assert names["answer"].details["program"]["counts"]["attempts"] == pytest.approx(
        1.014, abs=5e-4
    )


def test_a_decoder_in_the_loop(page):
    names, answers = page
    low, high = map(float, re.search(r"\[(.*), (.*)\]", answers[1]).groups())
    answer = logical_error_rate(names["zero"], noise=SD6NoiseModel(1e-3), seconds=5, seed=1)
    # both are samples: two right 95 % intervals have nothing in common once in 200 times
    assert answer.low < 1.3 * high and low < 1.3 * answer.high
    assert "2 paths, with 17 detectors" in str(answer)
    assert "2 paths, with 17 detectors" in PAGE.read_text(encoding="utf8")


def test_random_checks_spoil_the_judgement(page):
    """The page says so: the majority is the logical value only if the checks are certain."""
    names, _ = page
    code = re.search(r"@dynamic\ndef decision.*?```", PAGE.read_text(encoding="utf8"), re.DOTALL)[
        0
    ].rstrip("`")
    start = re.search(r'c\("R\[ideal\].*?"\)', code)[0]
    names = dict(names)
    exec(code.replace(start, 'c("RX 0 1 2")'), names)
    assert logical_error_rate(names["decision"], noise=SD6NoiseModel(1e-3)).ler == pytest.approx(
        0.25, abs=0.01
    )
