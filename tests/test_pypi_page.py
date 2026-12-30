"""The page on PyPI is README.md with full addresses for links and images, and its examples stay as they are."""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
CODE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
TARGET = re.compile(r'\]\(([^)\s]+)\)|(?:src|href|srcset)="([^"]+)"')


@pytest.fixture
def readme() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


@pytest.fixture
def page(monkeypatch) -> str:
    """What ``readme`` in setup.py gives, without running the rest of that file."""
    monkeypatch.chdir(ROOT)
    tree = ast.parse(Path("setup.py").read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if getattr(node, "name", "") == "readme"]
    names = {"re": re, "Path": Path}
    exec(compile(tree, "setup.py", "exec"), names)
    return names["readme"]()


def test_the_examples_are_the_same(readme, page):
    assert len(CODE.findall(readme)) > 10
    assert CODE.findall(page) == CODE.findall(readme)
    words = re.compile(r"`[^`\n]+`")
    assert words.findall(CODE.sub("", page)) == words.findall(CODE.sub("", readme))


def test_every_link_and_image_has_a_full_address(readme, page):
    old, new = (["".join(t) for t in TARGET.findall(CODE.sub("", x))] for x in (readme, page))
    assert len(old) == len(new)
    for before, after in zip(old, new):
        if before.startswith(("http", "#")):
            assert after == before
        else:
            assert re.match(r"https://(github|yezhuoyang\.github)\.", after)
            assert after.endswith(before.removeprefix("docs/images/"))
