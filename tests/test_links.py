"""Every link from a page or a notebook of the repository to another place in it leads somewhere."""

import json
import re
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SKIPPED = {".git", ".lake", ".venv", "_extra", "build", "node_modules", "site"}
COPIED = {ROOT / "docs" / name for name in ("project", "tutorials", "Figures")}  # by docs/conf.py
LINK = re.compile(r'\]\(([^)\s]+)\)|(?:src|href|srcset)="([^"]+)"')


def pages() -> list[Path]:
    found = []
    folders = [ROOT]
    while folders:
        for path in folders.pop().iterdir():
            if path.is_dir() and path.name not in SKIPPED and path not in COPIED:
                folders.append(path)
            elif path.suffix in {".md", ".ipynb"}:
                found.append(path)
    return sorted(found)


@cache
def text(path: Path) -> str:
    """The Markdown of a page or notebook without its code."""
    content = path.read_text(encoding="utf-8")
    if path.suffix == ".ipynb":
        cells = json.loads(content)["cells"]
        content = "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    return re.sub(r"^(```|~~~).*?^\1", "", content, flags=re.MULTILINE | re.DOTALL)


@cache
def anchors(path: Path) -> set[str]:
    """The names that GitHub gives to the headings. On the site, which has the pages in docs/, other names do not exist."""
    names: dict[str, int] = {}
    found = (
        set()
        if ROOT / "docs" in path.parents
        else set(re.findall(r'(?:id|name)="([^"]+)"', text(path)))
    )
    for heading in re.findall(r"^#+ +(.+?) *#*$", text(path), re.MULTILINE):
        plain = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
        name = re.sub(r"[^\w\- ]", "", plain.lower()).replace(" ", "-")
        count = names[name] = names.get(name, -1) + 1
        found.add(f"{name}-{count}" if count else name)
    return found


def broken(path: Path) -> list[str]:
    wrong = []
    for groups in LINK.findall(re.sub(r"`[^`\n]*`", "", text(path))):
        link = groups[0] or groups[1]
        if re.match(r"[a-z]+:", link):
            continue
        place, _, anchor = link.partition("#")
        goal = (path.parent / place).resolve() if place else path
        if not goal.exists() or (
            anchor and goal.suffix in {".md", ".ipynb"} and anchor not in anchors(goal)
        ):
            wrong.append(link)
    return wrong


@pytest.mark.skipif(not (ROOT / "docs").exists(), reason="this copy has no documentation")
def test_every_link_inside_the_repository_leads_somewhere():
    found = pages()
    assert len(found) > 50
    wrong = {path.relative_to(ROOT).as_posix(): links for path in found if (links := broken(path))}
    assert wrong == {}


def test_no_page_has_a_placeholder():
    """`@@` with a capital letter stands for a number that has still to be measured."""
    found = {
        str(page.relative_to(ROOT)): marks
        for page in pages()
        if (marks := re.findall(r"@@[A-Z]\w*", page.read_text(encoding="utf-8")))
    }
    assert found == {}


def test_a_broken_link_is_found(tmp_path):
    (tmp_path / "b.md").write_text("# One heading: `x`\n\n## Twice\n\n## Twice\n", encoding="utf-8")
    page = tmp_path / "a.md"
    good = "[x](b.md) [y](b.md#one-heading-x) [z](b.md#twice-1) [w](https://example.com/none)"
    page.write_text(f"{good}\n```\n[code](none.md)\n```\n`d[k](v)`\n", encoding="utf-8")
    assert broken(page) == []
    page = tmp_path / "c.md"
    page.write_text('[x](none.md) [y](b.md#three) <img src="none.png">', encoding="utf-8")
    assert broken(page) == ["none.md", "b.md#three", "none.png"]


def test_the_api_has_every_module():
    """A module whose name begins with `_` is not for users, and needs no page."""
    source = ROOT / "src"
    paths = (p.relative_to(source).with_suffix("") for p in (source / "scalerqec").rglob("*.py"))
    names = [p.parent if p.name == "__init__" else p for p in paths]
    found = {".".join(p.parts) for p in names if not any(x.startswith("_") for x in p.parts)}
    pages = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "docs/api").glob("*.rst"))
    assert found <= {*re.findall(r"^\.\. automodule:: (\S+)", pages, re.MULTILINE)}
