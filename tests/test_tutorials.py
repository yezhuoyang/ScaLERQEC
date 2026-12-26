"""The notebooks in tutorials/: every cell runs, every picture and every link exists, and what is
stored in them is clean.

The times and numbers of shots are replaced by small ones, so the results mean little here. A
notebook must therefore also run if no failure is seen, or if a threshold cannot be fitted.
"""

import json
import re
from pathlib import Path
from urllib.error import URLError

import pytest

from .test_package import run

TUTORIALS = Path(__file__).parent.parent / "tutorials"
NOTEBOOKS = sorted(TUTORIALS.glob("*/*.ipynb"))
SMALL = {"SECONDS": 1, "SHOTS": 2000}  # at most, for every point

pytestmark = pytest.mark.skipif(not NOTEBOOKS, reason="the tutorials are not part of this copy")


def name(path: Path) -> str:
    return path.relative_to(TUTORIALS).with_suffix("").as_posix()


def cells(path: Path, kind: str) -> list[str]:
    return [
        "".join(cell["source"])
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]
        if cell["cell_type"] == kind
    ]


@pytest.mark.examples
@pytest.mark.parametrize("path", NOTEBOOKS, ids=name)
def test_every_cell_runs(path, tmp_path, monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    word = r"^(SECONDS|SHOTS) = ([\d_]+)"
    blocks = [
        re.sub(
            word,
            lambda found: f"{found[1]} = {min(SMALL[found[1]], int(found[2]))}",
            block,
            flags=re.MULTILINE,
        )
        for block in cells(path, "code")
    ]
    assert re.search(word, "\n".join(blocks), re.MULTILINE) or "seconds=" not in "".join(blocks), (
        "no variable SECONDS or SHOTS"
    )
    monkeypatch.chdir(tmp_path)
    try:
        with plt.rc_context():
            run(blocks, tmp_path)
    except URLError as error:  # one notebook reads circuits that the authors have published
        pytest.skip(f"needs the network: {error}")
    finally:
        plt.close("all")


@pytest.mark.parametrize("path", NOTEBOOKS, ids=name)
def test_what_is_stored(path):
    text = path.read_text(encoding="utf-8")
    book = json.loads(text)
    code = [cell for cell in book["cells"] if cell["cell_type"] == "code"]
    assert [cell["execution_count"] for cell in code] == [*range(1, len(code) + 1)], (
        "run all cells in a new kernel, from the first to the last"
    )
    assert not [o for cell in code for o in cell["outputs"] if o["output_type"] == "error"]
    assert not re.search(r"[A-Z]:\\\\|/home/|/Users/|/tmp/", text), (
        "a path of the author's computer"
    )
    assert text.count("**You learn**") == 1 and text.count("**Time:**") == 1
    assert len(text) < 1_000_000


@pytest.mark.parametrize("path", [*NOTEBOOKS, TUTORIALS / "README.md"], ids=name)
def test_pictures_and_links_exist(path):
    text = (
        "\n".join(cells(path, "markdown"))
        if path.suffix == ".ipynb"
        else path.read_text(encoding="utf-8")
    )
    links = re.findall(r"\]\(([^)\s]+)\)", re.sub(r"`[^`]*`", "", text)) + re.findall(
        r'<img src="([^"]+)"', text
    )
    missing = [
        link
        for link in links
        if not re.match(r"https?:|#", link) and not (path.parent / link.split("#")[0]).exists()
    ]
    assert links and not missing


def test_nothing_is_forgotten():
    readme = (TUTORIALS / "README.md").read_text(encoding="utf-8")
    assert not [name(path) for path in NOTEBOOKS if f"({name(path)}.ipynb)" not in readme]
    texts = readme + "".join("\n".join(cells(path, "markdown")) for path in NOTEBOOKS)
    assert not [
        path.name
        for path in (TUTORIALS / "figures").glob("*.svg")
        if f"figures/{path.name}" not in texts
    ]
