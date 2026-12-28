"""The notebooks in tutorials/: every cell and every answer runs, every picture and every link
exists, and what is stored is clean and current.

The times and numbers of shots are replaced by small ones, so the results mean little here. A
notebook must therefore also run if no failure is seen, or if a threshold cannot be fitted. That it runs
with its own times is seen in the stored outputs, which have no error.
"""

import ast
import contextlib
import importlib.util
import io
import json
import re
import warnings
from pathlib import Path
from urllib.error import URLError

import pytest

from scalerqec.language.python import run
from scalerqec.rare.strata import TooLittleTime

TUTORIALS = Path(__file__).parent.parent / "tutorials"
NOTEBOOKS = sorted(TUTORIALS.glob("*/*.ipynb"))
SMALL = {"SECONDS": 1, "SHOTS": 2000, "shots": 2000}  # at most, for every point
CHANCE = re.compile(
    r"SECONDS|SHOTS|seconds|time|random|sampl|logical_error_rate|threshold|diagnose|Stratified"
)
# what else is said after too little time
LATE = "Time budget exhausted", "the lists lost all failures", "no failure is known"
COLAB = "https://colab.research.google.com/github/yezhuoyang/ScaLERQEC/blob/main/tutorials"

pytestmark = pytest.mark.skipif(not NOTEBOOKS, reason="the tutorials are not part of this copy")


def name(path: Path) -> str:
    return path.relative_to(TUTORIALS).with_suffix("").as_posix()


def cells(path: Path, kind: str) -> list[str]:
    return [
        "".join(cell["source"])
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]
        if cell["cell_type"] == kind
    ]


def answers(path: Path) -> list[str]:
    """The Python code in the answers of the exercises."""
    hidden = re.findall(r"<details>.*?</details>", "\n".join(cells(path, "markdown")), re.DOTALL)
    return re.findall(r"^```python\n(.*?)^```", "\n".join(hidden), re.DOTALL | re.MULTILINE)


def made_in(block: str) -> set[str]:
    """The names that a cell gives to something."""
    nodes = [*ast.walk(ast.parse(block))]
    return {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} | {
        n.name for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef))
    }


def depends_on_chance(block: str, names: set[str]) -> bool:
    """Whether a cell samples, or uses a name that such a cell has made. These are added to `names`."""
    nodes = [node for node in ast.walk(ast.parse(block)) if isinstance(node, ast.Name)]
    by_chance = bool(CHANCE.search(block)) or any(node.id in names for node in nodes)
    if by_chance:
        names |= made_in(block)
    return by_chance


def in_time(block: str, title: str, names: dict, late: set[str]) -> None:
    """Runs a cell. On a slow machine, one second may be too little for an answer. Then what the cell did not make is added to
    `late`, and a later cell may miss it."""
    try:
        run(block, title, names)
        return
    except (TooLittleTime, ZeroDivisionError):  # or no failure was seen
        pass
    except NameError as error:
        if error.name not in late:
            raise
    except (ValueError, RuntimeError) as error:
        if not any(text in str(error) for text in LATE):
            raise
    late |= made_in(block) - names.keys()


def test_a_later_cell_may_miss_only_what_is_late():
    names: dict = {"TooLittleTime": TooLittleTime}
    late: set[str] = set()
    in_time("a = 1\nraise TooLittleTime('a fit', 9)\nb = 2", "one", names, late)
    in_time("def f():\n    return b\nc = f()", "two", names, late)
    in_time("d = [b for b in 'a']", "three", names, late)
    assert late == {"b", "c"} and names["d"] == ["a"]
    with pytest.raises(NameError):
        in_time("e", "four", names, late)
    with pytest.raises(ValueError, match="wrong"):
        in_time("raise ValueError('wrong')", "five", names, late)


def to_12_digits(text: str) -> str:
    """Stim 1.15 prints 0.1, and 1.16 prints the same number as 0.1000000000000000056."""
    return re.sub(r"\b\d+\.\d{13,}(e-?\d+)?\b", lambda found: f"{float(found[0]):.12g}", text)


def test_only_digits_beyond_the_twelfth_may_differ():
    assert to_12_digits("error(0.1000000000000000056) D0 D1") == "error(0.1) D0 D1"
    assert to_12_digits("0.3333333333333333") == to_12_digits("0.33333333333333331")
    assert to_12_digits("0.1000000001000000") != "0.1"
    assert to_12_digits("0.1 and 0.10") == "0.1 and 0.10"


@pytest.mark.examples
@pytest.mark.parametrize("path", NOTEBOOKS, ids=name)
def test_every_cell_and_every_answer_runs(path, tmp_path, monkeypatch):
    """With small budgets. What does not depend on them must be the same text as the stored one."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def small(block: str) -> str:
        return re.sub(
            r"\b(SECONDS|SHOTS|shots)(\s?=\s?)([\d_]+)",
            lambda found: f"{found[1]}{found[2]}{min(SMALL[found[1]], int(found[3]))}",
            block,
        )

    book = json.loads(path.read_text(encoding="utf-8"))
    # models and proofs are printed with colors in a notebook, and without them here
    colors = re.compile(r"\x1b\[[0-9;]*m")
    stored = [
        (
            "".join(cell["source"]),
            colors.sub("", "".join("".join(o.get("text", "")) for o in cell["outputs"])),
        )
        for cell in book["cells"]
        if cell["cell_type"] == "code"
    ][1:]  # the first one installs the package on Colab
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SCALERQEC_LEAN", "off")  # as in tutorials/store.py
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "proofs"))
    names: dict = {"__name__": "example"}
    by_chance: set[str] = set()
    late: set[str] = set()
    old = []
    try:
        with plt.rc_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")  # small budgets give poor answers, and some say so
            for source, text in [*stored, *((block, None) for block in answers(path))]:
                with contextlib.redirect_stdout(io.StringIO()) as printed:
                    in_time(small(source), path.name, names, late)
                if text is not None and not depends_on_chance(source, by_chance):
                    now = printed.getvalue()
                    same = to_12_digits(now) == to_12_digits(text)
                    old += [] if same else [f"{source}\nprints\n{now}\nand not\n{text}"]
                plt.close("all")
    except (URLError, TimeoutError) as error:  # one notebook reads circuits of the authors
        pytest.skip(f"needs the network: {error}")
    finally:
        plt.close("all")
    assert not old, "run tutorials/store.py, because this has changed:\n" + "\n\n".join(old)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=name)
def test_the_reader_can_choose_the_time(path):
    code = "\n".join(cells(path, "code"))
    assert re.search(r"^(SECONDS|SHOTS) = [\d_]+", code, re.MULTILINE) or "seconds=" not in code


@pytest.mark.parametrize("path", NOTEBOOKS, ids=name)
def test_what_is_stored(path):
    text = path.read_text(encoding="utf-8")
    book = json.loads(text)
    code = [cell for cell in book["cells"] if cell["cell_type"] == "code"]
    assert [cell["execution_count"] for cell in code] == [*range(1, len(code) + 1)], (
        "run all cells in a new kernel, from the first to the last"
    )
    assert not [o for cell in code for o in cell["outputs"] if o["output_type"] == "error"]
    # models and proofs are printed with colours of their own: scalerqec.language.shown
    error = r"Traceback|Error\\u001b|\\u001b\[(?!0m|(1;)?38;5;)"
    assert not re.search(error, text), "an error or its colours"
    assert not re.search(r"[A-Z]:\\\\|/home/|/Users/|/tmp/", text), (
        "a path of the author's computer"
    )
    assert text.count("**You learn**") == 1 and text.count("**Time:**") == 1
    assert len(text) < 1_000_000


@pytest.mark.parametrize("path", NOTEBOOKS, ids=name)
def test_the_outputs_belong_to_the_code(path):
    """tutorials/store.py writes a number for the code next to the outputs that it gave."""
    spec = importlib.util.spec_from_file_location("store", TUTORIALS / "store.py")
    store = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(store)
    stored = json.loads(path.read_text(encoding="utf-8"))["metadata"].get("scalerqec", {})
    assert stored.get("code") == store.fingerprint(cells(path, "code")), (
        "the code was changed after the outputs were stored: run tutorials/store.py"
    )


@pytest.mark.parametrize("path", NOTEBOOKS, ids=name)
def test_every_notebook_opens_in_colab(path):
    """The button leads to this notebook, and the first cell is the same everywhere."""
    assert f"]({COLAB}/{name(path)}.ipynb)" in cells(path, "markdown")[0]
    assert cells(path, "code")[0] == cells(NOTEBOOKS[0], "code")[0]
    assert "google.colab" in cells(path, "code")[0]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=name)
def test_every_notebook_has_exercises_with_answers(path):
    text = "\n".join(cells(path, "markdown"))
    exercises = text[re.search(r"^#+ \W*Exercises", text, re.MULTILINE).start() :]
    questions = re.findall(r"^\*\*\d\.\*\*", exercises, re.MULTILINE)
    assert len(questions) >= 2
    assert exercises.count("<summary>Answer</summary>\n\n") == len(questions)
    assert exercises.count("\n\n</details>") == len(questions)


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
