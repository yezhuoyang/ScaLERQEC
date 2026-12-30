"""What each published paper counts has a diagram: its codes, circuits and programs."""

import re
import sys
from pathlib import Path
from urllib.error import URLError

import pytest

from scalerqec import diagram
from tests.test_diagrams.test_kinds import names, sound

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

import diagrams  # noqa: E402
import noises  # noqa: E402
import run  # noqa: E402
import theorems  # noqa: E402

KINDS = {type(x.of).__name__: x for x in reversed([*theorems.every()]) if theorems.record(x)}
"""The first proved statement of each kind"""


def drawn(item, point):
    try:
        return diagrams.drawn(item, point)
    except (URLError, TimeoutError) as error:  # it may use what the authors have published
        pytest.skip(f"needs the network: {error}")


def load(paper):
    try:
        return run.load(paper)
    except ModuleNotFoundError as error:
        if error.name != "ldpc":
            raise
        pytest.skip("needs ldpc")


@pytest.mark.parametrize("paper", run.studies())
def test_the_first_experiment_of_every_paper(paper):
    study = load(paper)
    item = study.items[0]
    some = drawn(item, study.published()[item.name]["points"][0])
    for d in some:
        sound(d)
        # what is left out is said, and is not everything
        assert any(p.kind in ("circuit", "steps", "code", "graph") for p in d.parts), d
    assert some or not (item.build or item.of)


def complete(of):
    """The diagram of a proved statement: the statement with a check mark, both ends, and what it is about."""
    d = sound(diagrams.proved(of))
    assert d.status.startswith("✓")
    kinds = {p.kind for p in d.parts}
    if type(of.of).__name__ == "Code":
        assert kinds == {"code"} and "var(--good)" in d.parts[0].svg
        return
    assert "proved by Lean" in d.parts[0].svg
    assert "ends" in kinds and kinds & {"steps", "circuit", "program"}
    ends = next(p for p in d.parts if p.kind == "ends")
    assert "What is proved about" in ends.svg and 'r="7.5"' in ends.svg
    names = [p.name for p in d.parts]
    assert len({*names}) == len(names)
    # a box that can be opened has something to open
    opened = {x for p in d.parts for x in re.findall(r'data-opens="([^"]*)"', p.svg)}
    assert opened <= {*names}


MODELS = {s.model: s for found in noises.PAPERS.values() for s in found.values()}


@pytest.mark.parametrize("name", MODELS)
def test_every_noise_model_of_the_papers(name):
    """Each has a small circuit with stars, also if its rules name qubits, marks, or operations at the same time."""
    d = sound(diagram(MODELS[name].noise))
    (part,) = d.parts
    assert any(x.startswith("E(") for x in names(d, "is"))
    assert not any("There is no small circuit" in x for x in part.notes)


def test_there_are_many_kinds():
    assert len(KINDS) > 15


@pytest.mark.parametrize("kind", KINDS)
def test_a_proved_statement_of_each_kind(kind):
    complete(KINDS[kind])


@pytest.mark.examples
@pytest.mark.parametrize(
    "of", [x for x in theorems.every() if theorems.record(x)], ids=lambda x: x.file
)
def test_every_proved_statement(of):
    complete(of)


def test_without_a_record_there_is_no_check_mark(monkeypatch):
    monkeypatch.setattr(diagrams, "record", lambda _: None)
    d = diagrams.proved(KINDS["Prepared"])
    text = "".join(p.svg for p in d.parts if p.kind in ("circuit", "ends"))
    assert d.status.startswith("NOT PROVED") and "proved by Lean" not in text
    assert 'r="7.5"' not in text and diagrams.statements("2302.12292") == []


def test_the_page_of_a_paper_begins_with_what_is_proved():
    d = diagrams.of_paper("1108.5738")
    names = [name for name, _ in d.family]
    proved = [name for name in names if name.startswith("✓ ")]
    assert proved == names[: len(proved)] != [] and len(names) > len(proved)
    assert names[0] == "✓ Perfect3"


def test_an_injected_qubit_belongs_to_its_block():
    """The program calls it ``a``, and in the picture of the code it is the only one that is missing."""
    d = diagrams.proved(next(x for x in theorems.every() if x.file == "2604.21472 CornerZ"))
    assert {*d.same.values()} == {f"q[{i}]" for i in range(9)}


@pytest.mark.examples
@pytest.mark.parametrize("paper", run.studies())
def test_the_smallest_and_the_largest_of_every_curve(paper):
    study = load(paper)
    for item in study.items:
        points = study.published()[item.name]["points"]
        for point in (points[0], points[-1]):
            for d in drawn(item, point):
                sound(d)
