"""What each published paper counts has a diagram: its codes, circuits and programs."""

import sys
from pathlib import Path
from urllib.error import URLError

import pytest

from tests.test_diagrams.test_kinds import sound

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

import diagrams  # noqa: E402
import run  # noqa: E402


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


@pytest.mark.examples
@pytest.mark.parametrize("paper", run.studies())
def test_the_smallest_and_the_largest_of_every_curve(paper):
    study = load(paper)
    for item in study.items:
        points = study.published()[item.name]["points"]
        for point in (points[0], points[-1]):
            for d in drawn(item, point):
                sound(d)
