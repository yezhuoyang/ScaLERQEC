"""The gallery on the site, and the drawings in the README, which are made from it."""

import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
GALLERY = runpy.run_path(str(ROOT / "docs/gallery.py"), run_name="gallery")
NAMES = [name for name, _ in GALLERY["examples"]().values()]


@pytest.mark.parametrize("name", NAMES)
def test_every_example_has_a_page(name, tmp_path):
    file = GALLERY["one"](name, str(tmp_path))
    assert file == f"{name}.html" and (tmp_path / file).stat().st_size > 20_000


def test_the_drawings_in_the_readme_are_up_to_date(tmp_path):
    GALLERY["pictures"](tmp_path)
    for path in tmp_path.iterdir():
        now = (ROOT / "docs/images" / path.name).read_text(encoding="utf-8")
        assert path.read_text(encoding="utf-8") == now, (
            "python docs/gallery.py docs/images --pictures"
        )
