import sys
from dataclasses import replace
from pathlib import Path

import pytest

from scalerqec.language.lean import Library
from scalerqec.language.shown import Shown
from scalerqec.logicalq._lean import RULES, Proved
from scalerqec.QEC import noisemodel

TESTS = str(Path(__file__).parents[1])


def plain_for_tests(colored, plain):
    """The method `colored`, but in a file of the tests the attribute `plain`."""

    def shown(self):
        here = sys._getframe(1).f_code.co_filename.startswith(TESTS)
        return getattr(self, plain) if here else colored(self)

    return shown


@pytest.fixture(autouse=True)
def with_colors(monkeypatch):
    """The package runs as in a notebook, where `str` gives a text with colors. In a file of the tests it gives a plain one."""
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setattr(Shown, "__str__", plain_for_tests(Shown.__str__, "text"))
    monkeypatch.setattr(Shown, "__repr__", plain_for_tests(Shown.__repr__, "brief"))


@pytest.fixture
def folder(monkeypatch, tmp_path):
    """For tests with Lean: only what it says now counts, and neither an earlier proof nor a record of the package."""
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "proofs"))
    monkeypatch.setattr(Library, "shipped", lambda *_: None)
    return tmp_path


@pytest.fixture
def without_lean(monkeypatch, tmp_path):
    """No Lean, and no records."""
    (tmp_path / "none.json").write_text('{"proved": {}}')
    monkeypatch.setattr(Proved, "library", replace(RULES, records=tmp_path / "none.json"))
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    noisemodel._model.cache_clear()  # the published models may know their record from an earlier test
    return tmp_path
