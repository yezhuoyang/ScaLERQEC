"""The tests that run Lean need Lean itself and the compiled library, which takes a few minutes to
build.
"""

import os
import shutil
from pathlib import Path

import pytest

from scalerqec.certify import lean


def _installed() -> bool:
    return bool(shutil.which("lean") or (Path.home() / ".elan" / "bin").exists())


def _ready() -> bool:
    if not _installed():
        return False
    return bool(os.environ.get("SCALERQEC_LERPROOF") or os.environ.get("SCALERQEC_TEST_LEAN"))


@pytest.fixture(scope="session")
def library():
    """The compiled Lean library."""
    if not _ready():
        pytest.skip("set SCALERQEC_TEST_LEAN=1 to compile the Lean library and run this test")
    return lean.library()


@pytest.fixture(autouse=True)
def without_lean(monkeypatch):
    """Tests that replace the call of Lean by their own functions also run without Lean."""
    if not _installed():
        monkeypatch.setattr(lean, "require", lambda: None)
