"""The tests that run Lean need Lean itself and the compiled library, which takes a few minutes to
build.
"""

import os
import shutil
from importlib.util import find_spec
from pathlib import Path

import pytest

from scalerqec.certify import _lean as lean

WITHOUT = {"test_derives.py", "test_model.py", "test_rates.py", "test_without_numba.py"}
"""These run without the extra "proofs". The others search for new proofs."""
if find_spec("numba") is None:
    collect_ignore = [
        p.name for p in Path(__file__).parent.glob("test_*.py") if p.name not in WITHOUT
    ]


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
