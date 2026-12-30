"""The tests that run Lean need Lean itself and the compiled library, which takes a few minutes to
build.
"""

import _thread
import json
import os
import shutil
import subprocess
import sys
import time
from importlib.util import find_spec
from pathlib import Path
from threading import Thread

import pytest

from scalerqec.certify import _lean as lean

WITHOUT = {
    "test_derives.py",
    "test_distances.py",
    "test_every_distance.py",
    "test_every_lower.py",
    "test_every_memory.py",
    "test_lean.py",
    "test_model.py",
    "test_rates.py",
    "test_without_numba.py",
}
"""These run without the extra "proofs". The others search for new proofs."""
if find_spec("numba") is None:
    collect_ignore = [
        p.name for p in Path(__file__).parent.glob("test_*.py") if p.name not in WITHOUT
    ]


HERE = Path(__file__).parent
REQUIRE = lean.require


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


class StandIn:
    """``stand_in.py`` in the place of ``lean``, with the answers of the real one in ``answers.json``."""

    def __init__(self, folder: Path, real: str | None) -> None:
        self.folder, self.real, self.log = folder, real, folder / "asked"
        self.log.mkdir(exist_ok=True)
        self.answers = json.loads((HERE / "answers.json").read_text(encoding="utf8"))

    def gives(self, case: str) -> None:
        """From now on it has these answers, and no others."""
        for old in self.folder.glob("*.json"):
            old.unlink()
        for module, answer in self.answers[case].items():
            file = self.folder / f"{module}.json"
            file.write_text(json.dumps(answer), encoding="utf8")

    def calls(self) -> list[dict]:
        """How it was called since the last time."""
        files = sorted(self.log.glob("*.json"))  # their names begin with the time
        found = [json.loads(file.read_text(encoding="utf8")) for file in files]
        for file in files:
            file.unlink()
        return found

    def asked(self) -> list[str]:
        """The modules that it had to check since the last time."""
        return [call["module"] for call in self.calls()]


@pytest.fixture
def only_searches(monkeypatch):
    """Both ends come from the searches, as for a circuit with more detectors."""
    monkeypatch.setattr("scalerqec.certify._syndromes.MOST", 0)


@pytest.fixture
def stand_in(tmp_path_factory, monkeypatch):
    """Everything but Lean itself is real: the search, the files, how the program is called, and what
    is read from its answers."""
    folder = tmp_path_factory.mktemp("stand_in")
    real = shutil.which("lean") or shutil.which("lean", path=str(Path.home() / ".elan" / "bin"))
    python = f'"{sys.executable}" -I -S "{HERE / "stand_in.py"}"'
    if os.name == "nt":
        (folder / "lean.cmd").write_text(f"@{python} %*\n")
    else:
        (folder / "lean").write_text(f'#!/bin/sh\nexec {python} "$@"\n')
        (folder / "lean").chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("STAND_IN", str(folder))
    monkeypatch.setenv("SCALERQEC_LERPROOF", str(lean.SOURCES))
    monkeypatch.delenv("LEAN_NAT_MAX_SIZE", raising=False)
    monkeypatch.setattr(lean, "require", REQUIRE)
    return StandIn(folder, real)


@pytest.fixture
def press_stop(stand_in, monkeypatch):
    """Does some work until Lean reads a certain module, and presses the stop button of Jupyter then.

    On Windows this button calls `interrupt_main`, and neither `subprocess.run` nor a wait for a thread sees it.
    """
    started, pressed = [], []

    class Popen(subprocess.Popen):
        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            started.append(self)

    def press(module):
        call = f'"module": "{module}"'
        while not any(call in f.read_text(encoding="utf8") for f in stand_in.log.glob("*.json")):
            time.sleep(0.01)
        pressed.append(time.monotonic())
        _thread.interrupt_main()

    def work_until(module, work):
        monkeypatch.setattr(subprocess, "Popen", Popen)
        Thread(target=press, args=(module,), daemon=True).start()
        with pytest.raises(KeyboardInterrupt):
            work()
        assert time.monotonic() - pressed[0] < 10  # it needs a tenth of a second
        assert started and all(program.returncode is not None for program in started)

    return work_until
