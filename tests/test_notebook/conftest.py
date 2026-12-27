"""A kernel and an agent for the tests: `fake_agent.py`, which does what the question says."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

try:
    import ipykernel  # noqa: F401
    import mcp.server  # noqa: F401
    from IPython.core.interactiveshell import InteractiveShell
except ImportError:  # they need the extra notebook. A skip in this file would end the whole run
    collect_ignore_glob = ["test_*.py"]
else:
    from scalerqec import notebook
    from scalerqec.notebook import work

FAKE = Path(__file__).with_name("fake_agent.py")


def program(folder: Path, name: str) -> str:
    """A command with this name that starts the fake agent, as npm would install it."""
    folder.mkdir(exist_ok=True)
    if os.name == "nt":
        file = folder / f"{name}.cmd"
        file.write_text(f'@"{sys.executable}" "{FAKE}" %*\n')
    else:
        file = folder / name
        file.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
        file.chmod(0o755)
    return str(file)


@pytest.fixture
def agent(tmp_path, monkeypatch):
    """The path of a program named "claude", and what it got: `got()`."""
    log = tmp_path / "log.json"
    monkeypatch.setenv("FAKE_AGENT_LOG", str(log))
    monkeypatch.setenv("PYTHONPATH", work._path())
    path = program(tmp_path / "bin", "claude")
    monkeypatch.setenv("SCALERQEC_AGENT", path)
    return SimpleNamespace(
        path=path,
        folder=tmp_path / "bin",
        got=lambda: json.loads(log.read_text("utf-8")),
    )


class Person:
    """Somebody in front of IPython: runs cells, and sees `shown`."""

    def __init__(self, shell):
        self.shell, self.shown = shell, []
        self.publish = shell.display_pub.publish

        def publish(data, *_, **options):
            self.shown.append(data.get("text/markdown") or data.get("text/plain", ""))

        shell.display_pub.publish = publish

    def run(self, source):
        return self.shell.run_cell(source, store_history=True)

    def ask(self, *steps, line=""):
        """Asks the fake agent, and returns all that was shown."""
        self.shown.clear()
        self.run(f"%%ask {line}\n{json.dumps(steps)}").raise_error()
        return "\n".join(self.shown)

    @property
    def session(self):
        return notebook.session(self.shell)


@pytest.fixture
def person(agent):
    """An empty IPython in this process, with the fake agent."""
    InteractiveShell.clear_instance()
    shell = InteractiveShell.instance()
    shell.run_line_magic("load_ext", "scalerqec")
    found = Person(shell)
    found.run(f'%ask --agent "{agent.path}"').raise_error()
    yield found
    shell.run_line_magic("unload_ext", "scalerqec")
    InteractiveShell.clear_instance()
