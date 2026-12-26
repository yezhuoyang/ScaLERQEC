"""The agents that can work in a notebook: how each one is started, and what its messages mean.

Each is a command line program of the user, with the user's own login. It gets the tools of the
notebook and nothing else, as far as its options allow it.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import sys
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

from .link import VARIABLE

PAGE = "https://yezhuoyang.github.io/ScaLERQEC/notebook_agent.html"
SERVER: dict[str, Any] = {
    "command": sys.executable,
    "args": ["-P", "-m", "scalerqec.notebook.bridge"],
}


class News(NamedTuple):
    """One thing that an agent has reported.

    `kind` is "conversation" (its number, to go on later), "says" (words on the way), "does" (the
    name of a tool), "cost" (an estimate in dollars), "error" (which an answer can still follow),
    "broken" (it is no use to go on) or "answer".
    """

    kind: str
    text: str


class NoAgent(ValueError):
    """There is no agent, or it cannot be started. The message says what to do."""


@dataclass
class Question:
    """What an agent gets."""

    wish: str
    instructions: str
    folder: Path  # an empty one of our own, in which it is started
    conversation: str = ""  # of the last question, to go on with
    model: str = ""
    env: dict[str, str] = field(default_factory=dict)

    def file(self, name: str, text: str) -> str:
        """Writes a file for the agent and returns its path."""
        path = self.folder / name
        path.write_text(text, encoding="utf-8")
        return str(path)


class Agent:
    """Any program, given as a command with places for the files.

    ``{config}`` is replaced by the path of a file with the MCP server, in the form that most
    clients read, and ``{prompt}`` by that of a file with the question. Without ``{prompt}`` the
    question goes to its standard input. All that it prints is its answer, and every question
    begins a new conversation.
    """

    title: ClassVar[str] = "The agent"
    lines: ClassVar[bool] = False  # whether it prints one JSON object per line

    def __init__(self, program: str) -> None:
        self.program = program

    def start(self, question: Question) -> tuple[list[str], str]:
        """The command, and what goes to its standard input."""
        text = f"{question.instructions}\n\n{question.wish}"
        places = {"{config}": question.file("mcp.json", _servers(SERVER))}
        if "{prompt}" in self.program:
            places["{prompt}"], text = question.file("prompt.md", text), ""
        words = [word.strip("\"'") for word in shlex.split(self.program, posix=os.name != "nt")]
        for place, path in places.items():
            words = [word.replace(place, path) for word in words]
        return [shutil.which(words[0]) or words[0], *words[1:]], text

    def read(self, message: dict[str, Any]) -> Iterator[News]:
        """What a line of its output means."""
        yield from ()

    def explain(self, error: str) -> str:
        """An error of the agent, in words that help."""
        return error


class Claude(Agent):
    """Claude Code: https://code.claude.com/docs/en/cli-reference."""

    title = "Claude"
    lines = True

    def start(self, question: Question) -> tuple[list[str], str]:
        """The command, and the wish, which goes to its standard input."""
        question.env.update(
            CLAUDE_CODE_DISABLE_CLAUDE_MDS="1",
            CLAUDE_CODE_DISABLE_AUTO_MEMORY="1",
            CLAUDE_CODE_DISABLE_ARTIFACT="1",
            CLAUDE_CODE_DISABLE_BACKGROUND_TASKS="1",
            ENABLE_CLAUDEAI_MCP_SERVERS="false",
        )
        command = [
            self.program,
            "-p",
            *("--output-format", "stream-json", "--verbose"),
            "--restricted",  # no settings, hooks and plugins of the user
            "--strict-mcp-config",
            *("--mcp-config", question.file("mcp.json", _servers({**SERVER, "alwaysLoad": True}))),
            *("--tools", ""),  # none of its own
            "--disable-slash-commands",
            *("--permission-mode", "dontAsk"),
            *("--allowedTools", "mcp__notebook__*"),
            *("--system-prompt-file", question.file("instructions.md", question.instructions)),
        ]
        if question.model:
            command += ["--model", question.model]
        if question.conversation:
            command += ["--resume", question.conversation]
        return command, question.wish

    def read(self, message: dict[str, Any]) -> Iterator[News]:
        """What a line of ``--output-format stream-json`` means."""
        kind = message.get("type")
        if kind == "system" and message.get("subtype") == "init":
            yield News("conversation", str(message.get("session_id", "")))
            for server in message.get("mcp_servers", []):
                if server.get("name") == "notebook" and server.get("status") == "failed":
                    yield News("broken", "the tools of the notebook did not start")
        elif kind == "assistant" and not message.get("error"):
            for part in message.get("message", {}).get("content", []):
                if part.get("type") == "text" and part["text"].strip():
                    yield News("says", part["text"])
                elif part.get("type") == "tool_use":
                    yield News("does", str(part.get("name", "")).rpartition("__")[2])
        elif kind == "result":
            if message.get("total_cost_usd"):
                yield News("cost", f"{message['total_cost_usd']:.6f}")
            text = str(message.get("result") or "")
            if message.get("is_error") or message.get("subtype") != "success":
                yield News("error", text or str(message.get("subtype") or "it failed"))
            else:
                yield News("answer", text)

    def explain(self, error: str) -> str:
        """An error, with what to do if the login or the version is the reason."""
        if re.search(r"not logged in|/login|authentication|invalid api key", error, re.IGNORECASE):
            return (
                "Claude Code is not logged in. Open a terminal, start `claude`, log in, and ask "
                "again. If your login is in a settings file of Claude Code, such as one for Amazon "
                "Bedrock: it is not used here, because all settings of the user are left out, so "
                f"that no hooks and plugins run. A command of your own can use them: see {PAGE}"
            )
        if "unknown option" in error:
            return f"This version of Claude Code is too old: run `claude update`. It says: {error}"
        return error


class Codex(Agent):
    """Codex: https://learn.chatgpt.com/docs/non-interactive-mode."""

    title = "Codex"
    lines = True

    def __init__(self, program: str) -> None:
        super().__init__(program)
        self.last = ""

    def start(self, question: Question) -> tuple[list[str], str]:
        """The command, and the text for its standard input: at first with the instructions."""
        settings: dict[str, Any] = {
            "approval_policy": "never",
            "web_search": "disabled",
            "features.shell_tool": False,
            "features.view_image": False,
            "features.multi_agent": False,
            "features.apps": False,
            "features.hooks": False,
            "skills.include_instructions": False,
            "mcp_servers.notebook.command": SERVER["command"],
            "mcp_servers.notebook.args": SERVER["args"],
            "mcp_servers.notebook.env_vars": [VARIABLE, "PYTHONPATH", "PYTHONUTF8"],
            "mcp_servers.notebook.required": True,
            "mcp_servers.notebook.startup_timeout_sec": 60,
            "mcp_servers.notebook.tool_timeout_sec": 120,
            "mcp_servers.notebook.default_tools_approval_mode": "approve",
        }
        command = [
            self.program,
            *("exec", "--json", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check"),
            *("--sandbox", "read-only", "-C", str(question.folder)),
        ]
        for name, value in settings.items():
            command += ["-c", f"{name}={_toml(value)}"]
        if question.model:
            command += ["--model", question.model]
        self.last = ""
        if question.conversation:
            return [*command, "resume", question.conversation, "-"], question.wish
        return [*command, "-"], f"{question.instructions}\n\n{question.wish}"

    def read(self, message: dict[str, Any]) -> Iterator[News]:
        """What a line of ``--json`` means."""
        kind, item = message.get("type"), message.get("item") or {}
        if kind == "thread.started":
            yield News("conversation", str(message.get("thread_id", "")))
        elif kind == "item.started" and item.get("type") == "mcp_tool_call":
            yield News("does", str(item.get("tool", "")))
        elif kind == "item.completed" and item.get("type") == "agent_message":
            self.last = str(item.get("text", ""))
            yield News("says", self.last)
        elif kind == "turn.completed":
            yield News("answer", self.last)
        elif kind == "turn.failed":
            yield News("error", str((message.get("error") or {}).get("message") or "it failed"))
        elif kind == "error":  # perhaps it tries again
            yield News("error", str(message.get("message") or "it failed"))

    def explain(self, error: str) -> str:
        """An error, with what to do if the login or the version is the reason."""
        if re.search(r"\b401\b|not logged in|codex login|unauthorized", error, re.IGNORECASE):
            return "Codex is not logged in. Run `codex login` in a terminal, and ask again."
        if "unexpected argument" in error:
            return f"This version of Codex is too old, please update it. It says: {error}"
        return error


def _servers(server: dict[str, Any]) -> str:
    return json.dumps({"mcpServers": {"notebook": server}})


def _toml(value: Any) -> str:
    """A value for ``-c``. Texts are in single quotes, which every shell on the way leaves alone."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list):
        return "[" + ",".join(map(_toml, value)) + "]"
    if isinstance(value, str):
        return json.dumps(value) if "'" in value else f"'{value}'"
    return str(value)


KNOWN: dict[str, type[Agent]] = {"claude": Claude, "codex": Codex}


def find(which: str = "") -> Agent:
    """The agent with this name, or the first one that is installed.

    `which` is "claude", "codex", the path of one of these programs, or a command with ``{config}``.

    Raises:
        NoAgent: If it is not there.
    """
    which = which or os.environ.get("SCALERQEC_AGENT", "")
    if "{" in which:
        return Agent(which)
    for name, kind in KNOWN.items():
        if which.lower() in ("", name):
            if program := _program(name):
                return kind(program)
        elif Path(which).stem.lower() == name:
            if not Path(which).is_file():
                raise NoAgent(f"there is no file {which}")
            return kind(which)
    if which and which.lower() not in KNOWN:
        raise NoAgent(
            f"unknown agent {which!r}: give claude, codex, the path of one of them, or a command "
            f"with {{config}}, see {PAGE}"
        )
    missing = f"no command `{which.lower()}`" if which else "neither Claude Code nor Codex"
    raise NoAgent(
        f"There is {missing} on this computer, or Jupyter does not find it. Install one and log "
        "in: https://code.claude.com/docs/en/setup or https://learn.chatgpt.com/docs/codex/cli. "
        "If it is installed, give its path: %ask --agent PATH"
    )


def installed() -> dict[str, str]:
    """What to give to `find` for the agents on this computer, and their titles. The usual one is
    the first.
    """
    found: dict[str, str] = {}
    for which in (os.environ.get("SCALERQEC_AGENT", ""), *KNOWN):
        with suppress(NoAgent):
            title = find(which).title if which else ""
            if title and title not in found.values():
                found[which] = title
    return found


def _program(name: str) -> str | None:
    """Where the program is, also if the path of Jupyter lacks the folder of its installer."""
    if found := shutil.which(name):
        return found
    end = ".exe" if os.name == "nt" else ""
    places = [Path.home() / ".local" / "bin" / f"{name}{end}"]
    if name == "claude":  # the one in the extension for VS Code, the newest first
        places += sorted(
            Path.home().glob(
                f".vscode*/extensions/anthropic.claude-code-*/resources/native-binary/claude{end}"
            ),
            key=lambda path: [int(x) for x in re.findall(r"\d+", path.parents[2].name)],
            reverse=True,
        )
    return next((str(path) for path in places if path.is_file()), None)
