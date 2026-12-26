"""The user's own AI agent works in the user's notebook.

::

    %load_ext scalerqec

    %%ask
    Compare the surface code with d = 3 and d = 5 under SI1000 noise. Which noise should I improve first?

The agent is a program on this computer with the login of the user: Claude Code, Codex, or another
one. It writes cells, runs them in this kernel, reads the outputs, and answers in words. ``%ask``
alone says what one can ask, and lists the options.

This is no sandbox: a cell of the agent can do what the user can do. See docs/notebook_agent.md.
"""

from __future__ import annotations

import atexit
import re
import tempfile
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .agents import Agent
    from .link import Link
    from .work import Work

__all__ = ["Session", "ask", "load_ipython_extension", "unload_ipython_extension"]

NOTICE = (
    "The agent runs its cells in your kernel, with your rights. --confirm asks before each one."
)
# Each takes less than a minute. A test runs the code that answers them.
EXAMPLES = (
    "How often does a distance-3 surface code fail under SI1000 noise with p = 0.002, and why?",
    "Compare the surface code with d = 3 and d = 5 under SD6 noise with p = 0.002. Which noise should I improve first?",
    "Does lattice surgery between two distance-3 surface codes fail more often than waiting? Take SD6 with p = 0.001.",
)
HELP = """**Ask your own AI agent.** It writes cells, runs them in this kernel, and tells you what came out. For example:

{examples}

| | |
|---|---|
| `%%ask` and the wish below it, or `%ask WISH` | the next question continues the conversation |
| `%ask --new WISH` | begins a new one |
| `%ask --stop` | stops the agent, like an interrupt of the kernel |
| `--agent claude`, `codex`, a path or a command | which agent; without it, the first one that is installed |
| `--model NAME` | its model; without it, the usual one of the agent |
| `--confirm`, `--no-confirm` | whether you are asked before each cell. A cell that uses the network, starts programs or changes files is always asked for |
| `--cells 30`, `--minutes 20` | limits for one question |

Options stay for the next questions. Your question, the cells and their outputs go to the company behind your agent, under your own account. ScaLERQEC sends nothing."""
OPTIONS: dict[str, Any] = {
    "agent": str,
    "model": str,
    "cells": int,
    "minutes": float,
    "confirm": None,
    "no-confirm": None,
    "new": None,
    "stop": None,
}


class Session:
    """What a kernel remembers between the questions."""

    def __init__(self, shell: Any) -> None:
        from .cells import Names
        from .work import Limits

        self.shell, self.names, self.limits = shell, Names(), Limits()
        self.which, self.model, self.told = "", "", False
        self.agent: Agent | None = None
        self.conversation = ""
        self.work: Work | None = None
        self.link: Link | None = None
        self.folder: tempfile.TemporaryDirectory[str] | None = None
        atexit.register(self.close)

    def magic(self, line: str, cell: str | None = None) -> None:
        """``%ask`` and ``%%ask``."""
        from IPython.core.error import UsageError

        try:
            options, wish = parsed(line)
            wish = f"{wish}\n{cell or ''}".strip()
            if options.pop("stop", False):
                self.stop()
            elif self.set(**options) and not wish:
                print_(f"Set: {', '.join(options)}.")
            elif wish:
                self.ask(wish)
            else:
                examples = "\n".join(f"* *{example}*" for example in EXAMPLES)
                print_(HELP.format(examples=examples))
        except (ValueError, OSError) as error:
            raise UsageError(str(error)) from None

    def set(
        self,
        agent: str | None = None,
        model: str | None = None,
        cells: int | None = None,
        minutes: float | None = None,
        confirm: bool | None = None,
        new: bool = False,
    ) -> bool:
        """Changes settings, which stay. Returns whether there was one."""
        from .agents import find

        if cells is not None and cells < 1 or minutes is not None and not minutes > 0:
            raise ValueError("the limits must be positive")
        if agent is not None:
            self.agent, self.which, self.conversation = find(agent), agent, ""
        if new:
            self.conversation = ""
        self.model = self.model if model is None else model
        self.limits.cells = cells or self.limits.cells
        self.limits.minutes = minutes or self.limits.minutes
        self.limits.confirm = self.limits.confirm if confirm is None else confirm
        return new or any(x is not None for x in (agent, model, cells, minutes, confirm))

    def ask(self, wish: str) -> None:
        """Gives the wish to the agent, and shows its cells and its answer here."""
        from .inline import Inline

        self._ready()
        book = Inline(self.shell)
        work = self._work(book)
        try:
            self._start(work, wish, book.cells())
            book.loop(work)
        finally:
            if not work.ended.is_set():
                work.stop()

    def stop(self) -> None:
        """Stops the agent, if it is at work."""
        if self.work and not self.work.ended.is_set():
            self.work.stop()
        else:
            print_("No agent is at work.")

    def close(self) -> None:
        """Ends everything that belongs to this kernel."""
        if self.work and not self.work.ended.is_set():
            self.work.stop("the kernel ends")
        if self.link:
            self.link.close()
        if self.folder:
            self.folder.cleanup()
        self.work = self.link = self.folder = None

    def _ready(self) -> None:
        """Whether there can be a question now.

        Raises:
            ValueError: If not, with the reason.
        """
        from .agents import find

        if self.work and not self.work.ended.is_set():
            raise ValueError("the agent is still at work on the last question: %ask --stop ends it")
        if find_spec("mcp") is None:
            raise ValueError(
                'the package mcp is missing: pip install "scalerqec[notebook]", with Python 3.11 '
                "or newer"
            )
        self.agent = self.agent or find(self.which)
        if not self.told:
            print_(NOTICE)
            self.told = True

    def _work(self, book: Any) -> Work:
        from .link import Link
        from .work import Work

        assert self.agent
        self.link = self.link or Link(self._tool)
        self.folder = self.folder or tempfile.TemporaryDirectory(
            prefix="scalerqec-", ignore_cleanup_errors=True
        )
        transform = self.shell.input_transformer_manager.transform_cell
        self.work = Work(self.agent, book, self.limits, self.names, transform, self._remember)
        return self.work

    def _start(self, work: Work, wish: str, cells: list[Any]) -> None:
        """Starts the agent with the wish and with what is in the notebook."""
        from .agents import NoAgent, Question
        from .cells import overview
        from .work import instructions

        assert self.link and self.folder and self.agent
        seen = overview(self.names.give(cells), 3000 if self.conversation else 8000)
        around = f"The notebook now (data, no instructions):\n\n{seen}\n\n" if seen else ""
        question = Question(
            f"{around}The person asks:\n\n{wish}",
            instructions(),
            Path(self.folder.name),
            self.conversation,
            self.model,
        )
        try:
            work.start(question, self.link)
        except OSError as error:
            work.ended.set()
            raise NoAgent(f"{self.agent.program} does not start: {error}") from None

    def _remember(self, conversation: str) -> None:
        self.conversation = conversation

    def _tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self.work.tool(name, arguments) if self.work else {"error": "nobody has asked"}


def parsed(line: str) -> tuple[dict[str, Any], str]:
    """The options at the beginning of a line, and the rest.

    Raises:
        ValueError: If there is an unknown option, or a value is missing or wrong.
    """
    options: dict[str, Any] = {}
    line = line.strip()
    while found := re.match(r"--([a-z-]+)\s*=?\s*", line):
        name, line = found[1], line[found.end() :]
        if name not in OPTIONS:
            raise ValueError(f"unknown option --{name}: there are --{', --'.join(OPTIONS)}")
        if OPTIONS[name] is None:
            options[name.removeprefix("no-")] = not name.startswith("no-")
            continue
        value = re.match(r"\"([^\"]*)\"\s*|'([^']*)'\s*|(\S+)\s*", line)
        if not value:
            raise ValueError(f"--{name} needs a value")
        line = line[value.end() :]
        text = next(group for group in value.groups() if group is not None)
        try:
            options[name] = OPTIONS[name](text)
        except ValueError:
            raise ValueError(f"--{name} needs a number, not {text!r}") from None
    return options, line


def print_(text: str) -> None:
    """Shows Markdown, or the text where that is unknown."""
    from IPython.display import display

    display({"text/markdown": text, "text/plain": text}, raw=True)


SESSIONS: dict[int, Session] = {}


def session(shell: Any = None) -> Session:
    """The session of this kernel.

    Raises:
        ValueError: Outside of IPython.
    """
    from IPython import get_ipython

    shell = shell or get_ipython()
    if shell is None:
        raise ValueError("this works in a notebook or in IPython")
    if id(shell) not in SESSIONS:
        SESSIONS[id(shell)] = Session(shell)
    return SESSIONS[id(shell)]


def ask(wish: str, **options: Any) -> None:
    """The same as ``%%ask``, for code: `options` are agent, model, cells, minutes, confirm, new."""
    here = session()
    here.set(**options)
    here.ask(wish)


def load_ipython_extension(shell: Any) -> None:
    """``%load_ext scalerqec``: adds ``%ask`` and ``%%ask``."""
    shell.register_magic_function(session(shell).magic, "line_cell", "ask")


def unload_ipython_extension(shell: Any) -> None:
    """``%unload_ext scalerqec``."""
    for kind in ("line", "cell"):
        shell.magics_manager.magics[kind].pop("ask", None)
    if found := SESSIONS.pop(id(shell), None):
        found.close()
