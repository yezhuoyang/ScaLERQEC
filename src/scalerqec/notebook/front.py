"""The way for JupyterLab and Notebook 7: the agent writes real cells, and the kernel stays free.

The extension in `lab/` puts a bar below the notebook. It and this module talk over a comm, a channel
that Jupyter has for such things. All pages that show the notebook hear every message, so each one
says which page it is for.

Without the extension nobody answers, and the agent works inside the cell of the user, see `inline`.
"""

from __future__ import annotations

import itertools
import shutil
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
from typing import Any

from .cells import DONE, FAILED, NOT_RUN, STOPPED, Cell
from .work import interrupt_kernel

TARGET = "scalerqec:notebook"


class Pages:
    """The open pages with the extension.

    `heard` gets what the user does in the bar, in a thread of its own.
    """

    def __init__(self, heard: Callable[[dict[str, Any]], None]) -> None:
        from comm import create_comm

        self.heard = heard
        self.known: set[str] = set()
        self.waiting: dict[int, SimpleQueue[dict[str, Any]]] = {}
        self.numbers = itertools.count(1)
        self.comm = create_comm(target_name=TARGET, data={})
        self.comm.on_msg(self._got)

    def send(self, page: str, do: str, **what: Any) -> None:
        """Tells a page something, and does not wait."""
        self.comm.send({"page": page, "do": do, **what})

    def ask(self, page: str, do: str, given_up: Event, seconds: float | None, **what: Any) -> Any:
        """Lets a page do something, and returns its answer. Not for the thread that runs cells.

        Raises:
            ConnectionError: If there is no answer in this time, or `given_up` is set.
            RuntimeError: If the page cannot do it.
        """
        number, box = next(self.numbers), SimpleQueue[dict[str, Any]]()
        self.waiting[number] = box
        self.send(page, do, number=number, **what)
        try:
            while seconds is None or seconds > 0:
                with suppress(Empty):
                    answer = box.get(timeout=0.5)
                    if "error" in answer:
                        raise RuntimeError(answer["error"])
                    return answer
                if given_up.is_set():
                    raise ConnectionError("this question has ended")
                seconds = None if seconds is None else seconds - 0.5
            raise ConnectionError("the page of the notebook does not answer. Was it closed?")
        finally:
            self.waiting.pop(number, None)

    def close(self) -> None:
        """Takes the bars away."""
        self.comm.close()

    def _got(self, message: dict[str, Any]) -> None:
        data = message["content"]["data"]
        if "number" in data:
            if box := self.waiting.get(data["number"]):
                box.put(data)
            return
        self.known.add(data["page"])
        Thread(target=self.heard, args=(data,), name="scalerqec-heard", daemon=True).start()


class Live:
    """The book for one question, on one page."""

    def __init__(self, pages: Pages, page: str, title: str, running: Callable[[], str]) -> None:
        self.pages, self.page, self.title, self.running = pages, page, title, running
        self.closed = Event()

    def begin(self, wish: str, cell: str) -> bool:
        """Shows the question, or finds the cell in which it was asked.

        Returns False if its answer is there already.
        """
        text = "" if cell else f"**You ask:** {wish}"
        return not self._ask("begin", text=text, cell=cell)["answered"]

    def cells(self) -> list[Cell]:
        """All cells of the notebook, as they are now."""
        return [_cell(data) for data in self._ask("read")["cells"]]

    def add(self, kind: str, source: str) -> Cell:
        """A new cell below the last one of this question."""
        return Cell(self._ask("add", kind=kind, source=source)["cell"], kind, source)

    def change(self, cell: Cell, source: str) -> None:
        """Another source for a cell of the agent."""
        self._ask("change", cell=cell.id, source=source)

    def allowed(self, cell: Cell, reasons: list[str]) -> bool:
        """Asks in the bar, and waits for the user."""
        about = f"This cell {' and '.join(reasons)}." if reasons else "The next cell is ready."
        return bool(self._ask("confirm", None, cell=cell.id, text=about)["yes"])

    def run(self, cell: Cell) -> None:
        """Runs the cell as if the user did it."""
        answer = self._ask("run", None, cell=cell.id)
        cell.outputs = answer["outputs"]
        errors = [x for x in cell.outputs if x.get("output_type") == "error"]
        if errors:
            stopped = errors[-1].get("ename") == "KeyboardInterrupt"
            cell.state = STOPPED if stopped else FAILED
        else:  # without an error it is not run if a cell before it has failed meanwhile
            cell.state = DONE if answer["ok"] else NOT_RUN

    def interrupt(self, cell: Cell) -> None:
        """Stops this cell, but never one of the user that is running instead."""
        self.pages.send(self.page, "give_up", cell=cell.id)
        if self.running() in ("", cell.id):
            interrupt_kernel()

    def pictures(self, cell: Cell) -> list[str]:
        """The pictures of a cell, as PNG in base 64."""
        return [x.replace("\n", "") for x in self._ask("pictures", cell=cell.id)["pictures"]]

    def show(self, status: str) -> None:
        """Another status for the bar."""
        self.pages.send(self.page, "status", text=status)

    def close(self, answer: str, error: str, status: str) -> None:
        """The answer becomes a text cell, and the bar is free for the next question."""
        self.closed.set()
        text = f"**{self.title} answers:**\n\n{answer}" if answer else ""
        with suppress(Exception):  # the kernel ends, and nobody hears it
            self.pages.send(self.page, "close", answer=text, error=error, status=status)

    def _ask(self, do: str, seconds: float | None = 30, **what: Any) -> Any:
        return self.pages.ask(self.page, do, self.closed, seconds, **what)


def _cell(data: dict[str, Any]) -> Cell:
    state = "was run" if data["count"] else NOT_RUN
    if any(x.get("output_type") == "error" for x in data["outputs"]):
        state = FAILED
    kind = data["kind"]
    own = data["own"]
    return Cell(data["cell"], kind, data["source"], own, state=state, outputs=data["outputs"])


def install(folder: Path | None = None) -> Path:
    """Copies the extension to where JupyterLab looks for it, and returns the place.

    ``pip install scalerqec`` does this in its own environment. It is needed if JupyterLab runs in
    another one. `folder` is one of those that ``jupyter --paths`` lists under "data"; without it, the
    one of the user.
    """
    if folder is None:
        from jupyter_core.paths import jupyter_data_dir

        folder = Path(jupyter_data_dir())
    place = folder / "labextensions" / "@scalerqec" / "notebook"
    shutil.copytree(Path(__file__).parent / "lab", place, dirs_exist_ok=True)
    return place


def origin(shell: Any) -> tuple[str, str]:
    """The page from which the running cell was sent, and the cell, as far as they are known."""
    parent = shell.get_parent() if hasattr(shell, "get_parent") else {}
    page = parent.get("header", {}).get("session")
    return str(page or ""), str(parent.get("metadata", {}).get("cellId") or "")
