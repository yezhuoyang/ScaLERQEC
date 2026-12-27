"""The way that works in every front end: the code of the agent runs inside the cell of the user.

The main thread stays in `Inline.loop` and does what the tools ask for, so the kernel is busy until
the answer is there. What a cell shows is seen by the user at once, and copied for the agent.
"""

from __future__ import annotations

import signal
import sys
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from functools import partial
from queue import Empty, Queue
from threading import Event, Thread
from typing import Any

from IPython.display import display

from .cells import DONE, FAILED, RUNNING, STOPPED, Cell, pictures_of
from .work import Work, interrupt_kernel


class _Job:
    """Something for the main thread. Who has asked for it waits."""

    def __init__(self, what: Callable[[], Any], cell: Cell | None = None) -> None:
        self.what, self.cell, self.done = what, cell, Event()
        self.result: Any = None
        self.error: BaseException | None = None


MOST = 100_000  # letters of one stream that are kept for the agent


class _Copy:
    """A stream that also keeps what is written to it, or its beginning and its end."""

    def __init__(self, stream: Any, name: str, outputs: list[dict[str, Any]]) -> None:
        self.stream, self.name, self.outputs, self.size = stream, name, outputs, 0

    def write(self, text: str) -> int:
        if not self.outputs or self.outputs[-1].get("name") != self.name:
            self.outputs.append({"output_type": "stream", "name": self.name, "text": []})
            self.size = 0
        parts = self.outputs[-1]["text"]
        parts.append(text)
        self.size += len(text)
        if self.size > 2 * MOST:
            whole = "".join(parts)
            parts[:] = [whole[: MOST // 2], "\n... [left out] ...\n", whole[-MOST // 2 :]]
            self.size = MOST
        self.stream.write(text)
        return len(text)

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)


class Inline:
    """The book for one question."""

    def __init__(self, shell: Any) -> None:
        self.shell = shell
        # not SimpleQueue: its get(timeout) waits for ever if a signal comes when the time runs out
        self.jobs: Queue[_Job] = Queue()
        self.now: _Job | None = None  # what the main thread does
        self.sent: deque[Cell] = deque()  # the cells that an interrupt of ours is on its way to
        self.pressed = False  # the user has interrupted the kernel
        self.before = _history(shell)
        self.own: list[Cell] = []
        self.closed = Event()
        self.end = ("", "", "")
        self.status, self.shown = "", ""
        self.line: Any = None

    # For the tools, in other threads

    def cells(self) -> list[Cell]:
        """What the user has run, and the cells of the agent."""
        return [*self.before, *self.own]

    def add(self, kind: str, source: str) -> Cell:
        """A new cell. A text is shown at once, code when it runs."""
        cell = Cell(f"own-{len(self.own)}-{time.monotonic_ns()}", kind, source)
        self.own.append(cell)
        if kind == "markdown":
            self._main(lambda: _show({"text/markdown": source, "text/plain": source}))
        return cell

    def change(self, cell: Cell, source: str) -> None:
        """Nothing yet: the new version is shown when it runs."""

    def allowed(self, cell: Cell, reasons: list[str]) -> bool:
        """Asks the user."""
        return bool(self._main(partial(self._ask, cell, reasons), cell))

    def run(self, cell: Cell) -> None:
        """Lets the main thread run it."""
        self._main(partial(self._run, cell), cell)

    def interrupt(self, cell: Cell) -> None:
        """Stops what the main thread does for this cell, or will do next."""
        self.sent.append(cell)
        interrupt_kernel()

    def pictures(self, cell: Cell) -> list[str]:
        """The pictures of a cell, as PNG in base 64."""
        return pictures_of(cell.outputs)

    def show(self, status: str) -> None:
        """Another status for the line above the cells."""
        self.status = status

    def close(self, answer: str, error: str, status: str) -> None:
        """Ends `loop`."""
        self.end = answer, error, status
        self.closed.set()

    def _main(self, what: Callable[[], Any], cell: Cell | None = None) -> Any:
        """Lets the main thread do it, and waits."""
        job = _Job(what, cell)
        self.jobs.put(job)
        while not job.done.wait(0.5):
            if self.closed.is_set():
                raise ConnectionError("this question has ended")
        if isinstance(job.error, KeyboardInterrupt):
            raise RuntimeError("stopped by you")
        if job.error:
            raise RuntimeError(f"{type(job.error).__name__}: {job.error}")
        return job.result

    # In the main thread

    def loop(self, work: Work) -> None:
        """Works until the question has ended, and shows its end."""
        self.line = display({"text/plain": "..."}, raw=True, display_id=True)
        with self._own_interrupts():
            while not self.closed.is_set():
                self._work()
                if self.pressed:
                    self.pressed = False
                    Thread(target=work.stop, name="scalerqec-stop", daemon=True).start()
        answer, error, self.status = self.end
        self._refresh()
        if answer:
            _show({"text/markdown": answer, "text/plain": answer})
        if error:
            _show({"text/markdown": f"**{work.agent.title}:** {error}", "text/plain": error})
        self._leave_cells()

    @contextmanager
    def _own_interrupts(self) -> Iterator[None]:
        """An interrupt breaks only what `_work` does. So it cannot hit this loop, or what comes next."""

        def heard(*_: Any) -> None:
            ours = [self.sent.popleft() for _ in range(len(self.sent))]
            self.pressed = self.pressed or not ours
            if self.now and (not ours or self.now.cell in ours):
                raise KeyboardInterrupt

        try:
            before = signal.signal(signal.SIGINT, heard)
        except ValueError:  # not in the main thread, where no interrupt comes
            yield
            return
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, before)

    def _work(self) -> None:
        """The next job, if there is one soon."""
        try:
            job = self.jobs.get(timeout=0.1)  # short waits: else Windows keeps an interrupt back
        except Empty:
            self._refresh()
            return
        try:
            self.now = job
            if job.cell and job.cell.excused:  # interrupted before it begins
                raise KeyboardInterrupt
            job.result = job.what()
        except BaseException as error:
            job.error = error
        self.now = None  # no call between the exception and here: Python looks for signals in calls
        job.done.set()

    def _refresh(self) -> None:
        if self.status != self.shown and self.line is not None:
            self.shown = self.status
            self.line.update({"text/plain": self.status}, raw=True)

    def _ask(self, cell: Cell, reasons: list[str]) -> bool:
        _show_code(cell)
        about = f"This cell {' and '.join(reasons)}. " if reasons else ""
        try:
            return input(f"{about}Run it? [y/n] ").strip().lower() in ("y", "yes")
        except (EOFError, NotImplementedError, RuntimeError):  # nobody can answer here
            return False

    def _run(self, cell: Cell) -> None:
        if cell.state == RUNNING:
            _show_code(cell)
        cell.outputs = []
        try:
            with _copied(self.shell, cell.outputs):
                result = self.shell.run_cell(cell.source, store_history=False)
        except KeyboardInterrupt:  # before or after the code
            cell.state = STOPPED
            return
        error = result.error_before_exec or result.error_in_exec
        if error is None:
            cell.state = DONE
            if result.result is not None:
                formats = {"text/plain", "text/markdown"}
                data = self.shell.display_formatter.format(result.result, include=formats)[0]
                page = getattr(result.result, "_repr_html_", None)
                more = {"text/html": ""} if page else {}
                cell.outputs.append({"output_type": "execute_result", "data": {**data, **more}})
            return
        cell.state = STOPPED if isinstance(error, KeyboardInterrupt) else FAILED
        lines = self.shell.InteractiveTB.structured_traceback(
            type(error), error, error.__traceback__
        )
        cell.outputs.append(
            {
                "output_type": "error",
                "ename": type(error).__name__,
                "evalue": str(error),
                "traceback": lines,
            }
        )

    def _leave_cells(self) -> None:
        """Puts the code into cells below, as far as the front end does it.

        VS Code makes a cell of each text, in the wrong order. Others take only the first text.
        """
        manager = getattr(self.shell, "payload_manager", None)
        codes = [cell.source for cell in self.own if cell.kind == "code" and cell.state == DONE]
        if not codes or manager is None or not hasattr(self.shell, "kernel"):
            return
        if "__vsc_ipynb_file__" not in self.shell.user_ns:
            codes = ["\n\n".join(codes)]
        for code in reversed(codes):
            manager.write_payload(
                {"source": "set_next_input", "text": code, "replace": False}, single=False
            )


def _show(data: dict[str, str]) -> None:
    display(data, raw=True)


def _show_code(cell: Cell) -> None:
    fence = "~~~~"
    _show(
        {
            "text/markdown": f"**{cell.name}**\n\n{fence}python\n{cell.source}\n{fence}",
            "text/plain": f"[{cell.name}]\n{cell.source}\n",
        }
    )


@contextmanager
def _copied(shell: Any, outputs: list[dict[str, Any]]) -> Iterator[None]:
    """What is shown meanwhile is also added to the outputs."""
    publisher = shell.display_pub
    publish = publisher.publish
    places: dict[str, dict[str, Any]] = {}  # the outputs that can be updated

    def copy(data: dict[str, Any], *args: Any, **options: Any) -> Any:
        name = (options.get("transient") or {}).get("display_id", "")
        if options.get("update") and name in places:
            places[name]["data"] = dict(data)
        else:
            outputs.append({"output_type": "display_data", "data": dict(data)})
            places[name] = outputs[-1]
        return publish(data, *args, **options)

    streams = sys.stdout, sys.stderr
    publisher.publish = copy
    sys.stdout = _Copy(streams[0], "stdout", outputs)
    sys.stderr = _Copy(streams[1], "stderr", outputs)
    try:
        yield
    finally:
        sys.stdout, sys.stderr = streams
        publisher.publish = publish


def _history(shell: Any) -> list[Cell]:
    """The cells that the user has run in this kernel, as far as IPython remembers them."""
    sources, results = shell.user_ns.get("In", []), shell.user_ns.get("Out", {})
    found = []
    for number, source in enumerate(sources):
        if source.strip() and number < len(sources) - 1:  # the last one is the question
            cell = Cell(f"in-{number}", "code", source, state="was run")
            if number in results:
                with suppress(Exception):  # a broken repr
                    data = {"text/plain": repr(results[number])[:2000]}
                    cell.outputs = [{"output_type": "execute_result", "data": data}]
            found.append(cell)
    return found
