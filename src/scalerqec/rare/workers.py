"""Worker processes that leave the user's script alone, and end with it.

On Windows and macOS, Python starts a process by importing the main script again. A script without
`if __name__ == "__main__":` would then start all its work once more in every worker. The jobs of
this package are functions of the package, so the workers need the script only if the decoder, or a
condition for discarding shots, is defined in it.

Python ends the workers when the script is over, but not when it is killed: they would wait for the
next job for ever, each with a circuit, a decoder and tables in memory.

Python writes all that a new process needs into a pipe, and waits until it has been read. If the
process has died before, as it does if the memory is full or if it cannot import the script, this is
for ever, unless it fits into the pipe (4 kB on Windows). So a worker gets only the way to its
state, and a thread hands over the state itself. These threads take turns: on Windows, a pipe
refuses a second one while the first one still writes.
"""

from __future__ import annotations

import os
import pickle
import signal
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import context, parent_process
from multiprocessing.queues import SimpleQueue
from threading import Lock, Thread
from types import ModuleType
from typing import Any

_lock = Lock()  # sys.modules belongs to all threads


class _Process(context.SpawnProcess):
    def start(self) -> None:
        with _lock:
            script, sys.modules["__main__"] = sys.modules["__main__"], ModuleType("__main__")
            try:
                super().start()
            finally:
                sys.modules["__main__"] = script


class _Context(context.SpawnContext):
    """Hands over the state to every process that it makes."""

    def __init__(self, state: Any):
        self._state = pickle.dumps(state)
        self._process = context.SpawnProcess if _needs_script(self._state) else _Process
        self.states = self.SimpleQueue()
        self._turn = Lock()

    def Process(self, *arguments: Any, **named: Any) -> context.SpawnProcess:
        Thread(target=self._hand_over, daemon=True).start()
        return self._process(*arguments, **named)

    def _hand_over(self) -> None:
        try:
            with self._turn:
                self.states.put(self._state)
        except OSError:  # nobody is left to read it
            pass


def _needs_script(state: bytes) -> bool:
    return b"__main__" in state


def start(count: int, set_up: Callable[[Any], None], state: Any) -> ProcessPoolExecutor:
    """`count` processes, each of which calls set_up(state) before its first job.

    A job is submitted as run(function, …).
    """
    processes = _Context(state)
    return ProcessPoolExecutor(count, processes, _begin, (set_up, processes.states))


def _begin(set_up: Callable[[Any], None], states: SimpleQueue) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    Thread(target=_end_with_parent, daemon=True).start()
    set_up(pickle.loads(states.get()))


def _end_with_parent() -> None:
    parent_process().join()
    os._exit(1)  # the whole process, whatever its other threads do


def run(function: Callable, *arguments: Any) -> Any:
    """``function(*arguments)``, in a worker.

    Ctrl+C reaches all processes of a terminal: it ends the jobs, but not a worker that waits for
    one.
    """
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        return function(*arguments)
    finally:
        signal.signal(signal.SIGINT, before)


def broken(state: Any) -> RuntimeError:
    """What to tell the user when a process has ended before its job was done."""
    if _needs_script(pickle.dumps(state)):
        return RuntimeError(
            "a worker process could not start, or ended while it worked, as if the memory was "
            "full. The decoder or a condition of `postselect` is defined in the main script, so "
            "every worker "
            'imports this script: put its work under `if __name__ == "__main__":`, or move the '
            "definition into a file of its own. In a notebook only the second way works"
        )
    return RuntimeError(
        "a worker process ended before its work was done, perhaps because the memory is full: try "
        "fewer workers"
    )
