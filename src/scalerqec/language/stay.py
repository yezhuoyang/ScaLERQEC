"""A Lean that stays: only the first text has to wait until the rules are loaded.

To load the rules of LogicalQ and what they need of mathlib takes 10 to 20 seconds, and most proofs need less than that. So in a
notebook Lean stays for `IDLE` seconds after a text, and reads the next one that imports the same at once. The first text does not
wait for it: a Lean of its own reads it, while the other one loads the rules. Each text is read as if it were alone. In a script::

    from scalerqec.language.stay import staying

    with staying():
        for x in programs:
            print(x.proof.check())

The variable ``SCALERQEC_LEAN_STAY`` has another number of seconds, or 0. For several programs, such as AI agents that try many
proofs, ``scalerqec lean --stay`` starts a Lean that all of them use, until nobody has asked it for a while.

A Lean that stays keeps 1 to 3 GB of memory. There is at most one, or `MOST` in the common one. On Windows nobody can compile the
rules as long as it has them: `scalerqec.language.build.build` ends it first.
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from multiprocessing import ProcessError
from multiprocessing.connection import Client, Connection, Listener
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, RLock, Thread, Timer
from time import monotonic, sleep
from typing import Any

IDLE = 300.0
"""So many seconds Lean stays in a notebook."""
MOST = 2
"""So many of them the common one has at most, each with other rules."""
_wanted: list[float] = []


@contextmanager
def staying(seconds: float = IDLE) -> Iterator[None]:
    """In this block Lean stays, and ends with it."""
    _wanted.append(seconds)
    try:
        yield
    finally:
        _wanted.pop()
        if not _wanted:
            OWN.close()


def seconds() -> float:
    """How long a Lean stays after a text. 0 if it does not."""
    if _wanted:
        return _wanted[-1]
    with suppress(KeyError, ValueError):
        return max(0.0, float(os.environ["SCALERQEC_LEAN_STAY"]))
    return IDLE if "ipykernel" in sys.modules else 0.0


class Open:
    """One Lean, which has loaded some rules and waits for the next text."""

    def __init__(self, command: Sequence[str], env: Mapping[str, str]) -> None:
        from .lean import _lines, _Running

        self.busy = Lock()
        self.used = monotonic()
        into = subprocess.PIPE
        self._running = _Running([*command], Path.home(), {**env}, into, subprocess.DEVNULL, into)
        self._lean = self._running.start()
        self._lines = _lines(self._lean)

    def ask(self, file: Path) -> dict[str, Any] | None:
        """What Lean says about a text, as ``Several.lean`` writes it. None if it has ended."""
        assert self._lean.stdin
        try:
            self._lean.stdin.write(f"{file.absolute().as_posix()}\n")
            self._lean.stdin.flush()
            found: dict[str, Any] = json.loads(next(self._lines))
        except (OSError, ValueError, StopIteration):
            self.close()
            return None
        except BaseException:  # Ctrl-C: it would go on with this text
            self.close()
            raise
        self.used = monotonic()
        return found

    @property
    def here(self) -> bool:
        """Whether it still runs."""
        return self._lean.poll() is None

    def close(self) -> None:
        """Ends it, also in the middle of a text."""
        self._running.__exit__()


class Pool:
    """Some of them, each with other rules. The one that nobody has asked for the longest time makes room for a new one."""

    def __init__(self, most: int) -> None:
        self.most = most
        self._open: dict[str, Open] = {}
        self._reading: dict[Path, Open] = {}
        self._change = RLock()
        self._timer: Timer | None = None

    def ask(
        self,
        command: Sequence[str],
        env: Mapping[str, str],
        imports: Sequence[str],
        built: str,
        file: Path,
        idle: float,
        wait: bool = True,
    ) -> dict[str, Any] | None:
        """What Lean says about a file, or None if it has ended or has no time: then a Lean of its own has to read it.

        Args:
            command: Lean with ``Several.lean``.
            env: Its environment.
            imports: What the text imports.
            built: When this was compiled: after a change, another Lean has to load it.
            file: The text.
            idle: So many seconds the Lean stays.
            wait: Whether to wait for a new one to load the rules. Otherwise the answer is None until it has.
        """
        name = "\0".join([*command, env.get("LEAN_PATH", ""), built, *imports])
        with self._change:
            lean = self._open.get(name)
            if lean is None or not lean.here:
                if not self._room(name):
                    return None
                try:
                    lean = self._open[name] = Open(command, env)
                except OSError:
                    return None
                if not wait:
                    lean.busy.acquire()
                    Thread(target=self._load, args=(lean, imports, idle), daemon=True).start()
            if not lean.busy.acquire(blocking=False):
                return None
        self._reading[file] = lean
        try:
            return lean.ask(file)
        finally:
            self._reading.pop(file, None)
            lean.busy.release()
            self._later(idle)

    def stop(self, file: Path) -> None:
        """Nobody waits for the answer about this file any more: the Lean that reads it ends."""
        if lean := self._reading.get(file):
            lean.close()

    def _load(self, lean: Open, imports: Sequence[str], idle: float) -> None:
        """Lets it read a text that only imports the rules."""
        try:
            with TemporaryDirectory() as place:
                file = Path(place) / "Rules.lean"
                file.write_text("".join(f"import {x}\n" for x in imports), encoding="utf-8")
                lean.ask(file)
        finally:
            lean.busy.release()
            self._later(idle)

    def _room(self, name: str) -> bool:
        """Whether there is room for one more. If not, the oldest one that has nothing to do ends."""
        self._open.pop(name, None)
        while len(self._open) >= self.most:
            free = [(x.used, n) for n, x in self._open.items() if not x.busy.locked()]
            if not free:
                return False
            self._open.pop(min(free)[1]).close()
        return True

    def _later(self, idle: float, wait: float | None = None) -> None:
        """Ends each one that nobody has asked for `idle` seconds. It looks after `wait` seconds, and again if one still has time."""

        def look() -> None:
            with self._change:
                if self._timer is not timer:
                    return
                left = []
                for name, x in [*self._open.items()]:
                    if x.busy.locked():
                        continue  # who asks it now looks afterwards
                    if (more := idle - (monotonic() - x.used)) > 0.1:
                        left.append(more)
                    else:
                        self._open.pop(name).close()
                if left:
                    self._later(idle, min(left))

        with self._change:
            if self._timer:
                self._timer.cancel()
            timer = self._timer = Timer(idle if wait is None else wait, look)
            timer.daemon = True
            timer.start()

    def close(self) -> None:
        """Ends all of them."""
        with self._change:
            if self._timer:
                self._timer.cancel()
            while self._open:
                self._open.popitem()[1].close()

    def __len__(self) -> int:
        return sum(x.here for x in self._open.values())


OWN = Pool(1)
"""The one of this program."""


# The common one, for several programs


def _place() -> Path:
    from .lean import builds

    return builds() / "stay.json"


def ask(
    command: Sequence[str], env: Mapping[str, str], imports: Sequence[str], built: str, file: Path
) -> dict[str, Any] | None:
    """Asks the common Lean if there is one, and else that of this program if it may stay. See `Pool.ask`."""
    found = _common(
        {
            "command": [*command],
            "env": _part(env),
            "imports": [*imports],
            "built": built,
            "file": str(file),
        }
    )
    if found is not None or not (idle := seconds()):
        return found
    return OWN.ask(command, env, imports, built, file, idle, wait=bool(_wanted))


def on() -> bool:
    """Whether one of them can be asked."""
    return seconds() > 0 or _place().exists()


def _part(env: Mapping[str, str]) -> dict[str, str]:
    return {name: env[name] for name in ("LEAN_PATH", "ELAN_TOOLCHAIN") if name in env}


def _common(question: dict[str, Any]) -> dict[str, Any] | None:
    """The answer of the common one, or None if there is none, or if it has no time."""
    try:
        known = json.loads(_place().read_text(encoding="utf-8"))
        with Client(known["address"], authkey=bytes.fromhex(known["key"])) as line:
            line.send_bytes(json.dumps(question).encode())
            while not line.poll(0.1):  # so that Ctrl-C ends it on Windows, too
                pass
            found: dict[str, Any] | None = json.loads(line.recv_bytes())
            return found
    except (OSError, ValueError, KeyError, EOFError, ProcessError):
        return None


def serve(idle: float = 600.0, most: int = MOST) -> None:
    """The common Lean for all programs of this user, until nobody has asked it for so many seconds.

    Only programs that can read the file with its key reach it, and it is reached only from this computer.
    """
    place, key = _place(), secrets.token_bytes(32)
    if _common({"alive": True}):
        raise ValueError("there is one already. 'scalerqec lean --leave' ends it")
    pool, last, over, busy = Pool(most), [monotonic()], [False], list[str]()

    def answer(line: Connection) -> None:
        with line, suppress(OSError, EOFError, ValueError, KeyError):
            asked = json.loads(line.recv_bytes())
            said: Any = {"alive": True}
            if asked.get("leave"):
                over[0] = True
            elif "file" in asked:
                env = {**os.environ, **_part(asked["env"])}
                file = Path(asked["file"])
                words = asked["command"], env, asked["imports"], asked["built"], file, idle
                found: list[Any] = []
                asks = Thread(target=lambda: found.append(pool.ask(*words)), daemon=True)
                busy.append(asked["file"])
                try:
                    asks.start()
                    while asks.is_alive():
                        if line.poll(0.02):  # whoever has asked has gone
                            pool.stop(file)
                            return
                finally:
                    busy.pop()
                    last[0] = monotonic()
                said = found[0] if found else None
            line.send_bytes(json.dumps(said).encode())

    def listen(to: Listener) -> None:
        while not over[0]:
            with suppress(OSError, EOFError, ProcessError):  # also a key that is not ours
                Thread(target=answer, args=(to.accept(),), daemon=True).start()

    with Listener(None, authkey=key) as to:
        place.parent.mkdir(parents=True, exist_ok=True)
        # nobody finds it before all is written
        new = place.with_name(f"{place.name}.{os.getpid()}")
        new.touch(mode=0o600)
        new.write_text(json.dumps({"address": to.address, "key": key.hex()}), encoding="utf-8")
        new.replace(place)
        try:
            Thread(target=listen, args=(to,), daemon=True).start()
            while not over[0] and (busy or monotonic() - last[0] < idle):
                sleep(0.2)
        finally:
            place.unlink(missing_ok=True)
            pool.close()


def leave() -> bool:
    """Ends the common one. False if there is none."""
    found = _common({"leave": True}) is not None
    _place().unlink(missing_ok=True)
    return found
