"""Asks Lean, and keeps its answers.

The rules are projects in Lean, one for each `Library`. They have to be compiled once, and the first of these places counts where
they are:

1. the folder in the environment variable ``SCALERQEC_LEAN``, such as ``verified/prob`` in a checkout. With
   ``SCALERQEC_LEAN=off``, Lean is never started;
2. their folder in the checkout from which this package runs, after ``lake build`` there;
3. ``.scalerqec/lean`` in the home directory, after ``scalerqec lean --build``: see `scalerqec.language.build`. The name of the
   folder there has a fingerprint of the files, so the rules of another version are never used.

A proof that Lean has accepted is kept in a folder: the one in ``SCALERQEC_PROOFS``, or one in the home directory. Whoever has this
folder, but not Lean, sees "proof recorded, not checked here". For the programs of the documentation, and for small
members of the library, the package brings such records along. They are used with Lean, too, so nobody waits for what is
already known: ``x.proof.check()`` lets the Lean of this computer check it.

A record belongs to the files that its text imports, directly or not, and to the versions of Lean and of its packages. If one of
them changes, Lean is asked again. Other files of the rules do not matter.

In a notebook Lean stays for some minutes, so that the next proof does not wait until the rules are loaded again: see
`scalerqec.language.stay`.

If Lean needs longer than `PATIENCE`, a line on the error output says that it is at work. Whatever stops the caller, such as Ctrl-C,
stops Lean, too.

A refusal is not kept, and no refusal is only that Lean could not run: then `Answer.ran` is false.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, suppress
from dataclasses import asdict, dataclass, replace
from datetime import date
from functools import cache, cached_property, partial
from pathlib import Path
from queue import Empty, SimpleQueue
from tempfile import TemporaryFile
from threading import Event, Thread, Timer, get_ident
from time import monotonic, sleep
from typing import IO

from . import stay

AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
"""The three standard axioms. A proof that uses another one does not count."""
ABSENT = "there is no Lean here to check it"
FROM_OUTSIDE = "-- From here on, this text is not from ScaLERQEC."
"""After this line stands a proof that somebody else has written. ``Given.lean`` reads such a text."""

_ELSEWHERE = "'scalerqec lean' says how to get it"
_PATH = re.compile(r"(?:[A-Za-z]:|(?<![\w.]))[\\/](?:[^\\/\s'\"]+[\\/]+)+")
IMPORT = re.compile(r"^(?:public )?(?:meta )?import (?:all )?([\w.]+)", re.MULTILINE)
_TOO_MUCH = re.compile(
    "object file|unknown module|maximum recursion|stack overflow|out of memory|excessive memory|timeout"
    "|`decide` failed for"  # if a statement is wrong, it says "`decide` proved that the proposition ... is false"
)
_SEVERAL = Path(__file__).with_name("Several.lean")
_DECODERS = "src/scalerqec/written/lean"
"""The logic of the decoders in the repository. In a package, a project has all files that it needs."""
_AT_ONCE = 100
"""So many texts go through one run of Lean."""
PATIENCE = 3.0
"""After so many seconds, people read that Lean is at work."""
_LONG = 20
"""A record says how many seconds Lean needed, if it were so many."""
_STEP = 0.1
"""How often somebody who waits for Lean looks for Ctrl-C, in seconds. On Windows, it does not end a wait."""


@dataclass(frozen=True)
class Answer:
    """What Lean says about a text.

    Attributes:
        good: Whether every theorem of the text is proved.
        text: What Lean says, if not.
        here: Whether Lean itself was asked on this computer.
        lean: The version of Lean.
        rules: A fingerprint of the files that the text imports. See `Installation.rules`.
        day: When it was checked.
        ran: Whether Lean has checked the text to the end. If not, `text` says what was in the way.
        seconds: How long this took, or 0 if nobody knows. The first text of a run has the time to load the rules, too.
    """

    good: bool
    text: str = ""
    here: bool = False
    lean: str = ""
    rules: str = ""
    day: str = ""
    ran: bool = True
    seconds: float = 0


@dataclass(frozen=True)
class Library:
    """Files with rules, in Lean: they give a statement its meaning, and prove the checker right.

    Attributes:
        name: The library, such as ``LogicalQ``, and the folder of its files.
        files: The files that a text can depend on, without ``.lean``.
        records: Fingerprints of texts that are proved, and of what they import, for people without Lean.
        project: Its folder in the repository.
        sources: Its folder in the package, if the package brings the files along. Or a function that gives them, by their
            names, such as in a checkout.
        memory: How much of it one run of Lean may use, in MB. A text that does not get enough of it because of others in the
            same run is read again alone.
        more: Further files of records, such as one for the texts of an example. A script that has
            such a file adds it with ``dataclasses.replace(library, more=(file,))``.
        others: The files of other folders that a text can import, each with its folder.
    """

    name: str
    files: tuple[str, ...]
    records: Path
    project: str = "verified/prob"
    sources: Path | Callable[[], dict[str, bytes]] | None = None
    memory: int = 3500
    more: tuple[Path, ...] = ()
    others: tuple[str, ...] = ()

    def look(self) -> Installation | str:
        """Lean with these rules, or why it cannot be used."""
        named = os.environ.get("SCALERQEC_LEAN")
        if named == "off":
            return ABSENT
        places = [Path(__file__).parents[3] / self.project]
        if named and ((Path(named) / f"{self.name}.lean").exists() or not _project(Path(named))):
            places = [Path(named)]  # otherwise it is the folder of another library
        elif self.sources:
            places.append(self.place)
        found = {p: self._missing(p) for p in places}
        if named and places == [Path(named)] and len(found[places[0]]) == len(self._all):
            raise FileNotFoundError(
                f"SCALERQEC_LEAN is {named}, but the rules of {self.name} are not compiled there. "
                f"Run 'lake build {self.name}' in {self.project}, and give the path of this folder"
            )
        if tool("lean") is None:
            return f"{ABSENT} ({_ELSEWHERE})"
        for place, missing in found.items():
            if not missing:
                return Installation(place, self)
        for place, missing in found.items():
            if len(missing) < len(self._all):
                how = f"'lake build {self.name}' in {self.project} goes on"
                if place != places[0]:
                    how = "'scalerqec lean' says how to go on"
                return f"the rules are compiled only in part, so Lean cannot check it: {how}"
        return f"{ABSENT} ({_ELSEWHERE})"

    @property
    def _all(self) -> list[str]:
        """All files that a text can import, each with its folder."""
        return [*(f"{self.name}/{f}" for f in self.files), *self.others]

    def _missing(self, project: Path) -> list[str]:
        """The files that are not compiled there."""
        built = project / ".lake/build/lib/lean"
        return [f for f in self._all if not (built / f"{f}.olean").exists()]

    @cached_property
    def texts(self) -> dict[str, bytes]:
        """The files of the project in the package, by their names there, without what Lean makes of them."""
        if not isinstance(self.sources, Path):
            return self.sources() if self.sources else {}
        all_of_them = (p.relative_to(self.sources) for p in self.sources.rglob("*.lean"))
        names = ["lean-toolchain", "lakefile.toml", "lake-manifest.json"]
        names += sorted(p.as_posix() for p in all_of_them if p.parts[0] != ".lake")
        return {n: (self.sources / n).read_bytes().replace(b"\r\n", b"\n") for n in names}

    @property
    def place(self) -> Path:
        """Where the project is compiled for this version of the package, outside a checkout."""
        seen = hashlib.sha256(b"\0".join(k.encode() + b"\0" + v for k, v in self.texts.items()))
        return builds() / f"{self.name}-{seen.hexdigest()[:12]}"

    def find(self) -> Installation | None:
        """Lean with these rules, if it is here."""
        found = self.look()
        return found if isinstance(found, Installation) else None

    def ask(
        self, text: str, theorems: int, *, again: bool = False, name: str = "a proof"
    ) -> Answer | None:
        """The answer for a text with so many theorems. None if Lean cannot be used, and there is no record.

        A record is believed as it is. With `again` it is not read, and Lean checks the text now. See `ask_all`.
        """
        return self.ask_all([(text, theorems)], again=again, names=[name])[0]

    def ask_all(
        self,
        texts: Sequence[tuple[str, int]],
        *,
        again: bool = False,
        here: bool = False,
        names: Sequence[str] = (),
    ) -> list[Answer | None]:
        """The answers for several texts, each with its number of theorems. See `ask`.

        Texts that import the same go through one run of Lean, which has to load the rules only once. Each of them is read as
        if it were alone, so a text that is refused does not matter for the others.

        Args:
            texts: What Lean reads, and how many theorems this has to prove.
            again: No record is read, and Lean checks all of them now.
            here: Only what Lean says on this computer counts, now or earlier. The records of the package are not read: whoever
                writes these records needs this.
            names: What the texts are, such as "the proof of Surface", for the line that says that Lean is at work.
        """
        lean = self.find()
        found: dict[tuple[str, int], Answer | None] = {}
        new: dict[Path, tuple[str, int]] = {}
        for text, theorems in dict.fromkeys(texts):
            place = folder() / fingerprint(text)
            old = None if again else self._kept(place, text, lean)
            if old is None and not (again or here):
                old = self.shipped(text, lean)
            found[text, theorems] = old
            if old is None and lean is not None:
                place.mkdir(parents=True, exist_ok=True)
                if _read(place / "Proof.lean") != text:  # else another Lean may just read it
                    _write(place / "Proof.lean", text)
                new[place / "Proof.lean"] = text, theorems
        if lean is not None and new:
            files = {file: number for file, (_, number) in new.items()}
            what, seconds = f"{len(new)} proofs", 0.0
            if len(new) == 1:
                (asked,) = new.values()
                what = dict(zip(texts, names)).get(asked, "a proof")
                seconds = old.seconds if (old := self.record(asked[0])) else 0
            with _at_work(what, seconds), closing(lean.judge_all(files)) as answers:
                start = monotonic()
                for file, said in answers:
                    now = monotonic()
                    answer = replace(said, seconds=round(now - start, 1))
                    record, start = file.with_name("answer.json"), now
                    if answer.good:
                        _write(record, json.dumps(asdict(answer), indent=1))
                    else:
                        _when_free(partial(record.unlink, missing_ok=True))
                    found[new[file]] = answer
        return [found[text] for text in texts]

    @staticmethod
    def _kept(place: Path, text: str, lean: Installation | None) -> Answer | None:
        """The answer that this computer has kept, if it is good. If `lean` is here, it has to be for the same rules."""
        if _read(place / "Proof.lean") != text:
            return None
        try:
            old = Answer(**json.loads(_read(place / "answer.json") or ""))
        except (ValueError, TypeError):  # there is none, or it is damaged
            return None
        if old.good and lean is None:
            return replace(old, text="", here=False)
        if old.good and lean and (old.lean, old.rules) == (lean.version, lean.rules(text)):
            return old
        return None

    def record(self, text: str) -> Answer | None:
        """The record that Lean has accepted this text, here or elsewhere. Lean is not started."""
        return self._kept(folder() / fingerprint(text), text, None) or self.shipped(text)

    def shipped(self, text: str, lean: Installation | None = None) -> Answer | None:
        """The record that came with the package. If `lean` is here, it has to be for the same rules and the same version."""
        name = fingerprint(text)
        for file in (self.records, *self.more):
            given = json.loads(file.read_text(encoding="utf-8"))
            if (rules := given["proved"].get(name)) and (
                lean is None or (given["lean"], rules) == (lean.version, lean.rules(text))
            ):
                took = given.get("seconds", {}).get(name, 0)
                return Answer(True, "", False, given["lean"], rules, given["day"], seconds=took)
        return None

    @cached_property
    def names(self) -> dict[str, str]:
        """What has a record and a name, such as ``Surface(3)`` in Python, and the fingerprint of its text."""
        files = [
            json.loads(file.read_text(encoding="utf-8")) for file in (self.records, *self.more)
        ]
        return {name: text for given in files for name, text in given.get("names", {}).items()}

    def write(
        self,
        file: Path,
        answers: Mapping[str, Answer | None],
        names: Mapping[str, str] | None = None,
    ) -> None:
        """Writes a file of records for people without Lean: `records`, or one of `more`.

        Args:
            file: It is replaced.
            answers: What Lean says about each text. It must accept all of them, on this computer.
            names: Some of these texts, by what people write in Python to get them. See the attribute `names`.
        """
        proved, long, versions, day = {}, {}, set(), ""
        for text, answer in answers.items():
            if answer is None or not (answer.good and answer.here):
                raise ValueError(
                    f"Lean does not accept\n{text}\n{answer.text if answer else ABSENT}"
                )
            proved[fingerprint(text)] = answer.rules
            if answer.seconds >= _LONG:
                long[fingerprint(text)] = round(answer.seconds)
            versions.add(answer.lean)
            day = max(day, answer.day)
        (version,) = versions
        whole = {"lean": version, "day": day, "proved": dict(sorted(proved.items()))}
        if long:
            whole["seconds"] = dict(sorted(long.items()))
        if names:
            whole["names"] = {name: fingerprint(text) for name, text in names.items()}
        file.write_text(json.dumps(whole, indent=1) + "\n", encoding="utf-8", newline="\n")


@dataclass(frozen=True)
class Installation:
    """Lean with the compiled rules of a library, in the folder `project`."""

    project: Path
    library: Library

    def rules(self, text: str) -> str:
        """A fingerprint of all that a text imports: the files of this repository, directly or not, and the versions of
        Lean and of the packages that have the other files, such as mathlib.
        """
        files, new = dict[str, str](), IMPORT.findall(text)
        new += [f"{self.library.name}.Given"] * (FROM_OUTSIDE in text)
        while new:
            name = new.pop()
            if name not in files and (own := self._source(name)) is not None:
                files[name] = own
                new += IMPORT.findall(own)
        parts = [self.toolchain, *self._packages, *(f"{k}\0{files[k]}" for k in sorted(files))]
        return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]

    def _source(self, module: str) -> str | None:
        """The text of a file of this repository."""
        if module not in self._sources:
            name = module.replace(".", "/") + ".lean"
            places = (
                self.project,
                self.project.parent / "core",
                self.project.parents[1] / _DECODERS,
            )
            files = [f / name for f in places]
            found = next((f for f in files if f.exists()), None)
            self._sources[module] = found.read_text(encoding="utf-8") if found else None
        return self._sources[module]

    @cached_property
    def _sources(self) -> dict[str, str | None]:
        return {}

    @cached_property
    def _packages(self) -> list[str]:
        """The packages from elsewhere, each with its revision."""
        manifest = self.project / "lake-manifest.json"
        packages = json.loads(manifest.read_text(encoding="utf-8"))["packages"]
        return sorted(f"{p['name']} {p['rev']}" for p in packages if "rev" in p)

    @cached_property
    def toolchain(self) -> str:
        """The version of Lean as its installer names it."""
        return (self.project / "lean-toolchain").read_text(encoding="utf-8").strip()

    @property
    def version(self) -> str:
        """Such as ``v4.29.1``."""
        return self.toolchain.split(":")[-1]

    @property
    def _built(self) -> str:
        """When the rules were compiled the last time. A Lean that has loaded others does not count any more."""
        built = self.project / ".lake/build/lib/lean"
        files = (built / f"{f}.olean" for f in self.library._all)
        return str(max((f.stat().st_mtime_ns for f in files if f.exists()), default=0))

    def _command(self, *words: str) -> tuple[list[str], dict[str, str]]:
        """Lean with these words, and its environment."""
        places = [self.project, self.project.parent / "core"]
        places += sorted((self.project / ".lake/packages").glob("*"))
        path = os.pathsep.join(str(p / ".lake/build/lib/lean") for p in places)
        lean = itself(tool("lean") or "lean", self.toolchain)
        start = [lean, "-j1", f"-M{self.library.memory}"]
        return [*start, *words], {
            **os.environ,
            "LEAN_PATH": path,
            "ELAN_TOOLCHAIN": self.toolchain,
        }

    def run(self, *files: Path, outside: bool = False) -> subprocess.CompletedProcess[str]:
        """Lets Lean read a file. If a part of it is from `outside`, a program in Lean reads it, and it can read several."""
        judge = ["--run", str((self.project / self.library.name / "Given.lean").resolve())]
        command, env = self._command(*judge * outside, *(f.name for f in files))
        return run_lean(command, files[0].parent, env)

    def judge(self, file: Path, theorems: int) -> Answer:
        """Whether Lean accepts every one of the theorems in a file, with the standard axioms only."""
        text = file.read_text(encoding="utf-8")
        outside, rules = FROM_OUTSIDE in text, self.rules(text)
        try:
            result = self.run(file, outside=outside)
        except OSError as error:
            return self._answer(False, f"Lean does not start: {error.strerror}", ran=False)
        said = result.stdout + result.stderr
        if not outside:
            return self._verdict(file, theorems, said, result.returncode)
        good = result.returncode == 0 and result.stdout.strip() == "accepted"
        why = re.search(r"^refused: (.*)", result.stdout, re.DOTALL | re.MULTILINE)
        if good or why:  # only these two words are an answer
            return self._answer(good, why[1].strip()[:2000] if why else "", rules=rules)
        text = _PATH.sub("", said.strip())[:2000]
        text = text or f"it ended with the code {result.returncode}"
        return self._answer(False, text, rules=rules, ran=False)

    def _verdict(self, file: Path, theorems: int, said: str, code: int) -> Answer:
        """What it means that Lean `said` this about a file, and ended with this code."""
        rules = self.rules(file.read_text(encoding="utf-8"))
        used = re.findall(
            r"depends on axioms: \[(.*?)\]|(does not depend on any axioms)", said, re.DOTALL
        )
        axioms = {a for row, _ in used for a in re.split(r",\s*", row.strip()) if a}
        if code == 0 and len(used) == theorems and axioms <= AXIOMS:
            return self._answer(True, rules=rules)
        # each message with all its lines: that the memory was not enough can stand in the third one
        place = rf"^{re.escape(file.name)}:\d+:\d+: "
        messages = re.split(rf"(?={place})", said, flags=re.MULTILINE)
        errors = [m for m in messages if re.match(rf"{place}error", m)]
        text = _PATH.sub("", said[said.index(errors[0]) if errors else 0 :].strip())[:2000]
        ran = code == 0 or any(not _TOO_MUCH.search(e) for e in errors)
        text = text or f"it ended with the code {code}"
        return self._answer(False, text, rules=rules, ran=ran)

    def judge_all(self, files: dict[Path, int]) -> Generator[tuple[Path, Answer], None, None]:
        """`judge` for several files, each with its number of theorems. The answers come as soon as they are there."""
        groups: dict[tuple[str, ...], list[Path]] = {}
        for file in files:
            text = file.read_text(encoding="utf-8")
            alone = (str(file),) * (FROM_OUTSIDE in text)
            groups.setdefault((*IMPORT.findall(text), *alone), []).append(file)
        for imports, left in groups.items():
            outside = str(left[0]) in imports
            while left:
                done, crowded = 0, []
                if len(left) > 1 or (stay.on() and not outside):
                    with closing(self._session(left[:_AT_ONCE])) as answers:
                        for file, said, code in answers:
                            done += 1
                            answer = self._verdict(file, files[file], said, code)
                            if answer.ran:
                                yield file, answer
                            else:
                                crowded.append(file)  # what is too much here can be possible alone
                if not done:  # there is only one, or Lean ends while it reads the first one
                    done, crowded = 1, left[:1]
                for file in crowded:
                    yield file, self.judge(file, files[file])
                left = left[done:]

    def _session(self, files: list[Path]) -> Generator[tuple[Path, str, int], None, None]:
        """One run of Lean for files with the same imports: what it says about each. It ends early if Lean does."""
        if stay.on():
            command, env = self._command("--run", str(_SEVERAL))
            imports = IMPORT.findall(files[0].read_text(encoding="utf-8"))
            while files and (found := stay.ask(command, env, imports, self._built, files[0])):
                yield files[0], found["said"], int(found["wrong"])
                files = files[1:]
            if len(files) < 2:
                return
        root = files[0].parents[1]
        names = {f.relative_to(root).as_posix(): f for f in files}
        command, env = self._command("--run", str(_SEVERAL), *names)
        try:
            with _Running(command, root, env, subprocess.PIPE, subprocess.DEVNULL) as running:
                for name, line in zip(names, _lines(running.start()), strict=False):
                    said = json.loads(line)
                    if said["file"] != name:
                        return
                    yield names[name], said["said"], int(said["wrong"])
        except (OSError, ValueError):  # it does not start, or the last line is not complete
            return

    def _answer(self, good: bool, text: str = "", *, rules: str = "", ran: bool = True) -> Answer:
        return Answer(good, text, True, self.version, rules, str(date.today()), ran)


class _Running:
    """A run of Lean, which ends with a `with` block at the latest, also if Ctrl-C ends this block.

    A thread starts and stops it. Ctrl-C ends whatever the main thread does, and this can be the start of Lean, too: then nobody would know
    what to stop.
    """

    def __init__(
        self,
        command: list[str],
        place: Path,
        env: dict[str, str],
        out: int | IO[str],
        errors: int | IO[str],
        into: int | None = None,
    ) -> None:
        self._begun: SimpleQueue[subprocess.Popen[str] | BaseException] = SimpleQueue()
        self._over: SimpleQueue[None] = SimpleQueue()

        def run() -> None:
            try:
                lean = subprocess.Popen(
                    command,
                    cwd=place,
                    env=env,
                    stdin=into,
                    stdout=out,
                    stderr=errors,
                    encoding="utf-8",
                )
            except BaseException as error:
                self._begun.put(error)
                return
            self._begun.put(lean)
            self._over.get()
            lean.kill()
            lean.wait()

        self._thread = Thread(target=run, daemon=True)

    def __enter__(self) -> _Running:
        return self

    def start(self) -> subprocess.Popen[str]:
        self._thread.start()
        lean = self._begun.get()
        if isinstance(lean, BaseException):
            raise lean
        return lean

    def __exit__(self, *_: object) -> None:
        self._over.put(None)
        with suppress(RuntimeError):  # Ctrl-C came before the thread
            self._thread.join()


def run_lean(
    command: list[str],
    place: Path,
    env: dict[str, str],
    seconds: float | None = None,
    stop: Event | None = None,
) -> subprocess.CompletedProcess[str]:
    """Runs Lean to its end. Ctrl-C and the stop button of Jupyter stop it at once. On Windows, they do not stop `subprocess.run`.

    Args:
        command: What to start: Lean `itself`, else it goes on after a stop.
        place: The folder in which it runs.
        env: Its environment.
        seconds: It is stopped after this time.
        stop: Only the main thread sees Ctrl-C. So it stops a run in another thread with this, and the exit code is not 0 then.

    Raises:
        OSError: It does not start.
        subprocess.TimeoutExpired: It was stopped after so many `seconds`.
    """
    with (
        TemporaryFile("w+", encoding="utf-8") as said,
        TemporaryFile("w+", encoding="utf-8") as errors,
    ):
        with _Running(command, place, env, said, errors) as running:
            lean, start = running.start(), monotonic()
            # not `wait` with a time: on Windows, Ctrl-C does not end this before Python 3.12
            while lean.poll() is None and not (stop and stop.is_set()):
                if seconds is not None and monotonic() - start > seconds:
                    raise subprocess.TimeoutExpired(command, seconds)
                sleep(_STEP / 10)
        said.seek(0)
        errors.seek(0)
        return subprocess.CompletedProcess(command, lean.returncode, said.read(), errors.read())


def _lines(lean: subprocess.Popen[str]) -> Iterator[str]:
    """What it prints, line by line. A thread reads it, because Ctrl-C does not end the reading on Windows."""
    lines: SimpleQueue[str | None] = SimpleQueue()

    def read() -> None:
        assert lean.stdout
        with lean.stdout:
            for line in lean.stdout:
                lines.put(line)
        lines.put(None)

    Thread(target=read, daemon=True).start()
    while True:
        try:
            line = lines.get(timeout=_STEP)
        except Empty:
            continue
        if line is None:
            return
        yield line


@contextmanager
def _at_work(what: str, seconds: float) -> Iterator[None]:
    """Says that Lean checks `what`, if this takes longer than `PATIENCE`. In a terminal, the line disappears at the end.

    Args:
        what: Such as "the proof of Surface".
        seconds: How long it took the last time, or 0.
    """
    about = ""
    if seconds >= 90:
        about = f", about {round(seconds / 60)} minutes"
    elif seconds >= _LONG:
        about = f", about {round(seconds, -1):.0f} seconds"
    line, out, said = f"Lean checks {what}{about} ...", sys.stderr, list[str]()

    def write(text: str) -> None:
        said.append(text)
        out.write(text)
        out.flush()

    timer = Timer(PATIENCE, write, [line])
    timer.daemon = True
    if out is not None:
        timer.start()
    end = "stopped"
    try:
        yield
        end = "done"
    finally:
        timer.cancel()
        if out is not None:
            timer.join()
        if said:
            write(f"\r{' ' * len(line)}\r" if out.isatty() else f" {end}\n")


@cache
def itself(lean: str, toolchain: str) -> str:
    """On Windows, the ``lean`` of the installer elan is a program that starts Lean and waits. If somebody stops it, Lean goes on.
    So this is the path of Lean itself.
    """
    if os.name != "nt":
        return lean
    try:
        asked = subprocess.run(
            [lean, "--print-prefix"],
            env={**os.environ, "ELAN_TOOLCHAIN": toolchain},
            capture_output=True,
            encoding="utf-8",
        )
    except OSError:
        return lean
    found = Path(asked.stdout.strip()) / "bin" / "lean.exe"
    return str(found) if asked.returncode == 0 and found.exists() else lean


def _project(folder: Path) -> bool:
    """Whether this is the folder of a project in Lean."""
    return any((folder / f"lakefile.{end}").exists() for end in ("toml", "lean"))


def tool(name: str) -> str | None:
    """The path of ``lean`` or ``lake``, also if its installer is not in the path of this shell."""
    return shutil.which(name) or shutil.which(name, path=str(Path.home() / ".elan" / "bin"))


def builds() -> Path:
    """Where ``scalerqec lean --build`` compiles the rules."""
    return Path.home() / ".scalerqec" / "lean"


def folder() -> Path:
    """Where proofs are kept."""
    named = os.environ.get("SCALERQEC_PROOFS")
    return Path(named) if named else Path.home() / ".scalerqec" / "proofs"


def _read(file: Path) -> str | None:
    """What is in a file, or None."""
    try:
        return file.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None


def _write(file: Path, text: str) -> None:
    """Writes a file in one step: nobody finds a half of it, neither another program nor after Ctrl-C."""
    new = file.with_name(f"{file.name}-{os.getpid()}-{get_ident()}")
    try:
        new.write_text(text, encoding="utf-8", newline="\n")
        _when_free(partial(new.replace, file))
    finally:
        new.unlink(missing_ok=True)


def _when_free(change: Callable[[], object]) -> None:
    """Changes a file. On Windows this is an error as long as another program reads it, so it waits for that."""
    end = monotonic() + 5
    while True:
        try:
            change()
            return
        except PermissionError:
            if monotonic() > end:
                raise
            sleep(_STEP / 10)


def fingerprint(text: str) -> str:
    """The name under which a text is kept."""
    return hashlib.sha256(text.encode()).hexdigest()[:24]
