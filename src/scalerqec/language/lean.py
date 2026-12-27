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
members of the library, the package brings such records along.

A record belongs to the files that its text imports, directly or not, and to the versions of Lean and of its packages. If one of
them changes, Lean is asked again. Other files of the rules do not matter.

A refusal is not kept, and no refusal is only that Lean could not run: then `Answer.ran` is false.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from functools import cached_property
from pathlib import Path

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
_AT_ONCE = 100
"""So many texts go through one run of Lean."""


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
    """

    good: bool
    text: str = ""
    here: bool = False
    lean: str = ""
    rules: str = ""
    day: str = ""
    ran: bool = True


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
    """

    name: str
    files: tuple[str, ...]
    records: Path
    project: str = "verified/prob"
    sources: Path | Callable[[], dict[str, bytes]] | None = None
    memory: int = 3500
    more: tuple[Path, ...] = ()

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
        if named and places == [Path(named)] and len(found[places[0]]) == len(self.files):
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
            if len(missing) < len(self.files):
                how = f"'lake build {self.name}' in {self.project} goes on"
                if place != places[0]:
                    how = "'scalerqec lean' says how to go on"
                return f"the rules are compiled only in part, so Lean cannot check it: {how}"
        return f"{ABSENT} ({_ELSEWHERE})"

    def _missing(self, project: Path) -> list[str]:
        """The files that are not compiled there."""
        built = project / ".lake/build/lib/lean" / self.name
        return [f for f in self.files if not (built / f"{f}.olean").exists()]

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

    def ask(self, text: str, theorems: int, *, again: bool = False) -> Answer | None:
        """The answer for a text with so many theorems. None if Lean cannot be used, and there is no record.

        A record is believed as it is. With `again` it is not read, and Lean checks the text now.
        """
        return self.ask_all([(text, theorems)], again=again)[0]

    def ask_all(
        self, texts: Sequence[tuple[str, int]], *, again: bool = False
    ) -> list[Answer | None]:
        """The answers for several texts, each with its number of theorems. See `ask`.

        Texts that import the same go through one run of Lean, which has to load the rules only once. Each of them is read as
        if it were alone, so a text that is refused does not matter for the others.
        """
        lean = self.find()
        found: dict[tuple[str, int], Answer | None] = {}
        new: dict[Path, tuple[str, int]] = {}
        for text, theorems in dict.fromkeys(texts):
            place = folder() / fingerprint(text)
            old = None if again else self._kept(place, text, lean)
            if old is None and lean is None and not again:
                old = self.record(text)
            found[text, theorems] = old
            if old is None and lean is not None:
                place.mkdir(parents=True, exist_ok=True)
                (place / "Proof.lean").write_text(text, encoding="utf-8", newline="\n")
                new[place / "Proof.lean"] = text, theorems
        if lean is not None:
            for file, answer in lean.judge_all({file: number for file, (_, number) in new.items()}):
                record = file.with_name("answer.json")
                if answer.good:
                    record.write_text(json.dumps(asdict(answer), indent=1), encoding="utf-8")
                else:
                    record.unlink(missing_ok=True)
                found[new[file]] = answer
        return [found[text] for text in texts]

    @staticmethod
    def _kept(place: Path, text: str, lean: Installation | None) -> Answer | None:
        """The answer that this computer has kept, if it is still good for these rules."""
        record, file = place / "answer.json", place / "Proof.lean"
        if not (record.exists() and file.exists() and file.read_text(encoding="utf-8") == text):
            return None
        try:
            old = Answer(**json.loads(record.read_text(encoding="utf-8")))
        except (ValueError, TypeError):
            return None
        if old.good and lean is None:
            return Answer(True, "", False, old.lean, old.rules, old.day)
        if old.good and lean and (old.lean, old.rules) == (lean.version, lean.rules(text)):
            return old
        return None

    def record(self, text: str) -> Answer | None:
        """The record that Lean has accepted this text, here or elsewhere. Lean is not started."""
        place = folder() / fingerprint(text)
        try:
            if (place / "Proof.lean").read_text(encoding="utf-8") == text:
                old = Answer(**json.loads((place / "answer.json").read_text(encoding="utf-8")))
                if old.good:
                    return old
        except (OSError, ValueError, TypeError):
            pass  # there is none, or it is damaged
        for file in (self.records, *self.more):
            given = json.loads(file.read_text(encoding="utf-8"))
            if rules := given["proved"].get(place.name):
                return Answer(True, "", False, given["lean"], rules, given["day"])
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
        proved, versions, day = {}, set(), ""
        for text, answer in answers.items():
            if answer is None or not (answer.good and answer.here):
                raise ValueError(
                    f"Lean does not accept\n{text}\n{answer.text if answer else ABSENT}"
                )
            proved[fingerprint(text)] = answer.rules
            versions.add(answer.lean)
            day = max(day, answer.day)
        (version,) = versions
        whole = {"lean": version, "day": day, "proved": dict(sorted(proved.items()))}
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
            files = [f / name for f in (self.project, self.project.parent / "core")]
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

    def _command(self, *words: str) -> tuple[list[str], dict[str, str]]:
        """Lean with these words, and its environment."""
        places = [self.project, self.project.parent / "core"]
        places += sorted((self.project / ".lake/packages").glob("*"))
        path = os.pathsep.join(str(p / ".lake/build/lib/lean") for p in places)
        start = [tool("lean") or "lean", "-j1", f"-M{self.library.memory}"]
        return [*start, *words], {
            **os.environ,
            "LEAN_PATH": path,
            "ELAN_TOOLCHAIN": self.toolchain,
        }

    def run(self, *files: Path, outside: bool = False) -> subprocess.CompletedProcess[str]:
        """Lets Lean read a file. If a part of it is from `outside`, a program in Lean reads it, and it can read several."""
        judge = ["--run", str((self.project / self.library.name / "Given.lean").resolve())]
        command, env = self._command(*judge * outside, *(f.name for f in files))
        return subprocess.run(
            command, cwd=files[0].parent, env=env, capture_output=True, text=True, encoding="utf-8"
        )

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
        text = _PATH.sub("", said.strip())[:2000]
        errors = re.findall(rf"^{re.escape(file.name)}:\d+:\d+: error.*", said, re.MULTILINE)
        ran = code == 0 or any(not _TOO_MUCH.search(e) for e in errors)
        text = text or f"it ended with the code {code}"
        return self._answer(False, text, rules=rules, ran=ran)

    def judge_all(self, files: dict[Path, int]) -> Iterator[tuple[Path, Answer]]:
        """`judge` for several files, each with its number of theorems. The answers come as soon as they are there."""
        groups: dict[tuple[str, ...], list[Path]] = {}
        for file in files:
            text = file.read_text(encoding="utf-8")
            alone = (str(file),) * (FROM_OUTSIDE in text)
            groups.setdefault((*IMPORT.findall(text), *alone), []).append(file)
        for left in groups.values():
            while left:
                done, crowded = 0, []
                if len(left) > 1:
                    for file, said, code in self._session(left[:_AT_ONCE]):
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

    def _session(self, files: list[Path]) -> Iterator[tuple[Path, str, int]]:
        """One run of Lean for files with the same imports: what it says about each. It ends early if Lean does."""
        root = files[0].parents[1]
        names = {f.relative_to(root).as_posix(): f for f in files}
        command, env = self._command("--run", str(_SEVERAL), *names)
        pipe, none = subprocess.PIPE, subprocess.DEVNULL
        try:
            lean = subprocess.Popen(
                command, cwd=root, env=env, stdout=pipe, stderr=none, encoding="utf-8"
            )
        except OSError:
            return
        with lean:
            assert lean.stdout
            try:
                for name, line in zip(names, lean.stdout, strict=False):
                    said = json.loads(line)
                    if said["file"] != name:
                        return
                    yield names[name], said["said"], int(said["wrong"])
            except ValueError:  # the last line is not complete
                return
            finally:
                lean.kill()

    def _answer(self, good: bool, text: str = "", *, rules: str = "", ran: bool = True) -> Answer:
        return Answer(good, text, True, self.version, rules, str(date.today()), ran)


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


def fingerprint(text: str) -> str:
    """The name under which a text is kept."""
    return hashlib.sha256(text.encode()).hexdigest()[:24]
