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
_IMPORT = re.compile(r"^(?:public )?(?:meta )?import (?:all )?([\w.]+)", re.MULTILINE)
_TOO_MUCH = re.compile(
    "object file|unknown module|maximum recursion|stack overflow|out of memory|timeout"
)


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
        sources: Its folder in the package, if the package brings the files along.
        memory: How much of it Lean may use for one text, in MB.
        more: Further files of records, such as one for the texts of an example. A script that has
            such a file adds it with ``dataclasses.replace(library, more=(file,))``.
    """

    name: str
    files: tuple[str, ...]
    records: Path
    project: str = "verified/prob"
    sources: Path | None = None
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
        if self.sources is None:
            return {}
        names = ("lean-toolchain", "lakefile.toml", "lake-manifest.json", f"{self.name}.lean")
        files = [self.sources / name for name in names]
        files += sorted((self.sources / self.name).rglob("*.lean"))
        return {
            p.relative_to(self.sources).as_posix(): p.read_bytes().replace(b"\r\n", b"\n")
            for p in files
        }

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
        place = folder() / fingerprint(text)
        record, file = place / "answer.json", place / "Proof.lean"
        lean = self.find()
        known = not again and record.exists() and file.exists()
        if known and file.read_text(encoding="utf-8") == text:
            try:
                old = Answer(**json.loads(record.read_text(encoding="utf-8")))
            except (ValueError, TypeError):
                old = Answer(False)
            if old.good and lean is None:
                return Answer(True, "", False, old.lean, old.rules, old.day)
            if old.good and lean and (old.lean, old.rules) == (lean.version, lean.rules(text)):
                return old
        if lean is None:
            return None if again else self.record(text)
        place.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8", newline="\n")
        answer = lean.judge(file, theorems)
        if answer.good:
            record.write_text(json.dumps(asdict(answer), indent=1), encoding="utf-8")
        else:
            record.unlink(missing_ok=True)
        return answer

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


@dataclass(frozen=True)
class Installation:
    """Lean with the compiled rules of a library, in the folder `project`."""

    project: Path
    library: Library

    def rules(self, text: str) -> str:
        """A fingerprint of all that a text imports: the files of this repository, directly or not, and the versions of
        Lean and of the packages that have the other files, such as mathlib.
        """
        files, new = dict[str, str](), _IMPORT.findall(text)
        new += [f"{self.library.name}.Given"] * (FROM_OUTSIDE in text)
        while new:
            name = new.pop()
            if name not in files and (own := self._source(name)) is not None:
                files[name] = own
                new += _IMPORT.findall(own)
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

    def run(self, *files: Path, outside: bool = False) -> subprocess.CompletedProcess[str]:
        """Lets Lean read a file. If a part of it is from `outside`, a program in Lean reads it, and it can read several."""
        places = [self.project, self.project.parent / "core"]
        places += sorted((self.project / ".lake/packages").glob("*"))
        path = os.pathsep.join(str(p / ".lake/build/lib/lean") for p in places)
        judge = ["--run", str((self.project / self.library.name / "Given.lean").resolve())]
        return subprocess.run(
            [
                *(tool("lean") or "lean", "-j1", f"-M{self.library.memory}"),
                *(*judge * outside, *(f.name for f in files)),
            ],
            cwd=files[0].parent,
            env={**os.environ, "LEAN_PATH": path, "ELAN_TOOLCHAIN": self.toolchain},
            capture_output=True,
            text=True,
            encoding="utf-8",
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
        if outside:
            good = result.returncode == 0 and result.stdout.strip() == "accepted"
            why = re.search(r"^refused: (.*)", result.stdout, re.DOTALL | re.MULTILINE)
            if good or why:
                return self._answer(good, why[1].strip()[:2000] if why else "", rules=rules)
        used = re.findall(
            r"depends on axioms: \[(.*?)\]|(does not depend on any axioms)", said, re.DOTALL
        )
        axioms = {a for row, _ in used for a in re.split(r",\s*", row.strip()) if a}
        if not outside and result.returncode == 0 and len(used) == theorems and axioms <= AXIOMS:
            return self._answer(True, rules=rules)
        text = _PATH.sub("", said.strip())[:2000]
        errors = re.findall(rf"^{re.escape(file.name)}:\d+:\d+: error.*", said, re.MULTILINE)
        ran = result.returncode == 0 or any(not _TOO_MUCH.search(e) for e in errors)
        ran = ran and not outside  # then only the two words above are an answer
        text = text or f"it ended with the code {result.returncode}"
        return self._answer(False, text, rules=rules, ran=ran)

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
