"""Asks Lean, and keeps its answers.

Lean and the rules of LogicalQ are in the repository of ScaLERQEC, in ``verified/prob`` (after ``lake
build LogicalQ`` there). They are used if this package runs from a checkout, or if the environment
variable ``SCALERQEC_LEAN`` has the path of that folder. With ``SCALERQEC_LEAN=off``, Lean is never started.

Every answer is kept in a folder: the one in ``SCALERQEC_PROOFS``, or one in the home directory. Whoever
has this folder, but not Lean, sees "proof recorded, not checked here". For the programs of the
documentation, and for small codes of the library, the package brings such records along. They are in
``proofs.json``, which ``verified/prob/records.py`` writes.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass
from datetime import date
from functools import cached_property
from pathlib import Path

from ._syntax import Text

AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
"""The three standard axioms. A proof that uses another one does not count."""
RULES = (
    *("Kernel", "Circuit", "Derivation", "Gates", "Text", "Loop", "Code", "Certificate", "Block"),
    *("library/Surface", "library/Iceberg"),
)
"""The files that give a statement its meaning, and that prove the checker right."""
RECORDS = Path(__file__).with_name("proofs.json")


@dataclass(frozen=True)
class Answer:
    """What Lean says about a text.

    Attributes:
        good: Whether every theorem of the text is proved.
        text: What Lean says, if not.
        here: Whether Lean itself was asked on this computer.
        lean: The version of Lean.
        rules: A fingerprint of the files with the rules.
        day: When it was checked.
    """

    good: bool
    text: str = ""
    here: bool = False
    lean: str = ""
    rules: str = ""
    day: str = ""


@dataclass(frozen=True)
class Installation:
    """Lean with the compiled rules, in the folder `project`."""

    project: Path

    @classmethod
    def find(cls) -> Installation | None:
        named = os.environ.get("SCALERQEC_LEAN")
        if named == "off":
            return None
        project = Path(named) if named else Path(__file__).parents[3] / "verified" / "prob"
        if (project / ".lake/build/lib/lean/LogicalQ/Gates.olean").exists():
            return cls(project)
        if named:
            raise FileNotFoundError(
                f"SCALERQEC_LEAN is {named}, but the rules of LogicalQ are not compiled there. "
                "Run 'lake build LogicalQ' in verified/prob, and give the path of this folder"
            )
        return None

    @cached_property
    def rules(self) -> str:
        texts = [(self.project / f"LogicalQ/{r}.lean").read_bytes() for r in RULES]
        return hashlib.sha256(b"\0".join(t.replace(b"\r\n", b"\n") for t in texts)).hexdigest()[:16]

    @cached_property
    def toolchain(self) -> str:
        return (self.project / "lean-toolchain").read_text(encoding="utf-8").strip()

    @property
    def version(self) -> str:
        return self.toolchain.split(":")[-1]

    def run(self, file: Path) -> subprocess.CompletedProcess[str]:
        places = [self.project, self.project.parent / "core"]
        places += sorted((self.project / ".lake/packages").glob("*"))
        path = os.pathsep.join(str(p / ".lake/build/lib/lean") for p in places)
        return subprocess.run(
            ["lean", "-j1", "-M3500", file.name],
            cwd=file.parent,
            env={**os.environ, "LEAN_PATH": path, "ELAN_TOOLCHAIN": self.toolchain},
            capture_output=True,
            text=True,
            encoding="utf-8",
        )


def folder() -> Path:
    named = os.environ.get("SCALERQEC_PROOFS")
    return Path(named) if named else Path.home() / ".scalerqec" / "proofs"


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:24]


def ask(text: str, theorems: int, *, again: bool = False) -> Answer | None:
    """The answer for a text with so many theorems. None if there is no Lean, and no record.

    A record is believed as it is. With `again` it is not read, and Lean checks the text now.
    """
    place = folder() / fingerprint(text)
    record, file = place / "answer.json", place / "Proof.lean"
    lean = Installation.find()
    known = not again and record.exists() and file.exists()
    if known and file.read_text(encoding="utf-8") == text:
        try:
            old = Answer(**json.loads(record.read_text(encoding="utf-8")))
        except (ValueError, TypeError):
            old = Answer(False)
        if lean is None:
            return Answer(old.good, old.text, False, old.lean, old.rules, old.day)
        if (old.lean, old.rules) == (lean.version, lean.rules):
            return old
    if lean is None:
        given = json.loads(RECORDS.read_text(encoding="utf-8"))
        if again or place.name not in given["proved"]:
            return None
        return Answer(True, "", False, given["lean"], given["rules"], given["day"])
    place.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8", newline="\n")
    result = lean.run(file)
    said = result.stdout + result.stderr
    used = re.findall(
        r"depends on axioms: \[(.*?)\]|(does not depend on any axioms)", said, re.DOTALL
    )
    names = {a for row, _ in used for a in re.split(r",\s*", row.strip()) if a}
    good = result.returncode == 0 and len(used) == theorems and names <= AXIOMS
    answer = Answer(
        good, "" if good else said.strip()[:2000], True, lean.version, lean.rules, str(date.today())
    )
    record.write_text(json.dumps(asdict(answer), indent=1), encoding="utf-8")
    return answer


__all__ = ["Answer", "Installation", "Text", "ask", "folder"]
