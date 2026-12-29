"""Compiles the rules in Lean that a package from pip brings along: ``scalerqec lean``.

Whoever writes a program of his own has no record of its proof, so Lean has to check it on this computer. For this, Lean has to be
here, and the rules have to be compiled once. Nothing of this happens by itself: :func:`state` says what is here and what is
missing, and :func:`build` compiles.

If the rules need packages from elsewhere, such as mathlib, only one version of them is downloaded, without the versions before. Of
mathlib, the compiled files that the rules import come from its own server.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from . import stay
from .lean import IMPORT, Library, builds, tool

INSTALL = "https://lean-lang.org/install"
OFF = "the variable SCALERQEC_LEAN is 'off', so Lean is never asked"


@dataclass(frozen=True)
class Kind:
    """What is known about compiling the rules of a library.

    Attributes:
        library: The rules.
        disk: How much room the compiled rules take, in MB.
        minutes: How long it takes on a usual computer.
        download: What Lake downloads besides Lean itself, in words, or "".
    """

    library: Library
    disk: int
    minutes: int
    download: str = ""


@dataclass(frozen=True)
class State:
    """What is here of the rules of one library.

    Attributes:
        name: What to write after ``--build``.
        library: The library in Lean.
        lean: The version of Lean that it needs.
        ready: Whether Lean can use it.
        place: Its folder: where it is, or where it will be.
        size: How many MB it takes there.
        note: What is missing, and how long it would take.
    """

    name: str
    library: str
    lean: str
    ready: bool
    place: str
    size: int
    note: str


def kinds() -> dict[str, Kind]:
    """The libraries that this package can compile, by the names of the command."""
    from ..certify._lean import RULES as rates
    from ..logicalq._lean import RULES as programs
    from ..specified import RULES as decoders

    return {
        "decoders": Kind(decoders, disk=110, minutes=8),
        "logicalq": Kind(programs, 2600, 20, "a part of mathlib (about 180 MB)"),
        "rates": Kind(rates, disk=200, minutes=10),
    }


def toolchain(library: Library) -> str:
    """The version of Lean that a library needs, as its installer names it: ``leanprover/lean4:v4.33.1``."""
    return library.texts["lean-toolchain"].decode().strip()


def has_lean(needed: str) -> bool:
    """Whether the installer of Lean, elan, has this version already."""
    home = Path(os.environ.get("ELAN_HOME", Path.home() / ".elan"))
    return (home / "toolchains" / needed.replace("/", "--").replace(":", "---")).exists()


def size(folder: Path) -> int:
    """How many MB are in a folder."""
    return round(sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 1e6)


def plan(kind: Kind) -> str:
    """What :func:`build` would download, how much room it takes, and how long, in one sentence."""
    needed = toolchain(kind.library)
    parts = [kind.download] * bool(kind.download)
    if not has_lean(needed):
        parts.insert(0, f"Lean {needed.split(':v')[-1]} (about 600 MB, 3 GB on the disk)")
    first = f"It downloads {' and '.join(parts)}. " if parts else "It downloads nothing. "
    return f"{first}The compiled rules take about {kind.disk} MB, and this about {kind.minutes} minutes"


def state(name: str) -> State:
    """What is here of the rules of this name."""
    kind = kinds()[name]
    library = kind.library
    found = library.find()
    place = found.project if found else library.place
    note = ""
    if os.environ.get("SCALERQEC_LEAN") == "off":
        note = OFF
    elif not found:
        note = f"not compiled: scalerqec lean --build {name}. {plan(kind)}"
    needed = toolchain(library).split(":v")[-1]
    taken = size(place) if place.exists() else 0
    return State(name, library.name, needed, found is not None, str(place), taken, note)


def report() -> dict[str, object]:
    """What is here, for all libraries, and what is left of other versions of this package."""
    used = {kind.library.place for kind in kinds().values()}
    folder = builds()
    old = (
        [str(p) for p in folder.iterdir() if p.is_dir() and p not in used]
        if folder.exists()
        else []
    )
    states = [asdict(state(name)) for name in kinds()]
    return {"lean": tool("lean"), "libraries": states, "old": sorted(old)}


def check(files: list[Path]) -> dict[str, object]:
    """What Lean says about files in Lean, which can import the rules of one library each. ``good`` needs that every theorem has its
    ``#print axioms``, with the three standard axioms only.
    """
    found: list[dict[str, object]] = []
    for file in files:
        text = file.read_text(encoding="utf-8")
        imports = {name.split(".")[0] for name in IMPORT.findall(text)}
        fit = [k.library for k in kinds().values() if k.library.name in imports]
        library = next((x for x in fit if x.name != "DecoderProof"), None) or next(iter(fit), None)
        if library is None:
            raise ValueError(f"{file} imports no rules of ScaLERQEC, such as LogicalQ.Text")
        lean = library.look()
        if isinstance(lean, str):
            raise ValueError(lean)
        ((_, said),) = lean.judge_all({file.absolute(): text.count("#print axioms")})
        found.append({"file": str(file), "good": said.good, "said": said.text})
    lines = [f"{'✓' if x['good'] else '✗'} {x['file']}\n{x['said']}".rstrip() for x in found]
    return {"ok": all(x["good"] for x in found), "files": found, "text": "\n".join(lines)}


def shown(report: dict[str, object]) -> str:
    """The report as text."""
    lines = [f"Lean: {report['lean'] or f'not found. Install it from {INSTALL}'}"]
    libraries: list[dict[str, object]] = report["libraries"]  # type: ignore[assignment]
    for s in libraries:
        about = f"compiled, {s['size']} MB in {s['place']}" if s["ready"] else s["note"]
        lines.append(f"{s['name']} ({s['library']}, Lean {s['lean']}): {about}")
    old: list[str] = report["old"]  # type: ignore[assignment]
    if old:
        lines += [
            "From other versions of this package. They can be deleted:",
            *(f"  {p}" for p in old),
        ]
    return "\n".join(lines)


def build(name: str, tell: Callable[[str], None] = print) -> Path:
    """Compiles the rules of this name, if they are not compiled yet.

    Args:
        name: One of `kinds`.
        tell: Gets the plan before anything happens, and then what Lake says.

    Returns:
        The folder.

    Raises:
        ValueError: if there is no such library, or if Lean or git is not installed.
        ChildProcessError: if a download fails, or if it does not compile.
    """
    if name not in kinds():
        raise ValueError(f"there are no rules {name!r}: the names are {', '.join(kinds())}")
    if os.environ.get("SCALERQEC_LEAN") == "off":
        raise ValueError(f"{OFF}: unset it to compile the rules")
    kind = kinds()[name]
    library = kind.library
    if found := library.find():
        tell(f"The rules for {name} are compiled already, in {found.project}")
        return found.project
    lake = tool("lake")
    if lake is None:
        raise ValueError(
            f"there is no Lean on this computer. Install elan, which brings Lean, from {INSTALL}, and run this again"
        )
    stay.OWN.close()  # on Windows, nobody can write a file that Lean has loaded
    stay.leave()
    folder = library.place
    tell(f"Compiling the rules for {name} in {folder}. {plan(kind)}")
    for file, text in library.texts.items():
        to = folder / file
        to.parent.mkdir(parents=True, exist_ok=True)
        if not to.exists() or to.read_bytes() != text:
            to.write_bytes(text)
    env = {**os.environ, "ELAN_TOOLCHAIN": toolchain(library)}

    def run(*command: str, at: Path = folder) -> None:
        with subprocess.Popen(
            command,
            cwd=at,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as running:
            assert running.stdout
            for (
                line
            ) in running.stdout:  # a counter writes over its line: only its last state is told
                tell(line.decode(errors="replace").rstrip().rsplit("\r", 1)[-1])
        if running.returncode:
            raise ChildProcessError(
                f"the rules for {name} are not compiled, see above. What is done stays in {folder}, and the same command goes on there"
            )

    _packages(library, folder, run, tell)
    used = {m for text in library.texts.values() for m in IMPORT.findall(text.decode())}
    if parts := sorted(m for m in used if m.startswith("Mathlib.")):
        run(lake, "exe", "cache", "get", *parts)
    # a text can also import the rules of another library that is in the same folder, and not all of these stand behind the first file
    others = {file.partition("/")[0] for file in library.others}
    run(lake, "build", library.name, *sorted(x for x in others if f"{x}.lean" in library.texts))
    return folder


def _packages(
    library: Library, folder: Path, run: Callable[..., None], tell: Callable[[str], None]
) -> None:
    """Downloads the packages that a library needs, each in the version of its manifest and without the history."""
    git = tool("git")
    for package in json.loads(library.texts["lake-manifest.json"])["packages"]:
        if git is None:
            raise ValueError(f"git is not installed here, and Lean needs it for {package['name']}")
        at = folder / ".lake/packages" / package["name"]
        head, rev, tag = at / ".git/HEAD", package["rev"], package.get("inputRev") or ""
        if head.exists() and head.read_text().strip() == rev:
            continue
        tell(f"downloading {package['url']}")
        at.mkdir(parents=True, exist_ok=True)
        run(git, "init", "--quiet", at=at)
        run(git, "config", "remote.origin.url", package["url"], at=at)
        run(git, "fetch", "--quiet", "--depth", "1", "origin", rev, at=at)
        if re.match(r"v\d", tag):  # Lake finds the files of a release by its tag
            run(git, "tag", "--force", tag, rev, at=at)
        run(git, "-c", "advice.detachedHead=false", "checkout", "--quiet", rev, at=at)
