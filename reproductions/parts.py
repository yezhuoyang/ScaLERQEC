"""A file with all layers that is too large for one run of Lean, as several files.

One run would have the whole patch in memory: the decoder, the table of errors, and the sum over all patterns of detectors. So the text is cut into parts, each a
Lean module of its own. A part can use what stands in the parts before. Nothing is added, and nothing is left out: the parts in their order, without the lines that
a module needs, are the text. The last part ends with the theorem `layers`, which is about the code, the program, the noise, the decoder and the rate together.
So Lean's answer to `#print axioms layers` in it is about all parts.

A text can have more files behind it, each after a line `-- file NAME`: Lean modules, such as those of a table, and what they read. A module that no other one
of them needs is for the part `Sum`.

    python reproductions/parts.py folder/Memory35X.lean            # writes folder/Memory35X/Code.lean, …, and folder/Memory35X.lean stays
    python reproductions/parts.py folder/Memory35X.lean --check    # and Lean checks them, those without a common part side by side

A part that Lean has accepted is not checked again as long as its text, the parts that it uses and the rules are the same.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from time import monotonic
from typing import Any

from scalerqec.language.lean import AXIOMS, Answer, Installation, Library, folder, run_lean
from scalerqec.logicalq._lean import RULES

HEADS = {
    "LogicalQ.Paper": "Code",
    "LogicalQ.Checked": "Program",
    "Blossom": "Decoder",
    "ColorMatching": "Decoder",
    "LogicalQ.Noise.Checked": "Noise",
    "LogicalQ.Stated": "Assertion",
}
"""The names of the parts by the namespace in which they stand. The first four do not need each other."""
FREE = ("Code", "Program", "Decoder", "Noise")
CUTS = {
    "same": "Same",
    "shares": "Shares",
    "edges": "Edges",
    "summed": "Sum",
    "above_law": "Sum",
    "close": "Weights",
    "within": "Within",
    "fitted": "Fitted",
    "sharp": "Sharp",
    "S": "Lines",
}
"""In the namespace of the assertion, a new part begins with each of these names."""
_IMPORT = re.compile(r"^import (\S+)", re.MULTILINE)
FILE = re.compile(r"^-- file (\S+)\n", re.MULTILINE)
SCOPES = ("open", "local", "variable", "attribute [local", "universe", "set_option")
"""Lines that hold until the end of a namespace or a section. A part repeats those of the namespaces that it stands in."""


@dataclass(frozen=True)
class Part:
    """One module.

    Attributes:
        name: The last word of its name, such as ``Decoder``. The last part has none: it has the name of the theorem.
        body: What it has of the text.
        needs: The parts that it can use.
        text: The file for Lean.
        reads: The files that Lean reads for it, with what is in them.
        beside: Whether it is one of the files behind the text. Its name in Lean is the name of its file.
    """

    name: str
    body: str
    needs: tuple[str, ...]
    text: str
    reads: tuple[tuple[str, str], ...] = ()
    beside: bool = False


def commands(text: str) -> list[str]:
    """The commands of a Lean text, each with the comment before it. Together they are the text."""
    out, depth, comment = [""], 0, False
    for line in text.splitlines(keepends=True):
        begins = depth == 0 and line[:1] not in (" ", "\n", "}", ")", "]", "|", "")
        if begins and out[-1] and not comment:
            out.append("")
        out[-1] += line
        depth += len(re.findall(r"/-", line)) - len(re.findall(r"-/", line))
        if begins:
            # a comment goes with what follows it
            comment = line.startswith(("/-", "--"))
        if depth:
            comment = True
    return out


def _word(command: str) -> tuple[str, str]:
    """The first word of a command, without its comment, and the name behind it."""
    bare = re.sub(r"\A(\s*/-.*?-/\s*|\s*--[^\n]*\n)*", "", command, flags=re.DOTALL)
    found = re.match(
        r"(?:@\[[^\]]*\]\s*)?(?:noncomputable |private |protected )*(\S+)[ \t]*([^\s:({\[]*)", bare
    )
    return (found[1], found[2]) if found else ("", "")


def _only_scopes(body: str) -> bool:
    return all(not x.strip() or x.startswith(SCOPES) for x in body.splitlines())


def _behind(text: str) -> list[Part]:
    """The modules behind a text, each after those that it needs."""
    found = FILE.split(text)[1:]
    files = dict(zip(found[::2], found[1::2], strict=True))
    left = {x.removesuffix(".lean"): y for x, y in files.items() if x.endswith(".lean")}
    out: list[Part] = []
    needs = {x: [y for y in _IMPORT.findall(text) if y in left] for x, text in left.items()}
    while left:
        done = {x.name for x in out}
        ready = [x for x in left if done.issuperset(needs[x])]
        if not ready:
            raise ValueError(f"these files need each other: {', '.join(left)}")
        for x in ready:
            body = left.pop(x)
            reads = tuple((y, files[y]) for y in files if f'"{y}"' in body)
            out.append(Part(x, body, tuple(needs[x]), body, reads, beside=True))
    return out


def imports(text: str) -> list[str]:
    """The modules that a text needs, without those that stand behind it."""
    behind = {x.removesuffix(".lean") for x in FILE.findall(text)}
    return [x for x in dict.fromkeys(_IMPORT.findall(text)) if x not in behind]


def divided(text: str, name: str) -> list[Part]:
    """The parts of a text, in their order. `name` is the name of the whole. The modules behind it come first."""
    text, behind = text[: at.start()] if (at := FILE.search(text)) else text, _behind(text)
    used = {y for x in behind for y in x.needs}
    last = tuple(x.name for x in behind if x.name not in used)
    imports = "".join(re.findall(r"^import .+\n", text, re.MULTILINE))
    given = commands(re.sub(r"^import .+\n", "", text, flags=re.MULTILINE))
    rows: list[tuple[str, str, str, str]] = []  # the name, what is repeated, the body, the end
    scopes: list[tuple[str, list[str]]] = [("", [])]
    now, before, body, seen = "", "", "", set[str]()

    def ends() -> str:
        return "".join(f"end {scope}\n" for scope, _ in reversed(scopes[1:]))

    def begins() -> str:
        return "".join(
            (f"namespace {scope}\n" if scope else "") + "".join(some) for scope, some in scopes
        )

    def cut(new: str) -> None:
        nonlocal now, before, body
        if not _only_scopes(body):
            rows.append((now, before, body, ends()))
        k = 2
        first = new
        while new in seen:
            new, k = f"{first}{k}", k + 1
        seen.add(new)
        if _only_scopes(body):  # such lines belong to the next part
            now = new
        else:
            now, before, body = new, begins(), ""

    for command in given:
        word, what = _word(command)
        if word == "namespace" and len(scopes) == 1 and what in HEADS:
            head = HEADS[what]
            if what == "LogicalQ.Paper" and "Assertion" in seen:
                head = "Last"
            if now != head:
                cut(head)
        elif scopes[-1][0] == "LogicalQ.Stated" and what in CUTS and word in ("def", "theorem"):
            cut(CUTS[what])
        elif word == "#guard" and what.startswith("assertion.text"):
            cut("Text")
        body += command
        if word in ("namespace", "section"):
            if word == "section":
                raise ValueError("a section has no name to repeat")
            scopes.append((what, []))
        elif word == "end" and len(scopes) > 1:
            scopes.pop()
        elif any(command.lstrip().startswith(x) for x in SCOPES):
            scopes[-1][1].append(command.strip("\n") + "\n")
    rows.append((now, before, body, ends()))
    out: list[Part] = []
    for i, (part, first, middle, end) in enumerate(rows):
        free = part.rstrip("0123456789") in FREE
        needs = tuple(
            x.name for x in out if not free or x.name.startswith(part.rstrip("0123456789"))
        )
        mine = last if part == "Sum" else ()
        some = "".join(f"import {x}\n" for x in mine)
        some += "".join(f"import {name}.{x}\n" for x in needs)
        whole = imports + some + first + middle + end
        out.append(Part("" if i == len(rows) - 1 else part, middle, (*mine, *needs), whole))
    if last and not any(set(last) <= {*x.needs} for x in out):
        raise ValueError(f"no part uses {', '.join(last)}")
    return behind + out


Run = Callable[[Path, str, Path, tuple[Path, ...]], tuple[int, str]]
"""Lean for one file: the folder in which it runs, the name of the file in it, where the compiled module goes, and the folders with the other parts. The exit
code, and what Lean says."""


def lean_of(project: Installation, compiled: str = "") -> Run:
    """Lean with the rules of this project, or with those that are `compiled` in these folders."""

    def run(folder: Path, file: str, out: Path, places: tuple[Path, ...]) -> tuple[int, str]:
        command, env = project._command("-R", ".", "-o", str(out), file)
        env["LEAN_PATH"] = os.pathsep.join([*map(str, places), compiled or env["LEAN_PATH"]])
        said = run_lean(command, folder, env)
        return said.returncode, said.stdout + said.stderr

    return run


def place_of(folder: Path, name: str, part: Part) -> Path:
    """The file of a part, without its ending. The module with the last theorem stands beside the folder with the others."""
    return folder / name / part.name if part.name else folder / f"{name}_layers"


def write(part: Part, at: Path) -> None:
    """The file of a part, and those that Lean reads for it."""
    for file, text in ((f"{at.name}.lean", part.text), *part.reads):
        (at.parent / file).write_text(text, encoding="utf-8", newline="\n")


def kept(at: Path) -> dict[str, Any]:
    """What is known about a part that Lean has accepted: its fingerprint, and how many seconds it took."""
    try:
        found = json.loads(at.with_suffix(".key").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def ask(library: Library, text: str, name: str, workers: int = 2) -> Answer | None:
    """Lean's answer about a text that is checked in parts, in the form in which `Library.ask` answers for one run. None if there is no Lean here.

    The answer is about the whole text: a record has its fingerprint, and the same rules. The seconds are those of all parts together, also of those that Lean
    has checked before.
    """
    lean = library.find()
    if lean is None:
        return None
    rules, place = lean.rules(text), folder() / "parts"
    why = check(text, name, place, lean_of(lean), rules, workers)
    every = [kept(place_of(place, name, part)) for part in divided(text, name)]
    seconds = sum(x.get("seconds", 0) for x in every)
    return Answer(not why, why, True, lean.version, rules, str(date.today()), seconds=seconds)


def check(text: str, name: str, folder: Path, run: Run, rules: str = "", workers: int = 2) -> str:
    """Lean checks all parts of a text. The answer is an error, or nothing.

    Args:
        text: The whole text.
        name: The name of the theorem.
        folder: The parts, what Lean says about them, and the compiled modules go there.
        run: Lean for one file.
        rules: What names the rules. If this or a part has changed, a part is checked again.
        workers: How many parts may be checked at the same time.
    """
    parts = divided(text, name)
    asked = text.count("#print axioms ")
    keys: dict[str, str] = {}
    for part in parts:
        before = "".join(keys[x] for x in part.needs) + "".join(y for x in part.reads for y in x)
        keys[part.name] = hashlib.sha256((rules + before + part.text).encode()).hexdigest()
    (folder / name).mkdir(parents=True, exist_ok=True)

    def place(part: Part) -> str:
        return place_of(Path(), name, part).as_posix()

    def one(part: Part) -> tuple[bool, str]:
        at = place_of(folder, name, part)
        log, key = at.with_suffix(".log"), at.with_suffix(".key")
        if kept(at).get("key") == keys[part.name] and at.with_suffix(".olean").exists():
            return True, log.read_text(encoding="utf-8")
        key.unlink(missing_ok=True)
        write(part, at)
        place_, file = (
            (at.parent, f"{at.name}.lean") if part.beside else (folder, f"{place(part)}.lean")
        )
        start = monotonic()
        code, said = run(place_, file, at.with_suffix(".olean"), (folder, folder / name))
        log.write_text(said, encoding="utf-8", newline="\n")
        good = code == 0 and not re.search(r"(^|: )error[:(]|[Ss]orry", said)
        took = monotonic() - start
        print(f"{place(part)}: exit {code}, {took:.0f} s", flush=True)
        if good:
            key.write_text(json.dumps({"key": keys[part.name], "seconds": round(took, 1)}))
        return good, said

    said: dict[str, str] = {}
    left = list(parts)
    with ThreadPoolExecutor(workers) as pool:
        busy: dict[Future[tuple[bool, str]], Part] = {}
        while left or busy:
            for part in [x for x in left if all(n in said for n in x.needs)]:
                left.remove(part)
                busy[pool.submit(one, part)] = part
            for ended in wait(busy, return_when=FIRST_COMPLETED).done:
                part = busy.pop(ended)
                good, answer = ended.result()
                if not good:
                    left.clear()
                    for other in busy:
                        other.cancel()
                    return f"{place(part)}: {answer[:2000]}"
                said[part.name] = answer
    every = "\n".join(said.values())
    used = re.findall(
        r"depends on axioms: \[(.*?)\]|(does not depend on any axioms)", every, re.DOTALL
    )
    axioms = {a for row, _ in used for a in re.split(r",\s*", row.strip()) if a}
    if len(used) != asked or not axioms <= AXIOMS or "layers' depends on axioms" not in said[""]:
        return f"{len(used)} of {asked} theorems, with the axioms {sorted(axioms)}"
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("file", type=Path, help="the whole text, folder/<name of the theorem>.lean")
    parser.add_argument("--check", action="store_true", help="let Lean check the parts")
    parser.add_argument(
        "--compiled",
        default="",
        help="folders with the compiled rules, instead of those of this checkout",
    )
    parser.add_argument("--memory", type=int, default=8000, help="how many MB one run may use")
    parser.add_argument("--workers", type=int, default=2)
    given = parser.parse_args()
    text, name, folder = given.file.read_text(encoding="utf-8"), given.file.stem, given.file.parent
    if given.check:
        project = Installation(
            Path(__file__).parents[1] / RULES.project, replace(RULES, memory=given.memory)
        )
        rules = json.dumps([project.rules(text), given.compiled])
        run = lean_of(project, given.compiled)
        why = check(text, name, folder, run, rules, given.workers)
        print(why or f"{name}: Lean has checked all {len(divided(text, name))} parts")
        sys.exit(bool(why))
    for part in divided(text, name):
        at = place_of(folder, name, part)
        at.parent.mkdir(parents=True, exist_ok=True)
        write(part, at)
        print(at.with_suffix(".lean"))


if __name__ == "__main__":
    main()
