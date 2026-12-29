"""A file with all layers that is too large for one run of Lean, as several files.

One run would have the whole patch in memory: the decoder, the table of errors, and the sum over all patterns of detectors. So the text is cut into parts, each a
Lean module of its own. A part can use what stands in the parts before. Nothing is added, and nothing is left out: the parts in their order, without the lines that
a module needs, are the text. The last part ends with the theorem `layers`, which is about the code, the program, the noise, the decoder and the rate together.
So Lean's answer to `#print axioms layers` in it is about all parts.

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
    "close": "Weights",
    "within": "Within",
    "fitted": "Fitted",
    "sharp": "Sharp",
    "S": "Lines",
}
"""In the namespace of the assertion, a new part begins with each of these names."""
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
    """

    name: str
    body: str
    needs: tuple[str, ...]
    text: str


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


def divided(text: str, name: str) -> list[Part]:
    """The parts of a text, in their order. `name` is the name of the whole."""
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
        used = "".join(f"import {name}.{x}\n" for x in needs)
        whole = imports + used + first + middle + end
        out.append(Part("" if i == len(rows) - 1 else part, middle, needs, whole))
    return out


Run = Callable[[Path, str, Path], tuple[int, str]]
"""Lean for one file: the folder, the name of the file in it, and where the compiled module goes. The exit code, and what Lean says."""


def lean_of(project: Installation, compiled: str = "") -> Run:
    """Lean with the rules of this project, or with those that are `compiled` in these folders."""

    def run(folder: Path, file: str, out: Path) -> tuple[int, str]:
        command, env = project._command("-R", ".", "-o", str(out), file)
        env["LEAN_PATH"] = os.pathsep.join([str(folder), compiled or env["LEAN_PATH"]])
        said = run_lean(command, folder, env)
        return said.returncode, said.stdout + said.stderr

    return run


def place_of(folder: Path, name: str, part: Part) -> Path:
    """The file of a part, without its ending. The module with the last theorem stands beside the folder with the others."""
    return folder / name / part.name if part.name else folder / f"{name}_layers"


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
        before = "".join(keys[x] for x in part.needs)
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
        at.with_suffix(".lean").write_text(part.text, encoding="utf-8", newline="\n")
        start = monotonic()
        code, said = run(folder, f"{place(part)}.lean", at.with_suffix(".olean"))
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
        at = folder / (f"{name}/{part.name}.lean" if part.name else f"{name}_layers.lean")
        at.parent.mkdir(parents=True, exist_ok=True)
        at.write_text(part.text, encoding="utf-8", newline="\n")
        print(at)


if __name__ == "__main__":
    main()
