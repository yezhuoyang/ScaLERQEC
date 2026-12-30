"""What people can use without Lean: the codes, rounds and experiments whose proofs have a record in the package.

``proofs.json`` has their names, as people write them in Python. ``verified/prob/records.py`` writes this file.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING

from ..language.checked import Unproved
from ..language.lean import fingerprint
from ..language.shown import Text
from ..language.source import LanguageError
from ._lean import RULES

if TYPE_CHECKING:
    from ._code import Code
    from ._program import Program

MEMORY = "memory_program(SurfaceRound)"
_SIZE = re.compile(r"(.*)\((\d+(?:, \d+)*)\)")


def recorded() -> Text:
    """A table of the codes, rounds and experiments that can be used without Lean, with their sizes."""
    lines = [
        (f"{name}({', '.join(_numbers(name))})", _sizes(sizes)) if () not in sizes else (name, "")
        for name, sizes in _families(RULES.names).items()
    ]
    wide = max((len(name) for name, _ in lines), default=0)
    head = "These have a record of their proof in the package, so they can be used without Lean:"
    return Text("\n".join([head, "", *(f"  {n:{wide}}   {s}".rstrip() for n, s in lines)]))


def instead(of: Code | Program) -> str:
    """The largest size of the same family that has a record, as a sentence, or "" if there is none."""
    name, names = MEMORY if of.title == "Memory" else of.title, of.proof.library.names
    sizes = [s for s in _families(names).get(name, []) if len(s) == len(of.numbers)]
    if not sizes:
        return ""
    text = f"{name}({', '.join(map(str, most := max(sizes)))})"
    try:  # somebody else can have used the same name
        same = fingerprint(of._with(dict(zip(of.numbers, most))).proof.lean) == names[text]
    except (Unproved, LanguageError):
        same = False
    return f". The largest one with a record is {text}" if same else ""


def _families(names: Mapping[str, str]) -> dict[str, list[tuple[int, ...]]]:
    """The sizes of each family. What has no size, such as a code with a name of its own, has the size ()."""
    found: dict[str, list[tuple[int, ...]]] = {}
    for name in names:
        m = _SIZE.fullmatch(name)
        family, size = (m[1], tuple(map(int, m[2].split(", ")))) if m else (name, ())
        found.setdefault(family, []).append(size)
    return found


def _numbers(name: str) -> list[str]:
    from .library import LIBRARY
    from .rounds import SurfaceRound, memory_program

    of = memory_program(SurfaceRound) if name == MEMORY else LIBRARY[name]
    return [
        n for n in of.missing if name != MEMORY or n != "n"
    ]  # one proof for every number of rounds


def _sizes(sizes: list[tuple[int, ...]]) -> str:
    """``2 to 9`` if there is one number, and else ``(3, 1), (3, 2)``."""
    if len(sizes[0]) > 1:
        return ", ".join(map(str, sizes))
    runs: list[list[int]] = []
    for (n,) in sizes:
        if runs and n == runs[-1][-1] + 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    return ", ".join(f"{r[0]} to {r[-1]}" if len(r) > 2 else ", ".join(map(str, r)) for r in runs)
