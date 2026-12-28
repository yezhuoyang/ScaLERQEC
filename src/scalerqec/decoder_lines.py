"""The derivation of a decoder whose proof was written by hand, as people read it.

``written/lean/DecoderProof/BlossomDerived.lean`` has a theorem ``line_4_1`` for each line of it: ``Holds`` stands for
``{ before } commands { after }``. The assertions between the braces are definitions in ``BlossomSays.lean``, and the
description of each of them is its formula. Everything here is read from these two files. Only which commands of the text belong
to a line is not: this is `PARTS`, and the commands of the lines together have to be the whole program.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from . import decoder_tree as t
from .decoder_shown import Derivation, _head
from .language.shown import listed
from .logicalq._view import Shown as Row
from .logicalq._view import plain
from .specified import FOLDER

PARTS = {
    "Blossom": {
        "1": 1,
        "2": 3,
        "3": 1,
        "4": 1,
        "5": 2,
        "3.1": 3,
        "3.2": 2,
        "3.2.1": 2,
        "3.3": 4,
        "4.1": 1,
        "4.1.1": 1,
        "4.1.2": 2,
        "4.1.2.1": 4,
        "4.1.2.2": 2,
        "4.1.2.3": 1,
        "4.1.2.3.1": 2,
        "4.1.2.3.2": 2,
        "4.1.2.3.2.1": 5,
    }
}
"""How many commands of the text belong to each line. A line with others in it is a loop or an ``if``."""

SAYS = {
    "Is 7 i": "",  # the i of the theorem is the i of the program
    "Is 30 r": "",
    "Is 12 0": "again = 0",
    "Is 42 0": "¬ opened",
    "Is 42 1": "opened",
    "Is 77 0": "¬ go",
    "Is 77 1": "go",
    "Below i k": "i < k",
    "Below r k": "r < k",
    "From i": "from = node[i]",
}
"""The assertions about single variables, which have numbers in Lean."""

TURNS = {
    "sweep": "the loops of line 3 for one node",
    "reach": "a turn of the loop in line 4.1",
    "beat": "for each node that a search reaches",
    "lap": "a turn of the loop in line 4.1.2.3.2",
}
"""What costs so many turns: the names of these numbers in Lean."""

_NAMED = re.compile(r"/-- (\w+)(\(\w+\))?: ((?:(?!-/).)*?) -/\s*def (\w+)", re.DOTALL)
_LINE = re.compile(r"theorem line_(\w+)\b(.*?) :=\s", re.DOTALL)
_SIGNS = {" & ": " ∧ ", " | ": " ∨ ", " ⇒ ": " → "}


def _split(text: str, at: str) -> list[str]:
    """The parts of a text between these signs, but not inside of parentheses."""
    out, depth, start = list[str](), 0, 0
    for i, c in enumerate(text):
        depth += (c == "(") - (c == ")")
        if not depth and text.startswith(at, i):
            out.append(text[start:i])
            start = i + len(at)
    return [x for x in (*out, text[start:]) if x]


def _bare(text: str) -> str:
    """Without the parentheses around all of it."""
    text = text.strip()
    return _bare(text[1:-1]) if text[:1] == "(" and len(_split(text, " ")) == 1 else text


def _said(text: str, named: dict[str, tuple[str, str]], inner: bool = False) -> str:
    """An assertion, as it stands between two braces."""
    text = _bare(text)
    if some := re.fullmatch(r"fun σ => ∃ k, \((.*)\) σ", text):  # k is a variable of the program
        return _said(some[1], named)
    for sign in (" ⇒ ", " | ", " & "):
        if len(parts := _split(text, sign)) > 1:
            both = _SIGNS[sign].join(filter(None, (_said(p, named, True) for p in parts)))
            return f"({both})" if inner else both
    if text in SAYS:
        return SAYS[text]
    name, *given = _split(text, " ")
    return f"{name}({_bare(given[-1])})" if named[name][0] else name


def _walk(
    program: t.Program, steps: t.Steps, parts: dict[str, int], front: str = ""
) -> Iterator[tuple[str, t.Steps]]:
    """The commands of each line of a block, and of the blocks in it.

    Raises:
        ValueError: if the lines are not all of the block.
    """
    called = {p.name: p.body for p in program.parts}
    steps = tuple(
        s
        for x in steps
        for s in (called[x.name] if isinstance(x, t.Call) else (x,))
        if not isinstance(s, t.Array)
    )
    at = 0
    for k in range(1, len(steps) + 1):
        if (number := f"{front}{k}") not in parts:
            break
        own = steps[at : at + parts[number]]
        at += parts[number]
        yield number, own
        if f"{number}.1" in parts:
            inside = own[-1]
            assert isinstance(inside, (t.Repeat, t.Count, t.Choice))
            body = inside.then if isinstance(inside, t.Choice) else inside.body
            yield from _walk(program, body, parts, f"{number}.")
    if at != len(steps):
        raise ValueError(f"the lines {front}… have {at} of {len(steps)} commands")


def _rule(s: t.Step) -> str:
    """The rule for a command."""
    if isinstance(s, t.Assign):
        return "H-assign" if isinstance(s.to, t.Name) else "H-store"
    kinds = {t.Count: "H-for", t.Repeat: "H-while", t.Choice: "H-if", t.Require: "H-require"}
    return kinds[type(s)]


def _number(text: str, graph: str) -> str:
    """A number of turns, as the text of a decoder would write it."""
    text = text.replace("B.graph.length", f"{graph}.edges").replace(
        "B.detectors", f"{graph}.detectors"
    )
    return (
        re.sub(rf"\b({'|'.join(TURNS)})( B)? k\b", r"\1", text)
        .replace(" * ", "·")
        .replace(" / ", "/")
    )


def counted(program: t.Program, file: str) -> list[str]:
    """How many turns are enough for each line, from the theorems ``counted_1`` and so on in ``<file>Turns.lean``."""
    folder = FOLDER / "lean" / "DecoderProof"
    text = (folder / f"{file}Turns.lean").read_text(encoding="utf-8")
    found = {
        m[1]: _bare(_split(re.sub(r"\s+", " ", m[2]), " ")[0])
        for m in re.finditer(
            r"theorem counted_(\d)\b.*?\bCounted B sure (.*?) :=\s", text, re.DOTALL
        )
    }
    said = [f"line {n}: {_number(x, program.graph)}" for n, x in found.items()]
    for path in sorted(folder.glob(f"{file}*.lean")):
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r"^def (\w+) .*?: Nat := (.*)$", text, re.MULTILINE):
            if m[1] in TURNS:
                said.append(f"{m[1]} = {_number(m[2], program.graph)}, {TURNS[m[1]]}")
    return said


def lines(
    program: t.Program, file: str, signs: dict[str, str], notes: tuple[str, ...]
) -> Derivation:
    """The derivation in a file of ``written/lean/DecoderProof``.

    Args:
        program: The text of the decoder.
        file: The name of the files, without ``Says.lean`` and ``Derived.lean``.
        signs: What the signs in the formulas mean.
        notes: What is said below it.
    """
    folder = FOLDER / "lean" / "DecoderProof"
    says, derived = (
        (folder / f"{file}{which}.lean").read_text(encoding="utf-8")
        for which in ("Says", "Derived")
    )
    named = {m[4]: (m[2] or "", m[3]) for m in _NAMED.finditer(says)}
    said = {}
    for m in _LINE.finditer(derived):
        holds = re.sub(r"\s+", " ", m[2]).partition(" : Holds B ")[2]
        before, _, *after = _split(holds, " ")
        said[m[1].replace("_", ".")] = _said(before, named), _said(" ".join(after), named)
    rows = []
    for number, steps in _walk(program, program.body, PARTS[file]):
        by = f"by {listed([*dict.fromkeys(map(_rule, steps))])}"
        if inside := [n for n in PARTS[file] if n.rpartition(".")[0] == number]:
            to = "to" if inside[2:] else "and"
            by += f", lines {inside[0]} {to} {inside[-1]}" if inside[1:] else f", line {inside[0]}"
        command = " ; ".join(map(_head, steps))
        rows.append(Row(number, said[number][0], command, said[number][1], by, number.count(".")))
    outer = [r for r in rows if not r.depth]
    legend = [(name + arg, says) for name, (arg, says) in named.items()] + [*signs.items()]
    wide = max(len(name) for name, _ in legend)
    shown = [
        f"  {name if not k else '':<{wide}}  {line}"
        for name, says in legend
        for k, line in enumerate(says.split("\n"))
    ]
    shown += ["", *(f"  {line}" for line in plain(tuple(rows)).split("\n"))]
    end = f"{{ {outer[0].before} }} {program.name} {{ {outer[-1].after} }}"
    shown += [f"  ∴  {end}   by H-seq, lines {outer[0].number} to {outer[-1].number}"]
    return Derivation("\n".join([*shown, *(f"  {line}" for line in notes)]))


__all__ = ["counted", "lines"]
