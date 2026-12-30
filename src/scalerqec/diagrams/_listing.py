"""The text of a program beside its diagram, in the same colors, where each name knows what it is.

LogicalQ and DecoderIR have their own colors, see `scalerqec.language.shown`. Here are those of Python functions and of circuits.
"""

from __future__ import annotations

import keyword
import re
from collections.abc import Container, Iterator

from ._links import esc, marked, register

WORDS = frozenset(
    [
        "IF",
        "ELIF",
        "ELSE",
        "WHILE",
        "MAX",
        "THEN",
        "GO",
        "ON",
        "LET",
        "REPEAT",
        "FOR",
        "IN",
        "COUNT",
        "CALL",
        "DECODE",
        "SYNDROME",
        "FAIL",
        "DISCARD",
        "DETECTOR",
        "OBSERVABLE_INCLUDE",
        "TICK",
        "QUBIT_COORDS",
        "SHIFT_COORDS",
    ]
)
_PYTHON = re.compile(
    r"(?P<note>#[^\n]*)"
    r"|(?P<text>[rbfRBF]{0,2}(?:\"\"\".*?\"\"\"|'''.*?'''|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'))"
    r"|(?P<rule>@[\w.]+)"
    r"|(?P<name>[^\W\d]\w*(?:\[\d+\])?)",
    re.DOTALL,
)
_CLIFFORD = re.compile(
    r"(?P<plain>\\n)|(?P<note>#[^\n]*)|(?P<result>!?rec\[-\d+\])|(?P<pauli>!?\b[XYZ]\d+\b)|(?P<name>[^\W\d]\w*(?:\[\d+\])?)"
)
Piece = tuple[str, str, str]
"""A text, its color, and what it is, or ""."""


def python(source: str, wires: Container[str]) -> list[str]:
    """The lines of a function as HTML."""
    out, at = list[Piece](), 0
    for hit in _PYTHON.finditer(source):
        out.append((source[at : hit.start()], "", ""))
        at, kind, text = hit.end(), hit.lastgroup, hit[0]
        if kind == "text":
            before = source[: hit.start()].rstrip()
            alone = before.endswith((":", '"""')) and source[: hit.start()].endswith((" ", "\n"))
            out += [(text, "note", "")] if alone else list(circuit(text, ()))
        elif kind == "name":
            out += _name(text, wires, keyword.iskeyword(text))
        else:
            out.append((text, kind or "", ""))
    return _lines([*out, (source[at:], "", "")])


def circuit(source: str, wires: Container[str]) -> Iterator[Piece]:
    """A text in the language of Stim, with ``IF`` and ``WHILE``."""
    at = 0
    for hit in _CLIFFORD.finditer(source):
        yield source[at : hit.start()], "", ""
        at, kind, text = hit.end(), hit.lastgroup, hit[0]
        if kind == "pauli":
            letter = re.sub(r"[!\d]", "", text)
            yield text, letter, ""
        elif kind == "name":
            base = register(text)
            if base in WORDS:
                yield text, "keyword", ""
            elif color := instruction(base):
                yield text, color, ""
            else:
                yield from _name(text, wires)
        else:
            yield text, "" if kind == "plain" else str(kind), ""
    yield source[at:], "", ""


def clifford(source: str, wires: Container[str]) -> list[str]:
    """The lines of a circuit as HTML."""
    return _lines(circuit(source, wires))


def instruction(name: str) -> str:
    """The color of an instruction, as in the diagram."""
    from ..language.clifford import _names
    from ..leakage import ROTATIONS
    from ._text import KETS, LEAKS, NOISE

    name = _names().get(name, name)
    if (
        name in NOISE
        or name.startswith("HERALDED")
        or name in ("LEAKAGE", "LEAKAGE_INTERACTION", "LEVEL_TRANSITION")
    ):
        return "noisy"
    if name in KETS or name in LEAKS or name in ROTATIONS:
        return "result" if name.startswith("HERALD") else "rule"
    if name not in _names().values():
        return ""
    return "result" if name[0] == "M" else "rule"


def _name(text: str, wires: Container[str], word: bool = False) -> Iterator[Piece]:
    """A name, and its register if only this has a wire."""
    if word:
        yield text, "keyword", ""
    elif text in wires:
        yield text, "result", text
    elif (of := register(text)) in wires or any(f"{of}[{i}]" in wires for i in range(2)):
        yield text, "result", of
    else:
        yield text, "", ""


def _lines(some: Iterator[Piece] | list[Piece]) -> list[str]:
    out = [""]
    for text, color, name in some:
        for i, part in enumerate(text.split("\n")):
            if i:
                out.append("")
            if name:
                more = [register(name)] if name.endswith("]") else []
                out[-1] += f'<span class="n {color}"{marked([name], more)}>{esc(part)}</span>'
            elif part:
                out[-1] += f'<span class="{color}">{esc(part)}</span>' if color else esc(part)
    return out


__all__ = ["clifford", "python"]
