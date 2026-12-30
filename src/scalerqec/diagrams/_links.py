"""What belongs together in the pictures of one page, so that the mouse on one thing shows all that it has to do with.

Each part of a picture has two lists of names. ``data-is`` says what it is, such as ``q[0]``, ``d[1]``, ``X(q[0])``, ``S[0](q)`` or ``Z̄(q)``, and
``data-of`` what it touches: a measurement touches its qubits, its result and its line of the text. The mouse on a part then lights the parts
that it touches, those that touch it, and those that are the same thing. `pages/diagram.js` does no more than that, for every kind of picture.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from ..language.shown import pieces

_NAME = re.compile(
    r"[XYZ]̄(?:\[[^\[\]]*\])?(?:\(\w+\))?"  # a logical operator
    r"|S\[[^\[\]]*\]\(\w+\)"  # a check of a block
    r"|[^\W\dℙ𝔼]\w*(?:\[[^\s\[\]][^\[\]]*\])?"  # a name, or one of its elements
)
_WORDS = frozenset(
    [
        "for",
        "if",
        "else",
        "while",
        "return",
        "theorem",
        "def",
        "decoder",
        "code",
        "noise",
        "in",
        "let",
        "not",
        "and",
        "or",
        "end",
        "true",
        "false",
    ]
)


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def register(name: str) -> str:
    """``q`` for ``q[0]``."""
    return name.partition("[")[0]


def wider(names: Iterable[str]) -> list[str]:
    """These names, and the registers that they are in."""
    every = [*names]
    return [*dict.fromkeys([*every, *(register(x) for x in every if x.endswith("]"))])]


def marked(is_: Iterable[str] = (), of: Iterable[str] = (), scope: str = "") -> str:
    """The two attributes. `scope` stands before each name if another picture of the page can have the same names for other things."""

    def text(names: Iterable[str]) -> str:
        return esc(";".join(dict.fromkeys(f"{scope}{x}" for x in names if x)))

    a, b = text(is_), text(of)
    return f' data-is="{a}"' * bool(a) + f' data-of="{b}"' * bool(b)


def known(blocks: Mapping[str, Any]) -> dict[tuple[int, int], str]:
    """What a measured operator is, by its X part and its Z part: ``S[0](q)`` for a check of a block, ``Z̄(q)`` for a logical operator."""
    out = dict[tuple[int, int], str]()
    for name, qubits in blocks.items():
        if (code := getattr(qubits, "code", None)) is None:
            continue

        def on(part: int, qubits: Any = qubits) -> int:
            return sum(1 << w for i, w in enumerate(qubits) if part >> i & 1)

        for i, w in enumerate(code.checks):
            out.setdefault((on(w.x), on(w.z)), f"S[{i}]({name})")
        for bar, words in (("X̄", code.X), ("Z̄", code.Z)):
            for i, w in enumerate(words):
                at = f"[{i}]" if len(words) > 1 else ""
                out.setdefault((on(w.x), on(w.z)), f"{bar}{at}({name})")
    return out


def divided(text: str) -> Iterator[tuple[str, str]]:
    """The text in parts: a name and its text, or "" and the text between names."""
    at = 0
    for hit in _NAME.finditer(text):
        if hit[0] in _WORDS or text[hit.end() : hit.end() + 1] == "̄":
            continue
        if hit.start() > at:
            yield "", text[at : hit.start()]
        yield hit[0], hit[0]
        at = hit.end()
    if at < len(text):
        yield "", text[at:]


def linked(text: str, results: Iterable[str] = (), scope: str = "", tag: str = "tspan") -> str:
    """The text in color, where each name knows what it is. `tag` is ``span`` for a page."""
    results = [*results]
    parts = [*divided(text)]
    kinds = [(k, c) for k, part in pieces(text, results) for c in part]  # the color of each letter
    out, at = list[str](), 0
    for name, part in parts:
        inside, now, last = list[str](), "", None
        for kind, letter in [*kinds[at : at + len(part)], (None, "")]:
            if kind != last and now:
                inside.append(f'<{tag} class="{last}">{esc(now)}</{tag}>' if last else esc(now))
                now = ""
            now, last = now + letter, kind
        at += len(part)
        body = "".join(inside)
        if name:
            is_ = marked([name], [register(name)] if name.endswith("]") else [], scope)
            body = f'<{tag} class="n"{is_}>{body}</{tag}>'
        out.append(body)
    return "".join(out)
