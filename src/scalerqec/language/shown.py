"""How programs, specifications and proofs look: in a terminal, in a notebook and in a file.

``print(x)`` shows ``x.text``. If people only type the name, Python and Jupyter show ``x.brief``, which is
shorter if the text is long.

``x.text`` is always plain, for files. ``print(x)`` has colors if it goes to a terminal or a notebook. The variables
``NO_COLOR`` and ``FORCE_COLOR`` decide otherwise. If the text itself is read again, its colors are ignored.

X is red, Y is green and Z is blue, as in most papers. Every color has a contrast of at least 5 to its
background, and no color says something that the text does not say, too.
"""

from __future__ import annotations

import html
import os
import re
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

DARK = ('[data-jp-theme-light="false"]', '[data-theme="dark"]', "html[theme=dark]", ".vscode-dark")
"""How a dark page is found: JupyterLab, the documentation, Colab, VS Code."""
PALETTE = {
    # what it is: on a light page, on a dark page, in a terminal (one of 256 colors)
    "X": ("#c4320a", "#ff8a5c", "38;5;166"),
    "Y": ("#00795c", "#3ecf9f", "38;5;29"),
    "Z": ("#0b62c4", "#6cb2ff", "38;5;27"),
    "keyword": ("#8a3ffc", "#c79bff", "1;38;5;98"),
    "result": ("#9a5b00", "#e8b04a", "38;5;130"),
    "rule": ("#0a6f7a", "#5fd0dc", "38;5;30"),
    "brace": ("#5c6470", "#a4adba", "38;5;243"),
    "good": ("#1a7f37", "#56d27a", "38;5;28"),
    "bad": ("#c1121f", "#ff7b86", "1;38;5;161"),
    "note": ("#646c78", "#98a1ae", "38;5;243"),
}
PAPER = ("#ffffff", "#16181d")
INK = ("#1b1f24", "#e6e9ee")

_KEYWORDS = (
    *("def", "code", "noise", "decoder", "theorem", "test", "return", "if", "else", "for", "while"),
    *("match", "abort", "skip", "with", "assume", "by", "let"),
)
_OPERATOR = r"(?P<pauli>(?<!\w)(?:[XYZ]\u0304|Ȳ|[IXYZ]+)(?!\w))"
_STATUS = (
    r"(?P<good>[✓○][^\n⚠]*|\bCONFIRMED\b)|(?P<bad>[✗⚠][^\n]*|\bREFUTED\b)"
    r"|(?P<note>--(?! (?:[✓○✗⚠]|CONFIRMED|REFUTED))[^\n]*|─+|\bOPEN\b|--(?= [CR])"
    r"|(?<=-- CONFIRMED)[^\n]+|(?<=-- REFUTED)[^\n]+)"
)
_CODE = (
    rf"{_STATUS}|(?P<keyword>(?<!\w)(?:{'|'.join(_KEYWORDS)})(?!\w))|(?P<rule>(?<!\w)[A-Z]-[A-Za-z]+)"
    rf"|{_OPERATOR}|(?P<brace>[{{}}⟨⟩⟦⟧])"
)
_PROSE = f"{_STATUS}|{_OPERATOR}"
_REASON = re.compile(r"(?<!\w)by [A-Z]-")
"""Behind the name of a rule stands a reason in words."""


def pieces(
    text: str, results: Iterable[str] = (), *, prose: bool = False, program: bool = True
) -> Iterator[tuple[str, str]]:
    """The parts of a text, each with its place in the palette, or "".

    Args:
        text: The text.
        results: The names of results of measurements in it.
        prose: Whether it has sentences: then "if" and "for" are only words.
        program: Whether it has lines of a program. In a proof about a code only "by" is a keyword.
    """
    pattern = _PROSE if prose else _CODE
    if names := "|".join(sorted(map(re.escape, results), key=len, reverse=True)):
        pattern += rf"|(?P<result>(?<!\w)(?:{names})(?!\w)(?!\())"
    at = 0
    for found in re.finditer(pattern, text):
        yield "", text[at : found.start()]
        at, kind = found.end(), str(found.lastgroup)
        if kind == "pauli":
            for letter in re.findall(r"[XYZ]\u0304|.", found[0]):
                yield {"Ȳ": "Y", "I": ""}.get(letter, letter[0]), letter
        elif kind == "keyword" and not (
            found[0] == "by"
            or (program and not _REASON.search(text, text.rfind("\n", 0, at) + 1, found.start()))
        ):
            yield "", found[0]
        else:
            yield kind, found[0]
    yield "", text[at:]


_WORDS = re.compile(r"(“[^”]*”|example: .*? running [^\n]*)", re.DOTALL)
"""What people have written about a line, or have run for it. It is no part of the derivation."""
_COMMAND = re.compile(r"←|^\s*(?:[\d.–a-z]+ +)?(?:if|else|while|require|abort|for (?!every))\b")


def derived(text: str, results: Iterable[str] = ()) -> Iterator[tuple[str, str]]:
    """The parts of a derivation. Only a row with a command has keywords, and ``by`` is one only before a rule: the meanings above the
    lines, the reason behind a rule, and what is used of each part are sentences.
    """
    first, *others = _WORDS.split(text)
    if others:
        words, *more = others
        yield from derived(first, results)
        yield from [("note", words)] if words[0] == "“" else pieces(words, prose=True)
        yield from derived("".join(more), results)
        return
    for line in text.splitlines(keepends=True):
        says, by, why = line.rpartition("   by ")
        part, used, what = line.partition("   used: ")
        command = _COMMAND.search(line) is not None
        if by:
            yield from pieces(says, results, program=command)
            rule = re.match(r"[A-Z]-\w+|", why)
            assert rule is not None
            yield from (("", "   "), ("keyword", "by"), ("", " "))
            yield "rule" * bool(rule[0]), rule[0]
            yield from pieces(why[rule.end() :], prose=True)
        elif used:
            yield from pieces(part)
            yield from pieces(used + what, prose=True)
        elif re.match(r"\S|  [⊨≔]", line):
            yield from pieces(line, results)
        else:
            meaning = re.match(r"  [^\d\s∴{]", line)
            yield from pieces(line, results, prose=bool(meaning), program=command)


def ansi(parts: Iterable[tuple[str, str]]) -> str:
    """The parts with the colors of a terminal."""
    return "".join(f"\x1b[{PALETTE[k][2]}m{t}\x1b[0m" if k else t for k, t in parts)


def spans(parts: Iterable[tuple[str, str]]) -> str:
    """The parts for a page. `page` brings the colors."""
    return "".join(
        f'<span class="{k}">{html.escape(t, quote=False)}</span>'
        if k
        else html.escape(t, quote=False)
        for k, t in parts
    )


def page(inside: str) -> str:
    """A piece of a page with its own colors, light and dark."""

    def colors(dark: int) -> str:
        own = "".join(f"--{k}:{c[dark]};" for k, c in PALETTE.items())
        return f"{own}--paper:{PAPER[dark]};--ink:{INK[dark]}"

    rules = "".join(f".lq .{k}{{color:var(--{k})}}" for k in PALETTE)
    return (
        f"<style>.lq{{{colors(0)};background:var(--paper);color:var(--ink);padding:.6em .8em;overflow-x:auto}}"
        f"{','.join(f'{d} .lq' for d in DARK)}{{{colors(1)}}}"
        ".lq pre,.lq td,.lq th,.lq .view{font-family:var(--jp-code-font-family,ui-monospace,Consolas,Menlo,monospace);"
        "font-size:13px;line-height:1.5;color:inherit;background:none;border:0;margin:0;text-align:left;"
        "white-space:pre}.lq table{border-collapse:collapse;margin:0}.lq td{padding:0 2ch 0 0}"
        ".lq .keyword,.lq .bad{font-weight:600}"
        f"{rules}</style><div class='lq'>{inside}</div>"
    )


_plain = ContextVar("_plain", default=False)


@contextmanager
def plain() -> Iterator[None]:
    """In this block a text has no colors: for a program that reads it."""
    before = _plain.set(True)
    try:
        yield
    finally:
        _plain.reset(before)


def colorful() -> bool:
    """Whether what is printed now goes to people who see colors."""
    if _plain.get():
        return False
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    if type(sys.stdout).__module__.startswith("ipykernel"):
        return True
    return sys.stdout.isatty() and os.environ.get("TERM") != "dumb" and _console()


def _console() -> bool:
    """Old windows of Windows show colors only if they are asked to."""
    if sys.platform != "win32":
        return True
    import ctypes

    kernel, mode = ctypes.windll.kernel32, ctypes.c_ulong()
    out = kernel.GetStdHandle(-11)
    return bool(
        kernel.GetConsoleMode(out, ctypes.byref(mode))
        and kernel.SetConsoleMode(out, mode.value | 4)
    )


class Shown:
    """Something with a text. ``.text`` is plain; ``print`` and notebooks have colors."""

    prose = False
    """Whether the text has sentences."""

    @property
    def text(self) -> str:
        """The plain text, for files."""
        raise NotImplementedError

    @property
    def results(self) -> Iterable[str]:
        """The names of results of measurements in the text."""
        return ()

    @property
    def brief(self) -> str:
        """What people see if they only type the name. A long text has a shorter one here."""
        return self.text

    def _pieces(self, text: str) -> Iterator[tuple[str, str]]:
        return pieces(text, self.results, prose=self.prose)

    def _colored(self, text: str) -> str:
        return ansi(self._pieces(text)) if colorful() else text

    def __str__(self) -> str:
        return self._colored(self.text)

    def __repr__(self) -> str:
        return self._colored(self.brief)

    def __format__(self, spec: str) -> str:
        return format(self.text, spec)

    def _repr_html_(self) -> str:
        return page(f"<pre>{spans(self._pieces(self.brief))}</pre>")


class Text(Shown, str):
    """A text that is shown as it is. As a string it is plain: only ``print`` has colors."""

    results: Iterable[str] = ()

    def __new__(cls, text: str, results: Iterable[str] = (), *, prose: bool = False) -> Text:
        """See `pieces`."""
        made = super().__new__(cls, text)
        made.results, made.prose = tuple(results), prose
        return made

    @property
    def text(self) -> str:
        """The string itself."""
        return str.__str__(self)


def with_comment(text: str, comment: str) -> str:
    """The text, and behind it a comment."""
    return "\n".join([text, *(f"-- {line}" for line in comment.split("\n"))])


def many(n: int, what: str) -> str:
    """``1 qubit``, ``2 qubits``."""
    return f"{n} {what}{'s' * (n != 1)}"


def listed(names: Iterable[object]) -> str:
    """``a, b and c``."""
    texts = [f"{n}" for n in names]
    return " and ".join([", ".join(texts[:-1]), texts[-1]]) if len(texts) > 1 else "".join(texts)
