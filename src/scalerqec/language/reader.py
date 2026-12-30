"""Signs, and what every reader of a text needs.

Every sign has a second spelling for a normal keyboard: ``|->`` is ↦, ``:=`` is ≔, and so on (`ASCII`). All languages
have the same ones. ``--`` begins a comment.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Callable
from typing import NamedTuple, TypeVar

from .source import LanguageError, Place, here, placed

ASCII = {
    "|->": "↦",
    "->": "→",
    ":=": "≔",
    "|=": "⊨",
    "<-": "←",
    "=>": "⇒",
    "(*)": "⊗",
    "<o>": "∘",
    "*": "·",
    "-": "−",
    "xor": "⊕",
    "and": "∧",
    "or": "∨",
    "not": "¬",
    "in": "∈",
    "notin": "∉",
    "sqrt": "√",
    "prod": "∏",
    "+-": "±",
    "Qubit": "𝒬",
    "Bit": "𝔹",
    "Nat": "ℕ",
    "Real": "ℝ",
    "Int": "ℤ",
    "Xbar": "X̄",
    "Ybar": "Ȳ",
    "Zbar": "Z̄",
    "<=": "≤",
    ">=": "≥",
    "!=": "≠",
    "<": "⟨",
    ">": "⟩",
    "|0>": "|0⟩",
    "|1>": "|1⟩",
    "|+>": "|+⟩",
    "|minus>": "|−⟩",
    "|-⟩": "|−⟩",
}
"""The second spelling of every sign. ``|->`` is ↦, so ``|minus>`` is the state ``|−⟩``."""

KETS = ("|0⟩", "|1⟩", "|+⟩", "|−⟩")
BARS = ("X̄", "Ȳ", "Z̄")
TYPES = ("𝒬", "𝔹", "ℕ", "ℝ")
WORDS = (
    *("def", "return", "if", "else", "for", "match", "abort", "skip", "tick", "code", "with"),
    *("assume", "where", "noise", "let", "while"),
)
"""Words that cannot be names, in no language."""
SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
LOWERED = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
SUPERSCRIPTS = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
RAISED = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
DEEPEST = 100  # parentheses or blocks inside of each other

T = TypeVar("T")
Own = TypeVar("Own", bound="Reader")

_COLORS = re.compile("\x1b\\[[0-9;]*m")
_TOKEN = re.compile(
    r"(?P<space>\s+|--[^\n]*)"
    r"|(?P<ket>\|(?:[01+−-]⟩|[01+]>|minus>))"
    r"|(?P<bar>[XZ]\u0304|Ȳ)"
    r"|(?P<sign>\|->|->|:=|\|=|<o>|<-|<=|>=|=>|!=|\+-|\(\*\)|\.\."
    r"|[↦→≔⊨←⇒⊗∘⊕×√∧∨¬∈∉∏𝒬𝔹ℕℝℤᵀ⟦⟧⟨⟩<>(){}\[\],;:.|^·*/%+±−=≠≤≥?-])"
    r"|(?P<number>[0-9]+(?:\.[0-9]+)?)"
    r"|(?P<subscript>[₀-₉]+)"
    r"|(?P<superscript>⁻?[⁰¹²³⁴-⁹]+)"
    r"|(?P<word>[^\W\d₀-₉⁰¹²³⁴-⁹ᵀ](?:(?![₀-₉⁰¹²³⁴-⁹ᵀ])\w)*'*)"
)


class Signs(NamedTuple):
    """What the tokens of a language look like.

    The groups of `pattern` have the names of the kinds: space, sign, word, number, and others.
    """

    pattern: re.Pattern[str]
    ascii: dict[str, str]
    words: tuple[str, ...]


COMMON = Signs(_TOKEN, ASCII, WORDS)
"""The signs of all languages but DecoderIR, in which ``<`` compares two numbers."""


class Token(NamedTuple):
    """A sign, a word or a number, and its place."""

    kind: str
    text: str
    place: Place


def cleaned(text: str) -> str:
    """The text in which the places are counted: without the colors of a terminal, and each letter as one sign."""
    return unicodedata.normalize("NFC", _COLORS.sub("", text))


def tokens(text: str, signs: Signs = COMMON) -> list[Token]:
    """The tokens of a text, each sign in its first spelling. Colors of a terminal are no part of it."""
    text = cleaned(text)
    starts, found = [0, *(m.end() for m in re.finditer("\n", text))], []

    def place(at: int) -> Place:
        line = bisect_right(starts, at)
        return Place(line, at - starts[line - 1] + 1)

    at = end = 0
    while at < len(text):
        start = at
        m = signs.pattern.match(text, at)
        if not m:
            raise LanguageError(f"'{text[at]}' is not a sign of this language", place(at))
        at, kind = m.end(), str(m.lastgroup)
        word = signs.ascii.get(m[0], m[0])
        if kind == "word" and word != m[0]:
            kind = "bar" if word in BARS else "sign"
        if kind == "word" and word in signs.words:
            kind = "sign"
        if kind == "sign" and word in TYPES:
            kind = "type"
        if kind == "superscript":
            found.append(Token("sign", "^", place(start)))
            kind, word = "number", word.translate(SUPERSCRIPTS)
        if kind != "space":
            found.append(Token(kind, word, place(start)))
            end = at
    return [*found, Token("end", "", place(end))]


class Reader:
    """Takes one token after the other. A language has a subclass with a method for each of its parts."""

    signs = COMMON

    def __init__(self, text: str) -> None:
        self.all, self.at, self.depth = tokens(text, self.signs), 0, 0

    @property
    def now(self) -> Token:
        """The token that comes next."""
        return self.all[self.at]

    def expected(self, what: str) -> LanguageError:
        """An error that says what should stand here."""
        seen = f"'{self.now.text}'" if self.now.text else "the end of the text"
        return LanguageError(f"expected {what}, but there is {seen}", self.now.place)

    def take(self, sign: str) -> bool:
        """Goes on if this sign is there. Whether it was there."""
        if self.now.kind != "end" and self.now.text == sign:
            self.at += 1
            return True
        return False

    def need(self, sign: str, why: str) -> None:
        """Goes on if this sign is there. If not, it is an error."""
        if not self.take(sign):
            raise self.expected(f"'{sign}' {why}")

    def kind(self, kind: str, what: str) -> str:
        """The text of a token of this kind."""
        if self.now.kind != kind:
            raise self.expected(what)
        self.at += 1
        return self.all[self.at - 1].text

    def end(self, what: str) -> None:
        """An error if something is left."""
        if self.now.kind != "end":
            raise self.expected(f"the end of {what}")

    def many(self, one: Callable[[], T], sign: str = ",") -> tuple[T, ...]:
        """One or more, with this sign between them."""
        found = [one()]
        while self.take(sign):
            found.append(one())
        return tuple(found)

    def nested(self, inside: Callable[[], T]) -> T:
        """What stands in a block or in parentheses, if it is not too deep."""
        self.depth += 1
        if self.depth > DEEPEST:
            raise LanguageError(
                f"more than {DEEPEST} blocks or parentheses are inside of each other",
                self.now.place,
            )
        found = inside()
        self.depth -= 1
        return found


def part(of: type[Own], text: str, get: Callable[[Own], T], what: str) -> T:
    """A part of a program that is given as a text in Python. Its place, and that of a mistake, is the line of Python."""
    place = here()
    try:
        reader = of(text)
        found = get(reader)
        reader.end(what)
    except LanguageError as error:
        raise LanguageError(f"{error.reason} (in '{text}')", place) from None
    return placed(found, place)
