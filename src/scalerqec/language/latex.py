"""The same texts for papers. ``x.proof.latex`` uses it."""

from __future__ import annotations

import re

_SIGNS = {
    "·": r"\cdot ",
    "−": "-",
    "←": r"\leftarrow ",
    "→": r"\to ",
    "↦": r"\mapsto ",
    "⟨": r"\langle ",
    "⟩": r"\rangle ",
    "⟦": r"[\![",
    "⟧": r"]\!]",
    "{": r"\{",
    "}": r"\}",
    "≔": r"\mathrel{:=}",
    "⊨": r"\models ",
    "∈": r"\in ",
    "∏": r"\prod ",
    "∴": r"\therefore ",
    "⊕": r"\oplus ",
    "¬": r"\neg ",
    "∧": r"\wedge ",
    "∨": r"\vee ",
    "≤": r"\le ",
    "≥": r"\ge ",
    "ℕ": r"\mathbb{N}",
    "𝔹": r"\mathbb{B}",
    "𝒬": r"\mathcal{Q}",
    "⇒": r"\Rightarrow ",
    "✗": r"\times ",
    "✓": r"\checkmark ",
    " ": r"\ ",
    "\\": r"\backslash ",
    **{c: "\\" + c for c in "_%&#$"},
}
_SMALL = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789")
_PARTS = re.compile(
    r"\^(?P<up>\((?:[^()]|\([^()]*\))*\)|\w+)|(?P<low>[₀-₉]+)|(?P<high>[⁰¹²³⁴-⁹]+)"
    r"|(?P<bar>[A-Z]\u0304|Ȳ)|(?P<paulis>(?<!\w)[IXYZ]+(?!\w))|(?P<word>(?:[A-Z]-)?[A-Za-z]\w+(?: [A-Za-z]\w+)*)|(?P<sign>.)",
    re.DOTALL,
)


def tex(text: str) -> str:
    """The text in the mathematical mode of LaTeX. It needs the package amsmath."""

    def part(m: re.Match[str]) -> str:
        found, kind = m[m.lastgroup or 0], m.lastgroup
        if kind == "up":
            return f"^{{{tex(found)}}}"
        if kind in ("low", "high"):
            return f"{'_' if kind == 'low' else '^'}{{{found.translate(_SMALL)}}}"
        if kind == "bar":
            return rf"\bar{{{found.replace('Ȳ', 'Y')[0]}}}"
        if kind == "word":
            return rf"\text{{{found.replace('_', chr(92) + '_')}}}"
        return found if kind == "paulis" else _SIGNS.get(found, found)

    return _PARTS.sub(part, text)


__all__ = ["tex"]
