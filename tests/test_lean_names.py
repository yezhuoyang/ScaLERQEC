"""No name is declared in two files of a Lean library: Lean says so only when a file imports both, and that is after all others.

This test needs no Lean. It reads the files that the root of a library imports.
"""

import re
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
FOLDERS = [
    ROOT / x
    for x in (
        "src/scalerqec/written/lean",
        "src/scalerqec/certify/lean",
        "verified/core",
        "verified/prob",
    )
]
NOTHING = re.compile(r'/-|-/|--[^\n]*|"(?:[^"\\]|\\.)*"')
WORD = r"(?:«[^»]*»|[^\s:({\[⦃«,.$]+)(?:\.(?:«[^»]*»|[^\s:({\[⦃«,.$]+))*"
LINE = re.compile(
    r"^[ \t]*(?:@\[[^\]]*\]\s*)*(?P<how>(?:(?:private|protected|noncomputable|partial|unsafe|nonrec|scoped|local)\s+)*)"
    r"(?P<what>namespace|section|mutual|end|theorem|lemma|def|abbrev|structure|class(?:\s+inductive)?|inductive|opaque|axiom|instance)\b"
    rf"[ \t]*(?P<name>{WORD})?",
    re.MULTILINE,
)


def _code(text: str) -> str:
    """The text without its comments and strings. Comments can stand in comments."""
    parts, deep, last = [], 0, 0
    for found in NOTHING.finditer(text):
        sign = found[0]
        if not deep:
            parts.append(text[last : found.start()])
        if sign == "/-":
            deep += 1
        elif deep:
            deep -= sign == "-/"
        last = found.end()
    return " ".join([*parts, text[last:]])


def names(text: str) -> Iterator[str]:
    """The full names that a file declares."""
    around: list[str] = []
    for line in LINE.finditer(_code(text)):
        what, name = line["what"], line["name"] or ""
        if what == "namespace":
            around.append(name)
        elif what in ("section", "mutual"):
            around.append("")
        elif what == "end":
            around.pop()
        elif name and "private" not in line["how"]:
            if name.startswith("_root_."):
                yield name.removeprefix("_root_.")
            else:
                yield ".".join([*filter(None, around), name])


def twice(root: str, folders: list[Path]) -> dict[str, list[str]]:
    """The names that stand in two files which `root` imports, itself or through others."""
    where: dict[str, list[str]] = {}
    seen, waiting = {root}, [root]
    while waiting:
        module = waiting.pop()
        files = [f for x in folders if (f := x / f"{module.replace('.', '/')}.lean").exists()]
        if not files:
            continue  # it is not ours, such as Mathlib
        text = files[0].read_text(encoding="utf-8")
        for name in set(names(text)):
            where.setdefault(name, []).append(module)
        new = set(re.findall(r"^(?:public )?import (?:all )?([\w.]+)", text, re.MULTILINE)) - seen
        seen |= new
        waiting += new
    assert len(where) > 1, f"{root} has no names"
    return {name: sorted(x) for name, x in where.items() if len(x) > 1}


@pytest.mark.parametrize(
    "root",
    [
        "DecoderProof",
        "LerProof",
        "ScalerCore",
        "ScalerProb",
        "LogicalQ",
        "BicycleSix",
        "BicycleSixX",
        "CatStates",
    ],
)
def test_no_name_is_in_two_files(root):
    if not any((x / f"{root}.lean").exists() for x in FOLDERS):
        pytest.skip("the sources of the proofs are not here")
    assert twice(root, FOLDERS) == {}


def test_a_name_in_two_files_is_found(tmp_path):
    files = {
        "All": "import A\nimport B\ndef other := 0",
        "A": "namespace Q\n/-- /- def no := 0 -/ -/\nstructure Turns where\n  one : ℕ\nsection\nprivate def own := 0\nend\nend Q",
        "B": 'import A\nnamespace Q.R\ndef text := "end"\ntheorem _root_.Q.Turns (x : ℕ) : x = x := rfl\ndef Turns := 0\ndef own := 0\nend Q.R',
    }
    for name, text in files.items():
        (tmp_path / f"{name}.lean").write_text(text, encoding="utf-8")
    assert twice("All", [tmp_path]) == {"Q.Turns": ["A", "B"]}
    assert set(names(files["B"])) == {"Q.R.text", "Q.Turns", "Q.R.Turns", "Q.R.own"}
