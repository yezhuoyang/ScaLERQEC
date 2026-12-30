"""Asks Lean about the programs in the documentation, the published noise models, and small codes and rounds of the
library, and writes the answers into the package, for people who do not have Lean. Then it writes what these programs print
into the pages of the documentation.

    python verified/prob/records.py        after `lake build LogicalQ`; a few minutes if a file has changed that all of
                                           the texts import
    python verified/prob/records.py --output trial.json    a trial: the package and the pages stay as they are

A test tells when this has to run again.
"""

import contextlib
import io
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Any

import bicycle72

from scalerqec.claims.theorems import Theorem, theorem
from scalerqec.language.lean import Answer, Library
from scalerqec.language.python import run
from scalerqec.logicalq import Program
from scalerqec.logicalq._lean import RULES

ROOT = Path(__file__).resolve().parents[2]
PAGES = [ROOT / "docs/one_example.md", ROOT / "docs/language.md", ROOT / "docs/noise.md"]
NOTEBOOKS = [
    ROOT / "tutorials/basics/00_one_example.ipynb",
    ROOT / "tutorials/basics/16_programs_with_proofs.ipynb",
    ROOT / "tutorials/basics/17_read_a_proof.ipynb",
]
SIZES = {
    "Surface": range(1, 12),
    "XZZX": range(1, 10),
    "Toric": range(1, 8),
    "Planar": range(1, 8),
    "Color": (3, 5),
    "Iceberg": range(1, 6),
    "SurfaceRound": range(2, 10),
    "SurfaceRoundCZ": range(2, 10),
    "SurfaceRoundH": range(2, 10),
    "ToricRound": range(2, 8),
    "PlanarRound": range(2, 8),
    "ColorRound": (3, 5),
    "memory_program(SurfaceRound)": (3, 5, 7, 9, 11),  # each with every number of rounds
}
NAMES = [
    *(f"{name}({size})" for name, sizes in SIZES.items() for size in sizes),
    *(
        f'{name}("{code}")'
        for name in ("bicycle", "bicycle_round")
        for code in ("[[72,12,6]]", "[[144,12,12]]")
    ),
]
"""What people can use without Lean, as they write it in Python."""
BLOCK = re.compile(r"^```python\n(.*?)^```\n(?:\n?```text\n(.*?)^```\n)?", re.MULTILINE | re.DOTALL)


def page(text: str) -> Iterator[tuple[re.Match[str], str]]:
    """The Python blocks of a page, run one after the other, and what each of them prints."""
    names: dict[str, Any] = {"__name__": "page"}
    for block in BLOCK.finditer(text):
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            run(block[1], "page", names)
        yield block, printed.getvalue()


def answers() -> dict[str, Answer | None]:
    """What Lean says about every text that the documentation and the library need."""
    ask, texts = Library.ask, {}

    def later(self: Library, text: str, theorems: int, **options: Any) -> Answer | None:
        if self.name != RULES.name:  # a decoder of a theorem has a record of its own
            return ask(self, text, theorems, **options)
        texts[text] = theorems
        return Answer(True)  # so that nothing else is tried in its place

    Library.ask = later  # only collect them: Lean is faster if it gets all of them at once
    visit()
    Library.ask = ask
    print(len(texts), "texts", flush=True)
    return dict(zip(texts, RULES.ask_all(list(texts.items()), here=True), strict=True))


@cache
def named(name: str) -> Any:
    """What has this name in Python."""
    from scalerqec.logicalq import library, rounds

    return eval(name, {**vars(library), **vars(rounds)})


def visit() -> None:
    """Look at every proof that the documentation, the noise models with a name and the library need."""
    from scalerqec import EM3NoiseModel, NoiseModel, SD6NoiseModel, SI1000NoiseModel, SIDNoiseModel
    from scalerqec.logicalq import noises
    from scalerqec.logicalq.library import LIBRARY

    for model in (SD6NoiseModel, SI1000NoiseModel, EM3NoiseModel, SIDNoiseModel, NoiseModel):
        print(model(0.001).written.proof.status)
    for name in noises.__all__:
        print(getattr(noises, name).proof.status)
    families = [f for f in LIBRARY.values() if not getattr(f, "_each", False)]
    for c in (*families, *map(named, NAMES)):
        print(c.proof.status)
        if isinstance(c, Program) and not c.repeated.gap:
            print(c.repeated.status)
    for ends in (bicycle72.BOTH, bicycle72.SIMPLE):
        look(theorem(bicycle72.text(ends)))
    look(theorem(bicycle72.small()))
    look(theorem(bicycle72.sweep()))
    for text in (*(p.read_text(encoding="utf-8") for p in PAGES), *map(code, NOTEBOOKS)):
        for _ in page(text):
            pass


def look(of: Theorem) -> None:
    """Look at the proof of a theorem and at those of its parts."""
    print(of.proof.status, of.circuit.proof.status, of.noise.proof.status)


def code(path: Path) -> str:
    """The cells of a notebook and the answers to its exercises, as a page. The first cell of code is only for Colab."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    texts = [(c["cell_type"], "".join(c["source"])) for c in cells]
    colab = next(text for kind, text in texts if kind == "code")
    parts = [f"```python\n{t}\n```\n" if kind == "code" else t for kind, t in texts if t != colab]
    return "\n".join(parts)


def show() -> None:
    """Write into the pages what their programs print."""
    for file in PAGES:
        old, new, at = file.read_text(encoding="utf-8"), "", 0
        for block, printed in page(old):
            if block[2] is not None:
                new += old[at : block.start(2)] + printed
                at = block.end(2)
        file.write_text(new + old[at:], encoding="utf-8", newline="\n")


def main() -> None:
    trial = Path(sys.argv[2]) if sys.argv[1:2] == ["--output"] else None
    records = trial or RULES.records
    RULES.write(records, answers(), {name: named(name).proof.lean for name in NAMES})
    if trial:
        return
    # the pages show what people see who do not have Lean
    alone = {"SCALERQEC_LEAN": "off", "SCALERQEC_PROOFS": str(ROOT / "no such folder")}
    subprocess.run([sys.executable, __file__, "show"], env={**os.environ, **alone}, check=True)


if __name__ == "__main__":
    show() if sys.argv[1:] == ["show"] else main()
