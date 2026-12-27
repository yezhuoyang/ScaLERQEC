"""Asks Lean about the programs in the documentation, the published noise models and small codes of the library, and writes the answers into the package,
for people who do not have Lean. Then it writes what these programs print into the pages of the documentation.

    python verified/prob/records.py        after `lake build LogicalQ`; about 20 seconds for every text that is new,
                                           or that imports a file that has changed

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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGES = [ROOT / "docs/language.md", ROOT / "docs/noise.md"]
NOTEBOOKS = [ROOT / "tutorials/basics/16_programs_with_proofs.ipynb"]
SIZES = {
    "Surface": range(1, 10),
    "XZZX": range(1, 10),
    "Iceberg": range(1, 6),
    "Toric": range(1, 8),
    "Planar": range(1, 8),
}
BLOCK = re.compile(r"^```python\n(.*?)^```\n(?:\n```text\n(.*?)^```\n)?", re.MULTILINE | re.DOTALL)


def page(text: str) -> Iterator[tuple[re.Match[str], str]]:
    """The Python blocks of a page, run one after the other, and what each of them prints."""
    names: dict[str, object] = {"__name__": "page"}
    for block in BLOCK.finditer(text):
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            exec(compile(block[1], "page", "exec"), names)
        yield block, printed.getvalue()


def answers() -> dict[str, dict[str, str]]:
    """What Lean says about every text that the documentation and the library need."""
    from scalerqec.language.lean import Answer, Library, fingerprint

    ask, found = Library.ask, {}

    def asked(self: Library, text: str, theorems: int, *, again: bool = False) -> Answer | None:
        answer = ask(self, text, theorems, again=again)
        if not answer or not answer.good:
            raise SystemExit(f"Lean does not accept\n{text}\n{answer and answer.text}")
        found[fingerprint(text)] = {k: getattr(answer, k) for k in ("lean", "rules", "day")}
        print(len(found), re.findall(r"/-[-!]\s*(.*)", text)[0], flush=True)
        return answer

    Library.ask = asked
    visit()
    Library.ask = ask
    return found


def visit() -> None:
    """Look at every proof that the documentation, the noise models with a name and the library need."""
    from scalerqec import EM3NoiseModel, NoiseModel, SD6NoiseModel, SI1000NoiseModel, SIDNoiseModel
    from scalerqec.logicalq.library import LIBRARY

    for model in (SD6NoiseModel, SI1000NoiseModel, EM3NoiseModel, SIDNoiseModel, NoiseModel):
        print(model(0.001).written.proof.status)
    for name, family in LIBRARY.items():
        sizes = SIZES.get(name, ())
        for c in (*[family] * (not getattr(family, "_each", False)), *map(family, sizes)):
            print(c.proof.status)
    for text in (*(p.read_text(encoding="utf-8") for p in PAGES), *map(code, NOTEBOOKS)):
        for _ in page(text):
            pass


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
    from scalerqec.logicalq._lean import RULES

    found = answers()
    whole = {k: max(a[k] for a in found.values()) for k in ("lean", "day")}
    assert all(a["lean"] == whole["lean"] for a in found.values())
    proved = {name: found[name]["rules"] for name in sorted(found)}
    text = json.dumps({**whole, "proved": proved}, indent=1)
    RULES.records.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(len(found), "texts are proved")
    # the pages show what people see who do not have Lean
    alone = {"SCALERQEC_LEAN": "off", "SCALERQEC_PROOFS": str(ROOT / "no such folder")}
    subprocess.run([sys.executable, __file__, "show"], env={**os.environ, **alone}, check=True)


if __name__ == "__main__":
    show() if sys.argv[1:] == ["show"] else main()
