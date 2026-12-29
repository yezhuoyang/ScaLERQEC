"""Writes the theorems about published papers, and the programs of these papers, into the catalogue of the package.

    python reproductions/catalogue.py            # src/scalerqec/proved.json, from the records in this folder
    python reproductions/catalogue.py --check    # only says whether it is up to date

`scalerqec.proved` reads this file. Only the statements are in it: what Lean has checked, and which file it comes from.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
CATALOGUE = HERE.parent / "src" / "scalerqec" / "proved.json"
sys.path.insert(0, str(HERE))

from run import load, studies  # noqa: E402
from theorems import DECODERS  # noqa: E402

from scalerqec.logicalq import library  # noqa: E402
from scalerqec.logicalq.rounds import bicycle_round  # noqa: E402


def file_of(paper: str, start: str) -> str:
    """The script about a paper: p….py has its theorems, and s….py its programs and tests."""
    found = HERE / f"{start}{paper.replace('.', '_').replace('/', '_').replace('-', '_')}.py"
    return f"reproductions/{found.name}" if found.exists() else ""


def _read(name: str) -> Any:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def _theorems(titles: dict[str, str]) -> list[dict[str, Any]]:
    found = []
    for title, record in _read("theorems.json").items():
        paper, _, name = title.partition(" ")
        code = record["says"].startswith("code ")
        covers = f"the circuit and the p in the statement; decoder: {DECODERS.get(paper)}"
        found.append(
            {
                "kind": "code" if code else "paper",
                "name": name,
                "about": f"{'a code' if code else 'a published number'} of {titles[paper]}, arXiv:{paper}",
                "says": record["says"],
                "covers": "this code" if code else covers,
                "use": file_of(paper, "p"),
                "lean": record["lean"],
                "day": record["day"],
            }
        )
    return found


def _programs(titles: dict[str, str]) -> list[dict[str, Any]]:
    records = _read("programs.json")
    found = dict[tuple[str, str], dict[str, Any]]()
    for paper, items in records["papers"].items():
        for item, rows in items.items():
            for row in rows:
                if row["checked"] and (row["program"], row["spec"]) not in found:
                    found[row["program"], row["spec"]] = {
                        "kind": "program",
                        "name": row["program"],
                        "about": f"{item}, in {titles[paper]}, arXiv:{paper}",
                        "says": row["spec"],
                        "covers": row["covers"],
                        "use": file_of(paper, "s"),
                        "lean": records["lean"],
                        "day": records["day"],
                    }
    return list(found.values())


def _bicycles() -> list[dict[str, Any]]:
    """The codes of the package whose text takes seconds to write."""
    records = json.loads(
        (Path(library.__file__).with_name("proofs.json")).read_text(encoding="utf-8")
    )
    found = []
    for size in ("[[72,12,6]]", "[[144,12,12]]"):
        of = f"the bivariate bicycle code {size}"
        for kind, name, about, what in (
            ("code", "bicycle", of, library.bicycle(size)),
            ("program", "bicycle_round", f"a round of all checks: {of}", bicycle_round(size)),
        ):
            module = "logicalq" if kind == "code" else "logicalq.rounds"
            found.append(
                {
                    "kind": kind,
                    "name": f"{name} {size}",
                    "about": about,
                    "says": str(what.spec),
                    "covers": "this code",
                    "use": f"from scalerqec.{module} import {name}; {name}('{size}')",
                    "lean": records["lean"],
                    "day": records["day"],
                }
            )
    return found


def catalogue() -> str:
    """The text of the file."""
    titles = {name: load(name).title for name in studies()}
    rows = [*_bicycles(), *_theorems(titles), *_programs(titles)]
    return json.dumps(rows, indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    text = catalogue()
    same = CATALOGUE.exists() and CATALOGUE.read_text(encoding="utf-8") == text
    if "--check" in sys.argv[1:]:
        print("up to date" if same else "out of date: run python reproductions/catalogue.py")
        return 0 if same else 1
    CATALOGUE.write_text(text, encoding="utf-8", newline="\n")
    print(f"{text.count('kind')} entries, {len(text.encode()) / 1000:.0f} kB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
