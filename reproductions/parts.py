"""The parts of a large file for Lean, one file each. `scalerqec.claims.schemes.parts` says how it is cut.

python reproductions/parts.py folder/Memory35X.lean            # writes folder/Memory35X/Code.lean, …, and folder/Memory35X.lean stays
python reproductions/parts.py folder/Memory35X.lean --check    # and Lean checks them, those without a common part side by side
"""

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

from scalerqec.claims.schemes.parts import check, divided, lean_of, place_of, write
from scalerqec.language.lean import Installation
from scalerqec.logicalq._lean import RULES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("file", type=Path, help="the whole text, folder/<name of the theorem>.lean")
    parser.add_argument("--check", action="store_true", help="let Lean check the parts")
    parser.add_argument(
        "--compiled",
        default="",
        help="folders with the compiled rules, instead of those of this checkout",
    )
    parser.add_argument("--memory", type=int, default=8000, help="how many MB one run may use")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--fine", action="store_true", help="cut the rate, too, to save memory")
    given = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    text, name, folder = given.file.read_text(encoding="utf-8"), given.file.stem, given.file.parent
    parts = divided(text, name, given.fine)
    if given.check:
        project = Installation(
            Path(__file__).parents[1] / RULES.project, replace(RULES, memory=given.memory)
        )
        run = lean_of(project, given.compiled)
        why = check(
            text,
            name,
            folder,
            run,
            lambda x: project.rules(x) + given.compiled,
            given.workers,
            given.fine,
        )
        print(why or f"{name}: Lean has checked all {len(parts)} parts")
        sys.exit(bool(why))
    for part in parts:
        at = place_of(folder, name, part)
        at.parent.mkdir(parents=True, exist_ok=True)
        write(part, at)
        print(at.with_suffix(".lean"))


if __name__ == "__main__":
    main()
