"""Asks Lean for the theorems of `scalerqec.certify.surface_memory`, one for each distance, and writes them into the package.

    python verified/rates/curves.py 3 5 7       looks for the coefficients, and proves the theorems with them
    python verified/rates/curves.py --again     proves again what is recorded, all distances or the given ones

A record has the coefficients, the printed derivations, the day and the time. The proof itself is not kept: Lean makes it again
in some seconds. This needs `scalerqec lean --build rates`, and up to 5 GB of memory.
"""

import argparse
import json

from scalerqec.certify import _curves as curves
from scalerqec.certify import _lean as lean


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("distances", type=int, nargs="*")
    parser.add_argument("--again", action="store_true")
    asked = parser.parse_args()
    lean.library()
    known = curves._records() if curves.RECORDS.exists() else {}
    for d in asked.distances or known:
        found = curves.prove(known[d] if asked.again else curves.search(d))
        print(found, flush=True)
        data = json.loads(curves.RECORDS.read_text("utf-8")) if curves.RECORDS.exists() else {}
        some = {**data.get("surface_memory", {}), str(d): curves.written(found)}
        data = {
            "lean": found.lean,
            "surface_memory": {k: some[k] for k in sorted(some, key=int)},
        }
        text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
        curves.RECORDS.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
