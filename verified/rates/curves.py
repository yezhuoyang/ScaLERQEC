"""Asks Lean for the theorems of `scalerqec.certify.surface_memory`, one for each distance and decoder, and writes them into the package.

    python verified/rates/curves.py 3 5 7       looks for the coefficients, and proves the theorems with them
    python verified/rates/curves.py --again     proves again what is recorded, all distances or the given ones
    … --weights balanced                        only for these weights of the decoder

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
    parser.add_argument("--weights", choices=[*curves.WEIGHTS])
    asked = parser.parse_args()
    lean.library()
    known = curves._records()
    for w in [asked.weights] if asked.weights else curves.WEIGHTS:
        for d in asked.distances or [d for d, of in known if of == w]:
            found = curves.prove(known[d, w] if asked.again else curves.search(d, weights=w))
            print(found, flush=True)
            store(found)


def store(found: curves.RateCurve) -> None:
    """Writes one theorem into the records of the package."""
    data = json.loads(curves.RECORDS.read_text("utf-8")) if curves.RECORDS.exists() else {}
    all_ = data.get("surface_memory", {})
    some = {**all_.get(found.weights, {}), str(found.distance): curves.written(found)}
    all_ = {**all_, found.weights: {d: some[d] for d in sorted(some, key=int)}}
    data = {
        "lean": found.lean,
        "surface_memory": {w: all_[w] for w in curves.WEIGHTS if w in all_},
    }
    text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    curves.RECORDS.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
