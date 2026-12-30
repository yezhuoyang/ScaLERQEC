"""Has Lean prove `scalerqec.certify.every_surface_memory` for SD6 and SI1000, and writes both theorems into the package.

    python verified/rates/every.py            looks for the numbers, and proves the theorems with them
    python verified/rates/every.py --again    proves again what is recorded
    python verified/rates/every.py --show     only shows the numbers

This needs `scalerqec lean --build rates`. Lean takes some seconds for each.
"""

import argparse
import json

from scalerqec import SD6NoiseModel, SI1000NoiseModel
from scalerqec.certify import _every as every
from scalerqec.certify import _lean as lean
from scalerqec.certify._noise import rates_of, strengths_of

MODELS = (SD6NoiseModel, SI1000NoiseModel)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--again", action="store_true")
    parser.add_argument("--show", action="store_true")
    asked = parser.parse_args()
    texts = []
    for rates in map(rates_of, MODELS):
        lines = every._every(rates).strengths if asked.again else strengths_of(rates)
        if asked.show:
            print(rates.name, *(" ".join(map(str, x)) for x in lines), sep="\n")
            continue
        lean.library()
        found = every.prove(rates, lines)
        print(found, found.derivation(), sep="\n")
        texts.append(json.dumps(every.written(found), ensure_ascii=False, indent=1))
    if texts:
        every.RECORD.write_text("[\n" + ",\n".join(texts) + "\n]\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
