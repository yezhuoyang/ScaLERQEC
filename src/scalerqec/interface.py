"""Convert a text file of shots into JSON.

    python -m scalerqec.interface shots.txt

Every line holds the bits of one shot, such as 010101011: the last bit is the observable, the others
are the detectors. The output is [detectors, observables], two nested lists of true and false with
one row per shot. To get numpy arrays instead, use stim.read_shot_data_file(format="01").
"""

from __future__ import annotations

import json
import os
import sys


def parse_line(line: str) -> tuple[list[bool], list[bool]] | None:
    """(detectors, [observable]) of one line, or None if it is blank."""
    bits = line.strip()
    if not bits:
        return None
    if set(bits) - {"0", "1"}:
        raise ValueError(f"expected a line of 0 and 1, not {bits!r}")
    return [bit == "1" for bit in bits[:-1]], [bits[-1] == "1"]


def read_file(path: str | os.PathLike[str]) -> tuple[list[list[bool]], list[list[bool]]]:
    """The detectors and the observables of all shots in a file."""
    with open(path, encoding="utf-8") as file:
        shots = [shot for shot in map(parse_line, file) if shot]
    if len({len(detectors) for detectors, _ in shots}) > 1:
        raise ValueError(f"{path}: the lines have different lengths")
    return [detectors for detectors, _ in shots], [observable for _, observable in shots]


def main() -> None:
    """Print the shots of the file that the command line names, as JSON."""
    if len(sys.argv) != 2:
        sys.exit("usage: python -m scalerqec.interface FILE")
    print(json.dumps(read_file(sys.argv[1])))


if __name__ == "__main__":
    main()
