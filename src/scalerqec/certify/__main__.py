"""Command line: ``python -m scalerqec.certify circuit.stim``."""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

from ._lean import LeanError
from ._model import Unsupported
from ._rates import CLASSES, GIVEN, Contradiction, error_rate


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scalerqec.certify",
        description="Both ends of a logical error rate, as far as they are proved.",
    )
    parser.add_argument("circuit", type=Path, help="a noisy Stim circuit")
    parser.add_argument("--decoder", default=GIVEN, help=f"by default {CLASSES[GIVEN]!r}")
    parser.add_argument("--at-most", metavar="RATE", help="a claim, such as 1/1000")
    parser.add_argument("--at-least", metavar="RATE", help="a claim, such as 1/10000")
    parser.add_argument("--observable", type=int, help="which one, if the circuit has several")
    parser.add_argument(
        "--check",
        action="store_true",
        help="let Lean check what the records do not have; this can take hours",
    )
    parser.add_argument("--directory", type=Path, help="where the files for Lean are kept")
    parser.add_argument("--derivation", action="store_true", help="also show the derivations")
    return parser


def main(arguments: list[str] | None = None) -> int:
    """Returns 0, or 1 if a claim is open or refuted, or if there is an error."""
    options = vars(_parser().parse_args(arguments))
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf8")
    circuit, derivation = options.pop("circuit"), options.pop("derivation")
    try:
        found = error_rate(circuit, options.pop("decoder"), **options)
    except (Unsupported, LeanError, Contradiction, ImportError, OSError, ValueError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(found)
    if derivation:
        print(f"\n{found.derivation()}")
    if options["at_most"] is None and options["at_least"] is None:
        return 0
    print(f"The claim is {found.claim}" + (f": {found.why}" if found.why else ""))
    return int(found.claim != "proved")


if __name__ == "__main__":
    sys.exit(main())
