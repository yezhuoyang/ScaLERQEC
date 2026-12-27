"""``python -m scalerqec.notebook``: brings the bar into a JupyterLab of another environment."""

import argparse
import sys
from pathlib import Path

from .front import install


def main(words: list[str] | None = None) -> None:
    """The command."""
    read = argparse.ArgumentParser(
        prog="python -m scalerqec.notebook",
        description="Copies the extension with the bar of ScaLERQEC to where JupyterLab finds it. "
        "It is only needed if JupyterLab runs in another environment than your kernel.",
    )
    read.add_argument("command", choices=["install"])
    read.add_argument("--folder", type=Path, help='a "data" folder of `jupyter --paths`')
    place = install(read.parse_args(words).folder)
    sys.stdout.write(f"wrote {place}\nLoad the page of JupyterLab again.\n")


if __name__ == "__main__":
    main()
