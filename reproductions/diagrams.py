"""The codes, circuits and programs of the papers as diagrams, one page for each paper.

    python reproductions/diagrams.py 2308.08648                  # the page in the browser
    python reproductions/diagrams.py --save folder               # the pages of all papers

A button for each curve or table shows its smallest experiment. In Python, `drawn` gives any of them.
"""

from __future__ import annotations

import argparse
import inspect
import tempfile
import webbrowser
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.error import URLError

import stim
from compare import Item, call, labels, name_of
from run import load, studies

from scalerqec.diagrams import Diagram, diagram
from scalerqec.logicalq import Trial


def made(item: Item, point: dict[str, Any]) -> Iterator[Diagram]:
    """What an item counts at this point: a program with its codes and its noise, a circuit, or a list of errors."""
    for make in dict.fromkeys(x for x in (item.build, item.of) if x):
        known = labels(point)
        for given in (make, item.noise or make):
            for name, one in inspect.signature(given).parameters.items():
                if one.default is one.empty and one.kind is not one.VAR_KEYWORD:
                    known.setdefault(name, 3)
        found = call(make, **known)
        noise = call(item.noise, **known) if item.noise else None
        if isinstance(found, Trial):
            yield diagram(found, noise=noise)
        elif isinstance(found, stim.Circuit | stim.DetectorErrorModel):
            yield diagram(found)
        else:
            circuit = getattr(found, "circuit", found)
            yield diagram(found if callable(circuit) else circuit)


def drawn(item: Item, point: dict[str, Any]) -> list[Diagram]:
    """The diagrams of what an item counts at this point."""
    return [*made(item, point)]


def smallest(item: Item, points: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The point with the smallest distance, size or number of rounds, which are its labels that are whole numbers."""

    def size(point: dict[str, Any]) -> tuple[float, ...]:
        some = labels(point)
        return tuple(some[k] for k in sorted(some) if isinstance(some[k], int))

    return min(points, key=lambda p: (len(size(p)), size(p)))


def of_paper(paper: str) -> Diagram | None:
    """All items of a paper that have a circuit or a program, as one page."""
    study, found, seen = load(paper), [], set[str]()
    for item in study.items:
        try:
            some = drawn(item, smallest(item, study.published()[item.name]["points"]))
        except (URLError, TimeoutError):  # it uses circuits that the authors have published
            continue
        for i, d in enumerate(some):
            text = "".join(p.svg for p in d.parts)
            if text not in seen:
                seen.add(text)
                found.append((item.name + (f", {i + 1}" if i else ""), d))
    if not found:
        return None
    return replace(found[0][1], title=f"arXiv:{paper}", family=tuple(found))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("papers", nargs="*", help="arXiv numbers; without them, all papers")
    parser.add_argument("--save", default="", metavar="FOLDER", help="write the pages there")
    options = parser.parse_args()
    if not options.papers and not options.save:
        parser.error("name a paper, or a folder for all of them")
    folder = Path(options.save or tempfile.mkdtemp(prefix="scalerqec-"))
    folder.mkdir(parents=True, exist_ok=True)
    for paper in options.papers or studies():
        if of := of_paper(paper):
            path = of.save(folder / f"{name_of(paper)}.diagram.html")
            print(path, flush=True)
            if not options.save:
                webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
