"""The codes, circuits and programs of the papers as diagrams, one page for each paper.

    python reproductions/diagrams.py 2308.08648                  # the page in the browser
    python reproductions/diagrams.py --save folder               # the pages of all papers

The buttons with ✓ are the proved statements about its numbers. The others show the smallest experiment of each curve or table. In Python, `proved` and
`drawn` give any of them.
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
from theorems import Whole, groups, record

from scalerqec.claims.schemes.form import AtP, Form
from scalerqec.diagrams import Diagram, diagram
from scalerqec.diagrams._forms import of_form
from scalerqec.diagrams._show import of_code, of_theorem
from scalerqec.logicalq import Code, Trial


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


def proved(of: Whole) -> Diagram:
    """A statement about a paper with all its layers. The check mark needs a record that Lean has checked it with the rules of today."""
    found = record(of)
    status = (
        f"✓ All layers checked by Lean {found['lean']}"
        if found
        else "NOT PROVED: there is no record of Lean for the rules of today"
    )
    if isinstance(of.of, Form):
        form = of.of.of if isinstance(of.of, AtP) else of.of
        return of_form(form, status, found["says"] if found else "", of.code)
    return of_code(of.of, status) if isinstance(of.of, Code) else of_theorem(of.of, status)


def statements(paper: str) -> list[tuple[str, Diagram]]:
    """The proved statements about a paper, each with its name."""
    every = [of for about in groups(paper) for of in about.files if record(of)]
    return [(f"✓ {of.file.partition(' ')[2]}", proved(of)) for of in every]


def smallest(item: Item, points: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The point with the smallest distance, size or number of rounds, which are its labels that are whole numbers."""

    def size(point: dict[str, Any]) -> tuple[float, ...]:
        some = labels(point)
        return tuple(some[k] for k in sorted(some) if isinstance(some[k], int))

    return min(points, key=lambda p: (len(size(p)), size(p)))


def of_paper(paper: str) -> Diagram | None:
    """The proved statements of a paper, and all its items that have a circuit or a program, as one page."""
    study, found, seen = load(paper), statements(paper), set[str]()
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
