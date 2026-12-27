"""All papers on one page: how many of their numbers are CONFIRMED, REFUTED and OPEN. A click opens the page of a paper.

    python reproductions/papers.py                                # the same as a text
    python reproductions/papers.py --show                         # the pages in the browser
    python reproductions/papers.py --save folder                  # keeps them: index.html, and a page for each paper
    python reproductions/papers.py --show 2208.05601 1308.6270    # only these papers

The pages of the papers are those of claims.py.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import webbrowser
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar

from claims import Paper
from compare import HERE, name_of, script_of
from report import OPEN as OTHERS
from report import OPEN_PAPERS, SPREAD
from rows import Average, Row, counted, wrapped

from scalerqec.language.shown import Text
from scalerqec.pages import Shown, version

FORMAT = "scalerqec papers 1"


@dataclass(frozen=True)
class Papers(Shown):
    """Many papers. ``print(papers.page)`` is a text, `show` the pages with plots.

    Attributes:
        papers: The papers, with what was measured for them.
        all: Whether these are all papers of this folder. Otherwise the page says only of these how much of them does not
            agree.
    """

    papers: Sequence[Paper]
    all: bool = False

    _view: ClassVar[str] = str(HERE / "papers")
    _needs: ClassVar[tuple[str, ...]] = (str(HERE / "words"),)
    _title: ClassVar[str] = "Published results, measured again"

    @cached_property
    def _measured(self) -> list[tuple[Paper, list[Row], list[Average]]]:
        return [(x, x.rows, x.averages) for x in self.papers]

    @property
    def _moved(self) -> list[Paper]:
        """Papers with tests: what does not agree is among their claims."""
        return [x for x in self.papers if x.tests and x.study.others]

    @property
    def others(self) -> int:
        """So many curves and tables do not agree, and are not here."""
        if self.all:
            return OTHERS - sum(x.study.others for x in self._moved)
        return sum(_others(x) for x in self.papers)

    @property
    def counts(self) -> str:
        """The words of all curves and tables, and of all numbers."""
        wholes = Counter(x.word for _, _, all_ in self._measured for x in all_)
        words = Counter(row.outcome.word for _, rows, _ in self._measured for row in rows)
        return (
            f"{len(self.papers)} papers. {wholes.total()} curves and tables, each as a whole: {counted(wholes)}. "
            f"{words.total()} published numbers, each alone: {counted(words)}."
        )

    @property
    def limits(self) -> Iterator[str]:
        """What a reader has to know about these words."""
        if self.others:
            near, far, most = SPREAD
            papers, size = " of these papers", ""
            if self.all:
                papers = f", from {OPEN_PAPERS - len(self._moved)} papers,"
                here = OTHERS - self.others
                them = (
                    f"all {OTHERS}, with the {here} that {'is' if here == 1 else 'are'} here,"
                    if here
                    else "them"
                )
                size = f" Of {them} {near} are on average less than 10 % off, {far} are 10 to 35 % off, and {most} more."
            yield (
                f"Not here: {self.others} other curves and tables{papers} do not agree with ScaLERQEC so far, and we do not know "
                f"why.{size} So these pages show what agrees, and not how often a paper agrees."
            )
        if looked := sum(x.looked for x in self.papers):
            yield (
                f"{looked} of the {len(self.papers)} papers leave something open that was chosen after a look at their numbers. "
                "Their words hold for this choice, and their pages say what it is."
            )
        yield (
            "If the errors in a paper are right, one of its numbers has a wrong word with a probability of about 0.001. OPEN is no "
            "contradiction: the error in the paper or ours is too large for a word about this number alone."
        )

    @property
    def page(self) -> Text:
        """One line for each paper, and one for each of its curves and tables."""
        parts: list[list[str]] = [[self._title], [self.counts], *([x] for x in self.limits)]
        for paper, rows, averages in self._measured:
            s, words = paper.study, Counter(row.outcome.word for row in rows)
            lines = [
                f"{s.paper}  {s.title}. {s.authors}, {s.journal}",
                f"{len(rows)} numbers: {counted(words)}",
            ]
            parts.append([*lines, *(f"  {x.word:<9}  {x.ratio:<7.4g}{x.what}" for x in averages)])
        return Text("\n\n".join("\n".join(map(wrapped, part)) for part in parts), prose=True)

    def __str__(self) -> str:
        return str(self.page)

    def to_dict(self) -> dict[str, Any]:
        """Everything that the page shows, as numbers and text."""
        return {
            "format": FORMAT,
            "version": version(),
            "title": self._title,
            "counts": self.counts,
            "others": self.others,
            "limits": [*self.limits],
            "papers": [
                {
                    "paper": x.study.paper,
                    "title": x.study.title,
                    "authors": x.study.authors,
                    "journal": x.study.journal,
                    "page": f"{name_of(x.study.paper)}.html",
                    "measured": x.measured,
                    "words": Counter(row.outcome.word for row in rows),
                    "marked": sum(row.marked for row in rows),
                    "others": _others(x),
                    "looked": x.looked,
                    "about": sorted({row.group.head for row in rows}),
                    "averages": [y.to_dict() for y in averages],
                }
                for x, rows, averages in self._measured
            ],
        }

    def pages(self, folder: Path) -> Path:
        """Writes the page of all papers, index.html, and the page of each paper into a folder."""
        folder.mkdir(parents=True, exist_ok=True)
        for paper in self.papers:
            paper.save(folder / f"{name_of(paper.study.paper)}.html")
        return self.save(folder / "index.html")

    def show(self) -> Path:
        """Opens the pages in the browser."""
        path = self.pages(Path(tempfile.mkdtemp(prefix="scalerqec-")))
        webbrowser.open(path.as_uri())
        return path


def _others(paper: Paper) -> int:
    """The curves and tables of a paper that do not agree. With tests they are among its numbers."""
    return 0 if paper.tests else paper.study.others


def opened(papers: Sequence[str]) -> Papers:
    """These papers of the folder, or all of them, with their results."""
    from run import load, studies

    found = []
    for name in papers or studies():
        study = load(name)
        paper = getattr(sys.modules[script_of(name).stem], "paper", None) or Paper(study)
        paper.load()
        found.append(paper)
    return Papers(found, all=not papers)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("papers", nargs="*", help="arXiv numbers; without them, all papers")
    parser.add_argument("--show", action="store_true", help="open the pages in the browser")
    parser.add_argument("--save", default="", metavar="FOLDER", help="write the pages there")
    options = parser.parse_args()
    papers = opened(options.papers)
    if options.save:
        print(papers.pages(Path(options.save)))
    if options.show:
        print(papers.show())
    if not options.save and not options.show:
        print(papers.page)


if __name__ == "__main__":
    main()
