"""All papers on one page: how many of their numbers are reproduced by a proof, and, as a cross-check by measurement, how many are
CONFIRMED, REFUTED and OPEN. A click opens the page of a paper.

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
from compare import HERE, WRITTEN, name_of, script_of
from report import OPEN, OPEN_PAPERS
from report import counts as counted_all
from rows import Average, Row, counted, wrapped

from scalerqec.claims.words import REFUTED
from scalerqec.language.shown import Text, listed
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
    _needs: ClassVar[tuple[str, ...]] = (str(HERE / "words"), str(HERE / "proved"))
    _title: ClassVar[str] = "Published results"

    @cached_property
    def _measured(self) -> list[tuple[Paper, list[Row], list[Average]]]:
        return [(x, x.rows, x.averages) for x in self.papers]

    @cached_property
    def proved(self) -> dict[str, Any]:
        """What is proved about all of the numbers, as `Paper.proved` says it for one paper."""
        from bounds import all_closed, told, waits

        found = [x.proved for x in self.papers]
        all_ = {
            k: sum(x[k] for x in found)
            for k in ("bare", "reproduced", "codes", "both", "one", "least", "outside")
        }
        out = {
            **all_,
            "what": listed([x["what"] for x in found if x["reproduced"] or x["codes"]]),
            "says": "",
            "closed": all_closed(x.study for x in self.papers),
            "waits": waits([x.study.paper for x in self.papers if x.proved["rows"]]),
        }
        return {**out, "text": told(out, sum(len(rows) for _, rows, _ in self._measured))}

    @property
    def others(self) -> int:
        """So many curves and tables of these papers do not agree, and are not here."""
        return sum(x.study.others for x in self.papers)

    @property
    def further(self) -> tuple[int, int]:
        """So many comparisons with so many papers that have no page, because nothing of them agrees so far."""
        if not self.all:
            return 0, 0
        some = [x.study.others for x in self.papers if x.study.others]
        return OPEN - sum(some), OPEN_PAPERS - len(some)

    @property
    def counts(self) -> str:
        """The words of all curves and tables, and of all numbers."""
        wholes = Counter(x.word for _, _, all_ in self._measured for x in all_)
        words = Counter(row.outcome.word for _, rows, _ in self._measured for row in rows)
        return (
            f"{len(self.papers)} papers. {wholes.total()} curves and tables, each measured as a whole: {counted(wholes)}. "
            f"{words.total()} published numbers, each measured alone: {counted(words)}."
        )

    @property
    def limits(self) -> Iterator[str]:
        """What a reader has to know about these words."""
        if self.others:
            some = sum(x.study.others > 0 for x in self.papers)
            yield (
                f"Not here: {self.others} other curves and tables of {some} of these papers do not agree with ScaLERQEC so far, and "
                "we do not know why. So these pages do not say how often a paper agrees."
            )
        comparisons, papers = self.further
        if papers:
            refuted = [
                (x.study, some)
                for x, _, averages in self._measured
                if (some := [y.ratio for y in averages if y.word == REFUTED])
            ]
            n = counted_all(refuted)
            here = (
                f" and {n['refuted']} that {_is(n['refuted'])} here as REFUTED" if refuted else ""
            )
            yield (
                f"{papers} further papers have no page, because nothing of them agrees so far, in {comparisons} comparisons. With "
                f"the {self.others} above{here}, these are {n['open']} comparisons from {n['open_papers']} papers that do not agree: "
                f"{n['near']} are on average less than 10 % off, {n['far']} are 10 to 35 % off, and {n['most']} more."
            )
        if looked := sum(x.looked for x in self.papers):
            unknown = sum(
                not x.looked and any(c.looked is None for c in x.choices) for x in self.papers
            )
            more = f" For {unknown} more, nobody wrote down when it was chosen." if unknown else ""
            yield (
                f"{looked} of the {len(self.papers)} papers leave something open that was chosen after a look at their numbers. "
                f"Their words hold for this choice, and their pages say what it is.{more}"
            )
        if assumed := sum(bool(x.assumed) for x in self.papers):
            yield (
                "Where a paper does not say what its error bars mean, we say what we assumed, and what would change. This is so "
                f"for {assumed} of the {len(self.papers)} papers."
            )
        yield (
            "If the errors in a paper are right, one of its numbers has a wrong word with a probability of about 0.001. OPEN is no "
            "contradiction: the error in the paper or ours is too large for a word about this number alone."
        )

    @property
    def alerts(self) -> Iterator[str]:
        """What nobody may overlook, in a few words. `limits` says more about it."""
        here = sum(x.word == REFUTED for _, _, averages in self._measured for x in averages)
        away = self.others + self.further[0]
        if n := here + away:
            where = (
                f": {here} {_is(here)} shown here, {away} {_is(away)} only counted" if away else ""
            )
            some = "curve or table does" if n == 1 else "curves and tables do"
            yield f"{n} {some} not agree{where}."
        if n := sum(x.looked for x in self.papers):
            yield f"For {n} of the {len(self.papers)} papers, a choice was made after a look at the numbers."
        if n := sum(bool(x.assumed) for x in self.papers):
            yield f"{n} of the {len(self.papers)} papers {'does' if n == 1 else 'do'} not say what {'its' if n == 1 else 'their'} errors are: we assumed it."

    @property
    def why(self) -> str:
        """Why some curves and tables are only counted."""
        return (
            "We do not know yet why these curves and tables do not agree, so we only count them. The reason can be a decoder that "
            "is not public, a setting that the paper does not mention, our reading of the text, or a detail of our circuits. The "
            "details at the end say how large the differences are."
        )

    @property
    def page(self) -> Text:
        """One line for each paper, and one for each of its curves and tables."""
        parts: list[list[str]] = [[self._title], [self.proved["text"]], [self.counts]]
        parts += [[x] for x in self.limits]
        for paper, rows, averages in self._measured:
            s, words = paper.study, Counter(row.outcome.word for row in rows)
            lines = [
                f"{s.paper}  {s.title}. {s.authors}, {s.journal}",
                *([paper.proved["text"]] if paper.proved["rows"] else []),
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
            "proved": self.proved,
            "counts": self.counts,
            "others": self.others,
            "further": dict(zip(("comparisons", "papers"), self.further)),
            "limits": [*self.limits],
            "alerts": [*self.alerts],
            "why": self.why,
            "written": WRITTEN,
            "papers": [
                {
                    "paper": x.study.paper,
                    "title": x.study.title,
                    "authors": x.study.authors,
                    "journal": x.study.journal,
                    "page": f"{name_of(x.study.paper)}.html",
                    "proved": {
                        k: x.proved[k] for k in ("bare", "reproduced", "codes", "both", "one")
                    },
                    "measured": x.measured,
                    "words": Counter(row.outcome.word for row in rows),
                    "marked": sum(row.marked for row in rows),
                    "others": x.study.others,
                    "looked": x.looked,
                    "assumed": len(x.assumed),
                    "specified": sum(y.what in _specified(rows) for y in averages),
                    "picture": x.picture,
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


def _specified(rows: Sequence[Row]) -> set[str]:
    """The curves and tables whose circuits and noise are programs with a specification."""
    return {row.what for row in rows if row.group.written == "program"}


def _is(n: int) -> str:
    return "is" if n == 1 else "are"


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
