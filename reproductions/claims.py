"""A paper as claims: every published number is measured again, and gets one of the words CONFIRMED, REFUTED and OPEN.

    python reproductions/claims.py 2208.05601                # the page, with what was measured so far
    python reproductions/claims.py 2208.05601 --seconds 300  # measure what is missing, for so long each
    python reproductions/claims.py 2208.05601 --seconds 3000 --again  # what is still open, too

A script with a `paper` has tests (`scalerqec.Test`), in which each number of the paper is a claim with its source, such as
``𝔼[rounds] = 2.17 for d = 3, p = 1/1000 by paper [2208.05601, Table I] within 1 %``. The results are in
results/<paper>.claims.jsonl. After an interruption, the same command goes on where it ended.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from compare import HERE, Ours, Study, compare, name_of, script_of

from scalerqec import Test
from scalerqec.claims.syntax import FAIL, WIDTH, fraction
from scalerqec.claims.words import CONFIRMED, OPEN, REFUTED, number
from scalerqec.language.shown import Text
from scalerqec.rare.estimate import Share

MEANS = 30  # a mean needs so many times less than a logical error rate


@dataclass(frozen=True)
class Choice:
    """Something that the paper leaves open.

    Attributes:
        what: What is done here.
        other: What the alternative gives.
        looked: Whether it was chosen after a look at the published numbers.
    """

    what: str
    other: str
    looked: bool = False


@dataclass(frozen=True)
class Paper:
    """One paper as tests with claims.

    Attributes:
        study: Its title, authors and journal.
        tests: Each published number is a claim of one of them.
        about: What is tested, and what the numbers are.
        errors: Which errors the published numbers have, and why some may be farther away.
        choices: What it leaves open.
        differs: What does not agree, and what is known about the reason.
    """

    study: Study
    tests: Sequence[Test]
    about: str
    errors: str
    choices: Sequence[Choice] = ()
    differs: str = ""

    @property
    def file(self) -> Path:
        """Where the results are."""
        return HERE / "results" / f"{name_of(self.study.paper)}.claims.jsonl"

    def load(self) -> None:
        """Gives the tests what was measured before, for the same text."""
        lines = self.file.read_text(encoding="utf-8").splitlines() if self.file.exists() else []
        cases = {_label(test, case): case for test in self.tests for case in test.cases}
        for line in map(json.loads, lines):
            case = cases.get((line["test"], line["case"], line["text"]))
            if case:
                case.found = {name: Share(*x) for name, x in line["found"].items()}
                case.runs, case.seed, case.when = line["runs"], line["seed"], line["when"]
                case.df = line["df"]

    def measure(
        self, seconds: float, seed: int, workers: int, only: str = "", again: bool = False
    ) -> None:
        """Measures the cases that have no result yet, or also those that are open. The second run counts as a second one."""
        for test in self.tests:
            for case in test.cases:
                still = not case.found or (again and OPEN in {x.word for x in case.outcomes})
                if not still or only not in f"{test.name} {case.numbers}":
                    continue
                rare = any(claim.at or str(claim.of) == FAIL for claim in case.claims)
                case.measure(
                    seconds if rare else seconds / MEANS,
                    seed=seed + case.runs,
                    workers=workers,
                    rel_err=0.004,
                )
                name, numbers, text = _label(test, case)
                line = dict(
                    test=name,
                    case=numbers,
                    text=text,
                    runs=case.runs,
                    seed=case.seed,
                    when=case.when,
                )
                line |= dict(
                    df=case.df, found={k: [float(x), x.low, x.high] for k, x in case.found.items()}
                )
                with open(self.file, "a", encoding="utf-8", newline="\n") as file:
                    file.write(json.dumps(line, ensure_ascii=False) + "\n")
                print(f"{f'{name} {numbers}'.strip()}: {case.found}", flush=True)

    # The page

    @property
    def page(self) -> Text:
        """What the paper says, what ScaLERQEC finds, and how well they agree."""
        words = Counter(x.word for test in self.tests for x in test.outcomes)
        counts = ", ".join(f"{words[w]} {w}" for w in (CONFIRMED, REFUTED, OPEN))
        s = self.study
        lines = [
            f"{s.paper}  {s.title}",
            f"{s.authors}, {s.journal}",
            "",
            f"{words.total()} published numbers: {counts}",
            "",
        ]
        for sentence in (self.about, self.errors):
            lines.append(textwrap.fill(sentence, WIDTH))
        for test in self.tests:
            lines += ["", test.tree.head().split(" ⊨")[0] + f" ≔ {test.tree.body.strip()}"]
            lines += self._tables(test)
        lines += ["", *self._together()]
        if self.differs:
            lines += ["", textwrap.fill(self.differs, WIDTH)]
        for looked, title in (
            (False, "The paper leaves this open:"),
            (True, "The paper leaves this open, too, and we chose after a look at its numbers:"),
        ):
            some = [f"{c.what} {c.other}" for c in self.choices if c.looked == looked]
            lines += ["", title] * bool(some)
            lines += [
                textwrap.fill(x, WIDTH, initial_indent="- ", subsequent_indent="  ") for x in some
            ]
        when = sorted({case.when for test in self.tests for case in test.cases if case.when})
        last = (
            f"Measured {' and '.join(when) or 'by nobody yet'}. The intervals shown are those of 95 %. The words follow "
            "from wider ones: in 999 of 1000 cases, all intervals of a test contain the truth. REFUTED says that two numbers "
            "differ by more than both errors explain, and not who is right: the paper may have used another circuit."
        )
        lines += ["", textwrap.fill(last, WIDTH)]
        return Text("\n".join(lines), prose=True)

    def _tables(self, test: Test) -> Iterator[str]:
        """Each claim in one line, under what is the same for several of them."""
        tables: dict[tuple[str, str], list[list[str]]] = {}
        for claim, outcome in zip(test.claims, test.outcomes):
            what = f"{claim.at} where {claim.of} = {claim.crosses}" if claim.at else str(claim.of)
            source = f"{claim.source}{f', within {claim.within}' if claim.within else ''}"
            value = f"{claim.value}{f' ± {claim.error}' if claim.error else ''}"
            row = [", ".join(map(str, claim.over)), value, _ours(test, claim), outcome.word]
            tables.setdefault((what, source), []).append(row)
        for (what, source), rows in tables.items():
            rows = [[what, source, "ScaLERQEC", ""], *rows]
            wide = [max(len(row[i]) for row in rows) for i in range(3)]
            yield ""
            for *row, word in rows:
                cells = "   ".join(f"{x:<{n}}" for x, n in zip(row, wide))
                yield f"  {cells}   {word}".rstrip()

    def _together(self) -> Iterator[str]:
        """All numbers of a kind together: small differences that all have the same sign are seen only so."""
        kinds: dict[tuple[str, float], list[tuple[dict[str, Any], Ours]]] = {}
        every = [x for test in self.tests for claim in test.claims for x in test.divided(claim)]
        for case, claim in every:
            if (found := case.found.get(claim.about)) and claim.value:
                value = fraction(claim.value)
                error = claim.error.of(value) if claim.error else 0
                point = dict(value=value, low=value - error, high=value + error)
                point = {name: float(x) for name, x in point.items()}
                within = float(claim.within.of(value) / value) if claim.within else 0.0
                pair = point, Ours(float(found), found.low, found.high)
                kinds.setdefault((claim.about, within), []).append(pair)
        for (about, within), pairs in kinds.items():
            v = compare(pairs, within)
            text = f"All {len(pairs)} numbers for {about}: ours / published is {v.ratio:.4f} ({v.low:.4f} to {v.high:.4f})"
            text += " on average"
            if not within and not math.isnan(v.chance):
                text += f", and chance alone gives such differences with a probability of {v.chance:.2g}"
            yield textwrap.fill(text, WIDTH, subsequent_indent="  ")


def claimed(point: dict[str, float]) -> str:
    """A published number with its error: ``4.12e-4 +- 0.9e-4``."""
    value, error = point["value"], (point["high"] - point["low"]) / 2
    power = math.floor(math.log10(value))
    return " +- ".join(f"{x / 10**power:.4g}e{power}" for x in (value, error))


def _label(test: Test, case: Test) -> tuple[str, str, str]:
    return test.name, case.numbers, case.tree.body


def _ours(test: Test, claim: Any) -> str:
    found = [case.found.get(one.about) for case, one in test.divided(claim)]
    return "; ".join(number(x) if x is not None else "not measured" for x in found)


def main() -> None:
    from run import load

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("paper")
    parser.add_argument(
        "--seconds",
        type=float,
        default=0,
        help="for every logical error rate or pseudothreshold; a mean gets much less",
    )
    parser.add_argument(
        "--only", default="", help="cases with this in their name, such as 'Shor d = 3'"
    )
    parser.add_argument("--again", action="store_true", help="measure what is open again")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    options = parser.parse_args()
    load(options.paper)
    paper: Paper = sys.modules[script_of(options.paper).stem].paper
    paper.load()
    if options.seconds:
        paper.measure(options.seconds, options.seed, options.workers, options.only, options.again)
    print(paper.page)


if __name__ == "__main__":
    main()
