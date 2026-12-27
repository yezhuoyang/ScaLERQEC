"""A paper as claims: every published number is measured again, and gets one of the words CONFIRMED, REFUTED and OPEN.

    python reproductions/claims.py 2208.05601                 # the page, with what was measured so far
    python reproductions/claims.py 2208.05601 --seconds 300   # measure what is missing, for so long each
    python reproductions/claims.py 2208.05601 --seconds 3000 --again    # what is still open, too
    python reproductions/claims.py 2208.05601 --program "Shor d = 3"    # one program, with its noise and its source

A script with a `paper` has tests (`scalerqec.Test`), in which each number of the paper is a claim with its source, such as
``𝔼[rounds] = 2.17 for d = 3, p = 1/1000 by paper [2208.05601, Table I] within 1 %``. The results are in
results/<paper>.claims.jsonl. After an interruption, the same command goes on where it ended.

What a paper leaves open has to be chosen. If this was done after a look at the published numbers, then CONFIRMED means less:
it holds for this choice. So the page says it at the top. A choice can have tests of its own, with the same claims and the
other way. A number that is CONFIRMED only with our choice, and REFUTED with another one, gets the mark *.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import math
import re
import sys
import textwrap
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from compare import HERE, Ours, Study, compare, name_of, script_of

from scalerqec import Test
from scalerqec.claims.syntax import FAIL, WIDTH, Claim, fraction
from scalerqec.claims.words import CONFIRMED, OPEN, REFUTED, Outcome, number
from scalerqec.language.shown import Text, listed
from scalerqec.rare.estimate import Share

MEANS = 30  # a mean needs so many times less than a logical error rate
OTHER = 3  # the same for a program with another choice: only the word matters
LARGE = 0.1  # a larger published error is worth a remark
OWN = "own noise"
MARK = " *"


@dataclass(frozen=True)
class Choice:
    """Something that the paper leaves open.

    Attributes:
        what: What is done here.
        other: What could be done instead. If no `tests` measure it, also what this gives.
        looked: Whether it was chosen after a look at the published numbers.
        about: Which numbers depend on it, such as "pseudothresholds".
        tests: Tests of the paper with the other choice, with the same names and claims.
    """

    what: str
    other: str
    looked: bool = False
    about: Sequence[str] = ()
    tests: Sequence[Test] = ()


@dataclass(frozen=True)
class Row:
    """One published number.

    Attributes:
        test, claim, outcome: What is claimed, and what it is.
        cases: What was measured for it, and the claim about each of them.
        against: The choices without which it would be REFUTED.
    """

    test: Test
    claim: Claim
    outcome: Outcome
    cases: Sequence[tuple[Test, Claim]]
    against: Sequence[Choice]

    @property
    def what(self) -> str:
        """Which kind of number it is."""
        c = self.claim
        return f"{c.at} where {c.of} = {c.crosses}" if c.at else str(c.of)

    @property
    def name(self) -> str:
        """Which one of them it is: ``d = 3, p = 0.001``."""
        return ", ".join(map(str, self.claim.over))

    @property
    def published(self) -> str:
        """The number with its error."""
        return f"{self.claim.value}{f' ± {self.claim.error}' if self.claim.error else ''}"

    @property
    def source(self) -> str:
        """Where it is from, and which difference is allowed besides."""
        within = f", within {self.claim.within}" if self.claim.within else ""
        return f"{self.claim.source}{within}"

    @property
    def ours(self) -> str:
        """What ScaLERQEC finds."""
        found = [case.found.get(one.about) for case, one in self.cases]
        return "; ".join("not measured" if x is None else number(x) for x in found)

    @property
    def word(self) -> str:
        """The word with its mark, and what is missing if it is open."""
        mark = MARK if self.outcome.word == CONFIRMED and self.against else ""
        return f"{self.outcome.word}{mark}{f'. {self.outcome.more}' if self.outcome.more else ''}"

    @property
    def pairs(self) -> Iterator[tuple[dict[str, float], Ours]]:
        """The published number and ours, as `compare` wants them."""
        for case, claim in self.cases:
            if (found := case.found.get(claim.about)) and claim.value:
                value = fraction(claim.value)
                error = claim.error.of(value) if claim.error else 0
                point = dict(value=value, low=value - error, high=value + error)
                ours = Ours(float(found), found.low, found.high)
                yield {name: float(x) for name, x in point.items()}, ours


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

    # Measuring

    @property
    def file(self) -> Path:
        """Where the results are."""
        return HERE / "results" / f"{name_of(self.study.paper)}.claims.jsonl"

    @property
    def _all(self) -> Iterator[tuple[Test, Test, int]]:
        """Each case with its test, and so many times less it needs. First those of the paper."""
        for tests, part in ((self.tests, 1), *((c.tests, OTHER) for c in self.choices)):
            for test in tests:
                for case in test.cases:
                    rare = any(claim.at or str(claim.of) == FAIL for claim in case.claims)
                    yield test, case, part if rare else part * MEANS

    def load(self) -> None:
        """Gives the tests what was measured before, for the same text."""
        lines = self.file.read_text(encoding="utf-8").splitlines() if self.file.exists() else []
        cases = {_label(test, case): case for test, case, _ in self._all}
        for line in map(json.loads, lines):
            if case := cases.get((line["test"], line["case"], line["text"])):
                case.found = {name: Share(*x) for name, x in line["found"].items()}
                for name in ("runs", "seed", "when", "df", "how", "seconds"):
                    setattr(case, name, line.get(name, getattr(case, name)))

    def measure(
        self, seconds: float, seed: int, workers: int, only: str = "", again: bool = False
    ) -> None:
        """Measures the cases that have no result yet, or also those that are open. The second run counts as a second one."""
        for test, case, less in self._all:
            still = not case.found or (again and OPEN in {x.word for x in case.outcomes})
            name, numbers, text = _label(test, case)
            if not still or only not in f"{name} {numbers}  {text}":
                continue
            options: dict[str, Any] = dict(seed=seed + case.runs, workers=workers, rel_err=0.004)
            case.measure(seconds / less, **options)
            line = dict(test=name, case=numbers, text=text, runs=case.runs, seed=case.seed)
            line |= dict(when=case.when, seconds=round(case.seconds, 1), how=case.how, df=case.df)
            line["found"] = {k: [float(x), x.low, x.high] for k, x in case.found.items()}
            with open(self.file, "a", encoding="utf-8", newline="\n") as file:
                file.write(json.dumps(line, ensure_ascii=False) + "\n")
            print(f"{name} {numbers}  {text}: {case.found}", flush=True)

    # The page

    @property
    def rows(self) -> list[Row]:
        """Every published number."""
        against: dict[tuple[str, str], list[Choice]] = {}
        for choice in self.choices:
            for test in choice.tests if choice.looked else ():
                for x in test.outcomes:
                    if x.word == REFUTED:
                        against.setdefault((test.name, str(x.claim)), []).append(choice)
        return [
            Row(test, claim, outcome, test.divided(claim), against.get((test.name, str(claim)), ()))
            for test in self.tests
            for claim, outcome in zip(test.claims, test.outcomes)
        ]

    @property
    def page(self) -> Text:
        """What the paper says, what ScaLERQEC finds, and how well they agree."""
        s, rows = self.study, self.rows
        parts = [
            [f"{s.paper}  {s.title}", f"{s.authors}, {s.journal}"],
            [self.counts, *self.limits],
            [self.about, self.errors],
        ]
        for test in self.tests:
            parts += [[self.head(test)], *_tables([row for row in rows if row.test is test])]
        parts += [self.together, [self.differs] * bool(self.differs)]
        parts += [
            [title, *(f"- {self.instead(c)}" for c in self.choices if c.looked == looked)]
            for looked, title in (
                (False, "The paper leaves this open:"),
                (True, "The paper leaves this open, and we chose after a look at its numbers:"),
            )
            if any(c.looked == looked for c in self.choices)
        ]
        parts.append(list(self.notes))
        return Text(
            "\n\n".join("\n".join(map(_wrapped, part)) for part in parts if part), prose=True
        )

    @property
    def counts(self) -> str:
        """``72 published numbers: 71 CONFIRMED (12 with *), 1 REFUTED, 0 OPEN``."""
        rows = self.rows
        words = Counter(row.outcome.word for row in rows)
        marked = sum(row.word.endswith(MARK) for row in rows)
        parts = [f"{words[CONFIRMED]} {CONFIRMED}{f' ({marked} with *)' if marked else ''}"]
        parts += [f"{words[word]} {word}" for word in (REFUTED, OPEN)]
        return f"{len(rows)} published numbers: {', '.join(parts)}"

    @property
    def limits(self) -> Iterator[str]:
        """What a reader has to know about these words."""
        looked = [c for c in self.choices if c.looked]
        if looked:
            kinds = Counter(kind for c in looked for kind in c.about)
            some = [f"the {k} on {_all_of(n, len(looked))}" for k, n in kinds.items()]
            some[:1] = [x.replace("the", "The", 1).replace(" on ", " depend on ") for x in some[:1]]
            text = (
                f"The paper leaves {_things(len(self.choices))} open. {_all_of(len(looked), len(self.choices)).capitalize()} "
                f"{'was' if len(looked) == 1 else 'were'} chosen after a look at its numbers, see the end. The words hold for "
                f"{'this choice' if len(looked) == 1 else 'these choices'}."
            )
            yield f"{text} {', '.join(some)}." if some else text
        if any(row.word.endswith(MARK) for row in self.rows):
            yield "* With another choice it would be REFUTED."
        if missing := [c for c in looked if not c.tests]:
            yield (
                f"For {len(missing)} of these choices nobody has measured which words the other way would change."
            )
        far = [row for row in self.rows if row.claim.error and _relative(row.claim) > LARGE]
        if far:
            yield (
                f"For {len(far)} of the {len(self.rows)} numbers the published error is above {LARGE:.0%}: there, CONFIRMED "
                "does not say much."
            ).replace("%", " %")
        twice = sum(any(case.runs > 1 for case, _ in row.cases) for row in self.rows)
        if twice:
            yield f"{twice} numbers were measured more than once, and their words allow for it."

    def head(self, test: Test) -> str:
        """The program of a test, its noise and its decoder in one line."""
        body = test.tree.body.strip().split("  |  ")
        own = "; the noise is written in the circuit" if OWN in body else ""
        left = "  |  ".join(x for x in body if x != OWN)
        return f"{test.tree.head().split(' ⊨')[0]} ≔ {left}{own}"

    @property
    def together(self) -> list[str]:
        """All numbers of a kind together: small differences that all have the same sign are seen only so."""
        kinds: dict[str, list[Row]] = {}
        for row in self.rows:
            if any(row.pairs):
                kinds.setdefault(row.what, []).append(row)
        lines = []
        for what, rows in kinds.items():
            start = f"All {len(rows)} numbers for {what}: ours / published is"
            if any(row.claim.error is None for row in rows):  # there are no weights
                ratios = [b.value / a["value"] for row in rows for a, b in row.pairs]
                mean = math.exp(sum(map(math.log, ratios)) / len(ratios))
                lines.append(
                    f"{start} {mean:.4f} on average, and between {min(ratios):.4f} and {max(ratios):.4f}."
                )
                continue
            lines.append(f"{start} {_average(rows)}.")
            agree = [row for row in rows if row.outcome.word != REFUTED]
            if len(agree) < len(rows) and agree:
                lines[-1] += f" Without what is REFUTED, it is {_average(agree)}."
        return lines

    def instead(self, choice: Choice) -> str:
        """A choice, and what the other way gives."""
        text = f"{choice.what} {choice.other}"
        ours = {(row.test.name, str(row.claim)): row for row in self.rows}
        words, ratios, all_ = Counter[str](), {}, 0
        for test in choice.tests:
            for claim, outcome in zip(test.claims, test.outcomes):
                all_ += 1
                for case, one in test.divided(claim):
                    row = ours[test.name, str(claim)]
                    a, b = case.found.get(one.about), row.cases[0][0].found.get(one.about)
                    if a and b:
                        words[outcome.word] += 1
                        ratios.setdefault(row.what, []).append(a / b)
        if not all_:
            return text
        if not words:
            return f"{text} Nobody has measured this yet."
        of = f" of {all_}" if words.total() < all_ else ""
        text += (
            f" With this, {words.total()}{of} numbers were measured: {words[REFUTED]} are REFUTED."
        )
        for what, some in ratios.items():
            text += f" {what} is {min(some):.3g} to {max(some):.3g} times that of our way."
        return text

    @property
    def notes(self) -> Iterator[str]:
        """How it was measured, what the words mean, and where the programs are."""
        whens = sorted({case.when for test in self.tests for case in test.cases if case.when})
        when, versions = "by nobody yet", {x.partition(", ")[2] for x in whens}
        if whens:
            first, last = (x.partition(", ")[0] for x in (whens[0], whens[-1]))
            when = (
                f"{first}{f' to {last}' if first != last else ''}, {' and '.join(sorted(versions))}"
            )
        yield (
            f"Measured {when}. The intervals shown are those of 95 %. The words follow from wider ones: in 999 of 1000 cases, "
            "all intervals of a test contain the truth. REFUTED says that two numbers differ by more than both errors explain, "
            "and not who is right: the paper may have used another circuit."
        )
        example = self.tests[0]
        numbers = example.cases[0].numbers.partition(",")[0] if example.cases else ""
        yield (
            "To see a program with its noise, its decoder and its source: "
            f'python reproductions/claims.py {self.study.paper} --program "{f"{example.name} {numbers}".strip()}"'
        )

    # The programs

    def program(self, name: str, **numbers: float) -> Text:
        """One of the programs: what it is, its noise, its decoder, when a shot fails, and the source of all of it.

        ``paper.program("Shor", d=3)`` takes the first number of the paper for d = 3.
        """
        test = next((x for x in self.tests if x.name == name), None)
        if test is None:
            raise ValueError(
                f"there is no test {name!r}, only {listed(x.name for x in self.tests)}"
            )
        wanted = {key: float(x) for key, x in numbers.items()}
        for claim in test.claims:
            for case in claim.cases or ():
                all_ = {**case, **({claim.at: claim.value} if claim.at and claim.value else {})}
                known = {key: fraction(x) for key, x in all_.items()}
                if wanted.items() <= {key: float(x) for key, x in known.items()}.items():
                    one = test.at(**{key: float(x) for key, x in known.items()})
                    return self._program(test, one, known)
        raise ValueError(f"the paper has no number for {numbers}")

    def _program(self, test: Test, one: Test, numbers: dict[str, Any]) -> Text:
        values = ", ".join(f"{key} = {float(x):g}" for key, x in numbers.items())
        review = str(one.review).splitlines()[1:]
        end = next(i for i, line in enumerate(review) if re.match(r"\d+\. (ℙ|𝔼|The claims)", line))
        lines = [f"{test.name}, {values}: {str(one.tree.body).strip()}", *review[:end]]
        own = [x for x in one.names.values() if callable(x) and hasattr(x, "__module__")]
        parts = [source(x) for x in own] or [str(one.program)]
        lines += [f"{key} = {x!r}" for key, x in one.names.items() if isinstance(x, str)]
        return Text("\n".join(lines) + "\n\n" + "\n\n\n".join(parts))


def source(of: Callable[..., Any]) -> str:
    """The source of a function or a class, with all that it needs from its file."""
    text = Path(str(inspect.getsourcefile(of))).read_text(encoding="utf-8")
    own: dict[str, ast.stmt] = {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            own[node.name] = node
        elif isinstance(node, ast.Assign):
            own |= {x.id: node for x in node.targets if isinstance(x, ast.Name)}
    todo, wanted = [of.__name__], []
    while todo:
        found = own.get(todo.pop())
        if found is not None and found not in wanted:
            wanted.append(found)
            todo += [x.id for x in ast.walk(found) if isinstance(x, ast.Name)]
    lines, parts = text.splitlines(), []
    for node in sorted(wanted, key=lambda node: node.lineno):
        first = min([node.lineno, *(x.lineno for x in getattr(node, "decorator_list", ()))])
        parts.append("\n".join(lines[first - 1 : node.end_lineno]))
    return "\n\n\n".join(parts)


def claimed(point: dict[str, float]) -> str:
    """A published number with its error: ``4.12e-4 +- 0.9e-4``."""
    value, error = point["value"], (point["high"] - point["low"]) / 2
    power = math.floor(math.log10(value))
    return " +- ".join(f"{x / 10**power:.4g}e{power}" for x in (value, error))


def _label(test: Test, case: Test) -> tuple[str, str, str]:
    return test.name, case.numbers, case.tree.body.strip()


def _relative(claim: Claim) -> float:
    value = fraction(claim.value) if claim.value else 0
    return float(claim.error.of(value) / value) if claim.error and value else 0.0


def _average(rows: Sequence[Row]) -> str:
    """The average ratio, weighted with the errors."""
    v = compare([pair for row in rows for pair in row.pairs])
    ratio = number(Share(v.ratio, v.low, v.high)).removeprefix("≈ ")
    return f"{ratio} on average, and chance alone gives such differences with a probability of {v.chance:.2g}"


def _tables(rows: Sequence[Row]) -> Iterator[list[str]]:
    """Each number in one line, under what is the same for several of them."""
    tables: dict[tuple[str, str], list[Row]] = {}
    for row in rows:
        tables.setdefault((row.what, row.source), []).append(row)
    for (what, source_), some in tables.items():
        lines = [[what, source_, "ScaLERQEC", ""]]
        lines += [[row.name, row.published, row.ours, row.word] for row in some]
        wide = [max(len(line[i]) for line in lines) for i in range(3)]
        cells = ("   ".join(f"{x:<{n}}" for x, n in zip(line, [*wide, 0])) for line in lines)
        yield [f"  {line}".rstrip() for line in cells]


def _wrapped(line: str) -> str:
    """Tables stay as they are."""
    if line.startswith("  "):
        return line
    return textwrap.fill(line, WIDTH, subsequent_indent="  " * line.startswith("- "))


def _things(n: int) -> str:
    return "1 thing" if n == 1 else f"{n} things"


def _all_of(some: int, all_: int) -> str:
    if some < all_:
        return f"{some} of them"
    return "it" if all_ == 1 else "both" if all_ == 2 else f"all {all_}"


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
        "--only", default="", help="cases with this in their name or program, such as 'Shor d = 3'"
    )
    parser.add_argument("--again", action="store_true", help="measure what is open again")
    parser.add_argument("--program", default="", help="show this one, such as 'Shor d = 3'")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    options = parser.parse_args()
    load(options.paper)
    paper: Paper = sys.modules[script_of(options.paper).stem].paper
    if options.program:
        numbers = {key: float(x) for key, x in re.findall(r"(\w+) *= *([-+.\w]+)", options.program)}
        print(paper.program(re.split(r" \w+ *=", options.program)[0], **numbers))
        return
    paper.load()
    if options.seconds:
        paper.measure(options.seconds, options.seed, options.workers, options.only, options.again)
    print(paper.page)


if __name__ == "__main__":
    main()
