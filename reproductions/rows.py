"""The published numbers of a paper as rows: what is claimed, what was measured for it, and which word it gets.

They come from tests (claims.py), or from the curves and tables of a study with their results (items.py).
"""

from __future__ import annotations

import ast
import inspect
import math
import textwrap
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from compare import AGREES, DIFFERS, Choice, Ours, compare

from scalerqec.claims.syntax import WIDTH, Claim, Interval, Values, fraction
from scalerqec.claims.syntax import number as exact
from scalerqec.claims.words import CONFIRMED, OPEN, REFUTED, Outcome, number
from scalerqec.language.expressions import Name
from scalerqec.rare.estimate import Share

MARK = " *"
LONG = 48  # a longer source has a line of its own


class Group(NamedTuple):
    """What several rows have in common: a program.

    Attributes:
        name: Such as the name of the test.
        head: The program with its parameters, in one line.
        facts: Gives titles and texts, such as "The decoder" and what it is. The first one, "for", names the case for
            which they were found.
        source: Gives the source of the program.
        why: Why a difference is allowed or expected.
        written: How it is written, one of the keys of `WRITTEN` in compare.py.
    """

    name: str
    head: str
    facts: Callable[[], list[list[str]]]
    source: Callable[[], str]
    why: str = ""
    written: str = "python"


class Case(NamedTuple):
    """What was measured for a published number.

    Attributes:
        found: The number, or None.
        numbers: The parameters: ``d = 3, p = 1/1000``.
        program: What was run.
        how: The method and the number of shots.
        when: The time and the version.
        code: The name of the code, and what gives it, for a picture.
    """

    found: Share | None
    numbers: str
    program: str
    how: str = ""
    seconds: float = 0.0
    seed: int | None = None
    runs: int = 1
    when: str = ""
    code: tuple[str, Callable[[], Any]] | None = None


class Other(NamedTuple):
    """What a published number is with another choice, and what is found then for each case."""

    choice: Choice
    outcome: Outcome
    found: Sequence[Share | None]


@dataclass(frozen=True)
class Row:
    """One published number.

    Attributes:
        group: The program that was run for it.
        claim, outcome: What is claimed, and what it is.
        cases: What was measured for it. Nearly always it is one.
        others: What it is with other choices.
        point: The published number as `compare` wants it, if it has more than an interval.
        curve: The curve or the table where it is. Without it, all numbers of a kind belong together.
        label: Which one of them it is.
    """

    group: Group
    claim: Claim
    outcome: Outcome
    cases: Sequence[Case]
    others: Sequence[Other] = ()
    point: dict[str, Any] | None = None
    curve: str = ""
    label: str | None = None

    @property
    def what(self) -> str:
        """With which numbers it belongs together."""
        return self.curve or self.claim.about

    @property
    def name(self) -> str:
        """Which one of them it is: ``d = 3, p = 0.001``."""
        return ", ".join(map(str, self.claim.over)) if self.label is None else self.label

    @property
    def published(self) -> str:
        """The number with its error."""
        c = self.claim
        if not c.value:
            return f"≤ {c.high}"
        if isinstance(c.error, Interval):
            return number(c.theirs).removeprefix("≈ ")
        return f"{c.value} ± {c.error}" if c.error else str(c.value)

    @property
    def source(self) -> str:
        """Where it is from, and which difference is allowed besides."""
        within = f", within {self.claim.within}" if self.claim.within else ""
        return f"{self.claim.source}{within}"

    @property
    def ours(self) -> str:
        """What ScaLERQEC finds."""
        return "; ".join(shown(case.found) for case in self.cases)

    @property
    def marked(self) -> bool:
        """Whether it is CONFIRMED only with our choice."""
        against = any(x.choice.looked and x.outcome.word == REFUTED for x in self.others)
        return self.outcome.word == CONFIRMED and against

    @property
    def word(self) -> str:
        """The word with its mark, and what is missing if it is open."""
        more = f". {self.outcome.more}" if self.outcome.more else ""
        return f"{self.outcome.word}{MARK * self.marked}{more}"

    @property
    def error(self) -> float:
        """The published error relative to the number."""
        theirs = self.claim.theirs
        return (theirs.high - theirs.low) / 2 / abs(theirs) if theirs else 0.0

    @property
    def pairs(self) -> Iterator[tuple[dict[str, Any], Ours]]:
        """The published number and ours, as `compare` wants them."""
        theirs = self.claim.theirs
        point = self.point or dict(value=float(theirs), low=theirs.low, high=theirs.high)
        for case in self.cases:
            if case.found is not None and self.claim.value and theirs:
                yield point, Ours(float(case.found), case.found.low, case.found.high)

    def to_dict(
        self, groups: list[Group], choices: Sequence[Choice], picture: Any
    ) -> dict[str, Any]:
        """The same for the page."""
        return {
            "group": groups.index(self.group),
            "what": self.what,
            "name": self.name,
            "of": self.claim.at or str(self.claim.of),
            "at": {x.name: _value(x) for x in self.claim.over if isinstance(x, Values)},
            "claim": str(self.claim),
            "source": self.source,
            "published": {"text": self.published, **_theirs(self.claim)},
            "ours": self.ours,
            "word": self.outcome.word,
            "marked": self.marked,
            "more": self.outcome.more,
            "cases": [
                numbers(case.found)
                | dict(numbers=case.numbers, program=case.program, how=case.how, when=case.when)
                | dict(seconds=round(case.seconds, 1), seed=case.seed, runs=case.runs)
                | dict(picture=picture(case.code))
                for case in self.cases
            ],
            "others": [
                {
                    "choice": next(i for i, c in enumerate(choices) if c is x.choice),
                    "word": x.outcome.word,
                    "cases": [*map(numbers, x.found)],
                }
                for x in self.others
            ],
        }


class Average(NamedTuple):
    """Ours / published for all numbers of one kind.

    If the paper gives no errors, there are no weights: then `low` and `high` are the smallest and the largest ratio, and
    `chance` is None. `rest` is the same without what is REFUTED, if there is something to leave out.

    `word` is for all of them together, by the rules of compare.py: CONFIRMED if none of them is REFUTED, the differences
    are no larger than chance or the tolerance explains, and the average ratio is known to 10 % or better. `refuted` counts
    those that are REFUTED alone. `within` is the tolerance, if it was needed, and `why` the reason for it. `equal` says that
    these are exact numbers, such as distances, and all the same as ours.
    """

    what: str
    count: int
    ratio: float
    low: float
    high: float
    chance: float | None
    word: str
    refuted: int = 0
    within: str = ""
    why: str = ""
    rest: Average | None = None
    equal: bool = False

    @classmethod
    def of(cls, what: str, rows: Sequence[Row]) -> Average:
        """The average ratio, weighted with the errors."""
        pairs = [pair for row in rows for pair in row.pairs]
        within = [row.claim.within for row in rows]
        tolerance = max(float(x.of(1)) if x and x.percent else 0.0 for x in within)
        v, refuted = compare(pairs, tolerance), [x for x in rows if x.outcome.word == REFUTED]
        word = REFUTED if refuted or v.text == DIFFERS else CONFIRMED if v.good else OPEN
        needed = v.text.removeprefix(AGREES) if v.good and word == CONFIRMED else ""
        why = " ".join(dict.fromkeys(row.group.why for row in rows if row.group.why))
        count = sum(any(True for _ in row.pairs) for row in rows)
        equal = all(b.low == b.high == a["value"] for a, b in pairs)
        if any(row.claim.error is None for row in rows):
            ratios = [b.value / a["value"] for a, b in pairs if b.value > 0]
            mean = math.exp(sum(map(math.log, ratios)) / len(ratios))
            ends = mean, min(ratios), max(ratios), None
            return cls(what, count, *ends, word, len(refuted), needed, why, None, equal)
        rest = None
        if 0 < len(refuted) < len(rows):
            rest = cls.of(what, [row for row in rows if row not in refuted])
        ends = v.ratio, v.low, v.high, v.chance
        return cls(what, count, *ends, word, len(refuted), needed, why, rest, equal)

    @property
    def says(self) -> str:
        """``CONFIRMED within 10 %, 12 numbers``, or ``REFUTED, 1 of 12 numbers``."""
        numbers = f"{self.count} numbers" if self.count > 1 else "1 number"
        if self.word == REFUTED:
            some = f"{self.refuted} of {numbers}" if self.refuted else f"all {numbers} together"
            return f"{self.word}, {some if self.count > 1 else numbers}"
        return f"{self.word}{self.within}, {numbers}"

    @property
    def short(self) -> str:
        """The same for a plot: ``CONFIRMED, 12``, ``REFUTED, 1 of 12`` or ``REFUTED together, 12``."""
        if self.word != REFUTED or self.count == 1:
            return f"{self.word}{self.within}, {self.count}"
        some = f", {self.refuted} of" if self.refuted else " together,"
        return f"{self.word}{some} {self.count}"

    @property
    def _said(self) -> str:
        if self.chance is None:
            return f"{self.ratio:.4f} on average, and between {self.low:.4f} and {self.high:.4f}"
        ratio = number(Share(self.ratio, self.low, self.high)).removeprefix("≈ ")
        return f"{ratio} on average, and chance alone gives such differences with a probability of {exact(f'{self.chance:.2g}')}"

    def __str__(self) -> str:
        if self.equal:
            return f"{self.what}: {self.says}. {'All are' if self.count > 1 else 'It is'} equal to ours."
        text = f"{self.what}: {self.says}. Ours / published is {self._said}."
        if self.rest:
            text += f" Without what is REFUTED, it is {self.rest._said}."
        return text

    def to_dict(self) -> dict[str, Any]:
        """The same as numbers and text."""
        return self._asdict() | {
            "rest": self.rest and self.rest.to_dict(),
            "says": self.says,
            "short": self.short,
            "text": str(self),
        }


def averages(rows: Sequence[Row]) -> list[Average]:
    """All numbers of a kind together: small differences that all have the same sign are seen only so."""
    kinds: dict[str, list[Row]] = {}
    for row in rows:
        if any(b.value > 0 for _, b in row.pairs):
            kinds.setdefault(row.what, []).append(row)
    return [Average.of(what, some) for what, some in kinds.items()]


def groups(rows: Sequence[Row]) -> list[Group]:
    """The programs of the rows, each once."""
    found: list[Group] = []
    for row in rows:
        if not any(row.group is x for x in found):
            found.append(row.group)
    return found


def counted(words: Mapping[str, int], marked: int = 0) -> str:
    """``71 CONFIRMED (12 with *), 1 REFUTED, 0 OPEN``."""
    star = f" ({marked} with *)" if marked else ""
    return f"{words[CONFIRMED]} {CONFIRMED}{star}, {words[REFUTED]} {REFUTED}, {words[OPEN]} {OPEN}"


def shown(found: Share | None) -> str:
    """The number as text."""
    return "not measured" if found is None else number(found)


def _value(of: Values) -> float | str:
    """A parameter as a number, if it is one."""
    if len(of.values) == 1 and not isinstance(of.values[0], Name):
        return float(fraction(of.values[0]))
    return ", ".join(map(str, of.values))


def numbers(found: Share | None) -> dict[str, Any]:
    """What was found, for the page."""
    ends = (None, None, None) if found is None else (float(found), found.low, found.high)
    return dict(zip(("value", "low", "high"), ends), text=shown(found))


def _theirs(claim: Claim) -> dict[str, float | None]:
    """A published number, with its own error and the difference that is allowed besides."""
    if not claim.value:
        ends = (None if math.isinf(x) else x for x in claim.limits)
        return dict(zip(("low", "high"), ends), value=None)
    theirs = claim.theirs
    far = float(claim.within.of(fraction(claim.value))) if claim.within else 0.0
    return dict(value=float(theirs), low=theirs.low - far, high=theirs.high + far)


def tables(rows: Sequence[Row]) -> Iterator[list[str]]:
    """Each number in one line, under what is the same for several of them."""
    made: dict[tuple[str, str], list[Row]] = {}
    for row in rows:
        made.setdefault((row.what, row.source), []).append(row)
    for (what, source_), some in made.items():
        far = len(source_) > LONG
        lines = [[what if not far else "", "in the paper" if far else source_, "ScaLERQEC", ""]]
        lines += [[row.name, row.published, row.ours, row.word] for row in some]
        wide = [max(len(line[i]) for line in lines) for i in range(3)]
        cells = ("   ".join(f"{x:<{n}}" for x, n in zip(line, [*wide, 0])) for line in lines)
        yield [f"{what}. {source_}"] * far + [f"  {line}".rstrip() for line in cells]


def wrapped(line: str) -> str:
    """Tables stay as they are."""
    if line.startswith("  "):
        return line
    return textwrap.fill(line, WIDTH, subsequent_indent="  " * line.startswith("- "))


def source(*of: Any) -> str:
    """The source of functions and classes, with all that they need from their files."""
    parts = []
    for file in dict.fromkeys(_file(x) for x in of):
        some = [x for x in of if _file(x) == file]
        parts.append(_needed(Path(file).read_text(encoding="utf-8"), some))
    return "\n\n\n".join(parts)


def _file(of: Any) -> str:
    return str(inspect.getsourcefile(of))


def _needed(text: str, of: Sequence[Any]) -> str:
    own: dict[str, ast.stmt] = {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            own[node.name] = node
        elif isinstance(node, ast.Assign):
            own |= {x.id: node for x in node.targets if isinstance(x, ast.Name)}
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            own |= {x.asname or x.name: node for x in node.names}
    lines, wanted = text.splitlines(), []
    # a function without a name is shown as it stands, and needs what it calls
    unnamed = [x for x in of if x.__name__ == "<lambda>"]
    todo = [x.__name__ for x in of if x not in unnamed]
    todo += [name for x in unnamed for name in x.__code__.co_names]
    while todo:
        found = own.get(todo.pop())
        if found is not None and found not in wanted:
            wanted.append(found)
            todo += [x.id for x in ast.walk(found) if isinstance(x, ast.Name)]
    parts = []
    for node in sorted(wanted, key=lambda node: node.lineno):
        first = min([node.lineno, *(x.lineno for x in getattr(node, "decorator_list", ()))])
        parts.append("\n".join(lines[first - 1 : node.end_lineno]))
    shown_ = dict.fromkeys(textwrap.dedent(inspect.getsource(x)).rstrip() for x in unnamed)
    return "\n\n\n".join([*parts, *shown_])
