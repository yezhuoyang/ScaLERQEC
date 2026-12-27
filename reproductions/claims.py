"""A paper as claims: every published number is measured again, and gets one of the words CONFIRMED, REFUTED and OPEN.

    python reproductions/claims.py 2208.05601                 # the page, with what was measured so far
    python reproductions/claims.py 2208.05601 --seconds 300   # measure what is missing, for so long each
    python reproductions/claims.py 2208.05601 --seconds 3000 --again    # what is still open, too
    python reproductions/claims.py 2208.05601 --program "Shor d = 3"    # one program, with its noise and its source
    python reproductions/claims.py 2208.05601 --show          # a page with plots in the browser; --save page.html keeps it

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
import tempfile
import textwrap
import webbrowser
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

from compare import HERE, Ours, Study, call, compare, name_of, script_of

from scalerqec import SD6NoiseModel, Test
from scalerqec.claims.parts import value as valued
from scalerqec.claims.review import INDENT
from scalerqec.claims.syntax import FAIL, WIDTH, Claim, fraction
from scalerqec.claims.words import CONFIRMED, OPEN, REFUTED, Outcome, number
from scalerqec.inputs import experiment
from scalerqec.language.expressions import Apply
from scalerqec.language.shown import Text, listed
from scalerqec.pages import Shown, version
from scalerqec.places import Places
from scalerqec.rare.estimate import Share

MEANS = 30  # a mean needs so many times less than a logical error rate
OTHER = 3  # the same for a program with another choice: only the word matters
LARGE = 0.1  # a larger published error is worth a remark
OWN = "own noise"
MARK = " *"
FORMAT = "scalerqec paper 1"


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


class Other(NamedTuple):
    """What a published number is with another choice, and what is found then for each case."""

    choice: Choice
    outcome: Outcome
    found: Sequence[Share | None]


@dataclass(frozen=True)
class Row:
    """One published number.

    Attributes:
        test, claim, outcome: What is claimed, and what it is.
        cases: What was measured for it, and the claim about each of them.
        others: What it is with other choices.
    """

    test: Test
    claim: Claim
    outcome: Outcome
    cases: Sequence[tuple[Test, Claim]]
    others: Sequence[Other]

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
        return "; ".join(map(_shown, _found(self.cases)))

    @property
    def word(self) -> str:
        """The word with its mark, and what is missing if it is open."""
        against = any(x.choice.looked and x.outcome.word == REFUTED for x in self.others)
        mark = MARK if self.outcome.word == CONFIRMED and against else ""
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
class Paper(Shown):
    """One paper as tests with claims. ``print(paper.page)`` is a text, `show` a page with plots.

    Attributes:
        study: Its title, authors and journal.
        tests: Each published number is a claim of one of them.
        about: What is tested, and what the numbers are.
        errors: Which errors the published numbers have, and why some may be farther away.
        choices: What it leaves open.
        differs: What does not agree, and what is known about the reason.
        code: Gives the code for those of the numbers that it has as arguments, for a picture. A program such as
            ``memory(surface_code(d), d)`` needs no such function.
    """

    study: Study
    tests: Sequence[Test]
    about: str
    errors: str
    choices: Sequence[Choice] = ()
    differs: str = ""
    code: Callable[..., Any] | None = None

    _view: ClassVar[str] = str(Path(__file__).with_suffix(""))
    _title: ClassVar[str] = "A paper, measured again"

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
        """Measures the cases that have no result yet, or also those that are open. The second run counts as a second one.

        If one of them cannot be measured in this time, its error is shown, and the next one follows.
        """
        for test, case, less in self._all:
            still = not case.found or (again and OPEN in {x.word for x in case.outcomes})
            name, numbers, text = _label(test, case)
            if not still or only not in f"{name} {numbers}  {text}":
                continue
            options: dict[str, Any] = dict(seed=seed + case.runs, workers=workers, rel_err=0.004)
            try:
                case.measure(seconds / less, **options)
            except ValueError as error:
                print(f"{name} {numbers}  {text}: {error}", flush=True)
                continue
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
        others: dict[tuple[str, str], list[Other]] = {}
        for choice in self.choices:
            for test in choice.tests:
                for x in test.outcomes:
                    other = Other(choice, x, _found(test.divided(x.claim)))
                    others.setdefault((test.name, str(x.claim)), []).append(other)
        return [
            Row(test, claim, outcome, test.divided(claim), others.get((test.name, str(claim)), ()))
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
        if missing := [c for c in looked if not self._measured(c)]:
            yield (
                f"For {len(missing)} of these choices, the other way is not measured yet, or not for all numbers."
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
        body, own = _body(test)
        noise = "; the noise is written in the circuit" if own else ""
        return f"{test.tree.head().split(' ⊨')[0]} ≔ {body}{noise}"

    @property
    def averages(self) -> list[Average]:
        """All numbers of a kind together: small differences that all have the same sign are seen only so."""
        kinds: dict[str, list[Row]] = {}
        for row in self.rows:
            if any(row.pairs):
                kinds.setdefault(row.what, []).append(row)
        return [Average.of(what, rows) for what, rows in kinds.items()]

    @property
    def together(self) -> list[str]:
        """The same as sentences."""
        return list(map(str, self.averages))

    def instead(self, choice: Choice) -> str:
        """A choice, and what the other way gives."""
        text = f"{choice.what} {choice.other}"
        if not choice.tests:
            return text
        words, ratios = Counter[str](), {}
        for row, other in self._others(choice):
            some = [a / b for a, b in zip(other.found, _found(row.cases)) if a and b]
            words[other.outcome.word] += bool(some)
            ratios.setdefault(row.what, []).extend(some)
        if not words.total():
            return f"{text} Nobody has measured this yet."
        all_ = sum(len(test.claims) for test in choice.tests)
        of = f" of {all_}" if words.total() < all_ else ""
        text += (
            f" With this, {words.total()}{of} numbers were measured: {words[REFUTED]} are REFUTED."
        )
        for what, some in ratios.items():
            if some:
                text += f" {what} is {min(some):.3g} to {max(some):.3g} times that of our way."
        return text

    def _measured(self, choice: Choice) -> bool:
        """Whether all numbers are known for the other way, too."""
        return bool(choice.tests) and all(None not in x.found for _, x in self._others(choice))

    def _others(self, choice: Choice) -> Iterator[tuple[Row, Other]]:
        for row in self.rows:
            yield from ((row, other) for other in row.others if other.choice is choice)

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

    # The page with plots

    def show(self) -> Path:
        """Opens the page with plots in the browser. `save` writes it to a file with the ending .html."""
        folder = Path(tempfile.mkdtemp(prefix="scalerqec-"))
        path = self.save(folder / f"{name_of(self.study.paper)}.html")
        webbrowser.open(path.as_uri())
        return path

    def __str__(self) -> str:
        return str(self.page)

    def to_dict(self) -> dict[str, Any]:
        """Everything that the page shows, as numbers and text."""
        s, places = self.study, {id(c): i for i, c in enumerate(self.choices)}
        rows, pictures = self.rows, _Pictures(self.code)
        about = dict(paper=s.paper, title=s.title, authors=s.authors, journal=s.journal)
        return {
            "format": FORMAT,
            "version": version(),
            **about,
            "counts": self.counts,
            "limits": [*self.limits],
            "about": self.about,
            "errors": self.errors,
            "differs": self.differs,
            "notes": [*self.notes],
            "averages": [x.to_dict() for x in self.averages],
            "tests": [
                {"name": x.name, "head": self.head(x), "facts": _facts(x), "source": _sources(x)}
                for x in self.tests
            ],
            "rows": [
                {
                    "test": self.tests.index(row.test),
                    "what": row.what,
                    "name": row.name,
                    "claim": str(row.claim),
                    "source": row.source,
                    "published": {"text": row.published, **_theirs(row.claim)},
                    "ours": row.ours,
                    "word": row.outcome.word,
                    "marked": row.word.endswith(MARK),
                    "more": row.outcome.more,
                    "cases": [
                        _numbers(case.found.get(one.about))
                        | dict(program=_body(case)[0], numbers=case.numbers)
                        | dict(how=case.how.get(one.about, ""), seconds=round(case.seconds, 1))
                        | dict(seed=case.seed, runs=case.runs, when=case.when)
                        | dict(picture=pictures.of(case, known))
                        for (case, one), known in zip(row.cases, row.claim.cases or [{}])
                    ],
                    "others": [
                        {
                            "choice": places[id(x.choice)],
                            "word": x.outcome.word,
                            "cases": [*map(_numbers, x.found)],
                        }
                        for x in row.others
                    ],
                }
                for row in rows
            ],
            "pictures": pictures.made,
            "choices": [
                {
                    "text": self.instead(c),
                    "looked": c.looked,
                    "about": [*c.about],
                    "measured": self._measured(c),
                }
                for c in self.choices
            ],
        }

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
        return Text("\n".join(lines) + "\n\n" + _sources(one))


class Average(NamedTuple):
    """Ours / published for all numbers of one kind.

    If the paper gives no errors, there are no weights: then `low` and `high` are the smallest and the largest ratio, and
    `chance` is None. `rest` is the same without what is REFUTED, if there is something to leave out.
    """

    what: str
    count: int
    ratio: float
    low: float
    high: float
    chance: float | None
    rest: Average | None = None

    @classmethod
    def of(cls, what: str, rows: Sequence[Row]) -> Average:
        """The average ratio, weighted with the errors."""
        pairs = [pair for row in rows for pair in row.pairs]
        if any(row.claim.error is None for row in rows):
            ratios = [b.value / a["value"] for a, b in pairs]
            mean = math.exp(sum(map(math.log, ratios)) / len(ratios))
            return cls(what, len(rows), mean, min(ratios), max(ratios), None)
        agree = [row for row in rows if row.outcome.word != REFUTED]
        rest = cls.of(what, agree) if 0 < len(agree) < len(rows) else None
        v = compare(pairs)
        return cls(what, len(rows), v.ratio, v.low, v.high, v.chance, rest)

    @property
    def _said(self) -> str:
        if self.chance is None:
            return f"{self.ratio:.4f} on average, and between {self.low:.4f} and {self.high:.4f}"
        ratio = number(Share(self.ratio, self.low, self.high)).removeprefix("≈ ")
        return f"{ratio} on average, and chance alone gives such differences with a probability of {self.chance:.2g}"

    def __str__(self) -> str:
        text = f"All {self.count} numbers for {self.what}: ours / published is {self._said}."
        return text + (f" Without what is REFUTED, it is {self.rest._said}." if self.rest else "")

    def to_dict(self) -> dict[str, Any]:
        """The same as numbers and text."""
        return self._asdict() | {"rest": self.rest and self.rest.to_dict(), "text": str(self)}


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


def _body(test: Test) -> tuple[str, bool]:
    """The program with its noise and its decoder, and whether the noise is in the program."""
    parts = test.tree.body.strip().split("  |  ")
    return "  |  ".join(x for x in parts if x != OWN), OWN in parts


class _Pictures:
    """The codes of the cases, each only once: their qubits and checks where they are, and which of them interact."""

    def __init__(self, code: Callable[..., Any] | None) -> None:
        self.code = code
        self.made: list[dict[str, Any]] = []
        self.places: dict[str, int] = {}

    def of(self, case: Test, numbers: dict[str, Any]) -> int | None:
        """The number of the picture for this case. None if nobody says which code it is."""
        program = case.tree.program
        if self.code:
            wanted = {x: fraction(numbers[x]) for x in inspect.signature(self.code).parameters}
            known = {name: int(x) if x.denominator == 1 else float(x) for name, x in wanted.items()}
            name, code = str(known), lambda: call(self.code, **known)
        elif isinstance(program, Apply) and str(program.head) == "memory":
            first = program.arguments[0]
            name, code = str(first), lambda: valued(first, case.names)
        else:
            return None
        if name not in self.places:
            self.places[name] = len(self.made)
            self.made.append(_picture(code()))
        return self.places[name]


def _picture(code: Any) -> dict[str, Any]:
    e = experiment(
        source=code.memory(2),
        noise=SD6NoiseModel(0.001),
        decoder=None,
        postselect=[],
        workers=1,
    )
    places = Places(e)
    qubits = [
        dict(id=q, x=round(float(x), 3), y=round(float(y), 3), role=role)
        for q, (role, (x, y)) in enumerate(zip(places.roles, places.positions))
        if role != "unused"
    ]
    return dict(qubits=qubits, links=[list(map(int, pair)) for pair in places.links])


def _relative(claim: Claim) -> float:
    value = fraction(claim.value) if claim.value else 0
    return float(claim.error.of(value) / value) if claim.error and value else 0.0


def _found(cases: Sequence[tuple[Test, Claim]]) -> list[Share | None]:
    return [case.found.get(one.about) for case, one in cases]


def _shown(found: Share | None) -> str:
    return "not measured" if found is None else number(found)


def _numbers(found: Share | None) -> dict[str, Any]:
    """What was found, for the page."""
    ends = (None, None, None) if found is None else (float(found), found.low, found.high)
    return dict(zip(("value", "low", "high"), ends), text=_shown(found))


def _theirs(claim: Claim) -> dict[str, float | None]:
    """A published number, with its own error and the difference that is allowed besides."""
    if not claim.value:
        ends = (None if math.isinf(x) else x for x in claim.limits)
        return dict(zip(("low", "high"), ends), value=None)
    value = fraction(claim.value)
    far = sum(error.of(value) for error in (claim.error, claim.within) if error)
    return dict(value=float(value), low=float(value - far), high=float(value + far))


def _facts(test: Test) -> list[list[str]]:
    """What the review says about the noise, the decoder and the failures. It is short, and alike for all cases: so it is
    that of the first one, which is named.
    """
    if not test.cases:
        return []
    facts: list[list[str]] = []
    for line in str(test.cases[0].review).splitlines()[1:]:
        title, text = line[:INDENT], line[INDENT:]
        if title.strip():
            facts.append([re.sub(r"^\d+\. ", "", title).strip(), text])
        else:
            facts[-1][1] += f" {text}"
    wanted = ("The noise", "The decoder", "A failure is")
    return [["for", test.cases[0].numbers], *(x for x in facts if x[0] in wanted)]


def _sources(test: Test) -> str:
    """The source of its functions, and the texts that have names. For a program of the library, its circuit."""
    own = [x for x in test.names.values() if callable(x) and hasattr(x, "__module__")]
    if not own and test.tree.parameters:
        return ""
    texts = [f"{key} = {x!r}" for key, x in test.names.items() if isinstance(x, str)]
    parts = [source(x) for x in own] or [str(test.program)]
    return "\n\n\n".join(["\n".join(texts)] * bool(texts) + parts)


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
    parser.add_argument("--show", action="store_true", help="open the page with plots")
    parser.add_argument("--save", default="", help="write it to this .html, .json or .txt file")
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
    if options.save:
        print(paper.save(options.save))
    if options.show:
        print(paper.show())
    if not options.save and not options.show:
        print(paper.page)


if __name__ == "__main__":
    main()
