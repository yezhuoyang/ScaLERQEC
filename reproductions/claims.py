"""A paper as claims: every published number is measured again, and gets one of the words CONFIRMED, REFUTED and OPEN. They
say what the measurement found, and none of them is a proof.

    python reproductions/claims.py 2208.05601                 # the page, with what was measured so far
    python reproductions/claims.py 2208.05601 --show          # a page with plots in the browser; --save page.html keeps it
    python reproductions/claims.py 2208.05601 --seconds 300   # measure what is missing, for so long each
    python reproductions/claims.py 2208.05601 --seconds 3000 --again    # what is still open, too
    python reproductions/claims.py 2208.05601 --program "Shor d = 3"    # one program, with its noise and its source

Every study has such a page: its published numbers and the results of run.py become claims by themselves (items.py). A script
with a `paper` can say more. It has tests (`scalerqec.Test`), in which each number of the paper is a claim with its source,
such as ``𝔼[rounds] = 2.17 for d = 3, p = 1/1000 by paper [2208.05601, Table I] within 1 %``. Their results are in
results/<paper>.claims.jsonl. After an interruption, the same command goes on where it ended. The curves and tables without a
test keep the results of run.py.

What a paper leaves open has to be chosen. If this was done after a look at the published numbers, then CONFIRMED means less:
it holds for this choice. So the page says it at the top. A choice can have tests of its own, with the same claims and the
other way. A number that is CONFIRMED only with our choice, and REFUTED with another one, gets the mark *.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import re
import sys
import tempfile
import webbrowser
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property, partial
from pathlib import Path
from typing import Any, ClassVar

import items
from compare import (
    HERE,
    LEFT_OPEN,
    WRITTEN,
    Choice,
    Item,
    Study,
    errors_of,
    name_of,
    proofs,
    script_of,
    written,
)
from rows import (
    Average,
    Case,
    Group,
    Other,
    Row,
    averages,
    counted,
    groups,
    source,
    tables,
    wrapped,
)

from scalerqec import Summary, Test
from scalerqec.claims.parts import value as valued
from scalerqec.claims.review import INDENT
from scalerqec.claims.syntax import FAIL, Claim, fraction
from scalerqec.claims.words import CONFIRMED, OPEN, REFUTED
from scalerqec.language.expressions import Apply
from scalerqec.language.shown import Text, listed
from scalerqec.logicalq import Noise, Trial
from scalerqec.pages import Shown, version
from scalerqec.rare.estimate import Share

MEANS = 30  # a mean needs so many times less than a logical error rate
OTHER = 3  # the same for a program with another choice: only the word matters
LARGE = 0.1  # a larger published error is worth a remark
OWN = "own noise"
FORMAT = "scalerqec paper 2"


@dataclass(frozen=True)
class Paper(Shown):
    """One paper as claims. ``print(paper.page)`` is a text, `show` a page with plots.

    ``Paper(study)`` is enough: then the numbers are those of its items. All other arguments say more.

    Attributes:
        study: Its title, authors and journal.
        tests: Each published number is a claim of one of them.
        instead_of: The names of those items of the study whose numbers are claims of the tests. The others stay, with the
            results of run.py.
        about: What is tested, and what the numbers are.
        choices: What it leaves open. By default those of the study. Here they can have tests.
        differs: What does not agree, and what is known about the reason. By default that of the study.
        code: Gives the code for those of the numbers that it has as arguments, for a picture. A program such as
            ``memory(surface_code(d), d)`` needs no such function.
    """

    study: Study
    tests: Sequence[Test] = ()
    about: str = ""
    choices: Sequence[Choice] = ()
    differs: str = ""
    code: Callable[..., Any] | None = None
    instead_of: Sequence[str] = ()

    _view: ClassVar[str] = str(HERE / "claims")
    _needs: ClassVar[tuple[str, ...]] = ("rates", str(HERE / "words"), str(HERE / "proved"))
    _title: ClassVar[str] = "A paper"

    def __post_init__(self) -> None:
        names = [x.name for x in self.study.items]
        if wrong := [x for x in self.instead_of if x not in names]:
            raise ValueError(f"the study has no item {wrong[0]!r}, only {listed(names)}")
        if self.instead_of and not self.tests:
            raise ValueError(f"{self.instead_of[0]!r} is to be replaced, but there are no tests")
        for name in ("choices", "differs"):
            object.__setattr__(self, name, getattr(self, name) or getattr(self.study, name))

    @property
    def rest(self) -> list[Item]:
        """The curves and tables without a test."""
        return [x for x in self.study.items if x.name not in self.instead_of]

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
        """Every published number: first those of the tests."""
        others: dict[tuple[str, str], list[Other]] = {}
        for choice in self.choices:
            for test in choice.tests:
                for x in test.outcomes:
                    found = [case.found.get(one.about) for case, one in test.divided(x.claim)]
                    others.setdefault((test.name, str(x.claim)), []).append(Other(choice, x, found))
        places: dict[str, set[str]] = {}
        for claim in (x for test in self.tests for x in test.claims):
            places.setdefault(claim.about, set()).add(claim.source)
        made = []
        for test in self.tests:
            facts, sources = partial(_facts, test), partial(_sources, test)
            of = Group(test.name, self.head(test), facts, sources, written=self._written(test))
            for claim, outcome in zip(test.claims, test.outcomes):
                pairs = zip(test.divided(claim), claim.cases or [{}])
                cases = [_case(*one, _code(self.code, one[0], known)) for one, known in pairs]
                where = claim.source.removeprefix(f"{self.study.paper}, ")
                # numbers of the same kind, but of two curves or tables
                curve = f"{claim.about}, {where}" if len(places[claim.about]) > 1 else ""
                other = others.get((test.name, str(claim)), ())
                made.append(Row(of, claim, outcome, cases, other, curve=curve))
        if rest := {x.name for x in self.rest}:
            made += [row for row in items.rows(self.study, self.code) if row.curve in rest]
        return made

    def _written(self, test: Test) -> str:
        """One of the keys of `WRITTEN` in compare.py."""
        return "program" if _specified(test) else written(self.study)

    @property
    def page(self) -> Text:
        """What the paper says, what ScaLERQEC finds, and how well they agree."""
        s, rows = self.study, self.rows
        parts = [
            [f"{s.paper}  {s.title}", f"{s.authors}, {s.journal}"],
            [self.proved["text"]],
            [self.wholes, self.counts, *self.limits],
            [self.about] * bool(self.about),
            items.errors(s),
        ]
        dates = self.dates
        for group in groups(rows):
            some = [row for row in rows if row.group is group]
            date = [f"{dates[what]}." for what in dict.fromkeys(row.what for row in some) if dates]
            parts += [[group.head], *tables(some), [*dict.fromkeys(date)]]
        parts += [self.together, [self.differs] * bool(self.differs)]
        parts += [
            [title, *(f"- {self.instead(c)}" for c in self.choices if c.looked is looked)]
            for looked, title in LEFT_OPEN.items()
            if any(c.looked is looked for c in self.choices)
        ]
        for text in self.told:  # the lines of a list belong together
            if text.startswith("- "):
                parts[-1].append(text)
            else:
                parts.append([text])
        if self._from:
            alike = dict[str, list[str]]()
            for name, place in self._from.items():
                alike.setdefault(place, []).append(name)
            lines = [f"- {items.together(names)}: {place}" for place, names in alike.items()]
            parts.append(["Where the numbers are from:", *lines])
        parts.append(list(self.notes))
        return Text(
            "\n\n".join("\n".join(map(wrapped, part)) for part in parts if part), prose=True
        )

    @cached_property
    def proved(self) -> dict[str, Any]:
        """What is proved about its numbers. See `bounds.summary`."""
        from bounds import summary, told

        found = summary(self.study.paper, self.study)
        return {**found, "text": told(found, len(self.rows))}

    @cached_property
    def pictures(self) -> dict[str, list[Summary]]:
        """Each curve or table with all that is known about it: the published numbers, those of each method, and the proved ends."""
        from pictures import pictures

        return pictures(self.study, self.rows, self.proved)

    @property
    def counts(self) -> str:
        """``72 published numbers, measured again: 71 CONFIRMED (12 with *), 1 REFUTED, 0 OPEN``."""
        rows = self.rows
        words, marked = Counter(row.outcome.word for row in rows), sum(row.marked for row in rows)
        return f"{len(rows)} published number{'s' * (len(rows) > 1)}, measured again: {counted(words, marked)}"

    @property
    def wholes(self) -> str:
        """The same for all numbers of a kind together: ``2 curves and tables, each measured as a whole: 2 CONFIRMED, …``."""
        words = Counter(x.word for x in self.averages)
        one, many = "curve or table", "curves and tables"
        if self.tests and not self.rest:
            one, many = "kind of numbers", "kinds of numbers"
        n = words.total()
        return f"{n} {one if n == 1 else many}, each measured as a whole: {counted(words)}"

    @property
    def assumed(self) -> dict[str, str]:
        """The curves and tables for which the paper does not say what their errors are, with what is assumed."""
        published = self.study.published() if self.study.items else {}
        return {
            item.name: errors_of(published[item.name])
            for item in self.study.items
            if not published[item.name]["said"]
        }

    @property
    def looked(self) -> bool:
        """Whether something was chosen after a look at the published numbers. Then the words hold only for this choice."""
        return any(c.looked for c in self.choices) or "after a look" in self.study.notes

    @property
    def limits(self) -> Iterator[str]:
        """What a reader has to know about these words."""
        n, rows = self.study.others, self.rows
        if n:
            some = "1 other curve or table" if n == 1 else f"{n} other curves or tables"
            yield (
                f"Not here: {some} of this paper, which {'does' if n == 1 else 'do'} not agree with ScaLERQEC so far. "
                "The reason is not known."
            )
        looked = [c for c in self.choices if c.looked]
        if self.choices:
            yield self._chosen(looked)
        elif self.looked:
            yield (
                "The paper leaves something open, and we chose after a look at its numbers: the notes of the script below say "
                "what. The words hold for this choice."
            )
        if any(row.marked for row in rows):
            yield "* With another choice it would be REFUTED."
        if missing := [c for c in looked if self._measured(c) is False]:
            yield (
                f"For {len(missing)} of these choices, the other way is not measured yet, or not for all numbers."
            )
        yield from self._open
        if self.assumed:
            n, all_ = len(self.assumed), len(self.study.items)
            some = "" if n == all_ else f" of {n} of the {all_} curves and tables"
            yield (
                f"The paper does not say what the errors{some} are. We say below what we assumed, and what would change."
            )
        far = [row for row in rows if row.error > LARGE]
        if far:
            yield (
                f"For {f'{len(far)} of the' if len(far) < len(rows) else 'all'} {len(rows)} numbers the published error is above {LARGE:.0%}: there, CONFIRMED "
                "does not say much."
            ).replace("%", " %")
        if twice := sum(any(case.runs > 1 for case in row.cases) for row in rows):
            yield f"{twice} numbers were measured more than once, and their words allow for it."

    @property
    def alerts(self) -> Iterator[str]:
        """What nobody may overlook, in a few words. `limits` says more about it."""
        if n := self.study.others:
            some = "1 other curve or table" if n == 1 else f"{n} other curves or tables"
            yield f"{some} of this paper {'does' if n == 1 else 'do'} not agree, and {'is' if n == 1 else 'are'} not here."
        if self.looked:
            n = sum(bool(c.looked) for c in self.choices)
            some = f"{n} choices were" if n > 1 else "A choice was"
            yield f"{some} made after a look at these numbers."
        if n := sum(row.marked for row in self.rows):
            yield f"{n} number{'s are' if n > 1 else ' is'} CONFIRMED only with our choice *."
        if self.assumed:
            yield "The paper does not say what its errors are: we assumed it."

    def _chosen(self, looked: Sequence[Choice]) -> str:
        """How much the paper leaves open, and when it was chosen."""
        n, unknown = len(self.choices), sum(c.looked is None for c in self.choices)
        text = f"The paper leaves {_things(n)} open"
        if looked:
            text += (
                f". {_all_of(len(looked), n).capitalize()} {'was' if len(looked) == 1 else 'were'} chosen after a look at its "
                f"numbers. The words hold for {'this choice' if len(looked) == 1 else 'these choices'}."
            )
        else:
            text += f". The words hold for our choice{'s' * (n > 1)}."
        if unknown:
            text += f" For {_all_of(unknown, n)}, nobody wrote down whether we chose before or after a look at its numbers."
        kinds = Counter(kind for c in looked for kind in c.about)
        some = [f"the {k} on {_all_of(m, len(looked))}" for k, m in kinds.items()]
        some[:1] = [x.replace("the", "The", 1).replace(" on ", " depend on ") for x in some[:1]]
        return f"{text} {', '.join(some)}." if some else text

    @property
    def _open(self) -> Iterator[str]:
        """What OPEN means, and why a curve with an OPEN number can be CONFIRMED."""
        kinds = Counter(
            row.what
            for row in self.rows
            if row.outcome.word == OPEN and any(x.found for x in row.cases)
        )
        if not kinds:
            return
        wholes = [x for x in self.averages if x.what in kinds and x.word == CONFIRMED]
        alone = sum(x.count == 1 for x in wholes)
        text = "OPEN does not contradict the paper: its error or ours is too large for a word about this number alone."
        if alone:
            which = "This is" if len(self.rows) == 1 else "One of these numbers is"
            which += " the only one of its curve or table, which is CONFIRMED as a whole"
            if alone > 1:
                which = f"{alone} of these numbers are the only ones of their curves or tables, which are CONFIRMED as wholes"
            text += f" {which}: there, it is enough that both agree and that the ratio is known to 10 %."
        if alone < len(kinds):
            text += " All numbers of a curve together tell more."
        yield text

    def head(self, test: Test) -> str:
        """The program of a test, its noise and its decoder in one line."""
        body, own = _body(test)
        noise = "; the noise is written in the circuit" if own else ""
        return f"{test.tree.head().split(' ⊨')[0]} ≔ {body}{noise}"

    @property
    def averages(self) -> list[Average]:
        """All numbers of a kind together."""
        return averages(self.rows)

    @property
    def together(self) -> list[str]:
        """The same as sentences, and why a difference is allowed or expected."""
        all_, why = self.averages, dict[str, list[str]]()
        for x in all_:
            if x.why:
                why.setdefault(x.why, []).append(x.what)
        reasons = [y if len(x) == len(all_) else f"{', '.join(x)}: {y}" for y, x in why.items()]
        return [*map(str, all_), *reasons]

    def instead(self, choice: Choice) -> str:
        """A choice, and what the other way gives."""
        text = f"{choice.what} {choice.other}"
        if not choice.tests:
            return text
        words, ratios = Counter[str](), {}
        for row, other in self._others(choice):
            some = [
                a / b for a, b in zip(other.found, (case.found for case in row.cases)) if a and b
            ]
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

    def _measured(self, choice: Choice) -> bool | None:
        """Whether all numbers are known for the other way, too. None if it has no tests: then its text says what it gives."""
        if not choice.tests:
            return None
        return all(None not in x.found for _, x in self._others(choice))

    def _others(self, choice: Choice) -> Iterator[tuple[Row, Other]]:
        for row in self.rows:
            yield from ((row, other) for other in row.others if other.choice is choice)

    @property
    def told(self) -> list[str]:
        """What its script says about the circuits, the noise and the decoder, and the notes of the study."""
        module = sys.modules.get(script_of(self.study.paper).stem)
        text = (module and inspect.getdoc(module)) or ""
        parts = [
            " ".join(re.sub(r"^\* ", "- ", x).split()) for x in re.split(r"\n\n|\n(?=\* )", text)
        ]
        return [x for x in (*parts, self.study.notes) if x]

    @property
    def _from(self) -> dict[str, str]:
        published = self.study.published() if self.rest else {}
        return {item.name: published[item.name]["source"] for item in self.rest}

    @property
    def measured(self) -> str:
        """``Measured 2026-12-26 to 2026-12-27, ScaLERQEC 1.4.0``."""
        return _measured(self.rows)

    @property
    def dates(self) -> dict[str, str]:
        """The same for each kind of numbers, if they differ."""
        kinds: dict[str, list[Row]] = {}
        for row in self.rows:
            kinds.setdefault(row.what, []).append(row)
        dates = {what: _measured(some) for what, some in kinds.items()}
        return dates if len({*dates.values()}) > 1 else {}

    @property
    def notes(self) -> Iterator[str]:
        """How it was measured, what the words mean, and where the programs are."""
        of = (
            "paper"
            if not self.tests
            else "test, and all of the other numbers,"
            if self.rest
            else "test"
        )
        yield (
            f"{self.measured}. The words come from these measurements, and none of them is a proof. The intervals shown are "
            "those of 95 %. The words follow from wider ones: in 999 of 1000 cases, "
            f"all intervals of a {of} contain the truth. REFUTED says that two numbers differ by "
            "more than both errors explain, and not who is right: the paper may have used another circuit."
        )
        yield (
            "All numbers of a kind together are CONFIRMED if none of them is REFUTED, if chance or the allowed difference explains "
            "all differences, and if the average ratio is known to 10 % or better. They are OPEN if only the last one is missing. "
            "One number that is REFUTED makes all of them REFUTED."
        )
        if self.rest or not self.tests:
            some = " without a test" if self.tests else ""
            yield f"To measure the numbers{some} again: python reproductions/run.py {self.study.paper} --again"
        if not self.tests:
            return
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

    @cached_property
    def picture(self) -> dict[str, Any] | None:
        """One of its codes, or else one of its circuits, to be drawn. None if there is none that a picture can show."""
        for row in self.rows:
            for case in row.cases:
                if case.code:
                    return items.picture(case.code[1](), f"The code for {case.numbers}")
        return items.smallest(self.study)

    @property
    def programs(self) -> list[dict[str, Any]]:
        """Its programs in LogicalQ, each one once, as `proofs` gives them, and in "of" the curves and tables that they are for."""
        found: dict[tuple[str, str], dict[str, Any]] = {}
        for name, some in proofs(self.study).items():
            for one in some:
                key = one["program"], one["spec"]
                found.setdefault(key, {**one, "of": []})["of"].append(name)
        return [*found.values()]

    def to_dict(self) -> dict[str, Any]:
        """Everything that the page shows, as numbers and text."""
        s, rows, pictures = self.study, self.rows, _Pictures()
        all_ = groups(rows)
        about = dict(paper=s.paper, title=s.title, authors=s.authors, journal=s.journal)
        return {
            "format": FORMAT,
            "version": version(),
            **about,
            "diagrams": f"https://yezhuoyang.github.io/ScaLERQEC/diagrams/{name_of(s.paper)}.html",
            "proved": self.proved,
            "measured": self.measured,
            "dates": self.dates,
            "counts": self.counts,
            "wholes": self.wholes,
            "limits": [*self.limits],
            "alerts": [*self.alerts],
            "about": self.about,
            "errors": items.errors(s),
            "assumed": self.assumed,
            "differs": self.differs,
            "told": self.told,
            "sources": self._from,
            "notes": [*self.notes],
            "together": self.together,
            "averages": [x.to_dict() for x in self.averages],
            "written": WRITTEN,
            "programs": self.programs,
            "charts": {
                what: [chart.to_dict() for chart in some] for what, some in self.pictures.items()
            },
            "groups": [
                {
                    "name": x.name,
                    "head": x.head,
                    "facts": x.facts(),
                    "source": x.source(),
                    "written": x.written,
                }
                for x in all_
            ],
            "rows": [row.to_dict(all_, self.choices, pictures.of) for row in rows],
            "pictures": pictures.made,
            "picture": self.picture,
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


def claimed(point: dict[str, Any]) -> str:
    """A published number with its error: ``4.12e-4 +- 0.9e-4``, or ``3e-5 (0.62e-5 to 8.77e-5)`` if it has two sides."""
    theirs, power = items.theirs(point), math.floor(math.log10(point["value"]))
    if theirs is None:
        return f"{point['value']:g}"

    def text(x: float) -> str:
        return f"{x / 10**power:.4g}e{power}"

    down, up = float(theirs) - theirs.low, theirs.high - float(theirs)
    if abs(up - down) < 0.01 * (up + down):
        return f"{text(float(theirs))} +- {text((up + down) / 2)}"
    return f"{text(float(theirs))} ({text(theirs.low)} to {text(theirs.high)})"


def _measured(rows: Sequence[Row]) -> str:
    """When, and with which versions."""
    whens = sorted({case.when for row in rows for case in row.cases if case.when})
    if not whens:
        return "Nobody has measured it yet"
    days = [*dict.fromkeys(x.partition(", ")[0].partition(" ")[0] for x in whens)]
    first = items.OLD if whens[0].startswith(items.OLD) else days[0]
    versions = sorted({x.partition(", ")[2] for x in whens})
    until = f" to {days[-1]}" if days[-1] != days[0] else ""
    return f"Measured {first}{until}, {' and '.join(versions)}"


def _label(test: Test, case: Test) -> tuple[str, str, str]:
    return test.name, case.numbers, case.tree.body.strip()


def _body(test: Test) -> tuple[str, bool]:
    """The program with its noise and its decoder, and whether the noise is in the program."""
    parts = test.tree.body.strip().split("  |  ")
    return "  |  ".join(x for x in parts if x != OWN), OWN in parts


def _case(test: Test, claim: Claim, code: Any) -> Case:
    """What was measured for this claim about one case."""
    return Case(
        found=test.found.get(claim.about),
        numbers=test.numbers,
        program=_body(test)[0],
        how=test.how.get(claim.about, ""),
        seconds=test.seconds,
        seed=test.seed,
        runs=test.runs,
        when=test.when,
        code=code,
    )


def _code(code: Callable[..., Any] | None, case: Test, numbers: dict[str, Any]) -> Any:
    """The name of the code of a case, and what gives it. None if nobody says which code it is."""
    program = case.tree.program
    if code:
        wanted = [x for x in inspect.signature(code).parameters if x in numbers]
        known = {x: fraction(numbers[x]) for x in wanted}
        return items.code_of(
            code, {x: int(y) if y.denominator == 1 else float(y) for x, y in known.items()}
        )
    if isinstance(program, Apply) and str(program.head) == "memory":
        return str(program.arguments[0]), partial(valued, program.arguments[0], case.names)
    return None


class _Pictures:
    """The codes of the cases, each only once: their qubits and checks where they are, and which of them interact."""

    def __init__(self) -> None:
        self.made: list[dict[str, Any]] = []
        self.places: dict[str, int] = {}

    def of(self, code: tuple[str, Callable[[], Any]] | None) -> int | None:
        """The number of the picture."""
        if code is None:
            return None
        name, made = code
        if name not in self.places:
            self.places[name] = len(self.made)
            self.made.append(items.picture(made(), "The code"))
        return self.places[name]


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


def _specified(test: Test) -> list[Trial]:
    """The program of the first case, if it is written in LogicalQ."""
    some = [x for x in test.cases[:1] if not x.tree.names]
    return [x for x in (valued(x.tree.program, x.names) for x in some) if isinstance(x, Trial)]


def _sources(test: Test) -> str:
    """The texts of its program and its noise in LogicalQ, the source of its functions, and the texts that have names. For
    a program of the library, its circuit.
    """
    texts = [f"{key} = {x!r}" for key, x in test.names.items() if isinstance(x, str)]
    parts = ["\n".join(texts)] * bool(texts)
    parts += [str(made.program) for made in _specified(test)]
    parts += [str(x) for x in test.names.values() if isinstance(x, Noise)]
    parts += [source(x) for x in test.names.values() if inspect.isroutine(x) or inspect.isclass(x)]
    if len(parts) == bool(texts) and not test.tree.parameters:
        parts.append(str(test.program))
    return "\n\n\n".join(parts)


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
    module = sys.modules[script_of(options.paper).stem]
    paper: Paper = getattr(module, "paper", None) or Paper(module.study)
    if (options.program or options.seconds) and not paper.tests:
        parser.error(
            f"{options.paper} has no tests yet: python reproductions/run.py measures its numbers"
        )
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
