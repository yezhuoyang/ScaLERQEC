"""A theorem about the final state of a program with noise and a decoder, such as a logical error rate, with its proof::

    memory = theorem('''
        code Rep3 ⊨ … def Wait … noise Flip … decoder Majority …
        theorem Rep3Memory (p : ℝ) (x : 𝔹)
          ⊨ 0 ≤ p ≤ 1/2, { q : Rep3, Z̄(q) = (−1)^x } ↦ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }
          ≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← Majority(d)
    ''')

``print(memory.proof)`` is the derivation. It is read from the text that Lean has checked. `Theorem.table` has all cases by running the
decoder: it is no proof, and nothing in the proof uses it.
"""

from __future__ import annotations

import re
import textwrap
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property, reduce
from itertools import pairwise
from math import comb
from typing import TYPE_CHECKING, Any, TypeVar

from .._drawn import DrawnText
from ..decoder_language import WrittenDecoder, WrittenProgram, decoder
from ..decoder_tree import runs
from ..language.checked import Unproved
from ..language.expressions import Apply, Binary, Expression, Index, Name, Number
from ..language.lines import KERNEL, LINES, WIDE, Line, Row, wide
from ..language.python import quietly
from ..language.shown import Shown, Text, derived, listed
from ..language.source import LanguageError, Place, PythonPlace, moved
from ..language.view import Tree
from ..logicalq import Code, Noise, noise, program
from ..logicalq import Program as Specified
from ..logicalq._lean import Proved
from .assertion import Assertion, read
from .derived import Derivation, exactly_so_many, for_every_other, lean, read_back
from .ends import Polynomial, at, plus, polynomial, power, times
from .given import GivenDerivation
from .listed import derivation
from .rates import CASES, Experiment
from .runs import NoRule, course
from .theorem_python import as_python, of_function
from .theorem_review import review

if TYPE_CHECKING:
    from .measured import Measured

Part = TypeVar("Part", Specified, Noise, WrittenDecoder)

GRAPH = Fraction(1, 100)
"""The graph of the decoder has the weights that belong to this value of the parameter."""
ROWS = 32
"""So many cases have a line each in the table."""
SYNDROMES = 16
"""So many bits a decoder can get, so that it is run for all their values."""
_BLOCK = r"^[ \t]{{0,{}}}(?=(?:code|def|noise|decoder|theorem)\b)"
_INNER = re.compile(r"\s*def\s+\w+\s*\([^():]*\)\s*≔")
"""A function of a decoder. Its variables have no types, and it is a part of the decoder after it."""
_MARKS = (Fraction(1, 100), Fraction(1, 10), Fraction(1, 1000))


def rows(table: Iterable[Iterable[object]], front: str = "  ") -> list[str]:
    """The lines of a table."""
    texts = [[f"{x}" for x in line] for line in table]  # str(x) can have colors
    size = [max(map(wide, column)) for column in zip(*texts, strict=True)]
    return [
        front + "   ".join(x + " " * (n - wide(x)) for x, n in zip(line, size)).rstrip()
        for line in texts
    ]


def _bits(value: int | None, size: int) -> str:
    """``1``, ``(1, 0)``, or ⊥ for no answer."""
    if value is None:
        return "⊥"
    text = ", ".join(str(value >> i & 1) for i in range(size))
    return f"({text})" if size > 1 else text


def sum_of(a: Polynomial, name: str) -> Expression:
    """A polynomial as people write it: ``3·p² − 2·p³``."""
    found: Expression | None = None
    for i, x in enumerate(a):
        if not x:
            continue
        size = abs(x) if found else x
        ratio: Expression = Number(size.numerator)
        if size.denominator > 1:
            ratio = Binary("/", (ratio, Number(size.denominator)))
        variable: Expression = Name(name) if i == 1 else Binary("^", (Name(name), Number(i)))
        term = ratio if not i else variable if size == 1 else Binary("·", (ratio, variable))
        sign = "+" if x > 0 else "−"
        if isinstance(found, Binary) and found.sign == sign:
            found = replace(found, parts=(*found.parts, term))
        else:
            found = Binary(sign, (found, term)) if found else term
    return found or Number(0)


def about(x: Fraction) -> str:
    """``7/250 = 0.028``, or ``1/3 ≈ 0.333333``. The fraction is exact, and the decimals are for the reader."""
    if x.denominator == 1:
        return str(x)
    short = f"{float(x):.6g}"
    return f"{x} {'=' if Fraction(short) == x else '≈'} {short}"


@dataclass(frozen=True)
class Cases:
    """All cases, with the answers that the decoder gave.

    Attributes:
        rows: For each case the errors, how many places have one, what the decoder gets, what the errors flip in the event, the answer,
            and whether the event happens.
        rate: The probability of the event.
    """

    rows: tuple[tuple[tuple[int, ...], int, int, int, int | None, bool], ...]
    rate: Polynomial


class TheoremProof(Proved):
    """The derivation of a theorem.

    Attributes:
        of: The theorem.
        every: Whether it uses no promise of the decoder for the lower end.
    """

    def __init__(self, of: Theorem, every: bool = False) -> None:
        self.of, self.every = of, every

    @cached_property
    def _found(self) -> Derivation | str:
        """The derivation, or why there is none."""
        try:
            found = derivation(self.of.experiment, self.of.built, self.every)
            self._text = lean(found)
            return found
        except (NoRule, Unproved) as error:
            return str(error)

    _text = ""

    @cached_property
    def every_decoder(self) -> TheoremProof:
        """A proof of the lower end alone, with the line ``for every decoder that reads d: ℙ[E] ≥ …``: it uses no promise of this decoder. If the
        theorem has ``=``, no decoder that reads d has a lower rate.

        Raises:
            ValueError: If the theorem has no lower end.
        """
        tree = self.of.tree
        if (low := tree.value or tree.low) is None:
            raise ValueError(f"{tree.name} has no lower end, such as ℙ[ … ] ≥ …")
        of = Theorem(
            replace(tree, value=None, low=low, high=None),
            self.of.programs,
            self.of.noise,
            self.of.decoder,
        )
        of.__dict__["proof"] = found = TheoremProof(of, every=True)
        return found

    @cached_property
    def refuted(self) -> str:
        """A number at which the assertion does not hold, or ""."""
        return "" if isinstance(self._found, Derivation) else self.of.against

    @property
    def gap(self) -> str:
        """Why there is no complete proof for Lean, or ""."""
        return "" if isinstance(self._found, Derivation) else self.refuted or self._found

    @cached_property
    def lean(self) -> Text:
        """What Lean checks: these lines, and nothing else."""
        return Text(self._text if isinstance(self._found, Derivation) else "")

    @property
    def theorems(self) -> int:
        """How many theorems are in this text: those about the program, the decoder and the noise, and the last one."""
        return len(re.findall(r"^#print axioms ", self.lean, re.MULTILINE))

    @property
    def status(self) -> Text:
        """One line: is the theorem proved?"""
        return Text(f"✗ REFUTED: {self.refuted}") if self.refuted else super().status

    @property
    def _numbers(self) -> str:
        tree = self.of.tree
        every = f"every {listed(tree.named('ℝ'))} with {', '.join(map(str, tree.range))}"
        return f" for {f'every {listed(x)} and ' if (x := tree.named('𝔹')) else ''}{every}"

    @property
    def given(self) -> dict[int, tuple[Fraction, Fraction]]:
        """For exactly `k` errors: ``ℙ[ E | |T| = k ]`` is at least and at most this, for every decoder that takes a smallest set. The text has a theorem for each `k`."""
        found = self._found
        if not isinstance(found, GivenDerivation):
            return {}
        sets = {k: comb(self.of.experiment.errors.count, k) for k in found.shared}
        return {
            k: (Fraction(a, sets[k]), Fraction(b, sets[k])) for k, (a, b) in found.shared.items()
        }

    @property
    def derived(self) -> Text:
        """The derivation, as Lean has printed it: its lines, and for each one the rule and the lines that the rule uses."""
        if self.gap:
            return Text("")
        _, letters, lines, _ = self.view().all.parts
        return _Derived("\n\n".join("\n".join(text for _, text, _ in x) for x in (letters, lines)))

    @cached_property
    def tree(self) -> Tree:
        """The same lines, for `view`."""
        head, status = str(self.of.tree), f"  {self.status}"
        decoder = {self.of.decoder.name: str(runs(self.of.decoder.tree))}
        texts = {k: v for x in self.of.programs.values() for k, v in x.texts.items()}
        about = {**texts, self.of.noise.name: str(self.of.noise.definition), **decoder}  # fmt: skip
        if self.gap:
            return Tree(head, (), known=status, about=about)
        found, lines = read_back(self.lean), list[Line]()
        for i, line in enumerate(found.lines, 1):
            by = f"by {line.rule}{LINES}{f', computed {KERNEL}' * line.computed}"
            by = by if line.rule else f"{KERNEL}{LINES}"
            by += f", the proof of {self.of.decoder.name}" * (line.rule == "H-decoder")
            *first, last = _folded(line.text)
            rows = (*map(Row, first), Row(last, by, line.why))
            lines.append(Line(str(i), rows, tuple(map(str, sorted({*line.uses})))))
        tree = self.of.tree  # with the short names of the text for numbers
        end = f"{{ {tree.says(self.of.experiment.event)} }}" if tree.short else found.assertion[3]
        rows = (Row(end, f"by Born's rule{LINES}"),)
        lines.append(Line("∴", rows, tuple(map(str, sorted({*found.ends})))))
        cut = ((x, " ≔ " if " ≔ " in x else " ") for x in found.about)  # or "z ranges over …"
        letters = dict(x.split(at, 1) for x, at in cut)
        parts = ", ".join(line.split()[0] for line in self.of.used)
        closed = {"used": (parts, "\n".join(self.of.used))}
        by = self._lines_by if self.missing else "lines: compared by Lean"
        known = f"{status}\n  {by}"
        always = ("g",) * bool(self.of.tree.on)  # the errors are not on the whole graph
        return Tree(
            head, tuple(lines), letters, closed=closed, known=known, about=about, always=always
        )

    def example(self, line: Line, errors: Iterable[str]) -> list[str]:
        """The case with these errors, by running the decoder. If the line is about ``T·A`` or ``T'``, this case, too.

        Raises:
            ValueError: If there are no such errors.
        """
        e, says = self.of.experiment, " ".join(f"{r.text} {r.why}" for r in line.rows)
        (gets, differ), many, wide = e.differ(0), len(e.asked), len(e.parts)
        T = e.choice(errors)
        flips = e.flipped(T)
        shown = {"T": (e, T)}
        if "T·A" in says:  # A is the only error at each place
            shown["T·A"] = e, tuple(1 - i for i in T)
        # A set T' ⊆ g is one of the noise on all qubits
        of = self.of.on_all if "T' ⊆ g" in says else self.of
        if "T'" in says and isinstance(cases := of.cases, Cases):
            same = (x for x in cases.rows if x[2] == flips % (1 << many) ^ gets)
            other = [x for x in same if e.one(x[3] ^ differ, flips >> many ^ differ)]
            if other:
                shown["T'"] = of.experiment, min(other, key=lambda x: x[1])[0]
        found = list[str]()
        for name, (e, choice) in shown.items():
            v = e.flipped(choice)
            s, own = v % (1 << many) ^ gets, v >> many
            (c,) = e.answered(self.of.built, [s])
            says = (
                f"{name} = {e.names(choice) or 'no error'}: |{name}| = {sum(map(bool, choice))}, "
            )
            says += f"{e.reads[0]} = {_bits(s, many)}, L({name}) = {_bits(own, wide)}, "
            says += f"{self.of.tree.answer} = {_bits(c, wide)}, so E "
            found.append(says + ("happens" if e.happens(own ^ differ, c) else "does not happen"))
        here = f" for {listed(f'{b} = 0' for b in e.bits)}" * e.depends
        found.append(f"checked by running {self.of.decoder.name}{here}, which is no proof")
        return [f"{'' if k else 'example: ':9}{x}" for k, x in enumerate(found)]

    def _pieces(self, text: str) -> Iterator[tuple[str, str]]:
        return derived(text)

    @property
    def text(self) -> str:
        """The theorem, its status, the derivation, and what it uses."""
        parts = [f"{self.of.tree}", f"  {self.status}"]
        if self.gap:
            return "\n".join(parts)
        more = [*for_every_other(self.lean), *exactly_so_many(self.lean)]
        others = [x for each in more for x in (each, "")]
        return "\n".join([*parts, "", self.derived.text, "", *others, *self.of.used])


class _Derived(Text):
    """The lines of a derivation."""

    def _pieces(self, text: str) -> Iterator[tuple[str, str]]:
        return derived(text)


def _folded(text: str) -> list[str]:
    """A triple that is too long for one line, as three lines: before, the program, and after."""
    if wide(text) <= WIDE:
        return [text]
    if text.startswith("{") and (found := re.fullmatch(r"(\{ .*? \}) (.*) (\{ .* \})", text)):
        return [found[1], f"  {found[2]}", found[3]]
    front, _, rest = text.partition("; ")
    return [f"{front};", rest] if rest else [text]


class Theorem(DrawnText, Shown):
    """A theorem about the final state of a program with noise and a decoder. `theorem` reads one from a text.

    Attributes:
        tree: Its text as a tree.
        programs: The programs by their names. They have no noise.
        noise: The noise model.
        decoder: The decoder, for every graph.
    """

    def __init__(
        self,
        tree: Assertion,
        programs: Mapping[str, Specified],
        noise: Noise,
        decoder: WrittenDecoder,
    ) -> None:
        self.tree, self.programs, self.noise, self.decoder = tree, programs, noise, decoder

    @property
    def name(self) -> str:
        """Its name."""
        return self.tree.name

    @property
    def circuit(self) -> Specified:
        """The first program."""
        return next(iter(self.programs.values()))

    @property
    def spec(self) -> Text:
        """What it says. This is what people review."""
        return Text(str(self.tree).split("\n  ≔")[0])

    @property
    def program(self) -> Text:
        """What it is about: the programs, the noise and the decoder."""
        return Text(self.tree.body)

    @property
    def python(self) -> Text:
        """The same theorem as a Python function with ``@theorem``, written from its tree."""
        return Text(as_python(self.tree, self._tables))

    @cached_property
    def _tables(self) -> dict[str, tuple[int, ...]]:
        """How many bits ``a`` has, if ``a[t]`` is the result of a loop."""
        if self.tree.only:
            return {}
        of = course(self.tree, self.programs)
        parts = (x for run in self.tree.every for x in run.results if isinstance(x, Index))
        names = dict.fromkeys(x.of for x in parts)
        found = {name.text: of.read(name) for name in names}
        return {
            name: (len(x) // x.columns, x.columns) if x.columns else (len(x),)
            for name, x in found.items()
            if x is not None
        }

    @property
    def text(self) -> str:
        """The theorem, and whether it is proved."""
        return f"{self.tree}\n  {self.proof.status}"

    @property
    def brief(self) -> str:
        """The same, and where the rest is."""
        return f"{self.text}\n-- .proof is the derivation, .review says what it means, .table has all cases by running"

    @cached_property
    def experiment(self) -> Experiment:
        """The numbers of the theorem: what the decoder gets, what the event compares, and what each error flips."""
        return Experiment(self.tree, self.programs, self.noise)

    @cached_property
    def on_all(self) -> Theorem:
        """The same text with the noise on all qubits, as in the graph of the decoder."""
        return Theorem(self.tree.everywhere, self.programs, self.noise, self.decoder)

    @cached_property
    def built(self) -> WrittenProgram:
        """The decoder for the graph of these errors: its vertices are the bits that it gets, and L is what the event compares.

        Raises:
            NoRule: If the program cannot run on this graph, or if the experiment has no graph.
        """
        made, model = self.decoder.compile(unproved=True), self.experiment.model(GRAPH)
        try:
            return made(model)
        except ValueError as error:
            raise NoRule(f"no decoder for the graph of these errors: {error}") from None

    @cached_property
    def proof(self) -> TheoremProof:
        """The derivation, with its status."""
        return TheoremProof(self)

    @property
    def review(self) -> Text:
        """What it says in words, and what it leaves open."""
        return review(self)

    @property
    def weighs(self) -> str:
        """For which value of the parameter the weights of the graph are, or "" if the decoder does not read them."""
        read = re.search(r"\w+\.weight\b", re.sub(r"--.*", "", self.decoder.program))
        return f"{read[0]} is for {self.experiment.parameter} = {GRAPH}" if read else ""

    @property
    def used(self) -> list[str]:
        """One line for each part: whether its own specification is proved, and what of it the derivation uses."""
        found = self.proof._found
        own, also = (found.own, found.also) if isinstance(found, Derivation) else ((), ())
        promises = self.decoder.promises
        certain = None if self.proof.every else self.decoder.certain
        if "fewest" in own and "fewest" not in {p.name for p in promises}:
            own = (*own, "first")  # the first of the smallest sets is a smallest set
        uses = [p for p in promises if p == certain or p.name in own]
        rest = [p for p in promises if p not in uses]
        said = [f"used: {' and '.join([*also, *map(self.decoder.said, uses)])}"] * bool(uses)
        said += [f"not used: {', '.join(map(self.decoder.said, rest))}"] * bool(rest)
        what = "; ".join([*said, *filter(None, [self.weighs])])
        if self.weighs and "lightest" in own and self.decoder.matched:
            what += " and the same for every edge, so a lightest set has the fewest errors"
        parts = (
            *(
                (x.title, x.proof, "used: its lines, not its specification")
                for x in self.programs.values()
            ),
            (self.noise.title, self.noise.proof, "used: its places and rates"),
            (self.decoder.name, self.decoder.proof, what),
        )
        table = [
            (name, "✗ not proved" if proof.missing else f"{proof.status.text[0]} proved", x)
            for name, proof, x in parts
        ]
        return rows(table)

    # By running

    def measured(self, p: Any = None, **options: Any) -> Measured:
        """How often the event happens in shots: see `logical_error_rate`, which calls this."""
        from .measured import measured

        return measured(self, p, **options)

    @cached_property
    def cases(self) -> Cases | str:
        """All cases, or why they are not looked at. The bits of the theorem, such as x, are 0."""
        return self._cases_with(0)

    def _cases_with(self, values: int) -> Cases | str:
        """All cases for these bits of the theorem."""
        try:
            e = self.experiment
            places = e.errors
        except NoRule as error:
            return str(error)
        if (places.errors + 1) ** places.count > CASES:
            return f"there are more than {CASES:,} cases"
        if len(e.asked) > SYNDROMES:
            return f"{self.decoder.name} gets {len(e.asked)} bits, and that is too much to run it for all values"
        try:
            answers, many = e.answered(self.built), 1 << len(e.asked)
        except NoRule as error:
            return str(error)
        found, number = [], Counter[int]()
        gets, differ = e.differ(values)
        for choice, v in e.cases():
            k, s, own = sum(map(bool, choice)), v % many ^ gets, v >> len(e.asked)
            happens = e.happens(own ^ differ, answers[s])
            number[k] += happens
            found.append((choice, k, s, own, answers[s], happens))
        parts = (self._chance(k, n) for k, n in number.items())
        return Cases(tuple(found), reduce(plus, parts, (Fraction(0),)))

    def _chance(self, k: int, number: int) -> Polynomial:
        """The probability of so many cases that have errors at `k` places."""
        places = self.experiment.errors
        one = (Fraction(0), Fraction(1, places.parts))
        return times(
            (Fraction(number),), times(power(one, k), power(places.none, places.count - k))
        )

    @cached_property
    def against(self) -> str:
        """Values of the bits and of the parameter for which the assertion is not true, by the exact sum over all cases. Otherwise ""."""
        if isinstance(self.cases, str):
            return ""
        e, seen = self.experiment, set[tuple[int, int]]()
        for values, is_there in enumerate(e.values_of_a_state()):
            if not is_there or e.differ(values) in seen:
                continue
            seen.add(e.differ(values))
            cases = self._cases_with(values)
            assert isinstance(cases, Cases)
            for p in self._tried:
                here = at(cases.rate, p)
                for sign, of in self.tree.ends:
                    says = at(polynomial(of, e.parameter), p)
                    if {"=": here != says, "≤": here > says, "≥": here < says}[sign]:
                        every = [f"{b} = {values >> i & 1}" for i, b in enumerate(e.bits)]
                        given = listed([*every * (e.depends or values > 0), f"{e.parameter} = {p}"])
                        ends = f"{sign} {about(says)}".removeprefix("= ")
                        return (
                            f"for {given}, ℙ[ {self.tree.event} ] is {about(here)}, and not {ends}"
                        )
        return ""

    @cached_property
    def _tried(self) -> list[Fraction]:
        """Values of the parameter for which the theorem says something: each condition of its range holds, and the errors at one place
        have at most the probability 1 together. There are some between any two ends of its conditions.
        """
        e = self.experiment
        chains = [
            [polynomial(x, e.parameter) for x in part.parts]
            for part in self.tree.range
            if isinstance(part, Binary)
        ]
        most = min(Fraction(1), Fraction(e.errors.parts, e.errors.errors))
        ends = {Fraction(0), most}
        for chain in chains:
            for a, b in pairwise(chain):
                first, *rest = plus(b, a, -1)
                if len(rest) == 1 and rest[0] and 0 <= (end := -first / rest[0]) <= most:
                    ends.add(end)  # where a = b
        grid = {x / 10**i for x in ends for i in range(10)}
        for low, high in pairwise(sorted(ends)):
            grid |= {low + (high - low) * Fraction(i, 20) for i in range(20)}
        return [
            p
            for p in dict.fromkeys([*_MARKS, *sorted(grid - {0}), Fraction(0)])
            if p <= most
            and all(at(a, p) <= at(b, p) for chain in chains for a, b in pairwise(chain))
        ]

    @property
    def table(self) -> Text:
        """All cases, by running the decoder on each. This is the ground truth for a small example, and no proof."""
        cases = self.cases
        if isinstance(cases, str):
            return Text(f"There is no table: {cases}.", prose=True)
        e = self.experiment
        many, wide, p = len(e.asked), len(e.parts), e.parameter
        here = f" for {listed(f'{b} = 0' for b in e.bits)}" * e.depends
        head = [
            f"All {len(cases.rows)} cases{here}, by running {self.decoder.name} on each. This is no proof.",
            f"E ≔ {e.says}",
            "",
        ]

        def word(v: int | None, size: int) -> str:
            return "⊥" if v is None else "".join(str(v >> i & 1) for i in range(size))

        one = Name(p) if e.errors.errors == e.errors.parts else None
        if len(cases.rows) <= ROWS and one:
            lines: list[tuple[object, ...]] = [("T", "∂T", "L(T)", "c", "E", "ℙ")]
            none = Binary("−", (Number(1), one))
            for choice, k, s, own, c, happens in cases.rows:
                chance = [
                    x if n == 1 else Binary("^", (x, Number(n)))
                    for x, n in ((one, k), (none, e.errors.count - k))
                    if n
                ]
                lines.append(
                    (
                        e.names(choice) or "no error",
                        word(s, many),
                        word(own, wide),
                        word(c, wide),
                        "yes" if happens else "no",
                        Binary("·", tuple(chance)) if len(chance) > 1 else chance[0],
                    )
                )
        else:
            lines = [("|T|", "cases", "with E", "ℙ[E and this |T|]")]
            for k in range(e.errors.count + 1):
                some = [happens for _, size, *_, happens in cases.rows if size == k]
                lines.append((k, len(some), sum(some), sum_of(self._chance(k, sum(some)), p)))
        most = max((x for x in _MARKS if e.errors.errors * x <= e.errors.parts), default=GRAPH)
        end = [
            f"ℙ[E] = {sum_of(cases.rate, p)}",
            f"for {p} = {most}: {about(at(cases.rate, most))}",
        ]
        return Text("\n".join([*head, *rows(lines), "", *end]))


def theorem(text: str | Callable[..., Any], **names: Any) -> Theorem:
    """Reads a theorem. It is a text, or a Python function, which is read and not called::

        @theorem
        def Rep3Memory(p: ℝ, x: 𝔹, q: Rep3):
            requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
            with Flip(p):
                q, d = Wait(q)
            c = Majority(d)
            ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) == 3 * p**2 - 2 * p**3)

    A text can have the codes, the program, the noise model and the decoder before the theorem. What it does not have is given
    by its name: ``theorem(text, Wait=wait, Flip=flip, Majority=majority)``. A function takes them from where it stands.

    Raises:
        LanguageError: If there is a mistake. The message begins with the place.
        ValueError: If the source of a function is not known.
    """
    if not isinstance(text, str):
        if names:
            raise ValueError(
                "a function has its parts from where it stands. Only a text needs names"
            )
        return quietly(_of_python, text)
    indent = min((len(x) - len(x.lstrip()) for x in text.splitlines() if x.strip()), default=0)
    starts, inner = list[int](), False
    for m in re.finditer(_BLOCK.format(indent), text, re.MULTILINE):
        if not inner:
            starts.append(m.start())
        inner = bool(_INNER.match(text, m.start()))
    found: dict[str, Any] = dict(names)
    logical, tree = "", None
    for a, b in pairwise([*(starts or [0]), len(text)]):
        part, lines = textwrap.dedent(text[a:b]), text.count("\n", 0, a)
        with _further(lines, indent):
            *_, last = 0, *(m.start() for m in re.finditer(_BLOCK.format(0), part, re.MULTILINE))
            kind, name = [*re.findall(r"\w+", part[last:])[:2], "", ""][:2]
            if tree:
                raise LanguageError("the theorem is the last part of the text", Place(1, 1))
            if kind == "decoder":
                found[name] = decoder(part)
            elif kind == "noise":
                found[name] = noise(part)
            elif kind in ("code", "def"):
                logical += part + "\n"
                if kind == "def":
                    found[name] = program(logical, **names)
            else:
                tree = moved(read(part), lines, indent)  # some mistakes are only found later
    if tree is None:
        raise LanguageError("there is no theorem in this text")
    return of_tree(tree, found)


def _of_python(function: Callable[..., Any]) -> Theorem:
    """The theorem that a function describes."""
    tree, names, tables = of_function(function)
    made = of_tree(tree, names)
    for name, sizes in tables.items():
        if (has := made._tables.get(name)) is None:
            raise LanguageError(
                f"no program writes a part of {name}, such as {name}[t]", tree.place
            )
        if has != sizes:
            here, there = (f"bits({', '.join(map(str, x))})" for x in (has, sizes))
            raise LanguageError(f"{name} is {here}, not {there}", tree.place)
    for name, value in names.items():
        for x in made.programs.values() if isinstance(value, Code) else ():
            if x.library.get(name) != value:
                raise LanguageError(
                    f"{x.title} is written for another code with the name {name}",
                    next(t.place for t in tree.inputs if t.type.name == name),
                )
    return made


@contextmanager
def _further(lines: int, indent: int) -> Iterator[None]:
    """An error in a part of a text gets its place in the whole text."""
    try:
        yield
    except LanguageError as error:
        at = error.place
        if not at.line or isinstance(at, PythonPlace):
            raise
        raise LanguageError(error.reason, Place(at.line + lines, at.column + indent)) from None


def of_tree(tree: Assertion, names: Mapping[str, Any]) -> Theorem:
    """The theorem with this tree, where the names of its parts mean this.

    Raises:
        LanguageError: If a name is missing, or is something else.
    """
    from .parts import known

    every = {**known(), **names}
    programs = {str(run.program.head): run.program.head for run in tree.every}
    models = [x.head if isinstance(x, Apply) else x for run in tree.every if (x := run.noise)]
    return Theorem(
        tree,
        {name: _part(every, x, Specified, "a program") for name, x in programs.items()},
        next(_part(every, x, Noise, "a noise model") for x in models),
        _part(every, tree.decoder.head, WrittenDecoder, "a decoder with a text"),
    )


def _part(every: Mapping[str, Any], name: Expression, kind: type[Part], what: str) -> Part:
    """What a name means, if it is of this kind."""
    if (found := every.get(str(name))) is None:
        raise LanguageError(
            f"{name} is not known here: write it before the theorem, or give it, as in theorem(text, {name}=...)",
            name.place,
        )
    if not isinstance(found, kind):
        raise LanguageError(f"{name} is not {what} with a specification", name.place)
    return found


__all__ = ["Cases", "Theorem", "TheoremProof", "of_tree", "theorem"]
