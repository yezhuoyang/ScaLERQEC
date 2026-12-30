"""Views of a proof: at most 12 lines, those nearest to the theorem, and every other line behind a ``▸``.

A `Tree` has all lines of a proof. A `View` shows some of them, and never changes what they say. :mod:`scalerqec.language.lines` puts lines
together that say one thing. If there are still more than 12, those nearest to the theorem are open, and the others are counted.

``view.open(4)`` shows what is behind the ``▸`` of line 4, and ``view.all`` every line. In a notebook a click does the same. What nobody
may overlook is always shown: the theorem with all its conditions, its status, and each line that is not proved.
"""

from __future__ import annotations

import math
import re
import textwrap
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from .lines import LINES, NUMBER, PAGE, WIDE, Line, folded, sequence, wide
from .shown import Shown, derived, listed, page, spans

if TYPE_CHECKING:
    from .changes import Changes

_OPENS = (
    ".lq summary{list-style:none;cursor:pointer}.lq summary::-webkit-details-marker{display:none}"
    ".lq .go{color:var(--rule)}.lq summary:hover .go{text-decoration:underline}"
    ".lq .go i{display:inline-block;font-style:normal}.lq details[open]>summary i{transform:rotate(90deg)}"
)
"""For a page: the ▸ of a line that can be opened turns, without a script."""

_SIGN = re.compile(r" ([+−=≤≥]) |([,:]) |([({\[\])}])")
"""What a sum has between its terms, and what ends one."""
_SPACE = re.compile(r"(?<![=≤≥≠<+−∧∨]) (?![=≤≥≠<])")
"""Where a row can be broken: not beside the sign of a relation."""

SENTENCE = ("= ", "ranges over ")
"""How the meaning of a letter begins if it goes on after the letter as a sentence."""


@dataclass(frozen=True)
class Tree:
    """A proof.

    Attributes:
        head: The theorem with all its conditions. It is always shown, and so is what is `known`.
        lines: Its lines. Those that no other line uses are what is proved.
        letters: What the letters in the lines mean, by letter. Those that an open line uses are shown, as ``u ≔ 3·p²``, or, if the
            meaning is a sentence about the letter (`SENTENCE`), as ``z ranges over all sets``.
        names: Names for texts in the lines, such as ``S[0](q)`` for ``ZZI(q)``.
        notes: What holds for all lines.
        closed: What else belongs to it: for each word what stands behind it on its row, and what it opens.
        known: The status, what is assumed or only tested, and who has written the lines.
        about: The texts of all that the theorem speaks about, by name. They are only compared, see `View.changes`.
        always: The letters that are shown even if no open line uses them.
    """

    head: str
    lines: tuple[Line, ...]
    letters: Mapping[str, str] = field(default_factory=dict)
    names: Mapping[str, str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    closed: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    known: str = ""
    about: Mapping[str, str] = field(default_factory=dict)
    always: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """No line may get lost because another one has its number."""
        numbers = [x.number for x in self.every]
        if twice := {n for n in numbers if numbers.count(n) > 1}:
            raise ValueError(f"two lines have the number {listed(sorted(twice))}")

    @property
    def every(self) -> Iterator[Line]:
        """All lines, also those of bodies."""
        for line in self.lines:
            yield from line.every

    def meanings(self, texts: Iterable[str]) -> dict[str, str]:
        """The letters in these texts, and those that their meanings use."""
        found, left = set[str](), [*texts]
        for text in left:  # it grows
            for name, says in self.letters.items():
                if name not in found and any(has(text, x) for x in name.split(", ")):
                    found.add(name)
                    left.append(says)
        return {k: v for k, v in self.letters.items() if k in found}

    def speaks(self, line: Line, deep: bool = True) -> dict[str, str]:
        """What a line speaks about: its letters, and the texts of the parts that it names. If `deep`, also what the lines that it uses
        speak about: ``ℙ[E]`` does not name the decoder, but it comes from a line that does.
        """
        own = {x.number: x for x in self.every}
        found = [n for n in line.numbers if n in own]
        for n in found if deep else ():  # it grows
            found += [
                m for m in (*own[n].uses, *(x.number for x in own[n].under)) if m not in found
            ]
        texts = [own[n].text for n in found]
        letters = self.meanings(texts)
        parts = (*texts, *letters.values())
        return letters | {k: v for k, v in self.about.items() if any(has(x, k) for x in parts)}


class View(Shown):
    """A proof with some lines open.

    Args:
        tree: All its lines.
        lines: So many lines are open at most. For ``math.inf`` all are, and nothing is put together.
        results: The names of results of measurements in it, for the colors.
        opened: The numbers of the lines of which also what is behind them is shown.
        shut: The numbers of lines of the tree that are closed by hand, if nothing keeps them open.
        said: What people say about a line: its number in the tree, the number that they gave, and rows. The line is open, and the rows stand
            below it.
        idea: Rows that people say about the whole proof. They stand below the theorem.

    Attributes:
        proved: The numbers of the lines that no other line uses. They are always open.
        open_: The numbers of all open lines.
    """

    def __init__(
        self,
        tree: Tree,
        lines: float = 12,
        results: Iterable[str] = (),
        *,
        opened: tuple[str, ...] = (),
        shut: tuple[str, ...] = (),
        said: Sequence[tuple[str, str, Sequence[str]]] = (),
        idea: Sequence[str] = (),
    ) -> None:
        self.tree, self.lines, self._results = tree, lines, results
        self.opened, self.shut, self.said, self.idea = opened, shut, said, idea
        self.whole = lines == math.inf
        top = tree.lines if self.whole else folded(tree.lines, tree.names, lines)
        self.line = {x.number: x for one in top for x in one.every}
        self.of = {n: x.number for x in self.line.values() for n in x.numbers}
        used = {n for x in self.line.values() for n in self._needs(x)}
        self.proved = [n for n in self.line if n not in used]
        order, there = [*self.proved], {*self.proved}
        for n in order:  # it grows
            line = self.line[n]
            more = [m for m in self._needs(line) if m not in there]
            if len(order) + len(more) > lines:
                one = sequence(line) if len(order) < lines else None
                if one is None:
                    continue
                self.line |= {n: replace(line, under=(one,)), one.number: one}
                more = [one.number]
            order += more
            there |= {*more}
        self.line = {x.number: x for one in top for x in self._every(one.number)}
        self.of |= {n: x.number for x in self.line.values() for n in x.numbers}
        there -= {x.number for n in shut for x in self._every(self.of[n])}
        there |= {*self.proved, *(self.of[n] for n, _, _ in self.said)}
        there |= {self.of[x.number] for x in tree.every if x.gap}
        self.open_ = [n for n in self.line if n in there]

    def _every(self, number: str) -> Iterator[Line]:
        """This line and those of its body, one after the other."""
        yield self.line[number]
        for x in self.line[number].under:
            yield from self._every(x.number)

    def _needs(self, line: Line) -> list[str]:
        """The lines that a line uses, and those of its body."""
        uses = [*line.uses, *(n for x in line.hides for n in x.uses)]
        return [*dict.fromkeys(self.of[n] for n in uses), *(x.number for x in line.under)]

    @cached_property
    def behind(self) -> dict[str, list[Line]]:
        """For each open line the lines of the proof that are not to be seen, and that it needs or stands for. Each one is counted once,
        at the first line that needs it.
        """
        found: dict[str, list[Line]] = {}
        seen = {*self.open_}
        for n in self.open_:
            own = [m for m in self._needs(self.line[n]) if m not in seen]
            for m in own:  # it grows
                seen.add(m)
                own += [k for k in self._needs(self.line[m]) if k not in seen and k not in own]
            hidden = {k for m in own for k in self.line[m].numbers}
            hidden |= {k for x in self.line[n].hides for k in x.numbers}
            found[n] = [x for x in self.tree.every if x.number in hidden]
        return found

    def open(self, *names: int | str) -> View:
        """The same view, and below these lines what is behind their ``▸``. A name can also be a word behind a ``▸``.

        Raises:
            ValueError: If there is no such line.
        """
        return self._with(opened=(*self.opened, *(self._place(str(n)) for n in names)))

    @property
    def all(self) -> View:
        """The proof with every line, and nothing put together."""
        return self._with(lines=math.inf, shut=())

    def changes(self, new: Any) -> Changes:
        """What has changed from this proof to another one, see :mod:`scalerqec.language.changes`.

        Args:
            new: The other proof, a view of it, or something that has one, such as a theorem.
        """
        from .changes import Changes

        return Changes(self._proof, tree_of(new))

    @property
    def _proof(self) -> Tree:
        """The proof without what a view has added."""
        return self.tree

    @property
    def results(self) -> Iterable[str]:
        """The names of results of measurements in it."""
        return self._results

    def _with(self, **more: Any) -> View:
        given: dict[str, Any] = {
            k: getattr(self, k)
            for k in ("tree", "lines", "results", "opened", "shut", "said", "idea")
        }
        return View(**(given | more))

    def _place(self, name: str) -> str:
        """The open line that this is, or behind which it is."""
        words = [n for part in self.parts for n, _, inside in part if inside]
        label = name if name in words else self.of.get(name, name)
        if label in self.open_ or label in words:
            return label
        for n, lines in self.behind.items():
            if any(name in (x.number, self.of[x.number]) for x in lines):
                return n
        there = [n for n in dict.fromkeys([*self.open_, *words]) if n]
        raise ValueError(f"there is no line {name}: open are {listed(there)}")

    # What is shown

    @cached_property
    def letters(self) -> dict[str, str]:
        """The letters in the theorem and in the open lines, with what they mean."""
        if self.whole:
            return {**self.tree.letters}
        told = (row for rows in (self.idea, *(x[2] for x in self.said)) for row in rows)
        rows = (*self.tree.always, *(self.line[n].text for n in self.open_), *told)
        return self.tree.meanings([self.tree.head, *rows])

    @cached_property
    def parts(self) -> list[list[tuple[str, str, str]]]:
        """The theorem, the letters, the lines, and what else there is. Each has rows: a name, a text, and what is behind its ``▸``."""
        shown = [self.line[n] for n in self.open_]
        gaps = [
            f"\n  ✗ NOT PROVED: line {self.of[x.number]}, {x.gap}" for x in self.tree.every if x.gap
        ]
        rest = {k: v for k, v in self.tree.letters.items() if k not in self.letters}
        closed = {"other letters": (", ".join(rest), _meant(rest))} if rest else {}
        notes = [("", f"  {note}", "") for note in self.tree.notes if shown]
        head = "\n".join(filter(None, (self.tree.head, self.tree.known))) + "".join(gaps)
        parts = [
            [("", "\n".join([head, *(f"  {row}" for row in self.idea)]), "")],
            [("", _meant(self.letters), "")] if self.letters else [],
            [*(self._laid(shown) if shown else ()), *notes],
            [
                (k, f"  ▸ {k}: {says}", textwrap.indent(_paged(inside), "    "))
                for k, (says, inside) in (closed | {**self.tree.closed}).items()
            ],
        ]
        return [part for part in parts if part]

    @property
    def text(self) -> str:
        """The plain text."""

        def rows(name: str, text: str, inside: str) -> str:
            is_open = inside and (self.whole or name in self.opened)
            return "▾".join(text.rsplit("▸", 1)) + f"\n{inside}" if is_open else text

        return "\n\n".join("\n".join(rows(*row) for row in part) for part in self.parts)

    def _pieces(self, text: str) -> Iterator[tuple[str, str]]:
        return derived(text, self.results)

    def _repr_html_(self) -> str:
        """The same for a page. A click on a line with ``▸`` opens it."""

        def row(name: str, text: str, inside: str) -> str:
            shown, behind = (spans(self._pieces(x)) for x in (text, inside))
            if not inside:
                return f"<div>{shown}</div>"
            shown = re.sub("▸(.*)", r'<span class="go"><i>▸</i>\1</span>', shown)
            is_open = " open" * (name in self.opened)
            return f"<details{is_open}><summary>{shown}</summary>{behind}</details>"

        parts = ("".join(row(*x) for x in part) for part in self.parts)
        return page(f'<style>{_OPENS}</style><div class="view">{"<br>".join(parts)}</div>')

    def laid(self, lines: Sequence[Line]) -> list[str]:
        """These lines of the proof, each with all that belongs to it."""
        return [text for _, text, _ in self._laid(lines, inner=True)]

    def _laid(self, shown: Sequence[Line], inner: bool = False) -> Iterator[tuple[str, str, str]]:
        """The lines, each with its rule beside it, or below if this is too wide, and with what is behind its ``▸``.

        Args:
            shown: The lines.
            inner: Whether they are behind the ``▸`` of a line themselves. Then all is written out.
        """
        front, whole = max(len(x.number) for x in shown), inner or self.whole
        room, blank = PAGE - front - 4, " " * (front + 4)
        ends = [wide(_indent(x) + r.text) for x in shown for r in x.rows if r.by]
        column = max((n for n in ends if n <= WIDE), default=0)
        for x in shown:
            behind = [] if whole else self.behind[x.number]
            uses = (self._seen(n) for n in (*x.uses, *(u.number for u in x.under)))
            by_lines = _from([*dict.fromkeys(uses)] if whole else self._needs(x))
            rows, whys, commands, long = list[str](), list[str](), list[str](), list[str]()
            for row in x.rows:
                text = _indent(x) + row.text
                every = [*_broken(text, room)]
                if " ; " in text and len(every) > 3 and not whole:
                    commands += every
                    left = 1 + sum(r.count(" ; ") + r.endswith(" ;") for r in every[2:])
                    every[2:] = [f"{_blank(text)}… and {left} more commands"]
                elif len(every) > 1 and not whole:
                    text = _shorter(text, room)
                    if len(short := [*_broken(text, room)]) < len(every):
                        long, every = [*long, *every], short
                rows += every
                beside = wide(text) <= WIDE
                space = (2 * WIDE if whole else room - 16 * bool(behind)) - beside * (column + 3)
                by = row.by.replace(LINES, by_lines)
                says, why = f"{by}: {row.why}" if row.why else by, list[str]()
                if row.why and wide(says) > space:
                    says, why = by, [*wrapped(f"{by[3:].split(',')[0]}: ", row.why, room)]
                    whys += why
                if row is x.rows[-1] and not whole:
                    count = f"{len(behind):,} line{'s' * (len(behind) != 1)}"
                    there = {
                        "the whole line": long,
                        "why": whys,
                        "commands": commands,
                        count: behind,
                    }
                    closed = ", ".join(k for k, v in there.items() if v)
                    says += f"   ▸ {closed}" * bool(closed)
                if says and beside:
                    rows[-1] += f"{'':<{column - wide(rows[-1])}}   {says}"
                else:
                    rows += [f"    {says}"] * bool(says)
                rows += [f"    {r}" for r in why] * whole
            for n, name, told in self.said:
                if self.of[n] == x.number:
                    front_ = f"{_indent(x)}  " + f"{name}: " * (name != x.number)
                    rows += wrapped(front_, "\n".join(told), 2 * PAGE)
            inside = [blank + row for row in (*long, *whys, *commands)] * (not whole)
            if behind:
                laid = [text for _, text, _ in self._laid(behind, inner=True)]
                new = {k: v for k, v in self.tree.meanings(laid).items() if k not in self.letters}
                inside.append(
                    textwrap.indent("\n".join([*[_meant(new)] * bool(new), *laid]), "    ")
                )
            first, *others = rows
            text = "\n".join([f"  {x.number:<{front}}  {first}", *(blank + row for row in others)])
            yield x.number, text, "\n".join(inside)

    def _seen(self, number: str) -> str:
        """The number of the open line in which this one can be read, or its own."""
        label = self.of[number]
        return label if label in self.open_ and not self.line[label].hides else number


def tree_of(x: Any) -> Tree:
    """The proof of something, or itself.

    Raises:
        ValueError: If it has none with lines.
    """
    found = x if isinstance(x, View) else getattr(x, "proof", x)
    tree = found._proof if isinstance(found, View) else getattr(found, "tree", None)
    if not isinstance(tree, Tree):
        raise ValueError(
            "this needs a proof with lines, or something that has one, such as a theorem"
        )
    return tree


def _broken(text: str, most: int) -> Iterator[str]:
    """A row that is too long as several ones. If it has commands, it is broken between two of them."""
    room = _blank(text)
    while wide(text) > most:
        at = text.rfind(" ; ", 0, most) + 2
        if at < 2:
            at = max((m.start() for m in _SPACE.finditer(text, len(room) + 1, most)), default=-1)
        if at < 0:
            break
        yield text[:at]
        text = f"{room}{text[at + 1 :]}"
    yield text


def _shorter(text: str, most: int) -> str:
    """The row with … for the last terms of its sums and lists, as many of them as it needs to be no longer than `most`."""
    while wide(text) > most and (less := _cut(text)) != text:
        text = less
    return text


def _cut(text: str) -> str:
    """The text with … for one more term of its longest sum, or of a list whose parts differ only in numbers. The first term stays, and
    what stands in { } or [ ].
    """
    runs, commas = list[tuple[int, int, int]](), list[int]()
    open_ = [("", 0, list[int]())]
    for m in _SIGN.finditer(f"{text} = "):
        bracket, first, signs = open_[-1]
        if m[1] and m[1] in "+−":
            signs.append(m.start())
        elif m[3] and m[3] in "({[":
            open_.append((m[3], m.end(), []))
        else:
            if len(signs) > 1 and all(b in ("", "(") for b, _, _ in open_):
                least = 1 + text.startswith("…", signs[-1] + 3)
                runs.append((m.start() - first, signs[-least], m.start()))
            if m[2] == "," and len(open_) == 1:
                commas.append(m.start())
            open_[-1:] = [] if m[3] and len(open_) > 1 else [(bracket, m.end(), [])]
    parts = [NUMBER.sub("#", text[a:b]) for a, b in pairwise([0, *commas, len(text)])]
    last = len(parts) - 1 - text.endswith(", …")
    if last > 0 and parts[last - 1].endswith(parts[last][2:]):
        runs.append((len(text) - commas[0], commas[last - 1], len(text)))
    if not runs:
        return text
    _, at, end = max(runs)
    return f"{text[:at]}{_SIGN.match(text, at)[0]}…{text[end:]}"  # type: ignore[index]


def wrapped(front: str, text: str, most: int = PAGE) -> Iterator[str]:
    """The text behind `front`, in rows that are not wider than a page."""
    for row in text.split("\n"):
        for part in textwrap.wrap(row, most - wide(front)) or [""]:
            yield front + part
            front = " " * wide(front)


def _meant(letters: Mapping[str, str]) -> str:
    """The rows that say what letters mean."""
    return "\n".join(
        row
        for k, v in letters.items()
        for row in wrapped(f"  {k} {'≔ ' * (not v.startswith(SENTENCE))}", v)
    )


def _paged(text: str) -> str:
    """The text in rows that are not wider than a page."""
    return "\n".join(
        part for row in text.split("\n") for part in wrapped(_blank(row), row.strip(), PAGE - 4)
    )


def _blank(text: str) -> str:
    """The spaces before a text."""
    return " " * (len(text) - len(text.lstrip()))


def _indent(line: Line) -> str:
    """The spaces before a line in a body."""
    return "  " * (line.number.count(".") + line.number[-1].isalpha())


def has(text: str, name: str) -> bool:
    """Whether a letter is in a text."""
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w\u0304])", text) is not None


def _from(numbers: Sequence[str]) -> str:
    """``, line 3``, ``, lines 1, 2 and 3`` or ``, lines 1 to 4``."""
    if not numbers:
        return ""

    def place(end: str) -> tuple[str, int]:
        """``3.1`` is place 1 in ``3.``, and ``3b`` is a place in ``3``."""
        head, own = re.fullmatch(r"(.*?)(\d+|\D)", end).groups()  # type: ignore[union-attr]
        return head, int(own) if own.isdigit() else ord(own)

    ends = [n.partition("–") for n in numbers]
    first = [place(a) for a, _, _ in ends]
    last = [(head, int(b) if b else at) for (head, at), (_, _, b) in zip(first, ends)]
    text = listed(numbers)
    if len(numbers) > 3 and all(a == (h, k - 1) for a, (h, k) in zip(last, first[1:])):
        text = f"{ends[0][0]} to {f'{last[-1][0]}{ends[-1][2]}' if ends[-1][2] else ends[-1][0]}"
    return f", line{'s' * (len(numbers) > 1 or '–' in text)} {text}"


__all__ = ["Tree", "View", "has", "tree_of", "wrapped"]
