"""Views of a proof: at most 12 lines, those nearest to the theorem, and every other line behind a ``▸``.

A `Tree` has all lines of a proof. A `View` folds them, and never changes what they say:

* lines about one probability, each used only by the next one, are one line: ``ℙ[A] = S ≤ Σ ≤ u``;
* a line that says the same as the line that uses it is that line;
* if there are more than 12, lines that differ only in numbers are one line: ``for each i ∈ {0..7}: …``;
* if there are still more, the lines nearest to the theorem are open, and the others are counted.

An `Each` takes its line apart again, from what is printed and not from the lines that were folded. A fold for which this does not
give each line again, letter by letter, is not made.
"""

from __future__ import annotations

import re
import textwrap
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import pairwise

from .shown import Shown, listed, many

WIDE = 78
"""The rule of a line stands beside it, if the line is not longer."""
PAGE = 118
"""And if both together are not longer than this. Otherwise it stands below."""
LINES = "@"
"""The place in a reason for the lines that the rule uses."""


@dataclass(frozen=True)
class Row:
    """A row of a line: what it says, the rule if it ends here, and what the rule rests on, in words."""

    text: str
    by: str = ""
    why: str = ""


@dataclass(frozen=True)
class Line:
    """A line of a proof, or several of them that are folded.

    Attributes:
        number: Its number, such as ``3``, or ``3.1`` in the body of a loop. The end of a derivation has ``∴``.
        rows: What it says. The last row has the rule, with `LINES` where the lines that it uses are named.
        uses: The numbers of these lines, without those of its body.
        under: The lines of its body.
        of: The lines that are folded into this one.
        each: What they differ in, if they differ only in numbers.
        parts: What holds before a command, the command, and what holds after it, if the line says this.
    """

    number: str
    rows: tuple[Row, ...]
    uses: tuple[str, ...] = ()
    under: tuple[Line, ...] = ()
    of: tuple[Line, ...] = ()
    each: Each | None = None
    parts: tuple[str, str, str] | None = None

    @property
    def text(self) -> str:
        """What it says, in one row."""
        return " ".join(row.text.strip() for row in self.rows)

    @property
    def every(self) -> Iterator[Line]:
        """This line and those of its body."""
        yield self
        for line in self.under:
            yield from line.every

    @property
    def numbers(self) -> Iterator[str]:
        """Its number, and those of the lines that are folded into it."""
        yield self.number
        for line in self.of:
            yield from line.numbers


def triple(
    number: str, parts: tuple[str, str, str], by: str, under: tuple[Line, ...], front: str = ""
) -> Line:
    """``{ before } command { after }`` in one row, or in three. `front` is a row before it."""
    before, command, after = f"{{ {parts[0]} }}", parts[1] or "⟹", f"{{ {parts[2]} }}"
    one = f"{before} {command} {after}"
    rows = [one] if len(one) + 2 * number.count(".") <= WIDE else [before, f"  {command}", after]
    first = map(Row, [*[front] * bool(front), *rows[:-1]])
    return Line(number, (*first, Row(rows[-1], by)), (), under, parts=parts)


@dataclass(frozen=True)
class Tree:
    """A proof.

    Attributes:
        head: The theorem with all its conditions, its status, and what is assumed or only tested. It is always shown.
        lines: Its lines. Those that no other line uses are what is proved.
        letters: What the letters in the lines mean, by letter. Those that an open line uses are shown.
        names: Names for texts in the lines, such as ``S[0](q)`` for ``ZZI(q)``.
        notes: What holds for all lines.
        closed: What else belongs to it, by name.
    """

    head: str
    lines: tuple[Line, ...]
    letters: Mapping[str, str] = field(default_factory=dict)
    names: Mapping[str, str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    closed: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """No line may get lost because another one has its number."""
        numbers = [x.number for line in self.lines for x in line.every]
        if twice := {n for n in numbers if numbers.count(n) > 1}:
            raise ValueError(f"two lines have the number {listed(sorted(twice))}")


# Lines that differ only in numbers

_NUMBER = re.compile(r"[0-9]+")
_NAMED = "\u2060"  # it has no width, and stands around a name that was put into a line
_SOME = 3
"""So many lines are at least together in one ``for each``. For two of them the lines are easier to read."""
Values = dict[str, int]


@dataclass(frozen=True)
class Each:
    """Many lines as one.

    Attributes:
        parts: What they have in common, and between two parts a variable and a number to add to it.
        name: The variable that belongs to this line, or "".
        first: Its first value: a number, or a variable of the lines around it and a number to add.
        last: Its last value.
        around: The values of the variables around it, for each value of them.
    """

    parts: tuple[str | tuple[str, int], ...]
    name: str
    first: tuple[str, int]
    last: tuple[str, int]
    around: tuple[Values, ...]

    @property
    def text(self) -> str:
        """The line, with variables."""
        return "".join(x if isinstance(x, str) else _plus(*x) for x in self.parts)

    @property
    def values(self) -> Iterator[Values]:
        """The values of all variables, for each of the lines."""
        for given in self.around:
            for value in _range(self.first, self.last, given) if self.name else [0]:
                yield {**given, self.name: value} if self.name else given

    def __iter__(self) -> Iterator[str]:
        """The lines, one after the other."""
        for values in self.values:
            yield "".join(x if isinstance(x, str) else str(values[x[0]] + x[1]) for x in self.parts)

    def __str__(self) -> str:
        over = f"{{{_plus(*self.first)}..{_plus(*self.last)}}}"
        return f"for each {self.name} ∈ {over}: " if self.name else ""


def _plus(name: str, more: int) -> str:
    if not name:
        return str(more)
    return name if not more else f"{name} {'+' if more > 0 else '−'} {abs(more)}"


def _range(first: tuple[str, int], last: tuple[str, int], given: Values) -> list[int]:
    a, b = (given.get(name, 0) + more for name, more in (first, last))
    return [*range(a, b + 1)]


def _as(values: Sequence[int], given: Sequence[Values]) -> Iterator[tuple[str, int]]:
    """These values as a number, or as one of the variables that are given and a number to add."""
    for name in ("", *given[0]):
        more = {x - g.get(name, 0) for x, g in zip(values, given)}
        if len(more) == 1:
            yield name, more.pop()


def _ends(
    own: Sequence[tuple[Values, list[int]]],
) -> tuple[tuple[str, int], tuple[str, int]] | None:
    """The first and the last value of a variable that has these values, for each value of the variables around it."""
    some = [(given, x) for given, x in own if x]
    given = [g for g, _ in some]
    for first in _as([x[0] for _, x in some], given):
        for last in _as([x[-1] for _, x in some], given):
            if all(_range(first, last, g) == x for g, x in own):
                return first, last
    return None


class _Folder:
    """The lines of a proof with those together that differ only in numbers."""

    def __init__(self, names: Mapping[str, str]) -> None:
        self.names, self.back = names, {name: text for text, name in names.items()}
        every = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
        self.find = re.compile(rf"(?<![\w·])(?:{every or '(?!)'})(?![\w·])")

    def named(self, line: Line) -> str:
        """All that a line says, with the names in it."""
        return self.find.sub(lambda m: f"{_NAMED}{self.names[m[0]]}{_NAMED}", _whole(line))

    def without(self, whole: str) -> str:
        """The same without these names."""
        return re.sub(f"{_NAMED}(.*?){_NAMED}", lambda m: self.back.get(m[1], m[1]), whole)

    def every(
        self, families: Sequence[tuple[Values, Sequence[Line]]], front: str = ""
    ) -> tuple[Line, ...]:
        """The lines of some bodies, each with the values of the variables of the line that it belongs to. `front` is the number
        of this line, if there are several bodies.
        """
        found: dict[tuple[str, int], list[tuple[int, Line]]] = {}
        order: list[tuple[str, int]] = []
        for k, (_, lines) in enumerate(families):
            at, seen, last, steps = 0, [""], list[int](), list[int]()
            for line in lines:
                text = self.named(line)
                shape, now = _NUMBER.sub("#", text), [*map(int, _NUMBER.findall(text))]
                then = [b - a for a, b in zip(last, now)]
                if shape != seen[-1] or steps and then != steps:  # another kind of line, or a gap
                    seen.append(shape)
                    then = []
                last, steps = now, then
                key = shape, seen.count(shape)
                if key not in order:
                    order.insert(at, key)
                at = order.index(key) + 1
                found.setdefault(key, []).append((k, line))
        names = (f"{front}{chr(ord('a') + i)}" if front else "" for i in range(len(order)))
        return tuple(
            x for key, name in zip(order, names) for x in self.one(families, found[key], name)
        )

    def one(
        self,
        families: Sequence[tuple[Values, Sequence[Line]]],
        members: list[tuple[int, Line]],
        number: str,
    ) -> Iterator[Line]:
        """These lines as one, or as they are."""
        lines = [line for _, line in members]
        each = self.each(families, members) if len(lines) >= _SOME else None
        if each is None or [*map(self.without, each)] != [*map(_whole, lines)]:
            yield from (replace(x, under=self.every([({}, x.under)])) for x in lines)
            return
        rows = tuple(Row(*r.split("\t")) for r in each.text.replace(_NAMED, "").split("\n"))
        number = number or f"{lines[0].number}–{lines[-1].number.rpartition('.')[2]}"
        first = number.partition("–")[0]
        under = self.every([(v, x.under) for v, x in zip(each.values, lines)], first)
        yield Line(number, rows, (), under, tuple(lines), each)

    def each(
        self, families: Sequence[tuple[Values, Sequence[Line]]], members: list[tuple[int, Line]]
    ) -> Each | None:
        """These lines as one, if they differ in one more number than the lines around them."""
        texts = [self.named(line) for _, line in members]
        around = [families[k][0] for k, _ in members]
        first, *between = _NUMBER.split(texts[0])
        parts: list[str | tuple[str, int]] = [first]
        name, own = "", list[int]()
        for column, then in zip(zip(*map(_NUMBER.findall, texts)), between):
            values = [*map(int, column)]
            place = next(_as(values, around), None)
            if place is None and not name:
                name, own = _free("\n".join(texts), around[0]), values
            place = place or next(_as(values, [{name: x} for x in own]), None)
            if place is None:
                return None
            parts += [place if place[0] else column[0], then]
        if not name:
            return Each(tuple(parts), "", ("", 0), ("", 0), tuple(around))
        groups = [
            (v, [x for (j, _), x in zip(members, own) if j == k])
            for k, (v, _) in enumerate(families)
        ]
        ends = _ends(groups)
        return ends and Each(tuple(parts), name, *ends, tuple(v for v, _ in groups))


def _whole(line: Line) -> str:
    """All that a line says."""
    return "\n".join("\t".join((r.text, r.by, r.why)) for r in line.rows)


def _free(text: str, around: Values) -> str:
    """A name for a variable that the text does not have yet."""
    return next(
        n for n in "ijklmnuvw" if n not in around and not re.search(rf"(?<!\w){n}(?!\w)", text)
    )


# Chains

_EVENT = re.compile(r"(?:for every decoder: )?ℙ\[")


def _parted(text: str) -> tuple[str, str, str] | None:
    """``ℙ[A]``, the sign and what stands behind it."""
    if not (found := _EVENT.match(text)):
        return None
    depth, at = 1, found.end()
    while depth and at < len(text):
        depth += {"[": 1, "]": -1}.get(text[at], 0)
        at += 1
    sign = re.match(r" ([=≤≥]) ", text[at:])
    return (text[:at], sign[1], text[at + 3 :]) if sign else None


def _chains(lines: tuple[Line, ...]) -> tuple[Line, ...]:
    """The lines with those in one that go on with the same probability."""
    out: dict[str, Line] = {}
    for line in lines:
        last = out.get(line.uses[0]) if len(line.uses) == 1 else None
        alone = last and sum(last.number in x.uses for x in lines) == 1
        if last and alone and not last.under and not line.under:
            a, b = (_parted(x.text) for x in ((last.of or (last,))[-1], line))
            both = (*(last.of or (last,)), line)
            made = None
            if last.text == line.text or (last.of and both[-2].text == line.text):
                *first, end = last.rows
                by = f"{end.by}{',' * (',' in end.by)} and {line.rows[-1].by.removeprefix('by ').replace(LINES, '')}"
                why = "; ".join(x for x in (end.why, line.rows[-1].why) if x)
                made = (*first, Row(end.text, by, why))
            elif a and b and a[0] == b[0] and line.rows[-1].by.startswith("by H-weaken"):
                end = line.rows[-1]
                own = Row(f"  {b[1]} {b[2]}", end.by.replace(LINES, ""), end.why)
                made = (*last.rows, own)
                if not last.of and len(last.text) > WIDE:
                    old = last.rows[-1]
                    made = (Row(a[0]), Row(f"  {a[1]} {a[2]}", old.by, old.why), own)
            if made:
                del out[last.number]
                line = Line(line.number, made, last.uses, (), both)
        out[line.number] = line
    return tuple(out.values())


def _sequence(line: Line) -> Line | None:
    """The commands in a body as one line, ``{ before the first } commands { after the last }``."""
    if "–" in line.number or line.rows[-1].by.startswith("by H-seq"):
        return None  # it says the same already
    parts = [x.parts for x in line.under if x.parts]
    if len(parts) < max(2, len(line.under)) or any(a[2] != b[0] for a, b in pairwise(parts)):
        return None
    commands = (f"{x.parts[1]}{' { … }' * bool(x.under)}" for x in line.under if x.parts)
    number = f"{line.under[0].number}–{line.under[-1].number.rpartition('.')[2]}"
    return triple(number, (parts[0][0], " ; ".join(commands), parts[-1][2]), "by H-seq", line.under)


# The view


class View(Shown):
    """A proof with some lines open: at most `lines`, those nearest to the theorem."""

    def __init__(self, tree: Tree, lines: int = 12) -> None:
        self.tree, self.lines = tree, lines
        top = _chains(tree.lines)
        if sum(1 for x in top for _ in x.every) > lines:
            top = _Folder(tree.names).every([({}, top)])
        self.line = {x.number: x for one in top for x in one.every}
        self.of = {n: x.number for x in self.line.values() for n in x.numbers}
        used = {n for x in self.line.values() for n in self._needs(x)}
        self.open_ = [n for n in self.line if n not in used]
        for n in self.open_:  # it grows
            line = self.line[n]
            more = [m for m in self._needs(line) if m not in self.open_]
            if len(self.open_) + len(more) <= lines:
                self.open_ += more
            elif len(self.open_) < lines and (one := _sequence(line)):
                self.open_.append(one.number)
                both = {n: replace(line, under=(one,)), one.number: one}
                self.line = {
                    k: v
                    for m, x in self.line.items()
                    for k, v in (both if m == n else {m: x}).items()
                }

    def _needs(self, line: Line) -> list[str]:
        """The lines that a line uses, and those of its body."""
        uses = [*line.uses, *(n for x in line.of if line.each for n in x.uses)]
        return [*dict.fromkeys(self.of[n] for n in uses), *(x.number for x in line.under)]

    @cached_property
    def behind(self) -> dict[str, list[Line]]:
        """For each open line the closed ones that it needs. Each one is counted once, at the first line that needs it."""
        found: dict[str, list[Line]] = {}
        seen = {*self.open_}
        for n in (n for n in self.line if n in self.open_):
            own = [m for m in self._needs(self.line[n]) if m not in seen]
            seen |= {*own}
            for m in own:  # it grows
                more = [k for k in self._needs(self.line[m]) if k not in seen]
                own += more
                seen |= {*more}
            found[n] = [self.line[m] for m in own]
        return found

    @property
    def text(self) -> str:
        """The plain text."""
        shown = [x for n, x in self.line.items() if n in self.open_]
        laid = [*self._laid(shown), *(f"  {note}" for note in self.tree.notes)] if shown else []
        letters = self._letters([self.tree.head, *laid])
        wide = max(map(_wide, letters), default=0)
        said = [
            row
            for name, says in letters.items()
            for row in _wrapped(f"  {name}{'':<{wide - _wide(name)}} ≔ ", says)
        ]
        rest = [k for k in self.tree.letters if k not in letters]
        closed = {**({"other letters": ", ".join(rest)} if rest else {}), **self.tree.closed}
        last = [f"  ▸ {k}: {v}" for k, v in closed.items()]
        return "\n\n".join("\n".join(x) for x in ([self.tree.head], said, laid, last) if x)

    def _letters(self, texts: list[str]) -> dict[str, str]:
        """The letters in these texts, and those that their meanings use."""
        found: dict[str, str] = {}
        for text in texts:  # it grows
            for name, says in self.tree.letters.items():
                if name not in found and any(_uses(text, x) for x in name.split(", ")):
                    found[name] = says
                    texts.append(says)
        return {k: v for k, v in self.tree.letters.items() if k in found}

    def _laid(self, shown: Sequence[Line]) -> Iterator[str]:
        """The lines, each with its rule beside it, or below if this is too wide."""
        front = max(len(x.number) for x in shown)
        rows = [(x, k, row) for x in shown for k, row in enumerate(x.rows)]
        texts = [
            f"{'  ' * _depth(x)}{'' if k or not x.each else x.each}{row.text}" for x, k, row in rows
        ]
        beside = [_wide(t) for t, (_, _, row) in zip(texts, rows) if row.by and _wide(t) <= WIDE]
        wide = max(beside, default=0)
        for text, (x, k, row) in zip(texts, rows):
            closed = list[str]()
            *before, text = _broken(text, PAGE - front - 4)
            line = f"  {'' if k else x.number:<{front}}  {before[0] if before else text}"
            for row_ in before:
                yield f"{'':<{front + 4}}{row_}" if row_ is not before[0] else line
            line = f"{'':<{front + 4}}{text}" if before else line
            if k == len(x.rows) - 1:
                own = len(x.of) if x.each else 0
                behind = own + sum(len(b.of) if b.each else 1 for b in self.behind[x.number])
                closed += [many(behind, "line")] * bool(behind)
            by = row.by.replace(LINES, _from(self._needs(x)))
            says = f"{by}: {row.why}" if row.why else by
            below = _wide(text) > WIDE
            room = PAGE - front - (8 if below else 7 + wide) - 14 * bool(closed)
            if row.why and _wide(says) > room:
                says, closed = by, ["why", *closed]
            says += f"   ▸ {', '.join(closed)}" * bool(closed)
            if not says:
                yield line
            elif below:
                yield from (line, f"{'':<{front + 8}}{says}")
            else:
                yield f"{line}{'':<{wide - _wide(text)}}   {says}"


def _broken(text: str, most: int) -> Iterator[str]:
    """A row with many commands as several ones. Behind the second one the others are only counted."""
    room = " " * (len(text) - len(text.lstrip()))
    for k in range(3):
        at = text.rfind(" ; ", 0, most) if _wide(text) > most else -1
        if at < 0 or k == 2:
            more = text.count(" ; ") + 1
            yield f"{room}… and {more} more commands" if at >= 0 else text
            return
        yield f"{text[:at]} ;"
        text = f"{room}{text[at + 3 :]}"


def _wrapped(front: str, text: str) -> Iterator[str]:
    """The text behind `front`, in rows that are not wider than a page."""
    for row in text.split("\n"):
        for part in textwrap.wrap(row, PAGE - _wide(front)) or [""]:
            yield front + part
            front = " " * _wide(front)


def _depth(line: Line) -> int:
    """In how many bodies it is."""
    return line.number.count(".") + line.number[-1].isalpha()


def _uses(text: str, name: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w\u0304])", text) is not None


def _wide(text: str) -> int:
    return sum(not unicodedata.combining(c) for c in text)


def _from(numbers: Sequence[str]) -> str:
    """``, line 3``, ``, lines 1 to 4`` or ``, lines 1, 2 and 5``."""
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
    if len(numbers) > 2 and all(a == (h, k - 1) for a, (h, k) in zip(last, first[1:])):
        text = f"{ends[0][0]} to {f'{last[-1][0]}{ends[-1][2]}' if ends[-1][2] else ends[-1][0]}"
    return f", line{'s' * (len(numbers) > 1 or '–' in text)} {text}"


__all__ = ["LINES", "WIDE", "Each", "Line", "Row", "Tree", "View"]
