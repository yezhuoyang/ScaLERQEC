"""The lines of a proof, and lines that are shown as one because they say one thing together:

* lines about one probability, each used only by the next one: ``ℙ[A] = S ≤ Σ ≤ u``;
* a line that says the same as the line that uses it;
* lines that differ only in numbers: ``for each i ∈ {0..7}: …``;
* many facts that the kernel has computed: their number, and the first three.

Nothing gets lost: a line that is shown for others has them in `Line.of` or in `Line.hides`. A line with ``for each`` is only made if its
text gives back each of the lines, letter by letter. A line that is not proved is never one of them, and nor is a row that is much longer
than a page.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import groupby, pairwise

WIDE = 82
"""The rule of a line stands beside it, if the line is not longer."""
PAGE = 118
"""So many signs a row has, if it can be broken."""
LINES = "@"
"""The place in a reason for the lines that the rule uses."""
KERNEL = "by the kernel"
"""What stands behind a fact that the kernel of Lean has computed. After a rule it is "computed by the kernel"."""


def wide(text: str) -> int:
    """How many places a text takes: the line above X̄ takes none."""
    return sum(not unicodedata.combining(c) for c in text)


@dataclass(frozen=True)
class Row:
    """A row of a line: what it says, the rule if it ends here, and what the rule rests on, in words."""

    text: str
    by: str = ""
    why: str = ""


@dataclass(frozen=True)
class Line:
    """A line of a proof, or one that is shown for several of them.

    Attributes:
        number: Its number, such as ``3``, or ``3.1`` in the body of a loop. The end of a derivation has ``∴``.
        rows: What it says. The last row has the rule, with `LINES` where the lines that it uses are named.
        uses: The numbers of these lines, without those of its body.
        under: The lines of its body.
        parts: What holds before a command, the command, and what holds after it, if the line says this.
        gap: Why it is not proved, or "".
        of: The lines that can be read in its rows.
        hides: The lines that it stands for, and that are not to be seen.
    """

    number: str
    rows: tuple[Row, ...]
    uses: tuple[str, ...] = ()
    under: tuple[Line, ...] = ()
    parts: tuple[str, str, str] | None = None
    gap: str = ""
    of: tuple[Line, ...] = ()
    hides: tuple[Line, ...] = ()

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
        """Its number, and those of the lines that it is shown for."""
        yield self.number
        for line in (*self.of, *self.hides):
            yield from line.numbers


def triple(
    number: str, parts: tuple[str, str, str], by: str, under: tuple[Line, ...], front: str = ""
) -> Line:
    """``{ before } command { after }`` in one row, or in three. `front` is a row before it."""
    before, command, after = f"{{ {parts[0]} }}", parts[1] or "⇒", f"{{ {parts[2]} }}"
    one = f"{before} {command} {after}"
    rows = [one] if len(one) + 2 * number.count(".") <= WIDE else [before, f"  {command}", after]
    first = map(Row, [*[front] * bool(front), *rows[:-1]])
    return Line(number, (*first, Row(rows[-1], by)), under=under, parts=parts)


def _fits(rows: Iterable[Row]) -> bool:
    """Whether no row takes more than two rows of a page."""
    return all(wide(row.text) <= 2 * PAGE for row in rows)


# Lines about one probability

_EVENT = re.compile(r"(?:for every decoder that reads [^:]+: )?ℙ\[")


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


def _joined(last: Line, line: Line) -> tuple[Row, ...]:
    """The rows of a line and of the next one that uses it, if they are one chain."""
    before, *first, old, new = (last.of or (last,))[-1], *last.rows, line.rows[-1]
    if before.text == line.text:
        by = f"{old.by}{',' * (',' in old.by)} and {new.by.removeprefix('by ').replace(LINES, '')}"
        return (*first, Row(old.text, by, "; ".join(filter(None, (old.why, new.why)))))
    a, b = _parted(before.text), _parted(line.text)
    if not (a and b and a[0] == b[0] and new.by.startswith("by H-weaken")):
        return ()
    start = last.rows
    if not last.of and wide(last.text) > WIDE:
        start = Row(a[0]), Row(f"  {a[1]} {a[2]}", old.by, old.why)
    return (*start, Row(f"  {b[1]} {b[2]}", new.by.replace(LINES, ""), new.why))


def _chains(lines: Sequence[Line]) -> list[Line]:
    """The lines with those in one that go on with the same probability."""
    out: dict[str, Line] = {}
    used = Counter(n for x in lines for n in {*x.uses})
    for line in lines:
        last = out.get(line.uses[0]) if len(line.uses) == 1 else None
        if last and used[last.number] == 1 and not any(x.under or x.gap for x in (last, line)):
            rows = _joined(last, line)
            if rows and _fits(rows):
                del out[last.number]
                line = Line(line.number, rows, last.uses, of=(*(last.of or (last,)), line))
        out[line.number] = line
    return [*out.values()]


# Lines that differ only in numbers

NUMBER = re.compile(r"[0-9]+")
_NAMED = "\u2060"  # it has no width, and stands around a name that was put into a line
_SOME = 3
"""So many lines are at least together in one ``for each``. For two of them the lines are easier to read."""
Values = dict[str, int]
Place = tuple[str, int]
"""A variable and a number to add to it, or "" and a number."""


@dataclass(frozen=True)
class Each:
    """Many lines as one.

    Attributes:
        parts: What they have in common, and between two parts a variable and a number to add to it.
        name: The variable that belongs to this line, or "".
        first, last: Its first and its last value.
        around: The values of the variables around it, for each value of them.
    """

    parts: tuple[str | Place, ...]
    name: str
    first: Place
    last: Place
    around: tuple[Values, ...]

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
        """The line, with variables."""
        over = f"for each {self.name} ∈ {{{_plus(*self.first)}..{_plus(*self.last)}}}: "
        text = "".join(x if isinstance(x, str) else _plus(*x) for x in self.parts)
        return over * bool(self.name) + text


def _plus(name: str, more: int) -> str:
    if not name:
        return str(more)
    return name if not more else f"{name} {'+' if more > 0 else '−'} {abs(more)}"


def _range(first: Place, last: Place, given: Values) -> list[int]:
    a, b = (given.get(name, 0) + more for name, more in (first, last))
    return [*range(a, b + 1)]


def _as(values: Sequence[int], given: Sequence[Values]) -> Iterator[Place]:
    """These values as a number, or as one of the variables that are given and a number to add."""
    for name in ("", *given[0]):
        more = {x - g.get(name, 0) for x, g in zip(values, given)}
        if len(more) == 1:
            yield name, more.pop()


def _ends(own: Sequence[tuple[Values, list[int]]]) -> tuple[Place, Place] | None:
    """The first and the last value of a variable that has these values, for each value of the variables around it."""
    some = [(given, x) for given, x in own if x]
    given = [g for g, _ in some]
    for first in _as([x[0] for _, x in some], given):
        for last in _as([x[-1] for _, x in some], given):
            if all(_range(first, last, g) == x for g, x in own):
                return first, last
    return None


def _whole(line: Line) -> str:
    """All that a line says."""
    return "\n".join("\t".join((r.text, r.by, r.why)) for r in line.rows)


def _free(text: str, around: Values) -> str:
    """A name for a variable that the text does not have yet."""
    return next(
        n for n in "ijklmnuvw" if n not in around and not re.search(rf"(?<!\w){n}(?!\w)", text)
    )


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
                shape, now = NUMBER.sub("#", text), [*map(int, NUMBER.findall(text))]
                shape += line.number * bool(line.gap)  # it stays alone
                then = [b - a for a, b in zip(last, now)]
                if shape != seen[-1] or steps and then != steps:  # another kind of line, or a gap
                    seen.append(shape)
                    then = []
                last, steps = now, then
                key = shape, seen.count(shape)
                if key not in found:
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
        rows = str(each or "").replace(_NAMED, "").split("\n")
        made = tuple(Row(*row.split("\t")) for row in rows)
        if not (each and _fits(made) and [*map(self.without, each)] == [*map(_whole, lines)]):
            yield from (replace(x, under=self.every([({}, x.under)])) for x in lines)
            return
        number = number or f"{lines[0].number}–{lines[-1].number.rpartition('.')[2]}"
        first = number.partition("–")[0]
        under = self.every([(v, x.under) for v, x in zip(each.values, lines)], first)
        yield Line(number, made, under=under, hides=tuple(lines))

    def each(
        self, families: Sequence[tuple[Values, Sequence[Line]]], members: list[tuple[int, Line]]
    ) -> Each | None:
        """These lines as one, if they differ in one more number than the lines around them."""
        texts = [self.named(line) for _, line in members]
        around = [families[k][0] for k, _ in members]
        first, *between = NUMBER.split(texts[0])
        parts: list[str | Place] = [first]
        name, own = "", list[int]()
        for column, then in zip(zip(*map(NUMBER.findall, texts)), between):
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

    def facts(self, lines: Iterable[Line]) -> Iterator[Line]:
        """The lines, but many facts of the kernel one after the other, by the same rule, are one line, if they differ in more than
        numbers.
        """

        def key(line: Line) -> str:
            by = line.rows[-1].by
            return by if KERNEL in by and not (line.under or line.gap) else f"\n{line.number}"

        for by, group in groupby(lines, key):
            some = [*group]
            if len(some) <= _SOME or len(self.every([({}, some)])) == 1:
                yield from some
                continue
            says = [x.text for x in some[:_SOME]]
            while len(says) > 1 and wide("; ".join(says)) > PAGE - WIDE // 4:
                says.pop()
            text = f"{len(some):,} facts: {'; '.join(says)}; …"
            number = f"{some[0].number}–{some[-1].number.rpartition('.')[2]}"
            yield Line(number, (Row(text, by),), hides=tuple(some))


def folded(lines: Sequence[Line], names: Mapping[str, str], most: float) -> tuple[Line, ...]:
    """The lines with chains as one line, and if there are still more than `most`, with many lines as one."""
    top = _chains(lines)
    if sum(1 for x in top for _ in x.every) <= most:
        return tuple(top)
    folder = _Folder(names)
    return folder.every([({}, [*folder.facts(top)])])


def sequence(line: Line) -> Line | None:
    """The commands in a body as one line, ``{ before the first } commands { after the last }``."""
    if line.hides or line.rows[-1].by.startswith("by H-seq"):
        return None  # it says the same already
    parts = [x.parts for x in line.under if x.parts]
    if len(parts) < max(2, len(line.under)) or any(a[2] != b[0] for a, b in pairwise(parts)):
        return None
    commands = (f"{x.parts[1]}{' { … }' * bool(x.under)}" for x in line.under if x.parts)
    number = f"{line.under[0].number}–{line.under[-1].number.rpartition('.')[2]}"
    return triple(number, (parts[0][0], " ; ".join(commands), parts[-1][2]), "by H-seq", line.under)


__all__ = [
    "KERNEL",
    "LINES",
    "NUMBER",
    "PAGE",
    "WIDE",
    "Each",
    "Line",
    "Row",
    "folded",
    "sequence",
    "triple",
    "wide",
]
