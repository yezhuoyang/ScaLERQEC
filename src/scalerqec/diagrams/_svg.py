"""Draws a `Picture` as SVG. The same drawing is in notebooks, in pages and in files.

Each part of the drawing says what it is and what it touches, see `scalerqec.diagrams._links`. So a page can show what belongs together.
"""

from __future__ import annotations

import textwrap
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from ..language.lines import wide
from ..language.shown import DARK, pieces
from ._links import esc as _esc
from ._links import linked, marked, wider
from ._model import Cut, Frame, Item, Mark, Op, Picture, Wire, depth, every

ROW, MONO, SMALL = 44, 13, 11
"""From wire to wire, and the sizes of the letters, in pixels."""
MANY, LOW = 26, 32
"""With more wires than this they stand closer to each other, so many pixels apart."""
WIDE = 1000
"""A diagram becomes at most so wide for its assertions alone."""
LETTERS = {"X": "x", "Y": "y", "Z": "z", "L": "l"}
COLORS = {
    # name: on a light page, on a dark page
    "paper": ("#ffffff", "#16181d"),
    "ink": ("#1b1f24", "#e6e9ee"),
    "soft": ("#5c6470", "#a4adba"),
    "wire": ("#59616d", "#9aa3b0"),
    "line": ("#d5dae1", "#3a404a"),
    "x": ("#c4320a", "#ff8a5c"),
    "y": ("#00795c", "#3ecf9f"),
    "z": ("#0b62c4", "#6cb2ff"),
    "l": ("#a3189e", "#f29bee"),
    "on": ("#ffffff", "#101215"),  # letters on a Pauli square
    "good": ("#1a7f37", "#56d27a"),
    "goodfill": ("#eaf7ee", "#14301d"),
    "open": ("#c1121f", "#ff7b86"),
    "openfill": ("#fdecee", "#3b1519"),
    "given": ("#1a7f37", "#56d27a"),
    "gate": ("#0f7c8a", "#5fd0dc"),
    "gatefill": ("#e2f4f6", "#12343a"),
    "measure": ("#9a5b00", "#e8b04a"),
    "measurefill": ("#fff3d9", "#3a2a0c"),
    "noise": ("#c2410c", "#ff9a5c"),
    "noisefill": ("#ffe9dc", "#3f1f10"),
    "decoder": ("#7a35e0", "#c79bff"),
    "decoderfill": ("#f2eafe", "#2b1d42"),
    "prepare": ("#0f7c8a", "#5fd0dc"),
    "preparefill": ("#ffffff", "#16181d"),
    "stop": ("#c1121f", "#ff7b86"),
    "stopfill": ("#fdecee", "#3b1519"),
    "answer": ("#7a35e0", "#c79bff"),
    "answerfill": ("#f2eafe", "#2b1d42"),
    "program": ("#0b62c4", "#6cb2ff"),
    "programfill": ("#e6f0fc", "#142841"),
    "loop": ("#7a35e0", "#c79bff"),
    "if": ("#9a5b00", "#e8b04a"),
    "band": ("#eaf1fb", "#1b2533"),
}
_CSS = """
.dg{font-family:ui-monospace,Consolas,"DejaVu Sans Mono",Menlo,monospace;font-size:13px;fill:var(--ink)}
.dg text{white-space:pre;fill:inherit;font-size:inherit;font-family:inherit}.dg .far{opacity:0}.dg .s:hover>.far,.dg .s.lit>.far{opacity:1}.dg .sm{font-size:11px}.dg .cap{font-family:system-ui,"Segoe UI",sans-serif;font-size:11px;fill:var(--soft)}
.dg .b{font-weight:600}.dg .w{stroke:var(--wire);stroke-width:1.6;fill:none}.dg .c{stroke:var(--wire);stroke-width:1.2;fill:none}
.dg .X{fill:var(--x)}.dg .Y{fill:var(--y)}.dg .Z{fill:var(--z)}.dg .L{fill:var(--l)}.dg .result{fill:var(--measure)}.dg .keyword{fill:var(--decoder)}
.dg .rule{fill:var(--gate)}.dg .brace,.dg .note{fill:var(--soft)}.dg .good{fill:var(--good)}.dg .bad{fill:var(--open)}
.dg .cut{stroke:var(--good);stroke-width:1.6;stroke-dasharray:5 4;fill:none}.dg .cut.o{stroke:var(--open)}.dg .cut.c{stroke:var(--measure)}
.dg .cut.p{stroke:var(--decoder)}.dg .tag{fill:var(--goodfill);stroke:var(--good);stroke-width:1.2}.dg .tag.o{fill:var(--openfill);stroke:var(--open)}.dg .tag.c{fill:var(--measurefill);stroke:var(--measure)}.dg .tag.p{fill:var(--decoderfill);stroke:var(--decoder)}
.dg .fr{fill:none;stroke-width:1.4}.dg .web{stroke-width:9;stroke-linecap:round;opacity:.34;fill:none}
""".strip()


def variables(dark: bool = False) -> str:
    return ";".join(f"--{k}:{v[dark]}" for k, v in COLORS.items())


def style(theme: str = "both") -> str:
    """The colors: ``"light"``, ``"dark"``, ``"both"`` for a page that can be either, or ``""`` for none, if the page has them already."""
    if not theme:
        return ""
    if theme != "both":
        return f".dg{{{variables(theme == 'dark')}}}{_CSS}"
    dark = ",".join(f"{x} .dg" for x in DARK)
    return f".dg{{{variables()}}}{dark}{{{variables(True)}}}{_CSS}"


def width(text: str, size: float = MONO) -> float:
    return wide(text) * size * 0.602


def spans(text: str, results: Iterable[str] = ()) -> str:
    """The text with the colors that it has everywhere else."""
    return "".join(
        f'<tspan class="{kind}">{_esc(part)}</tspan>' if kind else _esc(part)
        for kind, part in pieces(text, results)
        if part
    )


def titled(text: str) -> str:
    """A title: only operators have colors."""
    return "".join(
        f'<tspan class="{kind}">{_esc(part)}</tspan>' if kind in LETTERS else _esc(part)
        for kind, part in pieces(text, prose=True)
        if part
    )


def wrapped(text: str, most: int = 58) -> list[str]:
    """A long assertion in several lines, broken after a comma or before ∧ and ∨."""
    if wide(text) <= most:
        return [text]
    marked = text.replace(" ∧ ", "\u2028∧ ").replace(" ∨ ", "\u2028∨ ").replace(", ", ",\u2028")
    lines, now = list[str](), ""
    for part in marked.split("\u2028"):
        space = " " if now and part[:1] in "∧∨" else " " * bool(now)
        if now and wide(now) + wide(part) + 1 > most:
            lines.append(now)
            now = part
        else:
            now = f"{now}{space}{part}" if now else part
    found = [x for x in (*lines, now) if x]
    return [y for x in found for y in _broken(x, most + 14)]


def _broken(line: str, most: int) -> list[str]:
    """A long formula in lines, broken before a sign that stands in as few parentheses as possible."""
    if wide(line) <= most:
        return [line]
    deep, places = 0, list[tuple[int, int]]()
    for i, letter in enumerate(line):
        deep += (letter in "([{") - (letter in ")]}")
        if letter == " " and line[i + 1 : i + 2] in ("+", "−", "≤", "=") and 12 < i <= most:
            places.append((deep, -i))
    if not places:
        return textwrap.wrap(line, most)
    at = -min(places)[1]
    return [line[:at], *_broken(line[at + 1 :], most)]


@dataclass
class _Tag:
    """The box of an assertion above the wires."""

    cut: Cut
    x: float
    lines: list[tuple[int, str]]  # the number of the line of the assertion, and a part of it
    width: float
    left: float = 0.0
    level: int = 0

    @property
    def height(self) -> float:
        return 22 + 17 * len(self.lines)


@dataclass
class _Drawing:
    """The layers of the drawing, from the back to the front."""

    back: list[str] = field(default_factory=list)
    wires: list[str] = field(default_factory=list)
    webs: list[str] = field(default_factory=list)
    cuts: list[str] = field(default_factory=list)
    front: list[str] = field(default_factory=list)


class Layout:
    """Where everything is. `svg` is the drawing."""

    def __init__(
        self,
        of: Picture,
        page: str = "",
        scope: str = "",
        outside: Mapping[str, str] = MappingProxyType({}),
    ) -> None:
        """Finds the places.

        Args:
            of: The picture.
            page: Its name on its page.
            scope: Stands before the names of its wires, if other pictures have the same names for other things.
            outside: What some of its wires are in the first picture of the page: ``{"s": "d"}`` for ``Majority(d)``.
        """
        self.of, self.page, self.scope, self.outside = of, page, scope, outside
        self.row = {w.name: i for i, w in enumerate(of.wires)}
        self.kind = {w.name: w for w in of.wires}
        self.results = [w.name for w in of.wires if w.kind == "bit"]
        self.draw = _Drawing()
        self.deep = depth(of.items)
        named = any(isinstance(x, Op) and x.noise and x.kind == "program" for x in every(of.items))
        self.over = 13 * bool(
            self.deep and named
        )  # for the name of the noise above a box in a frame
        self.step = ROW if len(of.wires) <= MANY else LOW
        self.tags = [
            _Tag(x, 0, [(i, y) for i, z in enumerate(x.text) for y in wrapped(z)], 0)
            for x in every(of.items)
            if isinstance(x, Cut) and x.text
        ]
        for tag in self.tags:
            head = 26 if tag.cut.state == "proved" else 0
            tag.width = 20 + max(
                head + width(caption(tag.cut), SMALL) + 10, *(width(x) for _, x in tag.lines)
            )
        self.names = max((width(w.label) for w in of.wires), default=0)
        self.inset = 22 + max((width(b.label, SMALL) for b in of.bands), default=0) * 0
        self.left = 16 + self.names + 14 + (12 if of.bands else 0)
        self.free = [self.left] * len(of.wires)
        self.starts: dict[str, float] = {w.name: self.left for w in of.wires if w.there}
        self.pieces: dict[str, list[list[float]]] = {}  # where wires end and begin again
        self.moments: list[tuple[float, int]] = []  # where each step begins
        # rows get their places relative to the first wire; the tags above are laid out last
        self.y0 = 0.0
        self._tag = iter(self.tags)
        self.first: _Tag | None = None
        self.items(of.items)
        self.end = max(self.free, default=self.left) + 18
        self._levels()

    # Places

    def y(self, wire: str) -> float:
        i = self.row[wire]
        extra = 0.0
        for a, b in zip(self.of.wires, self.of.wires[1 : i + 1]):
            extra += (
                12
                if (a.kind == "bit") != (b.kind == "bit")
                or self._band(a.name) != self._band(b.name)
                else 0
            )
        return self.y0 + i * self.step + extra

    def _band(self, wire: str) -> int:
        return next((i for i, b in enumerate(self.of.bands) if wire in b.wires), -1)

    @property
    def top(self) -> float:
        """The upper edge of the outermost frame."""
        return self.y0 - 24 - self.over - 22 * self.deep

    @property
    def bottom(self) -> float:
        return self.y(self.of.wires[-1].name) + 24 + 6 * self.deep

    def room(self, wires: Iterable[str], need: float, gap: float = 10) -> float:
        """The first place for something so wide on these wires and all between them, which is then taken."""
        rows = [self.row[w] for w in wires] or [*range(len(self.free))]
        some = range(min(rows), max(rows) + 1)
        x = max(self.free[i] for i in some) + gap
        for i in some:
            self.free[i] = x + need
        return x

    def wall(self) -> float:
        """Everything after it stands to the right of everything before it."""
        x = max(self.free, default=self.left)
        self.free = [x] * len(self.free)
        return x

    # Items

    def items(self, items: tuple[Item, ...], level: int = 0) -> None:
        last, before = -1, None
        for x in items:
            if isinstance(x, Cut):
                self.cut(x)
                before = None
            elif isinstance(x, Frame):
                self.frame(x, level)
                before = None
            else:
                if self.of.flows and (
                    x.line != last or not x.line
                ):  # what stands on the wires between two steps
                    # preparations stand below each other, and so do the measurements of what ends
                    beside = (
                        before is not None
                        and before.kind == x.kind
                        and (x.kind == "prepare" or (before.ends and x.ends))
                    )
                    at = self.moments[-1][0] if beside and x.line and self.moments else self.wall()
                    self.moments.append((at, x.line))
                last, before = x.line, x
                self.op(x)
        self.wall()

    def cut(self, x: Cut) -> None:
        if x.kind == "tick":
            self.wall()
            return
        at = self.wall() + 14
        if x.text:
            tag = next(self._tag)
            if (
                x.kind in ("after", "ends") and self.first is not None
            ):  # the first and the last assertion side by side
                beside = self.first.x + self.first.width + tag.width - 4
                at = max(at, beside if beside < WIDE else at)
            elif self.first is None:
                self.first = tag
            tag.x = at
        self.free = [at + 8] * len(self.free)

    def frame(self, x: Frame, level: int) -> None:
        start = self.wall() + 12
        self.moments.append((start - 12, x.line))
        self.free = [start + 8] * len(self.free)
        for w in x.reads:
            if w in self.row and w not in self.starts:
                self.starts[w] = start
        self.items(x.items, level + 1)
        label = f"{x.label}  ▸" if x.opens else x.label
        # the line of an assertion that holds in every turn goes down on the left of the label
        aside = 20 if x.items and isinstance(x.items[0], Cut) and x.items[0].text else 0
        wide = aside + width(label, SMALL)
        end = max(self.wall() + 12, start + wide + 22)
        self.free = [end + 4] * len(self.free)
        up, down = self.top + 22 * level, 24 + 6 * (self.deep - level)
        low = self.y(self.of.wires[-1].name) + down
        color = {"loop": "loop", "if": "if", "else": "if", "noise": "noise"}.get(x.kind, "program")
        dash = ' stroke-dasharray="6 4"' if x.kind == "else" else ""
        opens = f' data-opens="{_esc(x.opens)}"' if x.opens else ""
        self.draw.back.append(
            f'<g class="s f"{self.at(x.line)}{opens}><rect class="fr" x="{start:.1f}" y="{up:.1f}" width="{end - start:.1f}" '
            f'height="{low - up:.1f}" rx="8" style="stroke:var(--{color})"{dash}/>'
            f'<path d="M{start:.1f} {up + 18:.1f}v-10a8 8 0 0 1 8 -8h{wide + 6:.1f}l8 18z" style="fill:var(--{color});opacity:.16"/>'
            f'<text class="sm" x="{start + 8 + aside:.1f}" y="{up + 13:.1f}">{self.text(label)}</text></g>'
        )
        for w in x.reads:
            if w in self.row:
                y = self.y(w)
                self.draw.front.append(
                    f'<circle cx="{start:.1f}" cy="{y:.1f}" r="4.5" style="fill:var(--{color})"/>'
                )

    def op(self, x: Op) -> None:
        """A step: what it has on each wire, and the line that connects this."""
        boxes = [m for m in x.marks if m.sign in ("box", "bit")]
        need = max([24.0, *(width(m.text) + 18 for m in boxes), width(x.text, SMALL) + 6])
        big = x.kind in ("program", "decoder")
        closed = any(m.sign in ("reads", "writes") for m in x.marks)
        need += 22 * big + (12 if x.kind == "measure" else 20) * bool(x.noise)
        if big and x.noise:
            need = max(need, width(x.noise, SMALL) + 24)
        if closed:
            rows = [self.row[m.wire] for m in x.marks]
            lines = max(1, int(((max(rows) - min(rows)) * self.step + 24) / 17))
            most = max(16, *map(len, x.text.split()), -(-len(x.text) // lines) + 4)
            self.words = textwrap.wrap(x.text, most)
            need = max(width(y) for y in self.words) + 34
        left = self.room([m.wire for m in x.marks], need)
        mid = left + need / 2
        out, color = (
            list[str](),
            {
                "set": "gate",
                "pauli": "gate",
            }.get(x.kind, x.kind),
        )
        on = [m for m in x.marks if self.kind[m.wire].kind != "bit"]
        bits = [m for m in x.marks if self.kind[m.wire].kind == "bit"]
        for m in x.marks:
            if m.wire not in self.starts:
                self.starts[m.wire] = mid
            pieces = self.pieces.get(m.wire, [])
            if pieces and len(pieces[-1]) == 2:
                pieces.append([mid])
            if x.ends:
                self.pieces.setdefault(m.wire, [[self.starts[m.wire]]])[-1].append(mid)
        if closed:
            self._closed(x, left, need, out, color)
            on = bits = []
        elif big:
            self._big(x, left, need, out, color)
        elif len(on) > 1:
            a, b = (f(self.y(m.wire) for m in on) for f in (min, max))
            thick = x.kind in ("measure", "noise")
            fill = "measure" if x.kind == "measure" else color
            out.append(
                f'<line x1="{mid:.1f}" x2="{mid:.1f}" y1="{a:.1f}" y2="{b:.1f}" '
                f'style="stroke:var(--{fill});stroke-width:{8 if thick else 2};opacity:{0.45 if thick else 1}"/>'
            )
        if bits and on:
            low, high = max(self.y(m.wire) for m in on), max(self.y(m.wire) for m in bits)
            low += 17 * big  # from the edge of a box
            out.append(_double(mid, low, high))
        elif len(bits) > 1:
            a, b = (f(self.y(m.wire) for m in bits) for f in (min, max))
            out.append(_double(mid, a, b))
        for m in x.marks:
            if not closed and not (big and m.sign == "box"):
                out.append(self._mark(x, m, mid, color))
        if x.text and not big and not closed:
            y = min(self.y(m.wire) for m in x.marks) - (16 if x.kind == "noise" else 19)
            out.append(
                f'<text class="sm" x="{mid:.1f}" y="{y:.1f}" text-anchor="middle">{self.text(x.text)}</text>'
            )
        opens = f' data-opens="{_esc(x.opens)}"' if x.opens else ""
        said = "\n".join(y for y in (x.says, x.noise if x.kind == "measure" else "") if y)
        says = f"<title>{_esc(said)}</title>" if said else ""
        if x.noise and x.kind == "measure":  # the result can be flipped
            at = (bits or on)[-1]
            half = max(24.0, width(at.text) + 14) / 2 if at.sign == "bit" else 12
            out.append(burst(mid + half, self.y(at.wire) + (11 if x.text else -11), 8))
        kind = (
            " star"
            if x.kind == "noise"
            else " star flips"
            if x.kind == "measure" and x.noise
            else ""
        )
        self.draw.front.append(
            f'<g class="s{kind}"{self.touches(x)}{opens}>{says}{"".join(out)}</g>'
        )

    def at(self, line: int, *more: str) -> str:
        """What a part is that belongs to a line of the text."""
        return marked([f"{self.page}:{line}"] if line else [], more)

    def touches(self, x: Op) -> str:
        """A step touches its line, its wires, and the elements that stand on them."""
        on = [m.wire for m in x.marks]
        named = [m.text for m in x.marks if m.sign == "bit" and m.text.startswith(f"{m.wire}[")]
        own = [f"{self.scope}{w}" for w in wider([*on, *named])]
        line = [f"{self.page}:{x.line}"] if x.line else []
        is_ = []
        if x.name:
            is_ = [f"E({x.name})"]
        elif x.kind == "noise":  # each error that can happen here
            kinds = [m.sign for m in x.marks]
            is_ = [f"E({', '.join(on)})"]
            if len(kinds) == 1:
                is_ += [f"{letter}({on[0]})" for letter in kinds[0]]
        return marked(is_, [*line, *own, *x.of])

    def _big(self, x: Op, left: float, need: float, out: list[str], color: str) -> None:
        """A box over all its wires: a program or a decoder, which can be opened."""
        boxes = [m for m in x.marks if m.sign == "box"]
        a, b = (f(self.y(m.wire) for m in boxes) for f in (min, max))
        a, b, text = a - 17, b + 17, next((m.text for m in boxes if m.text), "")
        out.append(
            f'<rect x="{left:.1f}" y="{a:.1f}" width="{need:.1f}" height="{b - a:.1f}" rx="7" '
            f'style="fill:var(--{color}fill);stroke:var(--{color});stroke-width:1.8"/>'
        )
        y = (a + b) / 2 + 4.5
        arrow = ' <tspan class="note">▸</tspan>' if x.opens else ""
        out.append(
            f'<text class="b" x="{left + need / 2:.1f}" y="{y:.1f}" text-anchor="middle">{_esc(text)}{arrow}</text>'
        )
        if x.noise:
            out.append(
                f'<text class="sm" x="{left + 2:.1f}" y="{a - 5:.1f}" style="fill:var(--noise)">{_esc(x.noise)}</text>'
            )
            out.append(burst(left + need - 4, a + 2, 13))

    def _closed(self, x: Op, left: float, need: float, out: list[str], color: str) -> None:
        """A box with steps inside: a dot where it reads a wire, and an arrow where it writes one. The other wires pass."""
        rows = [self.y(m.wire) for m in x.marks]
        a, b, right = min(rows) - 17, max(rows) + 17, left + need
        out.append(
            f'<rect x="{left:.1f}" y="{a:.1f}" width="{need:.1f}" height="{b - a:.1f}" rx="7" '
            f'style="fill:var(--{color}fill);stroke:var(--{color});stroke-width:1.8"/>'
        )
        on = {m.wire for m in x.marks}
        for w in self.of.wires:
            y = self.y(w.name)
            if a < y < b and w.name not in on and self.starts.get(w.name, right) < right:
                out.append(
                    f'<path class="c" d="M{left:.1f} {y:.1f}H{right:.1f}" style="opacity:.35"/>'
                )
        for m in x.marks:
            y = self.y(m.wire)
            if m.sign == "writes":
                out.append(
                    f'<path d="M{right - 7:.1f} {y - 6:.1f}l9 6l-9 6z" style="fill:var(--{color})"/>'
                )
            if m.sign == "reads" or m.wire in self.starts and self.starts[m.wire] < left:
                out.append(
                    f'<circle cx="{left:.1f}" cy="{y:.1f}" r="4" style="fill:var(--{color})"/>'
                )
        words = [*self.words]
        y = (a + b) / 2 + 4.5 - 8.5 * (len(words) - 1)
        for i, line in enumerate(words):
            end = ' <tspan class="note">▸</tspan>' if i == len(words) - 1 and x.opens else ""
            out.append(
                f'<text x="{left + need / 2:.1f}" y="{y + 17 * i:.1f}" text-anchor="middle" '
                f'style="paint-order:stroke;stroke:var(--{color}fill);stroke-width:4px">{_esc(line)}{end}</text>'
            )

    def _mark(self, x: Op, m: Mark, mid: float, color: str) -> str:
        y = self.y(m.wire)
        if m.sign == "leaked":
            return f'<circle cx="{mid:.1f}" cy="{y:.1f}" r="10" style="fill:var(--paper);stroke:var(--l);stroke-width:1.8;stroke-dasharray:3 2"/><text class="b L" x="{mid:.1f}" y="{y + 4.5:.1f}" text-anchor="middle">L</text>'
        if x.kind == "noise" and m.sign not in ("bit", "box"):
            return burst(mid, y, 13, m.sign)
        if m.sign in LETTERS:
            return _pauli(mid, y, m.sign)
        if m.sign == "dot":
            return f'<circle cx="{mid:.1f}" cy="{y:.1f}" r="4.5" style="fill:var(--{"wire" if self.kind[m.wire].kind == "bit" else color})"/>'
        if m.sign == "×":
            return f'<path d="M{mid - 6:.1f} {y - 6:.1f}l12 12m0 -12l-12 12" style="stroke:var(--gate);stroke-width:2.2"/>'
        if m.sign == "bit" and not m.text:  # the dial of a meter
            return (
                f'<circle cx="{mid:.1f}" cy="{y:.1f}" r="12" style="fill:var(--measurefill);stroke:var(--measure);stroke-width:1.5"/>'
                f'<path d="M{mid - 7:.1f} {y + 4:.1f}a7 7 0 0 1 14 0M{mid:.1f} {y + 4:.1f}l4.6 -8" style="fill:none;stroke:var(--measure);stroke-width:1.4;stroke-linecap:round"/>'
            )
        if m.sign in ("box", "bit"):
            w = max(24.0, width(m.text) + 14)
            c = "measure" if m.sign == "bit" else color
            return (
                f'<rect x="{mid - w / 2:.1f}" y="{y - 12:.1f}" width="{w:.1f}" height="24" rx="{12 if m.sign == "bit" else 5}" '
                f'style="fill:var(--{c}fill,var(--paper));stroke:var(--{c});stroke-width:1.5"/>'
                f'<text x="{mid:.1f}" y="{y + 4.5:.1f}" text-anchor="middle">{_esc(m.text) if m.text.endswith("⟩") else self.text(m.text)}</text>'
            )
        return (
            f'<circle cx="{mid:.1f}" cy="{y:.1f}" r="10" style="fill:var(--paper);stroke:var(--gate);stroke-width:1.8"/>'
            f'<text class="b" x="{mid:.1f}" y="{y + 4.8:.1f}" text-anchor="middle" style="fill:var(--gate)">{_esc({"⊕": "+", "−": "−"}.get(m.sign, m.sign)) if m.sign != "⊕" else ""}</text>'
            + (
                f'<path d="M{mid - 10:.1f} {y:.1f}h20M{mid:.1f} {y - 10:.1f}v20" style="stroke:var(--gate);stroke-width:1.8"/>'
                if m.sign == "⊕"
                else ""
            )
        )

    # Assertions

    def _levels(self) -> None:
        """The boxes of the assertions stand above each other if there is no room beside each other."""
        self.across = max(self.end + 8, max((t.width for t in self.tags), default=0) + 24)
        ends = list[float]()  # for each level, from below, how far it is filled
        spans_: list[list[tuple[float, float]]] = []
        for tag in sorted(self.tags, key=lambda t: -t.x):
            left = min(tag.x - 14, self.across - tag.width - 8)
            if tag.x > self.across / 2:
                left = max(8.0, min(tag.x - tag.width + 14, self.across - tag.width - 8))
            tag.left = max(8.0, left)
            a, b = tag.left - 8, tag.left + tag.width + 8
            level = next(
                (i for i, row in enumerate(spans_) if all(b < p or q < a for p, q in row)), None
            )
            if level is None:
                spans_.append([])
                level = len(spans_) - 1
            spans_[level].append((a, b))
            tag.level = level
        heights = [max(t.height for t in self.tags if t.level == i) for i in range(len(spans_))]
        self.above = sum(heights) + 12 * len(heights)
        self.heights = heights
        del ends

    def _tags(self) -> None:
        for tag in self.tags:
            y = self.top - 14 - sum(self.heights[: tag.level]) - 12 * tag.level - tag.height
            bad = {"open": " o", "checked": " c", "promise": " p"}.get(tag.cut.state, "")
            low = self.bottom - 4
            self.draw.cuts.append(
                f'<path class="cut{bad}" d="M{tag.x:.1f} {y + tag.height:.1f}V{low:.1f}"/>'
            )
            out = [
                f'<rect class="tag{bad}" x="{tag.left:.1f}" y="{y:.1f}" width="{tag.width:.1f}" height="{tag.height:.1f}" rx="7"/>'
            ]
            x = tag.left + 10
            if tag.cut.state == "proved":
                out.append(check(x + 8, y + 12, 8))
                x += 22
            out.append(
                f'<text class="cap" x="{x:.1f}" y="{y + 15.5:.1f}">{_esc(caption(tag.cut))}</text>'
            )
            for i, (which, line) in enumerate(tag.lines):
                flow = tag.cut.flows[which] if which < len(tag.cut.flows) else ""
                way = marked([], [f"way {flow}"]) if flow else ""
                out.append(
                    f'<text class="a"{way} x="{tag.left + 10:.1f}" y="{y + 33 + 17 * i:.1f}">{self.text(line)}</text>'
                )
            note = f"<title>{_esc(tag.cut.note)}</title>" if tag.cut.note else ""
            self.draw.front.append(f'<g class="t">{note}{"".join(out)}</g>')

    def is_(self, wire: str) -> str:
        """What a wire is: itself, here and outside, and a part of its register."""
        more = [r for r in wider([wire]) if r != wire]
        there = [self.outside[wire]] if wire in self.outside else []
        return marked([f"{self.scope}{wire}", *there], [f"{self.scope}{r}" for r in more])

    def text(self, line: str) -> str:
        """A text in which each name of a wire can be found."""
        return linked(line, self.results, self.scope)

    # The drawing

    def _wires(self) -> None:
        for wire in self.of.wires:
            y, start = self.y(wire.name), self.starts.get(wire.name, self.left)
            pieces = [
                (p[0], p[-1] if len(p) > 1 else self.end)
                for p in self.pieces.get(wire.name, [[start]])
            ]
            note = f"<title>{_esc(wire.note)}</title>" if wire.note else ""
            if wire.kind == "bit":
                line = f'<path class="c" d="M{start:.1f} {y - 1.7:.1f}H{self.end:.1f}M{start:.1f} {y + 1.7:.1f}H{self.end:.1f}"/>'
            else:
                thick = ' style="stroke-width:5"' if wire.kind == "block" else ""
                line = f'<path class="w" d="{"".join(f"M{a:.1f} {y:.1f}H{b:.1f}" for a, b in pieces)}"{thick}/>'
            x = start - 8 if wire.there else self.left - 8
            faint = "" if wire.there else ' style="opacity:.62"'
            self.draw.wires.append(
                f'<g class="wire"{self.is_(wire.name)}>{note}{line}'
                f'<text x="{x:.1f}" y="{y + 4.5:.1f}" text-anchor="end"{faint}>{spans(wire.label, self.results)}</text></g>'
            )

    def _bands(self) -> None:
        for band in self.of.bands:
            a, b = (f(self.y(w) for w in band.wires) for f in (min, max))
            note = f"<title>{_esc(band.note)}</title>" if band.note else ""
            self.draw.back.insert(
                0,
                f'<g>{note}<rect x="6" y="{a - 17:.1f}" width="{self.across - 12:.1f}" height="{b - a + 34:.1f}" rx="10" style="fill:var(--band)"/></g>',
            )

    def web(self, line: int, colors: Mapping[str, str]) -> str:
        """The operator on the wires before this step."""
        at = [x for x, n in self.moments if n == line] if line else [self.end]
        if not at:
            return ""
        before = [x for x, _ in self.moments if x < at[0] - 0.1]
        a, b = max(before, default=self.left - 4), at[0]
        out = "".join(
            f'<path class="web" d="M{max(a, self.starts.get(w, a)):.1f} {self.y(w):.1f}H{b:.1f}" style="stroke:var(--{LETTERS[c]})"/>'
            for w, c in colors.items()
            if w in self.row and self.starts.get(w, a) < b
        )
        if not line:  # the operator at the end, with its letters
            out += "".join(
                _pauli(self.end - 4, self.y(w), c) for w, c in colors.items() if w in self.row
            )
        return out

    def svg(self, theme: str = "both", flow: str = "") -> str:
        """The drawing. `flow` is the name of an operator whose way is colored."""
        height = self.above + 24 + self.over + 22 * self.deep + 14 + 14
        self.y0 = height
        self.draw = _Drawing()
        again = Layout.__new__(Layout)
        again.__dict__ |= {
            **self.__dict__,
            "draw": _Drawing(),
            "free": [self.left] * len(self.free),
            "starts": {w.name: self.left for w in self.of.wires if w.there},
            "pieces": {},
            "moments": [],
            "_tag": iter(self.tags),
            "first": None,
        }
        again.items(self.of.items)
        again._bands()
        again._wires()
        again._tags()
        webs = ""
        for f in self.of.flows:
            shown = "".join(again.web(n, colors) for n, (_, colors) in f.at.items())
            hidden = "" if f.name == flow else ' style="display:none"'
            webs += f'<g class="flow"{marked([f"way {f.name}", f.name])}{hidden}>{shown}</g>'
        d, low = again.draw, again.bottom + 14
        look = f"<style>{style(theme)}</style>" * bool(theme)
        return (
            f'<svg class="dg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.across:.0f} {low:.0f}" width="{self.across:.0f}" '
            f'height="{low:.0f}" role="img"><title>{_esc(self.of.title)}</title>{look}'
            f"{''.join(d.back)}{''.join(d.wires)}{webs}{''.join(d.cuts)}{''.join(d.front)}</svg>"
        )


def caption(x: Cut) -> str:
    """Where an assertion holds, and how this is known."""
    said = {
        "before": "at the beginning",
        "after": "at the end",
        "always": "in every turn",
        "circuits": "in every circuit",
        "promise": "what the theorem uses of the decoder",
        "starts": "the logical operators",
        "ends": "what they become",
    }.get(x.kind, "here")
    known = {
        "proved": ", proved by Lean",
        "open": ", not proved",
        "checked": ", not proved: every answer is checked",
    }
    return said + known.get(x.state, "")


def _pauli(x: float, y: float, letter: str) -> str:
    return (
        f'<rect x="{x - 11:.1f}" y="{y - 11:.1f}" width="22" height="22" rx="5" style="fill:var(--{LETTERS[letter]})"/>'
        f'<text class="b" x="{x:.1f}" y="{y + 4.5:.1f}" text-anchor="middle" style="fill:var(--on)">{letter}</text>'
    )


def _double(x: float, a: float, b: float) -> str:
    return f'<path class="c" d="M{x - 1.7:.1f} {a:.1f}V{b:.1f}M{x + 1.7:.1f} {a:.1f}V{b:.1f}"/>'


def check(x: float, y: float, r: float) -> str:
    """The green check mark in a circle: only for what Lean has checked."""
    return (
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" style="fill:var(--paper);stroke:var(--good);stroke-width:{r / 4.4:.1f}"/>'
        f'<path d="M{x - 0.45 * r:.1f} {y + 0.05 * r:.1f}l{0.32 * r:.1f} {0.36 * r:.1f}l{0.6 * r:.1f} {-0.72 * r:.1f}" '
        f'style="fill:none;stroke:var(--good);stroke-width:{r / 3.4:.1f};stroke-linecap:round;stroke-linejoin:round"/>'
    )


def burst(x: float, y: float, r: float, letter: str = "") -> str:
    """A star with eleven points: here an error can happen. `letter` has the operators that it can be."""
    from math import cos, pi, sin

    points = " ".join(
        f"{x + (r if i % 2 == 0 else 0.66 * r) * sin(pi * i / 11):.1f},{y - (r if i % 2 == 0 else 0.66 * r) * cos(pi * i / 11):.1f}"
        for i in range(22)
    )
    if len(letter) > 1:  # several errors can happen here: a dot in the color of each
        inside = "".join(
            f'<circle cx="{x + 4.4 * sin(2 * pi * i / len(letter)):.1f}" cy="{y - 4.4 * cos(2 * pi * i / len(letter)):.1f}" r="2.7" '
            f'style="fill:var(--{LETTERS[c]})"/>'
            for i, c in enumerate(letter)
        )
    else:
        inside = (
            f'<text class="b {letter}" x="{x:.1f}" y="{y + 4.3:.1f}" text-anchor="middle" style="font-size:12px">{letter}</text>'
            * bool(letter)
        )
    return f'<polygon points="{points}" style="fill:var(--noisefill);stroke:var(--noise);stroke-width:1.4"/>{inside}'


__all__ = ["Layout", "Wire", "caption", "check", "style"]
