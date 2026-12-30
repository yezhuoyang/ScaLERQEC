"""The graph that a decoder sees: a circle for each detector, and a line for each error that flips one or two of them.

A line that also flips the logical value is broad and has the letter L. An error with more than two detectors is a square with a line to each of
them, and an error with one detector ends at the boundary. What can go wrong in a circuit is said first: an error that no detector sees, two
errors that look the same but differ in L, and a detector that no error flips.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any

import numpy as np

from ..language.shown import many
from ..QEC.layout import draw
from ._links import esc as _esc
from ._links import marked, wider
from ._svg import spans, style, titled, width

Point = tuple[float, float]
Box = tuple[float, float, float, float]
BEND = 26
"""How far the second line between the same two detectors is bent."""
NAMED = 14
"""With at most so many errors, each one has its name in the picture."""
LINES = 3000
"""Of a larger graph, only a part is drawn."""


@dataclass(frozen=True)
class Error:
    """All errors that flip the same.

    Attributes:
        detectors: The detectors that they flip.
        values: The logical values that they flip.
        rate: How likely it is, as a number or as a text such as ``2·p``.
        names: What can happen in the circuit, such as ``X(q[0])``.
        towards: For one detector: the place of the qubit, if it is known.
    """

    detectors: tuple[int, ...]
    values: tuple[int, ...] = ()
    rate: float | str = ""
    names: tuple[str, ...] = ()
    towards: Point | None = None


@dataclass(frozen=True)
class Graph:
    """What the decoder gets.

    Attributes:
        names: A name for each detector.
        errors: The lines.
        places: Where the detectors stand, if this is known.
        values: Names for the logical values.
        around: On a torus: how far it is once around, to the right and down.
        noise: What the errors are, if it is no surprise that some detectors are never flipped.
        note: What is left out.
    """

    names: tuple[str, ...]
    errors: tuple[Error, ...]
    places: Mapping[int, Point] = field(default_factory=dict)
    values: tuple[str, ...] = ("L",)
    around: Point | None = None
    noise: str = ""
    note: str = ""

    @property
    def flipped(self) -> list[int]:
        """The detectors that some error flips, or all if there is none."""
        some = {d for e in self.errors for d in e.detectors}
        return sorted(some) or [*range(len(self.names))]

    def strange(self) -> list[str]:
        """What a person should look at first."""
        out = list[str]()
        for e in self.errors:
            if not e.detectors and e.values:
                out.append(f"No detector sees {_what(e)}, and it flips {self.of(e.values)}")
        same: dict[tuple[int, ...], list[Error]] = {}
        for e in self.errors:
            if e.detectors:
                same.setdefault(e.detectors, []).append(e)
        twins = [some for some in same.values() if len(some) > 1]
        for some in twins[:3]:
            at = ", ".join(self.names[d] for d in some[0].detectors)
            out.append(
                f"Two kinds of errors flip {at}, and only one of them flips {self.of((*some[0].values, *some[1].values)[:1])}"
            )
        if len(twins) > 3:
            out.append(f"The same for {len(twins) - 3} other sets of detectors")
        if (never := self.never) and not self.noise:
            out.append(f"No error flips {never}")
        return out

    @property
    def never(self) -> str:
        """The detectors that no error flips."""
        some = {*self.flipped}
        never = [name for i, name in enumerate(self.names) if i not in some]
        return ", ".join(never[:6]) + ", …" * (len(never) > 6)

    def of(self, values: Sequence[int]) -> str:
        return " and ".join(self.values[v] for v in dict.fromkeys(values))


def _what(e: Error) -> str:
    return " or ".join(e.names[:3]) if e.names else f"an error with probability {_rate(e.rate)}"


def _rate(p: float | str) -> str:
    return p if isinstance(p, str) else f"{p:.2g}"


def of_model(model: Any) -> Graph:
    """The graph of a ``stim.DetectorErrorModel``. An error that is decomposed gives a line for each of its parts, as decoders for graphs take it."""
    chances: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
    for line in model.flattened():
        if line.type != "error":
            continue
        parts: list[tuple[set[int], set[int]]] = [(set(), set())]
        for target in line.targets_copy():
            if target.is_separator():
                parts.append((set(), set()))
            else:
                parts[-1][not target.is_relative_detector_id()].symmetric_difference_update(
                    {target.val}
                )
        p = line.args_copy()[0]
        for dets, values in parts:
            key = tuple(sorted(dets)), tuple(sorted(values))
            q = chances.get(key, 0.0)
            chances[key] = p * (1 - q) + q * (1 - p)
    found = model.get_detector_coordinates()
    n = model.num_detectors
    places = {}
    if n and all(len(found.get(i, ())) >= 2 for i in range(n)):
        places = _flat([found[i] for i in range(n)])
    names = (
        tuple(f"L{i}" for i in range(model.num_observables))
        if model.num_observables > 1
        else ("L",)
    )
    return Graph(
        tuple(f"D{i}" for i in range(n)),
        tuple(Error(d, v, p) for (d, v), p in chances.items()),
        places,
        names,
    )


def part(of: Graph, most: int = LINES) -> Graph:
    """The graph, or the errors on its first detectors if it has more lines than one can look at."""
    if len(of.errors) <= most:
        return of
    ends = sorted(max(e.detectors) for e in of.errors if e.detectors)
    last = ends[min(most, len(ends) - 1)]
    some = tuple(e for e in of.errors if all(d < last for d in e.detectors))
    note = f"Here are the first {last} of {len(of.names)} detectors"
    return replace(of, errors=some, note=note)


def play(of: Graph) -> dict[str, Any]:
    """What a page needs to show what errors flip, without a decoder."""
    edges = [[[*e.detectors], [*e.values]] for e in of.errors]
    errors = [
        {"name": e.names[0] if e.names else f"error {i}", "on": f"error {i}", "d": d, "v": v}
        for i, (e, (d, v)) in enumerate(zip(of.errors, edges, strict=True))
    ]
    return {
        "detectors": [*of.names],
        "values": [*of.values],
        "errors": errors,
        "edges": edges,
        "begin": [],
    }


def _flat(coords: Sequence[Sequence[float]]) -> dict[int, Point]:
    """Places in the plane. The last coordinate is the time: each round stands a little further to the right and above, as if one looked from the side."""
    xy = np.array([[*c[:2], c[2] if len(c) > 2 else 0.0] for c in coords], float)
    for i in range(3):
        steps = np.diff(np.unique(np.round(xy[:, i], 6)))
        if len(steps):
            xy[:, i] = (xy[:, i] - xy[:, i].min()) / steps.min()
    x, y, t = xy.T
    if np.ptp(y) == 0:  # a repetition code: place and time
        return {i: (float(a), float(b)) for i, (a, b) in enumerate(zip(x, t, strict=True))}
    if np.ptp(x) == 0:
        return {i: (float(a), float(b)) for i, (a, b) in enumerate(zip(y, t, strict=True))}
    return {
        i: (float(a + 0.38 * c), float(b - 0.62 * c))
        for i, (a, b, c) in enumerate(zip(x, y, t, strict=True))
    }


def _placed(of: Graph) -> dict[int, Point]:
    """The places of the detectors that errors flip. Parts of the graph that have nothing to do with each other stand side by side."""
    shown = of.flipped
    number = {d: i for i, d in enumerate(shown)}
    links = [(number[a], number[b]) for e in of.errors for a, b in pairwise(e.detectors)]
    if len(of.places) == len(of.names):
        at = {d: of.places[d] for d in shown}
    else:
        every = [
            (number[a], number[b])
            for e in of.errors
            for i, a in enumerate(e.detectors)
            for b in e.detectors[:i]
        ]
        xy = draw(len(shown), np.array(every, np.int64).reshape(-1, 2), [*range(len(shown))])
        at = {d: (float(1.3 * x), float(1.3 * y)) for d, (x, y) in zip(shown, xy, strict=True)}
    parts = _parts(len(shown), links)
    if not 1 < len(parts) < 5 or min(map(len, parts)) < 3:
        return at
    left = 0.0
    for part in parts:
        some = [shown[i] for i in part]
        low = min(at[d][0] for d in some)
        size = of.around[0] if of.around else max(at[d][0] for d in some) - low
        for d in some:
            at[d] = at[d][0] - low * (not of.around) + left, at[d][1]
        left += size + 2.2
    return at


def _parts(n: int, links: Iterable[tuple[int, int]]) -> list[list[int]]:
    """The numbers in each part of a graph, the parts in the order of their first one."""
    of = [*range(n)]

    def first(i: int) -> int:
        while of[i] != i:
            of[i] = i = of[of[i]]
        return i

    for a, b in links:
        a, b = sorted((first(a), first(b)))
        of[b] = a
    out: dict[int, list[int]] = {}
    for i in range(n):
        out.setdefault(first(i), []).append(i)
    return [*out.values()]


@dataclass(frozen=True)
class Label:
    """The name of an error in the picture, and a line that says what it flips: left, top, right and bottom of its box."""

    words: tuple[str, ...]
    box: Box


def _mean(points: Sequence[Point]) -> Point:
    return sum(x for x, _ in points) / len(points), sum(y for _, y in points) / len(points)


class Drawing:
    """The picture of a graph."""

    def __init__(self, of: Graph, lit: Iterable[int] = (), happened: Iterable[int] = ()) -> None:
        self.of, self.lit, self.happened = of, {*lit}, {*happened}
        self.at = _placed(of)
        named = len(of.errors) <= NAMED and any(e.names for e in of.errors)
        self.named = named
        points = [*self.at.values()] or [(0.0, 0.0)]
        middle = tuple(sum(p[i] for p in points) / len(points) for i in (0, 1))
        self.ends: dict[int, Point] = {}
        used: dict[tuple[int, int], int] = {}
        beside: dict[int, list[int]] = {}
        for e in of.errors:
            for d in e.detectors:
                beside.setdefault(d, []).extend(o for o in e.detectors if o != d)
        for i, e in enumerate(of.errors):
            if len(e.detectors) != 1:
                continue
            x, y = self.at[e.detectors[0]]
            if e.towards:
                u, v = e.towards[0] - x, e.towards[1] - y
            else:
                near = [self.at[d] for d in beside.get(e.detectors[0], ())]
                u, v = (
                    (sum(x - a for a, _ in near), sum(y - b for _, b in near))
                    if near
                    else (x - middle[0], y - middle[1])
                )
            size = math.hypot(u, v) or 1.0
            u, v = (u / size, v / size) if math.hypot(u, v) > 1e-6 else (0.0, -1.0)
            turn = 0.6 * used.get(key := (e.detectors[0], round(4 * math.atan2(v, u))), 0)
            used[key] = used.get(key, 0) + 1
            u, v = u * math.cos(turn) - v * math.sin(turn), u * math.sin(turn) + v * math.cos(turn)
            far = 0.9 if named else 0.6
            self.ends[i] = (x + far * u, y + far * v)
        every = [*points, *self.ends.values()]
        xs, ys = ([p[i] for p in every] for i in (0, 1))
        across, down = max(xs) - min(xs), max(ys) - min(ys)
        self.step = min(110.0 if named else 62.0, 900 / max(across, 1), 560 / max(down, 1))
        self.pad = 34.0
        self.corner = min(xs), min(ys)
        self.wide = across * self.step + 2 * self.pad
        self.high = down * self.step + 2 * self.pad
        self.r = min(17.0 if named else 12.0, 0.3 * self.step)
        self.moved = (0.0, 0.0)
        self.labels = self._labels() if named else {}
        boxes = [x.box for x in self.labels.values()]
        if boxes:  # room for the names at the border
            left = max(0.0, 6 - min(x[0] for x in boxes))
            top = max(0.0, 6 - min(x[1] for x in boxes))
            self.wide = max(self.wide, max(x[2] for x in boxes) + 6) + left
            self.high = max(self.high, max(x[3] for x in boxes) + 6) + top
            self.moved = left, top

    def xy(self, p: Point) -> Point:
        return (
            (p[0] - self.corner[0]) * self.step + self.pad + self.moved[0],
            (p[1] - self.corner[1]) * self.step + self.pad + self.moved[1],
        )

    def way(self, i: int, side: int = 0) -> list[Point]:
        """The line of an error with one or two detectors as points, a little bent if `side` says so."""
        e = self.of.errors[i]
        ends = [self.xy(self.at[d]) for d in e.detectors]
        if len(ends) == 1:
            ends.append(self.xy(self.ends[i]))
        (a, b), (c, d) = ends
        size = math.hypot(c - a, d - b) or 1.0
        x = (a + c) / 2 + BEND * side * (b - d) / size
        y = (b + d) / 2 + BEND * side * (c - a) / size
        return [
            (
                (1 - t) ** 2 * a + 2 * t * (1 - t) * x + t * t * c,
                (1 - t) ** 2 * b + 2 * t * (1 - t) * y + t * t * d,
            )
            for t in (k / 10 for k in range(11))
        ]

    def _labels(self) -> dict[int, Label]:
        """A place for the name of each error, beside its line and away from the circles, the other lines and the other names."""
        out, sides, seen = dict[int, Label](), dict[int, int](), dict[tuple[int, ...], int]()
        lines = dict[int, list[list[Point]]]()
        for i, e in enumerate(self.of.errors):
            sides[i] = seen.get(e.detectors, 0)
            seen[e.detectors] = sides[i] + 1
            if len(e.detectors) in (1, 2) and not self.other(e):
                lines[i] = [self.way(i, sides[i])]
            elif len(e.detectors) > 2:
                points = [self.xy(self.at[d]) for d in e.detectors]
                middle = _mean(points)
                lines[i] = [
                    [
                        (middle[0] + t * (x - middle[0]), middle[1] + t * (y - middle[1]))
                        for t in (k / 6 for k in range(7))
                    ]
                    for x, y in points
                ]
        nodes = [self.xy(p) for p in self.at.values()]
        dots = [(i, p) for i, some in lines.items() for way in some for p in way]
        for i, some in lines.items():
            if not (e := self.of.errors[i]).names:
                continue
            words = [e.names[0] + ", …" * (len(e.names) > 1)]
            words += [f"flips {self.of.of(e.values)}"] * bool(e.values)
            w, h = max(width(x, 11) for x in words) + 4, 15.0 * len(words)
            places = list[tuple[float, Point]]()
            if len(some) > 1:
                x, y = some[0][0]
                for k in range(16):
                    u, v = math.cos(math.pi * k / 8), math.sin(math.pi * k / 8)
                    far = 8 + abs(u) * w / 2 + abs(v) * h / 2
                    places.append((0.0, (x + far * u, y + far * v)))
            else:
                for k in range(1, 10):
                    (a, b), (x, y), (c, d) = some[0][k - 1 : k + 2]
                    size = math.hypot(c - a, d - b) or 1.0
                    u, v = (b - d) / size, (c - a) / size
                    far = 5 + abs(u) * w / 2 + abs(v) * h / 2
                    places += [
                        (abs(k - 5) / 4, (x + s * far * u, y + s * far * v)) for s in (1, -1)
                    ]
            best = min(
                (
                    self._cost(i, (x - w / 2, y - h / 2, x + w / 2, y + h / 2), nodes, dots, out)
                    + c,
                    k,
                )
                for k, (c, (x, y)) in enumerate(places)
            )
            x, y = places[best[1]][1]
            out[i] = Label(tuple(words), (x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        return out

    def _cost(
        self,
        i: int,
        box: Box,
        nodes: Sequence[Point],
        dots: Sequence[tuple[int, Point]],
        there: Mapping[int, Label],
    ) -> float:
        """How much a name in this box would hide."""
        a, b, c, d = box
        out = 0.0
        for x, y in nodes:
            near = math.hypot(x - min(max(x, a), c), y - min(max(y, b), d))
            out += 20 * (near < self.r + 1)
        for j, (x, y) in dots:
            out += (3 if i == j else 4) * (a - 2 < x < c + 2 and b < y < d)
        for other in there.values():
            u, v, w, z = other.box
            out += 12 * (a < w and u < c and b < z and v < d)
        return out

    def line(self, i: int, e: Error, side: int) -> str:
        """An error as a line. `side` moves one of two lines between the same detectors."""
        color, broad = ("open", 4.2) if e.values else ("wire", 1.8)
        if i in self.happened:
            color, broad = "noise", 5.5
        look = f'style="stroke:var(--{color});stroke-width:{broad};fill:none;stroke-linecap:round"'
        says = f"{', '.join(e.names[:6]) or 'An error'}{', …' * (len(e.names) > 6)}\nprobability {_rate(e.rate)}"
        says += f"\nflips {', '.join(self.of.names[d] for d in e.detectors) or 'no detector'}"
        says += f" and {self.of.of(e.values)}" * bool(e.values)
        points = [self.xy(self.at[d]) for d in e.detectors]
        out = [f"<title>{_esc(says)}</title>"]
        if len(points) == 1:
            points.append(self.xy(self.ends[i]))
            x, y = points[1]
            out.append(
                f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" style="fill:var(--{color})"/>'
            )
        if len(points) == 2 and (far := self.other(e)):  # around the torus: one half at each end
            for (a, b), (c, d) in zip(points, far, strict=True):
                half = f"M{a:.1f} {b:.1f}L{(a + c) / 2:.1f} {(b + d) / 2:.1f}"
                out.append(
                    f'<path d="{half}" {look}/><path d="{half}" style="stroke:transparent;stroke-width:14"/>'
                )
        elif len(points) == 2:
            (a, b), (c, d) = points
            size = math.hypot(c - a, d - b) or 1.0
            x = (a + c) / 2 + BEND * side * (b - d) / size
            y = (b + d) / 2 + BEND * side * (c - a) / size
            out.append(f'<path d="M{a:.1f} {b:.1f}Q{x:.1f} {y:.1f} {c:.1f} {d:.1f}" {look}/>')
            out.append(
                f'<path d="M{a:.1f} {b:.1f}L{c:.1f} {d:.1f}" style="stroke:transparent;stroke-width:14"/>'
            )
        elif len(points) > 2:
            x, y = (sum(p[i] for p in points) / len(points) for i in (0, 1))
            out += [f'<path d="M{x:.1f} {y:.1f}L{a:.1f} {b:.1f}" {look}/>' for a, b in points]
            out.append(
                f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" rx="2" style="fill:var(--{color})"/>'
            )
        if label := self.labels.get(i):
            left, top, right, _ = label.box
            for k, word in enumerate(label.words):
                out.append(
                    f'<text class="{"b sm bad" if k else "sm"}" x="{(left + right) / 2 + self.moved[0]:.1f}" y="{top + self.moved[1] + 11 + 15 * k:.1f}" '
                    f'text-anchor="middle">{_esc(word) if k else spans(word)}</text>'
                )
        touches = [self.of.names[d] for d in e.detectors] + [self.of.values[v] for v in e.values]
        for name in e.names:  # the qubits of X(q[0])
            touches += wider(name.partition("(")[2].rstrip(")").split(", "))
        return f'<g class="e" data-error="{i}"{marked(e.names or [f"error {i}"], touches)}>{"".join(out)}</g>'

    def other(self, e: Error) -> list[Point]:
        """For an error across the border of the torus: where each end sees the other one."""
        if not self.of.around or len(e.detectors) != 2:
            return []
        a, b = (self.at[d] for d in e.detectors)
        by = [w * round((v - u) / w) for u, v, w in zip(a, b, self.of.around, strict=True)]
        if not any(by):
            return []
        return [self.xy((b[0] - by[0], b[1] - by[1])), self.xy((a[0] + by[0], a[1] + by[1]))]

    def node(self, i: int) -> str:
        x, y = self.xy(self.at[i])
        on, name = i in self.lit, self.of.names[i]
        fits = width(name, 11) < 2 * self.r - 2
        fill = "var(--measure)" if on else "var(--measurefill)"
        text = (
            f'<text class="sm" x="{x:.1f}" y="{y + 4:.1f}" text-anchor="middle" style="fill:var(--{"on" if on else "ink"})">{_esc(name)}</text>'
            if fits
            else ""
        )
        return (
            f'<g class="d" data-detector="{i}"{marked([name], [x for x in wider([name]) if x != name])}><title>{_esc(name)}{": it is flipped" if on else ""}</title><circle cx="{x:.1f}" cy="{y:.1f}" r="{self.r if fits else min(self.r, 7):.1f}" '
            f'style="fill:{fill};stroke:var(--measure);stroke-width:1.6"/>{text}</g>'
        )

    def body(self) -> str:
        seen: dict[tuple[int, ...], int] = {}
        out = []
        for i, e in enumerate(self.of.errors):
            if e.detectors:
                side = seen.get(e.detectors, 0)
                seen[e.detectors] = side + 1
                out.append(self.line(i, e, side))
        return "".join(out) + "".join(map(self.node, self.at))

    def says(self) -> list[str]:
        """How large it is, in one line."""
        of = self.of
        large = sum(len(e.detectors) > 2 for e in of.errors)
        lines = [f"{many(len(of.flipped), 'detector')}, {many(len(of.errors), 'kind')} of errors"]
        if any(e.values for e in of.errors):
            lines[0] += f". Those in red also flip {of.of(range(len(of.values)))}"
        if of.note:
            lines.append(of.note)
        if of.noise and of.never:
            lines.append(f"{of.noise} never flips {of.never}")
        if large:
            lines.append(
                f"{many(large, 'error')} with more than two detectors: a decoder for graphs needs them in parts"
            )
        return lines


def svg(drawing: Drawing, title: str, theme: str = "both") -> str:
    """The graph, with what is strange about it above."""
    of, lines, y = drawing.of, [], 24.0
    head = f'<text class="b" x="20" y="{y}" style="font-size:15px">{titled(title)}</text>'
    wide = max(drawing.wide, 30 + width(title, 15))
    for text in of.strange():
        y += 24
        lines.append(
            f'<g><path d="M20 {y + 1:.0f}l7 -12l7 12z" style="fill:var(--open)"/><text class="bad" x="40" y="{y:.0f}">{_esc(text)}</text></g>'
        )
        wide = max(wide, 60 + width(text))
    y += 8
    body = f'<g transform="translate(0 {y:.0f})">{drawing.body()}</g>'
    y += drawing.high
    for text in drawing.says():
        y += 16
        lines.append(f'<text class="cap" x="20" y="{y:.0f}">{_esc(text)}</text>')
        wide = max(wide, 40 + 0.88 * width(text, 11))
    look = f"<style>{style(theme)}</style>" * bool(theme)
    return (
        f'<svg class="dg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {wide:.0f} {y + 14:.0f}" width="{wide:.0f}" height="{y + 14:.0f}" role="img">'
        f"<title>{_esc(title)}</title>{look}{head}{''.join(lines)}{body}</svg>"
    )
