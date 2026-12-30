"""A circuit with many qubits: each time step is a picture in which the qubits stand where they are, and rounds stand in a frame.

One line for each qubit is easy to read for a few of them. With more, the gates hide each other. So here each picture has all qubits, and the
gates, measurements and errors of one step. The places come from the circuit (``QUBIT_COORDS``), or else they are found: from the checks if
some qubits measure others, and from the gates otherwise.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any

import numpy as np
import stim

from ..language import clifford as c
from ..language.shown import many
from ._links import esc, linked, marked, wider
from ._model import Cut, Frame, Item, Op
from ._places import Places, Point, arrange
from ._svg import LETTERS, burst, caption, check, style, titled, width
from ._text import KETS, walk

WIDE = 1180
STEPS, IN_ALL = 14, 40
"""So many pictures has a round at most, and the whole circuit."""
SAID = 12
"""Of a longer assertion only so many lines are shown."""
APART = 900
"""With more qubits, one that no gate uses has no name on the picture."""
COVERED = 4.0
"""If the products that a step measures cover the picture more often than this, each one is shown only under the mouse."""


# Where the qubits are


def coordinates(lines: Iterable[Any]) -> dict[str, Point]:
    """What a circuit says with ``QUBIT_COORDS``."""
    known = dict[str, Point]()
    for x, _ in walk(lines):
        if isinstance(x, c.Operation) and x.name == "QUBIT_COORDS":
            at = [float(str(v)) for v in x.arguments]
            place = at[0], at[1] if len(at) > 1 else 0.0
            known |= {f"{t.number}": place for t in x.targets if isinstance(t, c.Qubit)}
    return known


SEES = {"dot": "Z", "⊕": "X", "X": "X", "Y": "Y", "Z": "Z"}
"""What a check asks about a qubit, by the sign that a gate has on it."""


def places(
    items: Iterable[Item], names: Sequence[str], known: Mapping[str, Point], flat: bool = False
) -> Places:
    """A place for each of these qubits. For some of them it can be known. A circuit that is `flat` is not on a torus, although some gates go far."""
    pairs, checks = Counter[tuple[str, str]](), dict[str, dict[str, str]]()
    measured, first, last = Counter[str](), dict[str, int](), 0
    products = dict[tuple[tuple[str, str], ...], None]()
    number = {q: i for i, q in enumerate(names)}

    def go(some: Iterable[Item], loop: bool) -> None:
        nonlocal last
        for x in some:
            if isinstance(x, Frame):
                go(x.items, loop or x.kind == "loop")
            elif isinstance(x, Op) and x.kind in ("gate", "measure"):
                on = [(m.wire, m.sign) for m in x.marks if m.wire in number and m.sign in SEES]
                if x.kind == "measure" and len(on) > 1:
                    products[tuple(sorted(on))] = None
                elif x.kind == "measure" and on:
                    measured[on[0][0]] += 1 + loop
                    last = x.line
                    first.setdefault(on[0][0], x.line)
                elif len(on) == 2:
                    (a, u), (b, v) = on
                    pairs[a, b] += 1
                    checks.setdefault(a, {})[b] = SEES[v]
                    checks.setdefault(b, {})[a] = SEES[u]

    go(items, False)
    never = [q for q in checks if not measured[q]]
    asks = {q for q in checks if measured[q] and (never or measured[q] > 1 or first[q] < last)}
    data = [q for q in names if q not in asks]
    code = asks and all(b not in asks for a in asks for b in checks[a])
    if all(q in known for q in names) and len({known[q] for q in names}) == len(names):
        at = tuple(known[q] for q in names)
        xs, ys = ([p[i] for p in at] for i in (0, 1))
        across, down = max(xs) - min(xs), max(ys) - min(ys)
        # a long strip is no picture of a code whose checks go far
        if not code or len(at) < 60 or max(across, down) < 4 * min(across, down):
            far = [] if flat else [(known[a], known[b]) for a, b in pairs]
            return Places(at, _around(at, far))
    if code:
        return _with_checks([*asks], [checks[a] for a in asks], data, number)
    if products and not pairs:
        return arrange([{number[q]: k for q, k in p} for p in products], len(names))
    links = [(number[a], number[b]) for a, b in pairs]
    links += [(number[a], number[b]) for p in products for (a, _), (b, _) in pairwise(p)]
    if not links or len(names) > APART:
        return _row(len(names))
    from ..QEC.layout import draw

    xy = draw(len(names), np.array(links, np.int64), [*range(len(names))])
    return Places(tuple((float(x), float(y)) for x, y in xy), kind="graph")


def _around(at: Sequence[Point], pairs: Sequence[tuple[Point, Point]]) -> Point | None:
    """The size of the torus, if many gates go from one side of the picture to the other one."""
    size = []
    if not pairs:
        return None
    for i in (0, 1):
        some = sorted({p[i] for p in at})
        if len(some) < 3:
            return None
        size.append(some[-1] - some[0] + min(b - a for a, b in pairwise(some)))
    far = [max(abs(a[i] - b[i]) / size[i] for i in (0, 1)) > 0.55 for a, b in pairs]
    return (size[0], size[1]) if sum(far) > 0.04 * len(far) else None


def _row(n: int) -> Places:
    side = max(1, math.ceil(math.sqrt(1.6 * n))) if n > 12 else n
    return Places(tuple((float(i % side), float(i // side)) for i in range(n)), kind="grid")


def _middle(found: Places, points: Sequence[Point]) -> Point:
    """The middle of a check. One with two qubits on a lattice stands outside, like the half circle of its face."""
    x, y = (sum(p[i] for p in points) / len(points) for i in (0, 1))
    if len(points) == 2 and found.kind == "lattice":
        (a0, b0), (a1, b1) = points
        xs, ys = ([p[i] for p in found.at] for i in (0, 1))
        mx, my = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        nx, ny = b0 - b1, a1 - a0
        if min(ys) < max(ys) and nx * (x - mx) + ny * (y - my) < 0:
            nx, ny = -nx, -ny
        if min(ys) < max(ys):
            x, y = x + 0.5 * nx, y + 0.5 * ny
    return x, y


def beside(
    circuit: Any,
    qubits: Sequence[int],
    own: Mapping[int, int],
    found: Places,
    checks: Sequence[Iterable[int]],
) -> Places:
    """The places of the qubits of a circuit around one block of a code.

    The block stands as in the picture of its code. Each other qubit stands in the middle of the check that it asks, or of those that it has a gate with.
    A qubit with only one such partner, as in a cat state, stands between it and the others of its check.

    Args:
        circuit: The ``stim.Circuit``.
        qubits: The qubits that get a place.
        own: Which qubit of the code each qubit of the block is.
        found: The picture of the code.
        checks: The qubits of each check of the code.
    """
    with_ = dict[int, dict[int, None]]()
    for op in circuit.flattened():
        if stim.gate_data(op.name).is_two_qubit_gate and stim.gate_data(op.name).is_unitary:
            for a, b in op.target_groups():
                if a.is_qubit_target and b.is_qubit_target:
                    with_.setdefault(a.value, {})[b.value] = None
                    with_.setdefault(b.value, {})[a.value] = None
    sites = {frozenset(c): i for i, c in enumerate(checks)} if found.sites else {}
    at, taken = dict[int, Point](), {(round(x, 2), round(y, 2)) for x, y in found.at}
    data = {q: [own[r] for r in with_.get(q, ()) if r in own] for q in qubits if q not in own}

    def put(q: int, place: Point) -> None:
        x, y = place
        while (round(x, 2), round(y, 2)) in taken:
            x, y = x + 0.28, y + 0.28
        taken.add((round(x, 2), round(y, 2)))
        at[q] = x, y

    for q, asks in data.items():
        if (i := sites.get(frozenset(asks))) is not None:
            put(q, found.sites[i])
        elif len(asks) > 1:
            put(q, _middle(found, found.near(asks)))
        elif asks:
            others = [i for r in with_[q] for i in data.get(r, ()) if i != asks[0]]
            here = found.at[asks[0]]
            some = [here, *found.near(others, here)] if others else [here]
            x, y = (sum(p[i] for p in some) / len(some) for i in (0, 1))
            put(q, (0.6 * here[0] + 0.4 * x, 0.6 * here[1] + 0.4 * y))
    waits = [q for q in data if q not in at]
    for q in waits:  # it meets only qubits that are not in the block
        if near := [at[r] for r in with_.get(q, ()) if r in at]:
            put(q, (sum(x for x, _ in near) / len(near), sum(y for _, y in near) / len(near)))
    below = max(y for _, y in (*found.at, *at.values())) + 1
    first = min(x for x, _ in found.at)
    for i, q in enumerate(q for q in waits if q not in at):
        put(q, (first + i, below))
    places = tuple(found.at[own[q]] if q in own else at[q] for q in qubits)
    return Places(places, found.around, found.kind, found.local)


def _with_checks(
    asks: Sequence[str],
    checks: Sequence[Mapping[str, str]],
    data: Sequence[str],
    number: Mapping[str, int],
) -> Places:
    """The data qubits stand as in the picture of their code, and each other one in the middle of those that it asks."""
    small = {q: i for i, q in enumerate(data)}
    of = [{small[q]: k for q, k in x.items()} for x in checks]
    found = arrange(of, len(data))
    at = [(0.0, 0.0)] * len(number)
    for q, i in small.items():
        at[number[q]] = found.at[i]
    taken = {(round(x, 2), round(y, 2)) for x, y in found.at}
    for k, a in enumerate(asks):
        if found.sites:
            x, y = found.sites[k]
        else:
            x, y = _middle(found, found.near([*of[k]]))
        while (round(x, 2), round(y, 2)) in taken:
            x, y = x + 0.28, y + 0.28
        taken.add((round(x, 2), round(y, 2)))
        at[number[a]] = x, y
    return Places(tuple(at), found.around, found.kind, found.local)


@dataclass(frozen=True)
class Board:
    """The qubits of a circuit whose program is known: their names there, and where they stand. The circuit can have more of them.

    Attributes:
        names: The name of each qubit in the program, by its number in the circuit: ``{"3": "q[3]"}``.
        at: Their places, in the same order.
    """

    names: Mapping[str, str]
    at: Places


# The steps


@dataclass
class Section:
    """What stands in one frame, or between two of them."""

    title: str
    loop: bool = False
    steps: list[list[Op]] = field(default_factory=list)


def timed(items: Iterable[Item]) -> bool:
    """Whether the circuit says itself with ``TICK`` what happens at the same time."""
    return any(
        x.kind == "tick" if isinstance(x, Cut) else isinstance(x, Frame) and timed(x.items)
        for x in items
    )


def _early(ops: Sequence[Op]) -> list[list[Op]]:
    """Each operation in the first step in which its qubits and bits are free."""
    steps, last = list[list[Op]](), dict[str, int]()
    for x in ops:
        on = [m.text if m.sign == "bit" and "[" in m.text else m.wire for m in x.marks]
        at = max((last.get(w, 0) for w in on), default=0)
        if x.kind != "noise" or not at:  # an error is shown with the step before it
            at += 1
        last.update(dict.fromkeys(on, at))
        steps += [[] for _ in range(at - len(steps))]
        steps[at - 1].append(x)
    return steps


def _together(a: Op, b: Op) -> bool:
    """Whether these are products such as X₀X₁ and X₁X₂ that one line measures: they are one step."""
    signs = [{m.sign for m in x.marks if m.sign != "bit"} for x in (a, b)]
    return (
        a.kind == b.kind == "measure"
        and a.line == b.line
        and signs[0] == signs[1]
        and all(sum(m.sign != "bit" for m in x.marks) > 1 for x in (a, b))
    )


def sections(items: Iterable[Item], title: str = "", ticks: bool = True) -> Iterator[Section]:
    """The parts of the circuit, each with its time steps. Without ``ticks``, every operation is drawn as early as it can happen."""
    now, there = Section(title), False
    step, busy = list[Op](), dict[str, Op]()

    def close() -> None:
        nonlocal step, busy
        if any(x.kind != "set" for x in step):
            now.steps += [step] if ticks else _early(step)
        step, busy = [], {}

    for x in items:
        if isinstance(x, Cut):
            if x.kind == "tick":
                close()
        elif isinstance(x, Frame):
            close()
            if now.steps:
                yield now
            there = True
            label = x.label if x.kind in ("loop", "if") else x.label or x.kind
            for i, inner in enumerate(sections(x.items, label, ticks)):
                inner.loop = True
                yield inner if i == 0 else Section(f"{inner.title}, further", True, inner.steps)
            now = Section("then")
        elif not ticks:
            step += [x] * (x.kind not in ("set", "answer"))
        elif x.kind not in ("set", "answer"):
            on = [m.wire for m in x.marks if m.sign != "bit"]
            before = [busy[w] for w in on if w in busy and x.kind != "noise"]
            before = [b for b in before if not _together(b, x)]
            # to measure and to prepare can be one step
            if any((b.kind, x.kind, b.says) != ("measure", "prepare", x.says) for b in before):
                close()
            step.append(x)
            if x.kind != "noise":
                busy.update(dict.fromkeys(on, x))
    close()
    if now.steps or not there:
        yield now


def _merged(steps: list[list[Op]]) -> list[list[Op]]:
    """Errors before a step are shown with it, unless they are on the qubits that it uses."""
    out = list[list[Op]]()
    for step in steps:
        noise = all(x.kind == "noise" for x in step)
        last = out[-1] if out else None
        if noise and last and len(step) < 4:
            last += step
        else:
            out.append([*step])
    return out


# The drawing


class Steps:
    """The pictures of all steps."""

    def __init__(
        self,
        at: Places,
        qubits: Sequence[str],
        page: str = "main",
        names: Mapping[str, str] | None = None,
    ) -> None:
        self.page, self.places, self.names = page, at, names or {}
        self.at = dict(zip(qubits, at.at, strict=True))
        self.number = {q: i for i, q in enumerate(qubits)}
        xs, ys = ([p[i] for p in at.at] for i in (0, 1))
        self.corner = min(xs), min(ys)
        size = max(xs) - min(xs), max(ys) - min(ys)
        near = _nearest(at.at)
        n = len(qubits)
        most = 250 if n <= 60 else 340 if n <= 110 else 515
        self.scale = min(40 / near, most / max(*size, 1e-9))
        if n > 60 and near * self.scale < 5:
            self.scale = min(5 / near, 1100 / max(*size, 1e-9))
        self.r = max(1.2, min(10.0, 0.34 * near * self.scale))
        self.pad = 1.5 * self.r + 6
        self.wide = size[0] * self.scale + 2 * self.pad
        self.high = size[1] * self.scale + 2 * self.pad
        self.crowded = False
        self.around = at.around
        if at.around:  # half a step on each side belongs to the torus, and nothing else is shown
            half = 0.5 * near
            self.corner = self.corner[0] - half, self.corner[1] - half
            self.wide, self.high = (v * self.scale + 2 * self.pad for v in at.around)

    def xy(self, wire: str) -> Point:
        return self.of(self.at[wire])

    def of(self, p: Point) -> Point:
        return (
            (p[0] - self.corner[0]) * self.scale + self.pad,
            (p[1] - self.corner[1]) * self.scale + self.pad,
        )

    def ground(self) -> str:
        """All qubits."""
        r = self.r
        if len(self.at) > 160:
            line = "".join("M{:.1f} {:.1f}h0".format(*self.xy(w)) for w in self.at)
            return f'<path d="{line}" style="stroke:var(--wire);stroke-opacity:.4;stroke-width:{max(1.0, 0.9 * r):.1f};stroke-linecap:round"/>'
        out = []
        for w in self.at:
            x, y = self.xy(w)
            name = self.names.get(w, w)
            short = name.partition("[")[2].rstrip("]") or name
            text = (
                f'<text class="sm" x="{x:.1f}" y="{y + 3.4:.1f}" text-anchor="middle" style="fill:var(--soft);font-size:9px">{esc(short)}</text>'
                * (r > 8.5 and len(short) < 4)
            )
            out.append(
                f'<g class="s"{marked([w], [x for x in wider([w]) if x != w])}><title>qubit {esc(name)}</title><circle cx="{x:.1f}" cy="{y:.1f}" r="{r if r > 8.5 else 0.6 * r:.1f}" '
                f'style="fill:var(--paper);stroke:var(--wire);stroke-opacity:.45"/>{text}</g>'
            )
        return "".join(out)

    def op(self, x: Op) -> str:
        """One gate, measurement or error."""
        marks = [m for m in x.marks if m.wire in self.at]
        if not marks:
            return ""
        near = self.places.near([self.number[m.wire] for m in marks])
        return "".join(self._op(x, marks, [self.of(p) for p in some]) for some in self.copies(near))

    def copies(self, points: Sequence[Point]) -> Iterator[list[Point]]:
        """On a torus, what crosses the border is there on both sides."""
        if not self.around:
            yield [*points]
            return
        (a, b), (u, v) = self.corner, self.around
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                some = [(x + i * u, y + j * v) for x, y in points]
                xs, ys = zip(*some, strict=True)
                if max(xs) > a and min(xs) < a + u and max(ys) > b and min(ys) < b + v:
                    yield some

    def _covered(self, step: Sequence[Op]) -> float:
        """How many times the products that a step measures cover the picture."""
        area = 0.0
        for x in step:
            marks = [m for m in x.marks if m.wire in self.at]
            if x.kind == "measure" and len(marks) > 2:
                near = self.places.near([self.number[m.wire] for m in marks])
                xs, ys = zip(*near, strict=True)
                area += (max(xs) - min(xs)) * (max(ys) - min(ys)) * self.scale**2
        return area / (self.wide * self.high)

    def _op(self, x: Op, marks: Sequence[Any], points: Sequence[Point]) -> str:
        color = x.kind if x.kind in ("gate", "prepare", "measure", "noise", "pauli") else "program"
        out, r, signs = [], self.r, x.kind == "noise"
        letters = {m.sign for m in marks}
        face = color
        if x.kind == "measure" and len(letters) == 1:
            face = LETTERS.get(next(iter(letters)), color)
        if len(points) > 2 and x.kind == "measure":  # a product is a face
            px, py = (sum(p[i] for p in points) / len(points) for i in (0, 1))
            way = sorted(points, key=lambda p: math.atan2(p[1] - py, p[0] - px))
            far = ' class="far"' * self.crowded
            out.append(
                f'<path{far} d="M{"L".join(f"{a:.1f} {b:.1f}" for a, b in way)}z" style="fill:var(--{face});fill-opacity:.2;stroke:var(--{face});'
                f'stroke-width:{max(1.0, 0.24 * r):.1f};stroke-opacity:.6;stroke-linejoin:round"/>'
            )
        elif len(points) > 1 and not signs:
            thick = 0.8 * r if x.kind == "measure" else max(1.4, 0.24 * r)
            for a, b in pairwise(points):
                out.append(
                    f'<path d="M{a[0]:.1f} {a[1]:.1f}L{b[0]:.1f} {b[1]:.1f}" style="stroke:var(--{face});stroke-width:{thick:.1f};stroke-opacity:{0.45 if x.kind == "measure" else 1};stroke-linecap:round"/>'
                )
        if signs:
            px, py = (sum(p[i] for p in points) / len(points) for i in (0, 1))
            if len(points) > 1:
                line = "".join(f"M{px:.1f} {py:.1f}L{a:.1f} {b:.1f}" for a, b in points)
                out.append(
                    f'<path d="{line}" style="stroke:var(--noise);stroke-width:{max(1.0, 0.16 * r):.1f};stroke-opacity:.6;stroke-dasharray:2 2"/>'
                )
            else:
                px, py = px + 0.85 * r, py - 0.85 * r
            if r > 5:
                out.append(burst(px, py, max(3.2, 0.72 * r)))
            else:
                out.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{max(1.3, 0.42 * r):.1f}" style="fill:var(--noise)"/>'
                )
        else:
            out += [
                self._mark(x, m.sign, m.text, p, color) for m, p in zip(marks, points, strict=True)
            ]
        if x.noise and x.kind == "measure" and r <= 5:
            (px, py), s = points[0], 0.45 * r
            out.append(
                f'<circle cx="{px + r:.1f}" cy="{py - r:.1f}" r="{max(1.2, s):.1f}" style="fill:var(--noise)"/>'
            )
        elif x.noise and x.kind == "measure":
            px, py = points[0]
            out.append(burst(px + 0.95 * r, py - 0.95 * r, max(3.0, 0.62 * r)))
        said = "\n".join(y for y in (x.says, x.noise if x.kind == "measure" else "") if y)
        star = " star" if signs else " star flips" if x.kind == "measure" and x.noise else ""
        text = [f"{self.page}:{x.line}"] if x.line else []
        is_ = [f"E({x.name})"] if x.name else []
        named = [m.text for m in x.marks if m.sign == "bit" and m.text.startswith(f"{m.wire}[")]
        touches = marked(is_, [*text, *wider([*(m.wire for m in x.marks), *named]), *x.of])
        return f'<g class="s{star}"{touches}><title>{esc(said)}</title>{"".join(out)}</g>'

    def _mark(self, x: Op, sign: str, text: str, p: Point, color: str) -> str:
        (a, b), r = p, self.r
        small = r <= 6
        if sign in LETTERS:
            letter = (
                f'<text class="b" x="{a:.1f}" y="{b + 0.42 * r:.1f}" text-anchor="middle" style="fill:var(--on);font-size:{1.2 * r:.1f}px">{sign}</text>'
                * (not small)
            )
            return f'<rect x="{a - r:.1f}" y="{b - r:.1f}" width="{2 * r:.1f}" height="{2 * r:.1f}" rx="{0.4 * r:.1f}" style="fill:var(--{LETTERS[sign]})"/>{letter}'
        if sign == "dot":
            return f'<circle cx="{a:.1f}" cy="{b:.1f}" r="{max(1.4, 0.42 * r):.1f}" style="fill:var(--{color})"/>'
        if sign in ("⊕", "+"):
            s = 0.8 * r
            cross = f'<path d="M{a - s:.1f} {b:.1f}h{2 * s:.1f}M{a:.1f} {b - s:.1f}v{2 * s:.1f}" style="stroke:var(--{color});stroke-width:{max(0.8, 0.18 * r):.1f}"/>'
            return f'<circle cx="{a:.1f}" cy="{b:.1f}" r="{s:.1f}" style="fill:var(--paper);stroke:var(--{color});stroke-width:{max(0.8, 0.18 * r):.1f}"/>{cross}'
        if sign == "×":
            s = 0.6 * r
            return f'<path d="M{a - s:.1f} {b - s:.1f}l{2 * s:.1f} {2 * s:.1f}m0 {-2 * s:.1f}l{-2 * s:.1f} {2 * s:.1f}" style="stroke:var(--gate);stroke-width:{max(1, 0.24 * r):.1f}"/>'
        if sign == "bit":
            return ""
        size = min(1.15 * r, 1.9 * r * 8 / max(8.0, width(text, 9)))
        words = (
            f'<text x="{a:.1f}" y="{b + 0.36 * size:.1f}" text-anchor="middle" style="font-size:{size:.1f}px">{esc(text)}</text>'
            * (size > 5)
        )
        return f'<rect x="{a - r:.1f}" y="{b - r:.1f}" width="{2 * r:.1f}" height="{2 * r:.1f}" rx="{0.3 * r:.1f}" style="fill:var(--{color}fill,var(--paper));stroke:var(--{color});stroke-width:{max(0.8, 0.14 * r):.1f}"/>{words}'

    def panel(self, step: Sequence[Op]) -> tuple[str, list[str]]:
        """A step, and what happens in it in a few words."""
        order = {"noise": 2, "measure": 1}
        self.crowded = self._covered(step) > COVERED
        body = "".join(map(self.op, sorted(step, key=lambda x: order.get(x.kind, 0))))
        if self.around:  # what crosses the border of a torus is cut off there
            a, b = (v * self.scale for v in self.around)
            box = f'x="{self.pad:.1f}" y="{self.pad:.1f}" width="{a:.1f}" height="{b:.1f}"'
            body = (
                f'<svg {box} viewBox="{self.pad:.1f} {self.pad:.1f} {a:.1f} {b:.1f}">{body}</svg><rect {box} rx="4" style="fill:none;stroke:var(--soft);'
                f'stroke-dasharray:2 4"><title>the left side is joined to the right one, and the upper to the lower one</title></rect>'
            )
        there = [replace(x, marks=tuple(m for m in x.marks if m.wire in self.at)) for x in step]
        return f"{self.ground()}{body}", _words(there)


def _nearest(at: Sequence[Point]) -> float:
    """How far a qubit is from the next one, as a rule."""
    if len(at) < 2:
        return 1.0
    xy = np.array(at)
    some = xy[:: max(1, len(xy) // 200)]
    gaps = np.linalg.norm(some[:, None] - xy[None], axis=2)
    gaps[gaps < 1e-9] = np.inf
    return float(np.quantile(gaps.min(axis=1), 0.2))


def _words(step: Sequence[Op]) -> list[str]:
    """What happens in a step."""
    out, noise = Counter[str](), 0
    for x in step:
        name = x.says.partition(" ")[0].partition("(")[0].partition("[")[0]
        if x.kind in ("gate", "pauli") and not name.isupper():  # the line of a program
            signs = [m.sign for m in x.marks]
            name = {"dot⊕": "CX", "dotdot": "CZ", "⊕dot": "CX"}.get(
                "".join(signs), next((m.text for m in x.marks if m.text), "gate")
            )
        if x.kind == "noise":
            noise += 1
        elif x.kind == "prepare" and (
            ket := next((m.text for m in x.marks if m.sign == "box"), "")
        ):
            out[f"prepare {ket}"] += name in KETS or not name.isupper()
        elif x.kind == "measure":
            letters = "".join(m.sign for m in x.marks if m.sign in LETTERS)
            if len(letters) > 6:
                letters = f"{letters[0]}…{letters[-1]}" if len({*letters}) == 1 else "a product"
            out[f"measure {letters}".strip()] += 1
        else:
            out[name] += 1
    lines = [f"{k} × {name}" for name, k in out.items() if k]
    return [", ".join(lines[:3]) + ", …" * (len(lines) > 3)] * bool(lines) + [
        many(noise, "place") + " for errors"
    ] * bool(noise)


def _said(x: Cut, y: float) -> tuple[str, float, float]:
    """An assertion about the whole program: its box, how wide it is, and where it ends."""
    look = {"open": " o", "checked": " c"}.get(x.state, "")
    lines = [*x.text[:SAID], *[f"and {len(x.text) - SAID} more"] * (len(x.text) > SAID)]
    head = 22 * (x.state == "proved")
    wide = max(head + width(caption(x), 11), *(width(t) for t in lines)) + 24
    high = 25 + 17 * len(lines)
    text = "".join(
        f'<text class="a" x="32" y="{y + 33 + 17 * i:.1f}">{linked(t)}</text>'
        for i, t in enumerate(lines)
    )
    note = f"<title>{esc(x.note)}</title>" if x.note else ""
    return (
        f'<g class="t">{note}<rect class="tag{look}" x="20" y="{y:.1f}" width="{wide:.1f}" height="{high}" rx="7"/>'
        f'{check(40, y + 12, 8) if head else ""}<text class="cap" x="{32 + head}" y="{y + 15.5:.1f}">{esc(caption(x))}</text>{text}</g>',
        wide + 40,
        y + high + 12,
    )


def svg(
    items: Sequence[Item],
    at: Places,
    qubits: Sequence[str],
    title: str,
    page: str = "main",
    names: Mapping[str, str] | None = None,
) -> tuple[str, list[str]]:
    """The whole circuit with what is said about it, and notes about what is left out."""
    draw, out, notes = Steps(at, qubits, page, names), [], list[str]()
    y, wide, number, left = 40.0, 0.0, 0, 0
    said = [x for x in items if isinstance(x, Cut) and x.text]
    for cut in said:
        if cut.kind == "before":
            box, across, y = _said(cut, y)
            out.append(box)
            wide = max(wide, across)
    parts = [*sections(items, "at the beginning", timed(items))]
    if len(parts) == 1:
        parts[0].title = "" if len(parts[0].steps) < 2 else "step by step"
    elif parts[-1].title == "then":
        parts[-1].title = "at the end"
    clean = [not any(x.kind == "noise" or x.noise for s in part.steps for x in s) for part in parts]
    for part, none in zip(parts, clean, strict=True):
        part.title += ", without noise" * (none and not all(clean))
    for part in parts:
        steps = _merged(part.steps)
        shown = steps[: min(STEPS, max(0, IN_ALL - number))]
        left += len(steps) - len(shown)
        if not shown:
            continue
        x, top, row, inside = 34.0, y + 20, 0.0, []
        for step in shown:
            number += 1
            body, words = draw.panel(step)
            w = max(draw.wide, *(0.88 * width(t, 11) for t in (*words, f"step {number}")))
            if x > 34 and x + w > WIDE:
                x, top, row = 34.0, top + row + 14, 0.0
            lines = "".join(
                f'<text class="cap" x="0" y="{draw.high + 32 + 15 * i:.1f}">{esc(t)}</text>'
                for i, t in enumerate(words)
            )
            inside.append(
                f'<g transform="translate({x:.1f} {top:.1f})"><text class="note sm" x="0" y="10">step {number}</text>'
                f'<g transform="translate(0 14)">{body}</g>{lines}</g>'
            )
            row, x = max(row, draw.high + 24 + 15 * len(words)), x + w + 22
            wide = max(wide, x)
        end = top + row + 10
        label = part.title + f", {len(steps) - len(shown)} more steps" * (len(steps) > len(shown))
        color = "decoder" if part.loop else "soft"
        across = width(label, 12) + 26
        out.append(
            f'<path d="M20 {y + 4:.1f}h{across:.1f}l8 0l-8 18H20z" style="fill:var(--{color});fill-opacity:.16"/>'
            f'<text class="sm" x="30" y="{y + 17:.1f}" style="fill:var(--{color})">{esc(label)}</text>'
        )
        out.append(
            f'<g transform="translate(0 10)">{"".join(inside)}</g>'
            f'<rect x="20" y="{y + 4:.1f}" width="@@" height="{end - y + 4:.1f}" rx="8" style="fill:none;stroke:var(--{color});stroke-width:{1.6 if part.loop else 1};stroke-opacity:{1 if part.loop else 0.35}"/>'
        )
        y = end + 24
    for cut in said:
        if cut.kind != "before":
            box, across, y = _said(cut, y - 8)
            out.append(box)
            wide = max(wide, across)
    wide = max(wide, width(title, 15) + 30, 200)
    if left:
        notes.append(
            f"{many(left, 'more step')} of the circuit {'is' if left == 1 else 'are'} not drawn"
        )
    body = "".join(out).replace('width="@@"', f'width="{wide - 30:.0f}"')
    return (
        f'<svg class="dg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {wide + 10:.0f} {y:.0f}" width="{wide + 10:.0f}" height="{y:.0f}" role="img">'
        f'<title>{esc(title)}</title><text class="b" x="20" y="24" style="font-size:15px">{titled(title)}</text>{body}</svg>',
        notes,
    )


__all__ = ["Board", "coordinates", "places", "style", "svg"]
