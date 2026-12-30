"""Pictures of codes: the qubits, the checks, and a picture for each logical operator.

So one sees what ``Z̄(q)`` in a specification stands for: the squares with a letter are the qubits on which it acts. An error is a star on
its qubit, and the checks that it flips light up.

Any code has such pictures. If its checks are small on some lattice, they are colored faces. Otherwise, as for a lifted product or a bicycle
code, one check of each letter is drawn with lines to its qubits, and the matrices of the code stand beside it.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from ..language.shown import many
from . import _tables
from ._links import esc as _esc
from ._model import state
from ._places import Places, Point, arrange, hull
from ._svg import burst, check, spans, style, titled, width

STEP = 50
"""From qubit to qubit, in pixels, if there are few."""
SMALL, WIDE, MANY = 11, 1180, 220


@dataclass(frozen=True)
class Panel:
    """One picture of the code.

    Attributes:
        title: What it shows, such as ``Z̄ = Z[0]·Z[3]·Z[6]``.
        letters: The operator in it: a letter for each of its qubits.
        errors: What has happened: a letter for each of these qubits.
        lit: The checks with the value −1.
        says: Lines below.
        good: True for a green line on the side, False for a red one.
        name: The operator, such as ``Z̄`` or ``X̄[0]``, so that a page can find it.
        star: A check that is drawn with lines to its qubits, or -1.
        table: A matrix, instead of the qubits.
        measured: Products that are measured at the same time, each with its letters.
    """

    title: str
    letters: Mapping[int, str] = field(default_factory=dict)
    errors: Mapping[int, str] = field(default_factory=dict)
    lit: frozenset[int] = frozenset()
    says: tuple[str, ...] = ()
    good: bool | None = None
    name: str = ""
    star: int = -1
    table: _tables.Table | None = None
    measured: tuple[Mapping[int, str], ...] = ()


Letters = Mapping[int, str]


@dataclass(frozen=True)
class Shape:
    """Any code: what a picture needs of it.

    Attributes:
        name: Its name, or its numbers.
        n, k: The numbers of qubits and of logical qubits.
        checks: The letters of each check.
        X, Z: Those of the logical operators. There can be fewer than k of them.
        places: Where the qubits stand, and then the checks, if somebody has chosen it.
        chosen: Whether the logical operators are only one choice of many.
        around: The size of the torus on which these places are.
        layers: For a code without fixed checks: what is measured, step after step.
        flat: Whether its checks are faces between these places.
    """

    name: str
    n: int
    k: int
    checks: tuple[Letters, ...]
    X: tuple[Letters, ...] = ()
    Z: tuple[Letters, ...] = ()
    places: tuple[Point, ...] = ()
    chosen: bool = False
    around: Point | None = None
    layers: tuple[tuple[Letters, ...], ...] = ()
    flat: bool = False

    def stand(self) -> Places:
        """Where its qubits and its checks are in a picture."""
        if self.flat:
            return Places(self.places)
        return arrange(self.checks, self.n, self.places)


def of_sheet(sheet: Any) -> Shape:
    """A code in LogicalQ, for given numbers."""
    checks, x, z = (tuple(letters_of(w) for w in some) for some in (sheet.checks, sheet.X, sheet.Z))
    return Shape(sheet.name, sheet.n, sheet.k, checks, x, z, chosen=sheet.chosen)


def of_matrices(code: Any, name: str = "") -> Shape:
    """A pair of check matrices, such as `scalerqec.codes.CheckMatrices`."""

    def rows(letter: str, h: Any) -> tuple[Letters, ...]:
        return tuple(dict.fromkeys(row.nonzero()[0].tolist(), letter) for row in h)

    logical = code.logicals
    where = () if code.positions is None else tuple((float(x), float(y)) for x, y in code.positions)
    checks = rows("X", code.hx) + rows("Z", code.hz)
    return Shape(
        name or f"⟦{code.n}, {len(logical[0])}⟧",
        code.n,
        len(logical[0]),
        checks,
        rows("X", logical[0]),
        rows("Z", logical[1]),
        where,
        True,
    )


def of_words(words: Sequence[str], name: str = "") -> Shape:
    """A code from its checks, such as ``["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]``. Its logical operators are one choice, with few qubits.

    Raises:
        ValueError: If two checks do not commute, or if they do not have the same number of letters.
    """
    import stim

    made = [stim.PauliString(w.replace("I", "_")) for w in words]
    if len({len(w) for w in made}) != 1:
        raise ValueError("each check has one letter for each qubit, with I for the others")
    for i, a in enumerate(made):
        for j, b in enumerate(made[:i]):
            if not a.commutes(b):
                raise ValueError(f"checks {j} and {i} do not commute: {words[j]} and {words[i]}")
    n = len(made[0])
    table = stim.Tableau.from_stabilizers(
        [w / w.sign for w in made], allow_redundant=True, allow_underconstrained=True
    )
    rank = _rank([_bits(w) for w in made])
    some = [
        [_fewer(w, made) for w in (table.x_output(q), table.z_output(q))] for q in range(rank, n)
    ]
    letters = [{q: "_XYZ"[p] for q, p in enumerate(w) if p} for w in made]
    return Shape(
        name or f"⟦{n}, {n - rank}⟧",
        n,
        n - rank,
        tuple(letters),
        tuple(x for x, _ in some),
        tuple(z for _, z in some),
        chosen=True,
    )


def of_stab(code: Any) -> Shape:
    """A `scalerqec.StabCode`, with the logical operators and the places that it has."""
    shape = of_words(code.stabilizers, type(code).__name__)
    where = [code._qubit_coords.get(q) for q in range(code.n)]
    if all(where):
        shape = replace(shape, places=tuple((float(p[0]), float(p[1])) for p in where if p))
    if len(code._logicalZ) < max(1, code.k):
        return shape
    some = ([of(i) for i in range(code.k)] for of in (code.logical_X, code._logicalZ.__getitem__))
    rows = (tuple({q: x for q, x in enumerate(w) if x != "I"} for w in ws) for ws in some)
    return replace(shape, X=next(rows), Z=next(rows), chosen=False)


def of_layers(code: Any, name: str = "") -> Shape:
    """A code that is made of measurements, such as `scalerqec.codes.honeycomb_code`. Its checks are the products that all layers respect."""
    import stim

    place = {q: i for i, q in enumerate(code.qubits)}
    layers = tuple(tuple({place[q]: x for q, x in m} for m in layer) for layer in code.layers)
    checks = tuple(
        {place[int(w[1:])]: w[0] for w in s.lstrip("+").split("*")} for s in code.stabilizers
    )
    words = []
    for g in code.told[-1]:  # what the last layer leaves: a code for one moment
        word = stim.PauliString(code.n)
        for q, x in g:
            word[place[q]] = x
        words.append(word)
    table = stim.Tableau.from_stabilizers(words, allow_redundant=True, allow_underconstrained=True)
    some = [
        [_fewer(w, words) for w in (table.x_output(q), table.z_output(q))]
        for q in range(code.n - code.k, code.n)
    ]
    where = tuple(
        (float(p[0]), float(p[1]) if len(p) > 1 else 0.0)
        for p in map(code.coordinates.get, code.qubits)
        if p
    )
    around = tuple(map(float, code.around)) if code.around and len(code.around) == 2 else None
    return Shape(
        name or f"⟦{code.n}, {code.k}⟧",
        code.n,
        code.k,
        checks,
        tuple(x for x, _ in some),
        tuple(z for _, z in some),
        where if len(where) == code.n else (),
        True,
        around if len(where) == code.n else None,  # type: ignore[arg-type]
        layers,
    )


def _fewer(word: Any, checks: Sequence[Any]) -> dict[int, str]:
    """The same operator on fewer qubits, by products with checks."""
    better = True
    while better:
        better = False
        for w in checks:
            if (other := word * w).weight < word.weight:
                word, better = other, True
    return {q: "_XYZ"[p] for q, p in enumerate(word) if p}


def _bits(word: Any) -> int:
    x, z = word.to_numpy()
    return int("".join("1" if b else "0" for b in (*x, *z)), 2)


def _rank(rows: Iterable[int]) -> int:
    """The rank of these rows of bits."""
    found: dict[int, int] = {}
    for row in rows:
        while row and (top := row.bit_length()) in found:
            row ^= found[top]
        if row:
            found[row.bit_length()] = row
    return len(found)


def letters_of(word: Any) -> dict[int, str]:
    from ..logicalq._algebra import bits

    return {q: word.letter(q) for q in bits(word.qubits)}


def spelled(word: Letters, most: int = 5) -> str:
    """``Z[0]·Z[3]·…``"""
    parts = [f"{letter}[{q}]" for q, letter in word.items()]
    return "·".join(parts if len(parts) <= most else [*parts[: most - 1], "…", parts[-1]])


class Drawing:
    """The pictures of one code."""

    def __init__(self, of: Shape, title: str = "", status: str = "", block: str = "q") -> None:
        """`block` is the name of its qubits in the other pictures of the page."""
        self.of, self.title, self.status, self.block = of, title or of.name, status, block
        self.shown: list[Panel] = []
        self.checks = of.checks
        self.kinds = [c[min(c)] if len({*c.values()}) == 1 else "" for c in self.checks]
        self.mixed = "" in self.kinds
        if of.layers:  # what is measured is small, and the checks may be large
            pairs = [m for layer in of.layers for m in layer]
            found = Places(of.places, of.around) if of.places else arrange(pairs, of.n)
            self.at = replace(found, local=True, sites=())
        else:
            self.at = of.stand()
        self.local = self.at.local
        xs, ys = (
            [p[i] for p in (*self.at.at, *(() if self.local else self.at.sites))] for i in (0, 1)
        )
        self.corner = min(xs), min(ys)
        self.size = (max(xs) - min(xs), max(ys) - min(ys))
        if self.at.around:  # one half of the last step is on the left, and one on the right
            self.corner = self.corner[0] - 0.25, self.corner[1] - 0.25
            self.size = self.at.around
        side = max(*self.size, 1)
        most = 400 if of.n <= 16 else 330 if of.n <= 700 else 460
        self.step = min(STEP, most / side)
        self.r = min(SMALL, 0.3 * self.step)
        if not self.local:
            self.r = max(min(SMALL, (0.27 if self.at.around else 0.36) * self.step), 0.9)
        self.faces = self._faces() if self.local else []
        self.flat = self.size[1] < 0.1
        self.both = bool(self.faces) and all(
            len(which) == 2 and kind == "mixed" for _, kind, which in self.faces
        )  # each face has a check of X and one of Z
        self.hues = self._hues() if self.both else []

    def _hues(self) -> list[int]:
        """Three colors for the faces of a color code. Two faces with a common edge have different ones."""
        out = list[int]()
        for i, (qubits, _, _) in enumerate(self.faces):
            taken = {out[j] for j in range(i) if len({*qubits} & {*self.faces[j][0]}) > 1}
            out.append(next(c for c in range(len(self.faces) + 1) if c not in taken))
        return out

    def _faces(self) -> list[tuple[tuple[int, ...], str, list[int]]]:
        """The qubits of each face, its letters, and the numbers of its checks. Two checks on the same qubits, as in a color code, are one."""
        found: dict[tuple[int, ...], list[int]] = {}
        for i, c in enumerate(self.checks):
            found.setdefault(tuple(sorted(c)), []).append(i)
        out = []
        for qubits, which in found.items():
            kinds = {letter for i in which for letter in self.checks[i].values()}
            mixed = any(len({*self.checks[i].values()}) > 1 for i in which)
            out.append((qubits, "mixed" if mixed or len(kinds) > 1 else kinds.pop(), which))
        return out

    @property
    def across(self) -> float:
        return self.size[0] * self.step + 2 * self.pad

    @property
    def down(self) -> float:
        return self.size[1] * self.step + 2 * self.pad

    @property
    def pad(self) -> float:
        return 6 if self.at.around else 0.62 * self.step + 6 if self.local else 14

    @property
    def moves(self) -> list[tuple[float, float]]:
        """What crosses the boundary of a torus is there several times, and is cut off."""
        if not self.at.around:
            return [(0.0, 0.0)]
        a, b = self.at.around
        return [(i * a, j * b) for i in (-1, 0, 1) for j in (-1, 0, 1)]

    def out(self, points: Iterable[tuple[float, float]]) -> bool:
        """Whether nothing of this is in the picture."""
        xs, ys = zip(*points, strict=True)
        return max(xs) < 0 or max(ys) < 0 or min(xs) > self.across or min(ys) > self.down

    def xy(self, p: tuple[float, float]) -> tuple[float, float]:
        return (
            (p[0] - self.corner[0]) * self.step + self.pad,
            (p[1] - self.corner[1]) * self.step + self.pad,
        )

    # The parts of a panel

    def face(self, i: int, faint: bool, lit: frozenset[int]) -> str:
        qubits, kind, which = self.faces[i]
        color = {"X": "x", "Y": "y", "Z": "z"}.get(kind, "soft")
        if self.both:
            color = ("decoder", "gate", "measure", "soft")[min(3, self.hues[i])]
        on = bool(lit & {*which})
        names = "; ".join(f"S[{k}] = {spelled(self.checks[k], 8)}" for k in which)
        fill = "var(--measure)" if on else f"var(--{color})"
        opacity = 0.62 if on else 0.09 if faint else 0.3 if self.both or kind != "mixed" else 0.16
        look = f'style="fill:{fill};fill-opacity:{opacity};stroke:{fill};stroke-opacity:{min(1, 1.6 * opacity):.2f};stroke-width:1.2"'
        out = []
        points = self.at.near(qubits)
        for dx, dy in self.moves:
            some = [self.xy((x + dx, y + dy)) for x, y in points]
            if not self.out(some):
                out.append(self._shape(some, look))
        return f"<g><title>{_esc(names)}</title>{''.join(out)}</g>"

    def _shape(self, points: Sequence[tuple[float, float]], look: str) -> str:
        """A polygon with round corners. Two qubits have a half circle on the outer side, or a bar if all qubits are in one row."""
        corners = hull(points)
        if len(corners) == 1:
            (x, y), r = corners[0], 1.7 * self.r
            return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" {look}/>'
        if len(corners) == 2:
            (a, b), (c, d) = corners
            if self.flat:
                h = 1.5 * self.r
                return f'<rect x="{min(a, c) - h:.1f}" y="{b - h:.1f}" width="{abs(c - a) + 2 * h:.1f}" height="{2 * h:.1f}" rx="{h:.1f}" {look}/>'
            r = ((a - c) ** 2 + (b - d) ** 2) ** 0.5 / 2
            u, v = self.across / 2 - (a + c) / 2, self.down / 2 - (b + d) / 2
            sweep = int((c - a) * v - (d - b) * u > 0)
            return (
                f'<path d="M{a:.1f} {b:.1f}A{r:.1f} {r:.1f} 0 0 {sweep} {c:.1f} {d:.1f}Z" {look}/>'
            )
        line = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in corners) + "Z"
        return f'<path d="{line}" stroke-linejoin="round" {look}/>'

    def _chain(self, letters: Mapping[int, str]) -> str:
        """A broad line through the qubits of an operator, always to the nearest one that is left."""
        left = [*letters]
        if len(left) < 2 or len(left) > 60:
            return ""
        points = dict(zip(left, self.at.near(left), strict=True))
        parts, now = list[str](), left.pop(0)
        joined, least = [now], 0.0
        while left:
            a, b = min(
                ((a, b) for a in joined for b in left),
                key=lambda e: (
                    (points[e[0]][0] - points[e[1]][0]) ** 2
                    + (points[e[0]][1] - points[e[1]][1]) ** 2
                ),
            )
            left.remove(b)
            joined.append(b)
            far = math.dist(points[a], points[b])
            least = least or far
            if letters[a] == letters[b] and far < (2.5 * least if self.local else 1.5):
                parts += self._link(points[a], points[b], letters[a])
        if (
            self.at.around and len({*letters.values()}) == 1
        ):  # around the torus, back to the first one
            a, b = min(points, key=lambda q: points[q]), max(points, key=lambda q: points[q])
            for i, size in enumerate(self.at.around):
                move = [0.0, 0.0]
                move[i] = size
                u, v = points[a][0] + move[0], points[a][1] + move[1]
                if abs(points[b][0] - u) + abs(points[b][1] - v) < 1.01:
                    parts += self._link(points[b], (u, v), letters[a])
        return "".join(parts)

    def _link(self, a: tuple[float, float], b: tuple[float, float], letter: str) -> Iterator[str]:
        for dx, dy in self.moves:
            (x, y), (u, v) = ends = [self.xy((p[0] + dx, p[1] + dy)) for p in (a, b)]
            if not self.out(ends):
                yield (
                    f'<path d="M{x:.1f} {y:.1f}L{u:.1f} {v:.1f}" style="stroke:var(--{letter.lower()});'
                    f'stroke-width:{0.9 * self.r:.1f};stroke-linecap:round"/>'
                )

    def _measured(self, letters: Letters) -> str:
        """One measurement: a line from qubit to qubit, in the color of each letter."""
        some = [*letters]
        name = "measure " + "·".join(f"{x}({self.block}[{q}])" for q, x in letters.items())
        points = self.at.near(some)
        if len(some) == 1:
            x, y = self.xy(points[0])
            r = 1.5 * self.r
            body = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" style="fill:none;stroke:var(--{letters[some[0]].lower()});stroke-width:2.5"/>'
        else:
            middle = tuple(sum(p[i] for p in points) / len(points) for i in (0, 1))
            body = "".join(
                part
                for q, p in zip(some, points, strict=True)
                for part in self._link(p, middle, letters[q])  # type: ignore[arg-type]
            )
        return f"<g><title>{_esc(name)}</title>{body}</g>"

    def panel(self, of: Panel) -> tuple[str, float, float]:
        """The drawing of a panel, and how wide and high it is."""
        if of.table:
            return _tables.draw(of.table)
        faint = bool(of.letters or of.errors or of.measured)
        faces = (
            "".join(self.face(i, faint, of.lit) for i in range(len(self.faces)))
            if self.of.n <= MANY
            else self._quick(faint, of.lit)
        )
        # the links of a chain overlap: they are transparent together
        behind = (
            f'{faces}<g style="opacity:.4">{self._chain(of.letters) if of.star < 0 else ""}</g>'
            f"{''.join(map(self._measured, of.measured))}"
        )
        if self.at.around:  # a drawing in the drawing cuts off what is outside of it
            box = f'width="{self.across:.1f}" height="{self.down:.1f}"'
            behind = (
                f'<svg {box} viewBox="0 0 {self.across:.1f} {self.down:.1f}">{behind}</svg><rect {box} rx="4" '
                f'style="fill:none;stroke:var(--soft);stroke-width:1.2;stroke-dasharray:2 4"><title>the left side is joined to the right one, and the upper to the lower one</title></rect>'
            )
        shown = {*of.letters, *of.errors}
        body = [self._boxes(), behind, self._dots(), "".join(map(self._plain, self.named))]
        if not self.local:
            body += [self._site(i) for i in sorted(of.lit)]
        r = self.r
        for q in sorted(shown):
            x, y = self.xy(self.at.at[q])
            letter = of.letters.get(q, "")
            name = f"{self.block}[{q}]"
            if q in of.errors:
                body.append(
                    f"<g><title>an error: {of.errors[q]}({name})</title>{burst(x, y, max(1.45 * r, 6), of.errors[q] if r > 7 else '')}</g>"
                )
            else:
                text = (
                    f'<text class="b" x="{x:.1f}" y="{y + 4.5:.1f}" text-anchor="middle" style="fill:var(--on)">{letter}</text>'
                    if r > 7
                    else ""
                )
                s = max(r, 2.6)
                body.append(
                    f'<g><title>{letter} on {name}</title><rect x="{x - s:.1f}" y="{y - s:.1f}" width="{2 * s:.1f}" height="{2 * s:.1f}" rx="{0.4 * s:.1f}" '
                    f'style="fill:var(--{letter.lower()})"/>{text}</g>'
                )
        if of.star >= 0:
            links, middle = self._star(of.star)
            body.insert(2, links)
            body.append(middle)
        head = f'<text x="0" y="14">{spans(of.title)}</text>'
        high, lines = 24 + self.down, []
        for line in of.says:
            high += 17
            lines.append(f'<text class="cap" x="0" y="{high:.1f}">{_esc(line)}</text>')
        arrows = 48 * (self.of.k > 1 and of.name[:2] in ("X̄", "Z̄"))  # a page has them behind it
        wide = max(
            self.across, width(of.title) + arrows, *(0.88 * width(x, 11) for x in of.says or ("",))
        )
        side = (
            ""
            if of.good is None
            else f'<path d="M-10 2V{high + 4:.1f}" style="stroke:var(--{"good" if of.good else "open"});stroke-width:3;stroke-linecap:round"/>'
        )
        self.shown.append(of)
        return (
            f'<g class="panel" data-code="{_esc(self.block)}" data-panel="{len(self.shown) - 1}">{side}{head}'
            f'<g class="field" transform="translate(0 24)"><g class="body">{"".join(body)}</g></g>{"".join(lines)}</g>',
            wide,
            high + 8,
        )

    def data(self) -> dict[str, Any]:
        """What a page needs to draw all that has to do with a qubit, a check or an error. The places are in pixels."""

        def word(of: Letters) -> list[Any]:
            letters = "".join(of.values())
            return [[*of], letters[:1] if len({*letters}) == 1 else letters]

        def places(some: Iterable[Point]) -> list[list[float]]:
            return [[round(x, 1) for x in self.xy(p)] for p in some]

        sites = [] if self.local else places(self.at.sites)
        around = [round(x * self.step, 2) for x in self.at.around or ()]
        return {
            "n": self.of.n,
            "k": self.of.k,
            "local": self.local,
            "ring": self.at.kind == "ring",
            "flat": self.flat,
            "size": [round(self.across, 1), round(self.down, 1)],
            "around": around,
            "step": round(self.step, 2),
            "r": round(self.r, 2),
            "at": places(self.at.at),
            "sites": sites,
            "checks": [word(c) for c in self.checks],
            "X": [word(c) for c in self.of.X],
            "Z": [word(c) for c in self.of.Z],
            "panels": [
                {
                    "name": of.name,
                    "letters": {str(q): x for q, x in of.letters.items()},
                    "errors": {str(q): x for q, x in of.errors.items()},
                    "table": of.table is not None,
                    "star": of.star,
                }
                for of in self.shown
            ],
        }

    # What a code without a lattice, or with many qubits, has more

    @property
    def small(self) -> bool:
        """Whether the qubits are points without a name."""
        return self.r < 4.5 or self.of.n > MANY

    @property
    def named(self) -> range:
        """The qubits that are a circle of their own."""
        return range(0 if self.small else self.of.n)

    def _plain(self, q: int) -> str:
        """A qubit without a letter."""
        (x, y), r = self.xy(self.at.at[q]), self.r
        small = r > 8 and len(str(q)) < 3
        text = f'<text class="sm" x="{x:.1f}" y="{y + 4:.1f}" text-anchor="middle" style="fill:var(--soft)">{q}</text>'
        return (
            f'<g><title>{_esc(self.block)}[{q}]</title><circle cx="{x:.1f}" cy="{y:.1f}" r="{r if small else 0.55 * r:.1f}" '
            f'style="fill:var(--paper);stroke:var(--wire);stroke-width:1.3"/>{text * small}</g>'
        )

    def _dots(self) -> str:
        """All qubits in one path."""
        if not self.small:
            return ""
        line = "".join(f"M{x:.1f} {y:.1f}h0" for x, y in map(self.xy, self.at.at))
        return f'<path class="qs" d="{line}" style="stroke:var(--wire);stroke-opacity:.5;stroke-width:{max(1.1 * self.r, 1):.1f};stroke-linecap:round"/>'

    def _quick(self, faint: bool, lit: frozenset[int]) -> str:
        """All faces of one color in one path."""
        lines: dict[str, list[str]] = {}
        on = []
        for i, (qubits, kind, which) in enumerate(self.faces):
            if lit & {*which}:
                on.append(self.face(i, faint, lit))
            color = (
                ("decoder", "gate", "measure", "soft")[min(3, self.hues[i])]
                if self.both
                else {"X": "x", "Y": "y", "Z": "z"}.get(kind, "soft")
            )
            for dx, dy in self.moves:
                some = [self.xy((x + dx, y + dy)) for x, y in self.at.near(qubits)]
                if len(some) > 1 and not self.out(some):
                    lines.setdefault(color, []).append(
                        "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in hull(some)) + "Z"
                    )
        fill = 0.1 if faint else 0.32
        return "".join(
            f'<path d="{"".join(some)}" style="fill:var(--{c});fill-opacity:{fill};stroke:var(--{c});stroke-opacity:{fill};stroke-width:.6"/>'
            for c, some in lines.items()
        ) + "".join(on)

    def _boxes(self) -> str:
        """The parts of a product."""
        out = []
        names = {
            "first": next(iter(self.kinds), ""),
            "second": next((k for k in self.kinds if k != self.kinds[0]), ""),
        }
        for x, y, w, h, what in self.at.boxes:
            (a, b), m = self.xy((x, y)), 0.5 * self.step + 2
            letter = names.get(what, "")
            fill = (
                f"fill:var(--{letter.lower()});fill-opacity:.07"
                if letter
                else "fill:var(--soft);fill-opacity:.05"
            )
            word = f"checks of {letter}" if letter else what
            out.append(
                f'<rect x="{a - m:.1f}" y="{b - m:.1f}" width="{w * self.step + 2 * m - self.step * (self.at.parts or (0,) * 5)[4] ** 0:.1f}" height="{h * self.step + 2 * m - self.step:.1f}" rx="4" style="{fill}"><title>{word}</title></rect>'
            )
            if letter and min(w, h) * self.step > 60:
                out.append(
                    f'<text class="cap" x="{a + (w - 1) * self.step / 2:.1f}" y="{b + (h - 1) * self.step / 2 + 4:.1f}" text-anchor="middle" style="fill:var(--{letter.lower()})">{word}</text>'
                )
        return "".join(out)

    def _site(self, i: int) -> str:
        """A check with the value −1."""
        x, y = self.xy(self.at.sites[i])
        s = max(0.8 * self.r, 3.2)
        return (
            f'<g><title>S[{i}] = −1</title><rect x="{x - s:.1f}" y="{y - s:.1f}" width="{2 * s:.1f}" height="{2 * s:.1f}" '
            f'style="fill:var(--measure);stroke:var(--paper);stroke-width:.8"/></g>'
        )

    def _star(self, i: int) -> tuple[str, str]:
        """A check with a line to each of its qubits: the lines, and the check."""
        c, site = self.checks[i], self.at.sites[i]
        out = []
        for (_q, letter), p in zip(c.items(), self.at.near([*c], site), strict=True):
            for dx, dy in self.moves:
                (x, y), (u, v) = ends = [self.xy((a + dx, b + dy)) for a, b in (site, p)]
                if not self.out(ends):
                    out.append(
                        f'<path d="M{x:.1f} {y:.1f}L{u:.1f} {v:.1f}" style="stroke:var(--{letter.lower()});stroke-width:1.8;stroke-opacity:.75"/>'
                    )
        lines = "".join(out)
        if self.at.around:
            box = f'width="{self.across:.1f}" height="{self.down:.1f}"'
            lines = f'<svg {box} viewBox="0 0 {self.across:.1f} {self.down:.1f}">{lines}</svg>'
        (x, y), s = self.xy(site), max(0.75 * self.r, 4.0)
        color = (self.kinds[i] or "soft").lower()
        return lines, (
            f'<g><title>S[{i}] = {_esc(spelled(c, 9))}</title><rect x="{x - s:.1f}" y="{y - s:.1f}" width="{2 * s:.1f}" height="{2 * s:.1f}" transform="rotate(45 {x:.1f} {y:.1f})" '
            f'style="fill:var(--paper);stroke:var(--{color});stroke-width:2"/></g>'
        )

    def panels(self, most: int = 4) -> list[Panel]:
        """The checks, and the logical operators of the first logical qubits."""
        s = self.of
        few = s.n <= 12 and len(self.checks) <= 8 and not self.flat
        if few and (self.mixed or not self.local):  # each check with its letters
            first = [
                Panel(f"S[{i}] = {spelled(w, 6)}", w, name=f"S[{i}]")
                for i, w in enumerate(s.checks)
            ]
        elif not self.local:
            first = self._stars()
            most = 2
        else:
            first = [self._checks()]
        if s.layers:
            first = [*(first[:1] if self.checks else ()), *self._layers()]
        out = list[Panel]()
        after = (f"after layer {len(s.layers) - 1}: each layer changes it",) * bool(s.layers)
        for i in range(min(len(s.X), len(s.Z))):
            at = f"[{i}]" if s.k > 1 else ""
            bit = "the logical bit" if s.k == 1 else f"logical bit {i}"
            weigh = [f", on {many(len(w), 'qubit')}" * (len(w) > 5) for w in (s.X[i], s.Z[i])]
            out += [
                Panel(
                    f"X̄{at} = {spelled(s.X[i])}",
                    s.X[i],
                    says=(f"flips {bit}{weigh[0]}", *after),
                    name=f"X̄{at}",
                ),
                Panel(
                    f"Z̄{at} = {spelled(s.Z[i])}",
                    s.Z[i],
                    says=(f"{bit}: 1 is 0, −1 is 1{weigh[1]}", *after),
                    name=f"Z̄{at}",
                ),
            ]
            if len(out) >= most:
                break
        if out and (left := s.k - len(out) // 2) > 0:
            out[-1] = replace(
                out[-1], says=(*out[-1].says, f"and {many(left, 'more logical qubit')}")
            )
        return [*first, *out, *(() if self.local or few else self._matrices())]

    def _layers(self) -> list[Panel]:
        """What is measured in each layer of a period."""
        out = []
        for t, layer in enumerate(self.of.layers):
            kinds = dict.fromkeys("·".join(sorted(m.values())) for m in layer)
            what = " and ".join([*kinds][:3]) + " …" * (len(kinds) > 3)
            says = f"{many(len(layer), 'measurement')} at the same time"
            out.append(Panel(f"Layer {t}: {what}", says=(says,), measured=layer))
        return out if len(out) <= 12 else out[:12]

    def _middle(self, letter: str) -> int:
        """The check of this letter with its place nearest to the middle, and its qubits not across the border."""
        x0, y0 = (self.corner[i] + 0.45 * self.size[i] for i in (0, 1))

        def far(i: int) -> tuple[bool, float]:
            near = self.at.near([*self.checks[i]], self.at.sites[i])
            crosses = any(
                abs(p[0] - q[0]) + abs(p[1] - q[1]) > 1e-6
                for p, q in zip(near, (self.at.at[q] for q in self.checks[i]), strict=True)
            )
            x, y = self.at.sites[i]
            return crosses, (x - x0) ** 2 + (y - y0) ** 2

        return min((i for i, k in enumerate(self.kinds) if k == letter and self.checks[i]), key=far)

    def _stars(self) -> list[Panel]:
        """One check of each letter."""
        out, same = [], self.at.same
        for letter in dict.fromkeys(self.kinds):
            some = [i for i, k in enumerate(self.kinds) if k == letter]
            i = self._middle(letter)
            weights = {len(self.checks[j]) for j in some}
            size = f"{min(weights)}" if len(weights) == 1 else f"{min(weights)} to {max(weights)}"
            says = [f"one of {len(some)}, each on {size} qubits"]
            if same:
                shapes = len({same[j] for j in some})
                says.append(
                    "the others are the same one, moved"
                    if shapes == 1
                    else f"{shapes} shapes, and the others are moved"
                )
                if self.at.shift[0] <= 2 and self.at.kind in ("torus", "rings"):
                    says += _tables.sums(self.checks, self.at, i)
            out.append(
                Panel(
                    f"A check of {letter}: S[{i}]" if letter else f"S[{i}]",
                    self.checks[i],
                    says=tuple(says),
                    star=i,
                )
            )
        return out[:3]

    def _matrices(self) -> list[Panel]:
        if self.at.parts:
            some = _tables.of_product(self.checks, self.at)
        elif self.at.shift[0] > 2:
            some = _tables.of_blocks(self.checks, self.at)
        elif self.at.same or self.of.n > 1500:
            some = []
        else:
            some = _tables.of_checks(self.checks, self.of.n)
        return [Panel(x.name, table=x) for x in some]

    def _checks(self) -> Panel:
        if self.both:
            return Panel(
                many(len(self.faces), "face"), says=("each has a check of X and one of Z",)
            )
        hues = {"X": "red", "Y": "green", "Z": "blue", "": "gray"}
        said = [
            f"{self.kinds.count(k)} of {k or 'several letters'}: {hues[k]}"
            for k in dict.fromkeys(self.kinds)
        ]
        return Panel(many(len(self.checks), "check"), says=tuple(said))


def rows(
    drawing: Drawing, panels: Iterable[Panel], x0: float = 20, y0: float = 0.0, most: float = WIDE
) -> tuple[str, float, float]:
    """Panels side by side, in as many rows as they need: the drawing, and how wide and high it is."""
    out, x, y, high, wide = list[str](), x0, y0, 0.0, 0.0
    for of in panels:
        part, w, h = drawing.panel(of)
        if x > x0 and x + w > most:
            x, y, high = x0, y + high + 18, 0.0
        out.append(f'<g transform="translate({x:.1f} {y:.1f})">{part}</g>')
        x += w + 34
        high, wide = max(high, h), max(wide, x - 14)
    return "".join(out), wide, y + high


def svg(drawing: Drawing, panels: Sequence[Panel], theme: str = "both", good: bool = True) -> str:
    """The pictures with the name and the parameters of the code above."""
    found = drawing.title
    body, wide, high = rows(drawing, panels, 20, 52)
    x, mark = 20.0, ""
    if good:
        mark, x = check(29, 21, 9), 46.0
    head = f'{mark}<text class="b" x="{x}" y="26" style="font-size:15px">{titled(found)}</text>'
    wide = max(wide, x + width(found, 15) + 20)
    note = f"<title>{_esc(drawing.status or drawing.of.name)}</title>"
    look = f"<style>{style(theme)}</style>" * bool(theme)
    return (
        f'<svg class="dg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {wide:.0f} {high + 10:.0f}" width="{wide:.0f}" height="{high + 10:.0f}" role="img">'
        f"{note}{look}{head}{body}</svg>"
    )


def of_code(code: Any, status: str = "") -> tuple[Drawing, bool]:
    """The pictures of a `Code` with a number for each of its parameters. ``status`` is for a proof with a record elsewhere."""
    sheet, status = code.sheet, status or str(code.proof.status)
    text = " ".join(str(code.spec).partition("--")[0].split())
    title = text.partition(", X̄")[0]
    return Drawing(of_sheet(sheet), title, status), state(status) == "proved"
