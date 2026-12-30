"""The picture of a proved number: both ends of the claim, each with a check mark if Lean has checked the theorem.

For one p there is a line from the lower to the upper end. A theorem for every p has formulas as its ends, and here they are curves, with the marks
at some values of p. The numbers are calculated with fractions from the formulas that stand in the statement.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from fractions import Fraction

from ..language.reader import RAISED
from ._links import esc, linked
from ._statement import Claim, Statement, claim
from ._svg import check

WIDE, HIGH, LEFT, LOW, POINTS = 430, 210, 66, 34, 80
"""The size of a plot, the room for the numbers on its left and below it, and how many points a curve has."""
APART = 17
"""Two marks at the same p are at least so many pixels apart."""
_LOWER = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
_TOKEN = re.compile(
    r"\s*(?:(\d+(?:\.\d+)?)|([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)|([^\W\d⁰¹²³⁴⁵⁶⁷⁸⁹]['′]?[₀-₉]*[a-z]*)|(.))"
)


class Formula:
    """The value of a printed formula, such as ``24·p²·(1 − p)³⁰``, for one p.

    Raises:
        ValueError: If it is no such formula.
    """

    def __init__(self, names: Mapping[str, str], p: Fraction | None) -> None:
        self.names, self.p = {k.removesuffix("(p)"): v for k, v in names.items()}, p
        self.known, self.depends = dict[str, Fraction](), False

    def __call__(self, text: str) -> Fraction:
        before = getattr(self, "tokens", None)
        self.tokens = [hit.groups() for hit in _TOKEN.finditer(text) if hit[0].strip()][::-1]
        found = self.sum()
        if self.tokens:
            raise ValueError(f"cannot read {text}")
        if before is not None:
            self.tokens = before
        return found

    def sign(self, signs: str) -> str:
        """The next sign, if it is one of these."""
        if self.tokens and (last := self.tokens[-1][3]) and last in signs:
            self.tokens.pop()
            return last
        return ""

    def sum(self) -> Fraction:
        found = -self.product() if self.sign("−") else self.product()
        while sign := self.sign("+−"):
            found += self.product() * (1 if sign == "+" else -1)
        return found

    def product(self) -> Fraction:
        found = self.power()
        while sign := self.sign("·/"):
            other = self.power()
            found = found * other if sign == "·" else found / other
        return found

    def power(self) -> Fraction:
        found = self.part()
        if self.tokens and (raised := self.tokens[-1][1]):
            self.tokens.pop()
            found = found ** int(raised.translate(_LOWER))
        return found

    def part(self) -> Fraction:
        if not self.tokens:
            raise ValueError("a formula ends too early")
        number, _, name, sign = self.tokens.pop()
        if number:
            return Fraction(number)
        if name:
            given = list[Fraction]()
            if self.sign("("):
                given.append(self.sum())
                while self.sign(","):
                    given.append(self.sum())
                self.close()
            return max(given) if name == "max" else self.value(name)
        if sign == "(":
            found = self.sum()
            self.close()
            return found
        raise ValueError(f"{sign} is no part of a formula")

    def close(self) -> None:
        if not self.sign(")"):
            raise ValueError("a parenthesis is open")

    def value(self, name: str) -> Fraction:
        if name == "p" and self.p is not None:
            self.depends = True
            return self.p
        if name not in self.names:
            raise ValueError(f"{name} is not known")
        if name not in self.known:
            self.known[name] = self(self.names[name])
        return self.known[name]


def bounds(ranges: Iterable[str]) -> tuple[Fraction, Fraction] | None:
    """The range of p, from ``0 ≤ p ≤ 1/500`` or ``p = 0.01``."""
    for text in ranges:
        if hit := re.search(r"(?:^|, )p = ([\d./]+)", text):
            return Fraction(hit[1]), Fraction(hit[1])
        if hit := re.search(r"([\d./]+) [≤<] p [≤<] ([\d./]+)", text):
            return Fraction(hit[1]), Fraction(hit[2])
    return None


def number(x: float, digits: int = 4) -> str:
    """``3.521·10⁻⁴`` or ``0.0732``."""
    if x == 0 or 1e-3 <= abs(x) < 1e4:
        return f"{x:.{digits}g}"
    front, ten = f"{x:.{digits - 1}e}".split("e")
    power = f"10{str(int(ten)).replace('-', '⁻').translate(RAISED)}"
    return power if front == "1" else f"{front}·{power}"


class Ends:
    """The picture of one claim."""

    def __init__(
        self, of: Claim, statement: Statement, good: bool, points: Sequence[Fraction] = ()
    ) -> None:
        self.of, self.good = of, good
        self.names = {**dict(statement.where)}
        self.range = bounds(statement.range)
        self.points = points
        first, last = self.range or (None, None)
        value = Formula(self.names, last)
        for text in filter(None, (of.low, of.high)):
            value(text)
        self.at_one = first == last or not value.depends

    def at(self, p: Fraction | None) -> tuple[Fraction, Fraction | None]:
        value = Formula(self.names, p)
        low = value(self.of.low)
        return low, low if self.of.exact else value(self.of.high) if self.of.high else None

    @property
    def color(self) -> str:
        return "good" if self.good else "open"

    def mark(self, x: float, y: float) -> str:
        """An end: with the check mark, or a ring if nobody has checked it."""
        if self.good:
            return check(x, y, 7.5)
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" style="fill:var(--paper);stroke:var(--open);stroke-width:1.6"/>'

    def svg(self) -> tuple[str, float, float]:
        """The drawing without its frame, and its size."""
        return self.line() if self.at_one else self.curves()

    def line(self) -> tuple[str, float, float]:
        """One p: a line between both ends, as long as it is on its own scale."""
        low, high = self.at(self.range[0] if self.range else None)
        first, last = self.range or (None, None)
        at = f" for {first} ≤ p ≤ {last}" if first != last else f" at p = {first}" if first else ""
        a, b, y = 60.0, WIDE - 60.0, 58.0
        said = [self.of.low, self.of.high]
        if self.of.exact:
            text = f'<text x="{(a + b) / 2:.1f}" y="{y + 26:.1f}" text-anchor="middle">{number(float(low), 7)}</text>'
            return self.title(at) + self.mark((a + b) / 2, y) + text, WIDE, 96
        end = f"H{b:.1f}" if high is not None else f"H{b:.1f}m-8 -5l8 5l-8 5"
        out = [
            f'<path d="M{a:.1f} {y:.1f}{end}" style="fill:none;stroke:var(--{self.color});stroke-width:2.4"/>',
            self.mark(a, y),
            f'<text x="{a:.1f}" y="{y + 26:.1f}" text-anchor="middle">{esc(said[0])}</text>',
        ]
        if high is not None:
            out += [
                self.mark(b, y),
                f'<text x="{b:.1f}" y="{y + 26:.1f}" text-anchor="middle">{esc(said[1])}</text>',
            ]
            times = near(low, high) if low > 0 else ""
            out.append(
                f'<text class="cap" x="{(a + b) / 2:.1f}" y="{y - 9:.1f}" text-anchor="middle">{times}</text>'
            )
        return self.title(at) + "".join(out), WIDE, 96

    def title(self, more: str = "") -> str:
        return f'<text x="{8:.1f}" y="18">{linked(self.of.what)}<tspan class="note">{esc(more)}</tspan></text>'

    def values(self) -> list[Fraction]:
        """The values of p for the curves, evenly on a scale with powers of ten."""
        assert self.range
        first, last = self.range
        start = max(float(first), float(last) / 300)
        if self.points:
            start = max(float(first), min(start, float(min(self.points)) / 1.6))
        steps = (start * (float(last) / start) ** (i / (POINTS - 1)) for i in range(POINTS))
        inner = {Fraction(f"{x:.3g}") for x in steps}
        return sorted(x for x in {*inner, last} if first <= x <= last)

    def curves(self) -> tuple[str, float, float]:
        """Every p: both ends as curves, and the marks at some values."""
        ps = self.values()
        pairs = [self.at(p) for p in ps]
        lows = [float(a) for a, _ in pairs]
        highs = [float(b) if b is not None else None for _, b in pairs]
        shown = [x for x in (*lows, *highs) if x is not None and x > 0]
        if not shown:
            raise ValueError("no end is above 0")
        smallest, largest = min(shown), max(shown)
        log = largest > (60 if largest > 0.5 else 10) * smallest
        if not log:
            smallest, largest = _around(min(lows), largest)
        right, top, foot = WIDE - 14.0, 34.0, HIGH + 34.0

        def x(p: Fraction) -> float:
            a, b = math.log(ps[0]), math.log(ps[-1])
            return LEFT + (math.log(p) - a) / (b - a) * (right - LEFT)

        def y(v: float) -> float:
            if log:
                v = max(v, smallest)
                part = math.log(v / smallest) / math.log(largest / smallest)
            else:
                part = (v - smallest) / (largest - smallest)
            return foot - part * (foot - top)

        out = [self.title(), *self.axes(ps, smallest, largest, log, x, y)]
        one = [(x(p), y(v)) for p, v in zip(ps, lows, strict=True) if v > 0 or not log]
        two = [(x(p), y(v)) for p, v in zip(ps, highs, strict=True) if v is not None]
        if two and not self.of.exact:
            around = " ".join(f"{a:.1f},{b:.1f}" for a, b in [*one, *two[::-1]])
            out.append(
                f'<polygon points="{around}" style="fill:var(--{self.color}fill);stroke:none"/>'
            )
        for some in (one, two) if not self.of.exact else (one,):
            if some:
                way = "L".join(f"{a:.1f} {b:.1f}" for a, b in some)
                out.append(
                    f'<path d="M{way}" style="fill:none;stroke:var(--{self.color});stroke-width:1.8"/>'
                )
        out += self.marks(x, y)
        return "".join(out), WIDE, foot + LOW + 6

    def marks(self, x: Callable[[Fraction], float], y: Callable[[float], float]) -> Iterator[str]:
        """The marks at the published values, or at the largest p and two more."""
        assert self.range
        first, last = self.range
        some = [p for p in sorted(self.points) if first <= p <= last and p]
        some = some or [q for q in (last / 100, last / 10, last) if q >= first]
        before = -math.inf
        for p in some:
            at, (low, high) = x(p), self.at(p)
            if at - before < 34 or low <= 0:
                continue
            before = at
            ends = [float(low), *([float(high)] if high is not None and high != low else [])]
            places = [y(v) for v in ends]
            if len(places) > 1 and places[0] - places[1] < APART:
                middle = sum(places) / 2
                places = [middle + APART / 2, middle - APART / 2]
            said = " ≤ ".join(
                [number(ends[0]), self.of.what, *(number(v) for v in ends[1:])]
                if len(ends) > 1
                else ([self.of.what] if self.of.exact else [])
            )
            if len(ends) == 1:
                said = f"{self.of.what} {'=' if self.of.exact else '≥'} {number(ends[0])}"
            yield (
                f'<g class="s"><title>{esc(f"p = {p}")}\n{esc(said)}</title>'
                f"{''.join(self.mark(at, place) for place in places if place > 0)}</g>"
            )

    def axes(
        self,
        ps: Sequence[Fraction],
        low: float,
        high: float,
        log: bool,
        x: Callable[[Fraction], float],
        y: Callable[[float], float],
    ) -> Iterator[str]:
        a, b, foot, top = x(ps[0]), x(ps[-1]), y(low), y(high)
        yield f'<path d="M{a:.1f} {top:.1f}V{foot:.1f}H{b:.1f}" style="fill:none;stroke:var(--line);stroke-width:1.4"/>'
        for v in decades(float(ps[0]), float(ps[-1])):
            at = x(Fraction(f"{v:.6g}"))
            yield f'<path d="M{at:.1f} {foot:.1f}v5" style="stroke:var(--line);stroke-width:1.4"/>'
            yield f'<text class="sm" x="{at:.1f}" y="{foot + 17:.1f}" text-anchor="middle">{_tick(v)}</text>'
        yield f'<text class="cap" x="{b:.1f}" y="{foot + 32:.1f}" text-anchor="end">p</text>'
        for v in decades(low, high) if log else even(low, high):
            yield f'<path d="M{a:.1f} {y(v):.1f}H{b:.1f}" style="stroke:var(--line);stroke-width:.8"/>'
            yield f'<text class="sm" x="{a - 7:.1f}" y="{y(v) + 4:.1f}" text-anchor="end">{_tick(v)}</text>'


def near(low: Fraction, high: Fraction) -> str:
    """How far the ends are apart, in words."""
    times = float(high / low)
    if times < 1.01:
        return f"the ends differ by {number((times - 1) * 100, 2)} %"
    return f"the upper end is {times:.3g} times the lower one"


def _around(low: float, high: float) -> tuple[float, float]:
    room = 0.08 * (high - low) or 0.1 * abs(high) or 1.0
    return low - room, high + room


def _tick(v: float) -> str:
    return number(v, 1) if v < 1e-3 or v > 1e4 else f"{v:.4g}"


def decades(low: float, high: float) -> list[float]:
    """Powers of ten between two numbers, at most seven, or the two numbers if there is none."""
    first, last = math.ceil(math.log10(low) - 1e-9), math.floor(math.log10(high) + 1e-9)
    some = [10.0**k for k in range(first, last + 1)]
    while len(some) > 7:
        some = some[::-1][::2][::-1]
    if len(some) < 2:
        some = [float(f"{low:.1g}"), float(f"{high:.1g}")]
        some = [v for v in some if low <= v <= high] or [low, high]
    return some


def even(low: float, high: float) -> list[float]:
    """Some round numbers between two numbers."""
    size = 10.0 ** math.floor(math.log10(high - low))
    step = next(s * size for s in (0.2, 0.5, 1, 2, 5) if (high - low) / (s * size) <= 6)
    first = math.ceil(low / step)
    return [k * step for k in range(first, math.floor(high / step) + 1)]


def svg(of: Statement, good: bool, points: Sequence[Fraction] = ()) -> str:
    """The claims of a statement side by side, or "" if there is no number to draw."""
    out, x, down = list[str](), 0.0, 0.0
    for said in of.claims:
        if (one := claim(said)) is None:
            continue
        try:
            inside, w, h = Ends(one, of, good, points).svg()
        except (ValueError, ZeroDivisionError):  # an end that is no formula in p
            continue
        out.append(f'<g transform="translate({x:.0f} 0)">{inside}</g>')
        x, down = x + w + 26, max(down, h)
    if not out:
        return ""
    title = f"What is proved about {of.name}" if good else f"What {of.name} says"
    return (
        f'<svg class="dg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {x:.0f} {down:.0f}" width="{x:.0f}" '
        f'height="{down:.0f}" role="img"><title>{esc(title)}</title>{"".join(out)}</svg>'
    )


__all__ = ["Ends", "Formula", "bounds", "svg"]
