"""Everything that is known about some error rates, in one picture: what a paper has published, what each method has
measured, and the ends that are proved.

.. code-block:: python

    from scalerqec import Summary

    picture = Summary("Surface code, SD6")
    picture = picture.measured("d = 3", report, x=0.001)            # rare.cross_check: every method at every scale
    picture = picture.published("d = 3", {0.001: (1.3e-3, 1.2e-3, 1.4e-3)})
    picture = picture.proved("d = 3", {0.001: (5.6e-4, 2.9e-3)}, says=str(theorem))
    picture.save("summary.html")                                    # or picture.plot()

A green check mark in a circle stands at both ends that Lean has checked, and nowhere else. A value that was measured is
no end, however small its error is.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from .pages import Shown, version

if TYPE_CHECKING:
    from .certify import RateCurve
    from .curves import Curves
    from .rare.cross_check import Report
    from .rare.estimate import Estimate

__all__ = ["METHODS", "Ends", "Summary", "Value", "check_mark"]

METHODS = {
    "published": "published",
    "monte_carlo": "Monte Carlo",
    "exact": "sum of all cases",
    "min_weight": "fewest faults",
    "ladder": "ladder",
    "splitting": "splitting",
    "importance": "importance sampling",
    "stratified": "stratified",
    "ansatz": "fitted curve",
}
"""How the picture calls the sources of the values, in its order."""
GREEN = "#16a34a"
SHADES = ("#8fc0f5", "#5a9fee", "#257de0", "#1a5fb0", "#114481", "#0a2c55")
STYLES = {
    "published": ("D", "white", 6, "published"),
    "monte_carlo": ("s", "#f47230", 6, "Monte Carlo"),
}
RARE = ("o", "white", 5, "rare-event methods")
FAR = 3.0
"""So many standard errors from the nearest end count as outside."""
SAME = 1e-6
"""A number that differs from an end only by this part of it is the same number, written with fewer digits."""

Pair = tuple[Fraction | float | None, Fraction | float | None]


@dataclass(frozen=True)
class Value:
    """A rate from a paper or from samples. `low` and `high` are its 95 % interval."""

    name: str
    x: float
    value: float
    low: float
    high: float
    by: str


@dataclass(frozen=True)
class Ends:
    """What is proved about a rate at `x`. None: this end is not proved.

    With `every`, the theorem is about each x up to the largest one, and these are only the places where the picture
    draws it.
    """

    name: str
    x: float
    low: Fraction | float | None
    high: Fraction | float | None
    every: bool = False


@dataclass(frozen=True)
class Summary(Shown):
    """All that is known about some rates. Each method returns a new summary with more in it.

    Attributes:
        title: What the rates are about.
        values: Published and measured ones.
        ends: The proved ends.
        says: For each name the theorem behind the ends, as text.
        x: What the horizontal axis is.
        rate: What the vertical axis is.
        even: Whether equal steps of x have the same length in the picture, as for distances. Otherwise equal factors have it.
        goal: A rate that is drawn as a line, such as the one that a computer needs.
    """

    title: str
    values: tuple[Value, ...] = ()
    ends: tuple[Ends, ...] = ()
    says: dict[str, str] = field(default_factory=dict)
    x: str = "physical error rate p"
    rate: str = "logical error rate"
    even: bool = False
    goal: float | None = None

    _view: ClassVar[str] = "summary"
    _needs: ClassVar[tuple[str, ...]] = ("rates",)
    _title: ClassVar[str] = "All that is known about these error rates: ScaLERQEC"

    def published(
        self, name: str, values: Mapping[float, float | tuple[float, float, float]]
    ) -> Summary:
        """With the numbers of a paper: for each x the value, or the value with its 95 % interval."""
        return self._with(name, values, "published")

    def measured(
        self,
        name: str,
        result: Report | Estimate | Curves | Mapping[float, float | tuple[float, float, float]],
        x: float | None = None,
        by: str = "monte_carlo",
    ) -> Summary:
        """With measured rates.

        Args:
            name: Which rate this is, such as "d = 3".
            result: What `rare.cross_check` or a method of `scalerqec.rare` returned, a `sweep`, or for each x the value
                with its 95 % interval.
            x: Where the scale 1 of a result of `scalerqec.rare` is on the horizontal axis.
            by: The method, for plain numbers.
        """
        if isinstance(result, Mapping):
            return self._with(name, result, by)
        if points := getattr(result, "points", None):
            found = {
                p.p: (p.ler, p.low, p.high) for p in points if name == f"d = {p.size:g}" and p.ler
            }
            if not found:
                raise ValueError(
                    f"the sweep has no size with failures that is called {name!r}: name one as 'd = 3'"
                )
            return self._with(name, found, by)
        if x is None:
            raise TypeError(
                "say where the scale 1 of this result is on the horizontal axis, such as x=0.001"
            )
        more, some = self, getattr(result, "estimates", None)
        for method, one in (some or {result.method: result}).items():  # type: ignore[union-attr]
            found = {}
            for scale in result.scales if some else [None]:  # type: ignore[union-attr]
                try:
                    at = one if scale is None else one.at(scale)
                except ValueError:  # plain Monte Carlo has one scale
                    continue
                if at.ler > 0:
                    found[x * (1.0 if scale is None else scale)] = (at.ler, at.low, at.high)
            more = more._with(name, found, method)
        return more

    def _with(self, name: str, values: Mapping[float, Any], by: str) -> Summary:
        found = []
        for x, one in values.items():
            value, low, high = one if isinstance(one, (tuple, list)) else (one, one, one)
            if not 0 <= low <= value <= high:
                raise ValueError(f"{name}, {x:g}: {value:g} is not between {low:g} and {high:g}")
            found.append(Value(name, float(x), float(value), float(low), float(high), by))
        return replace(self, values=(*self.values, *found))

    def proved(
        self,
        name: str,
        ends: RateCurve | Mapping[float, Pair] | Callable[[float], Pair],
        *,
        upto: float | None = None,
        says: str = "",
    ) -> Summary:
        """With proved ends. Only for ends that Lean has checked: the picture gives them the green check mark.

        Args:
            name: Which rate this is.
            ends: A theorem of `certify.surface_memory`. Or for each x the lower and the upper end, or None for an end that is
                not proved. A function if another theorem is about every x.
            upto: With a function, the largest x of the theorem.
            says: The theorem.
        """
        if isinstance(ends, Mapping):
            found = [Ends(name, float(x), *pair) for x, pair in ends.items()]
        else:
            says = says or getattr(ends, "says", "")
            upto = getattr(ends, "limit", None) if upto is None else upto
            if upto is None:
                raise TypeError("say up to which x the theorem holds, such as upto=0.001")
            upto = float(upto)
            known = {v.x for v in self.values if v.name == name and v.x <= upto * (1 + 1e-9)}
            start = min(known, default=upto / 100)
            places = sorted({*np.geomspace(min(start, upto / 10), upto, 61).tolist(), *known})
            found = [Ends(name, x, *ends(x), every=True) for x in places]
        for one in found:
            if one.low is not None and one.high is not None and one.low > one.high:
                raise ValueError(f"{name}, {one.x:g}: the lower end is above the upper one")
        text = {**self.says, name: says} if says else self.says
        return replace(self, ends=(*self.ends, *found), says=text)

    @property
    def names(self) -> list[str]:
        """The rates, in the order in which they came."""
        return list(dict.fromkeys(one.name for one in self._all))

    @property
    def _all(self) -> list[Value | Ends]:
        return [*self.values, *self.ends]

    def between(self, value: Value) -> bool | None:
        """Whether the value fits to the proved ends: it is between them, or not further away than its error allows.
        None if nothing is proved there.
        """
        some = [
            e
            for e in self.ends
            if e.name == value.name and math.isclose(e.x, value.x, rel_tol=1e-6)
        ]
        if not some:
            return None
        error = (value.high - value.low) / 3.92 * FAR + SAME * value.value
        return all(
            (e.low is None or value.value + error >= e.low)
            and (e.high is None or value.value - error <= e.high)
            for e in some
        )

    @property
    def outside(self) -> list[Value]:
        """The values that do not fit to the proved ends."""
        return [v for v in self.values if self.between(v) is False]

    @property
    def findings(self) -> tuple[str, ...]:
        """What the picture says, in sentences."""
        found = [self.between(v) for v in self.values]
        checked, said = [x for x in found if x is not None], []
        if checked:
            said.append(
                f"All {len(checked)} values fit to the proved ends."
                if all(checked)
                else f"{checked.count(False)} of {len(checked)} values do not fit to the proved ends."
            )
        both = [float(e.high) / float(e.low) for e in self.ends if e.low and e.high]
        if both:
            near, far = min(both), max(both)
            said.append(
                "The proved ends agree."
                if far < 1.0005
                else f"The proved ends are a factor of {near:.3g}"
                + (f" to {far:.3g}" if far > 1.01 * near else "")
                + " apart."
            )
        if lone := [v for v, x in zip(self.values, found, strict=True) if x is None]:
            said.append(f"For {len(lone)} values nothing is proved.")
        return tuple(said)

    def to_dict(self) -> dict[str, Any]:
        """Everything as numbers and text."""
        return {
            "format": "scalerqec summary 1",
            "version": version(),
            "title": self.title,
            "x": self.x,
            "rate": self.rate,
            "even": self.even,
            "goal": self.goal,
            "names": self.names,
            "methods": METHODS,
            "values": [{**asdict(v), "between": self.between(v)} for v in self.values],
            "ends": [
                {**asdict(e), "low": _float(e.low), "high": _float(e.high)} for e in self.ends
            ],
            "says": self.says,
            "findings": [*self.findings],
        }

    def __str__(self) -> str:
        rows = [self.title, *self.findings]
        rows.append(f"{'rate':>10} {'x':>9} {'value':>10} {'95 % interval':>23}  source")
        order = [*METHODS, *{v.by for v in self.values if v.by not in METHODS}]
        for name in self.names:
            for x in sorted({one.x for one in self._all if one.name == name}):
                mine = [v for v in self.values if v.name == name and v.x == x]
                known = [e for e in self.ends if e.name == name and e.x == x]
                if known and known[0].every and not mine:
                    continue
                for v in sorted(mine, key=lambda v: order.index(v.by)):
                    rows.append(
                        f"{name:>10} {x:>9.3g} {v.value:>10.3g} {f'{v.low:.3g} to {v.high:.3g}':>23}  "
                        f"{METHODS.get(v.by, v.by)}{'  ✗ outside the proved ends' if self.between(v) is False else ''}"
                    )
                for e in known:
                    low, high = ("?" if y is None else f"{float(y):.3g}" for y in (e.low, e.high))
                    rows.append(f"{name:>10} {x:>9.3g} {'':>10} {f'{low} to {high}':>23}  ✓ proved")
        return "\n".join(rows)

    __repr__ = __str__

    def plot(self, axes: Any = None) -> Any:
        """Draw all rates against x with matplotlib. Returns the axes."""
        import matplotlib.pyplot as plt

        axes = plt.subplots(figsize=(7.5, 5.5))[1] if axes is None else axes
        names, pairs = self.names, []
        for i, name in enumerate(names):
            at = 2 if len(names) == 1 else round(i * (len(SHADES) - 1) / (len(names) - 1))
            shade, mine = SHADES[at], [e for e in self.ends if e.name == name]
            band = sorted((e for e in mine if e.every and e.low and e.high), key=lambda e: e.x)
            if band:
                x, low, high = zip(
                    *((e.x, float(e.low or 0), float(e.high or 0)) for e in band), strict=True
                )
                axes.fill_between(x, low, high, color=shade, alpha=0.45, lw=0)
                for j in (len(x) // 12, len(x) - 1 - len(x) // 12):
                    check_mark(axes, [x[j], x[j]], [low[j], high[j]])
            for e in mine:
                if e.every:
                    continue
                if e.low and e.high:
                    axes.plot(
                        [e.x, e.x],
                        [float(e.low), float(e.high)],
                        color=shade,
                        alpha=0.45,
                        lw=9,
                        solid_capstyle="butt",
                    )
                pairs.append(e)
            for by in dict.fromkeys(v.by for v in self.values if v.name == name):
                some = [v for v in self.values if v.name == name and v.by == by and v.value > 0]
                shape, fill, size, _ = STYLES.get(by, RARE)
                errors = [v.value - v.low for v in some], [v.high - v.value for v in some]
                edge = "white" if by == "monte_carlo" else "#191919"
                axes.errorbar(
                    [v.x for v in some],
                    [v.value for v in some],
                    errors,
                    fmt=shape,
                    ms=size,
                    mfc=fill,
                    mec=edge,
                    ecolor="#191919",
                    lw=1,
                    zorder=5,
                )
            first = min((one for one in self._all if one.name == name), key=lambda one: one.x)
            height = (
                first.value if isinstance(first, Value) else float(first.high or first.low or 1)
            )
            axes.annotate(
                name,
                (first.x, height),
                xytext=(-22 if any(e.x == first.x for e in mine) else -9, 0),
                textcoords="offset points",
                ha="right",
                va="center",
            )
        if self.goal is not None:
            axes.axhline(self.goal, color="#191919", lw=1.2, ls=(0, (4, 3)), zorder=1)
        scale = "linear" if self.even else "log"
        axes.set(xscale=scale, yscale="log", xlabel=self.x, ylabel=self.rate)
        for e in pairs:
            _both(axes, e)
        axes.set_title(self.title, loc="left")
        axes.margins(x=0.12)
        axes.legend(
            **_legend({v.by for v in self.values}, bool(self.ends)), frameon=False, loc="best"
        )
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
        return axes


TICK = [(-0.46, 0.02), (-0.13, -0.33), (0.50, 0.40)]


def _legend(sources: set[str], ends: bool) -> dict[str, Any]:
    """The entries of the legend: the check mark, and one sign for each kind of source."""
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.path import Path

    def sign(**look: Any) -> Any:
        return Line2D([], [], ls="", **look)

    handles, labels = [], []
    if ends:
        tick = Path(TICK, [Path.MOVETO, Path.LINETO, Path.LINETO])
        ring = sign(marker="o", ms=9, mfc="white", mec=GREEN, mew=1.3)
        handles.append((ring, sign(marker=tick, ms=5.6, mfc="none", mec=GREEN, mew=1.6)))
        labels.append("proved by Lean")
    for style in [*STYLES.values(), RARE]:
        if any(STYLES.get(by, RARE) == style for by in sources):
            shape, fill, size, name = style
            edge = "white" if fill != "white" else "#191919"
            handles.append(sign(marker=shape, ms=size, mfc=fill, mec=edge))
            labels.append(name)
    one = {tuple: HandlerTuple(ndivide=1)}
    return {"handles": handles, "labels": labels, "handler_map": one}


def _float(x: Fraction | float | None) -> float | None:
    return None if x is None else float(x)


def _both(axes: Any, e: Ends, size: float = 9.0) -> None:
    """The check marks of both ends. If these are nearly the same, the marks stand left and right of the place, each at the height of its end."""
    known = [float(y) for y in (e.low, e.high) if y]
    if len(known) == 2:
        (_, a), (_, b) = axes.transData.transform([(e.x, y) for y in known])
        if (b - a) * 72 / axes.figure.dpi < 1.6 * size:
            for y, shift in zip(known, (-1.1 * size, 1.1 * size), strict=True):
                check_mark(axes, [e.x], [y], size, shift)
            return
    check_mark(axes, [e.x] * len(known), known, size)


def check_mark(axes: Any, x: Any, y: Any, size: float = 9.0, shift: float = 0.0) -> None:
    """Draws the green check mark in a circle at these places. Only for ends that Lean has checked. `shift` is how many points further right."""
    from matplotlib.path import Path
    from matplotlib.transforms import offset_copy

    at = offset_copy(axes.transData, axes.figure, x=shift, units="points")
    tick = Path(TICK, [Path.MOVETO, Path.LINETO, Path.LINETO])
    axes.plot(
        x,
        y,
        "o",
        ms=size,
        mfc="white",
        mec=GREEN,
        mew=size / 7,
        zorder=8,
        ls="",
        clip_on=False,
        transform=at,
    )
    axes.plot(
        x,
        y,
        marker=tick,
        ms=0.62 * size,
        mfc="none",
        mec=GREEN,
        mew=size / 5.6,
        zorder=9,
        ls="",
        clip_on=False,
        transform=at,
    )
