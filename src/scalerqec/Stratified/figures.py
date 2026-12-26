"""The picture of an S-curve: f(n) = P(failure | n faults), as it was measured and as it was fitted."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ..rare.estimate import Stratum
    from .scurve import ScurveModel

INK, GRAY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SAMPLED, OTHER, CURVE = "#257de0", "#00b894", "#f47230"  # apart for all kinds of colour vision
NAMES = {"enumerated": "exact", "chains": "min_weight"}
CELLS = 50  # points of one kind side by side. With more, they would hide each other and the curve


def draw_scurve(
    ax: Axes,
    strata: Iterable[Stratum],
    curve: ScurveModel,
    *,
    logarithmic: bool,
    saturation: float = 0.5,
    critical: tuple[int, int] | None = None,
    title: str = "",
    text: str = "",
) -> None:
    """Draw the strata with their 95 % intervals, and the curve if it was fitted, over the number of
    faults.

    Args:
        ax: Where to draw.
        strata: What was measured, sorted by n. Without a failure, the interval begins at f = 0,
            which is at the upper end of the logarithmic picture. Strata of a few shots, which say
            nearly nothing, are left out if there are better ones. A large code has hundreds of
            strata: then, only some of them are drawn.
        curve: The curve. It is dashed below the first stratum that was measured.
        logarithmic: Whether to show log(a / f - 1), which makes rare failures visible, or f itself.
        saturation: a, the value of f for very many faults.
        critical: The first and the last n of a range to shade, which most of the logical errors
            come from. If the picture ends before it, nothing is shaded.
        title, text: Written above the picture.
    """

    def y(f: np.ndarray | float) -> np.ndarray:
        f = np.asarray(f, float)
        return (
            np.log(saturation / np.clip(f, 1e-300, saturation * (1 - 1e-3)) - 1)
            if logarithmic
            else f
        )

    known = [s for s in strata if s.high > 0]
    known = [s for s in known if s.high - s.low < 0.6 * saturation] or known
    end = min(
        (s.n for s in known if s.f > 0.98 * saturation),
        default=max((s.n for s in known), default=1),
    )
    shown = [s for s in known if s.n <= end]

    if critical is not None and critical[0] <= end:
        ax.axvspan(
            critical[0] - 0.5,
            critical[1] + 0.5,
            color=GRID,
            alpha=0.7,
            linewidth=0,
            label="95 % of the logical errors",
        )
    if curve.is_fitted and end > curve.t:
        n = np.arange(curve.t + 1, end + 1)
        low, high = curve.interval(n)
        first = min((s.n for s in shown if s.n > curve.t), default=end)
        ax.fill_between(n, y(low), y(high), color=CURVE, alpha=0.15, linewidth=0)
        ax.plot(
            n[n >= first],
            y(curve.predict(n[n >= first])),
            color=CURVE,
            linewidth=2,
            label="fitted curve",
        )
        if first > n[0]:
            ax.plot(
                n[n <= first],
                y(curve.predict(n[n <= first])),
                "--",
                color=CURVE,
                linewidth=2,
                label="extrapolated",
            )
        if (sweet := curve.calculate_sweet_spot()) <= end:
            ax.plot(
                sweet,
                y(curve.predict(sweet)),
                "*",
                color=INK,
                markeredgecolor="white",
                markersize=14,
                linestyle="none",
                label=f"sweet spot, n = {sweet}",
                zorder=3,
            )
    for sampled, color, marker in ((True, SAMPLED, "o"), (False, OTHER, "s")):
        if part := [s for s in shown if (s.source == "sampled") == sampled]:
            label = " or ".join(dict.fromkeys(NAMES.get(s.source, s.source) for s in part))
            # the first one in every cell
            part = {s.n * CELLS // (end + 1): s for s in reversed(part)}
            n, f, low, high = np.array(
                [(s.n, s.f, s.low, s.high) for s in reversed(part.values())]
            ).T
            ends = [y(f) - y(high), y(low) - y(f)] if logarithmic else [f - low, high - f]
            ax.errorbar(
                n,
                y(f),
                ends,
                fmt=marker,
                color=color,
                markersize=5.5,
                markeredgecolor="white",
                markeredgewidth=0.7,
                elinewidth=1.2,
                label=label,
                zorder=4,
            )

    if logarithmic:
        f = [s.f for s in shown if s.f > 0] or [saturation / 2]
        # the part of the curve that matters most should be visible, also where it is extrapolated
        if critical is not None and curve.is_fitted:
            f.append(curve.predict(max(critical[0], curve.t + 1)))
        ax.set_ylim(y(f).min() - 1, y(f).max() + 2)
        ax.set_ylabel(f"log({saturation:.3g} / f - 1)")
    else:
        ax.axhline(saturation, color=GRAY, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
        ax.annotate(
            f"random guessing: {saturation:.3g}",
            (0, saturation),
            xycoords=("axes fraction", "data"),
            xytext=(6, 4),
            textcoords="offset points",
            color=GRAY,
        )
        ax.set_ylim(0, 1.15 * saturation)
        ax.set_ylabel("f = P(failure | n faults)")
    ax.set_xlim(0, end + 1)
    ax.set_xlabel("number of faults n")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.figure.suptitle(title, x=0.02, ha="left", color=INK)
    ax.set_title(text, loc="left", fontsize=9, color=GRAY)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=GRAY)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    if ax.get_legend_handles_labels()[0]:
        # the S rises early, so there is room below it
        early = any(s.f > saturation / 2 for s in shown if s.n < 0.6 * end)
        ax.legend(
            loc="upper right" if logarithmic else "lower right" if early else "center left",
            fontsize=9,
            frameon=False,
            labelcolor=INK,
        )
